from time import perf_counter

import cv2
import torch
from tqdm import tqdm

from utils import BaseAlg, Recorder, tensor2im


def _model_inputs(data, device):
    inputs = dict(inp_t=data['lq'].to(device, non_blocking=True))
    if 'seg' in data:
        inputs['seg'] = data['seg'].to(device, non_blocking=True)
        if data.get('aug_code') is not None:
            inputs['aug_code'] = data['aug_code'].to(device, non_blocking=True)
    else:
        inputs['ref'] = data['ref'].to(device, non_blocking=True)
        inputs['ref_down'] = data['reflq'].to(device, non_blocking=True)
    return inputs


def _aligned_lq(data, count):
    images = data['lq'][:count]
    if data.get('aug_code') is None:
        return images
    return torch.stack([torch.rot90(image, int(code), (-2, -1))
                        for image, code in zip(images, data['aug_code'][:count])])


class _OnlineGraph(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.network = module

    def forward(self, lq, seg):
        return self.network(lq, seg=seg)


class BaseMarsQEAlgorithm(BaseAlg):
    def __init__(self, opts_dict, model_cls, if_train, if_dist):
        super().__init__(opts_dict, model_cls, if_train, if_dist)
        module = self.model.net[self.model.infer_subnet]
        module = module.module if self.if_dist else module
        if module.smm is not None:
            module.smm.prepare()

    def add_graph(self, writer, data):
        self.set_eval_mode()
        module = self.model.net[self.model.infer_subnet]
        module = module.module if self.if_dist else module
        inputs = _model_inputs(data, next(module.parameters()).device)
        if 'seg' in inputs:
            writer.add_graph(_OnlineGraph(module), (inputs['inp_t'], inputs['seg']))
        else:
            writer.add_graph(module, (inputs['inp_t'], inputs['ref'], inputs['ref_down']))

    def accum_gradient(self, module, stage, group, data, inter_step, **_):
        device = next(module.parameters()).device
        target = data['gt'].to(device, non_blocking=True)
        output = module(**_model_inputs(data, device), if_train=True)
        self._im_lst = dict(
            data_lq=_aligned_lq(data, 3),
            data_gt=data['gt'][:3],
            generated=output.detach()[:3].cpu().clamp(0., 1.),
        )

        loss_total = target.new_zeros(())
        for name, loss in self.loss_lst[stage][group].items():
            unweighted = loss['fn'](inp=output, ref=target)
            setattr(self, f'{name}_{group}', unweighted.item())
            loss_total = loss_total + loss['weight'] * unweighted

        loss_total = loss_total / float(inter_step)
        loss_total.backward()
        setattr(self, f'loss_{group}', loss_total.item())

    @torch.no_grad()
    def test(self, data_fetcher, num_samples, if_baseline=False, if_return_each=False,
             img_save_folder=None, if_train=True):
        criteria = self.crit_lst or {}
        if if_train and not any(crit['if_focus'] for crit in criteria.values()):
            raise ValueError('Validation requires a focus metric.')
        if not num_samples:
            raise ValueError('The evaluation dataset is empty.')

        self.set_eval_mode()
        module = self.model.net[self.model.infer_subnet]
        if self.if_dist:
            module = module.module
        device = next(module.parameters()).device
        recorders = {name: Recorder() for name in criteria}
        msg = 'dst vs. src | ' if if_baseline else 'tar vs. src | '
        if not criteria:
            msg = 'only get dst | '

        elapsed = 0.
        data_fetcher.reset()
        with tqdm(total=num_samples, ncols=100) as pbar:
            for data in iter(data_fetcher.next, None):
                if len(data['name']) != 1:
                    raise ValueError('Evaluation requires batch size 1.')
                im_name = data['name'][0]
                if if_baseline:
                    output = _aligned_lq(data, 1).to(device, non_blocking=True)
                else:
                    inputs = _model_inputs(data, device)
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)
                    start = perf_counter()
                    output = module(**inputs, if_train=False).clamp(0., 1.)
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)
                    elapsed += perf_counter() - start

                if criteria:
                    target = data['gt'].to(device, non_blocking=True)
                    details = [str(im_name)]
                    for name, crit in criteria.items():
                        score = crit['fn'](output[0], target[0])
                        recorders[name].record(score)
                        details.append(f"[{score:.3e}] {crit['unit']}")
                    row = ' | '.join(details)
                    if if_return_each:
                        msg += row + '\n'
                    pbar.set_description(row)

                if img_save_folder is not None:
                    save_path = img_save_folder / f'{im_name}.png'
                    if not cv2.imwrite(str(save_path), tensor2im(output[0])):
                        raise OSError(f'Could not write {save_path}')
                pbar.update()

        report_dict = None
        write_dict_lst = []
        for name, crit in criteria.items():
            average = float(recorders[name].get_ave())
            msg += f"{name} | [{average:.3e}] {crit['unit']} | "
            write_dict_lst.append(dict(tag=f'{name} (val)', scalar=average))
            if crit['if_focus']:
                report_dict = dict(ave_perfm=average, lsb=crit['fn'].lsb)

        if not if_baseline:
            msg += f'ave. fps | [{num_samples / elapsed:.3f}]'
        if if_train:
            return msg.rstrip(), write_dict_lst, report_dict
        return msg.rstrip()
