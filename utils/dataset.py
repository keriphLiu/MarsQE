import math
import random
from pathlib import Path
from functools import partial
import torchvision.transforms as transforms
import torch
import numpy as np
import cv2
from torch.utils.data import Dataset
from torch.utils.data.sampler import Sampler
from torch.utils.data import DataLoader
from tqdm import tqdm

from .conversion import bgr2rgb


def _augment(img_lst, if_flip=True, if_rot=True):
    def _main(img):
        if if_flip:
            cv2.flip(img, -1, img)
        if if_rot:
            cv2.rotate(img, rot_code, img)
        return img

    if not isinstance(img_lst, list):
        img_lst = [img_lst]
    if_flip = if_flip and random.random() < 0.5
    if_rot = if_rot and random.random() < 0.5
    rot_code = random.choice([
        0,
        1,
        2,
    ]
    )
    img_lst = [_main(img) for img in img_lst]
    if len(img_lst) == 1:
        img_lst = img_lst[0]
    return img_lst


def _totensor(img_lst, if_bgr2rgb=True, if_float32=True):
    def _main(img):
        if if_bgr2rgb:
            img = bgr2rgb(img)
        img = torch.from_numpy(img.transpose(2, 0, 1).copy())
        if if_float32:
            img = img.float() / 255.
        return img

    if isinstance(img_lst, list):
        return [_main(img) for img in img_lst]
    else:
        return _main(img_lst)


# Modified from torch.utils.data.distributed.DistributedSampler.
class DistSampler(Sampler):
    def __init__(self, ds_size, num_replicas=None, rank=None, ratio=1):
        self.ds_size = ds_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.num_samples = math.ceil(
            ds_size * ratio / self.num_replicas
        )
        self.total_size = self.num_samples * self.num_replicas

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.epoch)
        idxs = torch.randperm(self.total_size, generator=g).tolist()
        idxs = [idx % self.ds_size for idx in idxs]
        idxs = idxs[self.rank: self.total_size: self.num_replicas]
        return iter(idxs)

    def __len__(self):
        return self.num_samples


def create_dataloader(if_train, dataset, num_worker=None, batch_size=None, sampler=None, rank=None, seed=None):
    if if_train:
        dataloader_args = dict(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=num_worker,
            sampler=sampler,
            shuffle=False,
            drop_last=True,
            pin_memory=torch.cuda.is_available(),
        )
        if sampler is None:
            dataloader_args['shuffle'] = True
        dataloader_args['worker_init_fn'] = partial(
            _worker_init_fn,
            num_workers=num_worker,
            rank=rank,
            seed=seed
        )
    else:
        dataloader_args = dict(
            dataset=dataset,
            batch_size=1,
            num_workers=0,
            shuffle=False,
            pin_memory=torch.cuda.is_available(),
        )
    return DataLoader(**dataloader_args)


def _worker_init_fn(worker_id, num_workers, rank, seed):
    worker_seed = seed + num_workers * rank + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class CPUPrefetcher:
    def __init__(self, loader):
        self.ori_loader = loader
        self.loader = iter(loader)

    def next(self):
        try:
            return next(self.loader)
        except StopIteration:
            return None

    def skip_front(self, niter, verbose=False):
        if verbose:
            pbar = tqdm(total=niter, ncols=80)
            for _ in range(niter):
                next(self.loader)
                pbar.update()
            pbar.close()
        else:
            for _ in range(niter):
                next(self.loader)

    def reset(self):
        self.loader = iter(self.ori_loader)


class DiskIODataset(Dataset):
    def __init__(self, gt_path, lq_path, if_train, max_num=-1, start_idx=0, aug=None, center_crop=None, padding=None):
        super().__init__()

        self.opts_aug = aug['opts'] if (aug is not None) else None
        self.opts_center_crop = center_crop['opts'] if ((center_crop is not None) and center_crop['if_crop']) else None
        self.opts_padding = padding['opts'] if ((padding is not None) and padding['if_pad']) else None

        self.gt_path = Path(gt_path) if gt_path is not None else None
        self.lq_path = Path(lq_path)
        self.if_train = if_train

        self.data_info = dict(
            gt_path=[],
            lq_path=[],
            idx=[],
            name=[],
        )

        lq_lst = sorted(list(self.lq_path.glob('*.png')))
        if max_num != -1:
            lq_lst = lq_lst[start_idx:start_idx + max_num]
        else:
            lq_lst = lq_lst[start_idx:]
        self.im_num = len(lq_lst)

        for idx, lq_path in enumerate(lq_lst):
            name = lq_path.stem
            gt_path = self.gt_path / (name + '.png') if self.gt_path is not None else None
            self.data_info['idx'].append(idx)
            self.data_info['gt_path'].append(gt_path)
            self.data_info['lq_path'].append(lq_path)
            self.data_info['name'].append(name)

    @staticmethod
    def _read_img(img_path):
        img_np = cv2.imread(str(img_path))
        return img_np

    @staticmethod
    def _paired_random_crop(img_gts, img_lqs, h_patch, w_patch, if_center=False):
        if not isinstance(img_gts, list):
            img_gts = [img_gts]
        if not isinstance(img_lqs, list):
            img_lqs = [img_lqs]

        h_lq, w_lq, _ = img_lqs[0].shape
        h_gt, w_gt, _ = img_gts[0].shape

        assert (h_gt >= h_patch) and (w_gt >= w_patch), 'TARGET PATCH SIZE IS LARGER THAN THE IMAGE SIZE!'

        if if_center:
            top_idx = (h_lq - h_patch) // 2
            left_idx = (w_lq - w_patch) // 2
        else:
            top_idx = random.randint(0, h_lq - h_patch)
            left_idx = random.randint(0, w_lq - w_patch)

        img_lqs = [
            v[top_idx:top_idx + h_patch, left_idx:left_idx + w_patch, ...]
            for v in img_lqs
        ]
        img_gts = [
            v[top_idx:top_idx + h_patch, left_idx:left_idx + w_patch, ...]
            for v in img_gts
        ]
        if len(img_gts) == 1:
            img_gts = img_gts[0]
        if len(img_lqs) == 1:
            img_lqs = img_lqs[0]
        return img_gts, img_lqs

    def __getitem__(self, idx):
        gt_path = self.data_info['gt_path'][idx]
        img_gt = self._read_img(gt_path) if gt_path is not None else None
        img_lq = self._read_img(self.data_info['lq_path'][idx])
        if self.if_train:
            assert img_gt is not None, 'NO SUPERVISION!'
            img_gt, img_lq = self._paired_random_crop(
                img_gt, img_lq, self.opts_aug['gt_h'], self.opts_aug['gt_w'], if_center=False,
            )
            img_lst = [img_lq, img_gt]
            img_lst = _augment(
                img_lst, self.opts_aug['if_flip'], self.opts_aug['if_rot'],
            )
            img_lq, img_gt = img_lst[:]

        else:
            if self.opts_center_crop is not None:
                h, w, _ = img_gt.shape
                if h > self.opts_center_crop['h'] and w > self.opts_center_crop['w']:
                    if gt_path is not None:
                        img_gt, img_lq = self._paired_random_crop(
                            img_gt, img_lq, self.opts_center_crop['h'], self.opts_center_crop['w'], if_center=True,
                        )
                    else:
                        img_gt, img_lq = self.self._paired_random_crop(
                            img_lq, img_lq, self.opts_center_crop['h'], self.opts_center_crop['w'], if_center=True,
                        )

            if self.opts_padding is not None:
                h, w, _ = img_gt.shape
                h_ = int(np.ceil(h / self.opts_padding['mul']) * self.opts_padding['mul'])
                w_ = int(np.ceil(w / self.opts_padding['mul']) * self.opts_padding['mul'])
                dh = h_ - h if h_ > h else 0
                dw = w_ - w if w_ > w else 0
                img_lq = np.pad(img_lq, ((dh // 2, dh - dh // 2), (dw // 2, dw - dw // 2), (0, 0)), mode='symmetric')

        img_lst = [img_lq, img_gt] if img_gt is not None else [img_lq]
        img_lst = _totensor(img_lst)

        gt = img_lst[1] if img_gt is not None else -1

        return dict(
            lq=img_lst[0],
            gt=gt,
            name=self.data_info['name'][idx],
            idx=self.data_info['idx'][idx],
        )

    def __len__(self):
        return self.im_num


class SEGDataset(Dataset):
    PATCH_SIZE = 128

    def __init__(self, gt_path=None, lq_path=None, seg_path=None, if_train=False, max_num=-1,
                 start_idx=0, aug=None, center_crop=None, padding=None):
        super().__init__()
        if lq_path is None or seg_path is None:
            raise ValueError('Online SMM requires both lq_path and seg_path')
        if if_train and gt_path is None:
            raise ValueError('Training requires gt_path')

        self.if_train = if_train
        self.seg_path = Path(seg_path)
        self.gt_path = Path(gt_path) if gt_path is not None else None
        self.lq_files = sorted(Path(lq_path).glob('*.png'))[start_idx:]
        if max_num != -1:
            self.lq_files = self.lq_files[:max_num]
        if not self.lq_files:
            raise FileNotFoundError(f'No input PNGs selected in {lq_path}')
        for folder in (self.seg_path, self.gt_path):
            if folder is not None:
                for path in self.lq_files:
                    if not (folder / path.name).is_file():
                        raise FileNotFoundError(f'Missing paired PNG: {folder / path.name}')

        self.crop = None
        self.if_flip = self.if_rot = False
        if if_train and aug:
            opts = aug['opts']
            self.crop = opts['gt_h'], opts['gt_w']
            if aug.get('if_aug', True):
                self.if_flip = opts.get('if_flip', False)
                self.if_rot = opts.get('if_rot', False)
            if self.if_rot and self.crop[0] != self.crop[1]:
                raise ValueError('Rotation augmentation requires square training crops')
        elif not if_train and center_crop and center_crop['if_crop']:
            opts = center_crop['opts']
            self.crop = opts['h'], opts['w']
        if self.crop and any(d <= 0 or d % self.PATCH_SIZE for d in self.crop):
            raise ValueError(f'Crop size {self.crop} must use whole {self.PATCH_SIZE}-pixel patches')

        self.pad_mul = padding['opts']['mul'] if padding and padding['if_pad'] else None
        if self.pad_mul is not None and (self.pad_mul <= 0 or self.pad_mul % self.PATCH_SIZE):
            raise ValueError(f'Padding multiple must be divisible by {self.PATCH_SIZE}')

    @staticmethod
    def _read(path, mask=False):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED if mask else cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Cannot read {path}')
        if mask and (image.ndim != 2 or image.dtype != np.uint8 or image.max() > 3):
            raise ValueError(f'Expected an 8-bit label map with IDs 0 to 3: {path}')
        return image

    def _crop_streams(self, streams, name):
        h, w = streams['lq'].shape[:2]
        for key, image in streams.items():
            if image.shape[:2] != (h, w):
                raise ValueError(f'{name}: {key} size {image.shape[:2]} differs from LQ {(h, w)}')
        if self.pad_mul:
            dh, dw = -h % self.pad_mul, -w % self.pad_mul
            if dh or dw:
                for key, image in streams.items():
                    pads = [(0, dh), (0, dw)] + [(0, 0)] * (image.ndim - 2)
                    streams[key] = np.pad(image, pads, mode='symmetric')
                h, w = h + dh, w + dw

        size = self.PATCH_SIZE
        if h % size or w % size:
            raise ValueError(f'{name}: image size {(h, w)} must be divisible by {size}')
        if self.crop is None:
            return streams
        crop_h, crop_w = self.crop
        if crop_h > h or crop_w > w:
            raise ValueError(f'{name}: crop {self.crop} exceeds image size {(h, w)}')
        rows, cols = (h - crop_h) // size, (w - crop_w) // size
        top = (random.randint(0, rows) if self.if_train else rows // 2) * size
        left = (random.randint(0, cols) if self.if_train else cols // 2) * size
        return {k: v[top:top + crop_h, left:left + crop_w] for k, v in streams.items()}

    def _augmentation_code(self):
        k = 2 if self.if_flip and random.random() < 0.5 else 0
        if self.if_rot and random.random() < 0.5:
            k += random.choice((3, 2, 1))
        return k % 4

    def __getitem__(self, idx):
        path = self.lq_files[idx]
        streams = dict(lq=self._read(path), seg=self._read(self.seg_path / path.name, mask=True))
        if self.gt_path is not None:
            streams['gt'] = self._read(self.gt_path / path.name)
        streams = self._crop_streams(streams, path.name)
        k = self._augmentation_code()
        sample = dict(
            lq=_totensor(streams['lq']),
            seg=torch.from_numpy(np.ascontiguousarray(streams['seg'])),
            name=path.stem,
            idx=idx,
        )
        if self.if_train and (self.if_flip or self.if_rot):
            sample['aug_code'] = torch.tensor(k, dtype=torch.long)
        if 'gt' in streams:
            sample['gt'] = _totensor(np.rot90(streams['gt'], k))
        return sample

    def __len__(self):
        return len(self.lq_files)


class REF_SMMDataset(Dataset):
    def __init__(self, gt_path, lq_path, seg_path, ref_path, reflq_path, if_train, max_num=-1, start_idx=0, aug=None, center_crop=None, padding=None):
        super().__init__()

        self.opts_aug = aug['opts'] if (aug is not None) else None
        self.opts_center_crop = center_crop['opts'] if ((center_crop is not None) and center_crop['if_crop']) else None
        self.opts_padding = padding['opts'] if ((padding is not None) and padding['if_pad']) else None
        self.if_patch_matching = aug['if_patches'] if (aug is not None) else False

        self.gt_path = Path(gt_path) if gt_path is not None else None
        self.lq_path = Path(lq_path)
        self.seg_path = Path(seg_path)
        self.ref_path = Path(ref_path)
        self.reflq_path = Path(reflq_path)
        self.if_train = if_train

        self.data_info = dict(
            gt_path=[],
            lq_path=[],
            seg_path=[],
            ref_path=[],
            reflq_path=[],
            idx=[],
            name=[],
        )

        lq_lst = sorted(list(self.lq_path.glob('*.png')))
        if max_num != -1:
            lq_lst = lq_lst[start_idx:start_idx + max_num]
        else:
            lq_lst = lq_lst[start_idx:]
        self.im_num = len(lq_lst)

        for idx, lq_path in enumerate(lq_lst):
            name = lq_path.stem
            gt_path = self.gt_path / (name + '.png') if self.gt_path is not None else None
            seg_path = self.seg_path / (name + '.png') if self.gt_path is not None else None
            ref_path = self.ref_path / (name + '.png') if self.gt_path is not None else None
            reflq_path = self.reflq_path / (name + '.png') if self.gt_path is not None else None
            self.data_info['idx'].append(idx)
            self.data_info['gt_path'].append(gt_path)
            self.data_info['lq_path'].append(lq_path)
            self.data_info['seg_path'].append(seg_path)
            self.data_info['ref_path'].append(ref_path)
            self.data_info['reflq_path'].append(reflq_path)
            self.data_info['name'].append(name)

    @staticmethod
    def _read_img(img_path):
        img_np = cv2.imread(str(img_path))
        return img_np

    @staticmethod
    def _read_seg(seg_path):
        seg_np = cv2.imread(str(seg_path),0)
        return seg_np

    @staticmethod
    def _paired_random_crop(img_gts, img_lqs, img_ref, img_reflq, h_patch, w_patch, if_center=False, if_patch_matching=True):
        if not isinstance(img_gts, list):
            img_gts = [img_gts]
        if not isinstance(img_lqs, list):
            img_lqs = [img_lqs]
        if not isinstance(img_ref, list):
            img_ref = [img_ref]
        if not isinstance(img_reflq, list):
            img_reflq = [img_reflq]

        h_lq, w_lq, _ = img_lqs[0].shape
        h_gt, w_gt, _ = img_gts[0].shape

        if not (h_lq >= h_patch) and (w_lq >= w_patch):
            img_lqs = cv2.copyMakeBorder(img_lqs,0,h_lq-h_patch,0,w_lq-w_patch,cv2.BORDER_CONSTANT, value=(0,0,0))
        if not (h_gt >= h_patch) and (w_gt >= w_patch):
            img_gts = cv2.copyMakeBorder(img_gts,0,h_gt-h_patch,0,w_gt-w_patch,cv2.BORDER_CONSTANT, value=(0,0,0))

        if if_center:
            if not if_patch_matching:
                top_idx = (h_lq - h_patch) // 2
                left_idx = (w_lq - w_patch) // 2
            else:
                top_idx = (h_lq - h_patch) // 2 // h_patch * h_patch
                left_idx = (w_lq - w_patch) // 2 // w_patch * w_patch
        else:
            if if_patch_matching:
                top_idx = random.randint(0, h_lq  - h_lq % h_patch - 1) // h_patch * h_patch
                left_idx = random.randint(0, w_lq - w_lq % w_patch - 1) // w_patch * w_patch
            else:
                top_idx = random.randint(0, h_lq-h_patch)
                left_idx = random.randint(0, w_lq-w_patch)

        img_lqs = [
            v[top_idx:top_idx + h_patch, left_idx:left_idx + w_patch, ...]
            for v in img_lqs
        ]
        img_gts = [
            v[top_idx:top_idx + h_patch, left_idx:left_idx + w_patch, ...]
            for v in img_gts
        ]

        img_ref = [
            v[top_idx:top_idx + h_patch, left_idx:left_idx + w_patch, ...]
            for v in img_ref
        ]
        img_reflq = [
            v[top_idx:top_idx + h_patch, left_idx:left_idx + w_patch, ...]
            for v in img_reflq
        ]

        if len(img_gts) == 1:
            img_gts = img_gts[0]
        if len(img_lqs) == 1:
            img_lqs = img_lqs[0]
        if len(img_ref) == 1:
            img_ref = img_ref[0]
        if len(img_reflq) == 1:
            img_reflq = img_reflq[0]
        return img_gts, img_lqs, img_ref, img_reflq

    @staticmethod
    def _paired_random_crop_refOthersize(img_gts, img_lqs, img_ref, img_reflq, h_patch, w_patch, h_ref, w_ref, if_center=False,):
        if not isinstance(img_gts, list):
            img_gts = [img_gts]
        if not isinstance(img_lqs, list):
            img_lqs = [img_lqs]
        if not isinstance(img_ref, list):
            img_ref = [img_ref]
        if not isinstance(img_reflq, list):
            img_reflq = [img_reflq]

        h_lq, w_lq, _ = img_lqs[0].shape
        h_gt, w_gt, _ = img_gts[0].shape

        assert (h_gt >= h_patch) and (w_gt >= w_patch), 'TARGET PATCH SIZE IS LARGER THAN THE IMAGE SIZE!'

        if if_center:
            top_idx = h_lq // 2
            left_idx = w_lq // 2
            top_ref = top_idx
            left_ref = left_idx
        else:
            top_idx = random.randint(h_patch//2, h_lq-h_patch//2)
            left_idx = random.randint(w_patch//2, w_lq-w_patch//2)
            top_ref = min(max(top_idx, h_ref//2), h_lq-h_ref//2)
            left_ref = min(max(left_idx, w_ref//2), w_lq-w_ref//2)

        img_lqs = [
            v[top_idx-h_patch//2 : top_idx+h_patch//2, left_idx-w_patch//2 : left_idx+w_patch//2, ...]
            for v in img_lqs
        ]
        img_gts = [
            v[top_idx-h_patch//2 : top_idx+h_patch//2, left_idx-w_patch//2 : left_idx+w_patch//2, ...]
            for v in img_gts
        ]

        img_ref = [
            v[top_ref-h_ref//2 : top_ref+h_ref//2, left_ref-w_ref//2 : left_ref+w_ref//2, ...]
            for v in img_ref
        ]
        img_reflq = [
            v[top_ref-h_ref//2 : top_ref+h_ref//2, left_ref-w_ref//2 : left_ref+w_ref//2, ...]
            for v in img_reflq
        ]

        if len(img_gts) == 1:
            img_gts = img_gts[0]
        if len(img_lqs) == 1:
            img_lqs = img_lqs[0]
        if len(img_ref) == 1:
            img_ref = img_ref[0]
        if len(img_reflq) == 1:
            img_reflq = img_reflq[0]
        return img_gts, img_lqs, img_ref, img_reflq

    def __getitem__(self, idx):
        gt_path = self.data_info['gt_path'][idx]
        img_gt = self._read_img(gt_path) if gt_path is not None else None
        img_lq = self._read_img(self.data_info['lq_path'][idx])
        img_ref = self._read_img(self.data_info['ref_path'][idx])
        img_reflq = self._read_img(self.data_info['reflq_path'][idx])

        if self.if_train:
            assert img_gt is not None, 'NO SUPERVISION!'

            if 'h_ref' in self.opts_aug.keys():
                img_gt, img_lq, img_ref, img_reflq = self._paired_random_crop_refOthersize(
                    img_gt, img_lq, img_ref, img_reflq, self.opts_aug['gt_h'], self.opts_aug['gt_w'], self.opts_aug['h_ref'], self.opts_aug['w_ref'], if_center=False,)
            else:
                img_gt, img_lq, img_ref, img_reflq = self._paired_random_crop(
                    img_gt, img_lq, img_ref, img_reflq, self.opts_aug['gt_h'], self.opts_aug['gt_w'], if_center=False, if_patch_matching=self.if_patch_matching,)

            img_lst = [img_lq, img_gt, img_ref, img_reflq]
            img_lst = _augment(
                img_lst, self.opts_aug['if_flip'], self.opts_aug['if_rot'],
            )
            img_lq, img_gt, img_ref, img_reflq = img_lst[:]

        else:
            if self.opts_center_crop is not None:
                h, w, _ = img_gt.shape
                if h >= self.opts_center_crop['h'] and w >= self.opts_center_crop['w']:
                    if gt_path is not None:
                        if 'h_ref' in self.opts_center_crop.keys():
                            img_gt, img_lq, img_ref, img_reflq = self._paired_random_crop_refOthersize(
                                img_gt, img_lq, img_ref, img_reflq, self.opts_center_crop['h'], self.opts_center_crop['w'], self.opts_center_crop['h_ref'], self.opts_center_crop['w_ref'], if_center=True, )
                        else:
                            img_gt, img_lq, img_ref, img_reflq = self._paired_random_crop(
                            img_gt, img_lq, img_ref, img_reflq, self.opts_center_crop['h'], self.opts_center_crop['w'], if_center=True, if_patch_matching=self.if_patch_matching, )
                    else:
                        assert True,'train path is none'

            if self.opts_padding is not None:
                h, w, _ = img_gt.shape
                h_ = int(np.ceil(h / self.opts_padding['mul']) * self.opts_padding['mul'])
                w_ = int(np.ceil(w / self.opts_padding['mul']) * self.opts_padding['mul'])
                dh = h_ - h if h_ > h else 0
                dw = w_ - w if w_ > w else 0
                img_lq = np.pad(img_lq, ((dh // 2, dh - dh // 2), (dw // 2, dw - dw // 2), (0, 0)), mode='symmetric')

        img_lst = [img_lq, img_gt, img_ref, img_reflq] if img_gt is not None else [img_lq]
        img_lst = _totensor(img_lst)

        gt = img_lst[1] if img_gt is not None else -1
        ref = img_lst[2]
        reflq = img_lst[3]

        return dict(
            lq=img_lst[0],
            gt=gt,
            ref=ref,
            reflq=reflq,
            name=self.data_info['name'][idx],
            idx=self.data_info['idx'][idx],
        )

    def __len__(self):
        return self.im_num


class REFDataset(Dataset):
    def __init__(self, gt_path, lq_path, ref_path, reflq_path, if_train, max_num=-1, start_idx=0, aug=None, center_crop=None, padding=None):
        super().__init__()

        self.opts_aug = aug['opts'] if (aug is not None) else None
        self.opts_center_crop = center_crop['opts'] if ((center_crop is not None) and center_crop['if_crop']) else None
        self.opts_padding = padding['opts'] if ((padding is not None) and padding['if_pad']) else None
        self.if_patch_matching = aug['if_patches'] if (aug is not None) else False

        self.gt_path = Path(gt_path) if gt_path is not None else None
        self.lq_path = Path(lq_path)
        self.ref_path = Path(ref_path)
        self.reflq_path = Path(reflq_path)
        self.if_train = if_train

        self.data_info = dict(
            gt_path=[],
            lq_path=[],
            ref_path=[],
            reflq_path=[],
            idx=[],
            name=[],
        )

        lq_lst = sorted(list(self.lq_path.glob('*.png')))
        if max_num != -1:
            lq_lst = lq_lst[start_idx:start_idx + max_num]
        else:
            lq_lst = lq_lst[start_idx:]
        self.im_num = len(lq_lst)

        for idx, lq_path in enumerate(lq_lst):
            name = lq_path.stem
            gt_path = self.gt_path / (name + '.png') if self.gt_path is not None else None
            ref_path = self.ref_path / (name + '.png') if self.gt_path is not None else None
            reflq_path = self.reflq_path / (name + '.png') if self.gt_path is not None else None
            self.data_info['idx'].append(idx)
            self.data_info['gt_path'].append(gt_path)
            self.data_info['lq_path'].append(lq_path)
            self.data_info['ref_path'].append(ref_path)
            self.data_info['reflq_path'].append(reflq_path)
            self.data_info['name'].append(name)

    @staticmethod
    def _read_img(img_path):
        img_np = cv2.imread(str(img_path))
        return img_np

    @staticmethod
    def _paired_random_crop(img_gts, img_lqs, img_ref, img_reflq, h_patch, w_patch, if_center=False, if_patch_matching=True):
        if not isinstance(img_gts, list):
            img_gts = [img_gts]
        if not isinstance(img_lqs, list):
            img_lqs = [img_lqs]
        if not isinstance(img_ref, list):
            img_ref = [img_ref]
        if not isinstance(img_reflq, list):
            img_reflq = [img_reflq]

        h_lq, w_lq, _ = img_lqs[0].shape
        h_gt, w_gt, _ = img_gts[0].shape

        if if_center:
            if not if_patch_matching:
                top_idx = (h_lq - h_patch) // 2
                left_idx = (w_lq - w_patch) // 2
            else:
                top_idx = (h_lq - h_patch) // 2 // h_patch * h_patch
                left_idx = (w_lq - w_patch) // 2 // w_patch * w_patch
        else:
            if if_patch_matching:
                top_idx = random.randint(0, h_lq  - h_lq % h_patch - 1) // h_patch * h_patch
                left_idx = random.randint(0, w_lq - w_lq % w_patch - 1) // w_patch * w_patch
            else:
                top_idx = random.randint(0, h_lq-h_patch)
                left_idx = random.randint(0, w_lq-w_patch)

        img_lqs = [
            v[top_idx:top_idx + h_patch, left_idx:left_idx + w_patch, ...]
            for v in img_lqs
        ]
        img_gts = [
            v[top_idx:top_idx + h_patch, left_idx:left_idx + w_patch, ...]
            for v in img_gts
        ]

        img_ref = [
            v[top_idx:top_idx + h_patch, left_idx:left_idx + w_patch, ...]
            for v in img_ref
        ]
        img_reflq = [
            v[top_idx:top_idx + h_patch, left_idx:left_idx + w_patch, ...]
            for v in img_reflq
        ]

        if len(img_gts) == 1:
            img_gts = img_gts[0]
        if len(img_lqs) == 1:
            img_lqs = img_lqs[0]
        if len(img_ref) == 1:
            img_ref = img_ref[0]
        if len(img_reflq) == 1:
            img_reflq = img_reflq[0]

        return img_gts, img_lqs, img_ref, img_reflq

    @staticmethod
    def _paired_random_crop_refOthersize(img_gts, img_lqs, img_ref, img_reflq, h_patch, w_patch, h_ref, w_ref, if_center=False,):
        if not isinstance(img_gts, list):
            img_gts = [img_gts]
        if not isinstance(img_lqs, list):
            img_lqs = [img_lqs]
        if not isinstance(img_ref, list):
            img_ref = [img_ref]
        if not isinstance(img_reflq, list):
            img_reflq = [img_reflq]

        h_lq, w_lq, _ = img_lqs[0].shape
        h_gt, w_gt, _ = img_gts[0].shape

        assert (h_gt >= h_patch) and (w_gt >= w_patch), 'TARGET PATCH SIZE IS LARGER THAN THE IMAGE SIZE!'

        if if_center:
            top_idx = h_lq // 2
            left_idx = w_lq // 2
            top_ref = top_idx
            left_ref = left_idx
        else:
            top_idx = random.randint(h_patch//2, h_lq-h_patch//2)
            left_idx = random.randint(w_patch//2, w_lq-w_patch//2)
            top_ref = min(max(top_idx, h_ref//2), h_lq-h_ref//2)
            left_ref = min(max(left_idx, w_ref//2), w_lq-w_ref//2)

        img_lqs = [
            v[top_idx-h_patch//2 : top_idx+h_patch//2, left_idx-w_patch//2 : left_idx+w_patch//2, ...]
            for v in img_lqs
        ]
        img_gts = [
            v[top_idx-h_patch//2 : top_idx+h_patch//2, left_idx-w_patch//2 : left_idx+w_patch//2, ...]
            for v in img_gts
        ]

        img_ref = [
            v[top_ref-h_ref//2 : top_ref+h_ref//2, left_ref-w_ref//2 : left_ref+w_ref//2, ...]
            for v in img_ref
        ]
        img_reflq = [
            v[top_ref-h_ref//2 : top_ref+h_ref//2, left_ref-w_ref//2 : left_ref+w_ref//2, ...]
            for v in img_reflq
        ]

        if len(img_gts) == 1:
            img_gts = img_gts[0]
        if len(img_lqs) == 1:
            img_lqs = img_lqs[0]
        if len(img_ref) == 1:
            img_ref = img_ref[0]
        if len(img_reflq) == 1:
            img_reflq = img_reflq[0]
        return img_gts, img_lqs, img_ref, img_reflq

    def __getitem__(self, idx):
        gt_path = self.data_info['gt_path'][idx]
        img_gt = self._read_img(gt_path) if gt_path is not None else None
        img_lq = self._read_img(self.data_info['lq_path'][idx])
        img_ref = self._read_img(self.data_info['ref_path'][idx])
        img_reflq = self._read_img(self.data_info['reflq_path'][idx])

        if self.if_train:
            assert img_gt is not None, 'NO SUPERVISION!'

            if 'h_ref' in self.opts_aug.keys():
                img_gt, img_lq, img_ref, img_reflq = self._paired_random_crop_refOthersize(
                    img_gt, img_lq, img_ref, img_reflq, self.opts_aug['gt_h'], self.opts_aug['gt_w'], self.opts_aug['h_ref'], self.opts_aug['w_ref'], if_center=False,)
            else:
                img_gt, img_lq, img_ref, img_reflq = self._paired_random_crop(
                    img_gt, img_lq, img_ref, img_reflq, self.opts_aug['gt_h'], self.opts_aug['gt_w'], if_center=False, if_patch_matching=self.if_patch_matching,)

            img_lst = [img_lq, img_gt, img_ref, img_reflq]
            img_lst = _augment(
                img_lst, self.opts_aug['if_flip'], self.opts_aug['if_rot'],
            )
            img_lq, img_gt, img_ref, img_reflq = img_lst[:]

        else:
            if self.opts_center_crop is not None:
                h, w, _ = img_gt.shape
                if h >= self.opts_center_crop['h'] and w >= self.opts_center_crop['w']:
                    if gt_path is not None:
                        if 'h_ref' in self.opts_center_crop.keys():
                            img_gt, img_lq, img_ref, img_reflq = self._paired_random_crop_refOthersize(
                                img_gt, img_lq, img_ref, img_reflq, self.opts_center_crop['h'], self.opts_center_crop['w'], self.opts_center_crop['h_ref'], self.opts_center_crop['w_ref'], if_center=True, )
                        else:
                            img_gt, img_lq, img_ref, img_reflq = self._paired_random_crop(
                            img_gt, img_lq, img_ref, img_reflq, self.opts_center_crop['h'], self.opts_center_crop['w'], if_center=True, if_patch_matching=self.if_patch_matching, )
                    else:
                        assert True,'train path is none'
                else:
                    h_lq, w_lq, _ = img_lq.shape
                    h_gt, w_gt, _ = img_gt.shape
                    img_lq = cv2.copyMakeBorder(img_lq, 0, self.opts_center_crop['h']-h_lq, 0, self.opts_center_crop['w']-w_lq, cv2.BORDER_CONSTANT,value=(0, 0, 0))
                    img_gt = cv2.copyMakeBorder(img_gt, 0, self.opts_center_crop['h']-h_gt, 0, self.opts_center_crop['w']-w_gt, cv2.BORDER_CONSTANT,value=(0, 0, 0))

            if self.opts_padding is not None:
                h, w, _ = img_gt.shape
                h_ = int(np.ceil(h / self.opts_padding['mul']) * self.opts_padding['mul'])
                w_ = int(np.ceil(w / self.opts_padding['mul']) * self.opts_padding['mul'])
                dh = h_ - h if h_ > h else 0
                dw = w_ - w if w_ > w else 0
                img_lq = np.pad(img_lq, ((dh // 2, dh - dh // 2), (dw // 2, dw - dw // 2), (0, 0)), mode='symmetric')

        img_lst = [img_lq, img_gt, img_ref, img_reflq] if img_gt is not None else [img_lq]
        img_lst = _totensor(img_lst)

        gt = img_lst[1] if img_gt is not None else -1
        ref = img_lst[2]
        reflq = img_lst[3]

        return dict(
            lq=img_lst[0],
            gt=gt,
            ref=ref,
            reflq=reflq,
            name=self.data_info['name'][idx],
            idx=self.data_info['idx'][idx],
        )

    def __len__(self):
        return self.im_num
