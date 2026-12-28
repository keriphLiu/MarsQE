from collections import OrderedDict

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as tmp
from torchvision.models import vgg as vgg
import torch.nn.functional as F
import cv2


def init_dist(local_rank=0, backend='nccl'):
    tmp.set_start_method('spawn')
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=backend)

loss_lst = ['CharbonnierLoss', 'CrossEntropyLoss', 'GANLoss', 'RelativisticGANLoss', 'VGGLoss', 'MSELoss', 'MAELoss', 'MY_VGGLoss',
            'GW_LOSS', 'PDist_Loss' ]


def return_loss_func(name, opts):
    assert (name in loss_lst), 'NOT SUPPORTED YET!'
    loss_func_cls = globals()[name]
    return loss_func_cls(**opts)


class GW_LOSS(nn.Module):
    def __init__(self,reduction='mean'):
        super().__init__()
        self.loss = nn.MSELoss(reduction=reduction)

    def forward(self, inp, ref):
        sobel_x = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        sobel_y = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
        b, c, w, h = inp.shape
        sobel_x = torch.FloatTensor(sobel_x).expand(c, 1, 3, 3)
        sobel_y = torch.FloatTensor(sobel_y).expand(c, 1, 3, 3)
        sobel_x = sobel_x.type_as(inp)
        sobel_y = sobel_y.type_as(inp)
        weight_x = nn.Parameter(data=sobel_x, requires_grad=False)
        weight_y = nn.Parameter(data=sobel_y, requires_grad=False)
        Ix1 = F.conv2d(inp, weight_x, stride=1, padding=1, groups=c)
        Ix2 = F.conv2d(ref, weight_x, stride=1, padding=1, groups=c)
        Iy1 = F.conv2d(inp, weight_y, stride=1, padding=1, groups=c)
        Iy2 = F.conv2d(ref, weight_y, stride=1, padding=1, groups=c)
        dx = torch.abs(Ix1 - Ix2)
        dy = torch.abs(Iy1 - Iy2)
        loss = (1 + 4 * dx) * (1 + 4 * dy) * torch.abs(inp - ref)
        return torch.mean(loss)


class MY_VGGLoss(nn.Module):
    def __init__(self,reduction='mean'):
        super().__init__()
        vggnet = vgg.vgg16(pretrained=True).to('cuda')
        self.model = torch.nn.Sequential(*list(vggnet.features)[:31]).eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.model.to('cuda')
        self.loss = nn.MSELoss(reduction=reduction)

    def forward(self, inp, ref):
        n, c, w, h = inp.shape
        kernel = 64
        stride = 8
        L_h = ((h - kernel) // stride + 1)
        L_w = ((w - kernel) // stride + 1)
        L = L_h * L_w
        UnFold_func = nn.Unfold((kernel, kernel), stride = stride)

        ref_unfold = UnFold_func(ref)
        ref_unfold = ref_unfold.contiguous().view(n,c,-1,L).permute(0,3,1,2).contiguous().view(n*L,c,kernel,kernel)
        ref_feature = self.model(ref_unfold)

        inp_unfold = UnFold_func(inp)
        inp_unfold = inp_unfold.contiguous().view(n,c,-1,L).permute(0,3,1,2).contiguous().view(n*L,c,kernel,kernel)
        inp_feature = self.model(inp_unfold)

        dif_feature = torch.abs(ref_feature - inp_feature)
        dif_feature = torch.sum(dif_feature,dim=[1,2,3])
        dif_feature = dif_feature.view(n,-1,L_h,L_w)
        dif_feature = nn.Upsample(size=(w, h), mode="bilinear", align_corners=True)(dif_feature)

        loss = torch.exp(0.004 * dif_feature) * torch.abs(inp - ref)
        return torch.mean(loss)


class CrossEntropyLoss(nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.loss = nn.CrossEntropyLoss(reduction=reduction)

    def forward(self, inp, tar):
        return self.loss(inp, tar)


class PDist_Loss(nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.loss = nn.PairwiseDistance(p=2)

    def forward(self, inp, ref):
        return self.loss(inp, ref)


class MSELoss(nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.loss = nn.MSELoss(reduction=reduction)

    def forward(self, inp, ref):
        return self.loss(inp, ref)


class MAELoss(nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.loss = nn.L1Loss(reduction=reduction)

    def forward(self, inp, ref):
        return self.loss(inp, ref)


class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, inp, ref):
        assert len(inp.shape) <= 4, 'NOT SUPPORTED INPUT SHAPE!'
        if len(inp.shape) < 3:
            inp = inp.unsqueeze(0)
        n = inp.shape[0]
        diff = [torch.add(inp[k], -ref[k]) for k in range(n)]
        error = [torch.sqrt(diff[k] * diff[k] + self.eps) for k in range(n)]
        loss = torch.mean(torch.stack([torch.mean(error[k]) for k in range(n)]))
        return loss


class GANLoss(nn.Module):
    def __init__(self, real_label_val=1.0, fake_label_val=0.0):
        super().__init__()

        self.real_label_val = real_label_val
        self.fake_label_val = fake_label_val
        self.loss = nn.BCEWithLogitsLoss(reduction='mean')

    def forward(self, input_t, if_real):
        target_val = (self.real_label_val if if_real else self.fake_label_val)
        target_label = input_t.new_ones(input_t.size()) * target_val
        loss = self.loss(input_t, target_label)
        return loss


class RelativisticGANLoss(nn.Module):
    def __init__(self, real_label_val=1., fake_label_val=0.):
        super().__init__()

        self.gan_loss = GANLoss(real_label_val, fake_label_val)

    def forward(self, dis, ref, inp, weight=1., mode='gen'):
        assert mode in ['gen', 'dis'], 'NOT SUPPORTED MODE!'
        if mode == 'gen':
            real_pred = dis(ref).detach()
            fake_pred = dis(inp)
            loss_real = self.gan_loss(real_pred - torch.mean(fake_pred), False)
            loss_fake = self.gan_loss(fake_pred - torch.mean(real_pred), True)
            loss = (loss_real * 0.5 + loss_fake * 0.5) * weight
            loss.backward(retain_graph=True)

            loss_real_item = loss_real.item()
            loss_fake_item = loss_fake.item()
            loss_tot_item = (loss_real_item + loss_fake_item) / 2.
            return loss_tot_item, loss_real_item, loss_fake_item

        elif mode == 'dis':
            fake_pred_d = dis(inp.detach()).detach()
            real_pred = dis(ref)
            loss_real = self.gan_loss(real_pred - torch.mean(fake_pred_d), True)
            loss_real_item = loss_real.item()
            loss_real *= 0.5 * weight
            loss_real.backward(retain_graph=True)

            fake_pred = dis(inp.detach())
            real_pred_d = real_pred.detach()
            loss_fake = self.gan_loss(fake_pred - torch.mean(real_pred_d), False)
            loss_fake_item = loss_fake.item()
            loss_fake *= 0.5 * weight
            loss_fake.backward(retain_graph=True)

            loss_tot_item = (loss_real_item + loss_fake_item) / 2.
            return loss_tot_item, loss_real_item, loss_fake_item


class _VGGFeatureExtractor(nn.Module):
    def __init__(
            self,
            layer_name_list,
            vgg_type='vgg19',
            use_input_norm=True,
            requires_grad=False,
            remove_pooling=False,
            pooling_stride=2
    ):
        super().__init__()

        names = {
            'vgg11': [
                'conv1_1', 'relu1_1', 'pool1', 'conv2_1', 'relu2_1', 'pool2',
                'conv3_1', 'relu3_1', 'conv3_2', 'relu3_2', 'pool3', 'conv4_1',
                'relu4_1', 'conv4_2', 'relu4_2', 'pool4', 'conv5_1', 'relu5_1',
                'conv5_2', 'relu5_2', 'pool5'
            ],
            'vgg13': [
                'conv1_1', 'relu1_1', 'conv1_2', 'relu1_2', 'pool1', 'conv2_1',
                'relu2_1', 'conv2_2', 'relu2_2', 'pool2', 'conv3_1', 'relu3_1',
                'conv3_2', 'relu3_2', 'pool3', 'conv4_1', 'relu4_1', 'conv4_2',
                'relu4_2', 'pool4', 'conv5_1', 'relu5_1', 'conv5_2', 'relu5_2', 'pool5'
            ],
            'vgg16': [
                'conv1_1', 'relu1_1', 'conv1_2', 'relu1_2', 'pool1', 'conv2_1',
                'relu2_1', 'conv2_2', 'relu2_2', 'pool2', 'conv3_1', 'relu3_1',
                'conv3_2', 'relu3_2', 'conv3_3', 'relu3_3', 'pool3', 'conv4_1',
                'relu4_1', 'conv4_2', 'relu4_2', 'conv4_3', 'relu4_3', 'pool4',
                'conv5_1', 'relu5_1', 'conv5_2', 'relu5_2', 'conv5_3', 'relu5_3',
                'pool5'
            ],
            'vgg19': [
                'conv1_1', 'relu1_1', 'conv1_2', 'relu1_2', 'pool1',
                'conv2_1', 'relu2_1', 'conv2_2', 'relu2_2', 'pool2',
                'conv3_1', 'relu3_1', 'conv3_2', 'relu3_2', 'conv3_3', 'relu3_3', 'conv3_4', 'relu3_4', 'pool3',
                'conv4_1', 'relu4_1', 'conv4_2', 'relu4_2', 'conv4_3', 'relu4_3', 'conv4_4', 'relu4_4', 'pool4',
                'conv5_1', 'relu5_1', 'conv5_2', 'relu5_2', 'conv5_3', 'relu5_3', 'conv5_4', 'relu5_4', 'pool5'
            ],
        }

        self.layer_name_list = layer_name_list
        self.use_input_norm = use_input_norm

        self.names = names[vgg_type]
        if 'bn' in vgg_type:
            self.names = self.insert_bn(self.names)

        max_idx = 0
        for v in layer_name_list:
            idx = self.names.index(v)
            if idx > max_idx:
                max_idx = idx
        vgg_net = getattr(vgg, vgg_type)(pretrained=True)
        features = vgg_net.features[:max_idx + 1]

        modified_net = OrderedDict()
        for k, v in zip(self.names, features):
            if 'pool' in k:
                if remove_pooling:
                    continue
                else:
                    modified_net[k] = nn.MaxPool2d(
                        kernel_size=2, stride=pooling_stride)
            else:
                modified_net[k] = v

        self.vgg_net = nn.Sequential(modified_net)

        if not requires_grad:
            self.vgg_net.eval()
            for param in self.parameters():
                param.requires_grad = False
        else:
            self.vgg_net.train()
            for param in self.parameters():
                param.requires_grad = True

        if self.use_input_norm:
            self.register_buffer(
                'mean',
                torch.Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer(
                'std',
                torch.Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def insert_bn(names):
        names_bn = []
        for name in names:
            names_bn.append(name)
            if 'conv' in name:
                position = name.replace('conv', '')
                names_bn.append('bn' + position)
        return names_bn

    def forward(self, x):
        if self.use_input_norm:
            x = (x - self.mean) / self.std

        output = {}
        for key, layer in self.vgg_net._modules.items():
            x = layer(x)
            if key in self.layer_name_list:
                output[key] = x.clone()
        return output


class VGGLoss(nn.Module):
    def __init__(
            self,
            vgg_type='vgg19',
            layer_weights=None,
            use_input_norm=True,
            perceptual_weight=1.,
            style_weight=0.,
    ):
        super().__init__()

        if layer_weights is None:
            layer_weights = {'conv5_4': 1.0}
        self.perceptual_weight = perceptual_weight
        self.style_weight = style_weight

        self.layer_weights = layer_weights

        self.vgg = _VGGFeatureExtractor(
            layer_name_list=list(
                layer_weights.keys()
            ),
            vgg_type=vgg_type,
            use_input_norm=use_input_norm
        )

        self.criterion = CharbonnierLoss()

    @staticmethod
    def _gram_mat(x):
        n, c, h, w = x.size()
        features = x.view(n, c, w * h)
        features_t = features.transpose(1, 2)
        gram = features.bmm(features_t) / (c * h * w)
        return gram

    def forward(self, inp, ref):
        x_features = self.vgg(inp)
        gt_features = self.vgg(ref.detach())

        percep_loss = 0
        if self.perceptual_weight > 0:
            for k in x_features.keys():
                percep_loss += self.criterion(
                    x_features[k], gt_features[k]
                ) * self.layer_weights[k]
            percep_loss *= self.perceptual_weight

        style_loss = 0
        if self.style_weight > 0:
            for k in x_features.keys():
                style_loss += self.criterion(
                    self._gram_mat(x_features[k]),
                    self._gram_mat(gt_features[k])
                ) * self.layer_weights[k]
            style_loss *= self.style_weight

        return percep_loss + style_loss

optim_lst = ['Adam']


def return_optimizer(name, params, opts):
    assert (name in optim_lst), 'NOT SUPPORTED YET!'
    if name == 'Adam':
        return torch.optim.Adam(params, **opts)

scheduler_lst = ['CosineAnnealingLR', 'CosineAnnealingWarmRestarts', 'MultiStepLR']


def return_scheduler(name, optim, opts):
    assert (name in scheduler_lst), 'NOT SUPPORTED YET!'
    if name == 'CosineAnnealingWarmRestarts':
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optim, **opts)
    elif name == 'CosineAnnealingLR':
        return torch.optim.lr_scheduler.CosineAnnealingLR(optim, **opts)
    elif name == 'MultiStepLR':
        return torch.optim.lr_scheduler.MultiStepLR(optim, **opts)
