import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import BaseNet
from .smm import build_smm, prepare_inputs


class ConvBlock(nn.Sequential):
    def __init__(self, nf):
        super().__init__(nn.Conv2d(nf, nf, 3, 1, 1), nn.ReLU(inplace=False))


class Encoder_stage1(nn.Module):
    def __init__(self, nf, n_blks=[1, 1, 1]):
        super(Encoder_stage1, self).__init__()

        self.blk_L1 = nn.Sequential(*[ConvBlock(nf) for _ in range(n_blks[0])])
        self.conv_L1 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)

        self.blk_L2 = nn.Sequential(*[ConvBlock(nf) for _ in range(n_blks[1])])
        self.conv_L2 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)

        self.blk_L3 = nn.Sequential(*[ConvBlock(nf) for _ in range(n_blks[2])])
        self.conv_L3 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)

    def forward(self, x):
        fea_L1 = self.blk_L1(x)
        fea_L2 = self.blk_L2(self.conv_L1(fea_L1))
        fea_L3 = self.blk_L3(self.conv_L2(fea_L2))
        out = self.conv_L3(fea_L3)

        return [fea_L1, fea_L2, fea_L3, out]


class TTmodule(nn.Module):
    def __init__(self, nf):
        super(TTmodule, self).__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels=nf, out_channels=nf // 2, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
            nn.ReLU(inplace=False),
            nn.Conv2d(in_channels=nf // 2, out_channels=nf, kernel_size=1, padding=0, stride=1,
                      groups=1, bias=True),
            nn.Sigmoid()
        )
        self.refconv = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_out = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)

    def forward(self, lr, ref):
        ref =self.refconv(ref)
        out = self.conv_out(lr + (ref - lr) * self.se(lr))
        return out


class Decoder_stage1(nn.Module):
    def __init__(self, nf, n_blks=[8, 4, 2], middle_num=2):
        super(Decoder_stage1, self).__init__()

        self.middle_conv = nn.Sequential(*[ConvBlock(nf) for _ in range(middle_num)])

        self.up_d3 = nn.Sequential(nn.Conv2d(nf, nf, 1, bias=False),)
        self.TT_d3 = TTmodule(nf)
        self.blk_d3 = nn.Sequential(*[ConvBlock(nf) for _ in range(n_blks[0])])

        self.up_d2 = nn.Sequential(nn.Conv2d(nf, nf, 1, bias=False),)
        self.TT_d2 = TTmodule(nf)
        self.blk_d2 = nn.Sequential(*[ConvBlock(nf) for _ in range(n_blks[1])])

        self.up_d1 = nn.Sequential(nn.Conv2d(nf, nf, 1, bias=False),)
        self.TT_d1 = TTmodule(nf)
        self.blk_d1 = nn.Sequential(*[ConvBlock(nf) for _ in range(n_blks[2])])

    def forward(self, lr_l, warp_ref_l):
        fea_L4 = self.middle_conv(lr_l[3])

        fea_L4_up =  F.interpolate(self.up_d3(fea_L4), scale_factor=2, mode='bilinear', align_corners=False)
        fea_d3 = fea_L4_up + lr_l[2]
        fea_d3 = self.TT_d3(fea_d3, warp_ref_l[2])
        fea_d3 = self.blk_d3(fea_d3)

        fea_d3_up = F.interpolate(self.up_d2(fea_d3), scale_factor=2, mode='bilinear', align_corners=False)
        fea_d2 = fea_d3_up + lr_l[1]
        fea_d2 = self.TT_d2(fea_d2, warp_ref_l[1])
        fea_d2 = self.blk_d2(fea_d2)

        fea_d2_up = F.interpolate(self.up_d1(fea_d2), scale_factor=2, mode='bilinear', align_corners=False)
        fea_d1 = fea_d2_up + lr_l[0]
        fea_d1 = self.TT_d1(fea_d1, warp_ref_l[0])
        fea_d1 = self.blk_d1(fea_d1)

        return fea_d1


class SAM(nn.Module):
    def __init__(self, n_feat, kernel_size, bias):
        super(SAM, self).__init__()
        self.conv2 = nn.Conv2d(n_feat, 3, kernel_size, padding=(kernel_size // 2), bias=bias, stride=1)

    def forward(self, x, x_img):
        img = self.conv2(x) + x_img
        return img


class Network(nn.Module):
    def __init__(self, img_channel=3, width=64, num_nbr=1,
                 n_blks_enc_stage1=(4, 4, 4), n_blks_dec_stage1=(2, 2, 2), middle_num_stage1=4,
                 patch_size=128, smm=None):
        super().__init__()
        self.patch_size = patch_size
        self.smm = build_smm(smm, patch_size)
        self.num_nbr = num_nbr
        self.lr_block_size = [4, 4, 4]

        self.conv_in_stage1 = nn.Conv2d(img_channel, width, 3, 1, 1, bias=True)
        self.enc_stage1 = Encoder_stage1(nf=width, n_blks=n_blks_enc_stage1)
        self.dec_stage1 = Decoder_stage1(nf=width, n_blks=n_blks_dec_stage1, middle_num=middle_num_stage1)
        self.sam12 = SAM(width, kernel_size=1, bias=False)

    def bis(self, input, dim, index):
        views = [input.size(0)] + [1 if i != dim else -1 for i in range(1, len(input.size()))]
        expanse = list(input.size())
        expanse[0] = -1
        expanse[dim] = -1
        index = index.clone().view(views).expand(expanse)
        return torch.gather(input, dim, index)

    def search_org(self, lr, reflr, ks=3, pd=1, stride=1):
        batch, c, H, W = lr.size()
        _, _, Hr, Wr = reflr.size()

        reflr_unfold = F.unfold(reflr, kernel_size=(ks, ks), padding=0, stride=stride)

        lr_unfold = F.unfold(lr, kernel_size=(ks, ks), padding=0, stride=stride)
        lr_unfold = lr_unfold.permute(0, 2, 1)

        lr_unfold = F.normalize(lr_unfold, dim=2)
        reflr_unfold = F.normalize(reflr_unfold, dim=1)

        corr = torch.bmm(lr_unfold, reflr_unfold)
        corr = corr.view(batch, H//ks, W//ks, (Hr//ks)*(Wr//ks))
        sorted_corr, ind_l = torch.topk(corr, self.num_nbr, dim=-1, largest=True, sorted=True)

        return sorted_corr, ind_l

    def transfer(self, fea, index, soft_att, ks=3, pd=1, stride=1):
        scale = stride

        fea_unfold = F.unfold(fea, kernel_size=(ks, ks), padding=0, stride=stride)
        out_unfold = self.bis(fea_unfold, 2, index)
        divisor = torch.ones_like(out_unfold)

        _, Hi, Wi = index.size()
        out_fold = F.fold(out_unfold, output_size=(Hi*scale, Wi*scale), kernel_size=(ks, ks), padding=pd, stride=stride)
        divisor = F.fold(divisor, output_size=(Hi*scale, Wi*scale), kernel_size=(ks, ks), padding=pd, stride=stride)
        soft_att_resize = F.interpolate(soft_att, size=(Hi*scale, Wi*scale), mode='bilinear')
        out_fold = out_fold / divisor * soft_att_resize
        return out_fold

    def img2patches(self, im_lq):
        h_patch = w_patch = self.patch_size
        b, _, h, w = im_lq.shape
        p_x = w // w_patch
        p_y = h // h_patch
        patch_num = p_x * p_y
        patch_lst = []
        for n in range(patch_num):
            idn_x = n % p_x
            idn_y = n // p_x
            patch_lst.append(
                im_lq[:, :, idn_y * h_patch: (idn_y + 1) * h_patch, idn_x * w_patch: (idn_x + 1) * w_patch])
        return patch_lst

    def forward(self, inp_t, ref=None, ref_down=None, *, seg=None, aug_code=None, **_):
        inp_t, ref, ref_down = prepare_inputs(self.smm, inp_t, ref, ref_down, seg, aug_code)
        patches_lq = self.img2patches(inp_t)
        patches_ref = self.img2patches(ref)
        patches_reflq = self.img2patches(ref_down)
        patches_per_row = inp_t.shape[-1] // self.patch_size
        decoded_patches = []

        for patch_id, lq in enumerate(patches_lq):
            patch_lq = self.conv_in_stage1(lq)
            patch_ref = self.conv_in_stage1(patches_ref[patch_id])
            patch_ref_down = self.conv_in_stage1(patches_reflq[patch_id])

            fea_lq_l = self.enc_stage1(patch_lq)
            fea_ref_l = self.enc_stage1(patch_ref)
            fea_reflr_l = self.enc_stage1(patch_ref_down)

            warp_ref_l = []
            for depth in range(3):
                _, _, h, w = fea_lq_l[depth].size()

                sorted_corr, ind_l = self.search_org(fea_lq_l[depth], fea_reflr_l[depth],
                                                 ks=self.lr_block_size[depth], pd=0, stride=self.lr_block_size[depth])
                index_all = ind_l[:, :, :, 0]
                soft_att_all = sorted_corr[:, :, :, 0:1].permute(0, 3, 1, 2)
                warp_ref_patches = self.transfer(fea_ref_l[depth], index_all, soft_att_all,
                                                ks=self.lr_block_size[depth], pd=0, stride=self.lr_block_size[depth])

                warp_ref_l.append(warp_ref_patches)

            decoded_patches.append(self.dec_stage1(fea_lq_l, warp_ref_l))

        rows = [
            torch.cat(decoded_patches[i:i + patches_per_row], dim=3)
            for i in range(0, len(decoded_patches), patches_per_row)
        ]
        return self.sam12(torch.cat(rows, dim=2), inp_t)


class MarsQE(BaseNet):
    def __init__(self, opts_dict, if_train=False):
        self.net = dict(net=Network(**opts_dict['net']))
        super().__init__(opts_dict=opts_dict, if_train=if_train, infer_subnet='net')
