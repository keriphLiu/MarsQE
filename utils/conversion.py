import copy

import numpy as np
import cv2


def _float2uint8(im, if_time=True):
    im = copy.deepcopy(im)
    im = im.astype(np.float64)

    im = im * 255. if if_time else im
    im = im.round()
    im = im.clip(0, 255)
    im = im.astype(np.uint8)
    return im


def imread(im_path):
    im = cv2.imread(im_path)
    im = im.astype(np.uint8)
    return im


def tensor2im(t):
    t = t.cpu().detach().clone()

    im = t.numpy()[::-1, :, :]
    im = im.transpose(1, 2, 0)
    im = _float2uint8(im)
    return im


def rgb2bgr(im):
    nc = im.shape[-1]
    assert (nc == 1 or nc == 3), 'EXPECTED INPUT FORMAT: (..., C)!'

    im = copy.deepcopy(im)

    im = im[..., ::-1]
    return im


def bgr2rgb(im):
    nc = im.shape[-1]
    assert (nc == 1 or nc == 3), 'EXPECTED INPUT FORMAT: (..., C)!'

    im = copy.deepcopy(im)

    im = im[..., ::-1]
    return im

mat1 = np.array(
    [
        [65.481, 128.553, 24.966],
        [-37.797, -74.203, 112.],
        [112., -93.786, -18.214],
    ]
) / 225.

mat2 = np.linalg.inv(mat1)


def rgb2ycbcr(im):
    im = copy.deepcopy(im)
    im = im.astype(np.float64)

    im = im.dot(mat1.T)
    im[:, :, 0] += 16.
    im[:, :, [1, 2]] += 128.

    im = _float2uint8(im, if_time=False)
    return im


def bgr2ycbcr(im):
    im = copy.deepcopy(im)
    im = im.astype(np.float64)

    im = bgr2rgb(im)
    im = rgb2ycbcr(im)

    im = im.astype(np.uint8)
    return im


def ycbcr2rgb(im):
    im = copy.deepcopy(im)
    im = im.astype(np.float64)

    im[:, :, 0] -= 16.
    im[:, :, [1, 2]] -= 128.
    im = im.dot(mat2.T)

    im = _float2uint8(im, if_time=False)
    return im


def ycbcr2bgr(im):
    im = copy.deepcopy(im)
    im = im.astype(np.float64)

    im = ycbcr2rgb(im)
    im = rgb2bgr(im)

    im = im.astype(np.uint8)
    return im


def yuv420p2444p(y, u, v):
    assert y.shape[-1] == 1, 'EXPECTED INPUT FORMAT: (H W 1)!'

    y, u, v = copy.deepcopy(y), copy.deepcopy(u), copy.deepcopy(v)

    u_up = np.zeros(y.shape, dtype=np.uint8)
    v_up = np.zeros(y.shape, dtype=np.uint8)
    uh, uw = u.shape[:2]
    for ih in range(uh):
        h_top = ih * 2
        for iw in range(uw):
            w_left = iw * 2

            u_value = u[ih, iw, 0]
            v_value = v[ih, iw, 0]

            u_up[h_top, w_left, 0] = u_value
            u_up[h_top + 1, w_left, 0] = u_value
            u_up[h_top, w_left + 1, 0] = u_value
            u_up[h_top + 1, w_left + 1, 0] = u_value

            v_up[h_top, w_left, 0] = v_value
            v_up[h_top + 1, w_left, 0] = v_value
            v_up[h_top, w_left + 1, 0] = v_value
            v_up[h_top + 1, w_left + 1, 0] = v_value
    yuv444p_im = np.concatenate((y, u_up, v_up), axis=2)

    return yuv444p_im


def import_yuv(
        seq_path, h, w, tot_frm, yuv_type='420p', start_frm=0, only_y=True
):
    yuv_type_list = ['420p', '444p']
    assert yuv_type in yuv_type_list, 'NOT SUPPORTED YET!'

    hh = None
    ww = None
    if yuv_type == '420p':
        hh, ww = h // 2, w // 2
    elif yuv_type == '444p':
        hh, ww = h, w

    y_size, u_size, v_size = h * w, hh * ww, hh * ww
    blk_size = y_size + u_size + v_size

    y_seq = np.zeros((tot_frm, h, w), dtype=np.uint8)
    u_seq = None
    v_seq = None
    if not only_y:
        u_seq = np.zeros((tot_frm, hh, ww), dtype=np.uint8)
        v_seq = np.zeros((tot_frm, hh, ww), dtype=np.uint8)

    with open(seq_path, 'rb') as fp:
        for i in range(tot_frm):
            fp.seek(int(blk_size * (start_frm + i)), 0)
            y_frm = np.fromfile(fp, dtype=np.uint8, count=y_size).reshape(h, w)
            if only_y:
                y_seq[i, ...] = y_frm
            else:
                u_frm = np.fromfile(fp, dtype=np.uint8, count=u_size).reshape(hh, ww)
                v_frm = np.fromfile(fp, dtype=np.uint8, count=v_size).reshape(hh, ww)
                y_seq[i, ...], u_seq[i, ...], v_seq[i, ...] = y_frm, u_frm, v_frm

    if only_y:
        return y_seq
    else:
        return y_seq, u_seq, v_seq


def dict2str(input_dict, indent=0):
    msg = ''
    indent_msg = ' ' * indent
    for k, v in input_dict.items():
        if isinstance(v, dict):
            msg += indent_msg + k + ':[\n'
            msg += dict2str(v, indent + 2)
            msg += indent_msg + '  ]\n'
        else:
            msg += indent_msg + k + ': ' + str(v) + '\n'
    return msg
