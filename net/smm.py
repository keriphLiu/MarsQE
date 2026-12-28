import math
import platform
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.nn import functional as F


def _interpolate(a, b, weight):
    if a.device.type == "cpu" and platform.machine() == "arm64":
        values = torch.stack((b, a), dim=-1).reshape(-1, 1, 2)
        weights = torch.stack((weight, 1 - weight), dim=-1).expand(*a.shape, 2)
        return torch.bmm(values, weights.reshape(-1, 2, 1)).view_as(a)
    return (1 - weight) * a + weight * b


def _read_rgb(path, size):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[:2] != (size, size):
        raise ValueError(f"Expected a readable {size}x{size} reference patch at {path}")
    return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)


def _patches(x, size):
    b, c, h, w = x.shape
    return (x.reshape(b, c, h // size, size, w // size, size)
            .permute(0, 2, 4, 1, 3, 5).reshape(-1, c, size, size))


def _images(patches, grid):
    b, rows, cols = grid
    _, c, h, w = patches.shape
    return (patches.reshape(b, rows, cols, c, h, w)
            .permute(0, 3, 1, 4, 2, 5).reshape(b, c, rows * h, cols * w))


class OnlineSMM(nn.Module):
    def __init__(self, dict_root, quality, codec="jpeg", patch_size=128,
                 num_classes=4, radius=2, n_points=16, chunk_size=32):
        super().__init__()
        if min(patch_size, num_classes, radius, n_points, chunk_size) <= 0:
            raise ValueError("SMM sizes, radius and class count must be positive")
        self.patch_size = patch_size
        self.chunk_size = chunk_size
        self.n_points = n_points
        self.pad = math.ceil(radius)

        root = Path(dict_root).expanduser()
        if not root.is_absolute():
            root = Path(__file__).resolve().parents[1] / root
        raw, compressed, candidates = [], [], []
        self.names = []
        for label in range(num_classes):
            raw_dir = root / "raw" / str(label)
            low_dir = root / codec / quality / str(label)
            files = sorted(low_dir.glob("*.png"))
            if not files or {p.name for p in files} != {p.name for p in raw_dir.glob("*.png")}:
                raise ValueError(f"Expected nonempty, paired PNGs in {raw_dir} and {low_dir}")
            candidates.append(list(range(len(raw), len(raw) + len(files))))
            for path in files:
                raw.append(_read_rgb(raw_dir / path.name, patch_size))
                compressed.append(_read_rgb(path, patch_size))
                self.names.append(f"{label}/{path.name}")
        width = max(map(len, candidates))
        ids = [row + [row[-1]] * (width - len(row)) for row in candidates]
        self.register_buffer("candidate_ids", torch.tensor(ids), persistent=False)
        self.register_buffer("ref_dict", torch.stack(raw), persistent=False)
        self.register_buffer("ref_lq_dict", torch.stack(compressed), persistent=False)
        self.register_buffer("ref_lbp", None, persistent=False)

        self.offsets = []
        fractions = []
        axis = torch.arange(patch_size, dtype=torch.float64)
        for i in range(n_points):
            angle = 2 * math.pi * i / n_points
            dy = round(-radius * math.sin(angle), 5)
            dx = round(radius * math.cos(angle), 5)
            self.offsets.append((self.pad + math.floor(dy), self.pad + math.floor(dx)))
            fractions.append(torch.stack(((axis + dy).remainder(1), (axis + dx).remainder(1))))
        self.register_buffer("fractions", torch.stack(fractions), persistent=False)

    @staticmethod
    def _gray(rgb):
        r, g, b = rgb.int().unbind(1)
        return ((9798 * r + 19235 * g + 3735 * b + 16384) >> 15).double()

    def _lbp(self, rgb):
        gray = self._gray(rgb)
        size = self.patch_size
        padded = F.pad(gray, (self.pad, self.pad + 1, self.pad, self.pad + 1))
        ones = torch.zeros_like(gray, dtype=torch.long)
        changes = torch.zeros_like(ones)
        previous = None
        for i, (y, x) in enumerate(self.offsets):
            dy = self.fractions[i, 0, :, None]
            dx = self.fractions[i, 1, None, :]
            area = padded[:, y:y + size + 1, x:x + size + 1]
            rows = _interpolate(area[:, :, :-1], area[:, :, 1:], dx)
            sample = _interpolate(rows[:, :-1], rows[:, 1:], dy)
            bit = sample >= gray
            ones.add_(bit)
            if previous is not None:
                changes.add_(bit != previous)
            previous = bit
        codes = ones.masked_fill_(changes > 2, self.n_points + 1).flatten(1)
        hist = codes.new_zeros((len(rgb), self.n_points + 2))
        hist.scatter_add_(1, codes, torch.ones_like(codes))
        return hist.double() / (size * size)

    @torch.no_grad()
    def prepare(self):
        if self.ref_lbp is None:
            self.ref_lbp = torch.cat([self._lbp(x) for x in self.ref_lq_dict.split(self.chunk_size)])

    @staticmethod
    def _kl(p, q):
        valid = (p != 0) & (q != 0)
        ratio = p.masked_fill(~valid, 1) / q.masked_fill(~valid, 1)
        return (p * ratio.log2()).sum(-1)

    @torch.no_grad()
    def match_indices(self, lq, seg):
        if lq.ndim != 4 or lq.shape[1] != 3 or not lq.is_floating_point():
            raise ValueError("SMM expects floating-point RGB input [B,3,H,W] in [0,1]")
        b, _, h, w = lq.shape
        size = self.patch_size
        if not b or not h or not w or h % size or w % size:
            raise ValueError(f"SMM requires a nonempty {size}x{size} grid, got {tuple(lq.shape)}")
        if seg is None or seg.shape != (b, h, w) or seg.is_floating_point():
            raise ValueError("SMM expects integer semantic labels [B,H,W] aligned with lq")
        if lq.device != seg.device or lq.device != self.ref_dict.device:
            raise ValueError("Move SMM, lq and seg to the same device before matching")
        self.prepare()
        labels = _patches(seg[:, None], size).flatten(1).long()
        counts = labels.new_zeros((len(labels), len(self.candidate_ids)))
        counts.scatter_add_(1, labels, torch.ones_like(labels))
        candidates = self.candidate_ids[counts.argmax(1)]
        patches = _patches(lq, size)
        results = []
        for rgb, ids in zip(patches.split(self.chunk_size), candidates.split(self.chunk_size)):
            query = self._lbp((rgb * 255).round().clamp_(0, 255).to(torch.uint8))
            scores = self._kl(self.ref_lbp[ids], query[:, None, :])
            results.append(ids.gather(1, scores.argmin(1, keepdim=True)))
        return torch.cat(results).reshape(b, h // size, w // size)

    @torch.no_grad()
    def forward(self, lq, seg):
        indices = self.match_indices(lq, seg)

        def select(dictionary):
            selected = dictionary.index_select(0, indices.flatten())
            return _images(selected, indices.shape).to(lq.dtype).div_(255)

        return select(self.ref_dict), select(self.ref_lq_dict)


def build_smm(config, patch_size):
    if not config or not config.get("enabled", True):
        return None
    return OnlineSMM(patch_size=patch_size, **{k: v for k, v in config.items() if k != "enabled"})


def prepare_inputs(smm, lq, ref, ref_down, seg, aug_code):
    if smm is None:
        if ref is None or ref_down is None or seg is not None or aug_code is not None:
            raise ValueError("Offline MarsQE requires ref and ref_down only, or enable smm")
        return lq, ref, ref_down
    if ref is not None or ref_down is not None:
        raise ValueError("Online MarsQE expects seg without precomputed references")
    ref, ref_down = smm(lq, seg)
    if aug_code is not None:
        b, _, h, w = lq.shape
        if aug_code.shape != (b,):
            raise ValueError("Training requires one aug_code per sample")
        pixels = torch.arange(h * w, device=lq.device).view(h, w)
        step = 1 if h == w else 2
        rotations = torch.stack([pixels.rot90(k) for k in range(0, 4, step)])
        index = rotations.index_select(0, aug_code // step).view(b, 1, h * w)

        def rotate(x):
            return x.flatten(2).gather(2, index.expand(-1, 3, -1)).view_as(x)

        lq, ref, ref_down = rotate(lq), rotate(ref), rotate(ref_down)
    return lq, ref, ref_down
