"""Whole-dataset-on-GPU container and batched GPU augmentation (Section 4.2, steps 3-4).

No DataLoader, no JPEG decoding during training: every image lives on the GPU
as uint8 and each batch is cropped / flipped / rotated / jittered with tensor ops.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

import config as C
import dataset as D

_MEAN = torch.tensor(C.IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(C.IMAGENET_STD).view(1, 3, 1, 1)
_NORM = {}


def _norm(dev):
    """Normalization constants cached per device (avoids a blocking H2D copy per batch)."""
    if dev not in _NORM:
        _NORM[dev] = (_MEAN.to(dev), _STD.to(dev))
    return _NORM[dev]


class Ctx:
    """Holds labels, split indices, encoded metadata and the GPU image caches."""

    def __init__(self, device=None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.df = D.load_metadata()
        self.ext = D.load_external()
        self.splits = {
            "grouped": pd.read_csv(C.RESULTS / "split.csv"),
            "random": pd.read_csv(C.RESULTS / "split_random.csv"),
        }
        for s in self.splits.values():
            assert (s["image_id"].values == self.df["image_id"].values).all()
        self.y_np = self.df["y"].to_numpy()
        self.y = torch.as_tensor(self.y_np, device=self.dev)
        self.ext_y_np = self.ext["y"].to_numpy()
        self.ext_y = torch.as_tensor(self.ext_y_np, device=self.dev)
        self.idx, self.idx_np, self.meta, self.meta_missing, self.ext_meta = {}, {}, {}, {}, {}
        self.meta_stats = {}
        for kind, s in self.splits.items():
            sp = s["split"].to_numpy()
            self.idx_np[kind] = {k: np.where(sp == k)[0] for k in ("train", "val", "test")}
            self.idx[kind] = {k: torch.as_tensor(v, device=self.dev) for k, v in self.idx_np[kind].items()}
            X, miss, stats = D.encode_metadata(self.df, sp == "train")
            Xe, _, _ = D.encode_metadata(self.ext, np.zeros(len(self.ext), bool), ref_stats=stats)
            self.meta[kind] = torch.as_tensor(X, device=self.dev)
            self.meta_missing[kind] = torch.as_tensor(miss, device=self.dev)
            self.ext_meta[kind] = torch.as_tensor(Xe, device=self.dev)
            self.meta_stats[kind] = stats
        self._X = {}

    # ------------------------------------------------------------------ images
    def images(self, variant: str, crop: int):
        """(HAM tensor, external tensor) of shape (N, S, S, 3) uint8 on the device."""
        key = (variant, crop)
        if key not in self._X:
            S = C.CACHE_SIZES[crop]
            ham = torch.from_numpy(D.load_cache("ham", variant, S)).to(self.dev)
            ext = torch.from_numpy(D.load_cache("ext", variant, S)).to(self.dev)
            self._X[key] = (ham, ext)
        return self._X[key]

    def free(self, crop=None):
        for k in list(self._X):
            if crop is None or k[1] == crop:
                del self._X[k]
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

    def class_counts(self, kind="grouped"):
        return np.bincount(self.y_np[self.idx_np[kind]["train"]], minlength=C.NUM_CLASSES)


# ====================================================================== augmentation
def _crop(X, idx, crop, train):
    B, S = idx.numel(), X.shape[1]
    ar = torch.arange(crop, device=X.device)
    if train:
        oy = torch.randint(0, S - crop + 1, (B,), device=X.device)
        ox = torch.randint(0, S - crop + 1, (B,), device=X.device)
    else:
        oy = ox = torch.full((B,), (S - crop) // 2, device=X.device)
    rows = (oy[:, None] + ar)[:, :, None]        # B, crop, 1
    cols = (ox[:, None] + ar)[:, None, :]        # B, 1, crop
    return X[idx[:, None, None], rows, cols]     # B, crop, crop, 3 (uint8)


def dihedral(x, t: int):
    """Apply dihedral transform t in [0, 8): bit0 = h-flip, bit1 = v-flip, bit2 = transpose."""
    if t & 1:
        x = x.flip(3)
    if t & 2:
        x = x.flip(2)
    if t & 4:
        x = x.transpose(2, 3)
    return x


def make_batch(X, idx, crop: int, train: bool):
    """uint8 NHWC cache rows -> normalized float NCHW (channels_last) batch.

    train: random crop + random flips + random 90-degree rotation (all 8 dihedral
    views) + light brightness/contrast jitter. eval: center crop only."""
    x = _crop(X, idx, crop, train).permute(0, 3, 1, 2).float().div_(255.0)
    if train:
        B = x.shape[0]
        dev = x.device
        m = (torch.rand(B, device=dev) < 0.5).view(B, 1, 1, 1)
        x = torch.where(m, x.flip(3), x)
        m = (torch.rand(B, device=dev) < 0.5).view(B, 1, 1, 1)
        x = torch.where(m, x.flip(2), x)
        m = (torch.rand(B, device=dev) < 0.5).view(B, 1, 1, 1)
        x = torch.where(m, x.transpose(2, 3), x)
        c = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.9, 1.1)    # contrast
        b = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.9, 1.1)    # brightness
        mu = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (((x - mu) * c + mu) * b).clamp_(0.0, 1.0)
    mean, std = _norm(x.device)
    x = (x - mean) / std
    return x.contiguous(memory_format=torch.channels_last)
