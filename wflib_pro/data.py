"""Datasets and feature transforms (mmap-backed, mask-aware, online truncation)."""

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

FEATURES = ("DIR", "DT", "DT2", "TAF")


def _pad_or_crop(x, seq_len):
    length = x.shape[-1]
    if seq_len < length:
        return x[..., :seq_len]
    if seq_len > length:
        pad = [(0, 0)] * (x.ndim - 1) + [(0, seq_len - length)]
        return np.pad(x, pad)
    return x


def to_feature(x, feature, seq_len):
    """Raw trace -> (feature tensor, validity mask).

    ``x`` is a signed-timestamp sequence ``[L]`` or pre-computed TAF ``[3, 2, W]``.
    The mask is ``[1, L]`` (or ``[1, W]`` for TAF) with 1 for real positions.
    """
    if feature in ("DIR", "DT", "DT2"):
        x = _pad_or_crop(np.asarray(x, dtype=np.float64), seq_len)
        if feature == "DIR":
            feat = np.sign(x)[None, :]
        elif feature == "DT":
            feat = x[None, :]
        else:
            # fixed alignment: interval[0] = |x0|, interval[i] = |xi| - |x(i-1)|
            abs_x = np.abs(x)
            interval = np.empty_like(abs_x)
            interval[0] = abs_x[0]
            interval[1:] = np.diff(abs_x)
            feat = np.stack([np.sign(x), np.clip(interval, 0, None)], axis=0)
        mask = (np.abs(x) > 0)[None, :]
    elif feature == "TAF":
        x = _pad_or_crop(np.asarray(x, dtype=np.float32), seq_len)
        feat = x
        mask = (np.abs(x).sum(axis=(0, 1)) > 0)[None, :]
    else:
        raise ValueError(f"unknown feature {feature!r}")
    return feat.astype(np.float32), mask.astype(np.float32)


def truncate_fraction(x, fraction, feature):
    """Keep only the first ``fraction`` of the observed packets / time windows."""
    x = np.array(x, copy=True)
    if feature == "TAF":
        occ = np.flatnonzero(np.abs(x).sum(axis=(0, 1)) > 0)
        if len(occ) <= 1:
            return x
        keep = max(1, int(round(len(occ) * fraction)))
        x[..., occ[keep - 1] + 1:] = 0
    else:
        occ = np.flatnonzero(np.abs(x) > 0)
        if len(occ) <= 1:
            return x
        keep = max(1, int(round(len(occ) * fraction)))
        x[occ[keep - 1] + 1:] = 0
    return x


class TraceDataset(Dataset):
    """Lazy npz reader.

    ``mmap_mode="r"`` keeps multi-GB TAF files off the heap: only the rows
    touched by the current batch are read from disk (OS page cache).
    """

    def __init__(self, path, feature="DIR", seq_len=5000, train=False,
                 trunc_prob=0.0, trunc_low=0.2, trunc_high=1.0,
                 force_trunc=None, seed=0):
        assert feature in FEATURES, feature
        self.path = path
        try:
            z = np.load(path, mmap_mode="r")
        except ValueError:
            z = np.load(path)
        self.X = z["X"]
        self.y = np.asarray(z["y"])
        self.feature = feature
        self.seq_len = seq_len
        self.train = train
        self.trunc_prob = trunc_prob
        self.trunc_low = trunc_low
        self.trunc_high = trunc_high
        self.force_trunc = force_trunc
        self.seed = seed

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = np.array(self.X[idx], copy=True)
        y = int(self.y[idx])
        if self.force_trunc is not None:
            x = truncate_fraction(x, self.force_trunc, self.feature)
        elif self.train and self.trunc_prob > 0:
            rng = np.random.default_rng((self.seed * 1000003 + idx) % (2 ** 32))
            if rng.random() < self.trunc_prob:
                x = truncate_fraction(x, rng.uniform(self.trunc_low, self.trunc_high), self.feature)
        feat, mask = to_feature(x, self.feature, self.seq_len)
        return torch.from_numpy(feat), torch.from_numpy(mask), y


def build_dataset(root, dataset, split, feature="DIR", seq_len=5000, **kwargs):
    prefix = "taf_" if feature == "TAF" else ""
    path = os.path.join(root, dataset, f"{prefix}{split}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run exp/make_synthetic.py + dataset split first")
    return TraceDataset(path, feature=feature, seq_len=seq_len, **kwargs)


def build_loader(dataset, batch_size, train, num_workers=0, pin_memory=False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
