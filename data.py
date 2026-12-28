"""CIFAR-100 with a fixed stratified 45k/5k split (seed 42) and GPU-resident loading.

The whole dataset lives on the GPU as uint8; crop/flip/normalise run on the GPU.
This avoids the CPU bottleneck of Colab/Kaggle (2-4 vCPUs) with small models.
Data order is a pure function of (seed, epoch), so runs are reproducible and resumable.
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F


def _load_cifar(root, train):
    from torchvision.datasets import CIFAR100
    ds = CIFAR100(root, train=train, download=True)
    return ds.data, np.asarray(ds.targets, dtype=np.int64)       # (N,32,32,3) uint8, (N,)


def make_split(y, seed=42, n_val_per_class=50):
    rng = np.random.default_rng(seed)
    val = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        val.extend(idx[:n_val_per_class].tolist())
    val = np.sort(np.asarray(val))
    train = np.setdiff1d(np.arange(len(y)), val)
    return train, val


def channel_stats(x_uint8):
    mean, std = [], []
    for k in range(3):
        c = x_uint8[..., k].astype(np.float32) / 255.0
        mean.append(float(c.mean(dtype=np.float64)))
        std.append(float(c.std(dtype=np.float64)))
    return mean, std


def get_data(root, split_file, fake=False):
    """Returns dict with train/val arrays, test loader factory info and normalisation stats."""
    if fake:   # tiny random dataset for smoke tests (no download)
        rng = np.random.default_rng(0)
        x = rng.integers(0, 256, (1000, 32, 32, 3), dtype=np.uint8)
        y = np.repeat(np.arange(100), 10)
        tr, va = make_split(y, 42, 2)
    else:
        x, y = _load_cifar(root, train=True)
        tr, va = make_split(y, 42, 50)
    if not fake:
        if os.path.exists(split_file):        # every run must use the identical split
            saved = json.load(open(split_file))
            assert saved["val"] == va.tolist(), "split mismatch with saved split file"
        else:
            os.makedirs(os.path.dirname(split_file) or ".", exist_ok=True)
            json.dump({"seed": 42, "train": tr.tolist(), "val": va.tolist()}, open(split_file, "w"))
    mean, std = channel_stats(x[tr])           # training-split statistics only
    return dict(x_train=x[tr], y_train=y[tr], x_val=x[va], y_val=y[va], mean=mean, std=std)


def get_test(root):
    return _load_cifar(root, train=False)


def gpu_augment(x, gen):
    """x: float (B,3,32,32) in [0,1]. Random crop (zero padding 4) + horizontal flip."""
    B, dev = x.size(0), x.device
    xp = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (B,), generator=gen).to(dev)
    j = torch.randint(0, 9, (B,), generator=gen).to(dev)
    flip = (torch.rand(B, generator=gen) < 0.5).to(dev)
    ar = torch.arange(32, device=dev)
    rows = (i[:, None] + ar)[:, None, :, None].expand(B, 3, 32, 40)   # pick 32 of 40 rows
    cols = (j[:, None] + ar)[:, None, None, :].expand(B, 3, 32, 32)   # then 32 of 40 cols
    out = xp.gather(2, rows).gather(3, cols)
    return torch.where(flip[:, None, None, None], out.flip(3), out)


class GPULoader:
    def __init__(self, x_uint8, y, mean, std, batch_size, train, device, seed=0):
        self.x = torch.from_numpy(np.ascontiguousarray(x_uint8)).to(device).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(y).to(device)
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)
        self.bs, self.train, self.seed, self.epoch = batch_size, train, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return math.ceil(len(self.y) / self.bs)

    def __iter__(self):
        n = len(self.y)
        gen = torch.Generator().manual_seed(self.seed * 100003 + self.epoch)
        order = torch.randperm(n, generator=gen).to(self.x.device) if self.train \
            else torch.arange(n, device=self.x.device)
        for k in range(0, n, self.bs):
            idx = order[k:k + self.bs]
            xb = self.x[idx].float().div_(255)
            if self.train:
                xb = gpu_augment(xb, gen)
            yield (xb - self.mean) / self.std, self.y[idx]
