from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

Array = Union[np.ndarray, torch.Tensor]


class EEGDataset(Dataset):
    def __init__(self, x: Array, y: Optional[Array] = None, dtype: torch.dtype = torch.float32):
        self.x = torch.as_tensor(x, dtype=dtype)
        self.y = None if y is None else torch.as_tensor(y)
        if self.x.ndim not in {3, 4}:
            raise ValueError("x must be [N,C,T] or [N,S,C,T]")
        if self.y is not None and len(self.x) != len(self.y):
            raise ValueError("x and y must have the same first dimension")

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return self.x[index] if self.y is None else (self.x[index], self.y[index])


class EEGStandardScaler:
    def __init__(self, per_channel: bool = True, eps: float = 1e-6):
        self.per_channel = bool(per_channel)
        self.eps = float(eps)
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, x: Array) -> "EEGStandardScaler":
        a = np.asarray(x.detach().cpu() if torch.is_tensor(x) else x, dtype=np.float64)
        if a.ndim not in {3, 4}:
            raise ValueError("x must be [N,C,T] or [N,S,C,T]")
        ch_axis = a.ndim - 2
        reduce = tuple(i for i in range(a.ndim) if i != ch_axis) if self.per_channel else tuple(range(a.ndim))
        mean = a.mean(axis=reduce, keepdims=True)
        std = a.std(axis=reduce, keepdims=True)
        self.mean_ = mean.astype(np.float32)
        self.std_ = np.maximum(std, self.eps).astype(np.float32)
        return self

    def transform(self, x: Array) -> Array:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("fit must be called before transform")
        if torch.is_tensor(x):
            mean = torch.as_tensor(self.mean_, device=x.device, dtype=x.dtype)
            std = torch.as_tensor(self.std_, device=x.device, dtype=x.dtype)
            return (x - mean) / std
        return (np.asarray(x) - self.mean_) / self.std_

    def fit_transform(self, x: Array) -> Array:
        return self.fit(x).transform(x)


def make_windows(signal: Array, window_size: int, stride: int, copy: bool = True) -> Array:
    if window_size < 1 or stride < 1:
        raise ValueError("window_size and stride must be positive")
    is_torch = torch.is_tensor(signal)
    if is_torch:
        x = signal
        if x.ndim != 2:
            raise ValueError("signal must be [channels, samples]")
        if x.shape[-1] < window_size:
            return x.new_empty((0, x.shape[0], window_size))
        out = x.unfold(-1, window_size, stride).permute(1, 0, 2)
        return out.contiguous() if copy else out
    x = np.asarray(signal)
    if x.ndim != 2:
        raise ValueError("signal must be [channels, samples]")
    if x.shape[-1] < window_size:
        return np.empty((0, x.shape[0], window_size), dtype=x.dtype)
    starts = range(0, x.shape[-1] - window_size + 1, stride)
    out = np.stack([x[:, i:i + window_size] for i in starts], axis=0)
    return out.copy() if copy else out


def align_channels(
    x: Array,
    source_names: Sequence[str],
    target_names: Sequence[str],
    fill_value: float = 0.0,
) -> Array:
    if len(source_names) != x.shape[-2]:
        raise ValueError("source_names length must match channel dimension")
    lookup = {str(name).strip().upper(): i for i, name in enumerate(source_names)}
    shape = list(x.shape)
    shape[-2] = len(target_names)
    if torch.is_tensor(x):
        out = torch.full(shape, fill_value, dtype=x.dtype, device=x.device)
    else:
        out = np.full(shape, fill_value, dtype=np.asarray(x).dtype)
    for j, name in enumerate(target_names):
        i = lookup.get(str(name).strip().upper())
        if i is not None:
            out[..., j, :] = x[..., i, :]
    return out
