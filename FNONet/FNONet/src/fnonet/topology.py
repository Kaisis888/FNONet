from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np


def normalize_positions(positions: Sequence[Sequence[float]]) -> np.ndarray:
    p = np.asarray(positions, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] not in {2, 3}:
        raise ValueError("channel_positions must have shape [channels, 2] or [channels, 3]")
    if not np.isfinite(p).all():
        raise ValueError("channel_positions contains non-finite values")
    xy = p[:, :2].copy()
    xy -= (xy.min(axis=0) + xy.max(axis=0)) / 2.0
    scale = float(np.abs(xy).max())
    if scale < 1e-8:
        raise ValueError("channel positions cannot be projected onto the x-y plane")
    return 0.95 * xy / scale


def build_topology(
    positions: Sequence[Sequence[float]],
    grid: Tuple[int, int] = (7, 7),
    k: int = 4,
    power: float = 2.0,
):
    xy = normalize_positions(positions)
    h, w = map(int, grid)
    y_axis = np.linspace(1.0, -1.0, h, dtype=np.float32)
    x_axis = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    yy, xx = np.meshgrid(y_axis, x_axis, indexing="ij")
    radius = np.sqrt((xx / 1.02) ** 2 + (yy / 1.08) ** 2)
    mask = (radius <= 1.0).astype(np.float32)
    taper = np.where(
        radius <= 1.0,
        0.5 * (1.0 + np.cos(np.pi * np.clip((radius - 0.78) / 0.22, 0.0, 1.0))),
        0.0,
    ).astype(np.float32)
    weights = np.zeros((h, w, len(xy)), dtype=np.float32)
    density = np.zeros((h, w), dtype=np.float32)
    for r in range(h):
        for c in range(w):
            if mask[r, c] == 0:
                continue
            d2 = (xy[:, 0] - xx[r, c]) ** 2 + (xy[:, 1] - yy[r, c]) ** 2
            use = np.argsort(d2)[: min(k, len(xy))]
            ww = 1.0 / np.power(d2[use] + 1e-4, power / 2.0)
            ww /= ww.sum()
            weights[r, c, use] = ww.astype(np.float32)
            density[r, c] = float(np.exp(-float(d2[use[0]]) / 0.08))
    return weights, {
        "xy": xy,
        "mask": mask,
        "taper": taper,
        "x": xx.astype(np.float32),
        "y": yy.astype(np.float32),
        "density": density,
    }


def positions_from_mne(channel_names: Iterable[str], montage: str = "standard_1020") -> np.ndarray:
    try:
        import mne
    except ImportError as exc:
        raise ImportError("Install FNONet with `pip install fnonet[mne]` to use positions_from_mne") from exc
    names = list(channel_names)
    dig = mne.channels.make_standard_montage(montage)
    pos = dig.get_positions()["ch_pos"]
    lookup = {k.upper(): np.asarray(v, dtype=np.float32) for k, v in pos.items()}
    missing = [name for name in names if name.upper() not in lookup]
    if missing:
        raise ValueError(f"channels not found in montage {montage!r}: {missing}")
    return np.stack([lookup[name.upper()] for name in names], axis=0)
