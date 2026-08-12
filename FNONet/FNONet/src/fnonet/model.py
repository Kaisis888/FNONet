from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import FNONetConfig
from .layers import FourierBlock1d, FourierBlock2d
from .topology import build_topology


class STFTFeatures(nn.Module):
    def __init__(self, cfg: FNONetConfig):
        super().__init__()
        self.cfg = cfg
        freqs = np.fft.rfftfreq(cfg.n_fft, 1.0 / cfg.sfreq)
        fmax = min(cfg.fmax if cfg.fmax is not None else cfg.sfreq / 2.0, cfg.sfreq / 2.0)
        keep = (freqs >= cfg.fmin) & (freqs <= fmax)
        if cfg.line_freq and cfg.notch_width > 0:
            harmonics = np.arange(cfg.line_freq, cfg.sfreq / 2.0 + 1e-9, cfg.line_freq) if cfg.notch_harmonics else [cfg.line_freq]
            for hz in harmonics:
                keep &= np.abs(freqs - hz) > cfg.notch_width
        idx = np.flatnonzero(keep)
        if len(idx) < 2:
            raise ValueError("selected frequency range contains fewer than two STFT bins")
        self.register_buffer("band_idx", torch.tensor(idx, dtype=torch.long), persistent=True)
        window = torch.hann_window(cfg.n_fft)
        self.register_buffer("window", window, persistent=False)
        mean_kernel = window / window.sum().clamp_min(1e-6)
        tt = torch.linspace(-1.0, 1.0, cfg.n_fft)
        slope_kernel = tt * window
        slope_kernel = slope_kernel / slope_kernel.abs().sum().clamp_min(1e-6)
        self.register_buffer("slow_kernels", torch.stack([mean_kernel, slope_kernel]).view(2, 1, cfg.n_fft), persistent=False)

    @property
    def spectral_multiplier(self) -> int:
        return {"raw": 1, "raw_delta": 2, "raw_centered": 2, "raw_centered_delta": 3}[self.cfg.spectral_features]

    @property
    def out_features(self) -> int:
        return int(self.band_idx.numel()) * self.spectral_multiplier + (3 if self.cfg.slow_features else 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] < self.cfg.n_fft:
            raise ValueError(f"input has {x.shape[-1]} samples but n_fft={self.cfg.n_fft}")
        b, c, n = x.shape
        if self.cfg.car and c > 1:
            x = x - x.mean(dim=1, keepdim=True)
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float().reshape(b * c, n)
            spec = torch.stft(
                xf,
                n_fft=self.cfg.n_fft,
                hop_length=self.cfg.stft_hop,
                win_length=self.cfg.n_fft,
                window=self.window,
                center=False,
                return_complex=True,
            )
            raw = torch.log1p(spec.abs()).index_select(1, self.band_idx)
            frames = raw.shape[-1]
            raw = raw.reshape(b, c, -1, frames).permute(0, 1, 3, 2)
            pieces = [raw]
            if "centered" in self.cfg.spectral_features:
                pieces.append(raw - raw.mean(dim=-1, keepdim=True))
            if "delta" in self.cfg.spectral_features:
                base_n = min(max(1, self.cfg.baseline_frames), frames)
                baseline = raw[:, :, :base_n].mean(dim=2, keepdim=True)
                pieces.append(raw - baseline)
            if self.cfg.slow_features:
                slow = F.conv1d(xf.reshape(b * c, 1, n), self.slow_kernels, stride=self.cfg.stft_hop)
                slow = slow.reshape(b, c, 2, -1)
                mean, slope = slow[:, :, 0], slow[:, :, 1]
                delta = mean - mean[..., :1]
                pieces.append(torch.stack([mean, delta, slope], dim=-1))
            return torch.cat(pieces, dim=-1)


class TopologySpatialEncoder(nn.Module):
    moments = 6

    def __init__(self, cfg: FNONetConfig, feature_dim: int, positions: Sequence[Sequence[float]]):
        super().__init__()
        weights, meta = build_topology(positions, cfg.topology_grid, cfg.topology_k, cfg.topology_power)
        if weights.shape[-1] != cfg.n_channels:
            raise ValueError("channel_positions length must equal n_channels")
        h, w = cfg.topology_grid
        self.cfg = cfg
        self.feature_lift = nn.Linear(feature_dim, cfg.width, bias=False)
        self.coord_lift = nn.Conv2d(4, cfg.width, 1, bias=False)
        self.blocks = nn.ModuleList([
            FourierBlock2d(cfg.width, cfg.spatial_modes_h, cfg.spatial_modes_w, cfg.topology_padding, cfg.topology_dropout)
            for _ in range(cfg.spatial_layers)
        ])
        self.project = nn.Sequential(nn.Linear(cfg.width * self.moments, cfg.width), nn.GELU(), nn.Dropout(cfg.dropout))
        self.register_buffer("interp_t", torch.from_numpy(weights.reshape(h * w, cfg.n_channels).T.copy()), persistent=True)
        mask = meta["mask"]
        taper = meta["taper"]
        self.register_buffer("mask", torch.from_numpy(mask).view(1, 1, h, w), persistent=False)
        self.register_buffer("taper", torch.from_numpy(taper).view(1, 1, h, w), persistent=False)
        coord = np.stack([meta["y"] * mask, meta["x"] * mask, meta["density"] * mask, mask], axis=0).astype(np.float32)
        self.register_buffer("coord", torch.from_numpy(coord).unsqueeze(0), persistent=False)
        x, y = meta["x"], meta["y"]
        x2 = x * x - float((x * x * mask).sum() / max(mask.sum(), 1.0))
        y2 = y * y - float((y * y * mask).sum() / max(mask.sum(), 1.0))
        basis = np.stack([np.ones_like(mask), x, y, x2, y2, x * y]).astype(np.float32) * mask[None]
        basis /= np.maximum(np.abs(basis).sum(axis=(1, 2), keepdims=True), 1e-6)
        self.register_buffer("basis_t", torch.from_numpy(basis.reshape(self.moments, -1).T.copy()), persistent=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        b, c, frames, _ = features.shape
        z = self.feature_lift(features)
        flat = z.permute(0, 2, 3, 1).reshape(b * frames * self.cfg.width, c)
        h = flat.matmul(self.interp_t).reshape(b * frames, self.cfg.width, *self.cfg.topology_grid)
        h = (h + self.coord_lift(self.coord)) * self.mask
        for block in self.blocks:
            h = block(h, self.mask, self.taper)
        desc = (h * self.mask).reshape(b * frames, self.cfg.width, -1).matmul(self.basis_t)
        return self.project(desc.reshape(b, frames, self.cfg.width * self.moments)).transpose(1, 2)


class ChannelSpatialEncoder(nn.Module):
    descriptors = 5

    def __init__(self, cfg: FNONetConfig, feature_dim: int):
        super().__init__()
        self.cfg = cfg
        self.feature_lift = nn.Linear(feature_dim, cfg.width)
        self.blocks = nn.ModuleList([
            FourierBlock1d(cfg.width, cfg.spatial_modes_channel, cfg.topology_dropout)
            for _ in range(cfg.spatial_layers)
        ])
        self.project = nn.Sequential(nn.Linear(cfg.width * self.descriptors, cfg.width), nn.GELU(), nn.Dropout(cfg.dropout))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        b, c, frames, _ = features.shape
        h = self.feature_lift(features).permute(0, 2, 3, 1).reshape(b * frames, self.cfg.width, c)
        for block in self.blocks:
            h = block(h)
        mean = h.mean(dim=-1)
        std = torch.sqrt(((h - mean.unsqueeze(-1)) ** 2).mean(dim=-1) + 1e-5)
        axis = torch.linspace(-1.0, 1.0, c, device=h.device, dtype=h.dtype)
        slope = (h * axis.view(1, 1, -1)).sum(dim=-1) / axis.abs().sum().clamp_min(1.0)
        desc = torch.cat([mean, slope, h[..., 0], h[..., -1], std], dim=-1)
        return self.project(desc).reshape(b, frames, self.cfg.width).transpose(1, 2)


class WindowEncoder(nn.Module):
    temporal_descriptors = 4

    def __init__(self, cfg: FNONetConfig, positions: Optional[Sequence[Sequence[float]]]):
        super().__init__()
        self.cfg = cfg
        self.features = STFTFeatures(cfg)
        mode = cfg.spatial_mode
        if mode == "auto":
            mode = "topology" if positions is not None else "channel"
        if mode == "topology" and positions is None:
            raise ValueError("spatial_mode='topology' requires channel_positions")
        self.spatial_mode = mode
        self.spatial = TopologySpatialEncoder(cfg, self.features.out_features, positions) if mode == "topology" else ChannelSpatialEncoder(cfg, self.features.out_features)
        self.temporal = nn.ModuleList([FourierBlock1d(cfg.width, cfg.temporal_modes, cfg.dropout) for _ in range(cfg.temporal_layers)])
        self.project = nn.Sequential(nn.Linear(cfg.width * self.temporal_descriptors, cfg.width), nn.GELU())
        self.norm = nn.LayerNorm(cfg.width)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.spatial(self.features(x))
        for block in self.temporal:
            h = block(h)
        mean = h.mean(dim=-1)
        axis = torch.linspace(-1.0, 1.0, h.shape[-1], device=h.device, dtype=h.dtype)
        slope = (h * axis.view(1, 1, -1)).sum(dim=-1) / axis.abs().sum().clamp_min(1.0)
        last = h[..., -1]
        std = torch.sqrt(((h - mean.unsqueeze(-1)) ** 2).mean(dim=-1) + 1e-5)
        z = self.project(torch.cat([mean, slope, last, std], dim=-1))
        return self.drop(self.norm(z))


class FNONet(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_outputs: Optional[int] = None,
        sfreq: Optional[float] = None,
        channel_positions: Optional[Sequence[Sequence[float]]] = None,
        channel_names: Optional[Sequence[str]] = None,
        **kwargs,
    ):
        super().__init__()
        if n_outputs is None:
            n_outputs = kwargs.pop("n_classes", None)
        if sfreq is None:
            sfreq = kwargs.pop("sampling_rate", None)
        if n_outputs is None or sfreq is None:
            raise TypeError("n_outputs (or n_classes) and sfreq (or sampling_rate) are required")
        self.config = FNONetConfig(n_channels=n_channels, n_outputs=n_outputs, sfreq=sfreq, **kwargs).validate()
        if channel_names is not None and len(channel_names) != n_channels:
            raise ValueError("channel_names length must equal n_channels")
        if channel_positions is not None and len(channel_positions) != n_channels:
            raise ValueError("channel_positions length must equal n_channels")
        self.channel_names = list(channel_names) if channel_names is not None else None
        self.channel_positions = np.asarray(channel_positions, dtype=np.float32) if channel_positions is not None else None
        self.encoder = WindowEncoder(self.config, self.channel_positions)
        cfg = self.config
        if cfg.sequence_model == "lstm":
            self.sequence = nn.LSTM(
                input_size=cfg.width,
                hidden_size=cfg.sequence_hidden,
                num_layers=cfg.sequence_layers,
                batch_first=True,
                dropout=cfg.sequence_dropout if cfg.sequence_layers > 1 else 0.0,
                bidirectional=False,
            )
            head_in = cfg.sequence_hidden
            self.sequence_norm = nn.LayerNorm(head_in)
            self.sequence_drop = nn.Dropout(cfg.sequence_dropout)
        else:
            self.sequence = None
            head_in = cfg.width
            self.sequence_norm = nn.Identity()
            self.sequence_drop = nn.Identity()
        self.head = nn.Linear(head_in, cfg.n_outputs)
        self.aux_head = nn.Linear(cfg.width, cfg.n_outputs) if cfg.auxiliary_head else None

    @classmethod
    def from_config(cls, config: Union[FNONetConfig, Dict], **kwargs) -> "FNONet":
        cfg = config if isinstance(config, FNONetConfig) else FNONetConfig.from_dict(config)
        d = cfg.to_dict()
        n_channels, n_outputs, sfreq = d.pop("n_channels"), d.pop("n_outputs"), d.pop("sfreq")
        return cls(n_channels, n_outputs, sfreq, **kwargs, **d)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("encode expects [batch, channels, samples]")
        if x.shape[1] != self.config.n_channels:
            raise ValueError(f"expected {self.config.n_channels} channels, got {x.shape[1]}")
        return self.encoder(x)

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_dict: bool = False,
    ):
        single = x.ndim == 3
        if single:
            x = x.unsqueeze(1)
        if x.ndim != 4:
            raise ValueError("input must be [B,C,T] or [B,S,C,T]")
        b, s, c, t = x.shape
        if c != self.config.n_channels:
            raise ValueError(f"expected {self.config.n_channels} channels, got {c}")
        z = self.encoder(x.reshape(b * s, c, t)).reshape(b, s, self.config.width)
        aux = self.aux_head(z) if self.aux_head is not None else None
        if self.sequence is not None:
            h, hidden_out = self.sequence(z, hidden)
            h = self.sequence_drop(self.sequence_norm(h))
        else:
            h, hidden_out = z, None
        logits = self.head(h)
        if single:
            logits, z, h = logits[:, 0], z[:, 0], h[:, 0]
            if aux is not None:
                aux = aux[:, 0]
        if not return_dict:
            return logits
        return {"logits": logits, "embedding": z, "features": h, "aux_logits": aux, "hidden": hidden_out}

    @torch.inference_mode()
    def forward_stream(
        self,
        window: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        out = self(window, hidden=hidden, return_dict=True)
        return out["logits"], out["hidden"]

    @torch.inference_mode()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        out = self(x)
        if self.config.task == "classification":
            return out.softmax(dim=-1)
        if self.config.task == "multilabel":
            return out.sigmoid()
        return out

    @torch.inference_mode()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        out = self.predict_proba(x)
        if self.config.task == "classification":
            return out.argmax(dim=-1)
        if self.config.task == "multilabel":
            return out >= 0.5
        return out

    def describe(self) -> Dict[str, object]:
        return {
            "name": "FNONet",
            "input": "[batch, channels, samples] or [batch, sequence, channels, samples]",
            "spatial_mode": self.encoder.spatial_mode,
            "task": self.config.task,
            "parameters": sum(p.numel() for p in self.parameters()),
            "config": self.config.to_dict(),
        }

    def save_pretrained(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        meta = {
            "config": self.config.to_dict(),
            "channel_names": self.channel_names,
            "channel_positions": self.channel_positions.tolist() if self.channel_positions is not None else None,
        }
        (path / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        torch.save(self.state_dict(), path / "model.pt")

    @classmethod
    def from_pretrained(cls, path: Union[str, Path], map_location: Union[str, torch.device] = "cpu") -> "FNONet":
        path = Path(path)
        meta = json.loads((path / "config.json").read_text(encoding="utf-8"))
        cfg = FNONetConfig.from_dict(meta["config"])
        model = cls.from_config(cfg, channel_names=meta.get("channel_names"), channel_positions=meta.get("channel_positions"))
        state = torch.load(path / "model.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(state)
        return model
