from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass
class FNONetConfig:
    n_channels: int
    n_outputs: int
    sfreq: float
    task: str = "classification"
    spatial_mode: str = "auto"
    n_fft: int = 128
    stft_hop: int = 16
    fmin: float = 1.0
    fmax: Optional[float] = 55.0
    line_freq: Optional[float] = None
    notch_width: float = 1.5
    notch_harmonics: bool = True
    spectral_features: str = "raw_delta"
    baseline_frames: int = 4
    slow_features: bool = True
    car: bool = True
    width: int = 64
    spatial_layers: int = 3
    spatial_modes_h: int = 3
    spatial_modes_w: int = 3
    spatial_modes_channel: int = 5
    topology_grid: Tuple[int, int] = (7, 7)
    topology_k: int = 4
    topology_power: float = 2.0
    topology_padding: int = 2
    topology_dropout: float = 0.15
    temporal_layers: int = 3
    temporal_modes: int = 5
    dropout: float = 0.30
    sequence_model: str = "lstm"
    sequence_hidden: int = 128
    sequence_layers: int = 2
    sequence_dropout: float = 0.20
    auxiliary_head: bool = False

    def validate(self) -> "FNONetConfig":
        if self.n_channels < 1 or self.n_outputs < 1 or self.sfreq <= 0:
            raise ValueError("n_channels, n_outputs and sfreq must be positive")
        if self.task not in {"classification", "multilabel", "regression"}:
            raise ValueError("task must be classification, multilabel, or regression")
        if self.spatial_mode not in {"auto", "topology", "channel"}:
            raise ValueError("spatial_mode must be auto, topology, or channel")
        if self.sequence_model not in {"lstm", "none"}:
            raise ValueError("sequence_model must be lstm or none")
        if self.spectral_features not in {"raw", "raw_delta", "raw_centered", "raw_centered_delta"}:
            raise ValueError("invalid spectral_features")
        if self.n_fft < 4 or self.stft_hop < 1 or self.stft_hop > self.n_fft:
            raise ValueError("require n_fft >= 4 and 1 <= stft_hop <= n_fft")
        nyquist = self.sfreq / 2.0
        if self.fmin < 0 or self.fmin >= nyquist:
            raise ValueError("fmin must be in [0, Nyquist)")
        if self.fmax is not None and self.fmax <= self.fmin:
            raise ValueError("fmax must be greater than fmin")
        if self.width < 4 or self.spatial_layers < 0 or self.temporal_layers < 0:
            raise ValueError("invalid width or layer count")
        h, w = self.topology_grid
        if h < 3 or w < 3:
            raise ValueError("topology_grid must be at least 3x3")
        if self.topology_padding < 0 or self.topology_padding >= min(h, w):
            raise ValueError("invalid topology_padding")
        if self.topology_k < 1 or self.topology_power <= 0:
            raise ValueError("invalid topology interpolation parameters")
        if self.sequence_layers < 1 or self.sequence_hidden < 1:
            raise ValueError("invalid sequence model dimensions")
        return self

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["topology_grid"] = list(self.topology_grid)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FNONetConfig":
        d = dict(d)
        if "topology_grid" in d:
            d["topology_grid"] = tuple(d["topology_grid"])
        return cls(**d).validate()
