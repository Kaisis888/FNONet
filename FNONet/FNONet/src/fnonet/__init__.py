from .config import FNONetConfig
from .data import EEGDataset, EEGStandardScaler, align_channels, make_windows
from .model import FNONet
from .topology import positions_from_mne
from .training import FNONetTrainer, TrainerConfig

__all__ = [
    "FNONet",
    "FNONetConfig",
    "FNONetTrainer",
    "TrainerConfig",
    "EEGDataset",
    "EEGStandardScaler",
    "make_windows",
    "align_channels",
    "positions_from_mne",
]

__version__ = "0.1.0"
