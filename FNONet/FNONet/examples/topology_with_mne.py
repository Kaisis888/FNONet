import torch
from fnonet import FNONet, positions_from_mne

channels = ["Fz", "C3", "Cz", "C4", "Pz", "O1", "O2"]
positions = positions_from_mne(channels)
model = FNONet(
    n_channels=len(channels),
    n_outputs=2,
    sfreq=250,
    channel_names=channels,
    channel_positions=positions,
    spatial_mode="topology",
)
x = torch.randn(4, len(channels), 500)
print(model(x).shape)
