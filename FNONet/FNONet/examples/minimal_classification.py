import torch
from fnonet import FNONet

x = torch.randn(8, 22, 500)
model = FNONet(
    n_channels=22,
    n_outputs=4,
    sfreq=250,
    n_fft=128,
    stft_hop=16,
    spatial_mode="auto",
)
logits = model(x)
print(logits.shape)
