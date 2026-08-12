from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _groups(channels: int, maximum: int = 8) -> int:
    for g in range(min(maximum, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.modes = int(modes)
        scale = 1.0 / max(in_channels * out_channels, 1)
        w = scale * torch.randn(in_channels, out_channels, modes, dtype=torch.complex64)
        self.weight = nn.Parameter(torch.view_as_real(w).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1]
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = torch.fft.rfft(x.float(), dim=-1, norm="ortho")
            m = min(self.modes, xf.shape[-1], self.weight.shape[-2])
            wc = torch.view_as_complex(self.weight)[..., :m]
            out = torch.zeros(x.shape[0], wc.shape[1], xf.shape[-1], dtype=torch.complex64, device=x.device)
            out[..., :m] = torch.einsum("bci,coi->boi", xf[..., :m], wc)
            return torch.fft.irfft(out, n=n, dim=-1, norm="ortho")


class FourierBlock1d(nn.Module):
    def __init__(self, channels: int, modes: int, dropout: float = 0.0):
        super().__init__()
        self.spectral = SpectralConv1d(channels, channels, modes)
        self.local = nn.Conv1d(channels, channels, 1, bias=False)
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.spectral(x) + self.local(x)
        return x + self.drop(F.gelu(self.norm(y)))


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes_h: int, modes_w: int):
        super().__init__()
        self.modes_h = int(modes_h)
        self.modes_w = int(modes_w)
        scale = 1.0 / max(in_channels * out_channels, 1)
        wp = scale * torch.randn(in_channels, out_channels, modes_h, modes_w, dtype=torch.complex64)
        wn = scale * torch.randn(in_channels, out_channels, modes_h, modes_w, dtype=torch.complex64)
        self.weight_pos = nn.Parameter(torch.view_as_real(wp).contiguous())
        self.weight_neg = nn.Parameter(torch.view_as_real(wn).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = torch.fft.rfft2(x.float(), dim=(-2, -1), norm="ortho")
            mh = min(self.modes_h, max(1, h // 2), self.weight_pos.shape[-3])
            mw = min(self.modes_w, xf.shape[-1], self.weight_pos.shape[-2])
            wp = torch.view_as_complex(self.weight_pos)[..., :mh, :mw]
            wn = torch.view_as_complex(self.weight_neg)[..., :mh, :mw]
            out = torch.zeros(x.shape[0], wp.shape[1], h, xf.shape[-1], dtype=torch.complex64, device=x.device)
            if mh and mw:
                out[:, :, :mh, :mw] = torch.einsum("bihw,iohw->bohw", xf[:, :, :mh, :mw], wp)
                out[:, :, -mh:, :mw] = torch.einsum("bihw,iohw->bohw", xf[:, :, -mh:, :mw], wn)
            return torch.fft.irfft2(out, s=(h, w), dim=(-2, -1), norm="ortho")


class MaskedChannelNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        den = mask.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
        mean = (x * mask).sum(dim=(-2, -1), keepdim=True) / den
        var = (((x - mean) ** 2) * mask).sum(dim=(-2, -1), keepdim=True) / den
        return ((x - mean) / torch.sqrt(var + self.eps)) * self.weight + self.bias


class FourierBlock2d(nn.Module):
    def __init__(self, channels: int, modes_h: int, modes_w: int, padding: int, dropout: float):
        super().__init__()
        self.padding = int(padding)
        self.spectral = SpectralConv2d(channels, channels, modes_h, modes_w)
        self.local = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm = MaskedChannelNorm2d(channels)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, taper: torch.Tensor) -> torch.Tensor:
        x = x * mask
        spectral_input = x * taper
        p = self.padding
        if p:
            spectral_input = F.pad(spectral_input, (p, p, p, p), mode="reflect")
            spectral = self.spectral(spectral_input)[..., p:-p, p:-p]
        else:
            spectral = self.spectral(spectral_input)
        y = (spectral + self.local(x)) * mask
        y = self.norm(y, mask) * mask
        return (x + self.drop(F.gelu(y))) * mask
