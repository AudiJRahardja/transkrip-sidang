from __future__ import annotations

import torch
import torchaudio
from torch import nn

SAMPLE_RATE = 16000
HOP = 160
WIN = 400


def frames_for(num_samples: torch.Tensor | int) -> torch.Tensor | int:
    if isinstance(num_samples, torch.Tensor):
        return ((num_samples - WIN) // HOP + 1).clamp_min(0)
    return max(0, (num_samples - WIN) // HOP + 1)


class LogMel(nn.Module):
    def __init__(self, n_mels: int = 80, sample_rate: int = SAMPLE_RATE):
        super().__init__()
        self.n_mels = n_mels
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=WIN, win_length=WIN, hop_length=HOP, n_mels=n_mels,
            f_min=20.0, f_max=sample_rate / 2, power=2.0, center=False)

    @torch.no_grad()
    def forward(self, wave: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if wave.shape[1] < WIN:
            wave = torch.nn.functional.pad(wave, (0, WIN - wave.shape[1]))
        with torch.autocast(device_type=wave.device.type, enabled=False):
            feats = self.mel(wave.float()).clamp_min(1e-10).log().transpose(1, 2)
        flen = torch.clamp(frames_for(lengths), max=feats.shape[1])
        mask = (torch.arange(feats.shape[1], device=feats.device)[None, :] < flen[:, None]).unsqueeze(-1)
        n = flen.clamp_min(1).view(-1, 1, 1).to(feats.dtype)
        mean = (feats * mask).sum(1, keepdim=True) / n
        var = (((feats - mean) * mask) ** 2).sum(1, keepdim=True) / n
        feats = (feats - mean) / (var + 1e-5).sqrt()
        return feats * mask, flen


class SpecAugment(nn.Module):
    def __init__(self, freq_masks: int = 2, freq_width: int = 27, time_masks_max: int = 10,
                 time_mask_ratio: float = 0.05, time_width_max: int = 40):
        super().__init__()
        self.freq_masks, self.freq_width = freq_masks, freq_width
        self.time_masks_max, self.time_ratio, self.time_width_max = time_masks_max, time_mask_ratio, time_width_max

    @torch.no_grad()
    def forward(self, feats: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return feats
        B, T, F = feats.shape
        dev = feats.device

        def band_mask(size: int, n_masks: int, max_width: torch.Tensor, limit: torch.Tensor,
                      active: torch.Tensor) -> torch.Tensor:
            width = (torch.rand(B, n_masks, device=dev) * (max_width[:, None] + 1)).floor()
            start = (torch.rand(B, n_masks, device=dev) * (limit[:, None] - width).clamp_min(1)).floor()
            pos = torch.arange(size, device=dev)[None, None, :]
            band = (pos >= start[..., None]) & (pos < (start + width)[..., None]) & active[..., None]
            return band.any(dim=1)

        lens = lengths.to(dev).float()
        ones = torch.ones(B, self.freq_masks, dtype=torch.bool, device=dev)
        fmask = band_mask(F, self.freq_masks, torch.full((B,), float(self.freq_width), device=dev),
                          torch.full((B,), float(F), device=dev), ones)
        n_time = (lens * self.time_ratio / 4).floor().clamp(2, self.time_masks_max)
        active = torch.arange(self.time_masks_max, device=dev)[None, :] < n_time[:, None]
        max_w = (lens * self.time_ratio).floor().clamp(1, self.time_width_max)
        tmask = band_mask(T, self.time_masks_max, max_w, lens, active)
        keep = ~(fmask[:, None, :] | tmask[:, :, None])
        return feats * keep
