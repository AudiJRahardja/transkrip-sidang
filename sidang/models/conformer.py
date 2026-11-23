"""Conformer-CTC acoustic model, written by our group and trained from random weights.

Architecture (Gulati et al., 2020, "Conformer: Convolution-augmented Transformer for Speech Recognition"):

    waveform ─► LogMel (80) ─► SpecAugment (train) ─► Conv2d subsampling (4x, 40 ms per frame)
             ─► N × ConformerBlock ─► Linear ─► log-softmax over characters (+ CTC blank)

    ConformerBlock(x):
        x = x + ½ · FeedForward(x)
        x = x + MultiHeadSelfAttention(x)        rotary position encoding (relative positions)
        x = x + ConvModule(x)                    pointwise → GLU → depthwise conv → norm → SiLU → pointwise
        x = x + ½ · FeedForward(x)
        x = LayerNorm(x)

Position information uses rotary embeddings (Su et al., 2021, RoFormer): attention depends on the relative
distance between frames, so the model works on utterances longer than those seen in training.

Only PyTorch building blocks (Linear, Conv1d/2d, LayerNorm, scaled_dot_product_attention) are used; the
architecture, initialization and training are ours.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..features.frontend import LogMel, SpecAugment


@dataclass
class ConformerConfig:
    vocab_size: int = 30
    n_mels: int = 80
    d_model: int = 144
    n_layers: int = 12
    n_heads: int = 4
    ff_mult: int = 4
    conv_kernel: int = 15
    dropout: float = 0.1
    subsample_channels: int = 144
    # SpecAugment
    freq_masks: int = 2
    freq_width: int = 27
    time_masks_max: int = 10
    time_mask_ratio: float = 0.05

    def to_dict(self) -> dict:
        return asdict(self)


def subsampled_lengths(frames: torch.Tensor) -> torch.Tensor:
    """Two convolutions with kernel 3, stride 2, no padding."""
    return ((frames - 1) // 2 - 1) // 2


class Conv2dSubsampling(nn.Module):
    def __init__(self, n_mels: int, channels: int, d_model: int, dropout: float):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, channels, 3, stride=2), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, stride=2), nn.SiLU())
        freq = ((n_mels - 1) // 2 - 1) // 2
        self.out = nn.Linear(channels * freq, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.conv(x.unsqueeze(1))                           # [B, C, T', F']
        b, c, t, f = x.shape
        x = self.out(x.transpose(1, 2).reshape(b, t, c * f))
        return self.drop(x), subsampled_lengths(lengths).clamp(min=1, max=t)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, t: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(t, device=device, dtype=torch.float32)
        ang = torch.outer(pos, self.inv_freq)                   # [T, D/2]
        ang = torch.cat([ang, ang], dim=-1)                     # [T, D]
        return ang.cos().to(dtype), ang.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + _rotate_half(x) * sin


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dk = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.rotary = RotaryEmbedding(self.dk)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)   # 3 × [B, H, T, Dk]
        cos, sin = self.rotary(t, x.device, q.dtype)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                             dropout_p=self.dropout if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(b, t, d))


class FeedForward(nn.Module):
    def __init__(self, d_model: int, mult: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model * mult), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d_model * mult, d_model), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvModule(nn.Module):
    def __init__(self, d_model: int, kernel: int, dropout: float):
        super().__init__()
        assert kernel % 2 == 1
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, 1)
        self.dw = nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2, groups=d_model)
        # LayerNorm instead of BatchNorm: does not depend on batch statistics or padding (streaming-friendly)
        self.norm2 = nn.LayerNorm(d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        y = self.norm(x).masked_fill(pad_mask[..., None], 0.0).transpose(1, 2)   # [B, D, T]
        y = F.glu(self.pw1(y), dim=1)
        y = self.dw(y.masked_fill(pad_mask[:, None, :], 0.0))
        y = F.silu(self.norm2(y.transpose(1, 2))).transpose(1, 2)
        return self.drop(self.pw2(y).transpose(1, 2))


class ConformerBlock(nn.Module):
    def __init__(self, cfg: ConformerConfig):
        super().__init__()
        d = cfg.d_model
        self.ff1 = FeedForward(d, cfg.ff_mult, cfg.dropout)
        self.attn_norm = nn.LayerNorm(d)
        self.attn = MultiHeadSelfAttention(d, cfg.n_heads, cfg.dropout)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.conv = ConvModule(d, cfg.conv_kernel, cfg.dropout)
        self.ff2 = FeedForward(d, cfg.ff_mult, cfg.dropout)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None, pad_mask: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(x)
        x = x + self.attn_drop(self.attn(self.attn_norm(x), attn_mask))
        x = x + self.conv(x, pad_mask)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)


class ConformerCTC(nn.Module):
    def __init__(self, cfg: ConformerConfig):
        super().__init__()
        self.cfg = cfg
        self.frontend = LogMel(cfg.n_mels)
        self.specaug = SpecAugment(cfg.freq_masks, cfg.freq_width, cfg.time_masks_max, cfg.time_mask_ratio)
        self.subsample = Conv2dSubsampling(cfg.n_mels, cfg.subsample_channels, cfg.d_model, cfg.dropout)
        self.blocks = nn.ModuleList(ConformerBlock(cfg) for _ in range(cfg.n_layers))
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    #: seconds of audio per output frame (10 ms hop × 4 subsampling)
    frame_shift = 0.04

    def forward(self, wave: torch.Tensor, lengths: torch.Tensor,
                chunk_size: int | None = None, left_chunks: int | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """wave [B, N] at 16 kHz, lengths [B] in samples -> log-probs [B, T, V], frame lengths [B].

        chunk_size / left_chunks: optional chunked attention (each frame sees its own chunk plus
        `left_chunks` chunks to the left), used later for streaming (Phase 13).
        """
        feats, flen = self.frontend(wave, lengths)
        feats = self.specaug(feats, flen)
        x, olen = self.subsample(feats, flen)
        t = x.shape[1]
        pad_mask = torch.arange(t, device=x.device)[None, :] >= olen[:, None]         # [B, T] True = padding
        allowed = ~pad_mask[:, None, None, :]                                          # [B, 1, 1, T]
        if chunk_size:
            allowed = allowed & chunk_attention_mask(t, chunk_size, left_chunks, x.device)[None, None]
        # every frame may always attend to itself, so no attention row is empty (padding rows would give NaN)
        allowed = allowed | torch.eye(t, dtype=torch.bool, device=x.device)[None, None]
        for block in self.blocks:
            x = block(x, allowed, pad_mask)
        return F.log_softmax(self.head(x).float(), dim=-1), olen

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def chunk_attention_mask(t: int, chunk: int, left_chunks: int | None, device) -> torch.Tensor:
    """[T, T] boolean: True where frame i may attend to frame j."""
    idx = torch.arange(t, device=device) // chunk
    rel = idx[:, None] - idx[None, :]
    allowed = rel >= 0
    if left_chunks is not None:
        allowed &= rel <= left_chunks
    return allowed


def build_model(cfg: ConformerConfig | dict) -> ConformerCTC:
    if isinstance(cfg, dict):
        known = ConformerConfig.__dataclass_fields__
        cfg = ConformerConfig(**{k: v for k, v in cfg.items() if k in known})
    return ConformerCTC(cfg)


def noam_cosine_lr(step: int, peak_lr: float, warmup: int, total: int, min_ratio: float = 0.05) -> float:
    """Linear warmup to peak_lr, then cosine decay to min_ratio × peak_lr at `total` steps."""
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))
