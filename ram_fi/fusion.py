"""Trainable reliability-aware fusion over synchronized windows of expert evidence."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Architecture:
    # Each expert emits [fake log odds, quality in 0..1, ...embedding].
    widths: dict[str, int]
    hidden: int = 64
    heads: int = 4
    layers: int = 2
    dropout: float = 0.15

    def __post_init__(self):
        if not self.widths or min(self.widths.values()) < 2:
            raise ValueError("At least one specialist with logit and quality required")
        if self.hidden % self.heads or self.hidden % 2 or self.layers < 1:
            raise ValueError("Invalid attention configuration")


def masked_softmax(x, mask):
    # Finite even for an entirely missing window.
    x = x.masked_fill(~mask, torch.finfo(x.dtype).min)
    p = torch.softmax(x, -1) * mask
    return p / p.sum(-1, keepdim=True).clamp_min(1e-6)


class Fusion(nn.Module):
    """Input [batch, time, expert, max_width], Boolean presence, seconds [B,T].

    Missing values are removed before projection. Expert IDs are implicit in
    distinct encoders. The gate learns to compare each expert with the context.
    """
    def __init__(self, config: Architecture):
        super().__init__()
        self.config = config
        h = config.hidden
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, h))
            for d in config.widths.values()
        )
        self.context = nn.MultiheadAttention(h, config.heads, config.dropout, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(2*h + 3, h), nn.GELU(), nn.Linear(h, 1))
        self.merge = nn.Sequential(nn.Linear(2*h + 2, h), nn.LayerNorm(h))
        layer = nn.TransformerEncoderLayer(
            h, config.heads, 3*h, config.dropout, activation="gelu",
            batch_first=True, norm_first=True
        )
        self.temporal = nn.TransformerEncoder(layer, config.layers, nn.LayerNorm(h),
                                              enable_nested_tensor=False)
        self.pool = nn.Linear(h, 1)
        self.classify = nn.Linear(h, 1)
        self.register_buffer("frequencies", 10000.0 ** (-torch.arange(0, h, 2).float()/h))

    def forward(self, x, present, seconds):
        b, t, m, width = x.shape
        if (m != len(self.encoders) or width != max(self.config.widths.values())
                or present.shape != (b,t,m) or present.dtype != torch.bool
                or seconds.shape != (b,t)):
            raise ValueError("Input shape or mask incompatible with model")
        valid = present.any(-1)
        if not valid.any(1).all():
            raise ValueError("An item has no usable specialist evidence")
        x = x.masked_fill(~present.unsqueeze(-1), 0)
        seconds = seconds.masked_fill(~valid, 0)
        if not torch.isfinite(x).all() or not torch.isfinite(seconds).all():
            raise ValueError("Nonfinite evidence")
        scores, quality = x[...,0], x[...,1]
        if (quality < 0).any() or (quality > 1).any():
            raise ValueError("Quality outside [0,1]")
        z = torch.stack([enc(x[:,:,i,:d]) for i,(enc,d) in
                         enumerate(zip(self.encoders, self.config.widths.values()))], dim=2)
        flat = z.flatten(0,1)
        mask = present.reshape(b*t, m).clone()
        mask[:,0] |= ~mask.any(1)
        ctx = self.context(flat, flat, flat, key_padding_mask=~mask,
                           need_weights=False)[0].reshape_as(z)
        p = scores.sigmoid()
        avg = (p * present).sum(2, keepdim=True) / present.sum(2, keepdim=True).clamp_min(1)
        stats = torch.stack((quality, p, (p - avg).abs()), dim=-1)
        gate = self.gate(torch.cat((z, ctx, stats), -1)).squeeze(-1)
        weights = masked_softmax(gate, present)
        features = torch.cat((z, ctx, scores.unsqueeze(-1), stats[...,2:]), dim=-1)
        mixed = self.merge((features * weights.unsqueeze(-1)).sum(2))
        phase = seconds.unsqueeze(-1) * self.frequencies
        pos = torch.cat((phase.cos(), phase.sin()), dim=-1)
        temporal = self.temporal(mixed + pos, src_key_padding_mask=~valid)
        attention = masked_softmax(self.pool(temporal).squeeze(-1), valid)
        local = self.classify(temporal).squeeze(-1).masked_fill(~valid, 0)
        return {"logit": (local * attention).sum(-1), "window_logits": local,
                "weights": weights, "time_weights": attention, "valid": valid}


def objective(output, labels, window_labels=None, pos_weight=None):
    loss = F.binary_cross_entropy_with_logits(output["logit"], labels, pos_weight=pos_weight)
    if window_labels is not None:
        annotated = output["valid"] & (window_labels >= 0)
        if annotated.any():
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(
                output["window_logits"][annotated], window_labels[annotated])
    return loss


def drop_modalities(mask, probability):
    """Whole-channel dropout. Preserve the original when no evidence would remain."""
    keep = torch.rand((mask.size(0), 1, mask.size(2)), device=mask.device) >= probability
    new = mask & keep
    return torch.where(new.any((1,2), keepdim=True), new, mask)
