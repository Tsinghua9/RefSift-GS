"""Reliability-gated enhanced target construction."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def mask_to_bhwc(mask: Tensor) -> Tensor:
    """Convert a [B,1,H,W] mask to [B,H,W,1]."""
    return mask.permute(0, 2, 3, 1)


def masked_l1_loss(render: Tensor, ref: Tensor, mask: Tensor) -> Tensor:
    """Reference L1 loss over reliable pixels only."""
    mask_bhwc = mask_to_bhwc(mask)
    # Eq. (13) normalizes the pixel loss by total reliability across RGB channels.
    return ((render - ref).abs() * mask_bhwc).sum() / (mask_bhwc.sum() * 3.0 + 1e-6)


def build_target_replacement(render: Tensor, ref: Tensor, mask: Tensor) -> Tensor:
    """Build T = M * R_ref + (1-M) * stopgrad(C_enh)."""
    mask_bhwc = mask_to_bhwc(mask)
    # Eq. (12) uses the stop-gradient render where the SSIM target is unreliable.
    target = mask_bhwc * ref + (1.0 - mask_bhwc) * render.detach().clamp(0.0, 1.0)
    return target.detach()


def align_exposure(warmup_render, ref):
    """Robust global RGB affine fit from the warm-up render to the reference."""
    x = warmup_render[::4, ::4].reshape(-1, 3)
    y = ref[::4, ::4].reshape(-1, 3)
    keep = np.ones(len(x), dtype=bool)
    for _ in range(5):
        mx, my = x[keep].mean(0), y[keep].mean(0)
        centered = x[keep] - mx
        gain = (
            (centered * (y[keep] - my)).mean(0) / np.maximum((centered**2).mean(0), 1e-5)
        ).clip(0.5, 2)
        offset = np.median(y[keep] - x[keep] * gain, axis=0)
        error = np.abs(x * gain + offset - y).mean(1)
        keep = error <= np.quantile(error, 0.7)
    return (warmup_render * gain + offset).clip(0, 1)


RELIABILITY_LOW, RELIABILITY_HIGH = 0.4, 0.6
ANCHOR_WEIGHT = 0.4


def fallback_fraction(reliability):
    # On RealRef-15, poor agreement with the reference favors the frozen anchor (Appendix J).
    t = ((reliability - RELIABILITY_LOW) / (RELIABILITY_HIGH - RELIABILITY_LOW)).clamp(0, 1)
    return 1 - t.square() * (3 - 2 * t)


def combine_targets(reference, online_weight, anchor, fraction):
    # Mix the online reference with the exposure-aligned anchor and retain the total weight.
    w_ref = (1 - fraction) * online_weight
    w_anchor = fraction * ANCHOR_WEIGHT
    total = w_ref + w_anchor
    mix = (w_anchor / total.clamp_min(1e-8)).permute(0, 2, 3, 1)
    return torch.lerp(reference, anchor, mix), total
