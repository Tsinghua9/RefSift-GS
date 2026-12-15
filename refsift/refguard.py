"""Local reference reliability from appearance and semantic agreement."""

import math
import numpy as np
import torch
from torch import Tensor
from .dino import dino_cosine_mask, normalization


def residual_mask(
    render: Tensor,
    ref: Tensor,
    keep_quantile: float,
    softness: float,
    min_weight: float,
) -> Tensor:
    """Build a soft reliability mask from RGB residuals."""
    diff = (render.detach().clamp(0.0, 1.0) - ref.detach().clamp(0.0, 1.0)).abs()
    diff_gray = diff.mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
    batch = diff_gray.shape[0]
    flat = diff_gray.flatten(1)
    qv = float(np.clip(keep_quantile, 0.05, 0.98))
    # RefGuard sets a separate residual threshold for each reference image.
    threshold = torch.quantile(flat, qv, dim=1).view(batch, 1, 1, 1).clamp_min(1e-4)
    mask = torch.sigmoid((threshold - diff_gray) / (float(softness) * threshold + 1e-6))
    min_w = float(np.clip(min_weight, 0.0, 0.5))
    return (min_w + (1.0 - min_w) * mask).detach()


@torch.no_grad()
def reliability(render, reference, model, adaptive_gate, max_size=350, *,
                cue="hybrid", quantile=0.8, dino_threshold=0.35, fields=None):
    if cue == "dense":
        return torch.ones_like(render[..., :1]).permute(0, 3, 1, 2)
    if cue == "trim":
        diff = (render.clamp(0, 1) - reference.clamp(0, 1)).abs().mean(-1)
        cutoff = torch.quantile(diff.flatten(1), quantile, dim=1)[:, None, None]
        return (diff <= cutoff).to(render.dtype).unsqueeze(1)
    if cue != "dino":
        rgb = residual_mask(render, reference, keep_quantile=quantile, softness=0.15, min_weight=0.02)
        if cue == "residual":
            return rgb
    mean, std = normalization(render.device)
    semantic, cosine = dino_cosine_mask(
        model,
        mean,
        std,
        render,
        reference,
        max_size,
        threshold=dino_threshold,
        softness=0.12,
        min_weight=0.02,
    )
    if cue == "dino":
        return semantic
    if fields is not None:
        fields.update(residual=rgb, dino=semantic)
    # Eq. (3) combines residual and DINOv2 cues into pixel reliability M_soft.
    mask = (rgb.pow(0.25) * semantic).clamp_min(0.02)
    if adaptive_gate:
        # Eq. (4) interpolates between dense supervision and M_soft for each reference.
        gate = 1 / (1 + math.exp(-float(np.clip((0.8 - cosine) / 0.05, -20, 20))))
        mask = (1 - gate) * torch.ones_like(mask) + gate * mask
    return mask
