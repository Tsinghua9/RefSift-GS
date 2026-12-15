"""Frozen DINOv2 ViT-S/14 with registers."""

import os
import math
from typing import Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def load_dino(device, repo_dir=None):
    local = repo_dir or os.getenv("DINO_REPO_DIR")
    if local:
        model = torch.hub.load(str(local), "dinov2_vits14_reg", source="local")
    else:
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", trust_repo=True)
    return model.eval().requires_grad_(False).to(device)


def normalization(device):
    def channel(values):
        return torch.tensor(values, dtype=torch.float32, device=device).view(1, 3, 1, 1) / 255.0

    return channel([123.675, 116.28, 103.53]), channel([58.395, 57.12, 57.375])


def prepare_input(x: Tensor, max_size: int, mean: Tensor, std: Tensor) -> Tensor:
    """Convert BHWC RGB [0,1] to normalized BCHW input with 14-pixel alignment."""
    x = x.detach().clamp(0.0, 1.0).permute(0, 3, 1, 2)
    height, width = x.shape[-2:]
    max_size = int(max_size)
    if max_size > 0 and max(height, width) > max_size:
        scale = min(max_size / float(height), max_size / float(width))
        new_h = max(14, int(round(height * scale)))
        new_w = max(14, int(round(width * scale)))
        new_h = int(math.ceil(new_h / 14.0) * 14)
        new_w = int(math.ceil(new_w / 14.0) * 14)
        x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
    else:
        new_h = int(math.ceil(height / 14.0) * 14)
        new_w = int(math.ceil(width / 14.0) * 14)
        if new_h != height or new_w != width:
            x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
    return (x - mean) / std


@torch.no_grad()
def dino_cosine_mask(
    model,
    mean: Tensor,
    std: Tensor,
    render: Tensor,
    ref: Tensor,
    max_size: int,
    threshold: float,
    softness: float,
    min_weight: float,
) -> Tuple[Tensor, float]:
    """Build a soft reliability mask from frozen DINO feature cosine similarity."""
    render_in = prepare_input(render, max_size=max_size, mean=mean, std=std)
    ref_in = prepare_input(ref, max_size=max_size, mean=mean, std=std)
    feat_render = model.get_intermediate_layers(render_in, n=1, reshape=True)[-1]
    feat_ref = model.get_intermediate_layers(ref_in, n=1, reshape=True)[-1]
    cosine = F.cosine_similarity(feat_render, feat_ref, dim=1, eps=1e-6).unsqueeze(1)
    cosine = F.interpolate(
        cosine,
        size=(render.shape[1], render.shape[2]),
        mode="bilinear",
        align_corners=False,
    )
    mask = torch.sigmoid((cosine - float(threshold)) / (float(softness) + 1e-6))
    min_w = float(np.clip(min_weight, 0.0, 0.5))
    mask = min_w + (1.0 - min_w) * mask
    return mask.detach(), float(cosine.mean().detach().cpu())
