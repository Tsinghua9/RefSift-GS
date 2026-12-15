"""Fit a scalar trust field from confident seeds and refine uncertain pixels."""

import math

import torch
import torch.nn.functional as F
from .render import rasterize
from .controls import smooth_2d, uncertain_gate, update_ema


def render_trust(splats, pose, K, width, height):
    # PG-Trust projects sigmoid trust values with detached geometry and opacity (Eq. 5).
    colors = splats["trust_logit"].sigmoid().expand(-1, 3)
    rgb, _, alpha, _ = rasterize(
        splats["means3d"].detach(),
        splats["quats"].detach(),
        splats["scales"].detach().exp(),
        splats["opacities"].detach().sigmoid(),
        colors,
        None,
        pose,
        K,
        width,
        height,
    )
    trust = (rgb[..., :1] / alpha.clamp_min(1e-6)).permute(0, 3, 1, 2).clamp(0, 1)
    return trust, alpha.permute(0, 3, 1, 2) > 0.02


def refine(mask, splats, pose, K, alpha, step, cfg, fields=None):
    zero = mask.new_zeros(())
    if cfg.refinement == "none" or step < cfg.trust_start:
        return mask, zero
    if cfg.refinement == "smooth2d":
        return smooth_2d(mask), zero
    mismatch = 1 / (1 + math.exp((mask.mean().item() - 0.8) / 0.04))
    if mismatch <= 1e-3 and fields is None:
        return mask, zero
    prior, visible = render_trust(splats, pose, K, mask.shape[3], mask.shape[2])
    # Eq. (6) assigns neutral trust where the projected Gaussians offer no support.
    prior = torch.where(visible, prior, 1.0)
    if fields is not None:
        fields.update(pg_trust=prior.detach(), visible=visible)
        if mismatch <= 1e-3:
            return mask, zero
    # Confident visible seeds train trust across views via weighted BCE (Eqs. 7–9).
    positive, negative = mask >= 0.85, mask <= 0.25
    if ((positive | negative) & visible).float().mean() < 0.005:
        return mask, zero

    geometry = torch.sigmoid((alpha.detach().permute(0, 3, 1, 2) - 0.65) / 0.1)
    weights = (
        positive.float() + negative.float() * cfg.negative_seed_weight * geometry
    ) * visible
    bce = F.binary_cross_entropy(prior.clamp(1e-4, 1 - 1e-4), positive.float(), reduction="none")
    if cfg.refinement == "ema":
        update_ema(splats["trust_logit"], prior, bce, (positive | negative) & visible)
        trust_loss = zero
    else:
        trust_loss = (
            cfg.trust_loss_weight * mismatch * (bce * weights).sum() / weights.sum().clamp_min(1)
        )
    ramp = min((step - cfg.trust_start) / 1000.0, 1.0)
    # The full method uses detached trust to attenuate uncertain pixels (Eqs. 10–11).
    uncertain = 1.0 if cfg.refinement == "pg_all" else uncertain_gate(mask)
    blend = cfg.trust_blend * ramp * mismatch * (0.25 + 0.75 * geometry) * uncertain
    factor = cfg.trust_floor + (1 - cfg.trust_floor) * prior.detach()
    return (mask * (1 - blend + blend * factor)).clamp(0, 1).detach(), trust_loss
