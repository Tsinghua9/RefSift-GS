"""Table 3 controls sharing the scene model, sampler and rendering path."""

import torch
from torch.nn import functional as F


def uncertain_gate(mask):
    return torch.sigmoid((mask - 0.25) / 0.08) * torch.sigmoid((0.85 - mask) / 0.08)


def smooth_2d(mask):
    # The image-space control has no Gaussian warm-up or geometry gate.
    local = F.avg_pool2d(mask.detach(), kernel_size=31, stride=1, padding=15)
    gate = uncertain_gate(mask)
    return (mask * (1 - gate + gate * (0.9 + 0.1 * local))).clamp(0, 1).detach()


def update_ema(logits, prior, seed_bce, seeds):
    """Aggregate visible seeds without backpropagating an auxiliary training loss."""
    loss = (seed_bce * seeds).sum() / seeds.sum().clamp_min(1)
    gradient = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    visibility = torch.autograd.grad(prior.sum(), logits)[0].abs()
    with torch.no_grad():
        current = logits.sigmoid()
        observed = (current - gradient / visibility.clamp_min(1e-6)).clamp(0, 1)
        updated = torch.where(visibility > 1e-8, 0.95 * current + 0.05 * observed, current)
        logits.copy_(torch.logit(updated.clamp(1e-4, 1 - 1e-4)))
