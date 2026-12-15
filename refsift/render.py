"""Dual RGB rasterization with shared projection, visibility and opacity."""

import math

import torch

from .cuda.ops import (
    fully_fused_projection,
    isect_offset_encode,
    isect_tiles,
    rasterize_to_pixels,
    spherical_harmonics,
)


def rasterize(
    means, quats, scales, opacities, enhanced, low, pose, K, width, height, degree=None
):
    view = torch.linalg.inv(pose)
    radii, screen, depths, conics, _ = fully_fused_projection(
        means,
        None,
        quats,
        scales,
        view,
        K,
        width,
        height,
        eps2d=0.3,
        packed=False,
        near_plane=0.01,
        far_plane=1e10,
    )
    tiles_w, tiles_h = math.ceil(width / 16), math.ceil(height / 16)
    _, intersections, ids = isect_tiles(screen, radii, depths, 16, tiles_w, tiles_h, packed=False)
    offsets = isect_offset_encode(intersections, len(K), tiles_w, tiles_h)
    opacity = opacities.expand(len(K), -1)

    def draw(colors):
        colors = colors.unsqueeze(0).expand(len(K), *colors.shape)
        if degree is not None:
            directions = means[None] - torch.inverse(view)[:, None, :3, 3]
            colors = (
                spherical_harmonics(degree, directions, colors, masks=radii > 0) + 0.5
            ).clamp_min(0.0)
        return rasterize_to_pixels(
            screen, conics, colors, opacity, width, height, 16, offsets, ids, packed=False
        )

    rgb, alpha = draw(enhanced)
    low_rgb = draw(low)[0] if low is not None else None
    return rgb, low_rgb, alpha, dict(means2d=screen, radii=radii, width=width, height=height)


def render_scene(splats, pose, K, width, height, degree):
    colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
    low = colors * splats["adjust_k"] + splats["adjust_b"]
    return rasterize(
        splats["means3d"],
        splats["quats"],
        splats["scales"].exp(),
        splats["opacities"].sigmoid(),
        colors,
        low,
        pose,
        K,
        width,
        height,
        degree,
    )
