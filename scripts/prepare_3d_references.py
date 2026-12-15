#!/usr/bin/env python3
"""Project one world-space occluder into reference images for RefSift-GS.

Use --object-type asset_card with a foreground image for the paper protocol.
Image, mask and depth folders are written separately beneath --out-name.
The regular trainer reads only the image folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
from pycolmap import SceneManager

try:
    from PIL import Image
except ImportError:  # pragma: no cover - fallback is used only on minimal envs.
    Image = None

try:
    import trimesh
except ImportError:  # pragma: no cover - mesh mode is optional.
    trimesh = None


@dataclass
class CameraView:
    name: str
    path: Path
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist: Tuple[float, float, float, float]
    world_to_cam: np.ndarray


def _natural_key(path: Path):
    stem = path.stem
    return (0, int(stem)) if stem.isdigit() else (1, stem)


def _resolve_image(high_dir: Path, image_name: str) -> Optional[Path]:
    candidates = [
        high_dir / image_name,
        high_dir / Path(image_name).name,
    ]
    expanded = []
    for p in candidates:
        expanded.append(p)
        base = p.with_suffix("")
        if p.suffix:
            expanded.extend([base.with_suffix(p.suffix.lower()), base.with_suffix(p.suffix.upper())])
    for p in expanded:
        if p.exists():
            return p
    return None


def _camera_distortion_params(cam) -> Tuple[float, float, float, float]:
    """Return OpenCV-style k1, k2, p1, p2. Missing terms are set to zero."""
    k1 = float(getattr(cam, "k1", 0.0) or 0.0)
    k2 = float(getattr(cam, "k2", 0.0) or 0.0)
    p1 = float(getattr(cam, "p1", 0.0) or 0.0)
    p2 = float(getattr(cam, "p2", 0.0) or 0.0)
    return k1, k2, p1, p2


def _project_point(view: CameraView, point_world: np.ndarray) -> Optional[Tuple[float, float, float]]:
    pc = view.world_to_cam[:3, :3] @ point_world + view.world_to_cam[:3, 3]
    z = float(pc[2])
    if z <= 1e-6:
        return None
    x = float(pc[0] / z)
    y = float(pc[1] / z)
    k1, k2, p1, p2 = view.dist
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    u = view.fx * xd + view.cx
    v = view.fy * yd + view.cy
    return u, v, z


def _load_scene_views(
    scene_dir: Path,
    colmap_subdir: str,
    reference_subdir: str,
) -> Tuple[List[CameraView], np.ndarray]:
    colmap_dir = scene_dir / colmap_subdir / "0"
    if not colmap_dir.exists():
        colmap_dir = scene_dir / colmap_subdir
    if not colmap_dir.exists():
        raise FileNotFoundError(f"Missing COLMAP directory: {colmap_dir}")

    high_dir = scene_dir / reference_subdir
    if not high_dir.is_dir():
        raise FileNotFoundError(f"Missing reference directory: {high_dir}")

    manager = SceneManager(str(colmap_dir), image_path=str(high_dir))
    manager.load_cameras()
    manager.load_images()
    manager.load_points3D()

    bottom = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    views: List[CameraView] = []
    for image_id in sorted(manager.images.keys()):
        im = manager.images[image_id]
        image_path = _resolve_image(high_dir, im.name)
        if image_path is None:
            continue
        cam = manager.cameras[im.camera_id]
        actual = imageio.imread(image_path)
        actual_h, actual_w = actual.shape[:2]
        scale_x = float(actual_w) / max(float(cam.width), 1.0)
        scale_y = float(actual_h) / max(float(cam.height), 1.0)
        rot = im.R().astype(np.float64)
        trans = im.tvec.reshape(3, 1).astype(np.float64)
        w2c = np.concatenate([np.concatenate([rot, trans], axis=1), bottom], axis=0)
        views.append(
            CameraView(
                name=im.name,
                path=image_path,
                width=int(actual_w),
                height=int(actual_h),
                fx=float(cam.fx) * scale_x,
                fy=float(cam.fy) * scale_y,
                cx=float(cam.cx) * scale_x,
                cy=float(cam.cy) * scale_y,
                dist=_camera_distortion_params(cam),
                world_to_cam=w2c,
            )
        )

    points = manager.points3D.astype(np.float64)
    points = points[np.isfinite(points).all(axis=1)]
    if len(views) == 0:
        raise RuntimeError(f"No reference images matched COLMAP images in {scene_dir}")
    if len(points) == 0:
        raise RuntimeError(f"No sparse points found in {colmap_dir}")
    return views, points


def _choose_anchor_point(
    views: List[CameraView],
    points: np.ndarray,
    seed: int,
    max_candidates: int,
    min_visible_fraction: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    if len(points) > max_candidates:
        idx = rng.choice(len(points), size=max_candidates, replace=False)
        candidates = points[idx]
    else:
        candidates = points

    best_point = None
    best_score = -1e18
    best_stats: Dict[str, float] = {}
    min_visible = max(2, int(math.ceil(len(views) * min_visible_fraction)))

    for p in candidates:
        visible = 0
        centrality = []
        depths = []
        for view in views:
            proj = _project_point(view, p)
            if proj is None:
                continue
            u, v, z = proj
            if 0.0 <= u < view.width and 0.0 <= v < view.height:
                visible += 1
                du = (u - 0.5 * view.width) / max(1.0, 0.5 * view.width)
                dv = (v - 0.5 * view.height) / max(1.0, 0.5 * view.height)
                centrality.append(du * du + dv * dv)
                depths.append(z)
        if visible < min_visible:
            continue
        mean_centrality = float(np.mean(centrality)) if centrality else 1e9
        depth_spread = float(np.std(depths) / max(np.mean(depths), 1e-6)) if depths else 1e9
        score = 100.0 * visible - 20.0 * mean_centrality - depth_spread
        if score > best_score:
            best_score = score
            best_point = p.copy()
            best_stats = {
                "visible_views": float(visible),
                "visible_fraction": float(visible / len(views)),
                "mean_centrality": mean_centrality,
                "depth_mean": float(np.mean(depths)),
                "depth_std": float(np.std(depths)),
                "score": float(score),
            }

    if best_point is None:
        # Fallback to robust scene center if sparse visibility is unusually poor.
        best_point = np.median(points, axis=0)
        best_stats = {
            "visible_views": 0.0,
            "visible_fraction": 0.0,
            "mean_centrality": float("nan"),
            "depth_mean": float("nan"),
            "depth_std": float("nan"),
            "score": float("nan"),
            "fallback": 1.0,
        }
    return best_point, best_stats


def _estimate_radius_for_ratio(
    views: List[CameraView],
    center: np.ndarray,
    target_ratio: float,
) -> float:
    coeffs = []
    for view in views:
        proj = _project_point(view, center)
        if proj is None:
            continue
        u, v, z = proj
        if -0.25 * view.width <= u <= 1.25 * view.width and -0.25 * view.height <= v <= 1.25 * view.height:
            coeff = math.pi * view.fx * view.fy / max(1e-8, z * z * view.width * view.height)
            coeffs.append(coeff)
    if not coeffs:
        raise RuntimeError("Cannot estimate radius: anchor is not projectable in any view.")
    return math.sqrt(max(target_ratio, 1e-6) / max(float(np.mean(coeffs)), 1e-12))


def _parse_color(text: str) -> np.ndarray:
    if text.startswith("#") and len(text) == 7:
        return np.array(
            [int(text[1:3], 16), int(text[3:5], 16), int(text[5:7], 16)], dtype=np.float32
        ) / 255.0
    vals = [float(x) for x in text.split(",")]
    if len(vals) != 3:
        raise ValueError("--color must be '#RRGGBB' or 'r,g,b'")
    arr = np.array(vals, dtype=np.float32)
    if arr.max() > 1.0:
        arr /= 255.0
    return np.clip(arr, 0.0, 1.0)


def _load_asset_rgba(path: Optional[Path]) -> Optional[np.ndarray]:
    if path is None:
        return None

    # Keep asset-card occluders consistent with the original LOM 2D cat
    # benchmark: RGB assets are not treated as fully opaque rectangles.  The
    # sibling script extracts the foreground with alpha/green-screen/checkerboard
    # heuristics, keeps the largest component, fills holes, and crops to bbox.
    try:
        from prepare_2d_references import load_occluder
    except ImportError as exc:  # pragma: no cover - import path issue only.
        raise ImportError(
            "asset_card foreground extraction requires the sibling "
            "prepare_2d_references.py script to be importable"
        ) from exc

    rgb, alpha = load_occluder(path, mask_path=None)
    return np.concatenate([rgb, alpha[..., None]], axis=-1).astype(np.float32)


def _resize_rgba(asset: np.ndarray, width: int, height: int) -> np.ndarray:
    width = max(1, int(width))
    height = max(1, int(height))
    if Image is not None:
        pil = Image.fromarray((np.clip(asset, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGBA")
        resampling = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
        return np.asarray(pil.resize((width, height), resampling)).astype(np.float32) / 255.0
    # Nearest-neighbor fallback.  This keeps the generator usable even if Pillow
    # is unavailable, though antialiasing quality is lower.
    ys = np.linspace(0, asset.shape[0] - 1, height).round().astype(np.int64)
    xs = np.linspace(0, asset.shape[1] - 1, width).round().astype(np.int64)
    return asset[ys[:, None], xs[None, :]]


def _render_sphere_overlay(
    image: np.ndarray,
    view: CameraView,
    center: np.ndarray,
    radius: float,
    color: np.ndarray,
    opacity: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    proj = _project_point(view, center)
    mask = np.zeros((h, w), dtype=np.float32)
    depth = np.zeros((h, w), dtype=np.float32)
    if proj is None:
        return image, mask, depth
    u, v, z = proj
    if z <= radius:
        return image, mask, depth
    rx = abs(view.fx * radius / z)
    ry = abs(view.fy * radius / z)
    if rx < 2.0 or ry < 2.0:
        return image, mask, depth

    x0 = max(0, int(math.floor(u - rx - 3)))
    x1 = min(w, int(math.ceil(u + rx + 3)))
    y0 = max(0, int(math.floor(v - ry - 3)))
    y1 = min(h, int(math.ceil(v + ry + 3)))
    if x0 >= x1 or y0 >= y1:
        return image, mask, depth

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = (xx - float(u)) / max(float(rx), 1e-6)
    dy = (yy - float(v)) / max(float(ry), 1e-6)
    r2 = dx * dx + dy * dy
    inside = r2 <= 1.0
    if not inside.any():
        return image, mask, depth

    # Soft 1-pixel boundary in normalized ellipse coordinates.
    edge = 1.0 / max(float(rx), float(ry), 1.0)
    alpha = np.clip((1.0 - np.sqrt(np.maximum(r2, 0.0))) / max(edge, 1e-4), 0.0, 1.0)
    alpha *= inside.astype(np.float32) * float(np.clip(opacity, 0.0, 1.0))

    nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    normal = np.stack([dx, -dy, nz], axis=-1)
    light = np.array([-0.35, -0.55, 0.76], dtype=np.float32)
    light /= np.linalg.norm(light) + 1e-8
    lambert = np.clip((normal * light.reshape(1, 1, 3)).sum(axis=-1), 0.0, 1.0)
    shade = 0.35 + 0.65 * lambert
    # Add subtle longitude-like bands so the occluder has object texture.
    bands = 0.92 + 0.08 * np.sin(12.0 * np.arctan2(dy, dx) + 4.0 * nz)
    sphere_rgb = np.clip(color.reshape(1, 1, 3) * shade[..., None] * bands[..., None], 0.0, 1.0)

    out = image.copy()
    region = out[y0:y1, x0:x1]
    a3 = alpha[..., None]
    out[y0:y1, x0:x1] = a3 * sphere_rgb + (1.0 - a3) * region
    mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], alpha)
    # Approximate front-surface depth of the sphere in camera z.
    depth_patch = np.maximum(0.0, float(z) - radius * nz)
    depth[y0:y1, x0:x1] = np.where(alpha > 0.0, depth_patch, 0.0)
    return np.clip(out, 0.0, 1.0), mask, depth


def _render_plant_card_overlay(
    image: np.ndarray,
    view: CameraView,
    center: np.ndarray,
    radius: float,
    opacity: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render a stylized plant-shaped 3D-anchored billboard.

    This is intentionally a simple procedural occluder: it is more visually
    pleasant than a debug sphere, while still sharing one 3D center and object
    scale across all views.  It is a benchmark contaminant, not a photorealistic
    object insertion renderer.
    """
    h, w = image.shape[:2]
    proj = _project_point(view, center)
    mask = np.zeros((h, w), dtype=np.float32)
    depth = np.zeros((h, w), dtype=np.float32)
    if proj is None:
        return image, mask, depth
    u, v, z = proj
    if z <= radius:
        return image, mask, depth

    # Match sphere area roughly: 4 * 0.78 * 1.00 ~= pi.
    rx = abs(view.fx * radius / z) * 0.78
    ry = abs(view.fy * radius / z) * 1.00
    if rx < 2.0 or ry < 2.0:
        return image, mask, depth

    x0 = max(0, int(math.floor(u - rx - 4)))
    x1 = min(w, int(math.ceil(u + rx + 4)))
    y0 = max(0, int(math.floor(v - ry - 4)))
    y1 = min(h, int(math.ceil(v + ry + 4)))
    if x0 >= x1 or y0 >= y1:
        return image, mask, depth

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    x = (xx - float(u)) / max(float(rx), 1e-6)
    y = (yy - float(v)) / max(float(ry), 1e-6)

    def ellipse(cx: float, cy: float, sx: float, sy: float) -> np.ndarray:
        return ((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2 <= 1.0

    # Leaves: several overlapping ellipses form a readable plant silhouette.
    leaf = (
        ellipse(-0.32, -0.35, 0.42, 0.34)
        | ellipse(0.28, -0.37, 0.43, 0.35)
        | ellipse(0.00, -0.55, 0.36, 0.42)
        | ellipse(-0.10, -0.12, 0.34, 0.35)
        | ellipse(0.20, -0.08, 0.30, 0.32)
    )
    stem = (np.abs(x) < 0.055) & (y > -0.30) & (y < 0.45)
    pot_width = 0.28 + 0.18 * np.clip(y, 0.0, 1.0)
    pot = (y > 0.20) & (y < 0.82) & (np.abs(x) < pot_width)
    rim = (y > 0.12) & (y < 0.27) & (np.abs(x) < 0.48)

    inside = leaf | stem | pot | rim
    if not inside.any():
        return image, mask, depth

    # Soft boundary from local distance-like falloff.
    edge = 1.5 / max(float(rx), float(ry), 1.0)
    # Supersimple antialiasing: soften one normalized-pixel shell around shape.
    neighbor_count = inside.astype(np.float32)
    for sx, sy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        neighbor_count += np.roll(np.roll(inside, sy, axis=0), sx, axis=1).astype(np.float32)
    alpha = np.where(inside, 1.0, np.clip(neighbor_count / 5.0, 0.0, 1.0) * edge * 12.0)
    alpha = np.clip(alpha, 0.0, 1.0) * float(np.clip(opacity, 0.0, 1.0))

    rgb = np.zeros((*alpha.shape, 3), dtype=np.float32)
    leaf_color = np.array([0.10, 0.48, 0.25], dtype=np.float32)
    leaf_hi = np.array([0.28, 0.72, 0.38], dtype=np.float32)
    stem_color = np.array([0.27, 0.42, 0.18], dtype=np.float32)
    pot_color = np.array([0.72, 0.33, 0.16], dtype=np.float32)
    pot_hi = np.array([0.94, 0.52, 0.25], dtype=np.float32)
    shade = 0.82 + 0.18 * np.clip(-0.6 * x - 0.7 * y + 0.6, 0.0, 1.0)
    leaf_mix = 0.5 + 0.5 * np.sin(9.0 * x - 5.0 * y)
    rgb[leaf] = (
        leaf_color.reshape(1, 1, 3) * (1.0 - leaf_mix[..., None] * 0.22)
        + leaf_hi.reshape(1, 1, 3) * (leaf_mix[..., None] * 0.22)
    )[leaf]
    rgb[stem] = stem_color
    pot_mix = 0.5 + 0.5 * np.sin(18.0 * x + 2.0)
    pot_rgb = pot_color.reshape(1, 1, 3) * (1.0 - 0.18 * pot_mix[..., None]) + pot_hi.reshape(
        1, 1, 3
    ) * (0.18 * pot_mix[..., None])
    rgb[pot | rim] = pot_rgb[pot | rim]
    rgb *= shade[..., None]

    out = image.copy()
    region = out[y0:y1, x0:x1]
    a3 = alpha[..., None]
    out[y0:y1, x0:x1] = a3 * rgb + (1.0 - a3) * region
    mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], alpha)
    depth[y0:y1, x0:x1] = np.where(alpha > 0.0, float(z), 0.0)
    return np.clip(out, 0.0, 1.0), mask, depth


def _render_asset_card_overlay(
    image: np.ndarray,
    view: CameraView,
    center: np.ndarray,
    radius: float,
    opacity: float,
    asset_rgba: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render an external RGBA object as a 3D-anchored camera-facing card."""
    h, w = image.shape[:2]
    proj = _project_point(view, center)
    mask = np.zeros((h, w), dtype=np.float32)
    depth = np.zeros((h, w), dtype=np.float32)
    if proj is None:
        return image, mask, depth
    u, v, z = proj
    if z <= radius:
        return image, mask, depth

    card_h = abs(2.0 * view.fy * radius / z)
    aspect = float(asset_rgba.shape[1]) / max(float(asset_rgba.shape[0]), 1.0)
    card_w = card_h * aspect
    if card_w < 2.0 or card_h < 2.0:
        return image, mask, depth

    full_w = max(1, int(round(card_w)))
    full_h = max(1, int(round(card_h)))
    x0_full = int(round(float(u) - 0.5 * full_w))
    y0_full = int(round(float(v) - 0.5 * full_h))
    x1_full = x0_full + full_w
    y1_full = y0_full + full_h

    x0 = max(0, x0_full)
    y0 = max(0, y0_full)
    x1 = min(w, x1_full)
    y1 = min(h, y1_full)
    if x0 >= x1 or y0 >= y1:
        return image, mask, depth

    asset_resized = _resize_rgba(asset_rgba, full_w, full_h)
    sx0 = x0 - x0_full
    sy0 = y0 - y0_full
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)
    crop = asset_resized[sy0:sy1, sx0:sx1]

    alpha = np.clip(crop[..., 3] * float(np.clip(opacity, 0.0, 1.0)), 0.0, 1.0)
    rgb = np.clip(crop[..., :3], 0.0, 1.0)
    out = image.copy()
    region = out[y0:y1, x0:x1]
    a3 = alpha[..., None]
    out[y0:y1, x0:x1] = a3 * rgb + (1.0 - a3) * region
    mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], alpha)
    depth[y0:y1, x0:x1] = np.where(alpha > 0.0, float(z), 0.0)
    return np.clip(out, 0.0, 1.0), mask, depth


def _rgba(color: Tuple[int, int, int]) -> np.ndarray:
    return np.array([color[0], color[1], color[2], 255], dtype=np.uint8)


def _transform_for_segment(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    direction = np.asarray(p1, dtype=np.float64) - np.asarray(p0, dtype=np.float64)
    length = float(np.linalg.norm(direction))
    if length <= 1e-8:
        return np.eye(4, dtype=np.float64)
    transform = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], direction / length)
    transform[:3, 3] = 0.5 * (np.asarray(p0, dtype=np.float64) + np.asarray(p1, dtype=np.float64))
    return transform


def _make_colored_ellipsoid(
    center: Tuple[float, float, float],
    radii: Tuple[float, float, float],
    color: Tuple[int, int, int],
) -> "trimesh.Trimesh":
    mesh = trimesh.creation.uv_sphere(radius=1.0, count=[16, 16])
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.diag(np.asarray(radii, dtype=np.float64))
    transform[:3, 3] = np.asarray(center, dtype=np.float64)
    mesh.apply_transform(transform)
    mesh.visual.face_colors = np.tile(_rgba(color), (len(mesh.faces), 1))
    return mesh


def _make_colored_capsule(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    radius: float,
    color: Tuple[int, int, int],
) -> "trimesh.Trimesh":
    p0_arr = np.asarray(p0, dtype=np.float64)
    p1_arr = np.asarray(p1, dtype=np.float64)
    height = max(float(np.linalg.norm(p1_arr - p0_arr)), radius * 2.0)
    mesh = trimesh.creation.capsule(height=height, radius=radius, count=[12, 12])
    mesh.apply_transform(_transform_for_segment(p0_arr, p1_arr))
    mesh.visual.face_colors = np.tile(_rgba(color), (len(mesh.faces), 1))
    return mesh


def _build_humanoid_mesh() -> "trimesh.Trimesh":
    """Create a small procedural 3D doll/mannequin mesh.

    Local axes are x=right, y=front, z=up.  The mesh is intentionally simple:
    it is a real vertices/faces object for multi-view rendering, but not a
    photorealistic scanned human.
    """
    if trimesh is None:
        raise ImportError("trimesh is required for --object-type mesh_humanoid")

    skin = (226, 178, 134)
    hair = (55, 42, 35)
    shirt = (58, 112, 178)
    pants = (48, 59, 82)
    shoe = (32, 29, 28)

    parts = [
        _make_colored_ellipsoid((0.0, 0.0, 1.05), (0.17, 0.15, 0.20), skin),
        _make_colored_ellipsoid((0.0, -0.02, 1.18), (0.18, 0.15, 0.08), hair),
        _make_colored_ellipsoid((0.0, 0.0, 0.60), (0.27, 0.16, 0.36), shirt),
        _make_colored_ellipsoid((0.0, 0.0, 0.20), (0.23, 0.14, 0.16), pants),
        _make_colored_capsule((-0.26, 0.0, 0.78), (-0.45, 0.02, 0.30), 0.055, shirt),
        _make_colored_capsule((0.26, 0.0, 0.78), (0.45, 0.02, 0.30), 0.055, shirt),
        _make_colored_ellipsoid((-0.47, 0.02, 0.25), (0.07, 0.055, 0.07), skin),
        _make_colored_ellipsoid((0.47, 0.02, 0.25), (0.07, 0.055, 0.07), skin),
        _make_colored_capsule((-0.12, 0.0, 0.10), (-0.20, 0.02, -0.50), 0.070, pants),
        _make_colored_capsule((0.12, 0.0, 0.10), (0.20, 0.02, -0.50), 0.070, pants),
        _make_colored_ellipsoid((-0.22, 0.10, -0.57), (0.12, 0.16, 0.045), shoe),
        _make_colored_ellipsoid((0.22, 0.10, -0.57), (0.12, 0.16, 0.045), shoe),
    ]
    mesh = trimesh.util.concatenate(parts)
    # Normalize around origin so radius_scale has predictable behavior.
    bounds = mesh.bounds
    center = 0.5 * (bounds[0] + bounds[1])
    height = max(float(bounds[1, 2] - bounds[0, 2]), 1e-6)
    mesh.vertices = (mesh.vertices - center) / height * 2.0
    return mesh


def _camera_center_world(view: CameraView) -> np.ndarray:
    rot = view.world_to_cam[:3, :3]
    trans = view.world_to_cam[:3, 3]
    return -rot.T @ trans


def _estimate_object_frame(views: List[CameraView], center: np.ndarray) -> np.ndarray:
    """Return basis columns [right, front, up] in world coordinates."""
    down_dirs = []
    camera_centers = []
    for view in views:
        rot = view.world_to_cam[:3, :3]
        down_dirs.append(rot.T @ np.array([0.0, 1.0, 0.0], dtype=np.float64))
        camera_centers.append(_camera_center_world(view))
    down = np.mean(np.stack(down_dirs, axis=0), axis=0)
    up = -down / (np.linalg.norm(down) + 1e-8)

    mean_camera = np.mean(np.stack(camera_centers, axis=0), axis=0)
    front = mean_camera - center
    front = front - up * float(np.dot(front, up))
    if np.linalg.norm(front) < 1e-8:
        front = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        front = front - up * float(np.dot(front, up))
    front = front / (np.linalg.norm(front) + 1e-8)
    right = np.cross(front, up)
    right = right / (np.linalg.norm(right) + 1e-8)
    front = np.cross(up, right)
    front = front / (np.linalg.norm(front) + 1e-8)
    return np.stack([right, front, up], axis=1)


def _project_points(view: CameraView, points_world: np.ndarray) -> np.ndarray:
    pc = (view.world_to_cam[:3, :3] @ points_world.T).T + view.world_to_cam[:3, 3]
    z = pc[:, 2]
    x = pc[:, 0] / np.maximum(z, 1e-8)
    y = pc[:, 1] / np.maximum(z, 1e-8)
    k1, k2, p1, p2 = view.dist
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    uvz = np.stack([view.fx * xd + view.cx, view.fy * yd + view.cy, z], axis=1)
    uvz[z <= 1e-6, :2] = np.nan
    return uvz


def _render_mesh_overlay(
    image: np.ndarray,
    view: CameraView,
    mesh: "trimesh.Trimesh",
    vertices_world: np.ndarray,
    opacity: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    depth = np.zeros((h, w), dtype=np.float32)
    out = image.copy()

    uvz = _project_points(view, vertices_world)
    zbuf = np.full((h, w), np.inf, dtype=np.float32)
    face_colors = getattr(mesh.visual, "face_colors", None)
    if face_colors is None or len(face_colors) != len(mesh.faces):
        face_colors = np.tile(np.array([90, 135, 190, 255], dtype=np.uint8), (len(mesh.faces), 1))

    verts_cam = (view.world_to_cam[:3, :3] @ vertices_world.T).T + view.world_to_cam[:3, 3]
    light_cam = np.array([-0.25, -0.45, 0.86], dtype=np.float64)
    light_cam /= np.linalg.norm(light_cam) + 1e-8

    for face_idx, face in enumerate(mesh.faces):
        tri = uvz[face]
        if not np.isfinite(tri).all() or np.any(tri[:, 2] <= 1e-6):
            continue
        xs = tri[:, 0]
        ys = tri[:, 1]
        x0 = max(0, int(math.floor(float(xs.min()))))
        x1 = min(w - 1, int(math.ceil(float(xs.max()))))
        y0 = max(0, int(math.floor(float(ys.min()))))
        y1 = min(h - 1, int(math.ceil(float(ys.max()))))
        if x0 > x1 or y0 > y1:
            continue

        p0, p1, p2 = tri[:, :2]
        denom = float((p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]))
        if abs(denom) < 1e-8:
            continue

        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1].astype(np.float32)
        w0 = ((p1[1] - p2[1]) * (xx - p2[0]) + (p2[0] - p1[0]) * (yy - p2[1])) / denom
        w1 = ((p2[1] - p0[1]) * (xx - p2[0]) + (p0[0] - p2[0]) * (yy - p2[1])) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue

        tri_z = w0 * tri[0, 2] + w1 * tri[1, 2] + w2 * tri[2, 2]
        z_region = zbuf[y0 : y1 + 1, x0 : x1 + 1]
        update = inside & (tri_z < z_region)
        if not update.any():
            continue

        c0, c1, c2 = verts_cam[face]
        normal = np.cross(c1 - c0, c2 - c0)
        normal_norm = np.linalg.norm(normal)
        if normal_norm > 1e-8:
            normal = normal / normal_norm
            shade = 0.42 + 0.58 * abs(float(np.dot(normal, light_cam)))
        else:
            shade = 0.75
        base_rgb = face_colors[face_idx, :3].astype(np.float32) / 255.0
        rgb = np.clip(base_rgb * shade, 0.0, 1.0)
        alpha = float(np.clip(opacity, 0.0, 1.0))

        patch = out[y0 : y1 + 1, x0 : x1 + 1]
        patch[update] = alpha * rgb + (1.0 - alpha) * patch[update]
        z_region[update] = tri_z[update]
        mask[y0 : y1 + 1, x0 : x1 + 1][update] = alpha
        depth[y0 : y1 + 1, x0 : x1 + 1][update] = tri_z[update]

    return np.clip(out, 0.0, 1.0), mask, depth


def _iter_scene_dirs(data_root: Path, scenes: Iterable[str]) -> Iterable[Path]:
    for scene in scenes:
        scene_dir = data_root / scene
        if not scene_dir.is_dir():
            raise FileNotFoundError(f"Missing scene dir: {scene_dir}")
        yield scene_dir


def create_3d_occlusion_for_scene(
    scene_dir: Path,
    out_name: str,
    colmap_subdir: str,
    reference_subdir: str,
    output_image_subdir: str,
    target_ratio: float,
    seed: int,
    color: np.ndarray,
    opacity: float,
    radius_scale: float,
    preview_count: int,
    max_candidates: int,
    min_visible_fraction: float,
    object_type: str,
    asset_rgba: Optional[np.ndarray],
    mesh_template: Optional["trimesh.Trimesh"],
    placement=None,
) -> Dict[str, object]:
    views, points = _load_scene_views(
        scene_dir,
        colmap_subdir=colmap_subdir,
        reference_subdir=reference_subdir,
    )
    if placement is None:
        center, anchor_stats = _choose_anchor_point(
            views,
            points,
            seed=seed,
            max_candidates=max_candidates,
            min_visible_fraction=min_visible_fraction,
        )
        radius = _estimate_radius_for_ratio(views, center, target_ratio) * radius_scale
    else:
        center = np.asarray(placement["center_world"], dtype=np.float64)
        radius = float(placement["radius_world"])
        anchor_stats = {"placement": "paper"}
    mesh_world_vertices = None
    if object_type == "mesh_humanoid":
        if mesh_template is None:
            mesh_template = _build_humanoid_mesh()
        frame = _estimate_object_frame(views, center)
        mesh_world_vertices = center.reshape(1, 3) + (mesh_template.vertices * radius) @ frame.T

    out_root = scene_dir / out_name
    out_high = out_root / output_image_subdir
    out_mask = out_root / "mask"
    out_depth = out_root / "depth"
    preview_dir = out_root / "preview"
    out_high.mkdir(parents=True, exist_ok=True)
    out_mask.mkdir(parents=True, exist_ok=True)
    out_depth.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    ratios = []
    per_view = {}
    for idx, view in enumerate(sorted(views, key=lambda v: _natural_key(v.path))):
        arr = imageio.imread(view.path).astype(np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        arr = arr[..., :3]
        if arr.max() > 1.5:
            arr /= 255.0
        if object_type == "sphere":
            occ_img, mask, depth = _render_sphere_overlay(
                arr,
                view,
                center,
                radius,
                color=color,
                opacity=opacity,
            )
        elif object_type == "plant_card":
            occ_img, mask, depth = _render_plant_card_overlay(
                arr,
                view,
                center,
                radius,
                opacity=opacity,
            )
        elif object_type == "asset_card":
            if asset_rgba is None:
                raise ValueError("--asset-image is required when --object-type asset_card")
            occ_img, mask, depth = _render_asset_card_overlay(
                arr,
                view,
                center,
                radius,
                opacity=opacity,
                asset_rgba=asset_rgba,
            )
        elif object_type == "mesh_humanoid":
            if mesh_template is None or mesh_world_vertices is None:
                raise ValueError("mesh_humanoid mesh was not initialized")
            occ_img, mask, depth = _render_mesh_overlay(
                arr,
                view,
                mesh=mesh_template,
                vertices_world=mesh_world_vertices,
                opacity=opacity,
            )
        else:
            raise ValueError(f"Unsupported object_type={object_type}")
        ratio = float((mask > 0.05).mean())
        ratios.append(ratio)
        out_image = out_high / view.path.name
        imageio.imwrite(out_image, (occ_img * 255.0).round().astype(np.uint8))
        imageio.imwrite(out_mask / f"{view.path.stem}.png", (mask * 255.0).round().astype(np.uint8))
        np.save(out_depth / f"{view.path.stem}.npy", depth.astype(np.float32))
        if idx < preview_count:
            imageio.imwrite(preview_dir / view.path.name, (occ_img * 255.0).round().astype(np.uint8))
        proj = _project_point(view, center)
        per_view[view.path.name] = {
            "mask_ratio": ratio,
            "projected_center": None if proj is None else [float(proj[0]), float(proj[1])],
            "projected_depth": None if proj is None else float(proj[2]),
        }

    summary = {
        "scene": scene_dir.name,
        "out_name": out_name,
        "object": object_type,
        "target_mask_ratio": float(target_ratio),
        "actual_mask_ratio_mean": float(np.mean(ratios)) if ratios else 0.0,
        "actual_mask_ratio_min": float(np.min(ratios)) if ratios else 0.0,
        "actual_mask_ratio_max": float(np.max(ratios)) if ratios else 0.0,
        "num_images": len(views),
        "center_world": [float(x) for x in center],
        "radius_world": float(radius),
        "anchor_stats": anchor_stats,
        "out_high": str(out_high),
        "out_mask": str(out_mask),
        "out_depth": str(out_depth),
        "preview": str(preview_dir),
        "per_view": per_view,
    }
    (out_root / "meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/LOM_full"))
    parser.add_argument("--scenes", nargs="+", default=["buu", "chair", "bike", "sofa", "shrub"])
    parser.add_argument("--out-name", default="sphere3d_occ35_seed42")
    parser.add_argument(
        "--colmap-subdir",
        default="colmap_sparse",
        help="Scene-relative COLMAP directory. LOM uses colmap_sparse; Mip360 uses sparse.",
    )
    parser.add_argument(
        "--reference-subdir",
        default="high",
        help="Scene-relative clean reference directory to contaminate.",
    )
    parser.add_argument(
        "--output-image-subdir",
        default="high",
        help="Subdirectory inside out-name where occluded reference images are written.",
    )
    parser.add_argument("--target-mask-ratio", type=float, default=0.21)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--color", default="#e65a20")
    parser.add_argument(
        "--object-type",
        choices=["sphere", "plant_card", "asset_card", "mesh_humanoid"],
        default="sphere",
        help="Procedural 3D-consistent occluder type.",
    )
    parser.add_argument(
        "--asset-image",
        type=Path,
        default=None,
        help="RGBA/RGB image used when --object-type asset_card.",
    )
    parser.add_argument("--opacity", type=float, default=0.96)
    parser.add_argument("--radius-scale", type=float, default=1.0)
    parser.add_argument("--preview-count", type=int, default=6)
    parser.add_argument("--max-candidates", type=int, default=12000)
    parser.add_argument("--min-visible-fraction", type=float, default=0.55)
    parser.add_argument("--placement", type=Path,
                        help="JSON with fixed paper centers and radii per scene")
    args = parser.parse_args()
    placements = None
    if args.placement:
        placements = json.loads(args.placement.read_text())
        for key in ("target_mask_ratio", "radius_scale", "seed", "opacity", "object_type",
                    "colmap_subdir", "reference_subdir", "output_image_subdir"):
            setattr(args, key, placements[key])
    for name in (args.out_name, args.output_image_subdir, *args.scenes):
        if name in ("", ".", "..") or Path(name).name != name:
            parser.error("Use a single directory name for outputs and scene IDs.")
    for scene in args.scenes:
        target = args.data_root / scene / args.out_name
        if target.exists():
            parser.error(f"Choose a fresh --out-name. Already exists: {target}")

    color = _parse_color(args.color)
    asset_rgba = _load_asset_rgba(args.asset_image)
    if args.object_type == "asset_card" and asset_rgba is None:
        raise ValueError("--asset-image must be provided when --object-type asset_card")
    mesh_template = _build_humanoid_mesh() if args.object_type == "mesh_humanoid" else None
    all_summary = {
        "out_name": args.out_name,
        "colmap_subdir": args.colmap_subdir,
        "reference_subdir": args.reference_subdir,
        "output_image_subdir": args.output_image_subdir,
        "target_mask_ratio": args.target_mask_ratio,
        "seed": args.seed,
        "color": [float(x) for x in color],
        "opacity": args.opacity,
        "radius_scale": args.radius_scale,
        "object": args.object_type,
        "asset_image": None if args.asset_image is None else str(args.asset_image),
        "note": (
            "3D-consistent synthetic occluder. One object/card is placed in the "
            "COLMAP scene coordinate system and projected into each reference view."
        ),
        "scenes": {},
    }
    for scene_dir in _iter_scene_dirs(args.data_root, args.scenes):
        digest = hashlib.sha256(scene_dir.name.encode()).digest()
        scene_seed = int(args.seed) + int.from_bytes(digest[:4], "little")
        summary = create_3d_occlusion_for_scene(
            scene_dir=scene_dir,
            out_name=args.out_name,
            colmap_subdir=str(args.colmap_subdir),
            reference_subdir=str(args.reference_subdir),
            output_image_subdir=str(args.output_image_subdir),
            target_ratio=float(args.target_mask_ratio),
            seed=scene_seed,
            placement=placements["scenes"][scene_dir.name] if placements else None,
            color=color,
            opacity=float(args.opacity),
            radius_scale=float(args.radius_scale),
            preview_count=int(args.preview_count),
            max_candidates=int(args.max_candidates),
            min_visible_fraction=float(args.min_visible_fraction),
            object_type=args.object_type,
            asset_rgba=asset_rgba,
            mesh_template=mesh_template,
        )
        all_summary["scenes"][scene_dir.name] = {
            k: v for k, v in summary.items() if k != "per_view"
        }

    summary_root = args.data_root / args.out_name
    summary_root.mkdir(parents=True, exist_ok=True)
    (summary_root / "summary.json").write_text(
        json.dumps(all_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(all_summary, indent=2))


if __name__ == "__main__":
    main()
