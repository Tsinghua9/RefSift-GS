#!/usr/bin/env python3
"""Create fixed cat-object occluded normal-light references for RefSift-GS.

The script never overwrites the original LOM `high/` images.  It writes:

  <scene>/cat_occ12_seed42/high/<same_image_name>
  <scene>/cat_occ12_seed42/mask/<same_stem>.png

Training can then use:

  --reference_dir cat_occ12_seed42/high
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable, Optional, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np


def _natural_key(path: Path):
    stem = path.stem
    return (0, int(stem)) if stem.isdigit() else (1, stem)


def _fill_internal_holes(alpha_u8: np.ndarray) -> np.ndarray:
    inv = (1 - alpha_u8).astype(np.uint8)
    outside = inv.copy()
    flood_mask = np.zeros((outside.shape[0] + 2, outside.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(outside, flood_mask, (0, 0), 2)
    outside_bg = outside == 2
    return (~outside_bg).astype(np.uint8)


def _largest_component(alpha_u8: np.ndarray) -> np.ndarray:
    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(alpha_u8.astype(np.uint8))
    if n_comp <= 1:
        return alpha_u8.astype(np.uint8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8)


def _mask_from_green_screen(rgb: np.ndarray) -> Optional[np.ndarray]:
    green_like = (
        (rgb[..., 1] > 0.45)
        & ((rgb[..., 1] - rgb[..., 0]) > 0.18)
        & ((rgb[..., 1] - rgb[..., 2]) > 0.18)
    )
    h, w = green_like.shape
    border = max(8, min(h, w) // 24)
    border_ratio = float(
        np.concatenate(
            [
                green_like[:border].reshape(-1),
                green_like[-border:].reshape(-1),
                green_like[:, :border].reshape(-1),
                green_like[:, -border:].reshape(-1),
            ],
            axis=0,
        ).mean()
    )
    if border_ratio <= 0.55:
        return None

    alpha = (~green_like).astype(np.uint8)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    alpha = _largest_component(alpha)
    alpha = _fill_internal_holes(alpha)
    return alpha


def _mask_from_checkerboard(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    border = max(8, min(h, w) // 24)
    border_pixels = np.concatenate(
        [
            rgb[:border].reshape(-1, 3),
            rgb[-border:].reshape(-1, 3),
            rgb[:, :border].reshape(-1, 3),
            rgb[:, -border:].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    _, _, centers = cv2.kmeans(
        border_pixels,
        2,
        None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4),
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    dist = np.linalg.norm(rgb[..., None, :] - centers.reshape(1, 1, 2, 3), axis=-1).min(axis=-1)

    img_u8 = (rgb * 255.0).round().astype(np.uint8)
    hsv = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0

    bg_like = dist < 0.085
    fg_seed = (dist > 0.10) | (sat > 0.055) | (val < 0.92)
    fg_seed_u8 = fg_seed.astype(np.uint8)
    fg_seed_u8 = cv2.morphologyEx(
        fg_seed_u8, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8), iterations=1
    )
    ys, xs = np.where(fg_seed_u8 > 0)
    if len(xs) == 0 or len(ys) == 0:
        return np.ones((h, w), dtype=np.uint8)

    margin = max(16, min(h, w) // 24)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(w - 1, int(xs.max()) + margin)
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(h - 1, int(ys.max()) + margin)
    rect = (x0, y0, max(1, x1 - x0 + 1), max(1, y1 - y0 + 1))

    edge_bg = bg_like.astype(np.uint8)
    outside = edge_bg.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for seed_x, seed_y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if outside[seed_y, seed_x] != 0:
            cv2.floodFill(outside, flood_mask, (seed_x, seed_y), 2)
    outside_bg = outside == 2
    protected_fg = cv2.dilate(fg_seed_u8, np.ones((21, 21), dtype=np.uint8), iterations=1).astype(bool)
    sure_bg = outside_bg & (~protected_fg)
    outside_rect = np.ones((h, w), dtype=bool)
    outside_rect[y0 : y1 + 1, x0 : x1 + 1] = False
    sure_bg |= outside_rect

    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[y0 : y1 + 1, x0 : x1 + 1] = cv2.GC_PR_FGD
    gc_mask[sure_bg] = cv2.GC_BGD
    gc_mask[fg_seed_u8.astype(bool)] = cv2.GC_FGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img_u8, gc_mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
        alpha = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    except cv2.error:
        alpha = fg_seed_u8

    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    alpha = cv2.dilate(alpha, np.ones((3, 3), np.uint8), iterations=1)
    alpha = _largest_component(alpha)
    alpha = _fill_internal_holes(alpha)
    return alpha


def load_occluder(occluder_path: Path, mask_path: Optional[Path]) -> Tuple[np.ndarray, np.ndarray]:
    arr = imageio.imread(occluder_path).astype(np.float32)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.max() > 1.5:
        arr /= 255.0
    rgb = arr[..., :3].clip(0.0, 1.0)

    if mask_path is not None:
        mask = imageio.imread(mask_path).astype(np.float32)
        if mask.ndim == 3:
            mask = mask[..., 3] if mask.shape[-1] >= 4 else mask[..., :3].mean(axis=-1)
        if mask.max() > 1.5:
            mask /= 255.0
        if mask.shape[:2] != rgb.shape[:2]:
            mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)
        alpha = (mask > 0.5).astype(np.uint8)
    elif arr.shape[-1] >= 4:
        alpha = (arr[..., 3] > 0.05).astype(np.uint8)
    else:
        alpha = _mask_from_green_screen(rgb)
        if alpha is None:
            alpha = _mask_from_checkerboard(rgb)

    alpha = _largest_component(alpha.astype(np.uint8))
    alpha = _fill_internal_holes(alpha)
    ys, xs = np.where(alpha > 0)
    if len(xs) == 0 or len(ys) == 0:
        raise RuntimeError(f"Could not extract occluder foreground from {occluder_path}")
    pad = max(4, min(alpha.shape[:2]) // 80)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(alpha.shape[1], int(xs.max()) + pad + 1)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(alpha.shape[0], int(ys.max()) + pad + 1)
    return rgb[y0:y1, x0:x1].astype(np.float32), alpha[y0:y1, x0:x1].astype(np.float32)


def paste_occluder(
    image: np.ndarray,
    occ_rgb: np.ndarray,
    occ_alpha: np.ndarray,
    rng: np.random.Generator,
    bbox_ratio: float,
    center_bias: float,
    scale_jitter: float,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    aspect = occ_rgb.shape[1] / max(1, occ_rgb.shape[0])
    scale = float(rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter)) if scale_jitter > 0 else 1.0
    bbox_area = max(1.0, h * w * bbox_ratio * scale * scale)
    rh = int(round(math.sqrt(bbox_area / max(aspect, 1e-6))))
    rw = int(round(rh * aspect))
    rh = int(np.clip(rh, max(4, h // 20), max(5, h - 1)))
    rw = int(np.clip(rw, max(4, w // 20), max(5, w - 1)))

    max_y = max(h - rh, 0)
    max_x = max(w - rw, 0)
    rand_y = float(rng.uniform(0.0, float(max_y))) if max_y > 0 else 0.0
    rand_x = float(rng.uniform(0.0, float(max_x))) if max_x > 0 else 0.0
    y0 = int(round((1.0 - center_bias) * rand_y + center_bias * (max_y / 2.0)))
    x0 = int(round((1.0 - center_bias) * rand_x + center_bias * (max_x / 2.0)))
    y0 = int(np.clip(y0, 0, max_y))
    x0 = int(np.clip(x0, 0, max_x))

    patch = cv2.resize(occ_rgb, (rw, rh), interpolation=cv2.INTER_AREA).clip(0.0, 1.0)
    alpha = cv2.resize(occ_alpha, (rw, rh), interpolation=cv2.INTER_AREA).clip(0.0, 1.0)
    alpha = cv2.GaussianBlur((alpha * 255).astype(np.uint8), (0, 0), sigmaX=0.8).astype(np.float32) / 255.0

    out = image.copy()
    region = out[y0 : y0 + rh, x0 : x0 + rw]
    a3 = alpha[..., None]
    out[y0 : y0 + rh, x0 : x0 + rw] = a3 * patch + (1.0 - a3) * region

    full_mask = np.zeros((h, w), dtype=np.float32)
    full_mask[y0 : y0 + rh, x0 : x0 + rw] = alpha
    return out.clip(0.0, 1.0), full_mask


def iter_scene_dirs(data_root: Path, scenes: Iterable[str]) -> Iterable[Path]:
    for scene in scenes:
        scene_dir = data_root / scene
        if not (scene_dir / "high").is_dir():
            raise FileNotFoundError(f"Missing scene high dir: {scene_dir / 'high'}")
        yield scene_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/LOM_full"))
    parser.add_argument("--scenes", nargs="+", default=["buu", "chair", "bike", "sofa", "shrub"])
    parser.add_argument("--occluder-path", type=Path, default=Path("cat.png"))
    parser.add_argument("--occluder-mask-path", type=Path, default=None)
    parser.add_argument("--out-name", default="cat_occ12_seed42")
    parser.add_argument("--bbox-ratio", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--center-bias", type=float, default=0.85)
    parser.add_argument("--scale-jitter", type=float, default=0.12)
    parser.add_argument("--preview-count", type=int, default=6)
    args = parser.parse_args()
    for name in (args.out_name, *args.scenes):
        if name in ("", ".", "..") or Path(name).name != name:
            parser.error("Use a single directory name for outputs and scene IDs.")
    for scene in args.scenes:
        target = args.data_root / scene / args.out_name
        if target.exists():
            parser.error(f"Choose a fresh --out-name. Already exists: {target}")

    occ_rgb, occ_alpha = load_occluder(args.occluder_path, args.occluder_mask_path)
    summary = {
        "occluder_path": str(args.occluder_path),
        "occluder_mask_path": str(args.occluder_mask_path) if args.occluder_mask_path else None,
        "out_name": args.out_name,
        "bbox_ratio": args.bbox_ratio,
        "seed": args.seed,
        "center_bias": args.center_bias,
        "scale_jitter": args.scale_jitter,
        "scenes": {},
    }

    for scene_dir in iter_scene_dirs(args.data_root, args.scenes):
        high_dir = scene_dir / "high"
        out_high = scene_dir / args.out_name / "high"
        out_mask = scene_dir / args.out_name / "mask"
        preview_dir = scene_dir / args.out_name / "preview"
        out_high.mkdir(parents=True, exist_ok=True)
        out_mask.mkdir(parents=True, exist_ok=True)
        preview_dir.mkdir(parents=True, exist_ok=True)

        images = sorted(
            [p for p in high_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}],
            key=_natural_key,
        )
        ratios = []
        for idx, src in enumerate(images):
            rng = np.random.default_rng(int(args.seed) + 1000003 * idx)
            img = imageio.imread(src).astype(np.float32)
            if img.ndim == 2:
                img = np.repeat(img[..., None], 3, axis=-1)
            img = img[..., :3]
            if img.max() > 1.5:
                img /= 255.0
            occ_img, mask = paste_occluder(
                img,
                occ_rgb,
                occ_alpha,
                rng,
                args.bbox_ratio,
                args.center_bias,
                args.scale_jitter,
            )
            ratios.append(float((mask > 0.05).mean()))
            imageio.imwrite(out_high / src.name, (occ_img * 255.0).round().astype(np.uint8))
            imageio.imwrite(out_mask / f"{src.stem}.png", (mask * 255.0).round().astype(np.uint8))
            if idx < args.preview_count:
                imageio.imwrite(preview_dir / src.name, (occ_img * 255.0).round().astype(np.uint8))

        summary["scenes"][scene_dir.name] = {
            "num_images": len(images),
            "actual_mask_ratio_mean": float(np.mean(ratios)) if ratios else 0.0,
            "actual_mask_ratio_min": float(np.min(ratios)) if ratios else 0.0,
            "actual_mask_ratio_max": float(np.max(ratios)) if ratios else 0.0,
            "out_high": str(out_high),
            "out_mask": str(out_mask),
            "preview": str(preview_dir),
        }

    summary_path = args.data_root / args.out_name / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
