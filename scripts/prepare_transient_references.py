#!/usr/bin/env python3
"""Create deterministic view-specific object contamination for LOM references."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


def natural_key(path: Path):
    return (0, int(path.stem)) if path.stem.isdigit() else (1, path.stem)


def load_rgba(path: Path):
    rgba = imageio.imread(path).astype(np.float32)
    if rgba.max() > 1.5:
        rgba /= 255.0
    if rgba.ndim != 3 or rgba.shape[-1] != 4:
        raise ValueError(f"Expected an RGBA image: {path}")
    return rgba[..., :3], rgba[..., 3]


def scene_seed(seed: int, scene: str) -> int:
    digest = hashlib.sha256(scene.encode("utf-8")).digest()
    return seed + int.from_bytes(digest[:4], "little")


def resize_for_coverage(rgb, alpha, image_shape, target_ratio):
    height, width = image_shape
    source_h, source_w = alpha.shape
    max_scale = min((height - 2) / source_h, (width - 2) / source_w)
    low, high = 0.01, max_scale
    best = None
    for _ in range(24):
        scale = (low + high) / 2.0
        resized_w = max(2, round(source_w * scale))
        resized_h = max(2, round(source_h * scale))
        resized_alpha = cv2.resize(
            alpha, (resized_w, resized_h), interpolation=cv2.INTER_AREA
        )
        ratio = float((resized_alpha > 0.05).sum()) / float(height * width)
        best = (resized_w, resized_h, resized_alpha, ratio)
        if ratio < target_ratio:
            low = scale
        else:
            high = scale
    resized_w, resized_h, resized_alpha, ratio = best
    resized_rgb = cv2.resize(
        rgb, (resized_w, resized_h), interpolation=cv2.INTER_AREA
    )
    resized_alpha = cv2.GaussianBlur(
        (resized_alpha * 255).astype(np.uint8), (0, 0), sigmaX=0.6
    ).astype(np.float32) / 255.0
    ratio = float((resized_alpha > 0.05).sum()) / float(height * width)
    return resized_rgb, resized_alpha, ratio


def composite(image, object_rgb, object_alpha, rng, target_ratio):
    height, width = image.shape[:2]
    rgb, alpha, ratio = resize_for_coverage(
        object_rgb, object_alpha, (height, width), target_ratio
    )
    object_h, object_w = alpha.shape
    max_y = max(0, height - object_h)
    max_x = max(0, width - object_w)
    y0 = int(rng.integers(0, max_y + 1)) if max_y else 0
    x0 = int(rng.integers(0, max_x + 1)) if max_x else 0

    output = image.copy()
    region = output[y0 : y0 + object_h, x0 : x0 + object_w]
    alpha3 = alpha[..., None]
    output[y0 : y0 + object_h, x0 : x0 + object_w] = (
        alpha3 * rgb + (1.0 - alpha3) * region
    )
    mask = np.zeros((height, width), dtype=np.float32)
    mask[y0 : y0 + object_h, x0 : x0 + object_w] = alpha
    return output.clip(0.0, 1.0), mask, ratio, [x0, y0, object_w, object_h]


def write_preview(path, clean, contaminated, mask):
    mask_rgb = np.repeat(mask[..., None], 3, axis=-1)
    panel = np.concatenate([clean, contaminated, mask_rgb], axis=1)
    imageio.imwrite(path, (panel * 255).round().astype(np.uint8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--object", type=Path, required=True)
    parser.add_argument("--object-name", required=True)
    parser.add_argument("--out-name", required=True)
    parser.add_argument("--target-ratio", type=float, default=0.30)
    parser.add_argument("--contaminated-view-fraction", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scenes", nargs="+", default=["buu", "chair", "sofa", "bike", "shrub"]
    )
    args = parser.parse_args()
    for name in (args.out_name, *args.scenes):
        if name in ("", ".", "..") or Path(name).name != name:
            parser.error("Use a single directory name for outputs and scene IDs.")
    for scene in args.scenes:
        target = args.data_root / scene / args.out_name
        if target.exists():
            parser.error(f"Choose a fresh --out-name. Already exists: {target}")

    object_rgb, object_alpha = load_rgba(args.object)
    summary = {
        "object_name": args.object_name,
        "object_path": str(args.object),
        "out_name": args.out_name,
        "target_ratio_per_contaminated_view": args.target_ratio,
        "contaminated_view_fraction": args.contaminated_view_fraction,
        "seed": args.seed,
        "scenes": {},
    }

    for scene in args.scenes:
        scene_dir = args.data_root / scene
        source_dir = scene_dir / "high"
        output_root = scene_dir / args.out_name
        output_high = output_root / "high"
        output_mask = output_root / "mask"
        output_preview = output_root / "preview"
        output_high.mkdir(parents=True, exist_ok=True)
        output_mask.mkdir(parents=True, exist_ok=True)
        output_preview.mkdir(parents=True, exist_ok=True)

        images = sorted(
            [
                path
                for path in source_dir.iterdir()
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ],
            key=natural_key,
        )
        rng_scene = np.random.default_rng(scene_seed(args.seed, scene))
        count = max(1, round(len(images) * args.contaminated_view_fraction))
        contaminated_indices = set(
            int(index)
            for index in rng_scene.choice(len(images), size=count, replace=False)
        )
        per_view = {}
        preview_count = 0

        for index, source in enumerate(images):
            image = imageio.imread(source).astype(np.float32)[..., :3]
            if image.max() > 1.5:
                image /= 255.0
            if index in contaminated_indices:
                rng = np.random.default_rng(
                    scene_seed(args.seed, scene) + 1000003 * index
                )
                target = args.target_ratio * float(rng.uniform(0.97, 1.03))
                output, mask, ratio, bbox = composite(
                    image, object_rgb, object_alpha, rng, target
                )
                if preview_count < 4:
                    write_preview(
                        output_preview / f"{source.stem}.png",
                        image,
                        output,
                        mask,
                    )
                    preview_count += 1
            else:
                output = image
                mask = np.zeros(image.shape[:2], dtype=np.float32)
                ratio = 0.0
                bbox = None

            imageio.imwrite(
                output_high / source.name,
                (output * 255).round().astype(np.uint8),
            )
            imageio.imwrite(
                output_mask / f"{source.stem}.png",
                (mask * 255).round().astype(np.uint8),
            )
            per_view[source.name] = {
                "contaminated": index in contaminated_indices,
                "mask_ratio": ratio,
                "bbox_xywh": bbox,
            }

        nonzero_ratios = [
            item["mask_ratio"]
            for item in per_view.values()
            if item["contaminated"]
        ]
        scene_summary = {
            "num_views": len(images),
            "num_contaminated_views": len(contaminated_indices),
            "actual_contaminated_fraction": len(contaminated_indices) / len(images),
            "mean_mask_ratio_in_contaminated_views": float(
                np.mean(nonzero_ratios)
            ),
            "min_mask_ratio_in_contaminated_views": float(
                np.min(nonzero_ratios)
            ),
            "max_mask_ratio_in_contaminated_views": float(
                np.max(nonzero_ratios)
            ),
            "per_view": per_view,
        }
        (output_root / "meta.json").write_text(
            json.dumps(scene_summary, indent=2) + "\n"
        )
        summary["scenes"][scene] = {
            key: value
            for key, value in scene_summary.items()
            if key != "per_view"
        }

    summary_path = args.data_root / args.out_name / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
