"""Offline pixel ranking on paired training cameras with synthetic contamination."""

import argparse
import json
from pathlib import Path
from statistics import fmean
import sys

import cv2
import numpy as np
from PIL import Image
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import Config, degree
from refsift.checkpoint import load_scene
from refsift.data import paired
from refsift.dino import load_dino
from refsift.pg_trust import refine, render_trust
from refsift.refguard import reliability
from refsift.render import render_scene


def aligned_alpha(view, folder):
    path = folder / (view.reference.stem + ".png")
    with Image.open(path) as image:
        alpha = np.asarray(image.convert("L"), dtype=np.float32) / 255
    if view.warp is not None:
        mx, my, (x, y, w, h) = view.warp
        alpha = cv2.remap(alpha, mx, my, cv2.INTER_NEAREST)[y:y+h, x:x+w]
    if alpha.shape != view.size[::-1]:
        raise ValueError(f"Mask and reference size disagree for {path}")
    return alpha


def scores(reliability_map, pollution, valid):
    labels = pollution[valid]
    if not labels.any() or labels.all():
        return None
    mismatch = 1 - reliability_map[valid].clip(0, 1)
    return dict(auprc=float(average_precision_score(labels, mismatch)),
                auroc=float(roc_auc_score(labels, mismatch)),
                valid_ratio=float(valid.mean()))


def average(rows):
    groups = {}
    for row in rows:
        for name, metrics in row.items():
            if metrics is not None:
                groups.setdefault(name, []).append(metrics)
    if not groups:
        raise ValueError("No views with both clean and contaminated pixels.")
    return {name: {k: fmean(entry[k] for entry in items) for k in items[0]}
            for name, items in groups.items()}


@torch.no_grad()
def evaluate(args):
    device = torch.device("cuda")
    cfg = Config(**json.loads(args.config.read_text()))
    state = load_scene(args.checkpoint, cfg, args.data_dir, device)
    cfg = Config(**state["config"])
    if cfg.refinement != "pg" or cfg.reference_mode != "paired":
        raise ValueError("Supply a full-method checkpoint with paired cameras.")
    splats, step = state["splats"], state["step"]
    scene = paired(args.data_dir, cfg, args.reference_dir)
    dino = load_dino(device)
    rows = {}
    for idx in scene.train[:args.max_views]:
        view = scene.views[idx]
        pose, K, width, height = view.camera(device)
        rgb, _, alpha, _ = render_scene(splats, pose, K, width, height, degree(step))
        fields = {}
        guard = reliability(rgb, view.pixels(device, reference=True), dino, cfg.adaptive_gate,
                            quantile=cfg.quantile, dino_threshold=cfg.dino_threshold,
                            fields=fields)
        fields["refguard"] = guard
        fields["final"], _ = refine(guard, splats, pose, K, alpha, step, cfg, fields)
        if "visible" not in fields:
            prior, visible = render_trust(splats, pose, K, width, height)
            fields.update(pg_trust=torch.where(visible, prior, 1.0), visible=visible)
        visible = fields.pop("visible")
        applicable = (visible & (guard > 0.25) & (guard < 0.85))[0, 0].cpu().numpy()
        pollution = aligned_alpha(view, args.mask_dir) >= 0.5
        valid = np.ones_like(pollution, dtype=bool)
        row = {}
        for key, tensor in fields.items():
            arr = tensor[0, 0].cpu().numpy()
            row[key] = scores(arr, pollution, valid)
            if key in ("refguard", "pg_trust", "final"):
                row[key + "_uncertain"] = scores(arr, pollution, applicable)
        rows[view.name] = row
    report = dict(scene=args.data_dir.name, step=step + 1, views=rows, mean=average(rows.values()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report["mean"], indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--reference_dir", type=Path, required=True, help="Relative to data_dir or absolute")
    p.add_argument("--mask_dir", type=Path, required=True, help="Path to the aligned source masks")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="New JSON file")
    p.add_argument("--max_views", type=int, help="Use a subset only for testing")
    args = p.parse_args()
    if args.max_views is not None and args.max_views < 1:
        p.error("--max_views must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
