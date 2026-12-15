"""Appendices D and I. Fixed observation distractors or reference-camera perturbations."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import Config, Trainer, degree, evaluate
from refsift.data import View, handheld, paired
from scripts.prepare_transient_references import composite, load_rgba, scene_seed


def perturb(scene, amount):
    """Apply a fixed angle in degrees and the same percentage of the trajectory radius."""
    rng = np.random.default_rng(20261029)
    axes = rng.normal(size=(len(scene.refs), 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    directions = rng.normal(size=(len(scene.refs), 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    centers = np.stack([scene.views[i].pose[:3, 3] for i in scene.train])
    radius = float(np.linalg.norm(centers - centers.mean(0), axis=1).max())
    angle = np.deg2rad(amount)
    for i, (x, y, z), direction in zip(scene.refs, axes, directions):
        m = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        rotation = np.eye(3) + np.sin(angle) * m + (1 - np.cos(angle)) * (m @ m)
        pose = scene.views[i].pose
        pose[:3, :3] = pose[:3, :3] @ rotation
        pose[:3, 3] += amount / 100 * radius * direction
    return dict(degrees=amount, translation_percent=amount, radius=radius, perturb_seed=20261029,
                reference_poses=[scene.views[i].pose.tolist() for i in scene.refs])


@dataclass
class DistractorView(View):
    """The overlay file has already been mapped into the training camera."""
    processed: Path | None = None

    def pixels(self, device, reference=False):
        if reference:
            return super().pixels(device, reference=True)
        with Image.open(self.processed) as im:
            return torch.from_numpy(np.array(im)).float().to(device)[None] / 255


def add_distractors(scene, name, rgba, out):
    """Overlay after undistortion. References and test views keep their original pixels."""
    rgb, alpha = load_rgba(rgba)
    seed = scene_seed(42, name)
    count = len(scene.train)
    chosen = np.random.default_rng(seed).choice(count, size=round(0.5 * count), replace=False)
    images = out / "observations"
    images.mkdir()
    records = {}
    for j in sorted(chosen.tolist()):
        view = scene.views[scene.train[j]]
        clean = view.pixels("cpu")[0].numpy()
        gain = np.clip(np.median(clean.reshape(-1, 3), axis=0)
                       / np.maximum(rgb[alpha > 0.5].mean(0), 0.01), 0.005, 1.0)
        foreground = np.clip(rgb * gain, 0, 1)
        result, _, coverage, _ = composite(
            clean, foreground, alpha, np.random.default_rng(seed + 1000003 * j), 0.10
        )
        dest = images / (view.image.stem + ".png")
        Image.fromarray((result * 255).round().astype(np.uint8)).save(dest)
        scene.views[scene.train[j]] = DistractorView(**vars(view), processed=dest)
        records[view.name] = float(coverage)
    return dict(coverage=records, affected=len(chosen), train=count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--smoke", action="store_true", help="Six updates for an execution check")
    mode = p.add_subparsers(dest="mode", required=True)
    pose = mode.add_parser("pose")
    pose.add_argument("--level", type=float, required=True, choices=[0, 0.5, 1.0])
    obs = mode.add_parser("observation")
    obs.add_argument("--reference_dir", type=Path, required=True)
    obs.add_argument("--object", type=Path, required=True)
    obs.add_argument("--dense", action="store_true")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.mode == "pose":
        cfg = Config("handheld", "unpaired", 10000, 1000, 1000, True)
        scene = handheld(args.data_dir)
        report = perturb(scene, args.level)
    else:
        cfg = Config("lom", "paired", 10000, 1000, 1000, not args.dense, observation_dir="low",
                     cue="dense" if args.dense else "hybrid", refinement="none" if args.dense else "pg")
        scene = paired(args.data_dir, cfg, args.reference_dir)
        report = add_distractors(scene, args.data_dir.name, args.object, args.output_dir)
    if args.smoke:
        cfg.steps, cfg.warmup_steps, cfg.trust_start = 6, 2, 2
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    trainer = Trainer(cfg, scene, device, None)
    trainer.use_anchors = False
    report.update(diagnostic=args.mode, anchors=False, settings=asdict(cfg))
    (args.output_dir / "diagnostic.json").write_text(json.dumps(report, indent=2))
    splats, metric = trainer.fit(args.output_dir)
    evaluate(splats, scene, degree(cfg.steps - 1), metric, args.output_dir, device)


if __name__ == "__main__":
    main()
