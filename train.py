"""Train and evaluate RefSift-GS with paired or independently registered references."""

import argparse
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchmetrics.functional.image import structural_similarity_index_measure as ssim
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from tqdm import trange

from refsift.checkpoint import load_scene
from refsift.data import handheld, paired
from refsift.dino import load_dino
from refsift.gaussians import Gaussians
from refsift.pg_trust import refine
from refsift.refguard import reliability
from refsift.render import render_scene
from refsift.target import (
    align_exposure,
    build_target_replacement,
    combine_targets,
    fallback_fraction,
    masked_l1_loss,
)
from refsift.tone import ToneModel


@dataclass
class Config:
    dataset: str
    reference_mode: str
    steps: int
    warmup_steps: int
    trust_start: int
    adaptive_gate: bool
    observation_dir: str = ""
    evaluation_dir: str = ""
    data_factor: int = 1
    trust_floor: float = 0.9
    trust_blend: float = 1.0
    trust_loss_weight: float = 0.005
    negative_seed_weight: float = 1.0
    seed: int = 42
    save_steps: tuple = ()
    cue: str = "hybrid"
    refinement: str = "pg"
    quantile: float = 0.8
    dino_threshold: float = 0.35

    def __post_init__(self):
        if self.cue not in {"hybrid", "residual", "dino", "dense", "trim"}:
            raise ValueError("Unknown reference cue")
        if self.refinement not in {"none", "smooth2d", "ema", "pg_all", "pg"}:
            raise ValueError("Unknown refinement")
        if self.cue != "hybrid" and (self.adaptive_gate or self.refinement != "none"):
            raise ValueError("Use the hybrid cue for calibration and refinement.")
        if self.dataset == "handheld" and (self.cue, self.refinement) not in {
            ("hybrid", "pg"), ("dense", "none")
        }:
            raise ValueError("The ablation controls require paired cameras.")


def degree(step):
    return min(max(step, 0) // 1000, 3)


def similarity(target, prediction):
    return ssim(target.permute(0, 3, 1, 2), prediction.permute(0, 3, 1, 2), data_range=1.0)


def photometric(render, target, mask=None):
    if mask is None:
        l1 = F.l1_loss(render, target)
    else:
        l1 = masked_l1_loss(render, target, mask)
        target = build_target_replacement(render, target, mask)
    return 0.8 * l1 + 0.2 * (1 - similarity(target, render))


class Trainer:
    def __init__(self, cfg, scene, device, dino_repo_dir):
        self.cfg, self.scene, self.device = cfg, scene, device
        self.field = Gaussians(scene, device)
        self.tone = ToneModel(len(scene.train), device)
        self.perceptual = LearnedPerceptualImagePatchSimilarity(normalize=True).eval().to(device)
        self.dino = load_dino(device, dino_repo_dir) if cfg.cue in ("dino", "hybrid") else None
        self.reference_calls = 0
        self.anchors = {}
        self.use_anchors = cfg.reference_mode == "unpaired" and cfg.cue == "hybrid"
        self.anchor_event = None
        self.trust_updates = 0

    @torch.no_grad()
    def freeze_anchors(self, step):
        if step != self.cfg.warmup_steps or self.reference_calls != 0 or self.anchors:
            raise RuntimeError("Anchor capture must precede the first reference update.")
        for idx in self.scene.refs:
            view = self.scene.views[idx]
            render = render_scene(self.field.splats, *view.camera(self.device), degree(step - 1))[
                0
            ]
            ref = view.pixels(self.device)
            aligned = align_exposure(render[0].clamp(0, 1).cpu().numpy(), ref[0].cpu().numpy())
            anchor = torch.from_numpy(aligned).to(ref)[None]
            fraction = fallback_fraction(reliability(anchor, ref, self.dino, False))
            if not torch.isfinite(anchor).all() or not torch.isfinite(fraction).all():
                raise FloatingPointError(f"Invalid frozen anchor for {view.name}")
            self.anchors[idx] = anchor.cpu(), fraction.cpu()
        self.anchor_event = dict(
            step=step, prior_reference_calls=self.reference_calls, views=len(self.anchors)
        )
        print("Frozen reference anchors", self.anchor_event, flush=True)

    def reference_loss(self, render, ref, camera, alpha, step, anchor=None):
        mask = reliability(render, ref, self.dino, self.cfg.adaptive_gate,
                           cue=self.cfg.cue, quantile=self.cfg.quantile,
                           dino_threshold=self.cfg.dino_threshold)
        mask, trust_loss = refine(mask, self.field.splats, *camera[:2], alpha, step, self.cfg)
        if anchor is not None:
            target, mask = combine_targets(ref, mask, *(t.to(self.device) for t in anchor))
        else:
            target = ref
        self.reference_calls += 1
        self.trust_updates += int(trust_loss.requires_grad)
        return photometric(render, target, mask), trust_loss

    def paired_loss(self, view, render, camera, alpha, step):
        return self.reference_loss(
            render, view.pixels(self.device, reference=True), camera, alpha, step
        )

    def fit(self, out):
        cfg = self.cfg
        tone_opts = self.tone.optimizers()
        schedulers = [
            torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.01 ** (1 / cfg.steps))
            for opt in [self.field.optimizers[0], *tone_opts]
        ]
        # Each shuffled index addresses the low-light split and its tone parameters.
        loader = torch.utils.data.DataLoader(
            range(len(self.scene.train)), batch_size=1, shuffle=True
        )
        samples = iter(loader)
        for step in trange(cfg.steps):
            try:
                local_id = next(samples).item()
            except StopIteration:
                samples = iter(loader)
                local_id = next(samples).item()
            view = self.scene.views[self.scene.train[local_id]]
            camera = view.camera(self.device)
            pixels = view.pixels(self.device)
            enhanced, low, alpha, info = render_scene(self.field.splats, *camera, degree(step))
            info["means2d"].retain_grad()
            pseudo, illumination_loss = self.tone(
                pixels, camera[0], enhanced, local_id, step, cfg.observation_dir
            )
            trust_loss = pixels.new_zeros(())
            reference_info = None
            if step < cfg.warmup_steps:
                enhanced_loss = photometric(enhanced, pseudo)
            elif cfg.reference_mode == "unpaired":
                if self.use_anchors and step == cfg.warmup_steps:
                    self.freeze_anchors(step)
                idx = self.scene.refs[(step - cfg.warmup_steps) % len(self.scene.refs)]
                ref_view = self.scene.views[idx]
                ref_camera = ref_view.camera(self.device)
                rgb, _, ref_alpha, reference_info = render_scene(
                    self.field.splats, *ref_camera, degree(step)
                )
                reference_info["means2d"].retain_grad()
                enhanced_loss, trust_loss = self.reference_loss(
                    rgb,
                    ref_view.pixels(self.device),
                    ref_camera,
                    ref_alpha,
                    step,
                    self.anchors[idx] if self.use_anchors else None,
                )
            else:
                enhanced_loss, trust_loss = self.paired_loss(view, enhanced, camera, alpha, step)

            loss = photometric(low, pixels) + 0.5 * enhanced_loss + illumination_loss + trust_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            loss.backward()
            if step < 8000:
                self.field.accumulate(info)
                if reference_info is not None:
                    self.field.accumulate(reference_info)
                self.field.refine(step)
            for opt in [*self.field.optimizers, *tone_opts]:
                opt.step()
                opt.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()
            if step + 1 in cfg.save_steps and step + 1 < cfg.steps:
                torch.save(
                    dict(splats=self.field.splats.state_dict(), step=step, config=asdict(cfg)),
                    out / f"scene_{step+1}.pt",
                )
        if self.reference_calls != cfg.steps - cfg.warmup_steps:
            raise RuntimeError("Unexpected number of reference updates.")
        torch.save(
            dict(splats=self.field.splats.state_dict(), step=cfg.steps - 1, config=asdict(cfg)),
            out / "scene.pt",
        )
        (out / "training.json").write_text(
            json.dumps(
                dict(
                    steps=cfg.steps,
                    last_loss=loss.item(),
                    reference_calls=self.reference_calls,
                    anchor_event=self.anchor_event,
                    trust_updates=self.trust_updates,
                    config=asdict(cfg),
                ),
                indent=2,
            )
        )
        return self.field.splats, self.perceptual


@torch.no_grad()
def evaluate(splats, scene, degree_used, perceptual, out, device):
    directory = out / "renders"
    directory.mkdir()
    scores = []
    for idx in scene.test:
        view = scene.views[idx]
        rgb, low, _, _ = render_scene(splats, *view.camera(device), degree_used)
        rgb = rgb.clamp(0, 1)
        for tag, image in [("enh", rgb), ("low", low)]:
            image = (image[0].clamp(0, 1) * 255).round().byte().cpu().numpy()
            Image.fromarray(image).save(directory / f"{idx:04d}_{tag}.png")
        if perceptual is None:
            continue
        target = view.pixels(device)
        distance = perceptual(rgb.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2))
        perceptual.reset()
        mse = F.mse_loss(rgb, target)
        row = dict(
            view=view.name,
            psnr=(-10 * torch.log10(mse.clamp_min(1e-12))).item(),
            ssim=similarity(target, rgb).item(),
            lpips=distance.item(),
        )
        if not all(np.isfinite(row[k]) for k in ("psnr", "ssim", "lpips")):
            raise FloatingPointError(f"Nonfinite evaluation for {view.name}")
        scores.append(row)
    if perceptual is None:
        print(f"Rendered {len(scene.test)} views to {directory}")
        return
    summary = {k: float(np.mean([s[k] for s in scores])) for k in ("psnr", "ssim", "lpips")}
    print(summary)
    (out / "metrics.json").write_text(json.dumps({**summary, "views": scores}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--reference_mode", choices=["paired", "unpaired"])
    p.add_argument("--reference_dir", type=Path, default=Path("references"))
    p.add_argument("--dino_repo_dir", type=Path)
    p.add_argument("--steps", type=int)
    p.add_argument("--save_steps", nargs="+", type=int, help="Also save these one-based steps")
    p.add_argument("--render_only", action="store_true", help="With --evaluate, skip metrics")
    p.add_argument("--warmup_steps", type=int)
    p.add_argument("--trust_start", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--quantile", type=float)
    p.add_argument("--dino_threshold", type=float)
    p.add_argument("--trust_loss_weight", type=float)
    p.add_argument("--adaptive_gate", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument(
        "--evaluate",
        metavar="CHECKPOINT",
        type=Path,
        help="Render a fitted scene and compute held-out metrics.",
    )
    args = p.parse_args()
    settings = json.loads(args.config.read_text())
    for name in (
        "reference_mode",
        "steps",
        "save_steps",
        "warmup_steps",
        "trust_start",
        "seed",
        "quantile",
        "dino_threshold",
        "trust_loss_weight",
        "adaptive_gate",
    ):
        if getattr(args, name) is not None:
            settings[name] = getattr(args, name)
    cfg = Config(**settings)
    if not 0 < cfg.quantile < 1 or not -1 <= cfg.dino_threshold <= 1 or cfg.trust_loss_weight < 0:
        p.error("Invalid cue threshold or trust loss weight.")
    if args.render_only and not args.evaluate:
        p.error("--render_only requires --evaluate CHECKPOINT")
    if any(i < 1 for i in cfg.save_steps):
        p.error("Use positive, one-based checkpoint steps.")
    if not 0 <= cfg.warmup_steps < cfg.steps or cfg.trust_start < 0:
        p.error("Require 0 <= warmup_steps < steps and trust_start >= 0.")
    if cfg.reference_mode not in ("paired", "unpaired") or cfg.dataset not in (
        "lom",
        "mip360",
        "handheld",
    ):
        p.error("Unknown dataset or reference mode.")
    if (cfg.reference_mode == "unpaired") != (cfg.dataset == "handheld"):
        p.error("Use the handheld configuration for independently registered cameras.")
    if cfg.reference_mode == "unpaired" and cfg.adaptive_gate:
        p.error("Handheld training requires the global adaptive gate to be disabled.")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if not torch.cuda.is_available():
        p.error("A CUDA-capable GPU is required by the rasterizer.")
    device = torch.device("cuda")
    scene = (
        handheld(args.data_dir)
        if cfg.reference_mode == "unpaired"
        else paired(args.data_dir, cfg, None if args.evaluate else args.reference_dir)
    )
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        p.error("Choose an empty output directory.")
    out.mkdir(parents=True, exist_ok=True)
    if args.evaluate:
        state = load_scene(args.evaluate, cfg, args.data_dir, device)
        splats = state["splats"]
        perceptual = None
        if not args.render_only:
            perceptual = LearnedPerceptualImagePatchSimilarity(normalize=True).eval().to(device)
        last_step = state["step"]
    else:
        trainer = Trainer(cfg, scene, device, args.dino_repo_dir)
        splats, perceptual = trainer.fit(out)
        last_step = cfg.steps - 1
    evaluate(splats, scene, degree(last_step), perceptual, out, device)


if __name__ == "__main__":
    main()
