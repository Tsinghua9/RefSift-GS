"""LOM matched 3DGS control. Only the enhanced branch and reference target contribute."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from tqdm import trange

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import Config, degree, evaluate, photometric
from refsift.data import paired
from refsift.gaussians import Gaussians
from refsift.render import rasterize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--reference_dir", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.steps < 1:
        p.error("--steps must be positive.")
    cfg = Config(dataset="lom", observation_dir="low", reference_mode="paired",
                 adaptive_gate=False, cue="dense", refinement="none", warmup_steps=0,
                 trust_start=0, seed=args.seed, steps=args.steps)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    scene = paired(args.data_dir, cfg, args.reference_dir)
    field = Gaussians(scene, device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(field.optimizers[0], gamma=0.01 ** (1 / cfg.steps))
    loader = torch.utils.data.DataLoader(scene.train, batch_size=1, shuffle=True)
    samples = iter(loader)
    for step in trange(cfg.steps):
        try:
            idx = next(samples).item()
        except StopIteration:
            samples = iter(loader)
            idx = next(samples).item()
        view = scene.views[idx]
        # Match the original image loader, including uint8 undistortion.
        target = replace(view, image=view.reference).pixels(device)
        g = field.splats
        rgb, _, _, info = rasterize(g["means3d"], g["quats"], g["scales"].exp(),
                                    g["opacities"].sigmoid(), torch.cat((g["sh0"], g["shN"]), 1),
                                    None, *view.camera(device), degree(step))
        info["means2d"].retain_grad()
        loss = photometric(rgb, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        if step < 8000:
            field.accumulate(info)
            field.refine(step)
        for opt in field.optimizers:
            opt.step()
            opt.zero_grad(set_to_none=True)
        scheduler.step()
    settings = asdict(cfg)
    settings["control"] = "reference-only 3DGS"
    torch.save(dict(step=step, splats=field.splats.state_dict(), config=settings),
               args.output_dir / "scene.pt")
    (args.output_dir / "training.json").write_text(json.dumps(dict(config=settings), indent=2))
    metric = LearnedPerceptualImagePatchSimilarity(normalize=True).eval().to(device)
    evaluate(field.splats, scene, degree(step), metric, args.output_dir, device)


if __name__ == "__main__":
    main()
