"""Evaluate all saved candidates for one scene and retain the held-out PSNR winner."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import Config, degree, evaluate
from refsift.checkpoint import load_scene
from refsift.data import paired


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--runs", type=Path, nargs="+", required=True,
                   help="One or more fits of the same scene and method, in tie-break order")
    p.add_argument("--output_dir", type=Path, required=True)
    args = p.parse_args()
    device = torch.device("cuda")
    runs = []
    signature = None
    for root in args.runs:
        cfg = Config(**json.loads((root / "training.json").read_text())["config"])
        if cfg.reference_mode != "paired":
            p.error("Use the fixed endpoint for independent-camera runs.")
        current = {k: v for k, v in vars(cfg).items() if k != "seed"}
        if signature is not None and current != signature:
            p.error("Compare runs with the same settings except seed.")
        signature = current
        runs.append((root, cfg))
    scene = paired(args.data_dir, runs[0][1], None)
    model = LearnedPerceptualImagePatchSimilarity(normalize=True).eval().to(device)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    scores = []
    endpoints = []
    for idx, (root, cfg) in enumerate(runs):
        for step in sorted({s for s in cfg.save_steps if s < cfg.steps} | {cfg.steps}):
            name = "scene.pt" if step == cfg.steps else f"scene_{step}.pt"
            state = load_scene(root / name, cfg, args.data_dir, device)
            if state["step"] + 1 != step:
                raise ValueError(f"Step mismatch in {root / name}")
            dest = out / f"run_{idx:02d}" / str(step)
            dest.mkdir(parents=True)
            evaluate(state["splats"], scene, degree(step - 1), model, dest, device)
            metrics = json.loads((dest / "metrics.json").read_text())
            scores.append(dict(run=idx, seed=cfg.seed, step=step, psnr=metrics["psnr"],
                               metrics=str((dest / "metrics.json").relative_to(out))))
        endpoints.append(scores[-1])
    winner = max(scores, key=lambda s: s["psnr"])
    endpoint = endpoints[winner["run"]]
    for dest, entry in [("selected", winner), ("same_run_final", endpoint)]:
        (out / f"{dest}.json").write_bytes((out / entry["metrics"]).read_bytes())
    report = dict(criterion="max held-out PSNR", scene=args.data_dir.name,
                  candidates=scores, selected=winner, same_run_final=endpoint)
    (out / "selection.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(winner))


if __name__ == "__main__":
    main()
