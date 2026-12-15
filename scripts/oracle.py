"""LOM E.4 diagnostic only. This entry point grants access to synthetic masks."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import Config, Trainer, degree, evaluate, photometric
from refsift.data import paired
from scripts.evaluate_reliability import aligned_alpha


@dataclass
class OracleConfig(Config):
    diagnostic: str = "oracle_mask"


class OracleTrainer(Trainer):
    def paired_loss(self, view, render, camera, alpha, step):
        ref = view.pixels(self.device, reference=True)
        weight = 1 - aligned_alpha(view, self.mask_dir)
        mask = torch.from_numpy(weight).to(render)[None, None]
        self.reference_calls += 1
        return photometric(render, ref, mask), render.new_zeros(())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--mask_dir", type=Path, required=True)
    p.add_argument("--reference_dir", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--smoke", action="store_true", help="Six iterations to test the diagnostic")
    args = p.parse_args()
    config = Path(__file__).resolve().parents[1] / "configs/ablations/dense.json"
    cfg = OracleConfig(**json.loads(config.read_text()))
    if args.smoke:
        cfg.steps, cfg.warmup_steps = 6, 2
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    scene = paired(args.data_dir, cfg, args.reference_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    trainer = OracleTrainer(cfg, scene, device, None)
    trainer.mask_dir = args.mask_dir
    splats, metric = trainer.fit(args.output_dir)
    evaluate(splats, scene, degree(cfg.steps - 1), metric, args.output_dir, device)


if __name__ == "__main__":
    main()
