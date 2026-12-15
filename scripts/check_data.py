"""Read one scene on CPU and check every image against its own camera."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refsift.data import handheld, paired


def check(root, cfg, reference_dir):
    if cfg.dataset == "handheld":
        scene = handheld(root)
    else:
        scene = paired(root, cfg, reference_dir)
    groups = [scene.train, scene.refs, scene.test]
    ids = [i for group in groups for i in group]
    images = [scene.views[i].image.resolve() for i in ids]
    if len(set(images)) != len(ids) or len(ids) != len(scene.views):
        raise ValueError("Repeated image path or a missing view.")
    test = {scene.views[i].image.resolve() for i in scene.test}
    for view in scene.views:
        for arr in (view.K, view.pose):
            if not np.isfinite(arr).all() or abs(np.linalg.det(arr)) < 1e-10:
                raise ValueError(f"Invalid camera for {view.name}")
        view.pixels("cpu")
        if view.reference is not None:
            if view.reference.resolve() in test:
                raise ValueError("Held-out image supplied as supervision.")
            view.pixels("cpu", reference=True)
    if len(scene.xyz) < 4 or scene.xyz.shape != scene.rgb.shape or not np.isfinite(scene.xyz).all():
        raise ValueError("Invalid initial point cloud.")
    return dict(scene=root.parent.name if scene.refs else root.name, train=len(scene.train),
                independent_references=len(scene.refs), test=len(scene.test),
                paired_references=sum(v.reference is not None for v in scene.views),
                points=len(scene.xyz))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data_dir", type=Path, nargs="+", required=True)
    p.add_argument("--reference_dir", type=Path, default=Path("references"))
    args = p.parse_args()
    settings = SimpleNamespace(**{"data_factor": 1, **json.loads(args.config.read_text())})
    for directory in args.data_dir:
        print(json.dumps(check(directory, settings, args.reference_dir)), flush=True)
