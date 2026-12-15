"""Validate fitted scenes, including the two-field RealRef-15 scene 09 snapshot."""

from dataclasses import asdict
import hashlib
from pathlib import Path

import torch


LEGACY_09 = "e120498eea80f0c5266abc3d7f013b29e1f46263f647f153e79c90bc625d77f4"
MANIFEST_09 = "4beb961aad955b8655ba656bf89a3ae792bab317459f3d90f21671711f9ce3be"
SHAPES = {
    "adjust_b": (1, 3), "adjust_k": (1, 3), "means3d": (3,), "opacities": (),
    "quats": (4,), "scales": (3,), "sh0": (1, 3), "shN": (15, 3), "trust_logit": (1,),
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_scene(path, cfg, data_dir, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not {"splats", "step"} <= state.keys():
        raise ValueError("Expected a fitted scene with a step and Gaussian parameters.")
    splats = state["splats"]
    if "config" not in state:
        if cfg.dataset != "handheld" or digest(path) != LEGACY_09 or state["step"] != 9999:
            raise ValueError("Unknown legacy snapshot. It lacks the camera convention and configuration.")
        if cfg.steps != 10000 or cfg.seed != 42 or cfg.warmup_steps != 2000:
            raise ValueError("Use the original realref15.json settings for this snapshot.")
        state["config"] = asdict(cfg)
        state["manifest_sha256"] = MANIFEST_09
        splats["trust_logit"] = splats.pop("ref_trust_logit")
    for key in ("dataset", "observation_dir", "reference_mode", "data_factor", "evaluation_dir"):
        if state["config"].get(key) != getattr(cfg, key):
            raise ValueError(f"Checkpoint configuration differs in {key}.")
    if "manifest_sha256" in state:
        if digest(data_dir / "manifest.json") != state["manifest_sha256"]:
            raise ValueError("This checkpoint requires the matching scene manifest.")
    if set(splats) != set(SHAPES):
        raise ValueError("Unexpected Gaussian parameter names.")
    count = len(splats["means3d"])
    for key, shape in SHAPES.items():
        tensor = splats[key]
        if not count or tensor.shape != (count, *shape) or tensor.dtype != torch.float32:
            raise ValueError(f"Invalid Gaussian tensor {key}.")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite values in {key}.")
    state["splats"] = {key: val.detach().to(device) for key, val in splats.items()}
    return state
