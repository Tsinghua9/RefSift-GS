"""Report the equal-weight mean of per-view means, one metrics.json per scene."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean


def summarize(paths):
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Supply one distinct file per scene.")
    means = []
    total_views = 0
    keys = ("psnr", "ssim", "lpips")
    for path in paths:
        record = json.loads(path.read_text())
        rows = record["views"]
        if not rows or len({r["view"] for r in rows}) != len(rows):
            raise ValueError(f"Missing or duplicate views in {path}")
        avg = {key: fmean(row[key] for row in rows) for key in keys}
        if not all(math.isfinite(avg[k]) and math.isclose(avg[k], record[k], abs_tol=1e-6) for k in keys):
            raise ValueError(f"Incorrect per-scene means in {path}")
        means.append(avg)
        total_views += len(rows)
    scores = {k: fmean(m[k] for m in means) for k in keys}
    return {"scenes": len(means), "views": total_views, **scores}


def summarize_reliability(paths):
    records = [json.loads(p.read_text()) for p in paths]
    if len({r["scene"] for r in records}) != len(records):
        raise ValueError("Supply one file per scene.")
    fields = set(records[0]["mean"])
    if not fields or any(set(r["mean"]) != fields for r in records):
        raise ValueError("The same fields must have defined scores in every scene.")
    values = {k: {metric: fmean(r["mean"][k][metric] for r in records)
                  for metric in ("auprc", "auroc", "valid_ratio")} for k in sorted(fields)}
    return dict(scenes=len(paths), views=sum(len(r["views"]) for r in records), mean=values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metrics", type=Path, nargs="+")
    p.add_argument("--reliability", action="store_true", help="Aggregate offline pixel rankings")
    args = p.parse_args()
    fn = summarize_reliability if args.reliability else summarize
    print(json.dumps(fn(args.metrics), indent=2, allow_nan=False))
