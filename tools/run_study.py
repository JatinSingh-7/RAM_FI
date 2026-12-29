"""Fixed study protocol. Both models are trained before the test split is evaluated."""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

from ram_fi.data import read_cache
from ram_fi.evidence import sha256, write_json
from ram_fi.train import evaluate, train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = read_cache(args.cache)
    if not any(r["split"] == "cal" for r in data["records"]):
        raise ValueError("Provide a distinct calibration split")
    ablations = ["full", "no_quality"]
    for feature, variant in [
        ("reference_features", "no_reference"),
        ("temporal_features", "no_localization"),
    ]:
        if any(
            feature in w
            for r in data["records"]
            if r["split"] == "train"
            for w in r["windows"]
        ):
            ablations.append(variant)
    args.out.mkdir(parents=True, exist_ok=False)
    git = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
    write_json(
        args.out / "study.json",
        dict(
            commit=git("rev-parse", "HEAD"),
            dirty=bool(git("status", "--porcelain")),
            cache_sha256=sha256(args.cache),
            python=sys.version,
            platform=platform.platform(),
            variants=ablations,
        ),
    )
    for variant in ablations:
        train(
            args.cache,
            args.out / variant,
            epochs=15,
            patience=5,
            seed=42,
            batch=8,
            hidden=64,
            ablation=variant,
            research_only=True,
        )
    for variant in ablations:
        root = args.out / variant
        result = evaluate(args.cache, root / "fusion.pt", root / "test", repeats=500)
        for key in ["metrics", "logistic", "mean_probability"]:
            print(
                variant,
                key,
                json.dumps(
                    {k: v for k, v in result[key].items() if k not in ("roc", "pr")}
                ),
            )
        print("specialists", result["specialists"])


if __name__ == "__main__":
    main()
