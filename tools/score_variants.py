"""Evaluate transformed test derivatives without changing training, calibration, or weights."""

import argparse
from collections import defaultdict
from pathlib import Path

from scipy.special import expit

from ram_fi.data import read_cache, read_manifest
from ram_fi.evidence import sha256, write_json
from ram_fi.metrics import summarize
from ram_fi.pipeline import extract, rebuild
from ram_fi.train import restore, predict


def evaluate_variants(cache: Path, checkpoint: Path, manifest: Path, out: Path):
    model, state = restore(checkpoint)
    if sha256(cache) != state["cache_sha256"]:
        raise ValueError("Wrong parent cache")
    test = {
        r["sha256"]: r for r in read_cache(cache)["records"] if r["split"] == "test"
    }
    panel, sampling = rebuild(state["pipeline"], "cpu", True)
    groups = defaultdict(list)
    seen = set()
    for r in read_manifest(manifest):
        parent = test[r["parent_sha256"]]
        key = r["post_processing"], r["parent_sha256"]
        if (
            key in seen
            or r["split"] != "test"
            or r["label"] != parent["label"]
            or r["group"] != parent["group"]
            or "df26" in parent["dataset"].lower()
        ):
            raise ValueError("Invalid test derivative")
        seen.add(key)
        meta, windows = extract(r["path"], panel, sampling)
        if meta["truncated"] or not any(w["experts"] for w in windows):
            raise ValueError("Invalid variant")
        groups[key[0]].append((parent, dict(windows=windows, label=r["label"])))
    results = {}
    for condition, pairs in groups.items():
        results[condition] = {}
        for name, rows in zip(["original", "transformed"], zip(*pairs)):
            y, z = predict(model, list(rows), "cpu")
            results[condition][name] = summarize(
                y, expit(z / state["temperature"]), state["threshold"]
            )
    write_json(out, dict(checkpoint_sha256=sha256(checkpoint), metrics=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("cache", "checkpoint", "manifest", "out"):
        p.add_argument(field, type=Path)
    evaluate_variants(**vars(p.parse_args()))
