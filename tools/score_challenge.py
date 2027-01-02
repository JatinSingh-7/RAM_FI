"""Run a frozen RAM-FI fusion checkpoint and its specialists on private test media."""

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
from pathlib import Path
import json
import math

import av
import numpy as np
from scipy.special import expit
import torch

from ram_fi.evidence import describe, encode, sha256, write_json
from ram_fi.metrics import summarize
from ram_fi.pipeline import configuration, extract, rebuild
from ram_fi.report import score
from ram_fi.review import REVIEW, assess, required_missing
from ram_fi.train import restore


def verified_cases(freeze, digest, root, bucket):
    payload = freeze.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Challenge freeze hash mismatch")
    inventory = json.loads(payload)
    if inventory["schema"] != 1:
        raise ValueError("Unknown challenge freeze schema")
    cases = []
    root = root.resolve(strict=True)
    for case in inventory["cases"]:
        if case["bucket"] != bucket:
            continue
        source = (root / case["path"]).resolve(strict=True)
        if not source.is_relative_to(root):
            raise ValueError("Challenge path escapes media root")
        stamp = describe(source)
        if stamp != {"sha256": case["sha256"], "bytes": case["bytes"]}:
            raise ValueError(f"{case['case_id']}: media no longer matches the freeze")
        cases.append((case, source, stamp))
    if not cases:
        raise ValueError(f"No cases in {bucket}")
    return cases


def score_one(path, case, panel, sampling, model, state, version_match):
    methods = {name: None for name in [*panel.widths, "fusion"]}
    row = {k: case.get(k) for k in ("case_id", "label", "set", "generator", "parent_id", "transform")}
    row.update(scores=methods, assessment=REVIEW, reasons=[])
    try:
        meta, windows = extract(path, panel, sampling)
    except (ValueError, av.error.FFmpegError) as error:
        row["reasons"] = [f"Decode rejected input ({type(error).__name__})"]
        return row
    row["sampling"] = dict(
        duration=meta["duration"], analyzed_seconds=meta["analyzed_seconds"],
        sampled_frames=meta["sampled_frames"],
        windows=len(windows), video_codec=meta["video_codec"], audio=meta["audio_inventory"],
    )
    if meta["truncated"] or not windows:
        row["reasons"] = ["Incomplete clip coverage"]
        return row
    if any(end > meta["analyzed_seconds"] + 0.05 for _, end in case.get("fake_intervals", [])):
        row["reasons"] = ["Annotated edit extends beyond decoded clip"]
        return row

    for name in panel.widths:
        logits = [w["experts"][name][0] for w in windows if name in w["experts"]]
        if len(logits) == len(windows):
            methods[name] = float(expit(np.mean(logits)))
    pattern_allowed = all(
        sorted(w["experts"]) in state.get("training_patterns", [])
        for w in windows
    )
    prediction = None
    if pattern_allowed and any(w["experts"] for w in windows):
        prediction = score(model, state, windows, next(model.parameters()).device)
        methods["fusion"] = prediction["fake_probability"]
    missing = required_missing(
        {k for k in panel.widths if methods[k] is None}, meta,
        {s.name: s.kind for s in panel.specs},
    )
    eligible = bool(prediction and version_match and not state.get("research_only", True))
    assessment = assess(windows, prediction, eligible, missing, meta)
    row.update(
        assessment=assessment["label"],
        reasons=assessment["reasons"],
        windows=[
            dict(
                start=w["start"], end=w["end"], frame_times=w["frame_times"],
                audio_range=w["audio_range"], quality=w["quality"],
                weights=w.get("weights", {}),
                window_logit=w.get("window_logit"),
                specialists={
                    k: dict(
                        status=v["status"],
                        repeated_padding=v.get("repeated_padding"),
                        observations=v.get("observations"),
                    )
                    for k, v in w["details"].items()
                },
            )
            for w in windows
        ],
    )
    if not pattern_allowed:
        row["reasons"].append("Specialist pattern outside checkpoint training")
    if not version_match:
        row["reasons"].append("Runtime dependency versions differ from checkpoint")
    return row


def summarize_rows(rows, thresholds):
    buckets = defaultdict(list)
    for row in rows:
        generator = (row["generator"] or "unknown") if row["label"] else "genuine"
        treatment = row["transform"] if row["parent_id"] else "original"
        for key in (
            f"{row['set']}/{treatment}",
            f"{row['set']}/{treatment}/generator/{generator}",
        ):
            buckets[key].append(row)
    result = {}
    for key, items in sorted(buckets.items()):
        methods = {}
        for method, cutoff in thresholds.items():
            selected = [item for item in items if item["scores"][method] is not None]
            methods[method] = {
                "scored": len(selected),
                "unavailable": len(items) - len(selected),
                "metrics": summarize(
                    [row["label"] for row in selected],
                    [row["scores"][method] for row in selected],
                    cutoff,
                ) if selected else None,
            }
        if "fusion" in thresholds:
            for expert in thresholds.keys() - {"fusion"}:
                matched = [row for row in items if all(row["scores"][k] is not None for k in (expert, "fusion"))]
                if matched:
                    methods[f"matched_with_{expert}"] = {
                        method: summarize(
                            [row["label"] for row in matched],
                            [row["scores"][method] for row in matched],
                            thresholds[method],
                        ) for method in (expert, "fusion")
                    }
        result[key] = dict(
            total=len(items),
            review=sum(row["assessment"] == REVIEW for row in items),
            methods=methods,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "media_root", "checkpoint", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--bucket", choices=("diagnostic", "sentinel"), required=True)
    parser.add_argument(
        "--max-seconds", type=float,
        help="Extend the duration budget for a separately recorded diagnostic",
    )
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Select a Colab T4 GPU before scoring. CPU fallback is disabled.")
    cases = verified_cases(args.freeze, args.freeze_sha256, args.media_root, args.bucket)
    if sha256(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Checkpoint hash mismatch")
    model, state = restore(args.checkpoint, "cuda")
    panel, sampling = rebuild(state["pipeline"], "cuda", True)
    if args.max_seconds is not None:
        if args.max_seconds < sampling.max_seconds:
            parser.error("--max-seconds must preserve or extend checkpoint coverage")
        sampling = replace(sampling, max_seconds=args.max_seconds)
    actual = configuration(panel, sampling)
    artifact_keys = ("features", "hashes", "yunet", "specialists")
    if (
        panel.widths != model.config.widths
        or any(encode(actual.get(k)) != encode(state["pipeline"].get(k)) for k in artifact_keys)
    ):
        raise ValueError("Checkpoint and installed specialist schemas differ")
    threshold = state["threshold"]
    if not 0 <= threshold <= 1 or not math.isfinite(state["temperature"]) or state["temperature"] <= 0:
        raise ValueError("Invalid saved calibration")
    thresholds = dict.fromkeys(panel.widths, 0.5)
    thresholds["fusion"] = threshold
    versions_match = actual["versions"] == state["pipeline"]["versions"]
    rows = []
    for case, path, stamp in cases:
        result = score_one(path, case, panel, sampling, model, state, versions_match)
        if describe(path) != stamp:
            raise ValueError(f"{case['case_id']}: media changed during scoring")
        rows.append(result)
    if sha256(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Checkpoint changed during scoring")
    report = dict(
        freeze_sha256=args.freeze_sha256, checkpoint_sha256=args.checkpoint_sha256,
        bucket=args.bucket, thresholds=thresholds, runtime_configuration=actual,
        duration_override=args.max_seconds,
        versions_match=versions_match, counts=summarize_rows(rows, thresholds),
        predictions=rows,
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write_json(args.out, report)


if __name__ == "__main__":
    main()
