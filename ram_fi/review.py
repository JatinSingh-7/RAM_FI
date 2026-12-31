"""Abstention policy, evidence interpretation, and local moderator audit."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.special import expit

REVIEW = "INCONCLUSIVE_REVIEW_REQUIRED"
LOW = "LOW_MANIPULATION_EVIDENCE"
HIGH = "SUSPICIOUS_MANIPULATION_EVIDENCE"


def required_missing(missing, meta, kinds):
    streams = {"image": "video_streams", "audio": "audio_streams"}
    return sorted(name for name in missing if meta.get(streams.get(kinds.get(name)), 1) != 0)


def assess(windows, prediction, eligible, missing, meta):
    reasons = []
    if not eligible or not prediction:
        reasons.append("No applicable, release-eligible calibrated model")
    missing = required_missing(missing, meta, {"aasist_l":"audio", "gend_pe":"image"})
    if missing:
        reasons.append("Missing specialist evidence")
    if meta.get("truncated") or meta.get("unscored_windows"):
        reasons.append("Incomplete sampling or empty windows")
    if meta.get("audio_streams", 0) > 1 or meta.get("video_streams", 0) > 1:
        reasons.append("Multiple tracks, confirm selected streams")
    if meta.get("pts_fallbacks"):
        reasons.append("Inferred timestamps")
    for w in windows:
        flags = []
        values = [float(expit(f[0])) for f in w["experts"].values()]
        if values and max(values) - min(values) > 0.6:
            flags.append("Experts disagree")
        if any(f[1] < 0.2 for f in w["experts"].values()):
            flags.append("Low quality or missing face")
        if w.get("quality", {}).get("clipping", 0) > 0.05:
            flags.append("Clipped audio")
        if w.get("distribution_warning"):
            flags.append("Feature shift heuristic")
        if any(d["status"] == "UNAVAILABLE" for d in w.get("details", {}).values()):
            flags.append("Expert unavailable")
        if (
            len(
                {
                    o["track"]
                    for o in w.get("details", {})
                    .get("gend_pe", {})
                    .get("observations", [])
                    if o.get("track") is not None
                }
            )
            > 1
        ):
            flags.append("Multiple face tracks")
        w["quality_warnings"] = flags
        reasons.extend(flags)
    label = REVIEW
    if prediction and eligible:
        margin = prediction["fake_probability"] - prediction["threshold"]
        if abs(margin) < 0.1:
            reasons.append("Near decision threshold")
        if not reasons:
            label = HIGH if margin > 0 else LOW
    return dict(
        label=label,
        human_review_required=label != LOW,
        reasons=list(dict.fromkeys(reasons)),
        calibrated_manipulation_risk=prediction["fake_probability"]
        if prediction and eligible
        else None,
        threshold_profile="calibration-cost" if eligible else None,
    )


def enrich(report, path, eligible):
    win = report["windows"]
    meta = report["media"]
    specs = report["pipeline"]["specialists"]
    state = assess(
        win, report.get("prediction"), eligible, report["missing_specialists"], meta
    )
    report["assessment"] = state
    report["decision"] = {
        HIGH: "Suspicious evidence",
        LOW: "Low manipulation evidence",
        REVIEW: "Inconclusive",
    }[state["label"]]
    report["warnings"].extend(state["reasons"])
    report["file"] = dict(
        report["source"],
        filename=path.name,
        duration_seconds=meta["duration"],
        video_stream=bool(meta["video_streams"]),
        audio_stream=bool(meta["audio_streams"]),
    )
    report["reference"] = meta["reference"]
    report["provenance_status"] = report["provenance"]["status"]
    report["experts"] = {"temporal_av": meta["temporal"]}
    report["timeline"] = []
    report["evidence"] = []
    for i, w in enumerate(win):
        assets = [w[k] for k in ("excerpt", "spectrum", "preview") if k in w]
        assets.extend(s["image"] for s in w.get("sensitivity", {}).values())
        report["evidence"].extend(assets)
        report["timeline"].append(
            dict(
                window_index=i,
                start_seconds=w["start"],
                end_seconds=w["end"],
                expert_weights=w.get("weights", {}),
                risk_score=None,
                window_logit=w.get("window_logit"),
                quality_warnings=w["quality_warnings"],
                evidence_ids=assets,
            )
        )
    for s in specs:
        name = s["name"]
        available = [i for i, w in enumerate(win) if name in w["experts"]]
        errors = [
            w["details"][name].get("reason")
            for w in win
            if w["details"].get(name, {}).get("status") == "UNAVAILABLE"
        ]
        report["experts"][name] = dict(
            kind=s["kind"],
            status=("PARTIAL" if errors else "OK")
            if available
            else "UNAVAILABLE"
            if errors
            else "NO_VALID_INPUT",
            checkpoint=s["repo"],
            revision=s["revision"],
            review_intervals=review_intervals(win, name),
            valid_windows=available,
            errors=sorted(set(errors)),
        )
    report["audit"].update(created_at=report["created"], model_versions=specs)


def log_action(queue: Path, case, actor, action, reason, **extra):
    if (
        not actor.strip()
        or not reason.strip()
        or action
        not in {
            "queued",
            "viewed",
            "confirmed",
            "dismissed",
            "inconclusive",
            "request_original",
            "escalated",
        }
    ):
        raise ValueError("Provide an actor, valid review action and reason")
    queue.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    event = dict(
        case_id=case,
        actor=actor,
        action=action,
        reason=reason,
        logged_at=datetime.now(timezone.utc).isoformat(),
        **extra,
    )
    with os.fdopen(
        os.open(queue, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "a"
    ) as fp:
        fp.write(json.dumps(event) + "\n")


def study(rows):
    """Summarize actual task records, keeping comparable cases in both conditions."""
    result = {}
    cohorts = []
    for condition in ("manual", "assisted"):
        group = [r for r in rows if r["condition"] == condition]
        if not group or any(r["seconds"] <= 0 for r in group):
            raise ValueError("Both timed conditions required")
        cohorts.append({r["case_id"]: r["truth"] for r in group})
        times = [r["seconds"] for r in group]
        result[condition] = dict(
            n=len(group),
            median=float(np.median(times)),
            p90=float(np.percentile(times, 90)),
            confidence=float(np.mean([r["confidence"] for r in group])),
            error=float(np.mean([r["decision"] != r["truth"] for r in group])),
            agreement=float(np.mean([r["decision"] == r["truth"] for r in group])),
            escalation=float(np.mean([r["escalated"] for r in group])),
        )
    if cohorts[0] != cohorts[1]:
        raise ValueError("Unmatched cases")
    result["median_reduction_pct"] = 100 * (
        1 - result["assisted"]["median"] / result["manual"]["median"]
    )
    return result


def review_intervals(windows, name, enter=0.8, stay=0.6):
    """Hysteresis for navigation only. Boundaries are sampled windows, not ground truth."""
    spans = []
    active = None
    for w in windows:
        feature = w["experts"].get(name)
        if active and w["start"] > active["end"] + 1e-6:
            active = None
        if feature is None:
            active = None
            continue
        score = float(expit(feature[0]))
        if score < (stay if active else enter):
            active = None
        elif active:
            active.update(end=w["end"], peak=max(active["peak"], score))
        else:
            active = dict(start=w["start"], end=w["end"], peak=score)
            spans.append(active)
    return spans
