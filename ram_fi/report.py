"""Generate reviewable evidence. A detector score alone cannot authenticate media."""

from __future__ import annotations

import shutil
import tempfile
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from time import perf_counter, process_time
from uuid import uuid4

import numpy as np
import torch
from PIL import Image
from scipy.special import expit

from .context import provenance
from .data import collate
from .evidence import describe, seal, sha256, verify, write_json
from .pipeline import configuration, extract, rebuild
from .review import enrich, log_action, required_missing
from .train import restore


@torch.inference_mode()
def score(model, state, windows, device):
    x, mask, times, _, _, context, _ = collate(
        [dict(windows=windows, label=0)], model.config.widths, True
    )
    context = context.to(device)
    x, mask, times = x.to(device), mask.to(device), times.to(device)
    result = model(x, mask, times, context)
    temp = state["temperature"]
    probability = float(expit(result["logit"].item() / temp))
    impact = {}
    for k, name in enumerate(model.config.widths):
        without = mask.clone()
        without[:, :, k] = False
        if mask[:, :, k].any() and without.any():
            alt = model(x, without, times, context)["logit"].item()
            impact[name] = probability - float(expit(alt / temp))
        for i, win in enumerate(windows):
            if mask[0, i, k]:
                win.setdefault("weights", {})[name] = result["weights"][0, i, k].item()
    for i, win in enumerate(windows):
        if win["experts"]:
            if model.config.version == 2:
                standardized = ((x[0, i] - model.center) / model.scale)[mask[0, i]]
                win["distribution_warning"] = bool((standardized.abs() > 6).any())
                win["auxiliary_logits"] = {
                    k: float(v)
                    for k, v in zip(
                        ("visual", "audio", "av"), result["aux"][0, i].tolist()
                    )
                    if k in state.get("supervised_heads", [])
                }
            win["time_weight"] = result["time_weights"][0, i].item()
            win["window_logit"] = result["window_logits"][0, i].item()
    return {
        "fake_probability": probability,
        "threshold": state["threshold"],
        "temperature": temp,
        "ablation_delta": impact,
    }


def explain_peak(panel, windows, directory):
    """Highlight sensitivity for the most suspicious frame of each visual expert."""
    for spec in panel.specs:
        if spec.kind != "image" or not hasattr(
            panel.loaded.get(spec.name), "occlusion"
        ):
            continue
        candidates = [
            w for w in windows if spec.name in w["log_odds"] and "preview" in w
        ]
        if not candidates:
            continue
        win = max(
            candidates,
            key=lambda w: w["log_odds"][spec.name][
                w["frame_times"].index(w["preview_time"])
            ],
        )
        with Image.open(directory / win["preview"]) as im:
            pixels = np.array(im.convert("RGB"))
        values = panel.loaded[spec.name].occlusion(pixels)
        normalized = values / max(float(np.abs(values).max()), 1e-6)
        heat = np.asarray(
            Image.fromarray(normalized.astype("float32")).resize(
                (pixels.shape[1], pixels.shape[0]), Image.Resampling.NEAREST
            )
        )
        colors = np.where(heat[..., None] > 0, [255, 64, 0], [0, 115, 255])
        alpha = np.abs(heat[..., None]) * 0.65
        overlay = (1 - alpha) * pixels + alpha * colors
        path = f"sensitivity-{panel.specs.index(spec):02d}.png"
        Image.fromarray(overlay.astype(np.uint8)).save(directory / path)
        win.setdefault("sensitivity", {})[spec.name] = {
            "image": path,
            "logit_drop": values.tolist(),
        }


def html_report(report):
    def pct(x):
        return f"{100 * x:.1f}%"

    rows = []
    links = []
    matches = report["reference"]["matches"]
    matched = {m["index"]: m for m in matches[0]["aligned"]} if matches else {}
    for i, win in enumerate(report["windows"]):
        links.append(f'<a href="#w{i}">{win["start"]:.2f}s</a>')
        visuals = ""
        for key, label in [
            ("preview", "Sampled frame"),
            ("spectrum", "Frequency over time"),
        ]:
            if key in win:
                visuals += f'<img alt="{label}" src="{win[key]}">'
        for name, detail in win.get("sensitivity", {}).items():
            visuals += f'<img alt="Sensitivity" src="{detail["image"]}"> {escape(name)} occlusion'
        if "excerpt" in win:
            visuals += f'<audio controls preload="none" src="{win["excerpt"]}"></audio>'
        experts = []
        for name, feature in win["experts"].items():
            weight = win.get("weights", {}).get(name)
            experts.append(
                f"<li>{escape(name)} &nbsp; {pct(expit(feature[0]))} fake score"
                f" &nbsp; quality {feature[1]:.2f}"
                + (f" &nbsp; gate {pct(weight)}" if weight is not None else "")
                + "</li>"
            )
        if i in matched:
            source = matched[i]
            experts.append(
                f"<li>Source candidate · {source['source_start']:.2f} – {source['source_end']:.2f} s</li>"
            )
        if win["audio_range"]:
            a, b = win["audio_range"]
            experts.append(
                f"<li>Audio · {a:.3f} – {b:.3f} s · {pct(win['audio_coverage'])} covered</li>"
            )
        if "preview_time" in win:
            experts.append(f"<li>Preview frame at {win['preview_time']:.3f} s</li>")
        local = (
            "Local logit %.2f · pooling weight %.3f"
            % (win["window_logit"], win["time_weight"])
            if "window_logit" in win
            else ""
        )
        experts.extend(
            "<li>" + escape(flag) + "</li>" for flag in win["quality_warnings"]
        )
        faces = win["details"].get("gend_pe", {}).get("observations", [])
        for face in faces:
            if face.get("track") is not None:
                experts.append(
                    f"<li>Track {face['track']} at {face['time']:.3f}s · detector {face['confidence']:.2f}</li>"
                )
        rows.append(
            f"<section id='w{i}'><div>{visuals}</div><div><h3>{win['start']:.2f} – {win['end']:.2f} s</h3>"
            + (
                "<ul>" + "".join(experts) + "</ul>"
                if experts
                else "No usable specialist output"
            )
            + f"<p>{local}</p></div></section>"
        )
    prediction = report.get("prediction")
    summary = (
        f"Experimental model score {pct(prediction['fake_probability'])} "
        f" · threshold {pct(prediction['threshold'])}"
        if prediction
        else "No combined probability available"
    )
    warnings = "".join("<li>" + escape(w) + "</li>" for w in report["warnings"])
    reference = report["reference"]
    comparison = escape(reference["status"])
    if reference["matches"]:
        top = reference["matches"][0]
        comparison += f" · {escape(str(top['source']['organization']))} · {pct(top['coverage'])} window coverage"
        comparison += f"<br>Unmatched intervals {escape(str(top['unmatched']))}"
    statuses = " · ".join(
        escape(k) + " " + v["status"] for k, v in report["experts"].items()
    )
    models = "".join(
        f"<li>{escape(m['name'])} · {escape(m['repo'])} @ <code>{escape(m['revision'][:12])}</code></li>"
        for m in report["audit"]["model_versions"]
    )
    details = "".join(
        f"<li>{escape(key)} · {x['start']:.3f} – {x['end']:.3f} s · score {x['score']:.3f}</li>"
        for key, x in [
            ("BA-TFD+", p) for p in report["experts"]["temporal_av"]["proposals"]
        ]
    )
    for key, spec in report["experts"].items():
        for segment in spec.get("review_intervals", []):
            details += f"<li>{escape(key)} · {segment['start']:.3f} – {segment['end']:.3f} s · peak {pct(segment['peak'])}</li>"
    return f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAM-FI · {escape(report["file"]["filename"])}</title>
<style>
*{{box-sizing:border-box}}body{{margin:0 auto;padding:4vw;max-width:1050px;font:16px/1.55 system-ui;color:#142e35}}
small{{letter-spacing:.15em;color:#176855;font-weight:bold}}h1,h2,h3{{line-height:1.2;margin:0 0 .55em}}
h1{{font-size:clamp(1.8em,5vw,3.5em);letter-spacing:-.04em}}h2{{margin-top:1.5em}}
header{{background:#12343d;color:white;padding:2em;margin:1em 0;border-radius:.5em}}
header p{{margin:0 0 .6em;color:#a3e8cf;font-weight:600}}
section{{display:grid;grid-template-columns:minmax(160px,38%) auto;gap:2em;
padding:1.6em 0;border-top:1px solid #adc5c1;break-inside:avoid}}
section:target{{background:#f0faf7}}audio{{width:100%}}img{{display:block;max-width:100%;margin-bottom:8px}}
code{{overflow-wrap:anywhere}}aside{{background:#e5f2ef;padding:1em 1.5em;margin:1em auto;border-left:4px solid #176855}}
a{{color:#126451}}nav{{display:flex;flex-wrap:wrap;gap:.5em;margin:1em 0}}nav a{{border:1px solid #a9c1c0;padding:.4em .8em;text-decoration:none;border-radius:.3em}}
@media(max-width:600px){{section{{display:block}}}}@media print{{nav,audio{{display:none}}}}
</style><small>RAM-FI / RESEARCH EVIDENCE</small>
<header><p>{escape(report["file"]["filename"])} · {escape(report["audit"]["reason"])}</p>
<h1>{escape(report["decision"])}</h1>{summary}</header>
<p>{statuses}</p><aside><b>Review limits</b><ul>{warnings}</ul></aside>
<h2>Source and provenance</h2>
<p>Content Credentials · {report["provenance_status"]}<br>Source comparison · {comparison}</p>
<p>Credential status and source similarity cannot establish the truth of a statement.</p>
<h2>Review intervals</h2>
<ul>{details or "<li>No interval selected</li>"}</ul>
<p>Detector peaks are uncalibrated navigation cues. Only localizer proposals estimate edit boundaries.
A gate weight describes a contribution to this model, not proof of manipulation.</p>
<h2>Evidence timeline</h2>
<nav>{"".join(links)}</nav>{"".join(rows)}
<h2>Audit</h2><p>Case <code>{report["case_id"]}</code> · {report["created"]}<br>
Source SHA-256 <code>{report["source"]["sha256"]}</code></p><ul>{models}</ul>
<p>See <a href="report.json">structured evidence</a> and the <a href="manifest.json">file inventory</a>.</p></html>"""


def analyze(
    path: Path,
    out: Path,
    panel=None,
    sampling=None,
    checkpoint=None,
    device="cpu",
    offline=False,
    explain=False,
    registry=None,
    proposals=None,
    queue=None,
    operator="local",
    reason="media triage",
):
    started, cpu = perf_counter(), process_time()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".ram-fi-", dir=out.parent))
    try:
        if not path.is_file() or path.stat().st_size > 2_000_000_000:
            raise ValueError("Unsupported input or size")
        before = describe(path)
        warnings = [
            "Research output only. Independent review is required.",
            "Scores may shift with subject, language, compression or capture conditions.",
        ]
        report = dict(
            schema_version="2.0",
            case_id=uuid4().hex,
            audit=dict(pipeline_version="2.0", operator=operator, reason=reason),
            provenance=provenance(path),
            source=before,
            created=datetime.now(timezone.utc).isoformat(),
            decision="Inconclusive",
            warnings=warnings,
        )
        if checkpoint is not None:
            model, state = restore(checkpoint, device)
            panel, sampling = rebuild(state["pipeline"], device, offline)
            report["checkpoint"] = {"sha256": sha256(checkpoint), "training": state}
        panel.registry, panel.proposals = registry, proposals
        meta, windows = extract(path, panel, sampling, staging)
        if explain:
            explain_peak(panel, windows, staging)
        if describe(path) != before:
            raise ValueError("Media changed during analysis")
        report.update(
            media=meta, windows=windows, pipeline=configuration(panel, sampling)
        )
        if meta["truncated"]:
            warnings.append(
                "Only the sampled prefix was analyzed. No whole-file conclusion."
            )
        if meta["unscored_windows"]:
            warnings.append("Some windows had no usable evidence.")
        available = {k for win in windows for k in win["experts"]}
        report["missing_specialists"] = required_missing(
            set(panel.widths) - available, meta, {s.name:s.kind for s in panel.specs}
        )
        if report["missing_specialists"]:
            warnings.append(
                "Unavailable specialists: " + ", ".join(report["missing_specialists"])
            )
        if checkpoint is None:
            warnings.append(
                "Specialist-only review. No trained fusion checkpoint supplied."
            )
        elif not available:
            warnings.append("No usable evidence to fuse.")
        elif "training_patterns" not in state or any(
            sorted(w["experts"]) not in state["training_patterns"]
            for w in windows
            if w["experts"]
        ):
            warnings.append(
                "Specialist combination unseen during training. Fusion withheld."
            )
        else:
            pred = score(model, state, windows, device)
            report["prediction"] = pred
            if state.get("research_only", True):
                warnings.append(
                    "Pilot checkpoint. No authenticity conclusion is supported."
                )
            elif state["pipeline"]["versions"] != report["pipeline"]["versions"]:
                warnings.append(
                    "Software versions differ from feature extraction during training."
                )
            elif not (meta["truncated"] or meta["unscored_windows"]):
                report["decision"] = (
                    "Above manipulation threshold"
                    if pred["fake_probability"] >= pred["threshold"]
                    else "Below manipulation threshold"
                )
        eligible = report["decision"] != "Inconclusive"
        enrich(report, path, eligible)
        elapsed = perf_counter() - started
        import psutil

        proc = psutil.Process()
        report["audit"].update(
            seconds=elapsed,
            cpu_seconds=process_time() - cpu,
            seconds_per_media_minute=60 * elapsed / meta["analyzed_seconds"]
            if meta["analyzed_seconds"]
            else None,
            serial_clips_per_hour=3600 / elapsed,
            rss_bytes=proc.memory_info().rss,
            peak_vram=torch.cuda.max_memory_allocated()
            if device.startswith("cuda")
            else None,
        )
        for win in windows:
            win["experts"] = {k: v[:3] for k, v in win["experts"].items()}
        write_json(staging / "report.json", report)
        (staging / "index.html").write_text(html_report(report), encoding="utf-8")
        digest = seal(staging, before)
        verify(staging, digest)
        staging.rename(out)
        if queue and report["assessment"]["human_review_required"]:
            log_action(
                queue,
                report["case_id"],
                operator,
                "queued",
                reason,
                manifest_sha256=digest,
                reasons=report["assessment"]["reasons"],
            )
        return {
            "case_id": report["case_id"],
            "assessment": report["assessment"],
            "manifest_sha256": digest,
            "decision": report["decision"],
        }
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
