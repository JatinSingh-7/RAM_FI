"""Generate reviewable evidence. A detector score alone cannot authenticate media."""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from .data import collate
from .evidence import describe, seal, verify, write_json, sha256
from .pipeline import configuration, extract, rebuild
from .train import restore


@torch.inference_mode()
def score(model, state, windows, device):
    x, mask, times, _, _ = collate([dict(windows=windows,label=0)],model.config.widths)
    x, mask, times = x.to(device), mask.to(device), times.to(device)
    result = model(x,mask,times)
    temp = state["temperature"]
    probability = float(expit(result["logit"].item()/temp))
    impact = {}
    for k,name in enumerate(model.config.widths):
        without = mask.clone()
        without[:,:,k] = False
        if mask[:,:,k].any() and without.any():
            alt = model(x,without,times)["logit"].item()
            impact[name] = probability - float(expit(alt/temp))
        for i,win in enumerate(windows):
            if mask[0,i,k]:
                win.setdefault("weights",{})[name] = result["weights"][0,i,k].item()
    for i,win in enumerate(windows):
        if win["experts"]:
            win["time_weight"] = result["time_weights"][0,i].item()
            win["window_logit"] = result["window_logits"][0,i].item()
    return {"fake_probability":probability,"threshold":state["threshold"],
            "temperature":temp,"ablation_delta":impact}


def explain_peak(panel, windows, directory):
    """Highlight sensitivity for the most suspicious frame of each visual expert."""
    for spec in panel.specs:
        if spec.kind != "image" or spec.name not in panel.loaded:
            continue
        candidates = [w for w in windows if spec.name in w["log_odds"] and "preview" in w]
        if not candidates:
            continue
        win = max(candidates,key=lambda w:w["log_odds"][spec.name][w["frame_times"].index(w["preview_time"])])
        with Image.open(directory/win["preview"]) as im:
            pixels = np.array(im.convert("RGB"))
        values = panel.loaded[spec.name].occlusion(pixels)
        normalized = values / max(float(np.abs(values).max()),1e-6)
        heat = np.asarray(Image.fromarray(normalized.astype("float32")).resize(
            (pixels.shape[1],pixels.shape[0]),Image.Resampling.NEAREST))
        colors = np.where(heat[...,None] > 0,[255,64,0],[0,115,255])
        alpha = np.abs(heat[...,None])*.65
        overlay = (1-alpha)*pixels+alpha*colors
        path = f"sensitivity-{panel.specs.index(spec):02d}.png"
        Image.fromarray(overlay.astype(np.uint8)).save(directory/path)
        win.setdefault("sensitivity",{})[spec.name] = {"image":path,"logit_drop":values.tolist()}


def html_report(report):
    def pct(x):
        return f"{100*x:.1f}%"

    rows = []
    for win in report["windows"]:
        visuals = ""
        for key, label in [("preview","Sampled frame"),("spectrum","Frequency over time")]:
            if key in win:
                visuals += f'<img alt="{label}" src="{win[key]}">'
        for name,detail in win.get("sensitivity",{}).items():
            visuals += f'<img alt="Sensitivity" src="{detail["image"]}"> {escape(name)} occlusion'
        experts = []
        for name,feature in win["experts"].items():
            weight = win.get("weights",{}).get(name)
            experts.append(f"<li>{escape(name)} &nbsp; {pct(expit(feature[0]))} fake score"
                           f" &nbsp; quality {feature[1]:.2f}"
                           + (f" &nbsp; gate {pct(weight)}" if weight is not None else "")+"</li>")
        local = ("Local logit %.2f · pooling weight %.3f" % (win["window_logit"],win["time_weight"])
                 if "window_logit" in win else "")
        rows.append(f'<section><div>{visuals}</div><div><h3>{win["start"]:.2f} – {win["end"]:.2f} s</h3>'
                    + ("<ul>"+"".join(experts)+"</ul>" if experts else "No usable specialist output")
                    + f"<p>{local}</p></div></section>")
    prediction = report.get("prediction")
    summary = (f'Estimated fake probability {pct(prediction["fake_probability"])} '
               f' · threshold {pct(prediction["threshold"])}' if prediction else
               "No combined probability available")
    warnings = "".join("<li>"+escape(w)+"</li>" for w in report["warnings"])
    return f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAM-FI · Evidence review</title>
<style>
body{{margin:auto;padding:4vw;max-width:980px;font:16px/1.55 system-ui;color:#182a39}}
small{{letter-spacing:.15em;color:#24665c}} h1{{margin:.4em 0}}
section{{display:grid;grid-template-columns: minmax(140px,32%) auto;gap:2em;
padding:1em 0;border-top:1px solid #adc5c1;break-inside:avoid}}
img{{display:block;max-width:100%;margin-bottom:6px}}code{{overflow-wrap:anywhere}}
aside{{background:#e5f2ef;padding:1em;margin:1em auto}}
@media(max-width:600px){{section{{display:block}}}}
</style><small>RAM-FI / MEDIA FORENSICS</small><h1>{escape(report['decision'])}</h1>
<b>{summary}</b><p>Source SHA-256<br><code>{report['source']['sha256']}</code></p>
<aside><b>Review limits</b><ul>{warnings}</ul></aside>
<p>Gates and pooling weights describe model behavior. Local logits are uncalibrated.
Frames and spectrograms are review aids. When available, orange overlay cells
indicate a lower fake logit after masking, blue cells indicate a higher logit.
Color is scaled per image. This is not a manipulation mask. See <a href="report.json">report.json</a>
for timestamps, checkpoint details and source metadata.</p>
<h2>Timeline</h2>{''.join(rows)}</html>"""


def analyze(path: Path, out: Path, panel=None, sampling=None, checkpoint=None,
            device="cpu", offline=False, explain=False):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".ram-fi-",dir=out.parent))
    try:
        before = describe(path)
        warnings = ["Research output only. Independent review is required.",
                    "Scores may shift with subject, language, compression or capture conditions."]
        report = dict(source=before,created=datetime.now(timezone.utc).isoformat(),
                      decision="Inconclusive",warnings=warnings)
        if checkpoint is not None:
            model,state = restore(checkpoint,device)
            panel,sampling = rebuild(state["pipeline"],device,offline)
            report["checkpoint"] = {"sha256":sha256(checkpoint),"training":state}
        meta,windows = extract(path,panel,sampling,staging)
        if explain:
            explain_peak(panel,windows,staging)
        if describe(path) != before:
            raise ValueError("Media changed during analysis")
        report.update(media=meta,windows=windows,pipeline=configuration(panel,sampling))
        if meta["truncated"]:
            warnings.append("Only the sampled prefix was analyzed. No whole-file conclusion.")
        if meta["unscored_windows"]:
            warnings.append("Some windows had no usable evidence.")
        available = {k for win in windows for k in win["experts"]}
        report["missing_specialists"] = sorted(set(panel.widths)-available)
        if report["missing_specialists"]:
            warnings.append("Unavailable specialists: "+", ".join(report["missing_specialists"]))
        if checkpoint is None:
            warnings.append("Specialist-only review. No trained fusion checkpoint supplied.")
        elif not available:
            warnings.append("No usable evidence to fuse.")
        elif "training_patterns" not in state or any(
                sorted(w["experts"]) not in state["training_patterns"]
                for w in windows if w["experts"]):
            warnings.append("Specialist combination unseen during training. Fusion withheld.")
        else:
            pred = score(model,state,windows,device)
            report["prediction"] = pred
            if state.get("research_only",True):
                warnings.append("Pilot checkpoint. No authenticity conclusion is supported.")
            elif state["pipeline"]["versions"] != report["pipeline"]["versions"]:
                warnings.append("Software versions differ from feature extraction during training.")
            elif not (meta["truncated"] or meta["unscored_windows"]):
                report["decision"] = ("Above manipulation threshold" if
                                      pred["fake_probability"] >= pred["threshold"]
                                      else "Below manipulation threshold")
        for win in windows:
            win["experts"] = {k:v[:3] for k,v in win["experts"].items()}
        write_json(staging/"report.json",report)
        (staging/"index.html").write_text(html_report(report),encoding="utf-8")
        digest = seal(staging,before)
        verify(staging,digest)
        staging.rename(out)
        return {"manifest_sha256":digest,"decision":report["decision"]}
    except BaseException:
        shutil.rmtree(staging,ignore_errors=True)
        raise
