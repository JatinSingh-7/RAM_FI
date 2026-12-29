"""Extract evidence for training or for an individual case with the same settings."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from importlib.metadata import version

import numpy as np
from PIL import Image
from scipy.signal import spectrogram

from .data import window_target, read_manifest
from .evidence import write_json, sha256
from .media import Sampling, decode
from .specialists import Panel, Specialist


def configuration(panel, sampling):
    return {"specialists":panel.config(),"sampling":asdict(sampling),
            "features":"odds-quality-dispersion-pooled32-v1",
            "versions":{pkg:version(pkg) for pkg in ("torch","transformers","numpy","av","Pillow")}}


def rebuild(config, device, offline):
    if config["features"] != "odds-quality-dispersion-pooled32-v1":
        raise ValueError("Unknown feature layout")
    return (Panel([Specialist(**s) for s in config["specialists"]],device,offline),
            Sampling(**config["sampling"]))


def spectrum(audio):
    _,_,power = spectrogram(audio,fs=16000,nperseg=256,noverlap=192)
    db = 10*np.log10(power + 1e-12)
    vals = np.clip((db[::-1]+110)/90,0,1)
    color = np.stack([vals**.6,vals**1.5,0.13+vals*.62],axis=-1)
    return Image.fromarray((color*255).astype(np.uint8)).resize((384,144))


def extract(path: Path, panel, sampling, assets=None):
    metadata, segments = decode(path,sampling)
    results = []
    for i,(start,end,frames,audio,coverage) in enumerate(segments):
        features, traces = panel.run(frames,audio)
        entry = dict(start=start,end=end,experts=features,log_odds=traces,
                     frame_times=[time for time,_ in frames],audio_coverage=coverage)
        if assets is not None:
            image_branch = next((s.name for s in panel.specs if s.kind=="image" and s.name in traces),None)
            if frames:
                k = int(np.argmax(traces[image_branch])) if image_branch else len(frames)//2
                entry.update(preview=f"frame-{i:04d}.png",preview_time=frames[k][0])
                Image.fromarray(frames[k][1]).save(assets/entry["preview"])
            if audio is not None and len(audio) >= 256:
                entry.update(spectrum=f"audio-{i:04d}.png")
                spectrum(audio).save(assets/entry["spectrum"])
        results.append(entry)
    metadata["unscored_windows"] = sum(not w["experts"] for w in results)
    return metadata,results


def build_cache(manifest: Path, destination: Path, panel: Panel, sampling: Sampling):
    items = read_manifest(manifest)
    records = []
    for raw in items:
        metadata, windows = extract(raw["path"],panel,sampling)
        if sha256(raw["path"]) != raw["sha256"]:
            raise ValueError("Source changed during extraction")
        if metadata["truncated"]:
            raise ValueError(f"Training media truncated for {raw['id']}. Increase sampling budget")
        if not any(w["experts"] for w in windows):
            raise ValueError(f"No usable evidence for {raw['id']}")
        for win in windows:
            win["target"] = window_target(raw,win["start"],win["end"])
        clean = {k:raw[k] for k in ("id","group","label","split","sha256","dataset","license","authorized")}
        clean["identities"] = raw.get("identities",[])
        records.append(dict(clean,windows=windows,metadata=metadata))
    destination.parent.mkdir(parents=True,exist_ok=True)
    write_json(destination,dict(schema=1,records=records,widths=panel.widths,
                                pipeline=configuration(panel,sampling)))
