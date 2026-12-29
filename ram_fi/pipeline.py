"""Extract evidence for training or for an individual case with the same settings."""

from __future__ import annotations

from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import spectrogram

from .context import fingerprint, references, temporal
from .data import read_manifest, window_target
from .evidence import sha256, write_json
from .media import Sampling, decode
from .official import HASHES, WEIGHTS, ResearchPanel
from .specialists import Panel, Specialist


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def configuration(panel, sampling):
    if isinstance(panel, ResearchPanel):
        return dict(
            specialists=panel.config(),
            sampling=asdict(sampling),
            features="research-v2",
            hashes={k: HASHES[v] for k, v in WEIGHTS.items()},
            yunet=HASHES["yunet.onnx"],
            versions={
                k: package_version(k)
                for k in (
                    "torch",
                    "transformers",
                    "numpy",
                    "av",
                    "Pillow",
                    "timm",
                    "opencv-python-headless",
                )
            },
        )
    return {
        "specialists": panel.config(),
        "sampling": asdict(sampling),
        "features": "odds-quality-dispersion-pooled32-v1",
        "versions": {
            pkg: version(pkg)
            for pkg in ("torch", "transformers", "numpy", "av", "Pillow")
        },
    }


def rebuild(config, device, offline):
    if config["features"] == "research-v2":
        return ResearchPanel(device), Sampling(**config["sampling"])
    if config["features"] != "odds-quality-dispersion-pooled32-v1":
        raise ValueError("Unknown feature layout")
    return (
        Panel([Specialist(**s) for s in config["specialists"]], device, offline),
        Sampling(**config["sampling"]),
    )


def spectrum(audio):
    _, _, power = spectrogram(audio, fs=16000, nperseg=256, noverlap=192)
    db = 10 * np.log10(power + 1e-12)
    vals = np.clip((db[::-1] + 110) / 90, 0, 1)
    color = np.stack([vals**0.6, vals**1.5, 0.13 + vals * 0.62], axis=-1)
    return Image.fromarray((color * 255).astype(np.uint8)).resize((384, 144))


def extract(path: Path, panel, sampling, assets=None):
    metadata, segments = decode(path, sampling)
    results = []
    registry = getattr(panel, "registry", None)
    metadata["reference"] = references(
        registry,
        [(a, b, fingerprint(f, s)) for a, b, f, s, _ in segments] if registry else [],
        sampling,
    )
    metadata["temporal"] = temporal(path, metadata, getattr(panel, "proposals", None))
    if hasattr(panel, "begin"):
        panel.begin()
    for i, (start, end, frames, audio, coverage) in enumerate(segments):
        features, traces = panel.run(frames, audio)
        entry = dict(
            start=start,
            end=end,
            experts=features,
            log_odds=traces,
            frame_times=[time for time, _ in frames],
            audio_coverage=coverage,
        )
        entry.update(
            details=getattr(panel, "details", {}),
            audio_range=metadata["audio_ranges"][i],
            quality=signal_quality(frames, audio),
        )
        if metadata["reference"]["matches"]:
            match = metadata["reference"]["matches"][0]
            aligned = next((m for m in match["aligned"] if m["index"] == i), None)
            entry["reference_features"] = [
                match["coverage"],
                float(aligned is not None),
                max(aligned["similarity"].values()) if aligned else 0.0,
            ]
        proposals = [
            p
            for p in metadata["temporal"]["proposals"]
            if p["start"] < end and p["end"] > start
        ]
        if proposals:
            top = max(proposals, key=lambda p: p["score"])
            entry["temporal_features"] = [
                top["score"],
                top["start"] - start,
                top["end"] - start,
            ]
        if assets is not None:
            image_branch = next(
                (s.name for s in panel.specs if s.kind == "image" and s.name in traces),
                None,
            )
            if frames:
                k = (
                    int(np.argmax(traces[image_branch]))
                    if image_branch
                    else len(frames) // 2
                )
                if image_branch == "gend_pe":
                    chosen = entry["details"][image_branch]["observations"][k]["time"]
                    k = entry["frame_times"].index(chosen)
                entry.update(preview=f"frame-{i:04d}.png", preview_time=frames[k][0])
                Image.fromarray(frames[k][1]).save(assets / entry["preview"])
            if audio is not None and len(audio) >= 256:
                entry.update(spectrum=f"audio-{i:04d}.png")
                spectrum(audio).save(assets / entry["spectrum"])
                import soundfile as sf

                entry["excerpt"] = f"audio-{i:04d}.wav"
                sf.write(assets / entry["excerpt"], audio, 16000)
        results.append(entry)
    metadata["unscored_windows"] = sum(not w["experts"] for w in results)
    return metadata, results


def build_cache(manifest: Path, destination: Path, panel: Panel, sampling: Sampling):
    items = read_manifest(manifest)
    records = []
    for raw in items:
        metadata, windows = extract(raw["path"], panel, sampling)
        if sha256(raw["path"]) != raw["sha256"]:
            raise ValueError("Source changed during extraction")
        if metadata["truncated"]:
            raise ValueError(
                f"Training media truncated for {raw['id']}. Increase sampling budget"
            )
        if not any(w["experts"] for w in windows):
            raise ValueError(f"No usable evidence for {raw['id']}")
        for win in windows:
            win["target"] = window_target(raw, win["start"], win["end"])
        clean = {
            k: raw[k]
            for k in (
                "id",
                "group",
                "label",
                "split",
                "sha256",
                "dataset",
                "license",
                "authorized",
            )
        }
        for key in (
            "identities",
            "label_audio",
            "label_visual",
            "label_av",
            "fake_intervals",
            "generator_id",
            "compression_level",
            "manipulation_type",
            "official_split",
            "revision",
            "post_processing",
            "expert_fit",
        ):
            if key in raw:
                clean[key] = raw[key]
        records.append(dict(clean, windows=windows, metadata=metadata))
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        destination,
        dict(
            schema=1,
            records=records,
            widths=panel.widths,
            pipeline=configuration(panel, sampling),
        ),
    )


def signal_quality(frames, audio):
    q = {}
    if frames:
        from scipy.ndimage import laplace

        q["laplacian_variance"] = float(
            np.mean([laplace(x.astype(float).mean(-1)).var() for _, x in frames])
        )
        q["frame_count"] = len(frames)
    if audio is not None:
        power = np.array(
            [np.mean(a * a) for a in np.array_split(audio, max(1, len(audio) // 320))]
        )
        q.update(
            clipping=float(np.mean(np.abs(audio) >= 0.999)),
            silence=float(np.mean(power < 1e-6)),
            snr_proxy_db=float(
                10
                * np.log10(
                    (np.percentile(power, 90) + 1e-10)
                    / (np.percentile(power, 10) + 1e-10)
                )
            ),
            audio_seconds=len(audio) / 16000,
        )
    return q
