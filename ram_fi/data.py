"""Manifest validation, auditable feature records, and variable-duration collation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .evidence import sha256


def govern(r):
    for key, alt in {
        "id": "sample_id",
        "path": "media_path",
        "license": "license_reference",
        "split": "project_split",
        "label": "label_video",
        "group": "source_video_id",
    }.items():
        if alt in r:
            if key in r and r[key] != r[alt]:
                raise ValueError(f"Conflicting {key}")
            r[key] = r[alt]
    if not r.get("path"):
        if r.get("video_path") and r.get("audio_path"):
            raise ValueError("Provide synchronized media_path for separate tracks")
        r["path"] = r.get("video_path") or r.get("audio_path")
    if "df26" in str(r.get("dataset", "")).lower() and r.get("split") != "test":
        raise ValueError("DF26 is a locked holdout")
    if r.get("official_split") and r["official_split"] != r["split"]:
        raise ValueError("Do not reassign official splits")
    if r.get("segment_start_sec") is not None:
        r["fake_intervals"] = [[r["segment_start_sec"], r["segment_end_sec"]]]
    for k in ("label_visual", "label_audio", "label_av"):
        if r.get(k) not in (None, 0, 1):
            raise ValueError(f"Bad label {k}")
    ids = list(r.get("identities") or [])
    ids.extend(str(r[k]) for k in ("speaker_id", "identity_id") if r.get(k) is not None)
    r["identities"] = list(dict.fromkeys(ids))
    if r.get("held_out_generator") and r["split"] != "test":
        raise ValueError("Holdout contamination")
    if r.get("expert_fit") not in (None, "frozen", "out_of_fold"):
        raise ValueError("In-sample stacking is forbidden")


def read_manifest(path: Path):
    records, ids, locations = [], set(), {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        govern(r)
        for key in ("id", "path", "group", "license", "dataset"):
            if not isinstance(r.get(key), str) or not r[key].strip():
                raise ValueError(f"Missing {key}")
        if (
            r["id"] in ids
            or r["split"] not in ("train", "val", "cal", "test")
            or r["label"] not in (0, 1)
            or r.get("authorized") is not True
        ):
            raise ValueError(
                "Duplicate id, unknown split, invalid label or unapproved data"
            )
        ids.add(r["id"])
        source = (path.parent / r["path"]).resolve(strict=True)
        digest = sha256(source)
        if r.get("sha256") and r["sha256"] != digest:
            raise ValueError("Source digest mismatch")
        for key in [
            ("group", r["group"]),
            ("content", digest),
            *(("identity", v) for v in r.get("identities", [])),
        ]:
            if locations.setdefault(key, r["split"]) != r["split"]:
                raise ValueError(f"Split leakage by {key[0]}")
        for start, end in r.get("fake_intervals", []):
            if not (0 <= start < end and math.isfinite(end) and r["label"] == 1):
                raise ValueError("Bad temporal annotation")
        records.append(dict(r, path=source, sha256=digest))
    if not records:
        raise ValueError("Empty manifest")
    check_holdouts(records)
    return records


def window_target(record, start, end):
    if record["label"] == 0:
        return 0
    if "fake_intervals" not in record:
        return -1
    return int(any(a < end and start < b for a, b in record["fake_intervals"]))


def read_cache(path: Path):
    data = json.loads(path.read_text())
    if data.get("schema") != 1:
        raise ValueError("Unsupported cache")
    ids, assignments = set(), {}
    for r in data["records"]:
        govern(r)
        if (
            r["id"] in ids
            or r["label"] not in (0, 1)
            or not r["license"]
            or r.get("authorized") is not True
            or r["split"] not in ("train", "val", "cal", "test")
        ):
            raise ValueError("Invalid cache record")
        ids.add(r["id"])
        keys = [("content", r["sha256"]), ("group", r["group"])]
        keys.extend(("identity", i) for i in r.get("identities", []))
        for k in keys:
            if assignments.setdefault(k, r["split"]) != r["split"]:
                raise ValueError("Split leakage")
    check_holdouts(data["records"])
    return data


def context_features(w):
    q = w.get("quality", {})
    visual = [
        np.log1p(q.get("laplacian_variance", 0)),
        q.get("frame_count", 0),
        w.get("details", {}).get("gend_pe", {}).get("face_count", 0),
    ]
    audio = [
        q.get(k, 0) for k in ("snr_proxy_db", "silence", "clipping", "audio_seconds")
    ]
    out = visual + audio
    for key in ("reference_features", "temporal_features"):
        out += [float(key in w), *w.get(key, [0.0, 0.0, 0.0])]
    return out


def collate(records, widths, extra=False):
    b, t, m = len(records), max(len(r["windows"]) for r in records), len(widths)
    x = torch.zeros(b, t, m, max(widths.values()))
    mask = torch.zeros(b, t, m, dtype=torch.bool)
    seconds = torch.zeros(b, t)
    targets = torch.full((b, t), -1.0)
    for i, r in enumerate(records):
        for j, win in enumerate(r["windows"]):
            seconds[i, j] = win["start"]
            targets[i, j] = win.get("target", -1)
            if targets[i, j].item() not in (-1, 0, 1):
                raise ValueError("Invalid window label")
            for k, (name, d) in enumerate(widths.items()):
                entry = win["experts"].get(name)
                if entry is None:
                    continue
                if len(entry) != d:
                    raise ValueError(f"Width mismatch for {name}")
                x[i, j, k, :d] = torch.tensor(entry)
                mask[i, j, k] = True
    standard = (
        x,
        mask,
        seconds,
        torch.tensor([r["label"] for r in records], dtype=torch.float32),
        targets,
    )
    if not extra:
        return standard
    context = torch.zeros(b, t, 15)
    aux = torch.full((b, 3), -1.0)
    for i, r in enumerate(records):
        for j, win in enumerate(r["windows"]):
            context[i, j] = torch.tensor(context_features(win))
        for j, k in enumerate(("label_visual", "label_audio", "label_av")):
            if r.get(k) is not None:
                aux[i, j] = r[k]
    return (*standard, context, aux)


def loader(records, widths, batch_size, shuffle=False):
    return DataLoader(
        records,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: collate(batch, widths, True),
    )


def check_holdouts(records):
    reserved = {r.get("generator_id") for r in records if r.get("held_out_generator")}
    if None in reserved or any(
        r.get("generator_id") in reserved and r["split"] != "test" for r in records
    ):
        raise ValueError("Held-out generator found outside test")
