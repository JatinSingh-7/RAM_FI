"""Manifest validation, auditable feature records, and variable-duration collation."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .evidence import sha256


def read_manifest(path: Path):
    records, ids, locations = [], set(), {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        for key in ("id", "path", "group", "license", "dataset"):
            if not isinstance(r.get(key), str) or not r[key].strip():
                raise ValueError(f"Missing {key}")
        if (r["id"] in ids or r["split"] not in ("train","val","test")
                or r["label"] not in (0,1) or r.get("authorized") is not True):
            raise ValueError("Duplicate id, unknown split, invalid label or unapproved data")
        ids.add(r["id"])
        source = (path.parent/r["path"]).resolve(strict=True)
        digest = sha256(source)
        for key in [("group",r["group"]), ("content",digest),
                    *(("identity",v) for v in r.get("identities",[]))]:
            if locations.setdefault(key,r["split"]) != r["split"]:
                raise ValueError(f"Split leakage by {key[0]}")
        for start, end in r.get("fake_intervals", []):
            if not (0 <= start < end and math.isfinite(end) and r["label"] == 1):
                raise ValueError("Bad temporal annotation")
        records.append(dict(r, path=source, sha256=digest))
    if not records:
        raise ValueError("Empty manifest")
    return records


def window_target(record, start, end):
    if record["label"] == 0:
        return 0
    if "fake_intervals" not in record:
        return -1
    return int(any(a < end and start < b for a,b in record["fake_intervals"]))


def read_cache(path: Path):
    data = json.loads(path.read_text())
    if data.get("schema") != 1:
        raise ValueError("Unsupported cache")
    ids, assignments = set(), {}
    for r in data["records"]:
        if (r["id"] in ids or r["label"] not in (0,1) or not r["license"]
                or r.get("authorized") is not True or r["split"] not in ("train","val","test")):
            raise ValueError("Invalid cache record")
        ids.add(r["id"])
        keys = [("content",r["sha256"]), ("group",r["group"])]
        keys.extend(("identity",i) for i in r.get("identities",[]))
        for k in keys:
            if assignments.setdefault(k, r["split"]) != r["split"]:
                raise ValueError("Split leakage")
    return data


def collate(records, widths):
    b, t, m = len(records), max(len(r["windows"]) for r in records), len(widths)
    x = torch.zeros(b,t,m,max(widths.values()))
    mask = torch.zeros(b,t,m,dtype=torch.bool)
    seconds = torch.zeros(b,t)
    targets = torch.full((b,t), -1.)
    for i, r in enumerate(records):
        for j, win in enumerate(r["windows"]):
            seconds[i,j] = win["start"]
            targets[i,j] = win.get("target",-1)
            if targets[i,j].item() not in (-1,0,1):
                raise ValueError("Invalid window label")
            for k,(name,d) in enumerate(widths.items()):
                entry = win["experts"].get(name)
                if entry is None:
                    continue
                if len(entry) != d:
                    raise ValueError(f"Width mismatch for {name}")
                x[i,j,k,:d] = torch.tensor(entry)
                mask[i,j,k] = True
    return x, mask, seconds, torch.tensor([r["label"] for r in records],dtype=torch.float32), targets


def loader(records, widths, batch_size, shuffle=False):
    return DataLoader(records,batch_size=batch_size,shuffle=shuffle,
                      collate_fn=lambda batch: collate(batch,widths))
