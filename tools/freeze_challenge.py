"""Freeze an authorized, evaluation-only RAM-FI challenge inventory."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from ram_fi.evidence import describe, sha256, write_json

SETS = {"generated_video", "image", "speech", "singing", "localized_video"}
BUCKETS = {"diagnostic", "holdout", "sentinel"}


def load_cases(manifest, media_root):
    root = media_root.resolve(strict=True)
    cases = {}
    sources = {}
    content = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        for key in ("case_id", "path", "source_group", "authorization", "dataset"):
            if not isinstance(case.get(key), str) or not case[key].strip():
                raise ValueError(f"Missing {key}")
        name = case["case_id"]
        label = case.get("label")
        if type(label) is not int or label not in (0, 1):
            raise ValueError(f"{name}: label must be 0 or 1")
        if name in cases or case.get("set") not in SETS or case.get("bucket") not in BUCKETS:
            raise ValueError(f"{name}: duplicate case ID or invalid set/bucket")
        if "df26" in case["dataset"].lower():
            raise ValueError("DF26 needs its separate locked protocol")
        if label and not case.get("generator"):
            raise ValueError(f"{name}: declare the generator or record unknown")
        groups = case.get("identities", [])
        if not isinstance(groups, list) or any(not isinstance(v, str) or not v for v in groups):
            raise ValueError(f"{name}: identities must be a list of known IDs")
        for key in [("source", case["source_group"]), *(("identity", v) for v in groups)]:
            if sources.setdefault(key, case["bucket"]) != case["bucket"]:
                raise ValueError(f"{name}: {key[0]} crosses evaluation buckets")
        relative = Path(case["path"])
        file = (root / relative).resolve(strict=True)
        if relative.is_absolute() or not file.is_relative_to(root) or not file.is_file():
            raise ValueError(f"{name}: path must point to a file inside the private media root")
        info = describe(file)
        if info["sha256"] in content:
            raise ValueError(f"{name}: duplicate content")
        if case.get("sha256") not in (None, info["sha256"]):
            raise ValueError(f"{name}: content differs from declared SHA-256")
        content.add(info["sha256"])
        intervals = case.get("fake_intervals")
        if label and case["set"] == "localized_video" and not intervals:
            raise ValueError(f"{name}: localized positives need edit intervals")
        if intervals is not None:
            if not isinstance(intervals, list) or (not label and intervals):
                raise ValueError(f"{name}: invalid edit intervals")
            previous_end = 0
            for start, end in intervals:
                if not previous_end <= start < end or not math.isfinite(end):
                    raise ValueError(f"{name}: edit intervals must be finite, ordered and disjoint")
                previous_end = end
        cases[name] = dict(case, path=relative.as_posix(), sha256=info["sha256"], bytes=info["bytes"])

    if not cases:
        raise ValueError("Empty challenge inventory")
    totals = defaultdict(Counter)
    for name, case in cases.items():
        original = case.get("parent_id")
        if original:
            parent = cases.get(original)
            if not parent or parent.get("parent_id") or not case.get("transform"):
                raise ValueError(f"{name}: derivative needs an original parent and transform")
            for key in ("bucket", "set", "source_group", "label", "fake_intervals", "generator", "identities"):
                if parent.get(key) != case.get(key):
                    raise ValueError(f"{name}: derivative changed {key}")
        totals[f"{case['bucket']}/{case['set']}"][
            "derivatives" if original else ("manipulated" if case["label"] else "genuine")
        ] += 1
    return dict(schema=1, inventory_sha256=sha256(manifest), cases=list(cases.values()), totals=totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("media_root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    frozen = load_cases(args.inventory, args.media_root)
    write_json(args.out, frozen)
    print(json.dumps({"counts": frozen["totals"], "freeze_sha256": sha256(args.out)}, indent=2))


if __name__ == "__main__":
    main()
