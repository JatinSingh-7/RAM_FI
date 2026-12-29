"""Recreate a small, unpaired research subset under the published terms in docs/dataset_licenses.md."""

import argparse
import csv
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

FACE = "Sowaiba01/Deepfake"
VOICE = "garystafford/deepfake-audio-detection"
REVISIONS = {
    FACE: ("d8b189507fc026b3e0c794a06c318cb13d0c8743", "mit"),
    VOICE: ("fcf5344bb7f82b54b6b932291326d29750ef1e82", "cc-by-4.0"),
}


def get(url):
    for i in range(4):
        try:
            with urlopen(url, timeout=60) as response:
                return response.read()
        except OSError:
            if i == 3:
                raise
            time.sleep(i + 1)


def url(dataset, name):
    return f"https://huggingface.co/datasets/{dataset}/resolve/{REVISIONS[dataset][0]}/{name}"


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    for dataset, (rev, license) in REVISIONS.items():
        meta = json.loads(
            get(f"https://huggingface.co/api/datasets/{dataset}/revision/{rev}")
        )
        if meta["sha"] != rev or meta["cardData"]["license"] != license:
            raise ValueError("Terms or revision changed")
        (root / (dataset.split("/")[0] + ".md")).write_bytes(
            get(url(dataset, "README.md"))
        )
    files = sorted(
        x["rfilename"] for x in meta["siblings"] if x["rfilename"].endswith(".flac")
    )
    identities = set()
    rows = []

    def add(dataset, remote, label, split, group, ids, gen):
        revision, license = REVISIONS[dataset]
        row = dict(
            id=Path(remote).stem,
            path=Path(remote).name,
            remote=remote,
            dataset=dataset,
            revision=revision,
            license=license,
            authorized=True,
            label=label,
            split=split,
            group=group,
            identities=ids,
            generator_id=gen,
        )
        row["label_visual" if dataset == FACE else "label_audio"] = label
        rows.append(row)

    pairs = csv.DictReader(io.StringIO(get(url(FACE, "metadata.csv")).decode()))
    splits = ["train"] * 24 + ["val"] * 6 + ["cal"] * 6 + ["test"] * 8
    for row in pairs:
        ids = [row["source_identity"], row["target_face"]]
        if not identities.isdisjoint(ids):
            continue
        identities.update(ids)
        split = splits.pop(0)
        for cat in ("fake", "real"):
            add(
                FACE,
                row[cat + "_file"],
                int(row["label_" + cat]),
                split,
                "face-" + row["id"],
                ids,
                row["method"] if cat == "fake" else None,
            )
        if not splits:
            break
    if splits:
        raise ValueError("Insufficient nonoverlapping face pairs")
    # Hold out an entire TTS family. Keep each real recording in one partition.
    for split, count, prefix in [
        ("train", 7, "po"),
        ("val", 2, "po"),
        ("cal", 2, "po"),
        ("test", 3, "hg"),
    ]:
        for label, source in enumerate(["yt", prefix]):
            by_group = {}
            for path in files:
                name = Path(path).stem
                key = "_".join(name.split("_")[:2])
                if name.startswith(source + "_") and key not in identities:
                    by_group.setdefault(key, []).append(path)
            groups = sorted(by_group)[:count]
            if len(groups) < count:
                raise ValueError(f"Insufficient sources {source}")
            for key in groups:
                identities.add(key)
                for path in by_group[key][:2]:
                    add(VOICE, path, label, split, key, [], source if label else None)

    def fetch(row):
        data = get(url(row["dataset"], row["remote"]))
        (root / row["path"]).write_bytes(data)
        row["sha256"] = hashlib.sha256(data).hexdigest()

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, rows))
    # Preserve the order of the original independently extracted cohorts.
    rows.sort(key=lambda row: row["dataset"] != VOICE)
    (root / "audio.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows if r["dataset"] == VOICE)
    )
    (root / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "research items")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
