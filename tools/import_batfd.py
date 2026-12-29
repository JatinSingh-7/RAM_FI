"""Import post_process.py JSON from the isolated BA-TFD+ environment."""

import argparse
import json
from pathlib import Path

import av

from ram_fi.evidence import sha256, write_json


def main():
    p = argparse.ArgumentParser()
    for key in ("root", "postprocessed", "checkpoint", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    checkpoint = sha256(args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    for relative, proposals in json.loads(args.postprocessed.read_text()).items():
        media = (args.root / relative).resolve()
        if not media.is_relative_to(args.root.resolve()):
            raise ValueError("Invalid data path")
        with av.open(str(media)) as src:
            times = [float(f.pts * f.time_base) for f in src.decode(video=0)]
        if not 1 <= len(times) <= 512 or any(
            abs(t - i / 25) > 0.001 for i, t in enumerate(times)
        ):
            raise ValueError("Expected native LAV-DF 25 fps timestamps")
        if any(not (0 <= a < b <= len(times) and 0 <= s <= 1) for s, a, b in proposals):
            raise ValueError("Proposal outside source")
        digest = sha256(media)
        write_json(
            args.out / (digest + ".json"),
            dict(
                model="batfd_plus_default",
                fps=25,
                sha256=digest,
                checkpoint_sha256=checkpoint,
                cfr_verified=True,
                proposals=proposals,
            ),
        )


if __name__ == "__main__":
    main()
