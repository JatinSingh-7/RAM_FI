"""Download only pinned official implementation files and model assets. No dataset access."""

import argparse
import os
import shutil
from pathlib import Path
from urllib.request import urlopen

from ram_fi.evidence import sha256
from ram_fi.official import AASIST, GEND, HASHES

CODE = "387a42266dd385fbe8f7626c5d3aa03eea3bfaab"


def install(root, audio_only):
    for name, digest in HASHES.items():
        dst = root / name
        if name.endswith("/AASIST.pth") or (
            audio_only and not name.startswith("aasist/")
        ):
            continue
        if dst.is_file():
            if sha256(dst) != digest:
                raise ValueError(f"Existing file differs from pinned version: {dst}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if name == "yunet.onnx":
            url = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        else:
            vendor, relative = name.split("/", 1)
            base = {
                "aasist": f"https://raw.githubusercontent.com/clovaai/aasist/{AASIST.revision}",
                "GenD": f"https://raw.githubusercontent.com/yermandy/GenD/{CODE}",
                "pe": f"https://huggingface.co/{GEND.repo}/resolve/{GEND.revision}",
            }[vendor]
            url = f"{base}/{relative}"
        print("Fetching", name, flush=True)
        partial = dst.with_suffix(dst.suffix + ".part")
        with urlopen(url, timeout=180) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        if sha256(partial) != digest:
            raise ValueError(f"Unexpected bytes for {name}")
        partial.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(os.getenv("RAM_FI_MODELS", "checkpoints")))
    p.add_argument("--audio-only", action="store_true")
    args = p.parse_args()
    install(args.root, args.audio_only)
