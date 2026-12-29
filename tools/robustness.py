"""Generate recorded, source-grouped evaluation variants using FFmpeg."""

import argparse
import json
import subprocess
from pathlib import Path

from ram_fi.data import read_manifest
from ram_fi.evidence import sha256

VIDEO = {
    "h264": ["-c:v", "libx264", "-crf", "31"],
    "h265": ["-c:v", "libx265", "-crf", "34"],
    "low_bitrate": ["-b:v", "160k"],
    "medium_bitrate": ["-b:v", "650k"],
    "resize": ["-vf", "scale=320:-2,scale=640:-2"],
    "fps": ["-vf", "fps=15"],
    "crop": ["-vf", "crop=trunc(iw*.9/2)*2:trunc(ih*.9/2)*2"],
    "blur": ["-vf", "gblur=sigma=1.2"],
    "noise": ["-vf", "noise=alls=8:all_seed=42"],
}
AUDIO = {
    "aac": ["-c:a", "aac", "-b:a", "64k"],
    "mp3": ["-c:a", "libmp3lame", "-b:a", "96k"],
    "resample": ["-ar", "8000"],
    "gain": ["-af", "volume=-8dB"],
    "mono": ["-ac", "1"],
    "noise": ["-af", "aeval=clip(val(0)+0.015*(random(0)-0.5)\\,-1\\,1)"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("kind", choices=["video", "audio"])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    transforms = VIDEO if args.kind == "video" else AUDIO
    with (args.out / "variants.jsonl").open("x") as out:
        for i, item in enumerate(read_manifest(args.manifest)):
            if item["split"] != "test" or "df26" in item["dataset"].lower():
                continue
            for tag, opts in transforms.items():
                dst = args.out / f"{i:06d}-{tag}.mkv"
                command = [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-n",
                    "-i",
                    str(item["path"]),
                ]
                command += (
                    ["-vn", "-c:a", "flac"]
                    if args.kind == "audio"
                    else ["-c:v", "libx264", "-c:a", "copy"]
                )
                subprocess.run(command + opts + [str(dst)], check=True)
                rec = dict(
                    item,
                    id=f"{item['id']}-{tag}",
                    path=dst.name,
                    post_processing=tag,
                    parent_sha256=item["sha256"],
                    sha256=sha256(dst),
                    ffmpeg_options=opts,
                )
                for key in ("sample_id", "media_path", "video_path", "audio_path"):
                    rec.pop(key, None)
                print(json.dumps(rec), file=out)


if __name__ == "__main__":
    main()
