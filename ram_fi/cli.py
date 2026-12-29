"""Command-line interface for RAM-FI research workflows."""

import argparse
import json
from pathlib import Path

from .data import read_manifest
from .evidence import verify, write_json
from .media import Sampling
from .official import ResearchPanel
from .pipeline import build_cache
from .report import analyze
from .review import log_action, study
from .specialists import VISION, VOICE, Panel, Specialist
from .train import evaluate, recalibrate, train


def main():
    parser = argparse.ArgumentParser(prog="ram-fi")
    commands = parser.add_subparsers(dest="command", required=True)
    review = commands.add_parser("review")
    review.add_argument("queue", type=Path)
    for field in ("case", "actor", "action", "reason"):
        review.add_argument(field)
    survey = commands.add_parser("study")
    survey.add_argument("source", type=Path)
    prep = commands.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("out", type=Path)
    for name in (
        "extract",
        "train",
        "evaluate",
        "analyze",
        "batch",
        "calibrate",
        "verify",
    ):
        p = commands.add_parser(name)
        p.add_argument(
            "source",
            type=Path,
            help={
                "extract": "JSONL manifest",
                "train": "feature cache",
                "evaluate": "feature cache",
                "analyze": "media file",
                "batch": "JSON array of local paths",
                "calibrate": "feature cache",
                "verify": "bundle directory",
            }[name],
        )
        if name != "verify":
            p.add_argument("out", type=Path, help="New destination, must not exist")
            p.add_argument("--device", default="cpu")
        if name in ("extract", "analyze", "batch"):
            p.add_argument("--offline", action="store_true")
            group = p.add_mutually_exclusive_group()
            group.add_argument(
                "--models", type=Path, help="JSON list of pinned specialist definitions"
            )
            group.add_argument("--modality", choices=["image", "audio", "both"])
            p.add_argument("--window", type=float)
            p.add_argument("--stride", type=float)
            p.add_argument("--audio-track", type=int)
            p.add_argument("--registry", type=Path)
            p.add_argument("--proposals", type=Path)
            p.add_argument("--fps", type=float)
            p.add_argument("--max-seconds", type=float)
        if name in ("analyze", "evaluate", "batch", "calibrate"):
            p.add_argument(
                "--checkpoint", required=name in ("evaluate", "calibrate"), type=Path
            )
        if name in ("analyze", "batch"):
            p.add_argument("--queue", type=Path)
            p.add_argument("--operator", default="local")
            p.add_argument("--reason", default="media triage")
            p.add_argument(
                "--explain",
                action="store_true",
                help="Run patch occlusion on peak visual evidence",
            )
        if name in ("train", "calibrate"):
            p.add_argument("--miss-cost", type=float, default=1.0)
        if name == "train":
            p.add_argument("--research-only", action="store_true")
            p.add_argument(
                "--ablation",
                choices=("full", "no_quality", "no_reference", "no_localization"),
                default="full",
            )
            p.add_argument("--segment-weight", type=float, default=0.5)
            p.add_argument("--aux-weight", type=float, default=0.25)
            for key, default in (
                ("epochs", 30),
                ("batch", 16),
                ("lr", 0.0003),
                ("seed", 42),
                ("patience", 6),
                ("hidden", 128),
                ("modality-dropout", 0.2),
            ):
                p.add_argument("--" + key, type=type(default), default=default)
        if name == "evaluate":
            p.add_argument("--repeats", type=int, default=500)
        if name == "verify":
            p.add_argument("digest", help="Externally recorded manifest SHA-256")
            p.add_argument("--original", type=Path)
    args = parser.parse_args()
    if args.command == "review":
        log_action(args.queue, args.case, args.actor, args.action, args.reason)
        return
    if args.command == "study":
        print(json.dumps(study(json.loads(args.source.read_text())), indent=2))
        return
    if args.command == "prepare":
        items = read_manifest(args.source)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as out:
            for item in items:
                # The canonical path is now absolute. Drop the relative alias.
                item.pop("media_path", None)
                out.write(json.dumps(item, default=str) + "\n")
        return
    if args.command == "calibrate":
        print(
            json.dumps(
                recalibrate(
                    args.source, args.checkpoint, args.out, args.device, args.miss_cost
                )
            )
        )
        return
    if args.command == "verify":
        verify(args.source, args.digest, args.original)
        print("Evidence inventory matches the supplied digest.")
        return
    if args.command == "train":
        opts = {k: v for k, v in vars(args).items() if k not in ("command", "source")}
        result = train(args.source, **opts)
    elif args.command == "evaluate":
        result = evaluate(
            args.source, args.checkpoint, args.out, args.device, args.repeats
        )["metrics"]
        result = {k: v for k, v in result.items() if k not in ("roc", "pr")}
    else:
        custom = {
            k: getattr(args, k)
            for k in ("window", "stride", "fps", "max_seconds", "audio_track")
            if getattr(args, k) is not None
        }
        if getattr(args, "checkpoint", None) and (
            custom or args.models or args.modality
        ):
            parser.error("Checkpoint fixes the specialist panel and sampling")
        specs = {"image": [VISION], "audio": [VOICE]}.get(
            args.modality, [VISION, VOICE]
        )
        if args.models:
            specs = [
                Specialist(**entry) for entry in json.loads(args.models.read_text())
            ]
        if args.modality or args.models:
            panel = Panel(specs, args.device, args.offline)
        else:
            panel = ResearchPanel(args.device)
            custom.setdefault("stride", min(1.0, custom.get("window", 2.0)))
        panel.registry, panel.proposals = args.registry, args.proposals
        sampling = Sampling(**custom)
        if args.command == "extract":
            build_cache(args.source, args.out, panel, sampling)
            result = {"cache": str(args.out)}
        else:

            def process(path, out):
                return analyze(
                    path,
                    out,
                    panel,
                    sampling,
                    args.checkpoint,
                    args.device,
                    args.offline,
                    args.explain,
                    args.registry,
                    args.proposals,
                    args.queue,
                    args.operator,
                    args.reason,
                )

            if args.command == "batch":
                args.out.mkdir(parents=True, exist_ok=False)
                result = []
                for i, path in enumerate(json.loads(args.source.read_text())):
                    try:
                        result.append(
                            process(
                                args.source.parent / path, args.out / f"case-{i:04d}"
                            )
                        )
                    except Exception as exc:
                        result.append(dict(index=i, error=type(exc).__name__))
                write_json(args.out / "batch.json", result)
            else:
                result = process(args.source, args.out)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
