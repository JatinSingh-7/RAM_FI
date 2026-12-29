"""Command-line interface for RAM-FI research workflows."""
import argparse
import json
from pathlib import Path

from .evidence import verify
from .media import Sampling
from .pipeline import build_cache
from .report import analyze
from .specialists import Panel, Specialist, VISION, VOICE
from .train import train, evaluate


def main():
    parser = argparse.ArgumentParser(prog="ram-fi")
    commands = parser.add_subparsers(dest="command",required=True)
    for name in ("extract","train","evaluate","analyze","verify"):
        p = commands.add_parser(name)
        p.add_argument("source",type=Path,help={"extract":"JSONL manifest","train":"feature cache",
                       "evaluate":"feature cache","analyze":"media file","verify":"bundle directory"}[name])
        if name != "verify":
            p.add_argument("out",type=Path,help="New destination, must not exist")
            p.add_argument("--device",default="cpu")
        if name in ("extract","analyze"):
            p.add_argument("--offline",action="store_true")
            group = p.add_mutually_exclusive_group()
            group.add_argument("--models",type=Path,help="JSON list of pinned specialist definitions")
            group.add_argument("--modality",choices=["image","audio","both"])
            p.add_argument("--window",type=float)
            p.add_argument("--fps",type=float)
            p.add_argument("--max-seconds",type=float)
        if name in ("analyze","evaluate"):
            p.add_argument("--checkpoint",required=name=="evaluate",type=Path)
        if name == "analyze":
            p.add_argument("--explain",action="store_true",help="Run patch occlusion on peak visual evidence")
        if name == "train":
            for key,default in (("epochs",30),("batch",16),("lr",.0003),("seed",42),
                                ("patience",6),("hidden",64),("modality-dropout",.2)):
                p.add_argument("--"+key,type=type(default),default=default)
        if name == "evaluate":
            p.add_argument("--repeats",type=int,default=500)
        if name == "verify":
            p.add_argument("digest",help="Externally recorded manifest SHA-256")
            p.add_argument("--original",type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.source,args.digest,args.original)
        print("Evidence inventory matches the supplied digest.")
        return
    if args.command == "train":
        opts = {k:v for k,v in vars(args).items() if k not in ("command","source")}
        result = train(args.source,**opts)
    elif args.command == "evaluate":
        result = evaluate(args.source,args.checkpoint,args.out,args.device,args.repeats)["metrics"]
        result = {k:v for k,v in result.items() if k not in ("roc","pr")}
    else:
        custom = {k:getattr(args,k) for k in ("window","fps","max_seconds") if getattr(args,k) is not None}
        if getattr(args,"checkpoint",None) and (custom or args.models or args.modality):
            parser.error("Checkpoint fixes the specialist panel and sampling")
        specs = {"image":[VISION],"audio":[VOICE]}.get(args.modality,[VISION,VOICE])
        if args.models:
            specs = [Specialist(**entry) for entry in json.loads(args.models.read_text())]
        panel = Panel(specs,args.device,args.offline)
        sampling = Sampling(**custom)
        if args.command == "extract":
            build_cache(args.source,args.out,panel,sampling)
            result = {"cache":str(args.out)}
        else:
            result = analyze(args.source,args.out,panel,sampling,args.checkpoint,args.device,args.offline,args.explain)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
