"""Small, reproducible research pilot. Raw media stays on the runner."""
import collections
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

from huggingface_hub import HfApi, hf_hub_download
import torch

from ram_fi.evidence import write_json, verify
from ram_fi.media import Sampling
from ram_fi.pipeline import build_cache
from ram_fi.report import analyze
from ram_fi.specialists import Panel
from ram_fi.train import train,evaluate

SOURCES = {
    "image": ("Sowaiba01/Deepfake","d8b189507fc026b3e0c794a06c318cb13d0c8743","mit"),
    "audio": ("garystafford/deepfake-audio-detection",
              "fcf5344bb7f82b54b6b932291326d29750ef1e82","cc-by-4.0")
}


def order(s):
    return hashlib.sha256(("ram-fi-42:"+s).encode()).hexdigest()


def candidates(kind, files):
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in files:
        folder, _, name = path.partition("/")
        if folder not in ("fake","real"):
            continue
        if kind == "image":
            match = re.fullmatch(r"(?:fake|real)_(\d+)\.jpg", name)
            if not match:
                continue
            key = match.group(1)
        else:
            if not name.endswith(".flac"):
                continue
            key = re.split(r"_(?:c_|part_|p2_|chunk_|segment_)",name[:-5])[0]
        groups[key][int(folder=="fake")].append(path)
    if kind=="image":
        pairs = sorted([k for k,v in groups.items() if len(v)==2],key=order)
        if len(pairs) < 36:
            raise ValueError("Paired image naming changed")
        for i,key in enumerate(pairs[:36]):
            for label in (0,1):
                yield key,label,groups[key][label][0],("train" if i<24 else "val" if i<30 else "test")
    else:
        for label in (0,1):
            keys = sorted([k for k,v in groups.items() if label in v],key=order)
            print("audio source counts",label,len(keys),"examples",keys[:3],flush=True)
            if len(keys)<6:
                raise ValueError("Too few audio groups")
            for i,key in enumerate(keys[:10]):
                split = "test" if i<2 else "val" if i<4 else "train"
                for path in sorted(groups[key][label],key=order)[:2]:
                    yield key,label,path,split


def pilot(base, out):
    torch.set_num_threads(2)
    rows, provenance = [], []
    for kind,(dataset,revision,license_id) in SOURCES.items():
        info = HfApi().dataset_info(dataset,revision=revision)
        if info.card_data.get("license") != license_id or info.sha != revision:
            raise ValueError("License or revision mismatch")
        files = [f.rfilename for f in info.siblings]
        print("layout",dataset,files[2:4],files[-2:],flush=True)
        for key,label,remote,split in candidates(kind, files):
            local = hf_hub_download(dataset,remote,repo_type="dataset",revision=revision)
            name = f"{kind}-{len(rows):04d}"
            path = base/(name+Path(remote).suffix)
            shutil.copyfile(local,path)
            row = dict(id=name,path=path.name,label=label,split=split,group=kind+"-"+key,
                       authorized=True,license=license_id,dataset=dataset)
            rows.append(row)
            provenance.append(dict(row,remote=remote,revision=revision))
    manifest = base/"records.jsonl"
    manifest.write_text("".join(json.dumps(row)+"\n" for row in rows))
    print("Pilot split sizes",collections.Counter(r["split"] for r in rows),flush=True)
    cache = base/"features.json"
    build_cache(manifest,cache,Panel(),Sampling())
    meta = train(cache,out/"fit",epochs=12,batch=8,patience=4,hidden=32,seed=42,research_only=True)
    assert not meta["local_supervision"]
    print("No annotated positive intervals. Clip-level training only.")
    ckpt = out/"fit"/"fusion.pt"
    result = evaluate(cache,ckpt,out/"test",repeats=200)
    cached = json.loads(cache.read_text())
    for source, sample in zip(provenance,cached["records"]):
        source["sha256"] = sample["sha256"]
    write_json(out/"sources.json",provenance)
    write_json(out/"research-only.json",{"intended_use":"integration and failure analysis",
                                         "limitations":"separate single-modality cohorts, small test set"})
    print("SPECIALISTS",json.dumps(result["specialists"]))
    print("PILOT",json.dumps({k:v for k,v in result["metrics"].items() if k not in ("roc","pr")}))
    print("BY DATASET",json.dumps(result["by_dataset"]))
    print("BEST EPOCH",json.loads((out/"fit"/"history.json").read_text())["best_epoch"])
    for kind in SOURCES:
        media = next(base/r["path"] for r in rows if r["split"]=="test" and r["id"].startswith(kind))
        report = base/("case-"+kind)
        summary = analyze(media,report,checkpoint=ckpt,offline=True,explain=True)
        verify(report,summary["manifest_sha256"],media)
        assert summary["decision"] == "Inconclusive"
        assert "prediction" in json.loads((report/"report.json").read_text())
        if kind == "image":
            assert list(report.glob("sensitivity-*.png"))
        print("Verified sealed report",kind)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        pilot(Path(d),Path("artifacts/pilot"))
