"""Inspect public checkpoint metadata without running any model code."""
import json
import sys
import urllib.request

from huggingface_hub import HfApi, hf_hub_download

for model in sys.argv[1:]:
    try:
        info = HfApi().model_info(model, timeout=20)
        cfg = json.load(open(hf_hub_download(model, "config.json", revision=info.sha)))
        print(json.dumps(dict(model=model, revision=info.sha,
                              license=(info.card_data or {}).get("license"),
                              files=[f.rfilename for f in info.siblings],
                              architecture=cfg.get("architectures"),
                              labels=cfg.get("id2label"))))
    except Exception as exc:
        print(model, type(exc).__name__, str(exc)[:120])
