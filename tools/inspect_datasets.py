"""Review published provenance, terms, and file structure before downloading media."""
import sys
from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
for dataset in sys.argv[1:]:
    info = api.dataset_info(dataset,files_metadata=True)
    print("Revision",dataset,info.sha)
    print("Files",len(info.siblings),[(x.rfilename,x.size) for x in info.siblings[:6]])
    card = hf_hub_download(dataset, "README.md", repo_type="dataset",revision=info.sha)
    with open(card,encoding="utf-8") as stream:
        for i,line in enumerate(stream):
            if i < 32 or any(k in line.lower() for k in ("licens","source","consent","restrict",
                    "terms","provenance","speaker","identit","permission","redistribut","copyright")):
                print("Card",line.strip()[:450])
