"""List candidate datasets for human review. Does not download any media."""
from huggingface_hub import HfApi

api = HfApi()
for term in ("deepfake-audio","deepfake","asvspoof","fakeavceleb"):
    for data in api.list_datasets(search=term,sort="downloads",limit=12,full=True):
        print("candidate", data.id, data.gated,
              [x for x in data.tags if x.startswith("license:")])
