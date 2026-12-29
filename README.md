# RAM-FI

Research implementation for inspecting images, speech, and audiovisual media for possible manipulation. It samples media on a common clock, runs frozen classifiers, trains a masked temporal fusion model, and writes a reviewable evidence directory.

**Scope.** The original project specification and two PDFs could not be retrieved during implementation. Architecture, checkpoints and interfaces here are engineering choices based on the written brief. Conformance to those documents has not been established. See [experiment record](docs/experiments.md) for the runs and limitations. Do not use this pilot to authenticate media or make decisions about people.

**Pilot outcome.** The [corrected run](docs/experiments.md) scored ROC AUC 0.57 and missed 10 of 10 manipulated items at its validation threshold. Training used separate images and speech clips. Real synchronized audiovisual fusion remains unvalidated. The included pilot workflow produces research-only checkpoints that withhold verdicts.

## Quick start

Use Python 3.11 on Linux. For CPU inference:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install -e .
ram-fi analyze /path/to/input.mp4 outputs/review --explain
```

The first analysis fetches the required pinned weights from Hugging Face. Use `--offline` once the weights are cached. No media is sent to a remote inference service. Install a compatible CUDA build of PyTorch for `--device cuda`. Each command requires a fresh output path.

Open `outputs/review/index.html` locally. The command also prints a manifest digest. Store it separately and verify it against the original file later.

```sh
ram-fi verify outputs/review "$MANIFEST_SHA256" --original /path/to/input.mp4
```

Without a trained checkpoint the overall result stays **Inconclusive**. The report still contains available classifier outputs, signal quality estimates, timestamps, and visual evidence. `--explain` requests a 4 × 4 occlusion sensitivity grid on a representative high-scoring frame. A high local score or a sensitive region does not prove alteration.

## Training and evaluation

Prepare a UTF-8 JSON Lines manifest with one item per line. Paths are relative to the manifest. The example shows the schema only.

```json
{"id":"clip-001","path":"video/001.mp4","group":"capture-001","identities":["subject-A"],"dataset":"study-a","license":"study agreement v1","authorized":true,"split":"train","label":1,"fake_intervals":[[2.0,4.5]]}
```

* `label` is 0 for genuine and 1 for manipulated. Use `train`, `val` and `test`. Both training and validation need both classes. Reserve test labels for evaluation. Include external test datasets in this manifest before extracting features.
* Assign all derivatives of an original recording to the same `group`. Supply stable `identities` across all sources where available. The loader rejects cross-split reuse of groups, declared identities or exact bytes. Missing identity annotations limit this protection.
* Mark `authorized` true only when permitted to train and evaluate on the item. Retain the actual terms and consent records. The program checks the declaration, not its legal sufficiency.
* Optional `fake_intervals` are exhaustive half-open intervals in seconds. Positive clips without intervals have unknown local targets. A genuine clip supplies negative local targets throughout.
* By default, sample 3 frames/s with a 384-pixel maximum edge, 16 kHz mono audio, nonoverlapping 2 s windows and a 120 s cap. Adjust `--fps`, `--window` or `--max-seconds` at extraction within the memory budget. Truncated training items are rejected.

```sh
ram-fi extract data/manifest.jsonl artifacts/cache.json
ram-fi train artifacts/cache.json artifacts/fit --epochs 30 --seed 42
ram-fi evaluate artifacts/cache.json artifacts/test --checkpoint artifacts/fit/fusion.pt
ram-fi analyze /path/to/input.mp4 outputs/fused --checkpoint artifacts/fit/fusion.pt --explain
```

The checkpoint fixes the panel and sampling choices. `history.json` logs training loss and validation NLL. Evaluation verifies the cache digest before scoring held-out rows. `evaluation.json` contains confusion counts, accuracy, precision, recall, specificity, F1, ROC AUC, average precision, interpolated EER, Brier score, ten-bin ECE, curves, source-group bootstrap intervals, per-dataset results and paired expert removals. Undefined metrics are null. Single-expert baselines use mean log odds and a fixed 0.5 threshold. Leave-one-out scores use the fitted model without retraining.

For an independent metric check use `node tools/check_scores.mjs artifacts/test/scores.json THRESHOLD`, substituting the validation threshold from `history.json`. See [design and evidence semantics](docs/design.md).

## Verify the code

```sh
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
node tests/reference_metrics.mjs
python tools/check_pretrained.py
```

The first two commands run offline. The third loads both pinned classifiers on generated probes to check integration. The licensed pilot has a separate [workflow](.github/workflows/pilot.yml). Dataset and model citations are in [the experiment record](docs/experiments.md). Keep media, feature caches, trained weights and case reports private.
