# RAM-FI · Reference-aware media forensics

RAM-FI builds local evidence packages for human review of image, speech and audiovisual submissions. The default research panel uses **GenD-PE** and **AASIST-L**. The custom network combines available expert features with signal quality, timestamps, masks and optional source and localization features.

**Research prototype.** The original study uses separate face and speech cohorts. It cannot demonstrate reliable joint audiovisual fusion. Its checkpoint withholds an automated verdict. This tool cannot establish truth, consent, identity or endorsement.

[Implementation and measured results](docs/implementation_status.md) · [Architecture](docs/architecture.md) · [Model sources and limitations](docs/research_notes.md) · [Data terms](docs/dataset_licenses.md) · [Environment](docs/environment_report.md)

**LAV-DF pilot:** The paired audio and video run correctly classified 106 of 144 test clips (73.61%). See the [split, confusion matrix and checkpoint details](docs/lav_df_pilot.md) and [Colab recovery notebook](notebooks/lav_drive_resume.ipynb). The trained weights remain private.

## Windows PowerShell

From the repository root, use Python 3.12 and Git. Install FFmpeg for transforms. The following creates a dedicated CPU environment without changing PowerShell execution policy.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
& $python -m pip install -e ".[visual]"
& $python tools/install_experts.py
& $python tools/smoke_case.py
& $python -m ram_fi.cli analyze artifacts/smoke/excerpt.wav outputs/example --registry artifacts/smoke/registry.json --queue outputs/queue.jsonl --reason "Synthetic noise fixture"
Start-Process outputs/example/index.html
```

The installer fetches pinned source files, the approximately 1.26 GB GenD checkpoint, YuNet and AASIST-L. It checks SHA-256 before installation. Pass `--audio-only` to the installer if storage is limited. Set `RAM_FI_MODELS` to relocate the default `checkpoints` directory. On CUDA systems install matching PyTorch and torchvision CUDA wheels and add `--device cuda` after checking memory. The CPU path is the tested configuration. Keep BA-TFD+ in its own environment as [documented here](docs/research_notes.md).

## Linux or macOS shell

The CPU wheel index below is for Linux. On macOS install compatible native PyTorch wheels instead.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
python -m pip install -e '.[visual]'
python tools/install_experts.py
python tools/smoke_case.py
ram-fi analyze artifacts/smoke/excerpt.wav outputs/example --registry artifacts/smoke/registry.json --queue outputs/queue.jsonl --reason "Synthetic noise fixture"
```

The fixture is deterministic filtered noise with a known one-second source offset. It exercises real model loading and source alignment. It contains no speech or human media. Its scores have no forensic interpretation.

## Review a case

```powershell
& $python -m ram_fi.cli analyze data/input.mp4 outputs/case --fps 3 --window 2 --stride 1 --audio-track 0 --operator analyst --reason "Submitted for review" --queue outputs/queue.jsonl
& $python -m ram_fi.cli verify outputs/case $digest --original data/input.mp4
& $python -m ram_fi.cli review outputs/queue.jsonl $caseId analyst request_original "Multiple tracks"
```

Use fresh output directories. Set `$digest` and `$caseId` to the printed manifest SHA-256 and case ID, retaining the digest independently. A digest protects file integrity only. The local event log is separate from the sealed directory. Restrict access with OS permissions, encrypted storage and an operator-managed deletion schedule. Reports contain derived face and speech data. No remote media upload service is included.

* The JSON and HTML identify missing experts, per-window observations, calibrated risk where eligible, C2PA status, comparison results and routing reasons. The application never changes the submitted file. Default sampling caps analysis at 120 seconds. A truncated case goes to review. Adjust `--max-seconds` within the frame budget.
* `--registry` accepts a local JSON array like the generated fixture registry. Only curator-verified tier 1 or 2 entries with a matching digest and a documented source, organization, approval, subject and license are considered. The operator is responsible for validating these declarations. Reference paths are relative to the registry.
* `--proposals` accepts a folder of hash-bound BA-TFD+ sidecars. `batch` takes a JSON array of media paths relative to the list file. The `study` command summarizes timed human tasks described in the architecture notes.
* Explicit `--modality image`, `--modality audio`, `--modality both` or `--models panel.json` selects the earlier Transformers adapter. Its occlusion option `--explain` applies to supported image classifiers only. The default GenD route reports observations and boxes, without artificial heatmaps.

## Prepare, train and evaluate

Read [the dataset register](docs/dataset_licenses.md) before using the research subset. The commands below use two separately licensed public datasets and save only local files. Do not use the weights for moderation decisions.

```powershell
& $python tools/research_subset.py data/research
& $python -m ram_fi.cli prepare data/research/manifest.jsonl artifacts/approved.jsonl
& $python -m ram_fi.cli extract artifacts/approved.jsonl artifacts/cache.json
& $python tools/run_study.py artifacts/cache.json artifacts/study
& $python -m ram_fi.cli analyze data/input.mp4 outputs/fitted --checkpoint artifacts/study/full/fusion.pt
```

To score the six speech transformations against the same held-out originals, run these commands with FFmpeg installed.

```powershell
& $python tools/robustness.py data/research/audio.jsonl artifacts/audio-variants audio
& $python tools/score_variants.py artifacts/cache.json artifacts/study/full/fusion.pt artifacts/audio-variants/variants.jsonl artifacts/robustness.json
```

Use these individual steps for an independent authorized dataset.

```powershell
& $python -m ram_fi.cli extract data/manifest.jsonl artifacts/custom.json
& $python -m ram_fi.cli train artifacts/custom.json artifacts/fit --research-only --seed 42
& $python -m ram_fi.cli calibrate artifacts/custom.json artifacts/fit-cal --checkpoint artifacts/fit/fusion.pt --miss-cost 1
& $python -m ram_fi.cli evaluate artifacts/custom.json artifacts/test --checkpoint artifacts/fit-cal/fusion.pt
```

Training already performs temperature calibration. The separate command creates a new profile from the dedicated calibration split. Select costs before test evaluation. Feature cache changes invalidate the evaluation digest. Do not tune on held-out labels. For robustness, `python tools/robustness.py data/manifest.jsonl data/variants video` creates test variants and records FFmpeg settings. Use `audio` for audio-only streams. Keep derivatives in their original test group. The scorer checks parent hashes, groups, labels and the original feature cache.

### Input contract

UTF-8 JSON Lines, one approved media file per row. The following row illustrates the schema.

```json
{"sample_id":"clip-1","media_path":"clips/1.mp4","dataset":"approved-study","source_video_id":"source-1","identity_id":"person-1","speaker_id":"speaker-1","label_video":1,"label_audio":null,"label_visual":1,"label_av":null,"fake_intervals":[[1.0,2.4]],"project_split":"train","license_reference":"signed-study-agreement","authorized":true}
```

Use train, val, cal and test. Clip labels are 0 genuine or 1 manipulated. Unknown modality labels remain null. Require both classes in train, validation and calibration. Intervals are exhaustive half-open seconds. Without positive interval annotations the local loss is disabled. Optional generator_id, held_out_generator, manipulation_type, compression_level, post_processing, official_split and sha256 support governance and evaluation. Declare every known subject and speaker via identities. Group source derivatives together. Reject duplicate IDs and cross-split exact bytes, groups and declared identities. Check near duplicates and upstream specialist overlap independently. Use frozen experts or properly grouped out-of-fold features.

### Tests

```sh
python -m unittest discover -s tests -v
node tests/reference_metrics.mjs
```

[Original two-classifier study](docs/experiments.md) and [legacy implementation notes](docs/design.md) are retained for comparison. They describe a different model panel.
