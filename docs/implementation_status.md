# RAM-FI implementation and measured results

**Research only.** The trained checkpoint withholds an authenticity verdict. The two training cohorts contain still images or speech. No sample pairs a video with synchronized speech. With only one expert present its gate weight is necessarily one. This experiment exercises the encoders, temporal pooling and classification, but it cannot measure learned cross-modal reliability, conflict resolution or audiovisual localization.

The specification and both PDFs uploaded in commit `487d560` matched the three original attachments by SHA-256. The [model notes](research_notes.md), [architecture](architecture.md), [data register](dataset_licenses.md) and [environment report](environment_report.md) detail the implementation. [Machine-readable measurements](research-results.json) include model and cache digests, thresholds, training options, evaluation and perturbations.

## What ran

* The CPU pipeline decoded timestamped evidence, ran pretrained GenD-PE with YuNet alignment and AASIST-L with its official waveform adapter, and cached features for 88 images and 241 windows from 55 speech clips. The two specialists stayed frozen. YuNet replaces the upstream demo's RetinaFace detector.
* The network fits train-only feature normalization, uses masked attention and gating, and pools a two-layer temporal Transformer. It trained with clip labels and available visual or audio auxiliary labels. No annotated positive intervals were available for a local loss.
* The CLI supports preparation, extraction, training, recalibration, evaluation, individual or batch inference, evidence verification, review history and reviewer-study summaries. Reports include timestamped media, specialist observations, sampling limits, source matches, Content Credentials status and reasons for escalation.
* The local regression suite passed 32 Python tests and the JavaScript metric checks, including 1,296 four-item ROC AUC cases. An HTML layout check at 390 and 1,180 pixels found no horizontal overflow. Timeline links reached the requested window.
* A filtered-noise fixture used real AASIST-L weights. Reference matching recovered the known one-second offset across three windows. The C2PA reader found no embedded credentials. The fixture tests the software only. Separate held-out speech and image cases both required review with null public risk. Their inventories and the fixture inventory verified against the original inputs and separately retained digests.
* A four-second FFmpeg test pattern with filtered noise ran both official checkpoints together. Both supplied evidence in all four sampled windows. With no faces, the visual fallback operated on entire frames. The combined specialist pattern had never appeared in training. The pipeline withheld fusion and required review. The video and report verified against the recorded digest.
* A CPU batch including model load took 4.88 seconds for one 6.84-second speech file and 15.56 seconds for one image. These individual timings cannot predict throughput.

## Study protocol

The run recorded commit `8d1f161` with a dirty working tree. The runner used two CPU cores and 8 GiB RAM. The [earlier pilot](experiments.md) used other classifiers and some of the same source collections. This is an exploratory reuse of those collections. Neither external generalization nor pretraining independence has been established.

| Partition | Images | Speech | Groups | Genuine | Manipulated |
|---|---:|---:|---:|---:|---:|
| Training | 48 | 28 | 38 | 38 | 38 |
| Validation | 12 | 8 | 10 | 10 | 10 |
| Calibration | 12 | 7 | 10 | 10 | 9 |
| Test | 16 | 12 | 14 | 14 | 14 |

The 44 image pairs use disjoint reported source and target IDs. Speech groups follow recording prefixes, with synthetic prefix hg reserved for testing. The manifests lack verified speaker identities. The original run extracted the two cohorts separately and combined the feature records in speech-first order. The subset script preserves this order for a single extraction. File hashes can differ between runs due to runtime metadata and software versions.

Both configurations were fitted before test scoring. Seed 42, hidden size 64, batch 8, AdamW learning rate 0.0003, maximum 15 epochs, patience 5. Validation loss selected epochs 15 and 5 for the full and quality-ablated models. Fitting from cached features took 5.18 s and 2.54 s respectively. Temperature and equal-cost cutoff were fitted on the calibration partition only. The full model used temperature 2.4404 and cutoff 0.145875. The table shows experimental decisions at each method's own cutoff.

| Method | Correct | False positives | False negatives | ROC AUC |
|---|---:|---:|---:|---:|
| Raw available specialist at 0.5 | 18/28 | 10 | 0 | 0.7296 |
| Logistic stacking | 20/28 | 2 | 6 | 0.8673 |
| Network without quality inputs | 25/28 | 1 | 2 | 0.9490 |
| Full network | 26/28 | 1 | 1 | 0.9541 |
| GenD-PE alone, images at 0.5 | 12/16 | 4 | 0 | 0.9688 |
| AASIST-L alone, speech at 0.5 | 6/12 | 6 | 0 | 0.5000 |

The full network classified 15/16 images and 11/12 speech clips correctly. A genuine image was flagged and a synthetic speech clip was missed. Both error rates were 1/14. Average precision was 0.9440, Brier score 0.0802 and expected calibration error 0.0686. With 500 group bootstrap draws, the 95% percentile intervals were 82.1–100% for accuracy and 0.857–1.000 for ROC AUC. Fourteen test groups give limited precision. A one-item ablation difference does not establish that quality inputs improve performance.

## Speech sensitivity

**Audio format predicts the label perfectly in this subset.** All 28 genuine recordings were stereo at 44.1 kHz and all 27 synthetic recordings were mono at 16 kHz. Resampling to a common format before inference can leave recording and codec cues. AASIST-L alone flagged every held-out clip. The learned classifier may be using source artifacts. A format-matched, speaker-disjoint external evaluation is needed.

For each transformation, the scorer checked the parent hash, group and label, then re-extracted features with the same model and cutoff. The 72 derivatives come from the same 12 clips. They add no independent test subjects.

| Condition | Correct | False positives | False negatives | ROC AUC |
|---|---:|---:|---:|---:|
| Original | 11/12 | 0 | 1 | 0.9722 |
| AAC 64 kb/s | 11/12 | 1 | 0 | 0.9722 |
| MP3 96 kb/s | 12/12 | 0 | 0 | 1.0000 |
| Resampled to 8 kHz | 10/12 | 0 | 2 | 0.9722 |
| Gain reduced by 8 dB | 8/12 | 4 | 0 | 0.7500 |
| Mono | 10/12 | 1 | 1 | 0.9167 |
| Noise on first channel | 9/12 | 1 | 2 | 0.8611 |

The gain change alone caused four of six genuine clips to be flagged. This is a concrete reason to withhold automated decisions.

## Partial and unavailable work

* No approved paired AV corpus with edit boundaries was available. BA-TFD+ is an isolated importer for upstream proposals. Live BA-TFD+ inference, temporal AP on licensed benchmarks, lip synchronization, paired AV training, and reference or localization ablations remain unvalidated. The pipeline marks missing channels unavailable and withholds fusion on unseen expert combinations.
* Real signed credentials, reference retrieval on independently verified originals, unseen identity and cross-dataset accuracy, and timed human studies remain untested. Identification and biometric verification are outside this build. No claims of specialist fine-tuning, GPU throughput, real-time operation or production readiness are supported.
* The CLI runs locally. Deployment still requires access control, consent and retention management, protected audit storage and a validated review policy. Evidence hashes detect changes only when the digest is retained independently.

## Reproduce

Follow the [PowerShell or Linux installation commands](../README.md) from a Git checkout. With the environment activated, pinned experts installed and fresh output directories, run the following.

```sh
python tools/smoke_case.py
python -m ram_fi.cli analyze artifacts/smoke/excerpt.wav outputs/check --registry artifacts/smoke/registry.json --reason "Generated non-speech test"
python -m unittest discover -s tests -v
node tests/reference_metrics.mjs
```

Review the [data terms](dataset_licenses.md) before running the [training and robustness commands](../README.md#prepare-train-and-evaluate). Keep DF26 and other external holdouts locked until the protocol and thresholds are frozen.
