> Archived first pilot. See [current results and limitations](implementation_status.md) for the GenD and AASIST-L study.

# Experiment record

## Current result

[Corrected pilot at b08f182](https://github.com/JatinSingh-7/RAM_FI/actions/runs/52543420793) · [Unit and integration tests](https://github.com/JatinSingh-7/RAM_FI/actions/runs/52543420820) · [Machine-readable summary](pilot-results.json)

**The corrected checkpoint classified every test item below the validation threshold. It missed all ten manipulated items.** The report generator keeps this checkpoint inconclusive. The pilot is suitable for testing the pipeline only.

The run used clip-level supervision, the same 71/20/20 split, and the same seed as the first run. Validation NLL selected epoch 7. A threshold of 0.6175104662768356 was estimated from validation. The test Brier score was 0.24784, average precision 0.59115, ten-bin ECE 0.06192 and EER 0.50. Precision was undefined because no test item exceeded the threshold. This is an exploratory rerun on a previously inspected test split.

| Method | Inputs | Items | TN | FP | FN | TP | Accuracy | ROC AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Corrected model | Combined cohorts | 20 | 10 | 0 | 10 | 0 | 0.500 | 0.570 |
| Corrected model | Images | 12 | 6 | 0 | 6 | 0 | 0.500 | 0.722 |
| ViT alone | Images | 12 | 2 | 4 | 1 | 5 | 0.583 | 0.778 |
| Corrected model | Speech | 8 | 4 | 0 | 4 | 0 | 0.500 | 0.188 |
| Wav2Vec2 alone | Speech | 8 | 4 | 0 | 1 | 3 | 0.875 | 0.813 |

The frozen specialist baselines used 0.5. Each outperformed the trained network on its small cohort. In this experiment no item had both modalities. These comparisons cannot establish the performance of joint fusion, standalone specialist reliability, or the cause of the training failure.

The workflow ran real pretrained inference, optimized the fusion network, reloaded its weights, generated image and audio reports, checked for visual sensitivity output, and verified both bundles against their original media. The [research artifact](https://github.com/JatinSingh-7/RAM_FI/actions/runs/52543420793/artifacts/18154626614) includes the checkpoint, source references with hashes, training history and held-out scores. GitHub schedules this artifact to expire on 12 January 2027. The reproducible workflow remains in the repository.

## First pilot

[First completed run](https://github.com/JatinSingh-7/RAM_FI/actions/runs/52542464943) at commit [0a38e01](https://github.com/JatinSingh-7/RAM_FI/commit/0a38e014b8cdb8eb56bda5726843b3fe2485aee0) on a GitHub-hosted Ubuntu CPU runner. Python 3.11, PyTorch 2.7.1 CPU, seed 42. Source splits were fixed before fitting. Specialist weights were frozen. A hidden width of 32, four heads, two temporal layers, batch size 8, AdamW learning rate 0.0003 and a maximum of 12 epochs with patience 4 were used. Minimum validation NLL selected epoch 2. The validation-derived threshold was 0.47744192005403024.

**The detector failed to identify any manipulated test item at this operating point.** No deployment or evidentiary conclusion is supported. Both held-out case bundles passed file and source integrity verification. This only demonstrates that the evidence workflow ran.

| Cohort | Test items | TN | FP | FN | TP | Accuracy | ROC AUC | EER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 20 | 9 | 1 | 10 | 0 | 0.450 | 0.580 | 0.500 |
| Face images | 12 | 5 | 1 | 6 | 0 | 0.417 | 0.722 | 0.333 |
| Speech | 8 | 4 | 0 | 4 | 0 | 0.500 | 0.313 | 0.750 |

The test Brier score was 0.24974, average precision 0.57851 and ten-bin ECE 0.03274. Calibration estimates are unreliable with this few observations. No threshold was refitted on the test set.

### Method correction

Review after the first test uncovered one-sided auxiliary supervision. All genuine windows had negative targets. The manipulated clips had no annotated intervals, so there were no positive local targets. In the original implementation the auxiliary term therefore encouraged negative local logits even though clip supervision used both labels. Its contribution to the observed failures is unknown.

The revised trainer checks the training partition for both local classes before including the term. On this corpus only clip labels drive the revised training loss. Since the original test results were already known, subsequent runs using the same split are exploratory and cannot establish generalization. No thresholds are optimized on test labels.

### What the pilot covers

The sample consisted of 72 images and 39 speech clips. It used 71 training items, 20 validation items and 20 held-out test items. Paired face filenames shared a source group. Speech segments shared a group according to the source prefix in their filename. These proxies do not establish subject or speaker disjointness. Identities, scripts, compression, prior exposure during pretraining, and collection artifacts can confound the results. The tiny, mixed cohort is not a benchmark.

**No aligned audiovisual corpus was available for this experiment.** In each real example only one expert is present. The gate then has unit weight and cannot learn cross-modal preferences. The two encoders and shared temporal pathway receive gradients. Joint attention and missing-channel behavior are exercised separately with generated test inputs. Do not combine unrelated voices and faces to manufacture a paired test. Training a joint model requires licensed synchronized footage with documented subject, source, manipulation and time annotations.

The current pilot script explicitly marks its checkpoint research-only. The current analyzer withholds decisions for legacy checkpoints that lack training-pattern metadata. Older code at the first commit should not be used to classify submissions.

### Reproduction

Run `python tools/pilot.py` from a clean installation after reviewing the terms below. Alternatively, manually run the **Licensed pilot** workflow in Actions. The workflow stores `fit/fusion.pt`, history, evaluation, scores and source metadata for 14 days. Raw media, previews and caches stay on the ephemeral runner. Repeated runs can vary with hardware, library versions and upstream availability. The weights are intended for debugging only.

## Model and dataset attribution

The model revisions and label indices were checked against published configuration before running inference.

| Component | Revision | Published terms | Positive class |
|---|---|---|---|
| [prithivMLmods / Deep-Fake-Detector-v2-Model](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model/tree/3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093) | 3a99ae2 | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | ViT index 1, Deepfake |
| [MelodyMachine / Deepfake-audio-detection](https://huggingface.co/MelodyMachine/Deepfake-audio-detection/tree/8fa126974c64f5ba601484de0446ddf1839f58f9) | 8fa1269 | Apache 2.0 | Wav2Vec2 index 0, fake |
| [Sowaiba01 / DeepGuard Deepfake Dataset](https://huggingface.co/datasets/Sowaiba01/Deepfake/tree/d8b189507fc026b3e0c794a06c318cb13d0c8743) | d8b1895 | [MIT](https://opensource.org/license/mit) | fake folder |
| [Gary Stafford / Deepfake Audio Detection](https://huggingface.co/datasets/garystafford/deepfake-audio-detection/tree/fcf5344bb7f82b54b6b932291326d29750ef1e82) | fcf5344 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | fake folder |

The pilot subsamples the datasets, resizes images, resamples and windows audio, and transforms content into numerical features. It does not redistribute source media. Use rests on the dataset publishers' declared terms. Third-party rights and individual consent have not been independently verified. The speech dataset describes real audio sourced from public YouTube recordings and generated audio from several TTS systems. Reassess rights before wider use. No endorsement is implied.
