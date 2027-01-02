# RAM-FI • model-v2 | Problem 5, India AI Fest 2027

Research. Do not use scores to verify identity or to impose sanctions. No raw media should be published.

## Audit before implementation
Read the Comprehensive Project Report (30 pp.), Proposed Research Paper (12 pp.), repository source and tests at the pinned main revision, Untitled0 and Ramfi1. Untitled1 was blank at entry. Prior pilot counts come from joint_research, not from the v2 experiment. "Done" below refers to the narrow stated task. For model features a test alone is insufficient: require real inputs, a measurable output change, a regression test and a matched comparison.

|Area / report pages (C = comprehensive, P = paper)|Initial status|Evidence and remaining check|
|---|---|---|
|R1 file intake, C6–11 P4–6|Partial|CLI handles images, speech and video, hashes media, bounds decoding, records streams. No hardened sandbox, multi-tenant storage or verified deletion policy.|
|R2 PTS, windows, alignment|Partial|PyAV time mapping, audio ranges, frame times, offsets, masks, overlapping extraction exist. Need VFR, drift, corruption and real edit-boundary tests.|
|Visual panel|Partial|YuNet and frozen GenD-PE ran on 88 face images. Whole-frame fallback, tracking and quality need actor and codec ablations. No measured F3-Net, FTCN, Face X-ray, Xception or EfficientNet gains.|
|Speech panel|Partial|AASIST-L ran on speech. Two seconds shorter than 64,600 samples at 16 kHz. Need real-window comparison and padding audit. ECAPA and ArcFace remain optional.|
|Temporal proposals, sync|Partial / missing|Existing BA-TFD+ sidecar validator, no verified live inference; no validated lip sync expert. Boundary regression missing. A mismatch is not a synthesized voice.|
|R3 explanation, C12 P10–11|Partial|Frame snapshots, audio excerpts, spectra, quality flags, traces, occlusion sensitivity, weights and HTML exist. Attention is not a causal explanation. Need real reviewer measurement.|
|R4 references, C8 P5–6|Partial|Registry, fingerprints, time alignment and toy offset fixture. Need approved independent sources, robust embeddings, no-match tests, retrieval precision@k and integrity checks. No identity claim.|
|Provenance|Partial|C2PA support, hashes and evidence verification exist. Signed real-world cases, revocation and secure digest retention unverified. Absence is neutral.|
|Fusion, C7 P7–8|Partial|Train-only normalization, projections, attention, gate, quality, dropout, missing masks, timestamp encoding, temporal Transformer, auxiliary logits, local and clip objectives exist. Prior pilot has 64 controlled clips, no authentic AI edit benchmark. Need paired ablation, reliable supervised modality labels and boundary heads.|
|R5 review, calibration|Partial|Temperature, threshold, near-margin and quality review, queue and action history exist. Missing stream defect, release criteria, cost audit, risk-coverage and held-out calibration remain important.|
|R6 splits, C9–10 P9|Partial|Source, identity, content and generator checks; need full metadata, independent AI generators, out-of-fold specialists if fine-tuned, near-duplicate and upstream overlap audit. Lock DF26.|
|R7 metrics, C11 P10|Partial|Confusion counts, ROC, AP, EER, bootstrap, ECE, Brier, localization code present. New AV metrics and attack-family validation missing. ASV cost metrics require the official protocol.|
|R8 timing, C13 P10–11|Partial|Study summarizer exists. No paired randomized human observations; reviewer-time gain unknown.|
|API and review workspace|Partial|CLI, static evidence and local Python demo exist. Integrated private FastAPI/React screen and reviewer access controls missing at baseline.|
|C14–19 engineering and submission|Partial|Pinned expert hashes, feature cache, logs and manifests exist. Need resume verification, versioned metrics, FFmpeg robustness tests, private demo and measured paper. Consent, access, retention and fairness review are separate release gates.|

## Frozen comparison plan (C11.8)
A0 GenD-PE; A1 AASIST-L; A2 BA-TFD+; A3 average and train-only logistic stacking; A4 quality gate without temporal attention; A5 temporal gate; A6 add trusted source evidence; A7 temperature and abstention; A8 remove each available specialist. Use identical eligible files. Report exclusions. Never fill an unavailable channel with a made-up score.

Train/val/cal/test have distinct jobs: fit, choose, calibrate, final readout. Keep original source families, duplicate hashes and speakers intact. No test feedback to training. Reserve an external dataset and generator before fitting. If generator IDs are absent do not infer them from filenames. Report n, groups, FP, FN, FPR, FNR, AUROC, AUPRC, ECE, Brier, coverage, boundaries and temporal AP/AR. Do not report localization without real intervals.

## Established earlier baseline
36 cases: 16 images, 12 speech, 8 controlled videos. TN 15, FP 1, FN 7, TP 13. Original eight held-out videos: two matched, six edited. Four misses. RAVDESS uses noncommercial share-alike controlled edits (Livingstone and Russo 2018, doi:10.5281/zenodo.1188976). Alternate genuine speech remains human; a visual/audio mismatch is a relationship label. These pilot scores cannot establish performance on generated video.

## First regression cycle
Colab T4: 32 tests green on frozen main. Three new tests failed before the patch. The window change broke the old 3-second fixture's assumption about implicit sampling; retained its two-second case explicitly. 35 tests then passed. Release gates still apply to single-modality inputs. Constant context is masked at the scaler floor. Audio now defaults to 4.05s, but genuinely short recordings may still repeat. Retrain affected models; legacy checkpoints specify their own sampling.

## LAV-DF fusion pilot and recovery
Completed the [paired pilot](docs/lav_df_pilot.md) on 528 clips. The two frozen experts fed a trained fusion model. A separate two-epoch Drive recovery test passed. The ZIP and checkpoint hashes were verified on Drive. Keep the original model and test split fixed for comparison. Cross-dataset evaluation and warm-start training remain pending.

## Reality check and challenge preparation

Retained the LAV-DF and GenVidBench pilots on `model-v2`. The transcript and recorded LAV-DF report agree on 55 genuine correctly cleared, 17 false alarms, 21 missed fakes and 51 detected fakes. The transcript reports 84/94 correct for the separate GenVidBench head and a miss by both models on the Gemini music-video sentinel. Neither result establishes generalization to fully generated audiovisual media. Current attachments contain the transcript, proposed architecture and reality check. They contain neither the private weights nor the sentinel video.

The [challenge protocol](docs/challenge_protocol.md) specifies the files to collect, authorization and split fields, the retained hash, the known-failure sentinel and a separate untouched holdout. The new commands freeze private inventories and score existing RAM-FI checkpoints on a T4 with no threshold fitting, matched standalone comparisons and explicit unscored cases. The GenVidBench checkpoint requires its own replay path. Phase 1 is ready to ingest files. Phase 2 measurements require the private media, saved artifacts and a connected Colab T4. No new training, licence acceptance, paid compute or publication of a demo was performed.

Cloud verification passed 39 Python tests and the independent JavaScript metric checks. The challenge regressions cover frozen media verification, duplicate and identity crossover rejection, truncated clip abstention, and matched comparison counts. The previously failing three-second audio fixture now explicitly selects its intended two-second windows. The production default remains 4.05 seconds.
