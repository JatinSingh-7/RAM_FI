# MASTER CODEX IMPLEMENTATION PROMPT
## Open-World Multimodal Forensic Intelligence System for Public-Figure Media

You are acting as a principal machine-learning research engineer, multimodal forensics researcher, PyTorch architect, and production ML engineer. Your assignment is to inspect the existing workspace and implement the strongest feasible end-to-end prototype for the India AI Fest 2027 hackathon, Problem 5. This is not a generic real/fake classifier and not merely a frontend that calls unrelated pretrained APIs.

You must use the research notes, architecture requirements, implementation decisions, dataset rules, and evaluation protocol below as the technical specification. You should also inspect the linked original papers, official repositories, model cards, and dataset cards when internet access is available. Prefer official sources over third-party tutorials. Do not silently assume a repository, checkpoint, dataset, dependency, or license works: verify it.

The goal is to complete as much of the implementation as the current machine, available files, credentials, and lawful dataset access allow in this run. Do not stop after writing a plan. Inspect the workspace, create or adapt the code, run tests, run any available smoke tests and training/inference that is genuinely possible, and leave an operational project with exact commands. Do not ask me repeated questions. Make safe, documented defaults. When a dataset or credential is unavailable, implement the complete adapter/manifest path and continue with all other components. Never fake model weights, benchmark numbers, dataset access, or successful training.

---

# 1. OFFICIAL PROBLEM STATEMENT AND SUCCESS CRITERIA

**Problem 5 — Detecting Deepfakes and Synthetic Content of Public Figures**

Malicious actors can clone the facial features or voice profiles of celebrities and presenters to fabricate unauthorized product endorsements or misinforming statements. When content is flagged, moderation teams lack rapid, automated verification mechanisms to determine authenticity.

Who it affects:
- Audiences risk being misled by deceptive media.
- Public figures face brand damage and loss of trust.
- Trust-and-safety teams face operational bottlenecks when manually reviewing high volumes of reported media.

What a good solution looks like:
- An automated pipeline that identifies manipulated audio-visual media.
- Isolation of specific temporal frames or audio segments exhibiting manipulation.
- Clear explainability for each flag.
- Cross-reference against trusted reference media where applicable.
- Borderline or uncertain cases routed to human moderators with actionable evidence packages.

Evaluation criteria:
- Testing against unseen holdout datasets.
- False-negative rate (missed deepfakes).
- False-positive rate (authentic media incorrectly flagged).
- Reduction in reviewer resolution time due to system-provided analytical insights.

Therefore, optimize for **reliable forensic triage**, not just a high in-dataset accuracy score. The output must be evidence-led and reviewable. Never present a model score as proof that a person said something or that a clip is objectively true or false.

# 2. PROJECT DEFINITION

Build an **Open-World Multimodal Forensic Intelligence System** for public-figure media. The system accepts an image, video, or audio file and produces:

1. An overall calibrated manipulation-risk assessment.
2. Per-modality evidence: visual, audio, temporal, audio-visual consistency, provenance, and reference-match evidence.
3. Exact suspicious timestamps, frame ranges, and audio segments wherever the dataset/model supports localization.
4. Explainability artifacts (highlighted frames/regions, segment score timelines, audio evidence, model-specific supporting signals).
5. A trusted-reference comparison when a suitable original/reference item exists.
6. A moderator-ready evidence package, with an explicit reason for human review when the result is inconclusive.

Use the result labels:
- `LOW_MANIPULATION_EVIDENCE` — no significant manipulation evidence was detected by the available checks. Do not label content “verified authentic.”
- `SUSPICIOUS_MANIPULATION_EVIDENCE` — one or more reliable detectors identify significant manipulation evidence.
- `INCONCLUSIVE_REVIEW_REQUIRED` — evidence is weak, conflicting, missing, out-of-distribution, or media quality is inadequate.

A separate field must report `provenance_status`; it must never be collapsed into the deepfake class. Missing C2PA metadata is not evidence of fakery. A valid provenance credential is not proof that every statement depicted is true.

# 3. CORE RESEARCH POSITION AND MODEL SELECTION

Use a **hybrid architecture**: pretrained specialist models as evidence-producing experts, limited fine-tuning where justified, plus one original trainable reliability-gated fusion network. Do not train all large backbones from scratch. Do not combine models merely to increase the count. Each expert must add a distinct signal and must pass an ablation test before it is included in the final runtime path.

## 3.1 Visual expert — GenD-PE as the primary baseline

Use the official GenD implementation and investigate the official `GenD_PE_L` checkpoint first. Also benchmark `GenD_CLIP_L_14` if it can be run within resource limits. Official source: `https://github.com/yermandy/GenD`; Hugging Face model collection/checkpoints are linked from that repository.

Research basis: “Deepfake Detection that Generalizes Across Benchmarks” (WACV 2026; arXiv:2508.06248). GenD adapts a pretrained vision encoder by fine-tuning LayerNorm parameters (reported as roughly 0.03% of model parameters), L2-normalizes the feature representation, and uses metric-learning objectives including alignment and uniformity alongside classification. The paper emphasizes paired real/fake media derived from the same source video to reduce shortcut learning.

Implementation requirements:
- Treat GenD as a frame/image-level visual evidence expert, not a complete video-localization system.
- Reproduce the official preprocessing exactly. Do not invent crop sizes, normalization, resize, or class-index order.
- Preserve the original checkpoint and original implementation. Wrap it in an adapter rather than modifying vendor code destructively.
- Extract, where the implementation permits, the pre-classifier feature embedding and raw logits as well as the real/fake score. Do not use only rounded percentages.
- For a video, sample and track frames with timestamps; run the visual expert on face crops and, where useful, full-frame context. Keep crop/frame-to-original-timestamp mapping.
- Aggregate frame signals into segment-level statistics (mean, max, quantiles, temporal variance, valid-face count), without pretending that simple aggregation gives pixel-level localization.
- First run frozen-checkpoint inference. Only then attempt GenD-style LayerNorm fine-tuning on licensed training data. Do not unfreeze the entire large encoder by default.
- Record checkpoint ID, model revision/hash, preprocessing version, and class mapping in every result.

Important: a frame classifier cannot by itself locate an exact manipulated facial region. Add explainability/localization methods only if the model architecture supports them and verify that heatmaps are meaningful. Do not fabricate a heatmap from a video-level score.

## 3.2 Audio expert — AASIST-L as the resource-aware first choice

Use the official AASIST implementation: `https://github.com/clovaai/aasist` and paper “AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks” (arXiv:2110.01200).

AASIST uses a RawNet2-style waveform encoder and heterogeneous graph-attention processing of temporal and spectral representations. AASIST-L is a lightweight variant with approximately 85,306 parameters. The official repository provides pretrained AASIST and AASIST-L checkpoints and evaluates them under ASVspoof protocols.

Implementation requirements:
- Start with official AASIST-L pretrained inference because it is the lighter option. Evaluate full AASIST only if memory and latency allow.
- Follow the exact official waveform sampling, cropping, normalization, feature and checkpoint conventions. Do not assume that arbitrary 16 kHz resampling or a generic spectrogram is compatible; inspect the official config and code.
- Return raw logits, calibrated score inputs, optional penultimate embedding if accessible, audio-window timestamps, and a quality record.
- Score overlapping audio windows so partial voice-clone segments are not diluted by long authentic portions.
- Benchmark on ASVspoof 5 and suitable audio components of FakeAVCeleb / AV-Deepfake1M where access and annotations permit. ASVspoof 5 is an audio anti-spoof benchmark, not a substitute for public-figure audiovisual testing.
- Treat AASIST’s published ASVspoof EER as a result on its stated protocol, not as expected performance on this project.

## 3.3 Temporal and multimodal localization — BA-TFD+ as the leading candidate

Investigate the official LAV-DF implementation: `https://github.com/ControlNet/LAV-DF` and the paper “Glitch in the Matrix: A Large Scale Benchmark for Content Driven Audio-Visual Forgery Detection and Localization” (CVIU 2023), together with the BA-TFD / BA-TFD+ work.

Why this is important: the problem statement requires timestamps and segments, not only video-level classification. LAV-DF includes content-driven audio, visual, and audiovisual manipulations. BA-TFD+ is a temporal localization model. Its method uses a Multiscale Vision Transformer backbone and multi-objective learning that includes contrastive, frame-classification, boundary-matching, and multimodal boundary-matching losses.

Implementation requirements:
- Prefer the official pretrained BA-TFD+ checkpoint for inference and benchmark reproduction.
- Preserve its official dataset preprocessing, feature alignment, temporal units, and post-processing.
- Produce segment proposals / boundaries with original-media timestamps where supported.
- Do not claim BA-TFD+ is trained or validated on our project data unless it has actually been trained/evaluated.
- The repository documents an older dependency range (Python below 3.11, PyTorch Lightning 1.7.x) and its BA-TFD+ training instructions use FP32 and multiple GPUs. Do not force those dependencies into the main environment or attempt full BA-TFD+ training on a 6 GB laptop GPU. Use a separate environment/container or isolated inference service; otherwise implement a clean adapter and mark the expert unavailable until its environment/checkpoint is installed.
- Check the repository license before reuse or redistribution. Its repository identifies CC BY-NC 4.0; do not assume commercial-use rights.

Do not substitute FTCN for a temporal-localization model without verifying outputs. FTCN (ICCV 2021; official repo `https://github.com/yinglinzheng/FTCN`) uses fully temporal convolutions plus a Temporal Transformer to examine coherence across frames, but its official repository describes an older PyTorch environment and it is not automatically an interval-boundary localizer. Treat it as an optional research baseline only if it adds measurable value and can be isolated safely.

## 3.4 Optional visual specialists — choose by evidence, not by quantity

Evaluate one optional specialist at a time:

- **F3-Net** — “Thinking in Frequency: Face Forgery Detection by Mining Frequency-aware Clues” (arXiv:2007.09355). It uses two complementary DCT/frequency streams: frequency-aware decomposed image components and local frequency statistics. Use it as an optional frequency-domain expert, especially for compression robustness experiments. Its signal can be distorted by recompression; add codec/quality metadata and never trust this expert alone.
- **Face X-ray** — CVPR 2020, arXiv:1912.13458. It learns blending-boundary evidence from face images. It can support detection of manipulations that involve blending, but it cannot be expected to detect every fully generated video or manipulation without such a boundary.

Do not integrate both automatically. First inspect official code/checkpoint/license and dependency compatibility. Add one only if it improves held-out performance, localization/explainability, or robustness in an ablation study. If neither is maintainable, omit it and document why.

## 3.5 Reference identity models are supporting evidence only

Optional face/speaker embeddings (for example, ArcFace-family facial embeddings or ECAPA-TDNN speaker embeddings) may help compare the media subject to a curated identity reference profile. Their purpose is identity consistency or retrieval, not fake/real classification.

Critical rule: a high face/voice identity similarity does not prove authenticity. A convincing face swap or cloned voice may intentionally preserve the public figure’s identity. Keep identity-match evidence separate from manipulation evidence and clearly label it as supporting evidence only.

# 4. ORIGINAL MODEL: RELIABILITY-GATED MULTIMODAL EVIDENCE FUSION NETWORK

This is our main original trainable contribution. Implement it as a compact PyTorch model that can train on a modest GPU or CPU once expert outputs are cached. It must learn how to combine heterogeneous specialist evidence under changing quality conditions, not merely average probabilities.

## 4.1 Inputs to fusion

Create a stable, versioned per-temporal-window feature schema. For each window, include as available:

**Visual features**
- GenD raw logits and probability (never only formatted percentages).
- GenD penultimate/frame embeddings after controlled dimensionality reduction or projection.
- Frame score mean, max, median, standard deviation, upper quantiles, and score trend.
- Number of sampled frames, detected faces, valid face crops, tracking confidence, face visibility.
- Optional F3-Net score/features or Face X-ray map summary, only if actually integrated.

**Audio features**
- AASIST raw logits/probability and optional embedding.
- Window score statistics and valid audio duration.
- Audio signal quality indicators such as clipping, SNR/noise estimate, silence ratio, sample rate, channel count.

**Temporal / audiovisual features**
- BA-TFD+ proposal scores, segment start/end offsets, frame-level scores, and relevant hidden features if accessible.
- Audio-visual synchronization evidence from a validated model or reproducible method, with its own score/quality. Do not use lip movement heuristics as if they were a trained deepfake classifier.
- Cross-modal agreement/disagreement features.

**Reference and provenance features**
- Verified reference match score, alignment coverage, source-reference quality and match method.
- Face/voice identity similarity only as optional identity-support features.
- C2PA state as a categorical provenance signal: valid/verified, invalid/signature failure, absent, unsupported/unreadable, or verification error. Keep it a separate evidence channel.

**Media-quality and missingness features**
- Resolution, FPS, bitrate if available, codec, estimated compression/blur, frame-drop indicators, duration, audio bitrate/sample rate, clipping/noise, face visibility.
- One explicit validity/missingness mask per expert and modality. Missing audio must not be interpreted as fake. A failed model must not silently contribute a zero as if it were a valid low score.
- Detector checkpoint/version IDs and preprocessing version for auditability (these are metadata; do not leak dataset or label identifiers into the learned feature vector).

Normalize numerical features using statistics fit only on the training split. Persist the feature schema and scaler. Reject schema mismatches.

## 4.2 Proposed architecture

Build a compact **quality-conditioned mixture-of-experts fusion network**:

1. Per-expert projection encoders map expert embeddings/statistics into a common latent dimension (start with 128 or 256; configure it).
2. A reliability/gating MLP receives each expert representation plus its own quality and availability metadata.
3. Apply a masked softmax across only valid experts to obtain per-window expert weights. Missing/failed experts receive zero weight and are excluded from the softmax denominator.
4. Project and combine expert embeddings using the learned weights. Also retain explicit raw score and quality features so the gate cannot erase key evidence.
5. A small temporal context layer (start with a lightweight GRU or compact Transformer encoder) processes ordered windows while preserving timestamps.
6. Output heads:
   - per-window manipulation logit;
   - per-window modality-specific auxiliary logits where labels exist;
   - optional start/end boundary offsets or segment proposal refinements when adequate boundary annotations exist;
   - a video-level aggregation score;
   - an uncertainty/abstention signal based on calibrated confidence, detector disagreement, and out-of-distribution/quality checks.

Keep the architecture intentionally small. Make hidden dimensions, dropout, temporal window, stride, and model expert list configurable. Save a diagram of the implemented architecture.

Do not call this novel merely because it has an attention/gating layer. Its research contribution must be the experimentally validated quality-conditioned evidence fusion and its impact on false-positive/false-negative tradeoffs, calibration, and moderator efficiency.

## 4.3 Training targets and losses

Support labels at the level actually provided by each dataset:
- video-level real/fake;
- modality-level manipulated/not manipulated (audio / visual / audiovisual), where available;
- segment-level timestamps for manipulated intervals, where available;
- source-video ID, identity ID, generation-method ID, dataset, codec/quality transform.

Use a configurable multi-task objective, only enabling a loss when its labels exist:

`L_total = λ_video L_video + λ_segment L_segment + λ_boundary L_boundary + λ_aux L_aux + λ_reg L_reg`

Recommended starting choices:
- `L_video`: weighted BCEWithLogits or focal loss for class imbalance.
- `L_segment`: weighted BCE/focal loss over temporal windows with segment labels.
- `L_boundary`: smooth-L1 or a temporal boundary/IoU loss if true boundary annotations are available.
- `L_aux`: auxiliary audio/visual heads where modality labels exist.
- `L_reg`: modest regularization/dropout and optional gate regularization; do not invent a theoretically unjustified loss.

Calibration should primarily be handled post-training on a distinct validation/calibration split (e.g. temperature scaling or another validated calibration method), and evaluated with Brier score and Expected Calibration Error. Do not claim an arbitrary sigmoid value is calibrated confidence.

## 4.4 Leakage-safe fusion training

This is a critical requirement. A fusion model trained on base-detector outputs can overfit or leak if those outputs are generated by detectors trained on the same examples.

Implement one of these safe approaches:
- Use out-of-fold predictions for the fusion-training rows, with all folds split by source video and identity as appropriate; or
- Use pretrained expert checkpoints whose training overlap is known and explicitly documented, then test on strictly separate held-out datasets/generators, while disclosing any potential training overlap.

Do not train the fusion model on in-sample predictions from fine-tuned experts and then report optimistic test results. Keep all source videos, derivatives, identities and near-duplicates within one split wherever practical. Record provenance and split assignment in manifests.

## 4.5 What the gate must learn

Examples of the intended behaviour (not hard-coded rules):
- If audio is absent or corrupt, mask the audio expert and rely on valid evidence from other experts.
- If the video is heavily compressed, learn when frequency evidence becomes less reliable.
- If the face is too small/occluded, lower reliance on face-crop evidence.
- If a localizer has weak boundary confidence, do not manufacture precise timestamps.
- If experts disagree strongly or the sample is out-of-distribution, prefer `INCONCLUSIVE_REVIEW_REQUIRED` rather than a forced binary verdict.

The gate must learn from training data; hand-written rules may be used only for hard validity checks and explicit fallback/abstention conditions. Log per-expert gate weights for every segment so a reviewer can inspect why the model relied on particular evidence.

# 5. END-TO-END INFERENCE PIPELINE

Implement a deterministic, timestamp-preserving pipeline:

1. **Secure intake**
   - Accept supported formats: common image, video and audio formats.
   - Validate file type using content/decoder checks, file size, duration and supported codecs.
   - Compute SHA-256; never modify the uploaded original.
   - Store original file metadata and a processing-job ID.

2. **Provenance inspection**
   - Attempt C2PA Content Credentials validation using a maintained official/compatible validator or SDK after inspecting current documentation.
   - Record manifest presence, signature/validation status, signer/trust status and assertions if available.
   - Distinguish missing metadata from invalid signatures and verifier errors.
   - Do not infer authenticity from missing or present metadata alone.

3. **Media decode and synchronization**
   - Use FFmpeg/ffprobe (or a well-supported Python wrapper) to extract streams.
   - Preserve original presentation timestamps and map every derived frame/audio sample back to original-media time.
   - Handle variable frame rate, rotation, multiple audio tracks, missing audio, and decode failures explicitly.

4. **Temporal segmentation**
   - Start with configurable sliding windows (e.g. 2-second window, 1-second stride) and configurable frame sampling (resource-aware default around 2–4 FPS; benchmark and tune rather than treating this as universal).
   - Use overlap so brief manipulated segments are not lost at window boundaries.
   - Align audio and video windows using timestamps, not array index assumptions.
   - Preserve a mapping from window index to `[start_seconds, end_seconds]` in the original clip.

5. **Visual preprocessing**
   - Detect and track faces; save face boxes, confidence, track IDs and timestamps.
   - Use the official GenD preprocessing for model input. Retain full-frame context where appropriate.
   - Handle multiple faces. Do not silently choose the wrong person; expose track IDs and let the user/moderator select the target person if necessary.
   - Avoid identity assertions based only on a detector's face crop.

6. **Audio preprocessing**
   - Decode the selected track, preserve timestamps and channel metadata.
   - Apply exactly the sample-rate/cropping/normalization expected by AASIST's official configuration.
   - Compute quality statistics and split audio into timestamped windows.

7. **Specialist inference**
   - Run visual, audio, localization and optional specialist adapters.
   - Use batch size 1–small batches and cache repeated results for the 6 GB GPU environment.
   - Ensure model failures are isolated: if one expert fails, the rest of the pipeline continues and records the missing expert.
   - Store raw logits, embeddings/features, timestamps, checkpoint versions, execution times and error states.

8. **Reference intelligence**
   - Support a curated reference library with source URL, source organization, capture/publication date if known, public-figure identity label, license/permission, verification status, SHA-256, and operator who approved it.
   - Compare uploaded media to reference media using suitable visual/perceptual fingerprints, frame embeddings, audio fingerprints and sequence alignment. Use dynamic time warping/cross-correlation or another justified alignment method if needed.
   - Report match coverage and aligned regions. If a reference clip is found, highlight changed/inserted/replaced intervals.
   - Keep face and voice identity similarity separate from source-content matching.
   - Never scrape or claim a media source is trusted just because it appears online. A reference must have an auditable trusted-source record.

9. **Fusion and calibration**
   - Build per-window feature records, apply the persisted training scaler/schema, run the fusion network, then calibrate using the saved calibration object.
   - Produce segment probabilities and separate modality evidence.
   - Merge adjacent suspicious windows using documented smoothing/hysteresis and minimum-duration settings; retain original unmerged scores for audit.
   - Generate video-level assessment using a documented aggregation rule. Do not use a raw max that creates false alarms without validation.

10. **Decision and human review**
   - Select decision thresholds using validation data and explicit operational targets. Report the resulting FPR and FNR at the chosen threshold.
   - Route low-quality, conflicting, out-of-distribution, missing-evidence and threshold-borderline cases to human review.
   - Do not automatically accuse, remove, or label a public figure's content as fake solely from model output.

11. **Evidence package**
   - Generate JSON plus a human-readable HTML/PDF-ready report.
   - Include original SHA-256, file metadata, model and checkpoint versions, provenance status, reference sources, overall calibrated score, per-expert scores/weights, segment timestamps, frame thumbnails, annotated regions only where explainability is valid, audio segment references/spectrograms, media quality warnings, and reason for human escalation.
   - Every statement in the explanation must map to a recorded model output or metadata item. No invented causes such as “lip mismatch” unless a measured lip-sync method actually produced that finding.
   - Preserve evidence chain and operator/reviewer actions in an audit log.

# 6. DATASETS, TRAINING DATA, AND EVALUATION DATA

Build a manifest-based data system. Do not assume all datasets can be directly downloaded, redistributed, combined, or used commercially. Read and preserve every dataset's terms, license and access conditions before processing.

Recommended data roles:

**Visual training / validation candidates**
- FaceForensics++ — established face-manipulation benchmark; check its access and usage conditions.
- Celeb-DF v2 — realistic celebrity face deepfakes; access is gated by request/terms.
- DF40 — NeurIPS 2024 benchmark covering 40 manipulation methods (face swapping, reenactment, entire-face synthesis and editing); use the official project resources and verify exact permitted subsets and terms.

**Audio training / evaluation candidates**
- ASVspoof 5 — crowdsourced speech from around 2,000 speakers, 32 attack algorithms and diverse acoustic/encoding conditions; follow its official protocols and license.
- FakeAVCeleb — audiovisual dataset with real/fake audio-video combinations; access requires a request and terms agreement.

**Audiovisual temporal training candidates**
- LAV-DF — localized audio, visual and audiovisual manipulations with temporal labels; check terms. Its official repository is CC BY-NC 4.0, so do not assume commercial rights.
- AV-Deepfake1M / AV-Deepfake1M++ — large-scale audio, visual and audiovisual manipulation/localization research resources; inspect current official access and terms.

**Synthetic-video robustness / holdout candidates**
- SynthForensics — multi-generator human-centric synthetic video benchmark; the 2026 paper describes 6,815 videos from five open-source text-to-video generators and raw/lossless/light/heavy compression variants. Verify the current official release, annotations and terms.
- DF26 — controlled-access, evaluation-only benchmark for AI-generated talking-head videos. Treat it as a strict final holdout only. Do not train, fine-tune, adapt thresholds, choose architecture, or otherwise use it for development; respect its current dataset card/license and access conditions.

Create a dataset availability matrix that records: source URL, date checked, access status, license/terms, allowed use, modalities, sample counts only when verified, labels/annotation fields, split protocol, and whether allowed for training, validation, or final test. If a download is gated or requires acceptance, do not bypass it. Create exact setup instructions and continue with accessible datasets.

## 6.1 Manifest schema

At minimum, support these fields (nullable where absent):
- `sample_id`, `dataset`, `media_path`, `audio_path`, `video_path`, `sha256`;
- `label_video`, `label_visual`, `label_audio`, `label_av`;
- `manipulation_type`, `generator_id`, `source_video_id`, `identity_id`, `speaker_id`;
- `segment_start_sec`, `segment_end_sec`, frame-level or segment-level annotations where available;
- `fps`, `width`, `height`, `codec`, `bitrate`, `duration_sec`, `sample_rate`;
- `compression_level`, `post_processing`, `official_split`, `project_split`, `license_reference`.

Do not infer unavailable labels. Unknown labels must remain unknown, not be filled with “real.”

## 6.2 Data splitting and leakage prevention

- Respect official dataset splits when appropriate.
- Group source videos and all their derivatives in one partition.
- Group identities/speakers across splits where the dataset/protocol allows it.
- Hold out at least one generator/manipulation family for unseen-generator testing.
- Add cross-dataset tests: train on a lawful subset of one or more datasets and test on a separate dataset with no source overlap.
- Keep the final evaluation set locked until architecture, preprocessing, and thresholds are frozen.
- Never tune on DF26 if using it as the final holdout.
- Save exact split manifests and random seeds.

## 6.3 Robustness transforms

Create a training augmentation/evaluation suite for realistic platform transformations: H.264/H.265 or available codec recompression, multiple bitrate levels, resolution reduction/upscaling, frame-rate conversion, cropping, blur, noise, audio resampling, AAC/MP3 re-encoding, gain changes, background noise and channel conversion. Apply transformations in a label-preserving, documented way. Evaluate raw and transformed variants separately. Do not leak transformation labels into the model as shortcuts unless they are intended quality metadata.

# 7. INDUSTRY / TRUST-AND-SAFETY REQUIREMENTS

Design the system as a moderation-support tool, not an autonomous truth arbiter.

Required operational qualities:
- **Low and measurable FPR/FNR:** both must be reported; tune thresholds against operational tradeoffs rather than maximizing accuracy alone.
- **Calibrated uncertainty:** an output probability is not automatically calibrated. Fit and test calibration on held-out validation data.
- **Human-in-the-loop:** explicit review queue for borderline/conflicting/low-quality cases, with actionable evidence.
- **Traceability:** SHA-256, immutable original, model/checkpoint versions, processing logs, reference-source provenance, timestamps and reproducible settings.
- **Privacy and access control:** store only what is needed, protect uploads and references, prevent public exposure of media, support deletion/retention configuration, and log access. Do not put private media in public repositories or external APIs without explicit authorization.
- **Robustness:** test social-media-style compression and low-quality recordings.
- **Throughput/latency:** measure seconds per media minute, GPU/CPU usage, peak VRAM/RAM and queue throughput. Do not claim “real-time” unless measured.
- **Model drift:** store versioned model metrics and provide a mechanism for re-evaluation when new generators or codecs appear.
- **Auditability:** show why a case was flagged and which signals were unavailable or contradictory.
- **No unsupported claims:** no “100% accurate,” “detects every deepfake,” or “state of the art” claims without valid peer-comparable evidence.

Reviewer-time evaluation:
- Create a reproducible small reviewer-study protocol or simulated task protocol.
- Compare manual review time with time using the evidence package.
- Record task completion time, decision agreement, reviewer confidence and error rate.
- Clearly label simulated results as simulated; do not present estimates as real user-study findings.

# 8. EVALUATION AND ABLATION PLAN

Implement a single, reproducible evaluation CLI and machine-readable result files.

Classification metrics:
- FPR and FNR at explicitly stated thresholds.
- AUROC and AUPRC.
- Precision, recall, F1 and confusion matrix.
- EER where appropriate for audio anti-spoofing.
- Brier score and ECE for calibration.
- Per-dataset, per-generator, per-modality, and per-compression results.

Localization metrics:
- Temporal Average Precision at multiple temporal IoU thresholds (e.g. 0.5, 0.75, 0.95 where compatible with benchmark conventions).
- Average Recall at proposal limits where benchmark defines it.
- Temporal IoU / boundary error.
- Report the benchmark's official evaluation script when available; do not compare non-identical protocols.

Operational metrics:
- Processing latency and seconds per media minute.
- Peak VRAM/RAM, CPU/GPU utilization.
- Number of clips/hour at measured batch/worker settings.
- Reviewer-time reduction using the controlled protocol.

Mandatory comparisons / ablations:
1. GenD-PE alone.
2. AASIST-L alone.
3. BA-TFD+ alone (where its checkpoint and data allow evaluation).
4. Optional F3-Net or Face X-ray alone if integrated.
5. Simple calibrated score fusion baseline (logistic regression or a transparent MLP).
6. Proposed reliability-gated fusion network.
7. Proposed fusion without quality features.
8. Proposed fusion without reference features.
9. Proposed fusion without audiovisual/localization features.
10. Proposed fusion with one modality absent or degraded.

The main claim is accepted only if the proposed fusion model improves a clearly defined metric (or a documented operating-point tradeoff) on held-out data without unacceptable regressions elsewhere. Report confidence intervals or bootstrap intervals where feasible. Include negative results. Do not cherry-pick one dataset.

# 9. EXPLAINABILITY AND EVIDENCE RULES

- For GenD/vision Transformers, use a method compatible with the architecture (e.g. validated attention rollout or attribution method) only after confirming that it is implemented correctly. Otherwise show frame-level evidence and model scores without a pixel heatmap.
- For F3-Net, if used, expose its frequency-stream evidence or interpretable diagnostic plots only if the code supports them.
- For Face X-ray, show predicted boundary map only if its output is genuinely generated by the trained model.
- For audio, show timestamped audio windows and optional spectrogram/feature visualizations; do not claim that a spectrogram alone proves cloning.
- For BA-TFD+, show its actual segment proposals/boundary confidence.
- Keep detector disagreement and media-quality warnings visible.
- Generate short explanatory text from structured evidence fields. If using an LLM to phrase the report, the LLM must not make detection decisions, add unobserved evidence, or invent causal explanations. It may only summarize validated evidence already present in JSON.

# 10. HARDWARE, ENVIRONMENT, AND DEPENDENCY STRATEGY

Known development machine:
- Windows 11.
- NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB VRAM.
- Python 3.11 has been used in the development environment.

Resource strategy:
- Do not attempt to train large vision foundation models from scratch on this laptop.
- Start with pretrained inference, frozen feature extraction, caching and small-batch fine-tuning of selected parameters only.
- Train the compact fusion model on cached features; this should be feasible with substantially less VRAM.
- Use batch size 1–2 for large visual inference as a safe starting point; use configurable micro-batches, gradient accumulation and mixed precision only where numerically stable.
- Use CPU fallback for tests and minimal demonstrations.
- Provide optional cloud-GPU configuration for heavy fine-tuning or BA-TFD+ training.

Dependency isolation is mandatory. The official GenD repository currently documents a Python 3.12 / recent PyTorch and Transformers environment; the LAV-DF/BA-TFD+ repo documents Python below 3.11 and older Lightning; the FTCN repository references an older PyTorch environment. Do not try to install mutually incompatible research environments into one global Python installation.

Create separate, documented environments or isolated subprocess/container adapters for incompatible expert repositories. The main application must communicate with adapters through stable JSON/NPZ/Parquet feature contracts. Do not let an old detector dependency break the main application. Inspect current official requirements before selecting exact pins.

# 11. SOFTWARE ENGINEERING AND PROJECT STRUCTURE

First inspect the current repository. Preserve existing working code, naming, UI and configuration. Do not delete or rewrite an existing project without need. If the workspace is empty, use a clean structure similar to:

```text
project/
  README.md
  pyproject.toml or requirements files per environment
  .env.example
  .gitignore
  configs/
    system.yaml
    models.yaml
    datasets.yaml
    thresholds.yaml
  docs/
    architecture.md
    research_notes.md
    dataset_licenses.md
    evaluation_protocol.md
    model_card.md
  data/
    manifests/
    processed/                 # ignored by git
  artifacts/
    checkpoints/               # ignored by git
    features/                  # ignored by git
    reports/
  src/
    ingest/
    provenance/
    preprocessing/
    datasets/
    detectors/
      visual/gend_adapter.py
      visual/f3net_adapter.py   # optional
      audio/aasist_adapter.py
      temporal/batfd_adapter.py
      temporal/ftcn_adapter.py # optional
    reference/
    features/
    fusion/
    training/
    calibration/
    evaluation/
    explainability/
    reporting/
    api/
    cli/
  scripts/
    inspect_environment.py
    prepare_datasets.py
    extract_features.py
    train_fusion.py
    calibrate.py
    evaluate.py
    run_inference.py
  tests/
    unit/
    integration/
    smoke/
```

Use type hints, structured logging, clear exceptions, configuration files, deterministic seeds, and unit tests. Keep third-party source code vendored only if its license permits; otherwise install/reference it as a separate dependency or adapter. Pin working versions per environment. Do not commit datasets, private media, large model weights, `.env`, access tokens or user credentials.

Provide:
- CLI for one-file analysis, batch analysis, dataset preparation, feature extraction, training, calibration and evaluation.
- FastAPI endpoints only if practical and consistent with existing workspace.
- A stable JSON result schema.
- Optional reviewer dashboard integration only after the inference API works; preserve existing frontend if present.

# 12. REQUIRED EXECUTION BEHAVIOUR FOR THIS CODEX RUN

Do not stop after planning. Execute the following end-to-end workflow in this task:

**A. Inspect**
- Inspect repository tree, README, existing code, current Python environments, GPU/CUDA availability, disk space and installed FFmpeg.
- Identify what already exists and preserve it.
- Record environment findings in `docs/environment_report.md`.

**B. Research and compatibility verification**
- Verify official model repositories, checkpoint availability, preprocessing, licenses and current dependency requirements using the references below and any newer official documentation.
- Create `docs/research_notes.md` summarizing architecture, inputs/outputs, strengths, limitations, checkpoints, dependency isolation, and why each model is included or excluded.
- Create `docs/dataset_licenses.md` with access/licensing status and permitted use. Do not download gated data unless terms have been accepted and credentials are available.

**C. Build the full architecture**
- Implement data manifests, decoders, timestamped windows, expert adapters, per-window feature contract, quality/missingness records, reference interface, fusion architecture, calibration, decision policy, explainability evidence and report generation.
- Implement optional experts behind feature flags; the system must run when some experts/checkpoints are unavailable.
- Include a deterministic sample input or synthetic *feature-level* fixture for software smoke tests. Clearly label this fixture as synthetic test data; never use it to claim model accuracy.

**D. Run tests and real inference wherever possible**
- Run unit tests and integration/smoke tests.
- If official checkpoints are already available or can be lawfully downloaded, run real inference and save the actual outputs.
- If a dataset is available, prepare a small reproducible subset and run a real baseline. Do not download multi-hundred-GB corpora automatically without checking disk space and terms.
- If no real dataset is available, do not fabricate training. Complete the pipeline and clearly report that model training is blocked by missing licensed data/checkpoints, with exact setup commands.

**E. Train the fusion network if valid expert feature data exists**
- Only train if feature rows have correct source-level splits and valid labels.
- Save model checkpoint, scaler, feature-schema version, calibration object, configuration and training logs.
- Compare against simple baseline fusion on the same split.
- If no valid data exists, implement the training pipeline and tests but do not save a fake “trained” model. State exactly what is required to perform real training.

**F. Finalize**
- Run the complete CLI on a sample.
- Produce actual sample evidence JSON/report, clearly marking whether it came from real model weights or a synthetic smoke fixture.
- Update README with installation and copy-paste commands for Windows PowerShell, separate expert environments, dataset placement, feature extraction, training, calibration, evaluation and inference.
- Produce `docs/implementation_status.md` listing complete, partial, unavailable, blockers, exact next commands, and measured results only.
- Do not leave broken imports or nonfunctional placeholder functions. If a heavyweight expert cannot be integrated, implement a typed adapter interface with explicit `UNAVAILABLE` status and a working fallback path; do not return made-up scores.

# 13. REQUIRED JSON OUTPUT CONTRACT

Implement a documented output schema similar to:

```json
{
  "case_id": "generated-id",
  "file": {
    "sha256": "...",
    "filename": "...",
    "duration_seconds": 0.0,
    "video_stream": true,
    "audio_stream": true
  },
  "assessment": {
    "label": "INCONCLUSIVE_REVIEW_REQUIRED",
    "calibrated_manipulation_risk": null,
    "threshold_profile": "...",
    "human_review_required": true,
    "limitations": []
  },
  "provenance": {
    "status": "ABSENT_OR_UNAVAILABLE",
    "validator": null,
    "details": []
  },
  "experts": {
    "visual": {"status": "...", "checkpoint": "...", "segments": []},
    "audio": {"status": "...", "checkpoint": "...", "segments": []},
    "temporal_av": {"status": "...", "checkpoint": "...", "segments": []},
    "reference": {"status": "...", "matches": []}
  },
  "timeline": [
    {
      "start_seconds": 0.0,
      "end_seconds": 1.0,
      "label": "...",
      "risk_score": null,
      "expert_weights": {},
      "evidence_ids": [],
      "quality_warnings": []
    }
  ],
  "evidence": [],
  "audit": {"pipeline_version": "...", "created_at": "...", "model_versions": {}}
}
```

Use `null` when a score is unavailable; never replace missing scores with zero. The schema can be expanded, but maintain backwards compatibility through explicit schema versions.

# 14. RESEARCH AND IMPLEMENTATION REFERENCES

Use these as primary references. Inspect the latest official repository documentation and dataset cards before implementation.

1. **GenD — Deepfake Detection that Generalizes Across Benchmarks (WACV 2026)**
   - Paper: https://arxiv.org/abs/2508.06248
   - Official implementation: https://github.com/yermandy/GenD
   - Official pretrained models: https://huggingface.co/collections/yermandy/gend
   - Key implementation lesson: parameter-efficient LayerNorm adaptation, normalized features, metric learning, paired same-source real/fake training, cross-dataset evaluation.

2. **AASIST — Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks**
   - Paper: https://arxiv.org/abs/2110.01200
   - Official implementation and checkpoints: https://github.com/clovaai/aasist
   - Key implementation lesson: raw-waveform encoder, heterogeneous spectral/temporal graph attention, official AASIST and AASIST-L checkpoints.

3. **BA-TFD / BA-TFD+ and LAV-DF — audiovisual temporal forgery localization**
   - Paper: https://www.sciencedirect.com/science/article/pii/S1077314223001984
   - Official implementation/data instructions: https://github.com/ControlNet/LAV-DF
   - Key implementation lesson: boundary-aware multimodal temporal localization; preserve official annotations and evaluation; check CC BY-NC 4.0 license and older dependency constraints.

4. **AV-Deepfake1M — Large-Scale LLM-Driven Audio-Visual Deepfake Dataset**
   - Paper: https://arxiv.org/abs/2311.15308
   - Official repo: https://github.com/ControlNet/AV-Deepfake1M
   - Key lesson: small content-driven manipulated segments across audio, visual and audiovisual modalities require temporal localization, not only whole-video labels.

5. **DF40 — Toward Next-Generation Deepfake Detection (NeurIPS 2024)**
   - Paper/proceedings: https://proceedings.neurips.cc/paper_files/paper/2024/hash/34239f60eca7ce9bee5280aaf81362d8-Abstract-Datasets_and_Benchmarks_Track.html
   - Official repo: https://github.com/YZY-stack/DF40
   - Key lesson: evaluate across diverse manipulation families, including face swap, reenactment, whole-face synthesis and editing.

6. **ASVspoof 5**
   - 2026 journal paper: https://www.sciencedirect.com/science/article/pii/S0885230825000506
   - Challenge site: https://www.asvspoof.org/
   - Key lesson: speaker-disjoint protocols, many attack algorithms, varied recording conditions and post-processing; respect its official partitions.

7. **FakeAVCeleb — multimodal audio/video deepfake dataset**
   - Paper: https://arxiv.org/abs/2108.05080
   - Official repo/access: https://github.com/DASH-Lab/FakeAVCeleb
   - Key lesson: includes real/fake audio-video combinations; access request and terms are required.

8. **FaceForensics++**
   - Paper: https://openaccess.thecvf.com/content_ICCV_2019/html/Rossler_FaceForensics_Learning_to_Detect_Manipulated_Facial_Images_ICCV_2019_paper.html
   - Dataset/project: https://github.com/ondyari/FaceForensics

9. **Celeb-DF**
   - Paper: https://openaccess.thecvf.com/content_CVPR_2020/html/Li_Celeb-DF_A_Large-Scale_Challenging_Dataset_for_DeepFake_Forensics_CVPR_2020_paper.html
   - Official access/repo: https://github.com/yuezunli/celeb-deepfakeforensics

10. **SynthForensics — Multi-Generator Benchmark for Synthetic Video Deepfakes (2026)**
    - Paper: https://arxiv.org/abs/2602.04939
    - Key lesson: test full synthetic human videos from multiple generators and include compression conditions; verify current release and terms before use.

11. **DF26 — AI-generated public-speaking/talking-head benchmark**
    - Paper: https://arxiv.org/abs/2609.07369
    - Dataset card: https://huggingface.co/datasets/DF26/DF26
    - Critical rule: it is evaluation-only and controlled-access. Do not train, fine-tune, or tune model decisions on it.

12. **DeepfakeBench — standardized deepfake detection benchmarking (NeurIPS 2023)**
    - Paper: https://arxiv.org/abs/2307.01426
    - Official repo: https://github.com/SCLBD/DeepfakeBench
    - Key lesson: consistent preprocessing, dataset management, protocols and metrics are necessary for fair model comparison.

13. **F3-Net — frequency-aware face forgery detection**
    - Paper: https://arxiv.org/abs/2007.09355
    - Key lesson: DCT-based frequency-decomposed components and local frequency statistics provide a complementary signal; test compression sensitivity.

14. **Face X-ray — More General Face Forgery Detection (CVPR 2020)**
    - Paper: https://arxiv.org/abs/1912.13458
    - Key lesson: learns blending-boundary evidence; useful only where blending assumptions apply.

15. **FTCN — Exploring Temporal Coherence for More General Video Face Forgery Detection (ICCV 2021)**
    - Paper: https://arxiv.org/abs/2108.06693
    - Official repo: https://github.com/yinglinzheng/FTCN
    - Key lesson: fully temporal convolutions plus temporal Transformer; optional temporal baseline, not a replacement for verified segment localization.

16. **C2PA Content Credentials**
    - FAQ/specification entry: https://c2pa.org/faqs/
    - Technical specification: https://spec.c2pa.org/
    - Key lesson: cryptographically signed provenance/history can support verification; missing credentials do not mean fake and valid credentials do not establish factual truth.

# 15. FINAL RULES

- Prioritize a working, testable and reproducible vertical slice over an impressive but nonfunctional architecture diagram.
- Use real official checkpoints where legally and technically possible.
- Preserve each expert's original preprocessing and class mapping.
- Keep incompatible model dependencies isolated.
- Make the custom fusion network trainable and evaluable, not merely a hard-coded weighted average.
- Build timestamp-level evidence and human escalation into the design from the beginning.
- Do not use final holdout datasets for training or threshold tuning.
- Do not fabricate data, results, confidence, explanations, references or provenance.
- Do not claim superiority until same-protocol benchmark results support it.
- At the end, give me: (1) what you implemented, (2) exact commands to run it, (3) real test/inference/training results, (4) what is blocked and why, (5) the next exact command(s) I should run. Be direct and technically honest.
