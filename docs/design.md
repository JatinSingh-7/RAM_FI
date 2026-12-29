> Archived first pilot. See [current results and limitations](implementation_status.md) for the GenD and AASIST-L study.

# Design and interpretation

## Processing flow

1. The input SHA-256 is measured before and after processing. PyAV reads the first video and audio tracks. Timestamps are relative to the container origin. If presentation timestamps are absent, decoding falls back to frame rate or the cumulative sample count. Rotation and multiple tracks need external review.
2. A sampled frame is evaluated in full. The default image classifier is best suited to face-centric imagery. There is no tracking, face identity association, active speaker model or lip-sync test. The audio classifier sees mono speech windows and skips silence or segments shorter than 250 ms. It does not detect speech explicitly.
3. Each frozen expert yields fake-minus-real log odds, an input quality heuristic, within-window logit standard deviation and 32 pooled normalized hidden features. Images are scored individually. Speech produces one logit pair per window. Quality estimates use spatial resolution and luminance contrast for images, and signal level and clipping for audio. They are not empirical probabilities of reliability.
4. Per-expert projections map features into a common hidden space. Multi-head cross-expert attention supplies context to a learned gate. The gate also sees quality, estimated fake score and the absolute difference from the mean available score. Masked normalization gives missing inputs zero weight. A model with one usable expert assigns it unit weight.
5. A temporal Transformer takes window representations and sinusoidal time encodings. A learned pooling function averages local logits with normalized time weights. Empty windows are excluded. Entirely empty items cannot produce a score.
6. Training uses AdamW, whole-channel dropout, gradient clipping, class-weighted binary cross entropy, and optional local supervision at half weight. This auxiliary loss is enabled only if usable training windows have both annotated classes. The minimum validation negative log likelihood selects the weights. Temperature scaling and the maximum validation Youden index set the operating point. Small validation splits can produce highly unstable thresholds.
7. A report withholds the combined decision for missing evidence, an unseen combination of active experts, truncated coverage, or differences in recorded runtime versions. When available, the global estimate is the sigmoid of the pooled logit divided by the fitted temperature. Window logits are not individually calibrated. The model can miss short events between sampled frames.

## Extending specialists

`ram-fi extract --models panel.json ...` accepts a list of entries like the following. Use the same format for `analyze` without a checkpoint. `--modality image` and `--modality audio` select individual defaults.

```json
[{"name":"vit","kind":"image","repo":"prithivMLmods/Deep-Fake-Detector-v2-Model","revision":"3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093","fake_index":1,"labels":["Realism","Deepfake"],"license":"apache-2.0"}]
```

Only use trusted, licensed binary Transformers classifiers with matching label metadata, safetensors weights and supported output hidden states. Audio models must consume 16 kHz samples. The optional video adapter requires an image processor that accepts a frame sequence and a configured frame count no greater than the sampled frames per window. The default panel uses image and audio models. No third-party video model has been validated. Model loading disables remote model code and fails on missing or mismatched weights. Treat checkpoints and caches as trusted local research inputs.

## Evidence directory

* `index.html` is a self-contained local review page with relative image links. `report.json` includes the original digest and size, UTC report time, preprocessing choices, model revisions, quality and dispersion, per-frame or per-window log odds, missingness, and the fitted checkpoint digest if supplied. Within `experts` the first three entries are mean log odds, quality and dispersion. Hidden features are omitted from case reports.
* The preview frame maximizes the first visual classifier's log odds within a window. The optional sensitivity grid records baseline log odds minus log odds after replacing a patch with the frame's mean color. An audio spectrogram is a signal view. Neither visualization establishes forgery.
* Removing an expert and rescoring produces the signed change `full probability - reduced probability` when another expert remains. Gate weights, pooling weights and these changes describe model behavior. They do not identify a causal mechanism or an author.
* `manifest.json` inventories every evidence file except itself, including byte size and SHA-256. Retain its returned digest in independent records. Verification recomputes the complete file inventory and, optionally, the original digest. A hash cannot identify an examiner, prove lawful collection or replace a signed chain of custody.

Use a private working directory. Reports can contain identifiable faces and speech-derived information. Set retention and review procedures before using real submissions. This tool does not encrypt or automatically delete completed reports.
