# Research notes and model card

Sources checked 29 December 2026. The [technical specification](../Codex_Master_Prompt_Deepfake_Forensic_System.md), [dossier](../RAM_FI_Comprehensive_Project_Report.pdf) and [proposal](../RAM_FI_Proposed_Research_Paper.pdf) describe a moderator aid. They do not report measured project results. The implementation is exploratory. It cannot determine intent, consent, identity, endorsement or truth.

## Frame evidence

[GenD](https://github.com/yermandy/GenD/tree/387a42266dd385fbe8f7626c5d3aa03eea3bfaab) and the [PE checkpoint](https://huggingface.co/yermandy/GenD_PE_L/tree/4fd5a38cf071af2640d314110826ed5cd25cab88) declare MIT. [Paper](https://arxiv.org/abs/2508.06248). The loader verifies every local implementation and weight file against SHA-256. It constructs the official PE architecture without a redundant timm base-weight download, then strictly loads the complete safetensors state. It uses the official feature extractor's 224-pixel evaluation transform, normalized linear probe, and class 1 for manipulation. This path was tested on the CPU package versions in [the environment report](environment_report.md), differing from upstream's PyTorch 2.8 training setup.

Upstream's demo uses RetinaFace. Here [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) supplies five landmarks, followed by GenD's scale-1.3 alignment geometry. This detector substitution can affect scores. Boxes use the sampled, rotation-corrected frame's pixel coordinates. A short-lived greedy IoU tracker can swap tracks. It does not recognize people. Every valid crop contributes to its window. When no crop exists, a full-frame context probe is explicitly identified and assigned low quality. Track confidence is distinct from detector confidence. The alternative GenD-CLIP path and LayerNorm adaptation were deferred pending a larger authorized paired training set, relevant holdouts and compute. There are no pixel-level GenD localization claims.

## Acoustic evidence

[Official AASIST](https://github.com/clovaai/aasist/tree/a04c9863f63d44471dde8a6abcb3b082b07cd1d1) supplies MIT code, AASIST-L configuration and weights. [Paper](https://arxiv.org/abs/2110.01200). Index 0 denotes spoof. The application resamples selected audio to mono 16 kHz with presentation times. The official evaluation pad function truncates or repeats to 64,600 samples without amplitude normalization. For longer windows the application uses additional overlapping tail-aligned crops. Repetition is marked. Short or silent inputs are withheld. The signal-to-noise proxy compares energy percentiles and is not speech activity detection. The original ASVspoof 2019 LA evaluation is not reproduced by the two-second sliding-window experiment. Full AASIST is excluded pending an ablation.

Both frozen specialist adapters retain logit pairs, quality, dispersion, a 32-bin normalized pooled hidden descriptor, probability mean, max, median, standard deviation, 90th percentile and last-minus-first trend. Dispersion across face observations can reflect different people. Configs, revisions, execution times, validity and preprocessing are recorded. No known reuse of these exact pilot files in pretrained specialist training was established. Absence of overlap cannot be guaranteed. Only frozen experts are used in this study. Future adapted detectors require grouped out-of-fold features.

## Temporal localization

[BA-TFD+ / LAV-DF](https://github.com/ControlNet/LAV-DF/tree/f385299f52c988d064f70ce6969adf755c7719f2) is a separate noncommercial stack. [Paper](https://arxiv.org/abs/2305.01979). The official training example uses two GPUs and FP32. Its Python below 3.11 and Lightning 1.7 dependencies are deliberately outside the main environment. There was no licensed LAV-DF checkout in this workspace. No live BA-TFD+ inference, lip-sync or temporal benchmark result is claimed.

When authorized, use the upstream [checkpoint and evaluation instructions](https://github.com/ControlNet/LAV-DF#evaluation) with the above commit, Python 3.10 and a dedicated environment. Run from that checkout with the official configuration and authorized LAV-DF root. Use the post-processed fusion JSON from post_process.py, **not** the dense CSV files. Then return to the project environment.

```powershell
python tools/import_batfd.py D:/LAVDF D:/LAV-DF/output/results/batfd_plus_default.json D:/ckpt/batfd_plus_default.ckpt artifacts/proposals
ram-fi analyze D:/LAVDF/test/example.mp4 outputs/temporal --proposals artifacts/proposals
```

The bridge verifies native 25 fps PTS, length up to 512 frames, media digest and bounds. Input is the upstream mapping of relative files to [score, begin frame, end frame] triples after soft NMS. The adapter converts frame offsets to seconds and passes the best overlapping proposal into context. It will not transfer boundaries from a different source. Local AP, capped recall and matched-boundary errors are diagnostics. Use the official script for paper comparisons.

## Supporting channels and exclusions

The [C2PA SDK](https://github.com/contentauth/c2pa-python) reads embedded manifests with remote fetching disabled. The active manifest's validation details and assertion names remain independent of model decisions. Validated content history cannot establish factual truth. Source alignment compares frame DCT sign hashes and two-part spectral fingerprints at a fixed lag. It is a candidate retrieval heuristic, vulnerable to speed changes and repetition. A missing match has no negative meaning.

FTCN, Face X-ray and F3-Net remain outside the runtime. There is no held-out evidence they add value here, and temporal classification alone does not supply boundaries. Identity recognition is intentionally absent. No external media API, automated sanctions or generated narratives are used.
