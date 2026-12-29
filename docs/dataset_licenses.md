# Dataset register

Access review on 29 December 2026. Only the first two rows were processed. The counts are files actually used. No granted access, verified ownership or commercial permission is implied by a published license tag.

| Source | Access and terms | Modalities and labels | Split and role |
|---|---|---|---|
| [DeepGuard, Sowaiba01](https://huggingface.co/datasets/Sowaiba01/Deepfake/tree/d8b189507fc026b3e0c794a06c318cb13d0c8743) | Public, publisher declares MIT | 88 face images, original and inswapper_128 pairs with source and target file IDs | Disjoint reported IDs, 24/6/6/8 pairs for train/validation/calibration/test |
| [Deepfake Audio Detection v4, Gary Stafford](https://huggingface.co/datasets/garystafford/deepfake-audio-detection/tree/fcf5344bb7f82b54b6b932291326d29750ef1e82) | Public, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), real clips sourced from YouTube | 55 speech files, real or synthesized, generator/source prefix | Grouped by recording prefix. po synthetic sources for development, hg reserved for testing |
| [FaceForensics++](https://github.com/ondyari/FaceForensics#access) | Request form and specific terms | Visual face manipulation | Official grouped train/validation/test if licensed |
| [Celeb-DF](https://github.com/yuezunli/celeb-deepfakeforensics) | Request form | Face forgery | External test if approved |
| [DF40](https://github.com/YZY-stack/DF40) | CC BY-NC 4.0, check base corpus rights per component | Visual family and method | Noncommercial development and held-out methods |
| [ASVspoof 5](https://www.asvspoof.org/database) | No local licensed release, check distribution agreement | Speech, spoof and attack | Use speaker-disjoint official protocol and scoring tools only |
| [FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb) | Request form required | Separate visual/audio manipulation labels | Matched AV research after approval |
| [LAV-DF](https://github.com/ControlNet/LAV-DF/blob/master/TERMS_AND_CONDITIONS.md) | Affirmative terms and VoxCeleb2 obligations, noncommercial research/education | Audiovisual intervals | Official train/dev/test after agreement |
| [AV-Deepfake1M](https://github.com/ControlNet/AV-Deepfake1M#license) | Signed EULA required | Local audiovisual manipulations | Official splits only after authorization |
| [SynthForensics](https://arxiv.org/abs/2602.04939) | Dossier describes noncommercial v2 and no redistribution. Verify current release terms before use. Full collection exceeds local storage | Synthetic videos and compression variants | External robustness evaluation only in this plan |
| [DF26](https://huggingface.co/datasets/DF26/DF26) | Gated, subset-specific license | Public-speaking visual clips | Locked external evaluation only, prohibited in development |

The study samples real files under their published dataset terms. It resamples speech, aligns crops and computes features. No raw media is distributed. Verify underlying rights, original-source permissions and individual consent before any wider use. The preparation script keeps a local copy of each pinned dataset card. Speaker IDs are unavailable. Filename groups cannot rule out repeated speakers, text or near-duplicates. File IDs in face metadata are not independently verified biometric identities. Original expert training overlap is unknown. Keep the study exploratory.

To use other data, first obtain permission from the linked source and retain the terms. Keep private media under an ignored data directory. Convert the authorized protocol to the manifest in the README, preserving official assignments and grouping related material. Use a synchronized media_path if tracks are separate. Include DF26 only when preprocessing, checkpoint and thresholds are frozen and final scoring is authorized. The loader rejects development use, but cannot recognize a dataset given a false name.
