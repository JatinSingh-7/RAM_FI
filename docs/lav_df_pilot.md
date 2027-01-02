# LAV-DF audiovisual pilot

The fusion network trained on cached GenD-PE and AASIST-L features. Both experts were frozen. This is a research checkpoint for clip-level detection.

## Held-out results

| Split | Genuine | Manipulated | Total |
|---|---:|---:|---:|
| Train | 144 | 144 | 288 |
| Validation | 48 | 48 | 96 |
| Test | 72 | 72 | 144 |

We used the [LAV-DF dataset](https://github.com/ControlNet/LAV-DF) train, dev and test partitions. We selected files lasting at least 4.05 seconds, shuffled within strata with seed 42 and kept one clip per original source path. Each split has equal numbers of audio-only, visual-only and joint edits among the manipulated clips. Identity overlap was not independently audited. The balanced subset does not reflect the full dataset's class distribution.

The validation set was also used for calibration because this pilot had no separate calibration split. The saved threshold was **0.5581781622033682**. Manipulated is the positive class.

| Actual / predicted | Genuine | Manipulated |
|---|---:|---:|
| Genuine | 55 | 17 |
| Manipulated | 21 | 51 |

Accuracy **73.61%**, precision **75.00%**, recall **70.83%**, F1 **72.86%**. The classifier missed 21 of 72 manipulated clips. These results measure the combined model on LAV-DF only. They do not establish standalone expert performance, localization quality or performance on unseen datasets.

## Private artifacts and verification

The original archive `RAM_FI_LAV_private.zip` contains `lav_fit/fusion.pt`, the split manifest and evaluation files. The checkpoint SHA-256 is `65b5f4d48a4f0900e301b0e370359c5567b52a48bbd63f25a23dd91abde0b576`. Compare the uncompressed checkpoint with this digest and the evaluation report. A newly trained checkpoint may have a different hash.

- [Pilot notebook](../notebooks/lav_colab_run.ipynb) uses the pinned source revision, a Colab GPU and the Kaggle mirror. Review the dataset and underlying terms before accessing the data. Keep clips, features, manifests, per-clip scores and weights private.
- [Drive recovery](../notebooks/lav_drive_resume.ipynb) saves the feature cache, manifest and epoch state to your own Drive. The recovery test interrupted training after epoch 1, started another Python process with a fresh working directory, restored epoch 1 from Drive, completed epoch 2 and verified both epoch files and the final weights. This tested process recovery on one T4 runtime. It did not simulate a full VM replacement.
- The original ZIP contains the selected inference weights. It lacks the optimizer and random state required for an exact training resume. Use the epoch files for that purpose. For a new dataset, start a separate run with a new cache and split. Loading the old model for transfer learning requires an explicit warm start and fresh validation. Do not select models or thresholds using these test predictions.
