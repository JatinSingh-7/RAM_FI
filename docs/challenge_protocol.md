# RAM-FI challenge set and baseline protocol

The LAV-DF checkpoint detects localized edits at clip level. The GenVidBench pilot is a separate full-frame visual model with a frozen R3D-18 encoder. Neither result covers a fully generated music video. The supplied training transcript records that both missed the Gemini clip. Preserve it as a known-failure sentinel and never use it to select thresholds or train models.

## Private files to collect

These are suggested starting counts for diagnostics. Collect a separate concealed holdout before making model choices. Place the files in a private Drive folder. Keep the original downloads, creation metadata and permissions. Avoid mixing class with codec, device, duration, aspect ratio, or audio presence where possible.

| Set | What to supply |
|---|---|
| Generated video | The original known Gemini clip under its own sentinel ID. For diagnostics, 4–6 additional clips from Gemini and 4–6 each from two other generators. Include examples with generated music and vocals, generated speech, and no audio. Supply a matched genuine clip for each generated clip when possible. For the sealed set, reserve an entire different generator and a different collection of genuine footage. |
| Images | At least 12 authorized generated images across two or more tools and 12 real images matched on subject type, resolution and post-processing. Keep all crops and edits from the same source together. |
| Speech | At least 12 genuine and 12 synthetic speech clips with matched language, duration and recording format. Provide known speaker IDs or anonymized speaker group IDs when permitted. |
| Singing | At least 12 genuine and 12 synthetic vocal clips, including isolated vocals and vocals over music where you have the rights. Keep mixes and stems from one recording in the same group. Keep this set separate from speech. |
| Localized edits | At least 4 samples per edit type (audio, visual, both) plus 12 genuine clips with comparable encoding. Provide start and end times in seconds from the exact file, and label the affected modality. |
| Platform compression | Add WhatsApp or Instagram copies of a subset of originals with their platform and export settings. Keep the original file next to its copies. For localized edits, only add derivatives with unchanged time coordinates in this inventory. |

Supply the private LAV-DF archive `RAM_FI_LAV_private.zip`, the GenVidBench archive `RAM_FI_GenVidBench_pilot.zip`, and the speech checkpoint archives you want included. Keep their original evaluation reports and split manifests. Provide access in a private Colab/Drive session. Do not add the archives, source media, manifests, embeddings, reports with private predictions, or credentials to GitHub. Existing reports show checkpoint digests, but the attachments do not contain the weights or challenge clips.

## Create the private inventory

Use one UTF-8 JSON object per line in `data/challenge/inventory.jsonl`. The following row illustrates the format and contains no real observation.

```json
{"case_id":"example-001","path":"video/example.mp4","source_group":"source-example","identities":[],"authorization":"private-consent-record-001","dataset":"creator-provided","set":"localized_video","bucket":"diagnostic","label":1,"generator":"declared-tool-name","fake_intervals":[[1.25,2.75]],"label_audio":1,"label_visual":0}
```

Use `label=0` for genuine. Set `generator` on positives to the documented tool or `unknown`. Use the same `source_group` for the original and all related edits. Use anonymized known identities to catch subject crossover. Add `parent_id` and a descriptive `transform` such as `whatsapp` on transcoded copies. A fully generated video need not pretend to have human-annotated edit boundaries. Use `sentinel` for known failures, `diagnostic` for cases that may inform improvements and `holdout` for the untouched final set. Keep DF26 separate and locked.

```sh
python tools/freeze_challenge.py data/challenge/inventory.jsonl data/challenge/media data/challenge/freeze.json
```

Record the printed freeze SHA-256 separately in Drive. The tool rejects exact duplicate files, derivative metadata conflicts, path escapes and source or declared-identity crossover between buckets. It records file hashes and original/derivative counts. Review generation histories, identity assignments, near-duplicates, cross-checkpoint training overlap and underlying rights separately. The inventory cannot establish those from bytes.

## Score frozen RAM-FI checkpoints on a Colab T4

With the repo and pinned specialist assets installed per the README, mount the private Drive directory in Colab. Use each archive's SHA-256 for its extracted fusion checkpoint. Use a new output path per checkpoint, bucket and run. This example uses the LAV-DF digest already recorded in the repository.

```sh
python tools/score_challenge.py data/challenge/freeze.json data/challenge/media \
  checkpoints/lav_fit/fusion.pt outputs/lav-diagnostic.json \
  --freeze-sha256 YOUR_RECORDED_FREEZE_SHA256 \
  --checkpoint-sha256 65b5f4d48a4f0900e301b0e370359c5567b52a48bbd63f25a23dd91abde0b576 \
  --bucket diagnostic
```

Use `--bucket sentinel` for the Gemini file. The scorer loads the saved checkpoint and threshold without refitting. It reproduces checkpoint sampling and reports analyzed duration, frame and audio ranges, quality and specialist availability. If the checkpoint's timestamp limits truncate a clip, the result is inconclusive and excluded from binary scoring. Use the recorded `--max-seconds` override for a separate full-length diagnostic within the decoder frame budget. Standalone scores average window logits then apply a sigmoid and use a fixed cutoff of 0.5. These scores are not calibrated by this experiment. Fusion and specialist comparisons include a matched subset so missing outputs cannot silently change the denominator. One-class slices leave AUROC unset. Keep originals and transformed copies separate when interpreting results. A research checkpoint can supply experimental scores while still routing the case to human review.

The scorer handles RAM-FI fusion checkpoints and their frozen specialists. The separate R3D-18 GenVidBench pilot has a different checkpoint format. Its notebook uses 16 frames from the first 180 frames. Reproduce that setting first, then compare it with a predeclared full-duration sampling diagnostic using exactly the same files. Score singing separately. Treat AASIST-L on vocals over music as experimental. BA-TFD+, sync, signed C2PA and independently verified trusted references each need their own validation inputs. No live T4 baseline on the challenge media has been recorded.

Before opening the final holdout, agree on acceptable false-positive and missed-fake rates, the minimum coverage for non-abstained results, and localization criteria. Freeze the revision, checkpoints, thresholds, sampling and metric rules before scoring. Record reviewer resolution time separately from detection performance.
