# RAM-FI 2.0 processing graph

```mermaid
flowchart TD
    input[Local file and source digest] --> decode[PTS-aligned sampling]
    input --> provenance[Embedded C2PA verification]
    decode --> visual[YuNet tracks and frozen GenD-PE]
    decode --> audio[Mono 16 kHz and frozen AASIST-L]
    decode --> context[Quality, approved reference alignment, optional BA-TFD+ proposals]
    visual --> rows[Per-window logits, 32 pooled features, statistics and masks]
    audio --> rows
    rows --> scale[Train-only feature scaling]
    scale --> enc[Expert projections and cross-expert attention]
    enc --> gate[Quality gate and masked softmax]
    rows --> skip[Raw scores, quality and masks]
    gate --> merge[Concatenate weighted features and explicit inputs]
    skip --> merge
    context --> merge
    merge --> temporal[Time encoding and compact Transformer]
    temporal --> window[Local logits and optional auxiliary heads]
    temporal --> pooling[Learned temporal pooling]
    pooling --> cal[Temperature and cost-selected threshold]
    cal --> review[Abstention and human review]
    window --> case[Sealed HTML and JSON bundle]
    review --> case
    provenance --> case
    case --> audit[Separate moderator event log]
```

For v2, each specialist projects 41 fields. The ungated context has 15 fields including availability bits for source and proposal evidence. Provenance and dataset IDs are never detector inputs. Missing experts have zero gate mass. The configured quality ablation zeros the scalar quality and seven context quality fields. Missing input masks remain. Averaging and logistic stacking operate on the same held-out rows. The temporal score is a weighted average of local logits, followed by clip-level temperature scaling. The calibration cutoff minimizes a weighted sum of false-negative and false-positive rates over candidate thresholds. The auxiliary loss pools modality logits over time and applies only where modality labels are provided. No subwindow boundary head was trained.

The timeline retains original scores. For review navigation alone, an expert interval opens at 0.80 and continues above 0.60 on contiguous sampled windows. One window is the minimum. These heuristics are not tuned detection thresholds or localized edit boundaries. Window probability remains null without window calibration. The heuristic abstention band is ±0.10 around the clip threshold. Quality, missing channels, multi-track ambiguity, large disagreement, extreme feature deviations and incomplete coverage can force review. For research-only checkpoints the public risk is null even if the experimental score is stored. Inspect the generated schema_version 2.0 JSON and the manifest before sharing any findings.

## Reviewer study

Assign each adjudicated case to both conditions with different reviewers. Counterbalance condition order across reviewers, prevent repeat exposure, and start timing at case opening. Stop when a decision and confidence are recorded. Log errors, escalation, overrides and elapsed seconds. Use the same truth definition in each condition. Analyze a JSON array of rows with case_id, condition (manual or assisted), seconds, decision, truth, confidence and escalated via `ram-fi study observations.json`. Summaries include median, p90, agreement with adjudication, error, confidence and escalation. No human review times have been measured.
