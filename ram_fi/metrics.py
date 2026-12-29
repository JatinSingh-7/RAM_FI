"""Binary media-level metrics. All thresholds refer to positive (fake) probability."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def checked(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if (
        p.shape != y.shape
        or y.ndim != 1
        or not len(y)
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Expected binary targets and finite probabilities")
    return y.astype(int), p


def summarize(y, p, threshold=0.5, curves=False):
    y, p = checked(y, p)
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = np.bincount(2 * y + pred, minlength=4).tolist()
    bins = np.minimum((p * 10).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=p - y)).sum() / len(y)

    def ratio(a, b):
        return a / b if b else None

    metrics = dict(
        n=len(y),
        threshold=float(threshold),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        fpr=ratio(fp, fp + tn),
        fnr=ratio(fn, fn + tp),
        accuracy=(tn + tp) / len(y),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        specificity=ratio(tn, tn + fp),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        brier=float(np.mean((p - y) ** 2)),
        ece=float(ece),
        roc_auc=None,
        eer=None,
        average_precision=None,
    )
    if min(tn + fp, tp + fn) > 0:
        x, tpr, _ = roc_curve(y, p, drop_intermediate=False)
        eer = np.interp(0, x + tpr - 1, x)
        metrics.update(
            roc_auc=float(roc_auc_score(y, p)),
            eer=float(eer),
            average_precision=float(average_precision_score(y, p)),
        )
        if curves:
            precision, recall, _ = precision_recall_curve(y, p)
            metrics.update(
                roc=dict(fpr=x.tolist(), tpr=tpr.tolist()),
                pr=dict(precision=precision.tolist(), recall=recall.tolist()),
            )
    return metrics


def fit_calibration(y, logits, miss_cost=1.0):
    """Fit a scalar temperature and Youden's J operating point on validation only."""
    y, z = np.asarray(y), np.asarray(logits, dtype=float)
    checked(y, expit(z))
    if len(np.unique(y)) != 2 or not np.isfinite(z).all():
        raise ValueError("Both classes and finite logits needed for calibration")

    def nll(log_t):
        v = z / np.exp(log_t)
        return np.mean(np.logaddexp(0, v) - y * v)

    res = minimize_scalar(nll, method="bounded", bounds=(-3, 3))
    if not res.success:
        raise ValueError("Could not fit temperature")
    temperature = float(np.exp(res.x))
    x, tpr, threshold = roc_curve(y, expit(z / temperature), drop_intermediate=False)
    if not np.isfinite(miss_cost) or miss_cost <= 0:
        raise ValueError("Positive miss cost required")
    index = 1 + int(np.argmax(miss_cost * tpr[1:] - x[1:]))
    return temperature, (float(threshold[index]) if index else 0.5)


def bootstrap(y, p, groups, threshold, repeats=500, seed=42):
    """Resample independent source groups, retaining all derivatives together."""
    y, p = checked(y, p)
    groups = np.asarray(groups)
    if groups.shape != y.shape:
        raise ValueError("Missing source groups")
    index = {}
    for i, g in enumerate(groups):
        index.setdefault(g, []).append(i)
    blocks = list(index.values())
    if len(blocks) < 2 or repeats <= 0:
        return None
    rng = np.random.default_rng(seed)
    samples = {key: [] for key in ("roc_auc", "f1", "eer", "accuracy", "brier")}
    for _ in range(repeats):
        ids = np.concatenate(
            [blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]
        )
        values = summarize(y[ids], p[ids], threshold)
        for key, series in samples.items():
            if values[key] is not None:
                series.append(values[key])
    return {
        key: {
            "valid": len(vals),
            "interval_95": np.quantile(vals, [0.025, 0.975]).tolist()
            if len(vals) >= 2
            else None,
        }
        for key, vals in samples.items()
    }


def comparisons(data, test, y, p, threshold):
    """Frozen-expert controls using the same groups, calibration and test rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    names = list(data["widths"])

    def features(records):
        matrix = []
        for r in records:
            values = []
            for name in names:
                odds = [
                    w["experts"][name][0] for w in r["windows"] if name in w["experts"]
                ]
                values.extend([np.mean(odds) if odds else 0.0, bool(odds)])
            matrix.append(values)
        return np.asarray(matrix)

    def split(key):
        return [r for r in data["records"] if r["split"] == key]

    training = split("train")
    cal = split("cal") or split("val")
    logistic = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
    logistic.fit(features(training), [r["label"] for r in training])
    temp, cut = fit_calibration(
        [r["label"] for r in cal], logistic.decision_function(features(cal))
    )
    base = expit(logistic.decision_function(features(test)) / temp)
    slices = {}
    for key in (
        "generator_id",
        "compression_level",
        "manipulation_type",
        "post_processing",
        "modalities",
    ):
        fields = [
            str(r.get(key) or "unknown")
            if key != "modalities"
            else "+".join(sorted({n for w in r["windows"] for n in w["experts"]}))
            for r in test
        ]
        slices[key] = {}
        for group in sorted(set(fields)):
            mask = np.array(fields) == group
            slices[key][group] = summarize(y[mask], p[mask], threshold)
    risk = []
    for margin in [0, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4]:
        keep = np.abs(p - threshold) >= margin
        risk.append(
            dict(
                margin=margin,
                coverage=float(keep.mean()),
                error=float(np.mean((p[keep] >= threshold) != y[keep]))
                if keep.any()
                else None,
            )
        )
    z = features(test)
    average = (expit(z[:, ::2]) * z[:, 1::2]).sum(1) / z[:, 1::2].sum(1)
    return dict(
        slices=slices,
        risk_coverage=risk,
        logistic=summarize(y, base, cut),
        mean_probability=summarize(y, average),
    )


def localization(truth, proposals):
    """Diagnostic tIoU matching by media ID. Exclude unannotated items entirely."""
    total = sum(map(len, truth.values()))
    if not total:
        return None

    def match(t, limit):
        scored = []
        for key, targets in truth.items():
            taken = set()
            for s, a, b in sorted(proposals.get(key, []), reverse=True)[:limit]:
                choices = [
                    (max(0, min(b, y) - max(a, x)) / (max(b, y) - min(a, x)), j)
                    for j, (x, y) in enumerate(targets)
                    if j not in taken
                ]
                overlap, j = max(choices, default=(0, None))
                error = None
                if overlap >= t:
                    taken.add(j)
                    x, y = targets[j]
                    error = (abs(a - x) + abs(b - y)) / 2
                scored.append((s, overlap >= t, error, overlap))
        ranked = sorted(scored, key=lambda r: -r[0])
        hits = np.array([r[1] for r in ranked], dtype=float)
        precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        errors = [r[2] for r in ranked if r[1]]
        return dict(
            ap=float(
                np.sum(np.maximum.accumulate(precision[::-1])[::-1] * hits) / total
            ),
            recall=float(hits.sum() / total),
            mean_tiou=float(np.mean([r[3] for r in ranked if r[1]]))
            if errors
            else None,
            boundary_mae=float(np.mean(errors)) if errors else None,
        )

    return {
        str(t): {
            **match(t, 100),
            "recall_at": {str(k): match(t, k)["recall"] for k in (1, 10, 50, 100)},
        }
        for t in (0.5, 0.75, 0.95)
    }
