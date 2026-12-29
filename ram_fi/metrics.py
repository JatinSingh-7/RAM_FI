"""Binary media-level metrics. All thresholds refer to positive (fake) probability."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import (average_precision_score, roc_auc_score, roc_curve,
                             precision_recall_curve)


def checked(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if (p.shape != y.shape or y.ndim != 1 or not len(y) or not np.isin(y, [0, 1]).all()
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()):
        raise ValueError("Expected binary targets and finite probabilities")
    return y.astype(int), p


def summarize(y, p, threshold=0.5, curves=False):
    y, p = checked(y, p)
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = np.bincount(2*y+pred, minlength=4).tolist()
    bins = np.minimum((p*10).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=p-y)).sum()/len(y)

    def ratio(a, b):
        return a/b if b else None

    metrics = dict(n=len(y), threshold=float(threshold), tn=tn, fp=fp, fn=fn, tp=tp,
                   accuracy=(tn+tp)/len(y), precision=ratio(tp,tp+fp),
                   recall=ratio(tp,tp+fn), specificity=ratio(tn,tn+fp),
                   f1=ratio(2*tp,2*tp+fp+fn), brier=float(np.mean((p-y)**2)),
                   ece=float(ece), roc_auc=None, eer=None, average_precision=None)
    if min(tn+fp,tp+fn) > 0:
        x, tpr, _ = roc_curve(y, p, drop_intermediate=False)
        eer = np.interp(0, x+tpr-1, x)
        metrics.update(roc_auc=float(roc_auc_score(y,p)), eer=float(eer),
                       average_precision=float(average_precision_score(y,p)))
        if curves:
            precision, recall, _ = precision_recall_curve(y,p)
            metrics.update(roc=dict(fpr=x.tolist(), tpr=tpr.tolist()),
                           pr=dict(precision=precision.tolist(), recall=recall.tolist()))
    return metrics


def fit_calibration(y, logits):
    """Fit a scalar temperature and Youden's J operating point on validation only."""
    y, z = np.asarray(y), np.asarray(logits, dtype=float)
    checked(y, expit(z))
    if len(np.unique(y)) != 2 or not np.isfinite(z).all():
        raise ValueError("Both classes and finite logits needed for calibration")

    def nll(log_t):
        v = z / np.exp(log_t)
        return np.mean(np.logaddexp(0,v) - y*v)

    res = minimize_scalar(nll, method="bounded", bounds=(-3,3))
    if not res.success:
        raise ValueError("Could not fit temperature")
    temperature = float(np.exp(res.x))
    x, tpr, threshold = roc_curve(y, expit(z/temperature), drop_intermediate=False)
    index = int(np.argmax(tpr-x))
    return temperature, (float(threshold[index]) if index else 0.5)


def bootstrap(y, p, groups, threshold, repeats=500, seed=42):
    """Resample independent source groups, retaining all derivatives together."""
    y, p = checked(y, p)
    groups = np.asarray(groups)
    if groups.shape != y.shape:
        raise ValueError("Missing source groups")
    index = {}
    for i,g in enumerate(groups):
        index.setdefault(g, []).append(i)
    blocks = list(index.values())
    if len(blocks) < 2 or repeats <= 0:
        return None
    rng = np.random.default_rng(seed)
    samples = {key: [] for key in ("roc_auc","f1","eer","accuracy","brier")}
    for _ in range(repeats):
        ids = np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
        values = summarize(y[ids],p[ids],threshold)
        for key, series in samples.items():
            if values[key] is not None:
                series.append(values[key])
    return {key: {"valid": len(vals), "interval_95": np.quantile(vals,[0.025,0.975]).tolist()
                  if len(vals) >= 2 else None} for key, vals in samples.items()}
