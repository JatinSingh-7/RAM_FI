/**
 * Independent reference implementation for checking binary detector reports.
 * Supply one score per media item. Scores estimate P(manipulated). Higher is positive.
 * A threshold selected on validation must be frozen before scoring a test set.
 */
export function evaluate(rows, threshold = 0.5, bins = 10) {
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1 ||
      !Number.isInteger(bins) || bins < 1 || bins > 10000) {
    throw new RangeError('Invalid threshold or bin count');
  }
  if (!rows.length) throw new Error('No samples');
  const seen = new Set();
  const calibration = Array.from({length: bins}, () => ({n:0, positives:0, total:0}));
  let positives = 0, tp = 0, fp = 0, brier = 0;
  for (const {id, label, score} of rows) {
    if (typeof id !== 'string' || !id.trim() || seen.has(id))
      throw new Error('Missing or duplicate media id');
    seen.add(id);
    if ((label !== 0 && label !== 1) || !Number.isFinite(score) || score < 0 || score > 1)
      throw new Error('Expected binary label and probability');
    positives += label;
    if (score >= threshold) {
      tp += label;
      fp += 1 - label;
    }
    const bin = calibration[Math.min(bins - 1, Math.floor(score * bins))];
    bin.n++;
    bin.positives += label;
    bin.total += score;
    brier += (score - label) ** 2;
  }
  const negatives = rows.length - positives, tn = negatives - fp, fn = positives - tp;
  const divide = (a, b) => b ? a / b : null;
  const result = {
    threshold, n: rows.length, tp, fp, tn, fn,
    accuracy: (tp + tn) / rows.length,
    precision: divide(tp, tp + fp), recall: divide(tp, positives),
    specificity: divide(tn, negatives), f1: divide(2 * tp, 2 * tp + fp + fn),
    brier: brier / rows.length,
    ece: calibration.reduce((s, b) => s + Math.abs(b.total - b.positives), 0) / rows.length,
    roc_auc: null, average_precision: null, eer: null
  };
  if (!positives || !negatives) return result;

  // Move the threshold across entire tied groups to avoid ordering-dependent AUC.
  const ordered = [...rows].sort((a,b) => b.score - a.score);
  let x = 0, y = 0, p = 0, f = 0, auc = 0, ap = 0;
  for (let i = 0; i < ordered.length;) {
    const score = ordered[i].score;
    do {
      const {label} = ordered[i++];
      p += label;
      f += 1 - label;
    } while (i < ordered.length && ordered[i].score === score);
    const fpr = f / negatives, tpr = p / positives;
    auc += (fpr - x) * (tpr + y) / 2;
    ap += (tpr - y) * p / (p + f);
    if (result.eer === null && fpr + tpr >= 1) {
      const fraction = (1 - x - y) / (fpr - x + tpr - y);
      result.eer = x + fraction * (fpr - x);
    }
    x = fpr;
    y = tpr;
  }
  return {...result, roc_auc: auc, average_precision: ap};
}
