import { evaluate } from '../tools/reference_metrics.mjs';

function check(condition) { if (!condition) throw new Error('Check failed'); }
const rows = data => data.map(([label,score],i) => ({label,score,id:String(i)}));
const samples = rows([[0,0.1],[0,0.4],[1,0.35],[1,0.8]]);
const result = evaluate(samples);
check(result.roc_auc === 0.75 && result.eer === 0.5);
check(result.tp === 1 && result.fp === 0 && result.tn === 2 && result.fn === 1);
check(Math.abs(result.average_precision - 5/6) < 1e-12);
check(evaluate(rows([[1,1],[0,0]])).eer === 0);
check(evaluate(rows([[0,1],[1,0]])).eer === 1);
check(evaluate(rows([[0,.5],[1,.5]])).roc_auc === 0.5);
check(evaluate(rows([[1,.5],[0,.5]])).eer === 0.5);
check(evaluate(rows([[1,.5]])).roc_auc === null);
check(evaluate(rows([[1,.5]])).tp === 1);
for (const input of [[], rows([[0,NaN]]), rows([[0,1.1]]), rows([[2,0]]), [...samples, samples[0]]]) {
  let failed = false;
  try { evaluate(input); } catch { failed = true; }
  check(failed);
}
// Exhaustively cross-check ROC AUC against the pairwise definition on 4-sample cohorts.
for (let k=0; k<6**4; k++) {
  const data = rows(Array.from({length:4}, (_,i) => {
    const digit = Math.floor(k / 6**i) % 6;
    return [digit % 2, Math.floor(digit / 2) / 2];
  }));
  let total=0, concordant=0;
  for (const a of data) for (const b of data) if (a.label > b.label) {
    total++;
    concordant += a.score > b.score ? 1 : a.score === b.score ? 0.5 : 0;
  }
  const r = evaluate(data);
  if (total) {
    check(Math.abs(r.roc_auc - concordant / total) < 1e-10);
    check(r.eer >= 0 && r.eer <= 1);
  } else check(r.roc_auc === null);
}
