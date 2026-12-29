// Run: node tools/check_scores.mjs scores.json [validation_threshold]
import { readFileSync } from 'node:fs';
import { evaluate } from './reference_metrics.mjs';

const [, , path, threshold = '0.5'] = process.argv;
if (!path) throw new Error('Provide a JSON array of {id, label, score} objects');
const rows = JSON.parse(readFileSync(path, 'utf8'));
if (!Array.isArray(rows)) throw new TypeError('Expected a JSON array');
console.log(JSON.stringify(evaluate(rows, Number(threshold)), null, 2));
