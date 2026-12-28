// Checks the browser's pure stages (counts, TF-IDF, WordPiece ids, tree traversal,
// blank check and per-code-point behaviour) against the frozen Python fixtures.
// Run from the repository root: node tests/parity/node_parity.mjs
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import {
  createUnicodeRules, encodeForMiniLM, isBlankPrompt, parseVocab, promptCounts, tfidfVector,
} from '../../docs/js/features.js';
import { predictRaw } from '../../docs/js/trees.js';
import { blockKey, blockText } from './codepoint_rows.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..', '..');
const fixtures = JSON.parse(readFileSync(path.join(here, 'fixtures.json'), 'utf8'));
const vocab = parseVocab(readFileSync(path.join(root, 'docs/model/encoder/vocab.txt'), 'utf8'));
const tfidf = JSON.parse(readFileSync(path.join(root, 'docs/model/tfidf.json'), 'utf8'));
const predictor = JSON.parse(readFileSync(path.join(root, 'docs/model/predictor.json'), 'utf8'));
const rules = createUnicodeRules(JSON.parse(readFileSync(path.join(root, 'docs/model/unicode-overrides.json'), 'utf8')).ranges);

const failures = [];
const report = { cases: 0, countsExact: 0, tokenIdsExact: 0, blankAgree: 0, maxWordGap: 0, maxPredictionGap: 0 };

function fail(message) {
  failures.push(message);
}

for (const item of fixtures.cases) {
  if (isBlankPrompt(item.text) !== item.blank) fail(`blank flag differs for ${item.id}`);
  else report.blankAgree += 1;
  if (item.blank) continue;
  report.cases += 1;

  const counts = promptCounts(item.text, rules);
  if (JSON.stringify(counts) === JSON.stringify(item.counts)) report.countsExact += 1;
  else fail(`counts ${item.id}: js ${counts} python ${item.counts}`);

  const ids = encodeForMiniLM(item.text, vocab, rules);
  if (JSON.stringify(ids) === JSON.stringify(item.token_ids)) report.tokenIdsExact += 1;
  else fail(`token ids ${item.id}: first difference at ${firstDifference(ids, item.token_ids)}`);

  const words = tfidfVector(item.text, tfidf, rules);
  const wordGap = maxAbsGap(words, item.words);
  report.maxWordGap = Math.max(report.maxWordGap, wordGap);
  if (wordGap > 1e-12) fail(`tf-idf ${item.id}: gap ${wordGap}`);

  const features = new Float64Array(predictor.feature_width);
  features.set(counts, 0);
  features[predictor.model_column] = 0;
  features.set(words, predictor.model_column + 1);
  features.set(item.embedding, predictor.model_column + 1 + words.length);
  for (const name of fixtures.model_names) {
    const code = fixtures.model_names.indexOf(name);
    features[predictor.model_column] = code;
    const got = predictRaw(predictor, features);
    const gap = Math.abs(got - item.predictions[name]);
    report.maxPredictionGap = Math.max(report.maxPredictionGap, gap);
    if (gap > 1e-9) fail(`prediction ${item.id} ${name}: js ${got} python ${item.predictions[name]}`);
  }
}

const digests = fixtures.codepoints;
const mismatchedBlocks = [];
let checkedBlocks = 0;
for (let start = 0; start < 0x110000; start += digests.block_size) {
  const key = blockKey(start);
  const digest = createHash('sha256').update(blockText(start, digests.block_size, rules, vocab), 'utf8').digest('hex');
  checkedBlocks += 1;
  if (digest !== digests.digests[key]) mismatchedBlocks.push(key);
}

function firstDifference(a, b) {
  for (let i = 0; i < Math.max(a.length, b.length); i += 1) if (a[i] !== b[i]) return i;
  return -1;
}

function maxAbsGap(a, b) {
  let gap = 0;
  for (let i = 0; i < b.length; i += 1) gap = Math.max(gap, Math.abs(a[i] - b[i]));
  return gap;
}

report.codepointBlocks = checkedBlocks;
report.mismatchedCodepointBlocks = mismatchedBlocks;
console.log(JSON.stringify(report, null, 2));
if (mismatchedBlocks.length) fail(`code point blocks differ: ${mismatchedBlocks.join(', ')}`);
for (const message of failures.slice(0, 40)) console.log(`FAIL ${message}`);
if (failures.length) {
  console.log(`${failures.length} failures`);
  process.exitCode = 1;
} else {
  console.log('all pure-stage checks agree with Python');
}
