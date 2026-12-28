import { loadScorer, scorePrompt } from '../../docs/js/scorer.js';
import { isBlankPrompt } from '../../docs/js/features.js';
import { blockKey, blockText } from './codepoint_rows.mjs';

const status = document.getElementById('status');
const report = { cases: [], loadMs: 0, error: null, codepointBlocks: 0, mismatchedCodepointBlocks: [] };
window.__parity = { done: false, report };

function gap(a, b) {
  let worst = 0;
  for (let i = 0; i < b.length; i += 1) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  return worst;
}

function round2(value) {
  return Math.round(value * 100) / 100;
}

async function sha256Hex(text) {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

try {
  const fixtures = await (await fetch('fixtures.json')).json();
  const names = fixtures.model_names;
  const scorer = await loadScorer(({ stage, loaded, total }) => {
    status.textContent = `${stage} ${loaded} ${total}`;
  });
  report.loadMs = scorer.loadMs;

  for (const item of fixtures.cases) {
    if (item.blank) {
      report.cases.push({ id: item.id, blankAgrees: isBlankPrompt(item.text) === true });
      continue;
    }
    const got = await scorePrompt(scorer, item.text, names);
    const predictionGaps = got.predictions.map((p) => ({
      name: p.name,
      js: p.raw,
      python: item.predictions[p.name],
      gap: Math.abs(p.raw - item.predictions[p.name]),
    }));
    const worst = predictionGaps.reduce((a, b) => (b.gap > a.gap ? b : a));
    report.cases.push({
      id: item.id,
      countsExact: JSON.stringify(got.counts) === JSON.stringify(item.counts),
      tokenIdsExact: JSON.stringify(got.tokenIds) === JSON.stringify(item.token_ids),
      tokenCount: got.tokenIds.length,
      wordGap: gap(got.words, item.words),
      embeddingGap: gap(got.embedding, item.embedding),
      maxPredictionGap: worst.gap,
      worstModel: worst.name,
      twoDecimalDifferences: predictionGaps.filter((p) => round2(p.js) !== round2(p.python)).length,
      encodedMs: got.encodedMs,
      scoredMs: got.scoredMs,
    });
  }

  const codepoints = fixtures.codepoints;
  for (let start = 0; start < 0x110000; start += codepoints.block_size) {
    const key = blockKey(start);
    const digest = await sha256Hex(blockText(start, codepoints.block_size, scorer.rules, scorer.vocab));
    report.codepointBlocks += 1;
    if (digest !== codepoints.digests[key]) report.mismatchedCodepointBlocks.push(key);
  }
} catch (error) {
  report.error = String(error && error.stack ? error.stack : error);
}
report.done = true;
window.__parity.done = true;
status.textContent = report.error ? `Failed: ${report.error}` : 'Done';
