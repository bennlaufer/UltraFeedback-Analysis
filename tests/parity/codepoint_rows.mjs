// Per-code-point rows that tests/parity/make_fixtures.py hashes into fixtures.json, built with
// the browser's own pipeline so Node and Chrome can each check every code point.
import { encodeForMiniLM, isPySpace, lowerChar } from '../../docs/js/features.js';

export function codepointRow(char, rules, vocab) {
  const flags = `${+isPySpace(char)}${+rules.isWord(char)}${+rules.isDigit(char)}`;
  const lowered = Array.from(lowerChar(char, rules), (c) => c.codePointAt(0).toString(16).toUpperCase()).join(' ');
  const ids = encodeForMiniLM(char, vocab, rules).slice(1, -1);
  return `${flags}|${lowered}|${ids.join(' ')}`;
}

export function blockText(start, blockSize, rules, vocab) {
  const rows = [];
  for (let code = start; code < start + blockSize && code < 0x110000; code += 1) {
    if (code >= 0xd800 && code <= 0xdfff) rows.push('surrogate');
    else rows.push(codepointRow(String.fromCodePoint(code), rules, vocab));
  }
  return rows.join('\n');
}

export function blockKey(start) {
  return start.toString(16).toUpperCase().padStart(6, '0');
}
