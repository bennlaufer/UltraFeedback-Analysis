#!/usr/bin/env python3
"""Write docs/model/unicode-overrides.json: Python's character classes for every code point that has one.

The predictor was trained with Python's unicodedata and the encoder's tokenizer,
whose character tables come from older Unicode versions than browsers ship. So
the browser cannot decide word, digit, dropped or unassigned classes itself:
for every code point that is a word or digit character, dropped by the
tokenizer, or unassigned in Unicode 15.0, this records those four classes as
ranges. The browser's default classes cover letters, numbers, underscore and
the drop categories, so those are recorded for every code point, and any other
code point the tokenizer drops is recorded too. Dropped is decided in context
("a" + char + "a" tokenizes like "aa"), so whitespace the tokenizer splits on
is not dropped.
"""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'llm_specific_model'))
import llm_predictor as lp  # noqa: E402

BUNDLE = ROOT / 'data' / 'llm_specific_model'
OUT = ROOT / 'docs' / 'model' / 'unicode-overrides.json'
BLOCK = 0x1000
DROP_CATEGORIES = {'Cc', 'Cf', 'Co', 'Mn'}


def main() -> None:
    bundle = lp.load_bundle(BUNDLE)
    tokenizer = bundle.encoder.tokenizer
    joined = tokenizer('aa', add_special_tokens=False)['input_ids']
    rows = []
    for start in range(0, 0x110000, BLOCK):
        codes = [c for c in range(start, min(start + BLOCK, 0x110000)) if not 0xD800 <= c <= 0xDFFF]
        encoded = tokenizer([f'a{chr(c)}a' for c in codes], add_special_tokens=False)['input_ids']
        for code, ids in zip(codes, encoded):
            char = chr(code)
            category = unicodedata.category(char)
            if category == 'Cn':
                rows.append((code, 0, 0, 0, 1))
            else:
                dropped = int(ids == joined)
                if dropped or category[0] in 'LN' or category in DROP_CATEGORIES or char == '_':
                    rows.append((code, int(char.isalnum() or char == '_'), int(category == 'Nd'), dropped, 0))

    ranges = []
    for code, word, digit, dropped, unassigned in rows:
        last = ranges[-1] if ranges else None
        if last and last[1] == code - 1 and last[2:] == [word, digit, dropped, unassigned]:
            last[1] = code
        else:
            ranges.append([code, code, word, digit, dropped, unassigned])
    OUT.write_text(json.dumps({
        'unicode_version': unicodedata.unidata_version,
        'ranges': ranges,
    }, separators=(',', ':')) + '\n')
    print(f'{len(rows)} code points in {len(ranges)} ranges written to {OUT}')


if __name__ == '__main__':
    main()
