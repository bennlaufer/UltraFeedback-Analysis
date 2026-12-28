#!/usr/bin/env python3
"""Freeze Python's answers for the browser parity tests.

Run from the repository root after scripts/export_site_model.py has produced
docs/model. The fixture holds, for each case prompt, the five counts, the 500
TF-IDF values, the 384 meaning values as float32, the encoder's token ids, and
the 17 raw predictions from llm_predictor.predict. It also holds a digest for
each block of 4096 code points, covering whitespace, word and digit classes,
Python lowercasing and the encoder's token ids for that character alone, so
the browser can be checked on all of Unicode. The case prompts are written
here, not taken from the dataset.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'llm_specific_model'))
import llm_predictor as lp  # noqa: E402

BUNDLE = ROOT / 'data' / 'llm_specific_model'
OUT = Path(__file__).resolve().parent / 'fixtures.json'
BLOCK = 0x1000
WORD = re.compile(r'\w')
DIGIT = re.compile(r'\d')


def cases() -> list[tuple[str, str]]:
    rng = random.Random(7)
    words = ['apple', 'Summit', 'café', 'naïve', 'résumé', 'data', 'model', '東京', '数据',
             'Привет', 'مرحبا', 'emoji😀', 'x2', '3.14', 'user@host', 'C++', "don't", '—', '…',
             'snake_case', '(parens)', 'tail,']
    long_mixed = ' '.join(rng.choice(words) for _ in range(900))
    items = [
        ('example', 'Explain photosynthesis to a 10-year-old.'),
        ('plain-question', 'What is the capital of Australia?'),
        ('plain-haiku', 'Write a haiku about autumn rain.'),
        ('plain-summary', 'Summarize the following article in three bullet points: The city council voted on Tuesday to expand bike lanes along Main Street, citing safety data from the past five years.'),
        ('plain-leap', 'How many days are in a leap year? Explain why.'),
        ('realistic-code-task', 'Write a Python function that checks whether a string is a palindrome, ignoring punctuation and case. Include two tests.'),
        ('realistic-translate', "Translate 'good morning' into Spanish, French and German."),
        ('realistic-email', 'Draft a polite email to my landlord asking when the broken dishwasher will be repaired. Keep it under 120 words.'),
        ('unicode-nfc-french', 'Résumé écrit en français : où êtes-vous ?'),
        ('unicode-nfd-french', 'Résumé écrit en français'),
        ('unicode-greek-final-sigma', 'Ελληνικά: Ο ΟΔΟΣ ΤΟΥ ΣΟΦΟΥ'),
        ('unicode-turkish-dotted-i', 'İstanbul ve ıstanbul — Türkçe İ harfi'),
        ('unicode-german-sharp-s', 'Straße STRASSE ẞ ß ﬁ ligature ﬃ'),
        ('unicode-cjk', '東京の天気はどうですか？ 请用中文回答。 안녕하세요'),
        ('unicode-arabic-rtl', 'مرحبا، كيف حالك؟ اشرح لي الذكاء الاصطناعي'),
        ('unicode-hebrew-rtl', 'שלום, איך אתה? הסבר לי על בינה מלאכותית'),
        ('unicode-devanagari-marks', 'नमस्ते, आप कैसे हैं? कृपया हिंदी में समझाइए'),
        ('unicode-thai-no-spaces', 'สวัสดีครับ อธิบายเรื่องปัญญาประดิษฐ์'),
        ('unicode-emoji-zwj', 'I ❤️ pizza 🍕🍕 and 👨‍👩‍👧‍👦 family 🇫🇷 👍🏽'),
        ('unicode-fullwidth-digits', 'Fullwidth １２３ digits, superscript x² and fraction ½, Roman Ⅻ'),
        ('unicode-indic-digits', 'Arabic-Indic digits ٠١٢٣٤٥ and Devanagari digits ०१२३'),
        ('unicode-accents', 'Café naïve façade coöperate Ångström São Paulo Zürich'),
        ('unicode-cyrillic', 'Cyrillic: Привет, как дела? Объясни квантовую физику.'),
        ('unicode-polytonic-greek', 'Greek small: ἀλήθεια, ψυχή'),
        ('unicode-math-symbols', 'Math symbols: ∑ ∫ √ ≠ ≤ ≥ ∞ × ÷ π ∈ ∀ ∃'),
        ('unicode-currency', 'Currency: $100, €50, £20, ¥1000, ₹500, ₩3000'),
        ('unicode-format-chars', 'Zero width: a​b‌c‍d﻿end'),
        ('unicode-control-chars', 'Control chars: a\x00b\x07c\x1fd\x7fe'),
        ('unicode-private-use', 'Private use  and unassigned \U0010fffd end'),
        ('unicode-private-plane-15', 'Private plane \U000f0000 and \U0010ffff end of text'),
        ('unicode-newer-arabic-marks', 'Newer Arabic marks ࢙࢘ and ߽ and ࢏ in a sentence about cats'),
        ('punct-ascii-all', '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'),
        ('punct-typographic', 'Curly “quotes” and ‘single’ quotes — en–dash, em—dash… ellipsis'),
        ('punct-guillemets-spanish', 'Guillemets «bonjour» and Spanish ¿qué? ¡hola!'),
        ('punct-tokens', "don't won't e.g. i.e. C++ C# node.js snake_case __init__ user@example.com"),
        ('punct-numbers', 'Price: 3.14159 vs 2,718 vs 1e-10 vs -0.5 vs +7'),
        ('punct-slashes', 'Dash-separated-words and slash/paths/like/this and back\\slash'),
        ('ws-leading-trailing', '  leading and trailing spaces   '),
        ('ws-tabs', 'tabs\tbetween\twords\tand\t\tdouble tabs'),
        ('ws-newlines', 'line one\nline two\n\n\nline five after blank lines'),
        ('ws-crlf', 'windows\r\nline endings\r\nhere'),
        ('ws-nbsp-em-ideographic', 'NBSP separated words and em space and　ideographic space'),
        ('ws-unicode-separators', 'unicode separators line sep para sep\u0085NEL here'),
        ('ws-c0-separators', 'info\x1cfile\x1dgroup\x1erecord\x1funit separators'),
        ('ws-blank-newlines', '\n\n\n'),
        ('ws-blank-tabs-nbsp', '\t   　'),
        ('ws-blank-c0', '\x1c\x1d'),
        ('ws-bom-only', '﻿'),
        ('code-python-fence', '```python\ndef f(x):\n    return x**2  # square\n```\nWhat does this do?'),
        ('code-js-odd-fences', "Fix this: ```js\nconsole.log('hi')\n``` and ```\n```"),
        ('code-inline', 'Use `inline code` and ``double`` backticks'),
        ('code-html', '<div class="x"><p>HTML &amp; entities</p></div>'),
        ('code-json', '{"json": [1, 2, {"nested": true}], "null": null}'),
        ('code-sql', 'SELECT name, COUNT(*) FROM users WHERE id > 10 GROUP BY name;'),
        ('code-regex', 'Regex: ^\\d{3}-\\d{4}$ and \\w+@\\w+\\.com'),
        ('code-five-fences', '```\n```\n```\n```\n```'),
        ('code-single-fence', 'Odd fence ``` only once'),
        ('questions-only', '???'),
        ('questions-many', 'Why? How? When? Where? What???'),
        ('length-one-char', 'a'),
        ('length-two-chars', 'ab'),
        ('length-word-100', 'x' * 100),
        ('length-word-101', 'x' * 101),
        ('length-word-5000', 'x' * 5000),
        ('length-photosynthesis-repeat', 'photosynthesis ' * 40),
        ('length-word-repeat-2000', 'word ' * 2000),
        ('length-mixed-random', long_mixed),
        ('length-digits', '0123456789 2024 3.14159 1000000'),
        ('blank-empty', ''),
        ('blank-spaces', '   '),
        ('blank-newline-tab', '\n\t'),
    ]
    for count in (253, 254, 255, 256, 257, 300):
        items.append((f'tokens-hello-{count}', 'hello ' * count))
    return items


def case_record(bundle, case_id: str, text: str) -> dict:
    record = {'id': case_id, 'text': text}
    if not text.strip():
        record['blank'] = True
        try:
            lp.predict(bundle, text, bundle.model_names[:1])
        except ValueError as error:
            record['error'] = str(error)
        return record

    record['blank'] = False
    counts = lp.prompt_counts(pd.Series([text], dtype=object))[0]
    words = bundle.vectorizer.transform([text]).toarray()[0]
    meaning = bundle.encoder.encode([text], batch_size=1, show_progress_bar=False)[0]
    assert meaning.dtype == np.float32
    predictions = lp.predict(bundle, text, bundle.model_names)
    token_ids = bundle.encoder.tokenize([text])['input_ids'][0].tolist()
    record.update({
        'counts': counts.tolist(),
        'words': words.tolist(),
        'embedding': meaning.astype(float).tolist(),
        'token_ids': token_ids,
        'predictions': {name: float(value) for name, value in zip(bundle.model_names, predictions)},
    })
    return record


def codepoint_row(c: str, ids: list[int] | None) -> str:
    flags = f'{int(c.isspace())}{int(bool(WORD.fullmatch(c)))}{int(bool(DIGIT.fullmatch(c)))}'
    lowered = ' '.join(f'{ord(ch):X}' for ch in c.lower())
    return f'{flags}|{lowered}|{" ".join(str(i) for i in ids)}'


def codepoint_digests(bundle) -> dict:
    digests = {}
    tokenizer = bundle.encoder.tokenizer
    for start in range(0, 0x110000, BLOCK):
        codes = [c for c in range(start, min(start + BLOCK, 0x110000)) if not 0xD800 <= c <= 0xDFFF]
        chars = [chr(c) for c in codes]
        encoded = tokenizer(chars, add_special_tokens=False)['input_ids']
        rows = []
        index = 0
        for c in range(start, min(start + BLOCK, 0x110000)):
            if 0xD800 <= c <= 0xDFFF:
                rows.append('surrogate')
                continue
            rows.append(codepoint_row(chr(c), encoded[index]))
            index += 1
        digests[f'{start:06X}'] = hashlib.sha256('\n'.join(rows).encode('utf-8')).hexdigest()
    return {'block_size': BLOCK, 'digests': digests}


def main() -> None:
    bundle = lp.load_bundle(BUNDLE)
    rows = [case_record(bundle, case_id, text) for case_id, text in cases()]
    fixtures = {
        'model_names': bundle.model_names,
        'versions': lp.library_versions(),
        'cases': rows,
        'codepoints': codepoint_digests(bundle),
    }
    OUT.write_text(json.dumps(fixtures, ensure_ascii=False) + '\n')
    print(f'{len(rows)} cases written to {OUT}')


if __name__ == '__main__':
    main()
