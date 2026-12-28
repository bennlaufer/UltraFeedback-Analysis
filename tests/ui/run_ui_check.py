#!/usr/bin/env python3
"""Drive the static site in installed Chrome: scoring, validation, sorting, errors and layout.

Serves docs/ over plain HTTP (as GitHub Pages does), records every request's host,
compares the displayed two-decimal scores with the frozen Python predictions for
the example prompt, and saves screenshots for desktop and phone widths.
Usage: run_ui_check.py <evidence folder>
"""

from __future__ import annotations

import functools
import http.server
import json
import sys
import threading
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / 'docs'
FIXTURES = ROOT / 'tests' / 'parity' / 'fixtures.json'
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
EXAMPLE = 'Explain photosynthesis to a 10-year-old.'
VIEWPORTS = {'desktop': {'width': 1280, 'height': 900, 'scale': 1}, 'phone': {'width': 390, 'height': 844, 'scale': 2}}
MODEL_FILE = '**/encoder/onnx/model.onnx'


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def serve() -> http.server.ThreadingHTTPServer:
    handler = functools.partial(QuietHandler, directory=str(SITE))
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def expected_example() -> dict[str, float]:
    fixtures = json.loads(FIXTURES.read_text())
    case = next(c for c in fixtures['cases'] if c['text'] == EXAMPLE)
    return {name: round(value, 2) for name, value in case['predictions'].items()}


def new_page(browser, viewport: dict, hosts: list[str]):
    context = browser.new_context(viewport={'width': viewport['width'], 'height': viewport['height']},
                                  device_scale_factor=viewport['scale'])
    page = context.new_page()
    page.on('request', lambda request: hosts.append(urlparse(request.url).hostname))
    return context, page


def check_journey(browser, base: str, label: str, evidence: Path, results: dict) -> None:
    viewport = VIEWPORTS[label]
    hosts: list[str] = []
    context, page = new_page(browser, viewport, hosts)
    page.goto(base + '/index.html')
    expect(page.locator('#prompt')).to_have_value(EXAMPLE)
    page.screenshot(path=str(evidence / f'ui-{label}-initial.png'), full_page=True)
    results[label + '_no_overflow'] = page.evaluate(
        'document.documentElement.scrollWidth <= document.documentElement.clientWidth')

    page.fill('#prompt', '   ')
    page.click('#score-button')
    expect(page.locator('#prompt-error')).to_be_visible()
    results[label + '_blank_error'] = page.locator('#prompt-error').inner_text()
    page.screenshot(path=str(evidence / f'ui-{label}-blank-error.png'), full_page=True)

    page.click('#example-button')
    expect(page.locator('#prompt')).to_have_value(EXAMPLE)
    page.click('#score-button')
    expect(page.locator('#status')).to_contain_text('MB', timeout=300_000)
    page.screenshot(path=str(evidence / f'ui-{label}-loading.png'), full_page=True)
    expect(page.locator('#results tr')).to_have_count(17, timeout=600_000)
    expect(page.locator('#results-area')).to_be_visible()
    page.screenshot(path=str(evidence / f'ui-{label}-results.png'), full_page=True)

    shown = {row.locator('th').inner_text(): float(row.locator('td').inner_text())
             for row in page.locator('#results tr').all()}
    python = expected_example()
    results[label + '_scores_match_python'] = all(abs(shown[name] - python[name]) < 1e-9 for name in python)
    results[label + '_score_names'] = len(shown)
    values = [float(v) for v in page.locator('#results td').all_inner_texts()]
    results[label + '_sorted_by_score'] = values == sorted(values, reverse=True)
    results[label + '_two_decimal_text'] = all(
        len(text.split('.')[-1]) == 2 for text in page.locator('#results td').all_inner_texts())

    page.select_option('#sort', 'name')
    names = page.locator('#results th').all_inner_texts()
    results[label + '_sorted_by_name'] = names == sorted(names)

    page.fill('#prompt', EXAMPLE + ' Add more.')
    expect(page.locator('#stale-note')).to_be_visible()
    page.fill('#prompt', EXAMPLE)
    expect(page.locator('#stale-note')).to_be_hidden()

    page.click('#clear-button')
    expect(page.locator('#results-area')).to_be_hidden()
    expect(page.locator('#empty')).to_be_visible()
    results[label + '_cleared'] = page.locator('#prompt').input_value() == ''
    context.close()

    error_hosts: list[str] = []
    context, page = new_page(browser, viewport, error_hosts)
    page.route(MODEL_FILE, lambda route: route.fulfill(status=500, body='unavailable'))
    page.goto(base + '/index.html')
    page.click('#score-button')
    expect(page.locator('#error')).to_be_visible(timeout=120_000)
    results[label + '_error_message'] = page.locator('#error').inner_text()
    page.screenshot(path=str(evidence / f'ui-{label}-error.png'), full_page=True)
    page.unroute(MODEL_FILE)
    page.click('#score-button')
    expect(page.locator('#results tr')).to_have_count(17, timeout=600_000)
    results[label + '_recovers_after_error'] = True
    context.close()

    results[label + '_hosts'] = sorted(set(hosts) | set(error_hosts))


def main() -> None:
    evidence = Path(sys.argv[1])
    evidence.mkdir(parents=True, exist_ok=True)
    server = serve()
    base = f'http://127.0.0.1:{server.server_address[1]}'
    results: dict = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, args=['--no-sandbox'])
        for label in VIEWPORTS:
            check_journey(browser, base, label, evidence, results)
        browser.close()
    server.shutdown()
    hosts = set()
    for label in VIEWPORTS:
        hosts.update(results[label + '_hosts'])
    results['third_party_hosts'] = sorted(hosts - {'127.0.0.1'})
    (evidence / 'ui-check.json').write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
