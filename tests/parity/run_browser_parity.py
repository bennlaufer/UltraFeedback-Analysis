#!/usr/bin/env python3
"""Run the browser scorer against the frozen Python fixtures in installed Chrome.

Serves the repository over plain HTTP (no COOP or COEP headers, as GitHub Pages
does), opens browser_parity.html, and records every request's host and size, so
the same run also checks for third-party requests and measures transfer.
Needs playwright (pip install playwright) and Google Chrome.
"""

from __future__ import annotations

import functools
import http.server
import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
PAGE = '/tests/parity/browser_parity.html'


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def serve() -> http.server.ThreadingHTTPServer:
    handler = functools.partial(QuietHandler, directory=str(ROOT))
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    server = serve()
    base = f'http://127.0.0.1:{server.server_address[1]}'
    transfers = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, args=['--no-sandbox'])
        page = browser.new_page()

        def on_finished(request):
            sizes = request.sizes()
            size = sizes['responseBodySize'] + sizes['responseHeadersSize']
            transfers.append({'url': request.url, 'host': urlparse(request.url).hostname, 'bytes': size})

        page.on('requestfinished', on_finished)
        started = time.time()
        page.goto(base + PAGE)
        page.wait_for_function('window.__parity && window.__parity.done', timeout=900_000)
        wall_ms = (time.time() - started) * 1000
        isolation = page.evaluate('({isolated: crossOriginIsolated, sab: typeof SharedArrayBuffer})')
        report = page.evaluate('window.__parity.report')
        browser.close()
    server.shutdown()

    hosts = sorted({t['host'] for t in transfers})
    total_bytes = sum(t['bytes'] for t in transfers)
    cases = report['cases']
    scored = [c for c in cases if 'maxPredictionGap' in c]
    summary = {
        'error': report['error'],
        'isolation': isolation,
        'wall_ms': round(wall_ms),
        'load_ms': round(report['loadMs']),
        'hosts': hosts,
        'transfer_bytes': total_bytes,
        'cases_scored': len(scored),
        'cases_blank': len(cases) - len(scored),
        'blank_agree': all(c.get('blankAgrees', True) for c in cases if 'blankAgrees' in c),
        'counts_exact': sum(c['countsExact'] for c in scored),
        'token_ids_exact': sum(c['tokenIdsExact'] for c in scored),
        'max_word_gap': max((c['wordGap'] for c in scored), default=None),
        'max_embedding_gap': max((c['embeddingGap'] for c in scored), default=None),
        'max_prediction_gap': max((c['maxPredictionGap'] for c in scored), default=None),
        'two_decimal_differences': sum(c['twoDecimalDifferences'] for c in scored),
        'codepoint_blocks': report['codepointBlocks'],
        'mismatched_codepoint_blocks': report['mismatchedCodepointBlocks'],
    }
    worst = max(scored, key=lambda c: c['maxPredictionGap'], default=None)
    summary['worst_case'] = worst and {k: worst[k] for k in ('id', 'maxPredictionGap', 'worstModel', 'tokenCount')}
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if out:
        out.write_text(json.dumps({'summary': summary, 'cases': cases, 'transfers': transfers}, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
