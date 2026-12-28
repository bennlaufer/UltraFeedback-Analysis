#!/usr/bin/env python3
"""Time the first (cold) and repeat (warm) score in Chrome under several network and CPU profiles.

Serves docs/ over plain HTTP and records, per profile, the time from pressing Score prompt
to the results table, the total bytes transferred and the scoring time shown on the page.
Usage: measure_speed.py <output json>
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from run_ui_check import CHROME, EXAMPLE, serve

PROFILES = [
    {'name': 'desktop-unthrottled', 'viewport': {'width': 1280, 'height': 900}, 'cpu': 1, 'network': None},
    {'name': 'phone-4g-emulated', 'viewport': {'width': 390, 'height': 844}, 'cpu': 4,
     'network': {'offline': False, 'latency': 70, 'downloadThroughput': 1_500_000, 'uploadThroughput': 625_000}},
    {'name': 'phone-3g-emulated', 'viewport': {'width': 390, 'height': 844}, 'cpu': 4,
     'network': {'offline': False, 'latency': 300, 'downloadThroughput': 200_000, 'uploadThroughput': 93_750}},
]


def run_profile(browser, base: str, profile: dict) -> dict:
    context = browser.new_context(viewport=profile['viewport'])
    page = context.new_page()
    cdp = context.new_cdp_session(page)
    cdp.send('Network.enable')
    if profile['network']:
        cdp.send('Network.emulateNetworkConditions', profile['network'])
    if profile['cpu'] > 1:
        cdp.send('Emulation.setCPUThrottlingRate', {'rate': profile['cpu']})

    page.goto(base + '/index.html')
    page.fill('#prompt', EXAMPLE)
    started = time.perf_counter()
    page.click('#score-button')
    expect(page.locator('#results tr')).to_have_count(17, timeout=900_000)
    cold_s = time.perf_counter() - started
    cold_scored_ms = page.inner_text('#timing')

    page.fill('#prompt', EXAMPLE + ' Again.')
    page.fill('#prompt', EXAMPLE)
    started = time.perf_counter()
    page.click('#score-button')
    page.wait_for_function(
        "() => document.querySelector('#timing').textContent.startsWith('Scored')")
    warm_s = time.perf_counter() - started
    warm_scored_ms = page.inner_text('#timing')

    context.close()
    return {'profile': profile['name'], 'cold_to_results_s': round(cold_s, 2),
            'cold_page_says': cold_scored_ms, 'warm_to_results_s': round(warm_s, 3),
            'warm_page_says': warm_scored_ms}


def main() -> None:
    server = serve()
    base = f'http://127.0.0.1:{server.server_address[1]}'
    out = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, args=['--no-sandbox'])
        for profile in PROFILES:
            out.append(run_profile(browser, base, profile))
            print(json.dumps(out[-1], ensure_ascii=False), flush=True)
        browser.close()
    server.shutdown()
    Path(sys.argv[1]).write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
