"""Markdown tables from res_*/c*.summary.json. usage: python make_tables.py DIR [DIR...]"""

import json
import os
import sys

for d in sys.argv[1:]:
    rows = []
    for c in (1, 2, 4, 8, 16):
        p = os.path.join(d, f"c{c}.summary.json")
        if os.path.exists(p):
            rows.append(json.load(open(p)))
    print(f"\n`{os.path.basename(d.rstrip('/'))}`\n")
    print(
        "| 并发 | 请求数 | 失败 | 输出 tok/s/卡 | 输入 tok/s | 请求/s | TTFT P50 | TTFT P90 | TPOT P50 | TPOT P90 | E2E P50 | 平均输入 token |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in rows:
        t, p = s["ttft_ms"], s["tpot_ms"]
        print(
            f"| {s['concurrency']} | {s['ok']} | {s['errors']} | {s['output_tok_s']:.1f} | {s['input_tok_s']:.1f} | {s['req_s']:.2f} | "
            f"{t['p50']:.0f} ms | {t['p90']:.0f} ms | {p['p50']:.1f} ms | {p['p90']:.1f} ms | {s['e2e_s']['p50']:.2f} s | {s['prompt_tokens']['mean']:.0f} |"
        )
    print("\n均值 / P99：\n")
    print("| 并发 | TTFT mean | TTFT P99 | TPOT mean | TPOT P99 | E2E mean | E2E P99 |")
    print("|---|---|---|---|---|---|---|")
    for s in rows:
        t, p, e = s["ttft_ms"], s["tpot_ms"], s["e2e_s"]
        print(
            f"| {s['concurrency']} | {t['mean']:.0f} ms | {t['p99']:.0f} ms | {p['mean']:.1f} ms | {p['p99']:.1f} ms | {e['mean']:.2f} s | {e['p99']:.2f} s |"
        )
