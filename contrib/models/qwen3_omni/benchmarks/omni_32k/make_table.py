"""Markdown table of a bench_audio.py matrix: one row per (case, concurrency).
usage: python make_table.py RESULTS_DIR [CASE ...]   (RESULTS_DIR/CASE/cC.summary.json)"""

import json
import os
import sys

CASES = [
    "text_short", "text_long", "audio_short", "audio_long", "image_small", "image_large",
    "video_short", "video_mid", "video_long", "aiv_short", "aiv_long",
]  # fmt: skip


def main() -> None:
    root = sys.argv[1]
    cases = sys.argv[2:] or CASES
    print(
        "| 输入 | C | 请求 | prompt tok | out tok | TTFT P50 / P90 ms | TPOT P50 / P90 ms "
        "| TTFA P50 / P90 ms | E2E P50 s | RTF P50 / P90 | 音频 s/s |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for case in cases:
        for c in range(1, 17):
            path = f"{root}/{case}/c{c}.summary.json"
            if not os.path.exists(path):
                continue
            s = json.load(open(path))

            def g(k, q="p50", s=s):
                return s.get(k, {}).get(q, 0)

            print(
                f"| {case} | {c} | {s['ok']}/{s['requests']} | {g('prompt_tokens', 'mean'):.0f} "
                f"| {g('completion_tokens', 'mean'):.0f} "
                f"| {g('ttft_ms'):.0f} / {g('ttft_ms', 'p90'):.0f} "
                f"| {g('tpot_ms'):.1f} / {g('tpot_ms', 'p90'):.1f} "
                f"| {g('ttfa_ms'):.0f} / {g('ttfa_ms', 'p90'):.0f} | {g('e2e_s'):.1f} "
                f"| {g('rtf'):.3f} / {g('rtf', 'p90'):.3f} | {s.get('audio_s_per_s', 0):.1f} |"
            )


if __name__ == "__main__":
    main()
