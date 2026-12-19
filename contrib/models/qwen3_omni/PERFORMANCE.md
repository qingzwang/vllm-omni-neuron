# Qwen3-Omni-30B-A3B-Instruct on Trainium2: performance

Latency and throughput of this package serving Qwen3-Omni-30B-A3B-Instruct with streamed text
and speech output. The thinker prefill MoE kernel and how it was validated are described at the
end.

## Workload

- Chinese multi-turn conversations, each ending in one spoken user turn. Prompts are about
  1.1-1.5k tokens, including the encoded audio.
- Output is the text answer plus streamed speech (voice Ethan).
- Greedy decoding, `max_tokens` 1024, no prefix cache.
- Each request is one streaming `POST /v1/chat/completions` with `"modalities": ["text", "audio"]`.
- Metrics, per request:
  - **TTFT**: time to the first text token.
  - **TPOT**: mean interval between text tokens.
  - **TTFA**: time to the first audio chunk.
  - **End to end**: time to the last chunk.
  - **RTF**: end to end divided by the duration of the generated speech. Below 1 means speech is
    generated faster than it plays.

## Two chips (`trn2.48xlarge`, `configs/qwen3_omni_neuron_split.yaml`), concurrency 1-16

The deployment uses two chips:
- The thinker runs TP4 / EP4 on cores 0-3 (chip 0).
- The talker, code predictor and code2wav run TP4 on cores 4-7 (chip 1) as the speech server
  (`src/speech_remote.py`).

How the numbers were taken:
- Each concurrency level ran for 15 minutes, with N clients sending back to back.
- Requests cycled through 3,430 conversations, starting at a different offset for each level.
- Four deployments ran at the same time on separate chips of one `trn2.48xlarge`, sharing only
  the host CPU. Each ran four of the levels, and all of them started measuring together, after
  every deployment had finished compiling.
- Every request succeeded.

Mean reply length varies between levels (17-23 s of speech), so requests per second depends on
which conversations a level drew. The "audio seconds generated per second" column compares
throughput independently of reply length.

| Concurrency | Requests (ok / total) | Requests/s | Audio seconds generated per second | Mean reply audio (s) |
|---|---|---|---|---|
| 1 | 246/246 | 0.27 | 4.6 | 17.1 |
| 2 | 309/309 | 0.34 | 7.0 | 20.5 |
| 3 | 462/462 | 0.51 | 9.7 | 18.9 |
| 4 | 596/596 | 0.66 | 12.2 | 18.5 |
| 5 | 489/489 | 0.53 | 12.1 | 22.7 |
| 6 | 609/609 | 0.66 | 13.5 | 20.5 |
| 7 | 671/671 | 0.74 | 15.1 | 20.4 |
| 8 | 769/769 | 0.84 | 16.7 | 19.8 |
| 9 | 672/672 | 0.73 | 14.9 | 20.5 |
| 10 | 694/694 | 0.76 | 15.5 | 20.4 |
| 11 | 765/765 | 0.85 | 16.4 | 19.4 |
| 12 | 737/737 | 0.80 | 17.3 | 21.7 |
| 13 | 822/822 | 0.89 | 18.3 | 20.5 |
| 14 | 912/912 | 1.00 | 19.0 | 18.9 |
| 15 | 858/858 | 0.93 | 19.9 | 21.4 |
| 16 | 940/940 | 1.02 | 21.2 | 20.8 |

**Time to first token (ms)**

| Concurrency | mean | p50 | p90 | p99 |
|---|---|---|---|---|
| 1 | 149 | 148 | 157 | 161 |
| 2 | 154 | 151 | 163 | 173 |
| 3 | 158 | 154 | 167 | 313 |
| 4 | 160 | 153 | 166 | 330 |
| 5 | 162 | 154 | 169 | 347 |
| 6 | 163 | 153 | 168 | 346 |
| 7 | 168 | 154 | 170 | 363 |
| 8 | 173 | 155 | 174 | 357 |
| 9 | 173 | 155 | 172 | 509 |
| 10 | 182 | 155 | 185 | 532 |
| 11 | 177 | 155 | 172 | 542 |
| 12 | 187 | 157 | 180 | 871 |
| 13 | 185 | 157 | 174 | 883 |
| 14 | 187 | 157 | 178 | 853 |
| 15 | 193 | 157 | 180 | 1099 |
| 16 | 191 | 155 | 180 | 1218 |

**Time per output text token (ms)**

| Concurrency | mean | p50 | p90 | p99 |
|---|---|---|---|---|
| 1 | 16.5 | 16.4 | 16.8 | 17.2 |
| 2 | 17.3 | 16.2 | 20.7 | 24.5 |
| 3 | 19.5 | 19.0 | 23.8 | 30.1 |
| 4 | 19.9 | 19.6 | 24.7 | 28.9 |
| 5 | 21.4 | 20.9 | 27.1 | 34.5 |
| 6 | 21.3 | 20.8 | 26.6 | 34.1 |
| 7 | 22.5 | 21.6 | 28.6 | 41.5 |
| 8 | 23.1 | 22.1 | 28.8 | 46.0 |
| 9 | 23.1 | 21.8 | 30.3 | 44.4 |
| 10 | 23.5 | 21.8 | 31.0 | 51.5 |
| 11 | 23.2 | 22.4 | 29.6 | 46.0 |
| 12 | 23.5 | 22.5 | 30.8 | 41.5 |
| 13 | 23.3 | 22.4 | 29.0 | 47.2 |
| 14 | 24.0 | 23.0 | 30.6 | 52.0 |
| 15 | 24.3 | 23.3 | 31.7 | 46.0 |
| 16 | 24.7 | 23.5 | 31.0 | 58.0 |

**Time to first audio (ms)**

| Concurrency | mean | p50 | p90 | p99 |
|---|---|---|---|---|
| 1 | 222 | 216 | 242 | 255 |
| 2 | 285 | 280 | 312 | 412 |
| 3 | 300 | 294 | 331 | 435 |
| 4 | 309 | 303 | 344 | 488 |
| 5 | 335 | 327 | 374 | 520 |
| 6 | 341 | 329 | 389 | 537 |
| 7 | 354 | 342 | 397 | 567 |
| 8 | 362 | 343 | 422 | 583 |
| 9 | 386 | 363 | 441 | 713 |
| 10 | 408 | 382 | 503 | 761 |
| 11 | 409 | 387 | 483 | 804 |
| 12 | 422 | 395 | 518 | 1054 |
| 13 | 429 | 401 | 515 | 1074 |
| 14 | 438 | 409 | 525 | 1036 |
| 15 | 449 | 412 | 534 | 1284 |
| 16 | 438 | 406 | 518 | 1398 |

**End to end (s)**

| Concurrency | mean | p50 | p90 | p99 |
|---|---|---|---|---|
| 1 | 3.70 | 2.98 | 4.60 | 20.39 |
| 2 | 5.83 | 3.90 | 14.61 | 27.48 |
| 3 | 5.86 | 4.40 | 7.89 | 30.18 |
| 4 | 6.06 | 4.46 | 8.22 | 31.43 |
| 5 | 9.27 | 6.33 | 22.80 | 41.07 |
| 6 | 8.96 | 6.29 | 22.09 | 43.84 |
| 7 | 9.42 | 6.48 | 24.04 | 46.67 |
| 8 | 9.43 | 6.85 | 20.26 | 45.52 |
| 9 | 12.19 | 8.42 | 31.48 | 58.18 |
| 10 | 13.07 | 9.07 | 32.14 | 65.11 |
| 11 | 12.98 | 9.12 | 29.42 | 62.56 |
| 12 | 14.81 | 9.73 | 37.58 | 69.02 |
| 13 | 14.37 | 10.35 | 33.18 | 67.28 |
| 14 | 13.86 | 9.66 | 27.49 | 71.31 |
| 15 | 15.95 | 9.90 | 40.71 | 73.29 |
| 16 | 15.46 | 10.94 | 37.87 | 73.44 |

**Real-time factor (end to end / audio duration)**

| Concurrency | mean | p50 | p90 | p99 |
|---|---|---|---|---|
| 1 | 0.221 | 0.220 | 0.231 | 0.242 |
| 2 | 0.290 | 0.288 | 0.304 | 0.321 |
| 3 | 0.316 | 0.311 | 0.336 | 0.370 |
| 4 | 0.334 | 0.331 | 0.354 | 0.376 |
| 5 | 0.414 | 0.409 | 0.438 | 0.462 |
| 6 | 0.445 | 0.442 | 0.469 | 0.497 |
| 7 | 0.470 | 0.466 | 0.498 | 0.526 |
| 8 | 0.485 | 0.479 | 0.514 | 0.556 |
| 9 | 0.600 | 0.591 | 0.646 | 0.680 |
| 10 | 0.654 | 0.640 | 0.713 | 0.746 |
| 11 | 0.681 | 0.666 | 0.746 | 0.782 |
| 12 | 0.696 | 0.683 | 0.761 | 0.799 |
| 13 | 0.718 | 0.700 | 0.788 | 0.821 |
| 14 | 0.750 | 0.734 | 0.812 | 0.853 |
| 15 | 0.766 | 0.754 | 0.832 | 0.862 |
| 16 | 0.762 | 0.749 | 0.825 | 0.955 |

Observations:

- TTFT stays at 148-157 ms P50 at every level. Its P99 grows with concurrency, reaching 1.2 s at
  16, because a new request's prefill waits behind the prefills already queued.
- RTF P99 stays below 1 up to 16 concurrent requests, so no stream falls behind playback.
- RTF steps up at concurrency 5 and 9. These are the batch bucket boundaries (`num_seqs_buckets`
  and talker `batch_buckets` are 1 / 4 / 8 / 16): 5 sessions run in the 8-row graphs, and 9 in
  the 16-row ones.

### Check after the multimodal / 32k changes

The tables above were measured at commit 659676f. These figures come from the current code
with the same config, the same conversations and the same per-level offsets, at 5 minutes per
level, on one deployment. All requests succeeded. P50 values:

| Concurrency | TTFT | TPOT | First audio (above / now) | RTF |
|---|---|---|---|---|
| 1 | 138 ms | 16 ms | 216 / 201 ms | 0.22 |
| 4 | 145 ms | 21 ms | 303 / 291 ms | 0.33 |
| 8 | 145 ms | 23 ms | 343 / 338 ms | 0.46 |

Image and video input, and the 32k context on two chips, are covered by
[benchmarks/omni_32k/REPORT_zh.md](benchmarks/omni_32k/REPORT_zh.md).

## One chip (`trn2.3xlarge`, `configs/qwen3_omni_neuron.yaml`), concurrency 1-4

The thinker, talker, code predictor and code2wav share the same 4 logical cores. Each level ran
40 conversations; values are P50:

| Concurrency | TTFT | TPOT | First audio | End to end | RTF (P50 / P99) | Requests/s |
|---|---|---|---|---|---|---|
| 1 | 159 ms | 26.3 ms | 219 ms | 3.6 s | 0.26 / 0.29 | 0.23 |
| 2 | 292 ms | 48.9 ms | 399 ms | 5.6 s | 0.41 / 0.51 | 0.30 |
| 3 | 231 ms | 62.3 ms | 376 ms | 7.2 s | 0.51 / 0.60 | 0.35 |
| 4 | 260 ms | 65.3 ms | 426 ms | 7.7 s | 0.54 / 0.69 | 0.44 |

Before the prefill MoE kernel (nkilib `moe_cte`), concurrency 1 was TTFT 349 ms / first audio
427 ms, and concurrency 4 was TTFT 500 ms / first audio 741 ms / 0.33 requests/s.

## Thinker prefill

Prefill of a 1.4k-token prompt, the 2048-token bucket, used to take about 300 ms, and almost all
of it was the routed-expert MoE. With the MoE removed, the rest of prefill takes 47 ms: attention,
norms and collectives.

nkilib's FP8 prefill MoE (`moe_cte` `shard_on_i`) was slow for three reasons:
- It upcasts every block's FP8 expert weights to bf16 on the vector engines.
- It runs every worst-case block, about 95 at 2048 tokens, of which about 32 hold tokens.
- It reduces each block across the two physical cores.

`src/kernels/moe_prefill.py` (`moe_prefill_w8m`, the FP8 default) replaces it:

- **W8A16 on the PE.** The FP8 weights are the moving operand of matmuls against bf16 token
  tiles. The per-output-channel scales are applied when PSUM is evicted, and the scale rows are
  broadcast on chip with a ones-vector matmul.
- **Blocks of 128 tokens.** An expert gets about 90 tokens at 1.4k, so this halves the padding of
  256-token blocks.
- **Blocks alternate between the two cores.** Each core accumulates its blocks into its own
  partial with DMA scatter read-modify-write (`dma_compute`, f32 add, one rounding). At the end
  the DMA engines add the two partials.
- **Static and dynamic blocks.** The first 32 blocks (16 for 128-token prompts) are unrolled, and
  each block's weights load while the previous block computes. The rest run in a dynamic loop
  with the same trip count on both cores, so no worst-case padding block is executed.
- **Slot mapping built inside the kernel.** GpSimd `nonzero_with_count` compacts each expert's
  routed tokens into a list, 8 experts per instruction. This replaces nkilib
  `build_blockwise_mapping`, whose two kernels added about 250 us of serial time per layer.

Prefill plus one token, in ms, by prompt length (thinker TP4 / EP4):

| Prefill MoE | 100 | 400 | 900 | 1400 | 1900 |
|---|---|---|---|---|---|
| nkilib `shard_on_i` | 109 | 154 | 301 | 296 | 297 |
| nkilib `shard_on_i_hybrid` (static + dynamic blocks) | 101 | 123 | 171 | 190 | 212 |
| `moe_prefill_w8`, mapping from `build_blockwise_mapping` | 47 | 63 | 115 | 130 | 145 |
| **`moe_prefill_w8m`** (default) | **42** | **57** | **102** | **118** | **134** |
| without the MoE (lower bound) | 16 | 20 | 43 | 47 | 47 |

The `moe_prefill_w8` / `w8m` rows were measured before accumulation was changed to round once
(f32 into the DMA add); that change adds about 1 ms per prefill.

Only `moe_prefill_w8m` is kept in the code; the other rows are from earlier revisions (the nkilib
paths are in git history before this file was added).

### Accuracy

The quantization is unchanged: FP8 experts with per-channel scales, bf16 activations and f32
PSUM accumulation. Only the order of the arithmetic differs. The new kernel was checked three ways:

- **One layer against an f32 NumPy reference.** Maximum relative error is 0.45-0.59% at 128,
  512 and 2048 tokens. nkilib's hybrid kernel gives 0.7%.
- **Integration test against Hugging Face transformers (bf16, CPU, greedy).** It passes 7/7:
  identical answers to the text prompts and to the spoken question, and batch invariance.
- **Greedy text on 100 test-set conversations against the same server with bf16 experts**
  (an option of earlier revisions, `QWEN3_OMNI_FP8=0`):

| Prefill MoE | Identical answers | Answers that differ from the first character | Median common prefix (characters) |
|---|---|---|---|
| nkilib `shard_on_i_hybrid` | 8% | 9 | 20 |
| `moe_prefill_w8`, bf16 rounding before the accumulation | 15% | 11 | 24 |
| `moe_prefill_w8m`, bf16 rounding before the accumulation | 15% | 11 | 24 |
| `moe_prefill_w8m`, f32 accumulation (current code) | 9% | 11 | 21 |

All FP8 paths diverge from bf16 early on these long multi-turn prompts. That divergence comes
from the FP8 quantization itself, since greedy decoding flips at near-tie tokens, so these
agreement rates (8-15%) do not rank the kernels: against the bf16-rounding `w8m` as the
reference, the current code and nkilib's hybrid kernel agree on 15% and 14%. The per-layer
error above and the integration test are the accuracy checks; with bf16 rounding before the
accumulation one greedy integration-test answer differed from Hugging Face's, with f32 none do.
`w8` and `w8m` produce identical text on all 100 conversations, and the current code produces
identical text to the revision before its option switches were removed.
