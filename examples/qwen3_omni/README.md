# Qwen3-Omni-30B-A3B-Instruct (speech in, text + speech out)

Serves [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)
on one `trn2.3xlarge` (4 logical NeuronCores at LNC=2) through the vLLM-Omni OpenAI server.
Text and audio input, streamed text and speech output (vision input is not wired yet).

## Layout

All stages are co-located on the same 4 workers (pipeline `qwen3_omni_moe_neuron`):

| Component | Placement / implementation |
|---|---|
| Audio encoder | Qwen3-ASR Neuron encoder at Omni sizes, 128-token blocks, buckets of 1/4/8/16 blocks |
| Thinker prefill | TP4 attention, EP4 experts (nkilib `moe_cte`, FP8 W8A16 `shard_on_I`) |
| Thinker decode | one NKI megakernel for all 48 layers (`kernels/qwen3_omni/thinker_decode_megakernel.py`): SBUF-resident residual stream, SBUF all-gather reductions, next-layer weight prefetch, MoE v3 with FP8 experts |
| Talker + code predictor | one fused frame graph (CB0 pick + 15 code-predictor steps + 1 talker step), paged KV, up to 4 sessions batched |
| Code2Wav | HF module under `torch.compile`, streamed in 25-frame chunks (first chunk 2 frames) |

Routed experts are quantized to FP8 e4m3 with per-output-channel scales at load time; the
activations stay bf16. Decode outputs do not depend on the batch composition (greedy outputs are
identical at concurrency 1 and 4; `batch_invariance.py` checks it).

## Run

```bash
vllm serve /path/to/Qwen3-Omni-30B-A3B-Instruct --omni \
    --deploy-config examples/qwen3_omni/qwen3_omni_neuron.yaml \
    --stage-init-timeout 7200 --init-timeout 7200 --port 8000
```

The first start compiles the thinker and the speech graphs (about 10 minutes); later starts read
the compilation cache.

```bash
python examples/qwen3_omni/client.py "What is the capital of France?"          # text + speech, streamed
python examples/qwen3_omni/client.py --audio question.wav --out answer.wav     # spoken question
```

Audio input is limited to about 96 s per request (1404 encoder tokens); longer inputs are
rejected with HTTP 400.

## Performance

Chinese multi-turn conversations with one spoken user turn each (prompts of 1.1-1.5k tokens),
greedy, no prefix cache, 40 requests per concurrency level, P50:

| Concurrency | TTFT | TPOT | First audio | E2E | RTF | Requests/s |
|---|---|---|---|---|---|---|
| 1 | 342 ms | 28 ms | 417 ms | 4.3 s | 0.30 | 0.20 |
| 2 | 468 ms | 55 ms | 599 ms | 7.0 s | 0.48 | 0.25 |
| 3 | 469 ms | 71 ms | 729 ms | 8.5 s | 0.61 | 0.29 |
| 4 | 492 ms | 83 ms | 676 ms | 9.8 s | 0.68 | 0.34 |

Thinker decode alone: 7.7 ms/step at batch 1, 11.3 ms/step at batch 4.

## Options (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `QWEN3_OMNI_FP8` | `1` | FP8 routed experts (0 = bf16) |
| `QWEN3_OMNI_MK_MOE` | `3` | decode MoE kernel: 3 = v3, 2 = v2 (then `QWEN3_OMNI_MK_SBUF=0`) |
| `QWEN3_OMNI_MK_SBUF` | `1` | SBUF-resident decode data flow (v3 only) |
| `QWEN3_OMNI_MK_PREFETCH` | `1` | prefetch the next layer's attention weights |
| `QWEN3_OMNI_FIRST_CHUNK` | `2` | first audio chunk in codec frames (80 ms each); vLLM-Omni's GPU config uses 4 (+40 to +210 ms first-audio latency here) |
| `QWEN3_OMNI_AUDIO_CLIPS_PER_STEP` | `4` | audio clips that can share one encoder step (one block of slack is reserved per clip) |
| `QWEN3_OMNI_DECODE_MEGAKERNEL` | `1` | 0 = per-layer decode path |
