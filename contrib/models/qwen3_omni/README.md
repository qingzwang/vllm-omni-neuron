# Contrib Model: Qwen3-Omni-30B-A3B-Instruct (speech / text in, text + streamed speech out)

[Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) with
vLLM-Omni and the `vllm-omni-neuron` plugin, served through the OpenAI-compatible server: text
and audio input (plus image and video input with text output), streamed text and speech output. It runs either on one Trainium2 chip
(`trn2.3xlarge`, 4 logical NeuronCores at LNC=2, up to 4 concurrent requests) or on two chips,
with the speech stages on the second one (up to 16 concurrent requests). See
[PERFORMANCE.md](PERFORMANCE.md) for the full measurements.

> **Note:** This is a community contribution and may have limited testing or
> performance optimization compared to the officially supported models. The
> compatibility matrix below records what was tested.

## Design

vLLM-Omni's `qwen3_omni_moe` topology runs the thinker, the talker and code2wav as three stages
in separate processes. A NeuronCore belongs to one process, so on one chip this package runs
all of them co-located on the same 4 workers, as one stage (the plugin's
`qwen3_omni_moe_neuron` topology):

| Component | Implementation |
|---|---|
| Audio encoder | `vllm_neuron`'s Qwen3-ASR Neuron encoder at Omni sizes, 128-token blocks, buckets of 1 / 4 / 8 / 16 blocks; with a vision tower it is a second encoder (`audio_encoder_neuron_config`, compiled and warmed up by the worker), its output zero-padded to the vision tower's deepstack row width |
| Vision encoder | `vllm_neuron`'s Qwen3-VL vision tower (same architecture, Omni weight names), DP over the 4 cores, frames packed into 512 / 1024 / 2048-patch attention blocks (`encoder_graph_shapes`); Omni M-RoPE positions, including audio interleaved with video (`use_audio_in_video`) |
| Video decoding | a `pyav` video loader (`src/video_loader.py`): the same frames as vLLM's `opencv` loader, decoded with FFmpeg frame threading |
| Thinker prefill | TP4 attention, EP4 routed experts with an NKI W8A16 MoE kernel (`src/kernels/moe_prefill.py`): FP8 weights used directly by the PE, 128-token blocks split over the two cores, token-to-expert slot mapping built in the kernel |
| Thinker decode | one NKI kernel for all 48 layers (`src/kernels/thinker_decode_megakernel.py`): residual stream resident in SBUF, SBUF all-gather reductions, next-layer weight prefetch, EP MoE with static expert slots (`src/kernels/ep_moe_v3.py`) |
| Talker + code predictor | one compiled frame graph (codebook-0 pick, 15 code-predictor steps, 1 talker step), paged KV, sessions batched in buckets of 1 / 4 (/ 8 / 16 on two chips) (`src/speech.py`) |
| Code2Wav | the Hugging Face module under `torch.compile`, streamed: a 2-frame first chunk, then 23 new frames plus 25 frames of left context per call |

- Routed experts are quantized to FP8 e4m3 at load time with per-output-channel scales; the
  activations stay bf16 (W8A16).
- Decode outputs do not depend on the batch composition: greedy answers are identical at
  concurrency 1 and 4.
- The worker (`src/serving.py`) runs a few talker frames after each thinker step, and fewer
  while other requests are still decoding, so speech does not starve the text streams.

## Usage

The `qwen3_omni_moe_neuron` pipeline topology is registered by the plugin
(`vllm_omni_neuron/diffusion/pipeline_topologies.py`). Install this package from the
repository root; its entry points register the thinker with the vLLM Neuron runner and the
frontend glue in every process:

```bash
pip install contrib/models/qwen3_omni
```

Serve the model:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
    --deploy-config contrib/models/qwen3_omni/configs/qwen3_omni_neuron.yaml \
    --stage-init-timeout 7200 --init-timeout 7200 --port 8000
```

The first start compiles the thinker and the speech graphs (about 10 minutes); later starts
read the compile cache. Then send a chat request with `client.py`:

```bash
python contrib/models/qwen3_omni/client.py "What is the capital of France?"              # streamed text + speech
python contrib/models/qwen3_omni/client.py --audio question.wav --out answer.wav         # spoken question
python contrib/models/qwen3_omni/client.py --audio clip.wav --text-only "Summarize this."
```

Or any OpenAI client: `POST /v1/chat/completions` with `"modalities": ["text", "audio"]` and
`input_audio` content parts.

### Two chips

`configs/qwen3_omni_neuron_split.yaml` serves up to 16 concurrent requests on two chips (for
example cards 0 and 1 of a `trn2.48xlarge`). The thinker runs in vLLM on logical cores 0-3. The
talker, code predictor and code2wav run on cores 4-7 in a speech server (`src/speech_remote.py`),
which the thinker's worker drives over a local socket. Start the speech server first:

```bash
python -m qwen3_omni_neuron.speech_remote --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --devices 4,5,6,7 --port 29655 \
    --deploy-config contrib/models/qwen3_omni/configs/qwen3_omni_neuron_split.yaml
NEURON_VISIBLE_DEVICES=0-3 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
    --deploy-config contrib/models/qwen3_omni/configs/qwen3_omni_neuron_split.yaml \
    --stage-init-timeout 7200 --init-timeout 7200 --port 8000
```

Use `NEURON_VISIBLE_DEVICES`, not `NEURON_RT_VISIBLE_CORES`, to keep the two engines apart. To run
several deployments on one host, give each its own cores, speech server `--port` and
`--dist-port`, and change `remote:` in a copy of the config to match.

### Options

There are no tuning switches: the code runs the fastest measured configuration (FP8 W8A16
routed experts, `moe_prefill.py` for prefill, the decode megakernel, a 2-frame first audio
chunk). The deployment is chosen by the config file: `qwen3_omni_neuron.yaml` (one chip, up to 4
concurrent requests) or `qwen3_omni_neuron_split.yaml` (two chips, up to 16).

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM 0.32, vLLM-Omni 0.32, plugin 0.32.0.0.3.0) | 2.33 and earlier |
| ---------------------- | ----------------------------------------------------- | ---------------- |
| Trn3                   | Not tested                                            | Not tested       |
| Trn2 (`trn2.3xlarge`)  | Working                                               | Not tested       |
| Trn2 (`trn2.48xlarge`, two chips, `qwen3_omni_neuron_split.yaml`) | Working     | Not tested       |

### Performance

Chinese multi-turn conversations with one spoken user turn each (prompts of 1.1-1.5k tokens),
greedy, no prefix cache, streamed text and speech. P50 values; [PERFORMANCE.md](PERFORMANCE.md)
has mean / P50 / P90 / P99 for every metric and the prefill and accuracy measurements.

One chip (`trn2.3xlarge`, `qwen3_omni_neuron.yaml`):

| Concurrency | TTFT | TPOT | First audio | End to end | RTF (P50 / P99) | Requests/s |
|---|---|---|---|---|---|---|
| 1 | 159 ms | 26.3 ms | 219 ms | 3.6 s | 0.26 / 0.29 | 0.23 |
| 2 | 292 ms | 48.9 ms | 399 ms | 5.6 s | 0.41 / 0.51 | 0.30 |
| 3 | 231 ms | 62.3 ms | 376 ms | 7.2 s | 0.51 / 0.60 | 0.35 |
| 4 | 260 ms | 65.3 ms | 426 ms | 7.7 s | 0.54 / 0.69 | 0.44 |

40 conversations per level. Time to first token and first audio vary by about ±100 ms between
runs at concurrency 2-4, where prefill and decode share the cores.

Two chips (`trn2.48xlarge`, `qwen3_omni_neuron_split.yaml`), 15 minutes per concurrency level:

| Concurrency | TTFT | TPOT | First audio | End to end | RTF (P50 / P99) | Requests/s |
|---|---|---|---|---|---|---|
| 1 | 148 ms | 16.4 ms | 216 ms | 3.0 s | 0.22 / 0.24 | 0.27 |
| 2 | 151 ms | 16.2 ms | 280 ms | 3.9 s | 0.29 / 0.32 | 0.34 |
| 4 | 153 ms | 19.6 ms | 303 ms | 4.5 s | 0.33 / 0.38 | 0.66 |
| 8 | 155 ms | 22.1 ms | 343 ms | 6.8 s | 0.48 / 0.56 | 0.84 |
| 12 | 157 ms | 22.5 ms | 395 ms | 9.7 s | 0.68 / 0.80 | 0.80 |
| 16 | 155 ms | 23.5 ms | 406 ms | 10.9 s | 0.75 / 0.96 | 1.02 |

### 32k context and thinker-only configs

| Config | What it serves |
|---|---|
| `qwen3_omni_neuron_split_32k.yaml` | Two chips, text + speech output, `max_model_len` 32768, FP8 KV for the thinker and the talker, up to 8 concurrent requests of text, audio, image or video (tested up to 120 s, with or without its audio track) |
| `qwen3_omni_neuron_thinker_32k.yaml` | One chip, text output only (talker disabled), 32768 context, bf16 KV cache, up to 8 concurrent requests |
| `qwen3_omni_neuron_thinker_32k_fp8kv.yaml` | Same with an FP8 (e4m3) KV cache, up to 16 concurrent requests |

The scheduler reserves a full `max_model_len` of KV cache per sequence, so concurrency is bounded
by the KV pool; a bf16 pool for 16 x 32768 tokens does not fit next to the weights on one chip.

Thinker only (text output) with `qwen3_omni_neuron_thinker_32k_fp8kv.yaml`: one chip, FP8 KV,
16 concurrent requests, 600 output tokens each.

| Input | Mean prompt | Output tok/s | TTFT P50 / P90 | TPOT P50 / P90 |
|---|---|---|---|---|
| Audio clip + text, 6k-10k tokens | 8006 | 297 | 5.27 / 9.44 s | 45.1 / 51.4 ms |
| Video, 1 fps, <= 640x360 | 576 | 477 | 843 / 1588 ms | 32.1 / 33.6 ms |
| Video + its audio track | 740 | 447 | 964 / 1817 ms | 33.8 / 36.8 ms |
| Image | 108 | 509 | 617 / 1037 ms | 30.4 / 31.2 ms |
| Video + its audio track + text, 6k-10k tokens | 7909 | 290 | 5.62 / 9.87 s | 45.7 / 52.5 ms |

Text + speech output with `qwen3_omni_neuron_split_32k.yaml` (two chips), single request,
P50:

| Input | Prompt tokens | TTFT | First audio | RTF |
|---|---|---|---|---|
| Text, short question | 14 | 48 ms | 117 ms | 0.21 |
| Audio, 5-30 s | 146 | 81 ms | 142 ms | 0.21 |
| Image | 108-230 | 84-103 ms | 145-168 ms | 0.21 |
| Video, 5-30 s 240p | 434 | 163 ms | 244 ms | 0.21 |
| Same, with its audio track | 562 | 209 ms | 309 ms | 0.21 |
| Audio, 120 s | 1585 | 210 ms | 314 ms | 0.21 |
| Text, ~8k tokens | 7726 | 508 ms | 645 ms | 0.22 |
| Video, 11-57 s ~720p | 3436 | 580 ms | 734 ms | 0.22 |
| Video, 120 s ~720p | 13117 | 2.37 s | 2.54 s | 0.25 |
| Same, with its audio track | 14681 | 2.68 s | 2.88 s | 0.28 |

Concurrency 1-8 for every input:
[benchmarks/omni_32k/REPORT_zh.md](benchmarks/omni_32k/REPORT_zh.md) (Chinese). Prefills run one
per engine step, so long prompts queue at higher concurrency (120 s video at 8 concurrent:
first audio P50 4.5 s, P90 10.8 s).

Method, all concurrency levels and the accuracy checks (Chinese):
[benchmarks/audio_thinker/REPORT_zh.md](benchmarks/audio_thinker/REPORT_zh.md) (audio, FP8 KV
quality) and [benchmarks/video_thinker/REPORT_zh.md](benchmarks/video_thinker/REPORT_zh.md)
(video and image).

## Example Checkpoints

- <https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct>

## Testing

Run the tests from the repository root with the package installed.

The integration test serves the model with `configs/qwen3_omni_neuron.yaml` and checks it
against Hugging Face transformers (bf16, CPU, greedy) recorded in
`test/integration/data/hf_reference.json`: the answers to three text prompts and the
transcription of a spoken question (`data/capital_of_france.wav`, speech from the reference
talker) must equal the reference. It also checks that the model's transcription of its own
spoken answer contains the answer, that greedy answers are identical when requests run alone
or four at a time, and that audio above the encoder limit is rejected with HTTP 400 while the
server keeps serving:

```bash
QWEN3_OMNI_MODEL_PATH=/path/to/Qwen3-Omni-30B-A3B-Instruct \
    python -m pytest contrib/models/qwen3_omni/test/integration/test_model.py -v -s
```

Set `QWEN3_OMNI_SERVER_URL=http://127.0.0.1:8000` to test a running server instead of
starting one.

### Unit test

```bash
VLLM_NEURON_CPU_MODE=1 QWEN3_OMNI_MODEL_PATH=/path/to/Qwen3-Omni-30B-A3B-Instruct \
    python -m pytest contrib/models/qwen3_omni/test/unit/ -v
```

## Known Limitations

- Tested on `trn2.3xlarge` (TP4 / EP4 over 4 logical NeuronCores, LNC=2) and on two chips of a
  `trn2.48xlarge`.
- At most 4 concurrent requests on one chip (`max_num_seqs: 4`; the talker batches up to 4
  sessions), 16 on two chips, 8 with the two-chip 32k config.
- Audio input is limited to about 96 s per request (1404 encoder tokens) with the 4k configs and
  about 144 s with `qwen3_omni_neuron_split_32k.yaml` (20 encoder blocks); longer inputs are
  rejected with HTTP 400.
- The prefix cache is off (`enable_prefix_caching: false`): the talker reads the thinker's
  hidden states captured during prefill.
- Preempted requests fail instead of being recomputed: the talker state cannot be rebuilt from
  the token stream.
