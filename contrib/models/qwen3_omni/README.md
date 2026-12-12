# Contrib Model: Qwen3-Omni-30B-A3B-Instruct (speech / text in, text + streamed speech out)

[Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) on one
`trn2.3xlarge` (4 logical NeuronCores at LNC=2) with vLLM-Omni and the `vllm-omni-neuron`
plugin, served through the OpenAI-compatible server: text and audio input, streamed text and
speech output.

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
| Audio encoder | `vllm_neuron`'s Qwen3-ASR Neuron encoder at Omni sizes, 128-token blocks, buckets of 1 / 4 / 8 / 16 blocks |
| Thinker prefill | TP4 attention, EP4 routed experts (nkilib `moe_cte`), FP8 experts |
| Thinker decode | one NKI kernel for all 48 layers (`src/kernels/thinker_decode_megakernel.py`): residual stream resident in SBUF, SBUF all-gather reductions, next-layer weight prefetch, EP MoE with static expert slots (`src/kernels/ep_moe_v3.py`) |
| Talker + code predictor | one compiled frame graph (codebook-0 pick, 15 code-predictor steps, 1 talker step), paged KV, up to 4 sessions batched (`src/speech.py`) |
| Code2Wav | the Hugging Face module under `torch.compile`, streamed in 25-frame chunks |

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

### Options (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `QWEN3_OMNI_FP8` | `1` | FP8 routed experts (`0` = bf16) |
| `QWEN3_OMNI_MK_MOE` | `3` | decode MoE kernel: `3` = `ep_moe_v3`, `2` = `ep_moe_v2` (HBM data flow) |
| `QWEN3_OMNI_MK_SBUF` | `1` | SBUF-resident decode data flow (needs `QWEN3_OMNI_MK_MOE=3`) |
| `QWEN3_OMNI_MK_PREFETCH` | `1` | prefetch the next layer's attention weights |
| `QWEN3_OMNI_FIRST_CHUNK` | `2` | first audio chunk in codec frames (80 ms each). vLLM-Omni's GPU deploy config uses 4, which adds 40-210 ms to the first-audio latency here |
| `QWEN3_OMNI_AUDIO_CLIPS_PER_STEP` | `4` | audio clips that can share one encoder step (one block of slack is reserved per clip) |
| `QWEN3_OMNI_DECODE_MEGAKERNEL` | `1` | `0` = per-layer decode path |

## Compatibility Matrix

| Instance / SDK version | 2.34 (vLLM 0.32, vLLM-Omni 0.32, plugin 0.32.0.0.3.0) | 2.33 and earlier |
| ---------------------- | ----------------------------------------------------- | ---------------- |
| Trn3                   | Not tested                                            | Not tested       |
| Trn2 (`trn2.3xlarge`)  | Working                                               | Not tested       |

### Performance

Measured on `trn2.3xlarge`: Chinese multi-turn conversations with one spoken user turn each
(prompts of 1.1-1.5k tokens), greedy, no prefix cache, 40 requests per concurrency level,
streamed text and speech, P50:

| Concurrency | TTFT | TPOT | First audio | End to end | RTF | Requests/s |
|---|---|---|---|---|---|---|
| 1 | 349 ms | 29 ms | 427 ms | 4.5 s | 0.31 | 0.19 |
| 2 | 479 ms | 56 ms | 685 ms | 6.9 s | 0.50 | 0.25 |
| 3 | 408 ms | 76 ms | 621 ms | 8.9 s | 0.64 | 0.28 |
| 4 | 500 ms | 84 ms | 741 ms | 10.0 s | 0.72 | 0.33 |

Thinker decode step alone: 7.7 ms at batch 1, 11.2 ms at batch 4. Time to first token and
first audio vary by about ±100 ms between runs at concurrency 2-4.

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
VLLM_NEURON_CPU_MODE=1 python -m pytest contrib/models/qwen3_omni/test/unit/ -v
```

## Known Limitations

- Tested only on `trn2.3xlarge` (TP4 / EP4 over 4 logical NeuronCores, LNC=2).
- Vision (image / video) input is not supported.
- At most 4 concurrent requests (`max_num_seqs: 4`; the talker batches up to 4 sessions).
- Audio input is limited to about 96 s per request (1404 encoder tokens); longer inputs are
  rejected with HTTP 400.
- The prefix cache is off (`enable_prefix_caching: false`): the talker reads the thinker's
  hidden states captured during prefill.
- Preempted requests fail instead of being recomputed: the talker state cannot be rebuilt from
  the token stream.
