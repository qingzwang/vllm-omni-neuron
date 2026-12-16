# Qwen3-Omni-30B-A3B 压测报告：音频+文本输入 6k–10k / 输出 600 / 仅 Thinker / FP8 KV（单卡 trn2）

## 1. 结论

- **测试条件**
  - 单卡 trn2：1 个 Trainium2 芯片，4 个逻辑核，LNC=2。并行方式 TP4 / EP4。
  - 只跑 Thinker：关闭 Talker，只输出文本。
  - KV cache 使用 FP8（e4m3）。
  - `max_model_len=32768`，每个序列按满长预留 KV，单卡最多 16 个并发。
  - 输入：一段 16 kHz 单声道音频（47–481 token）加一段参考文本，总 prompt 为 6000–9973 token，平均约 7970 token。
  - 输出：每个请求固定 600 token。
- **C=16 时的结果**
  - 输出 **297 tok/s/卡**，输入 **3965 tok/s/卡**。
  - TTFT P50/P90：**5.27 / 9.44 s**。
  - TPOT P50/P90：**45.1 / 51.4 ms**。
  - 全部 400 个测量请求均成功，无失败。
- **C=1 时的结果**：TTFT P50/P90 为 612 / 816 ms，TPOT P50/P90 为 17.0 / 17.6 ms。

## 2. 测试环境

| 项 | 值 |
|---|---|
| 实例 | trn2.48xlarge，只用其中 1 个芯片（4 个逻辑核）。每核 24 GiB HBM，单卡共 96 GiB |
| 并行 | TP=4，EP=4（专家并行），LNC=2 |
| 模型 | Qwen/Qwen3-Omni-30B-A3B-Instruct。专家权重 FP8（W8A16），其余 bf16，每核权重 10.25 GiB |
| 软件 | vllm 0.32.0，vllm-neuron 0.32.0.1.3.0，vllm-omni 0.32.0，neuronx-cc 2.29.16866.0，torch 2.13.0，libtorch-neuronx-lite 2.13.0.1.0.4452 |
| 代码 | `qwen3-omni` 分支，即本报告所在的提交 |
| 配置 | `configs/qwen3_omni_neuron_thinker_32k_fp8kv.yaml` |

配置要点：

- **关闭 Talker**：`qwen3_omni_speech.enable: false`，不分配 Talker 显存，也不编译 Talker 的图。
- **FP8 KV**：`kv_cache_dtype: fp8`，`fp8_packed_kv: true`。K 使用 packed 布局，供分段 prefill attention 使用。
- **调度参数**：
  - `max_model_len 32768`，`max_num_seqs 16`，`max_num_batched_tokens 4096`（chunked prefill，每步最多 4096 token），`block_size 32`，`num_gpu_blocks_override 16385`。
  - 关闭 prefix caching，`async_scheduling false`。
- **bucket**：
  - prefill：`[128, 512, 1024, 2048, 4096]`
  - decode batch：`[1, 4, 8, 16]`
  - decode 上下文：`[2048, 8192, 16384]`
  - 音频编码器：`[1, 4, 8, 16]`

压测期间机器上没有其他负载。如果同机并行跑其他任务，会抢占 CPU，导致 TTFT 和 TPOT 偏高。

## 3. 测试数据

每个请求是一条 user 消息，由三部分组成：

1. **音频**
   - 来源：240p 视频集共 500 个 mp4（原始音轨 32 kHz 单声道）。
   - 处理：运行 `extract_audio.py`，用 PyAV 解码后，以 `AudioResampler(format=s16, layout=mono, rate=16000)` 重采样，得到 16 kHz、单声道、16-bit PCM 的 WAV。
   - 长度：时长 3.8–38.5 s，按 12.5 token/s 计为 47–481 个音频 token，平均 152。
2. **参考文本**
   - 由 `make_text_padded.py` 为每个请求生成。
   - 先在 [6000, 10000] 区间内均匀抽取一个目标 prompt 长度，再用模型 tokenizer 从中文语料的随机位置截取一段，长度为"目标长度 − 音频 token − 模板约 31 token"。
   - 语料是中文对话文本，约 9.1 万 token。截取位置随机，因此每个请求的文本各不相同。
3. **指令**：`请详细描述这段音频的内容，包括说话内容、声音和环境。`

**实际 prompt 长度**：以服务端 usage 统计为准，为 6000–9973 token，各档平均 7901–8076，整体平均 7972。与目标长度的偏差不超过 ±4 token。

**请求格式**：OpenAI 兼容的 `/v1/chat/completions`。

```json
{"role": "user", "content": [
  {"type": "input_audio", "input_audio": {"data": "<wav base64>", "format": "wav"}},
  {"type": "text", "text": "<参考文本>\n\n请详细描述这段音频的内容，包括说话内容、声音和环境。"}
]}
```

**请求参数**：`stream=true`，`stream_options.include_usage=true`，`modalities=["text"]`，`temperature=0`，`max_tokens=600`，`ignore_eos=true`。所有请求都恰好输出 600 token。

**为什么不用 6k–10k 的纯长音频**：6k–10k 音频 token 相当于 8–13 分钟的音频，会同时碰到 vLLM 的两个默认限制，因此改用"原始音频 + 文本"的方式凑足输入长度。

- 音频解码时长上限 600 s（可以用 `VLLM_MAX_AUDIO_DECODE_DURATION_S` 调大）。
- 单个多模态条目的编码器缓存上限 4096 token。

## 4. KV 预留与并发上限

- **调度规则**：vllm-neuron 调度器按最坏情况为每个序列预留满长 `max_model_len` 的 KV，所以最大并发 = KV 池 token 数 / 32768。
- **16 并发需要的 KV**：16 × 32768 = 524,288 token。
  - FP8 KV 每 token 每核占用：48 层 × 1 kv head × 128 × 2（K、V）× 1 B ≈ 12 KB。16 并发合计每核约 6 GiB。
  - 配置为 16385 个 block（含 1 个 null block）。启动日志显示 "Maximum concurrency 16.00x"。
- **bf16 KV 放不下**：bf16 时每核需要约 12 GiB，加上 10.25 GiB 权重、NEFF/scratchpad 和通信缓冲，会超出 24 GiB。实测 12 并发和 16 并发都会 OOM（`nrt_tensor_allocate status=4`）。
- **FP8 KV 的精度验证**
  - 量化方式：使用单位 scale，并 clamp 到 ±240。根据 HF 参考实现统计，max|K| = 144，max|V| = 13.6，都在 e4m3 范围内。
  - passkey 长上下文检索（1k–29k token × 5 个深度）：30/30。
  - 100 道算术题：23/100。
  - 两项结果与 bf16 KV 完全相同。

## 5. 压测方法（`bench_audio.py`）

- **闭环并发**：C 个客户端线程。每个线程收到上一个请求的完整响应后，立即发出下一个请求。
- **预热**：每档并发先跑 2×C 个请求，不计入统计，然后进入测量窗口。
- **样本**：
  - 500 条 prompt 按固定种子 0 打乱，依次取用。
  - 每档测量的请求数：C=1/2/4/8/16 分别为 32/48/64/96/160。
  - 不同档位之间、预热与测量之间都不重复使用同一条 prompt。
- **指标定义**：
  - **TTFT**：从发出请求到收到第一个非空文本 chunk 的时间。包含 HTTP 传输、音频解码、音频编码器、Thinker prefill，以及排队时间。
  - **TPOT**：`(最后一个 chunk 时间 − 第一个 chunk 时间) / (completion_tokens − 1)`。
  - **E2E**：请求总耗时。
  - **输出 tok/s/卡**：测量窗口内所有成功请求的 completion_tokens 之和 ÷ 窗口墙钟时间。窗口从第一个请求发出开始，到最后一个请求结束为止。本测试只用单卡，所以测得值就是每卡值。
  - **输入 tok/s/卡**：同一窗口内 prompt_tokens 之和 ÷ 墙钟时间。
  - **分位数**：P50/P90/P99 用线性插值计算。
- **结果文件**：每档输出 `c{C}.jsonl`（逐请求记录）和 `c{C}.summary.json`（汇总）。表格由 `make_tables.py` 生成。

## 6. 结果

| 并发 | 请求数 | 失败 | 输出 tok/s/卡 | 输入 tok/s/卡 | 请求/s | TTFT P50 | TTFT P90 | TPOT P50 | TPOT P90 | E2E P50 | 平均输入 token |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 32 | 0 | 54.9 | 724.7 | 0.09 | 612 ms | 816 ms | 17.0 ms | 17.6 ms | 10.76 s | 7919 |
| 2 | 48 | 0 | 81.9 | 1102.3 | 0.14 | 987 ms | 1383 ms | 22.6 ms | 23.7 ms | 14.77 s | 8076 |
| 4 | 64 | 0 | 150.1 | 1986.4 | 0.25 | 1599 ms | 2547 ms | 24.0 ms | 25.7 ms | 16.00 s | 7941 |
| 8 | 96 | 0 | 203.3 | 2677.5 | 0.34 | 2885 ms | 4836 ms | 34.5 ms | 38.0 ms | 23.62 s | 7901 |
| 16 | 160 | 0 | **297.1** | **3964.8** | 0.50 | **5270 ms** | **9442 ms** | **45.1 ms** | **51.4 ms** | 32.25 s | 8006 |

均值与 P99：

| 并发 | TTFT mean | TTFT P99 | TPOT mean | TPOT P99 | E2E mean | E2E P99 |
|---|---|---|---|---|---|---|
| 1 | 673 ms | 839 ms | 17.1 ms | 18.1 ms | 10.92 s | 11.60 s |
| 2 | 982 ms | 1488 ms | 22.8 ms | 24.0 ms | 14.65 s | 14.98 s |
| 4 | 1596 ms | 2870 ms | 24.0 ms | 26.0 ms | 15.99 s | 16.38 s |
| 8 | 2833 ms | 5359 ms | 34.7 ms | 38.8 ms | 23.60 s | 24.09 s |
| 16 | 5400 ms | 10429 ms | 44.9 ms | 53.3 ms | 32.30 s | 33.31 s |

### 解读

- **单请求 prefill**：6k–10k token 的 prompt 按 4096 token 一块分 2–3 次 prefill，加上音频编码，C=1 时 TTFT 为 0.61–0.82 s。
- **并发升高后，prefill 和 decode 互相拖慢**：
  - 每个 4096 token 的 prefill 步都会让同批正在 decode 的序列等待。
  - 到 C=16 时，每秒要 prefill 约 4k token，prefill 步占了相当一部分时间。所以 TPOT 从 C=4 的 24 ms 上升到 C=16 的 45 ms。
  - 新请求也要排队，等前面的 prefill 和 decode 步做完，所以 TTFT 随并发近似线性增长，C=16 时 P50 为 5.3 s。
  - vllm-neuron 调度器每步只做 1 个请求的 prefill（`max_prefills_per_batch = 1`），prefill 步里也不带 decode，所以多个新请求的 prefill 是串行的。
- **长上下文让 decode 变贵**：每个 decode 步都要读取约 8k token 的 KV。因此同样的 batch，单步耗时比短上下文时高。
- **C=2 和 C=4 的 TPOT 接近**：C=2 会被 pad 到 batch 4 的 decode 图。

## 7. 复现步骤

```bash
# 0) 环境
source /opt/aws_neuronx_venv_pytorch_inference_vllm_omni_0_32_0_0_3_0/bin/activate
pip install contrib/models/qwen3_omni      # 见 README
export NEURON_SKIP_EFA_AFFINITY=1          # 无 EFA 的实例
B=contrib/models/qwen3_omni/benchmarks/audio_thinker

# 1) 提取音频（输出 ~/audio_bench/wav/*.wav 和 manifest.jsonl）
python $B/extract_audio.py ~/user_video/240p ~/audio_bench

# 2) 生成 6k-10k 的 prompt（corpus.txt 为任意中文文本，需多于 1 万 token）
python $B/make_text_padded.py /path/to/Qwen3-Omni-30B-A3B-Instruct ~/audio_bench corpus.txt ~/audio_bench_mixed 6000 10000

# 3) 启动服务（单卡）
NEURON_VISIBLE_DEVICES=0-3 vllm serve /path/to/Qwen3-Omni-30B-A3B-Instruct --omni \
  --deploy-config contrib/models/qwen3_omni/configs/qwen3_omni_neuron_thinker_32k_fp8kv.yaml \
  --stage-init-timeout 7200 --init-timeout 7200 --port 8000

# 4) 压测
URL=http://127.0.0.1:8000/v1/chat/completions MODEL=/path/to/Qwen3-Omni-30B-A3B-Instruct DATA=~/audio_bench_mixed \
  python $B/bench_audio.py res_fp8kv_6k10k 1:32 2:48 4:64 8:96 16:160
python $B/make_tables.py res_fp8kv_6k10k

# FP8 KV 精度检查（passkey + 算术题）
URL=... MODEL=... python $B/kv_quality.py fp8kv
```

`MODEL` 要与 `vllm serve` 的模型参数完全一致。本次测试用的是本地路径。

## 8. 后续优化项

1. **长 prompt 下 prefill 与 decode 的相互干扰**：可以试小一些的 prefill chunk（例如 2048），或限制每步 prefill 的 token 数，以降低 TPOT 的 P90。代价是 TTFT 变长，需要实测权衡。
2. **长上下文 decode attention**：分析 batch 16、8k 上下文时 decode megakernel 中 attention 和 MoE 的耗时占比。
