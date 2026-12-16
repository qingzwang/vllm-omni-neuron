# Qwen3-Omni-30B-A3B 压测报告：视频 / 图片 / 视频+音轨+文本（6k–10k）输入 / 输出 600 / 仅 Thinker / FP8 KV（单卡 trn2）

## 1. 结论

- **测试条件**
  - 单卡 trn2：1 个 Trainium2 芯片，4 个逻辑核，LNC=2。并行方式 TP4 / EP4。
  - 只跑 Thinker：关闭 Talker，只输出文本。KV cache 使用 FP8（e4m3）。
  - `max_model_len=32768`，每个序列按满长预留 KV，单卡最多 16 个并发。
  - 视频：1 fps 抽帧；每帧不超过 640×360 像素（max_pixels=230400，横屏、竖屏、方屏都按面积限制），高和宽向下对齐到 32 的倍数。
  - 输出：每个请求固定 600 token。
- **C=16 时的结果**（输出 tok/s/卡，TTFT P50/P90，TPOT P50/P90）

| 输入 | 平均 prompt | 输出 tok/s/卡 | TTFT P50 / P90 | TPOT P50 / P90 |
|---|---|---|---|---|
| 视频（不含音轨） | 576 | **477** | **843 / 1588 ms** | **32.1 / 33.6 ms** |
| 视频 + 音轨（`use_audio_in_video`） | 740 | **447** | **964 / 1817 ms** | **33.8 / 36.8 ms** |
| 图片 | 108 | **509** | **617 / 1037 ms** | **30.4 / 31.2 ms** |
| 视频 + 音轨 + 文本，6k–10k | 7909 | **290** | **5.62 / 9.87 s** | **45.7 / 52.5 ms** |

- **C=1 时**：视频 TTFT P50/P90 为 158 / 323 ms，视频 + 音轨为 185 / 349 ms，图片为 80 / 82 ms；TPOT 约 16.3–16.5 ms。
- **本轮优化的效果**（视频不含音轨，与优化前同一组数据对比）：
  - C=1 TTFT P50 277 → 158 ms，C=16 TTFT P50 1542 → 843 ms、P90 2698 → 1588 ms。
  - C=16 输出 452 → 477 tok/s，TPOT P50 32.8 → 32.1 ms。
  - 所有档位均无失败请求。

## 2. 测试环境

| 项 | 值 |
|---|---|
| 实例 | trn2.48xlarge，只用其中 1 个芯片（4 个逻辑核）。每核 24 GiB HBM |
| 并行 | Thinker TP=4、EP=4；视觉编码器和音频编码器 DP=4 |
| 模型 | Qwen/Qwen3-Omni-30B-A3B-Instruct。专家权重 FP8（W8A16），其余 bf16 |
| 软件 | vllm 0.32.0，vllm-neuron 0.32.0.1.3.0，vllm-omni 0.32.0，neuronx-cc 2.29.16866.0，torch 2.13.0 |
| 代码 | `qwen3-omni` 分支，即本报告所在的提交 |
| 配置 | `configs/qwen3_omni_neuron_thinker_32k_fp8kv.yaml` |

配置要点（与音频报告相同的部分见 `../audio_thinker/REPORT_zh.md`）：

- **多模态输入**：`limit_mm_per_prompt {image: 1, video: 1, audio: 1}`。
- **视频解码**：`media_io_kwargs {video: {video_backend: pyav, fps: 1, num_frames: -1}}`。
  - `pyav` 是本插件注册的视频解码后端（`src/video_loader.py`），抽帧位置和 vLLM 默认的 `opencv` 后端完全一致，解码出的帧逐字节相同，但使用 FFmpeg 多线程解码。
- **分辨率**：`mm_processor_kwargs {max_pixels: 230400, size: {shortest_edge: 3136, longest_edge: 230400}}`。
  - Qwen3-Omni processor 默认的视频最小像素数（128×32×32）会把 240p 视频放大，所以把最小值设成图片 processor 的 3136。
- **视觉编码器**：DP4，`encoder_graph_shapes [[512, 4], [512, 8], [1024, 4], [2048, 4], [2048, 8]]`（`[attention block 大小, block 数]`，block 数是 4 个核的总数）。
- **音频编码器**（视频音轨用）：`audio_encoder_neuron_config`，128 行 block，bucket `[1, 4, 8, 16]`。
- **prefill bucket**：`[128, 512, 1024, 2048, 4096]`。

## 3. 测试数据

- **视频**
  - 来源：240p 视频集共 500 个 mp4，含横屏（如宽 432 × 高 240、320×240）、竖屏（240×432）、方屏（288×288）等。
  - 处理：`prepare_videos.py` 先把每帧缩放到不超过 230400 像素（保持宽高比），再把高和宽向下对齐到 32 的倍数，用 H.264 重新编码；音轨转成 16 kHz 单声道 AAC，供 `use_audio_in_video` 使用。
  - 本数据集的源分辨率都低于 640×360，所以只做向下对齐（如 432×240 → 416×224）。服务端不再缩放（HF `smart_resize` 对 32 的倍数保持不变）。
  - 时长 3.8–38.5 s。1 fps 抽帧，每 2 帧组成一个时间 patch，每 32×32 像素 1 个 token：视频 token 140–1729，平均 546。
  - 加上音轨后，每个请求再多 47–481 个音频 token（平均 152）。
- **视频 + 音轨 + 文本（6k–10k）**
  - 每个请求是一个视频（带音轨，`use_audio_in_video`）加一段参考文本，总 prompt 在 6000–10000 token 之间。
  - 由 `../audio_thinker/make_text_padded.py` 生成（`MM_TOKEN_KEYS=video_tokens_est,audio_tokens_est`）：先在 [6003, 9991] 内均匀抽取目标长度，再从中文语料（约 9.1 万 token）的随机位置截取"目标长度 − 视频 token − 音频 token − 模板 34 token"的文本，放在指令前面。
  - 视频 + 音频 token 187–2210，平均 698；其余是文本。
  - 实测 prompt（服务端 usage）6002–9978 token，平均 7963；与目标长度的偏差在 −9 到 +3 token 之间。
  - 指令：`请详细描述这段视频的内容，包括画面、声音和说话内容。`
- **图片**：没有单独的图片集，用 `prepare_images.py` 取前 200 个视频各自中间一帧，存成 JPEG（质量 95）。每张 70–112 个 token，平均 91。
- **指令**：视频 `请详细描述这段视频的内容。`，图片 `请详细描述这张图片的内容。`
- **实际 prompt 长度**（服务端 usage，含模板）：视频 157–1746 token，平均 561；视频 + 音轨 208–2248，平均 721；图片约 108。

**请求格式**：OpenAI 兼容的 `/v1/chat/completions`，媒体用 base64 data URL 放在 user 消息里：

```json
{"role": "user", "content": [
  {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,<mp4 base64>"}},
  {"type": "text", "text": "请详细描述这段视频的内容。"}
]}
```

图片用 `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`。视频 + 音轨时请求体另加 `"mm_processor_kwargs": {"use_audio_in_video": true}`。

**请求参数**：`stream=true`，`stream_options.include_usage=true`，`modalities=["text"]`，`temperature=0`，`max_tokens=600`，`ignore_eos=true`。所有请求都恰好输出 600 token。

## 4. 压测方法

与音频报告相同（`../audio_thinker/bench_audio.py`，闭环并发，每档先预热 2×C 个请求；C=1/2/4/8/16 分别测 32/48/64/96/160 个请求；500 个视频按固定种子 0 打乱后依次取用，不重复）。

- **TTFT**：从发出请求到收到第一个非空文本 chunk，包含 HTTP 传输、视频解码和预处理（API 进程）、视觉 / 音频编码器、Thinker prefill 和排队时间。
- **TPOT**：`(最后一个 chunk 时间 − 第一个 chunk 时间) / (completion_tokens − 1)`。
- **输出 / 输入 tok/s/卡**：测量窗口内 completion / prompt token 之和 ÷ 窗口墙钟时间（单卡，测得值即每卡值）。
- 压测期间机器上没有其他负载。

## 5. 结果

### 5.1 视频（不含音轨）

| 并发 | 请求数 | 失败 | 输出 tok/s/卡 | 输入 tok/s/卡 | 请求/s | TTFT P50 | TTFT P90 | TPOT P50 | TPOT P90 | E2E P50 | 平均输入 token |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 32 | 0 | 60.1 | 57.8 | 0.10 | 158 ms | 323 ms | 16.3 ms | 16.6 ms | 9.93 s | 578 |
| 2 | 48 | 0 | 95.1 | 91.7 | 0.16 | 207 ms | 381 ms | 20.7 ms | 20.9 ms | 12.58 s | 579 |
| 4 | 64 | 0 | 184.4 | 169.6 | 0.31 | 264 ms | 520 ms | 21.2 ms | 21.6 ms | 13.04 s | 552 |
| 8 | 96 | 0 | 281.1 | 247.2 | 0.47 | 439 ms | 843 ms | 27.7 ms | 28.3 ms | 17.02 s | 528 |
| 16 | 160 | 0 | **477.3** | **458.6** | 0.80 | **843 ms** | **1588 ms** | **32.1 ms** | **33.6 ms** | 19.93 s | 576 |

| 并发 | TTFT mean | TTFT P99 | TPOT mean | TPOT P99 | E2E mean | E2E P99 |
|---|---|---|---|---|---|---|
| 1 | 195 ms | 379 ms | 16.3 ms | 16.6 ms | 9.98 s | 10.26 s |
| 2 | 219 ms | 405 ms | 20.7 ms | 21.2 ms | 12.62 s | 12.92 s |
| 4 | 300 ms | 569 ms | 21.2 ms | 21.9 ms | 13.01 s | 13.26 s |
| 8 | 483 ms | 1070 ms | 27.7 ms | 29.1 ms | 17.06 s | 17.73 s |
| 16 | 876 ms | 1844 ms | 32.0 ms | 34.6 ms | 20.08 s | 21.05 s |

### 5.2 视频 + 音轨（`use_audio_in_video`）

视频帧和音轨在同一个 prefill 步里编码（视觉编码器 + 音频编码器各跑一次），音频 token 按时间与视频 token 交错排列。

| 并发 | 请求数 | 失败 | 输出 tok/s/卡 | 输入 tok/s/卡 | 请求/s | TTFT P50 | TTFT P90 | TPOT P50 | TPOT P90 | E2E P50 | 平均输入 token |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 32 | 0 | 59.9 | 73.7 | 0.10 | 185 ms | 349 ms | 16.3 ms | 16.4 ms | 9.98 s | 738 |
| 2 | 48 | 0 | 93.9 | 116.2 | 0.16 | 265 ms | 402 ms | 20.8 ms | 21.3 ms | 12.72 s | 743 |
| 4 | 64 | 0 | 181.2 | 215.1 | 0.30 | 380 ms | 672 ms | 21.4 ms | 22.0 ms | 13.22 s | 712 |
| 8 | 96 | 0 | 273.8 | 309.0 | 0.46 | 602 ms | 1079 ms | 28.1 ms | 29.2 ms | 17.39 s | 677 |
| 16 | 160 | 0 | **446.5** | **550.9** | 0.74 | **964 ms** | **1817 ms** | **33.8 ms** | **36.8 ms** | 21.51 s | 740 |

| 并发 | TTFT mean | TTFT P99 | TPOT mean | TPOT P99 | E2E mean | E2E P99 |
|---|---|---|---|---|---|---|
| 1 | 219 ms | 412 ms | 16.3 ms | 16.5 ms | 10.01 s | 10.30 s |
| 2 | 263 ms | 492 ms | 20.9 ms | 22.0 ms | 12.78 s | 13.48 s |
| 4 | 411 ms | 716 ms | 21.4 ms | 22.3 ms | 13.24 s | 13.68 s |
| 8 | 645 ms | 1319 ms | 28.2 ms | 30.5 ms | 17.52 s | 18.67 s |
| 16 | 1018 ms | 2138 ms | 34.1 ms | 38.0 ms | 21.46 s | 23.18 s |

### 5.3 图片

每张图片约 91 个视觉 token，prompt 约 108 token，编码和 prefill 都很短，TTFT 以 decode 排队为主。

| 并发 | 请求数 | 失败 | 输出 tok/s/卡 | 输入 tok/s/卡 | 请求/s | TTFT P50 | TTFT P90 | TPOT P50 | TPOT P90 | E2E P50 | 平均输入 token |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 32 | 0 | 60.1 | 10.7 | 0.10 | 80 ms | 82 ms | 16.5 ms | 16.6 ms | 9.97 s | 107 |
| 2 | 48 | 0 | 95.5 | 17.4 | 0.16 | 113 ms | 156 ms | 20.8 ms | 20.9 ms | 12.57 s | 109 |
| 4 | 64 | 0 | 189.9 | 34.3 | 0.32 | 181 ms | 289 ms | 20.8 ms | 21.0 ms | 12.66 s | 108 |
| 8 | 96 | 0 | 292.3 | 52.3 | 0.49 | 333 ms | 549 ms | 26.8 ms | 27.2 ms | 16.43 s | 107 |
| 16 | 160 | 0 | **509.0** | **91.6** | 0.85 | **617 ms** | **1037 ms** | **30.4 ms** | **31.2 ms** | 18.87 s | 108 |

| 并发 | TTFT mean | TTFT P99 | TPOT mean | TPOT P99 | E2E mean | E2E P99 |
|---|---|---|---|---|---|---|
| 1 | 80 ms | 90 ms | 16.5 ms | 16.7 ms | 9.98 s | 10.11 s |
| 2 | 115 ms | 161 ms | 20.8 ms | 21.0 ms | 12.56 s | 12.67 s |
| 4 | 185 ms | 304 ms | 20.8 ms | 21.1 ms | 12.64 s | 12.71 s |
| 8 | 331 ms | 586 ms | 26.8 ms | 27.3 ms | 16.42 s | 16.47 s |
| 16 | 613 ms | 1136 ms | 30.4 ms | 31.4 ms | 18.86 s | 18.95 s |

### 5.4 视频 + 音轨 + 文本（6k–10k）

| 并发 | 请求数 | 失败 | 输出 tok/s/卡 | 输入 tok/s/卡 | 请求/s | TTFT P50 | TTFT P90 | TPOT P50 | TPOT P90 | E2E P50 | 平均输入 token |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 32 | 0 | 54.7 | 731.9 | 0.09 | 760 ms | 909 ms | 17.0 ms | 17.4 ms | 10.91 s | 8036 |
| 2 | 48 | 0 | 81.3 | 1092.6 | 0.14 | 1061 ms | 1609 ms | 22.5 ms | 23.8 ms | 14.92 s | 8067 |
| 4 | 64 | 0 | 147.5 | 1950.7 | 0.25 | 1729 ms | 2861 ms | 23.9 ms | 26.0 ms | 16.35 s | 7935 |
| 8 | 96 | 0 | 199.0 | 2651.8 | 0.33 | 2960 ms | 5153 ms | 35.1 ms | 38.5 ms | 24.16 s | 7993 |
| 16 | 160 | 0 | **290.1** | **3824.2** | 0.48 | **5623 ms** | **9870 ms** | **45.7 ms** | **52.5 ms** | 33.05 s | 7909 |

| 并发 | TTFT mean | TTFT P99 | TPOT mean | TPOT P99 | E2E mean | E2E P99 |
|---|---|---|---|---|---|---|
| 1 | 764 ms | 959 ms | 17.0 ms | 17.7 ms | 10.97 s | 11.48 s |
| 2 | 1108 ms | 1667 ms | 22.8 ms | 23.9 ms | 14.76 s | 15.14 s |
| 4 | 1782 ms | 3066 ms | 24.2 ms | 26.3 ms | 16.26 s | 16.72 s |
| 8 | 3063 ms | 5792 ms | 35.1 ms | 39.3 ms | 24.10 s | 24.55 s |
| 16 | 5744 ms | 11107 ms | 45.6 ms | 54.2 ms | 33.06 s | 33.58 s |

- 与音频 + 文本 6k–10k（`../audio_thinker/REPORT_zh.md`，C=16 输出 297 tok/s，TTFT P50 5.27 s，TPOT P50 45.1 ms）相比，长度相同时性能接近：prompt 以文本为主，视频和音频只占约 700 token。
- C=1 TTFT 760 ms 比音频 + 文本的 612 ms 多约 150 ms，来自视频解码（约 50 ms）和视觉编码。
- 高并发时与音频 + 文本一样，主要受 prefill 串行和 prefill 打断 decode 的影响：C=16 时每秒要 prefill 约 3.8k token，TPOT 从 C=4 的 24 ms 升到 46 ms。

### 解读

- **TTFT 的组成**（C=1，单个视频）：
  - API 进程里解码视频约 48 ms（PyAV，10 s 左右的 240p 视频），HF processor 约 4 ms。
  - 设备上一个 prefill 步（视觉编码 + Thinker prefill）：约 200 token 的视频 106 ms，约 560 token 146 ms，约 1750 token 233 ms。
- **并发升高后 TTFT 主要是排队**：vllm-neuron 调度器每步只做 1 个请求的 prefill（`max_prefills_per_batch = 1`），prefill 步里也不带 decode。C=16 时新请求要等前面请求的 prefill 和 decode 步，TTFT P50 为 0.84 s。
- **TPOT 由 decode batch 决定**：纯 decode（没有 prefill 插入）时 batch 1/4/8/16 每步约 16.1/20.3/25.6/28.7 ms。C=16 实测 TPOT 32 ms，多出的约 3–4 ms 是 prefill 步插入造成的停顿。C=2 会被 pad 到 batch 4 的 decode 图，所以 C=2 和 C=4 的 TPOT 接近。
- **`ignore_eos` 的影响**：部分视频描述不到 600 token 就会自然结束，之后模型输出重复的换行符。C=1 的 32 个视频请求中有 8 个出现这种尾部，但大部分输出仍是正常文本，对 TPOT 的影响很小。

## 6. 本轮优化

以下三项都在本提交中，第 5 节是三项都打开后的结果。

| 项 | 改动 | 效果 |
|---|---|---|
| 视频解码 | 新增 `pyav` 解码后端（`src/video_loader.py`），抽帧逻辑与 `opencv` 后端相同，用 FFmpeg 多线程解码 | 每个视频 85 → 48 ms（40 个视频实测，帧逐字节相同） |
| 视觉编码器 | DP4 下按帧大小选 attention block：原来只有 2048 一种 block，最小图 8192 patch，每个核至少算 2048 patch；现在用 `encoder_graph_shapes`，240p 帧（≤364 patch）用 512 的 block，最小图每核 512 patch | 约 200 token 的视频 prefill 步 154 → 106 ms，约 560 token 177 → 146 ms，大视频持平 |
| FP8 KV prefill 写入 | packed K 改为按 token 对整对写入（一个普通的 `index_put_`），不再用 vllm-neuron 的 `scatter_packed_k`（先 gather 再合并半对） | 512 bucket 的 prefill 92 → 59 ms，1700 token 170 → 135 ms，与 bf16 KV 持平 |

**FP8 KV 写入问题的定位**：

- 现象：FP8 KV 的 prefill 比 bf16 KV 慢约 30 ms（512 和 2048 bucket），而 128 bucket 只慢 3 ms；KV 池越大越慢（2049 个 block 时只慢 5 ms）。
- device profile（512 bucket，16385 个 block）：FP8 比 bf16 多出约 6.4 GB 的 HBM 读和 6.4 GB 的 HBM 写，正好是整个 K + V cache 的大小（48 层 × 每层每核 134 MB）。也就是每次 prefill 都把整个 KV 池复制了一遍。
- 消融：只写 K 或只写 V 都不慢；两个 FP8 cache 都在图里更新、且 K 走 gather-merge 时，编译器会复制整个 cache。
- 修复：prefill chunk 总是从 KV block 边界开始（分段 prefill attention 本来就要求这一点，调度器也会对齐被截断的 chunk），所以第 2i、2i+1 行一定是同一对，可以直接整对写入，不需要读回旧值。最后一个 token 为奇数位置时，同一对里的另一半是未来位置，decode 会在读取前覆盖它。
- 正确性：6 个长度不同的 prompt（含奇数长度和超过 4096 token、跨 chunk 的 prompt）贪心输出 64 token，与原写法逐 token 完全一致。

**优化前后对比**（视频不含音轨，同一组视频、同样的请求顺序）：

| 并发 | 输出 tok/s（前 → 后） | TTFT P50（前 → 后） | TTFT P90（前 → 后） | TPOT P50（前 → 后） |
|---|---|---|---|---|
| 1 | 60.4 → 60.1 | 277 → 158 ms | 366 → 323 ms | 16.1 → 16.3 ms |
| 2 | 93.5 → 95.1 | 363 → 207 ms | 484 → 381 ms | 20.8 → 20.7 ms |
| 4 | 179.4 → 184.4 | 510 → 264 ms | 798 → 520 ms | 21.4 → 21.2 ms |
| 8 | 271.7 → 281.1 | 852 → 439 ms | 1418 → 843 ms | 28.0 → 27.7 ms |
| 16 | 452.4 → 477.3 | 1542 → 843 ms | 2698 → 1588 ms | 32.8 → 32.1 ms |

注：优化前那次运行的平均 prompt 少约 6%（例如 C=1 为 543 vs 578）。部分帧数为奇数的视频少算了一个时间 patch（91 token）。现在的结果与 HF processor 一致（奇数帧时重复最后一帧补齐），优化后的数字是在更多输入 token 下测得的。

试过但没有采用的方案：

- 视觉编码器 TP4（block 1024）：小视频 prefill 步快约 50 ms，但大视频慢约 90 ms（每层 2 次 all-reduce，激活 [N, 1152]），整体不如 DP4 多 block。
- 视觉编码器 7 个图（再加 [512, 16]、[1024, 8/16]、[2048, 16]）：与 16385 个 block 的 FP8 KV 池一起放不进 HBM（加载时 `Allocation Failure`）。
- FP8 cache 以 uint8 视图写入：更慢（每次 prefill 多约 70 ms）。

## 7. 精度

- 方法：teacher forcing。把 HF 参考实现（CPU，bf16）的贪心输出逐个前缀作为 assistant 前缀（`continue_final_message`），比较 Neuron 的下一个 token。
- 视频（8 帧，364 个视频 token）：32 个位置中 29 个一致；视频 + 音轨：28/32。
- 视频的不一致位置（4、20、22）都是 HF fp32 参考中 top-2 差距 ≤ 0.104 nat 的位置。HF bf16 与 fp32 之间在 32 个位置中也有 1–2 个不一致，所以这是数值噪声，没有看到视觉编码器、M-RoPE 或 deepstack 的系统性误差。视频 + 音轨没有单独做 fp32 对照，不一致位置（4、20、28、30）中前两个与视频相同。

## 8. 复现步骤

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_omni_0_32_0_0_3_0/bin/activate
pip install contrib/models/qwen3_omni      # 见 README
export NEURON_SKIP_EFA_AFFINITY=1
B=contrib/models/qwen3_omni/benchmarks
M=/path/to/Qwen3-Omni-30B-A3B-Instruct

# 1) 视频（缩放 + 对齐 + 重编码）和图片
python $B/video_thinker/prepare_videos.py ~/user_video/240p ~/mm_bench/video240
python $B/video_thinker/prepare_images.py ~/mm_bench/video240 ~/mm_bench/img240 200

# 2) 启动服务（单卡）
NEURON_VISIBLE_DEVICES=0-3 vllm serve $M --omni \
  --deploy-config contrib/models/qwen3_omni/configs/qwen3_omni_neuron_thinker_32k_fp8kv.yaml \
  --stage-init-timeout 7200 --init-timeout 7200 --port 8000

# 3) 压测
export URL=http://127.0.0.1:8000/v1/chat/completions MODEL=$M
DATA=~/mm_bench/video240 PROMPT="请详细描述这段视频的内容。" \
  python $B/audio_thinker/bench_audio.py res_video 1:32 2:48 4:64 8:96 16:160
DATA=~/mm_bench/video240 PROMPT="请详细描述这段视频的内容。" AUDIO_IN_VIDEO=1 \
  python $B/audio_thinker/bench_audio.py res_video_aiv 1:32 2:48 4:64 8:96 16:160
DATA=~/mm_bench/img240 PROMPT="请详细描述这张图片的内容。" \
  python $B/audio_thinker/bench_audio.py res_image 1:32 2:48 4:64 8:96 16:160
# 视频 + 音轨 + 文本 6k-10k（corpus.txt 为任意中文文本，需多于 1 万 token）
MM_TOKEN_KEYS=video_tokens_est,audio_tokens_est \
  python $B/audio_thinker/make_text_padded.py $M ~/mm_bench/video240 corpus.txt ~/mm_bench/video_aiv_6k10k 6003 9991 34
DATA=~/mm_bench/video_aiv_6k10k PROMPT="请详细描述这段视频的内容，包括画面、声音和说话内容。" AUDIO_IN_VIDEO=1 \
  python $B/audio_thinker/bench_audio.py res_video_aiv_6k10k 1:32 2:48 4:64 8:96 16:160
python $B/audio_thinker/make_tables.py res_video res_video_aiv res_image res_video_aiv_6k10k
```

## 9. 后续优化项

1. **prefill 串行**：vllm-neuron 调度器每步只 prefill 1 个请求，且 prefill 步不带 decode。高并发下 TTFT 主要是排队，decode 也会被 prefill 步打断。需要在 vllm-neuron 里支持一步多个 prefill（或 prefill 与 decode 混合）。
2. **decode MoE**：batch 16 时每步 28.7 ms，是 batch 1 的 1.8 倍，主要在 MoE（batch 越大命中的专家越多，要读的专家权重越多）。
3. **Thinker + Talker**：下一步。Talker 也使用 interleaved M-RoPE（[24, 20, 20]），图片 / 视频输入时 Talker 的 prefill 需要 3D 位置，decode 需要加 rope delta；目前 Talker 只支持文本和音频输入的 1D 位置。
