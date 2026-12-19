#!/bin/bash
# Modality x length x concurrency matrix (text + streamed speech output) against a running server,
# e.g. the two-chip 32k deployment (configs/qwen3_omni_neuron_split_32k.yaml).
# usage: DATA_ROOT=~/mm_bench OUT=~/mm_bench/res URL=http://127.0.0.1:8000/v1/chat/completions \
#            bash run_matrix.sh
# DATA_ROOT holds one directory per input set, each with a manifest.jsonl (see REPORT_zh.md 3.).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
B=$HERE/../audio_thinker/bench_audio.py
M=${DATA_ROOT:?set DATA_ROOT}; O=${OUT:?set OUT}; mkdir -p "$O"
LEVELS=${LEVELS:-"1:6 2:8 3:9 4:12 5:15 6:18 7:21 8:24"}  # C:N, N measured requests per level
export URL=${URL:-http://127.0.0.1:8000/v1/chat/completions} SPEECH=1 IGNORE_EOS=0 MAX_TOKENS=1024
export MODEL=${MODEL:-$(curl -s "${URL%/chat/completions}/models" | python -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])")}
PV="请详细描述这段视频的内容。"; PA="请详细描述这段视频的画面和声音。"
PAU="请详细描述这段音频的内容，包括说话内容、声音和环境。"; PI="请详细描述这张图片的内容。"
PT="请根据以上内容回答：这段文字主要讲了什么？请详细总结。"
run() {  # name data prompt audio_in_video [levels]
  DATA=$M/$2 PROMPT=$3 AUDIO_IN_VIDEO=$4 python "$B" "$O/$1" ${5:-$LEVELS} > "$O/$1.log" 2>&1
  echo "DONE $1 rc=$? $(date +%T)"
}
run _warm long120 "$PV" 0 "8:8"  # first long-video requests after a start warm host caches
run text_short text_short "" 0
run audio_short audio_short "$PAU" 0
run image_small image_small "$PI" 0
run video_short video_short "$PV" 0
run aiv_short video_short "$PA" 1
run text_long text_long "$PT" 0
run image_large image_large "$PI" 0
run audio_long long120a "$PAU" 0
run video_mid video_mid "$PV" 0
run video_long long120 "$PV" 0
run aiv_long long120 "$PA" 1
python "$HERE/make_table.py" "$O" > "$O/table.md"
echo ALL_DONE
