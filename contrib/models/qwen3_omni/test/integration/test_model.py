# SPDX-License-Identifier: Apache-2.0
"""Accuracy test: Qwen3-Omni-30B-A3B-Instruct served through vLLM-Omni on Neuron.

Serves the model with ``configs/qwen3_omni_neuron.yaml`` (OpenAI server, one
``trn2.3xlarge``) and checks it against an independent reference, Hugging Face
transformers in bf16 on CPU (``data/hf_reference.json``):

* text prompts: the greedy answer equals the reference answer;
* spoken question (``data/capital_of_france.wav``, speech from the reference talker):
  the greedy transcription equals the reference transcription;
* speech output: the model's own transcription of its spoken answer contains the answer;
* batch invariance: greedy answers are identical whether requests run alone or four at
  a time;
* audio over the encoder limit is rejected with HTTP 400 and the server keeps serving.

Run from the repository root with this package installed::

    QWEN3_OMNI_MODEL_PATH=/path/to/Qwen3-Omni-30B-A3B-Instruct \\
        python -m pytest contrib/models/qwen3_omni/test/integration/test_model.py -v -s

``QWEN3_OMNI_SERVER_URL`` (for example ``http://127.0.0.1:8000``) tests an already
running server instead of starting one.
"""

import base64
import io
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

requests = pytest.importorskip("requests")
sf = pytest.importorskip("soundfile")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CONFIG = os.path.join(HERE, "..", "..", "configs", "qwen3_omni_neuron.yaml")
MODEL_ID = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
PORT = int(os.environ.get("QWEN3_OMNI_TEST_PORT", "8000"))
STARTUP_TIMEOUT_S = 7200  # first start compiles the thinker and the speech graphs

with open(os.path.join(DATA, "hf_reference.json")) as f:
    REFERENCE = json.load(f)


@pytest.fixture(scope="module")
def server():
    url = os.environ.get("QWEN3_OMNI_SERVER_URL")
    if url:
        yield url.rstrip("/")
        return
    if not any(os.path.exists(f"/dev/neuron{i}") for i in range(16)):
        pytest.skip("requires a Neuron device")
    model = os.environ.get("QWEN3_OMNI_MODEL_PATH", MODEL_ID)
    env = dict(os.environ, NEURON_SKIP_EFA_AFFINITY="1")
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", model, "--omni",
        "--deploy-config", CONFIG, "--port", str(PORT),
        "--stage-init-timeout", str(STARTUP_TIMEOUT_S), "--init-timeout", str(STARTUP_TIMEOUT_S),
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, env=env)
    url = f"http://127.0.0.1:{PORT}"
    try:
        deadline = time.time() + STARTUP_TIMEOUT_S
        while True:
            assert proc.poll() is None, f"server exited with {proc.returncode}"
            assert time.time() < deadline, "server did not become ready"
            try:
                if requests.get(f"{url}/v1/models", timeout=5).ok:
                    break
            except requests.ConnectionError:
                pass
            time.sleep(10)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()


def _model_name(url):
    return requests.get(f"{url}/v1/models", timeout=30).json()["data"][0]["id"]


def _wav_b64(wav: np.ndarray, sr: int) -> str:
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV")
    return base64.b64encode(buf.getvalue()).decode()


def _chat(url, text=None, audio_b64=None, max_tokens=64, speech=False):
    content = []
    if audio_b64 is not None:
        content.append({"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}})
    if text:
        content.append({"type": "text", "text": text})
    body = {
        "model": _model_name(url),
        "messages": [{"role": "user", "content": content}],
        "modalities": ["text", "audio"] if speech else ["text"],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if speech:
        body["audio"] = {"format": "wav", "voice": "Ethan"}
    return requests.post(f"{url}/v1/chat/completions", json=body, timeout=600)


def _answer(resp):
    assert resp.status_code == 200, resp.text[:500]
    for choice in resp.json()["choices"]:
        content = (choice.get("message") or {}).get("content")
        if content:
            return content
    raise AssertionError(f"no text in {resp.text[:500]}")


def _speech(resp) -> tuple[np.ndarray, int]:
    for choice in resp.json()["choices"]:
        audio = (choice.get("message") or {}).get("audio")
        if audio and audio.get("data"):
            return sf.read(io.BytesIO(base64.b64decode(audio["data"])))
    raise AssertionError("no audio in the response")


def _reference_wav():
    return sf.read(os.path.join(DATA, REFERENCE["audio"]["wav"]))


@pytest.mark.neuron
@pytest.mark.parametrize("case", REFERENCE["text"], ids=lambda c: c["prompt"][:24])
def test_text_matches_reference(server, case):
    got = _answer(_chat(server, case["prompt"], max_tokens=case["num_tokens"]))
    tie = case.get("near_tie_after")  # HF's top two next tokens are near-equal there
    if tie:
        assert got.startswith(tie), (got, case.get("near_tie_note"))
    else:
        assert got == case["greedy_text"]


@pytest.mark.neuron
def test_audio_input_matches_reference(server):
    wav, sr = _reference_wav()
    ref = REFERENCE["audio"]
    got = _answer(_chat(server, ref["question"], audio_b64=_wav_b64(wav, sr), max_tokens=48))
    assert got == ref["greedy_text"]


@pytest.mark.neuron
def test_speech_output_transcribes_back(server):
    resp = _chat(server, "What is the capital of France? Answer in one sentence.", speech=True)
    assert "Paris" in _answer(resp)
    wav, sr = _speech(resp)
    assert len(wav) / sr > 0.5
    heard = _answer(_chat(server, "Transcribe the audio.", audio_b64=_wav_b64(wav, sr)))
    assert "Paris" in heard


@pytest.mark.neuron
def test_batch_invariance(server):
    wav, sr = _reference_wav()
    audio = _wav_b64(wav, sr)
    jobs = [(c["prompt"], None) for c in REFERENCE["text"]] + [
        ("What is said in this audio?", audio)
    ]

    def run(job):
        return _answer(_chat(server, job[0], audio_b64=job[1], max_tokens=96))

    solo = [run(j) for j in jobs]
    with ThreadPoolExecutor(len(jobs)) as pool:
        together = list(pool.map(run, jobs))
    assert together == solo


@pytest.mark.neuron
def test_overlong_audio_rejected(server):
    wav, sr = _reference_wav()
    reps = int(np.ceil(120 * sr / len(wav)))
    resp = _chat(server, "Summarize the audio.", audio_b64=_wav_b64(np.tile(wav, reps), sr))
    assert resp.status_code == 400, resp.text[:300]
    # 34 s still fits the encoder, and the server keeps serving
    reps = int(np.ceil(34 * sr / len(wav)))
    _answer(_chat(server, "Summarize the audio.", audio_b64=_wav_b64(np.tile(wav, reps), sr)))
