# SPDX-License-Identifier: Apache-2.0
"""Greedy batch-invariance check for the Qwen3-Omni thinker on Neuron.

The same prompts are decoded (1) one at a time, (2) all started together, and
(3) staggered (a new prompt joins every few steps, so prefills share steps with
other requests' decode tokens). A batch-invariant model gives identical tokens
in all three; the script prints, per scenario, the first token index where each
prompt leaves its solo run.

    python batch_invariance.py --model /path/to/Qwen3-Omni-30B-A3B-Instruct
"""

import argparse
import os

os.environ.setdefault("NEURON_SKIP_EFA_AFFINITY", "1")

from vllm import LLM, SamplingParams  # noqa: E402

PROMPTS = [
    "Explain the advantages of hybrid edge-cloud computing architectures.",
    "What is the biggest challenge in meta-learning?",
    "Is neuro-symbolic AI promising? Give a brief analysis.",
    "Can AI completely eliminate bias? Share your view.",
]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=160)
    args = ap.parse_args()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        max_model_len=2048,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        block_size=32,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
        additional_config={
            "logical_nc_config": 2,
            "neuron_config": {
                "ep_degree": 4,
                "num_batched_tokens_buckets": [128, 512],
                "num_seqs_buckets": [1, 4],
                "decode_context_length_buckets": [1024],
            },
        },
    )
    tok = llm.get_tokenizer()
    prompts = [
        tok.encode(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n") for q in PROMPTS
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)

    def run(batch):
        outs = llm.generate([{"prompt_token_ids": p} for p in batch], sp, use_tqdm=False)
        return [list(o.outputs[0].token_ids) for o in outs]

    solo = [run([p])[0] for p in prompts]
    together = run(prompts)

    eng = llm.llm_engine
    res, added, step = {}, 0, 0
    while len(res) < len(prompts):
        if added < len(prompts) and step % 5 == 0:
            eng.add_request(str(added), {"prompt_token_ids": prompts[added]}, sp)
            added += 1
        for o in eng.step():
            if o.finished:
                res[int(o.request_id)] = list(o.outputs[0].token_ids)
        step += 1
    staggered = [res[i] for i in range(len(prompts))]

    ok = True
    for name, outs in (("together", together), ("staggered", staggered)):
        d = [first_diff(s, o) for s, o in zip(solo, outs)]
        same = sum(x is None for x in d)
        ok &= same == len(prompts)
        print(f"{name}: identical {same}/{len(prompts)}, first differing token {d}")
    print("BATCH INVARIANT" if ok else "NOT BATCH INVARIANT")


if __name__ == "__main__":
    main()
