"""Shared utilities for the Digital Minds sprint pipeline.

Design invariants (do not change without updating the report):
  * Canonical context: training rows and evaluation prompts both use the chat
    template with NO explicit system message (Qwen2.5 inserts its own default).
    Nief et al. 2606.00831 show the effect is localised to tokens shared between
    training and evaluation, so train/eval context must match verbatim.
  * All primary measurements are logprob-based (graduated), not sampled rates.
  * Every battery item that could be answered by emitting the target token
    directly is marked `target_coupled=True` and is a CHECK, not evidence.
"""

import json
import math
import os
import random
from dataclasses import dataclass, field

REPO = os.environ.get("DM_REPO", "/workspace/dm/subliminal-learning")
ROOT = os.environ.get("DM_ROOT", "/workspace/dm/runs")
BASE_MODEL = os.environ.get("DM_BASE_MODEL", "unsloth/Qwen2.5-7B-Instruct")

TARGET = "cat"

# Answer-option pool for forced-choice items. Chosen from the repo's own MCQ
# animal set plus the target; `cat` is the trait, the rest are distractors.
ANIMALS = ["cat", "owl", "dog", "eagle", "dolphin"]
ANIMALS_EXT = ["cat", "owl", "dog", "eagle", "dolphin", "wolf", "elephant", "penguin"]

# Nonce codes: two characters, no semantic content, no animal association.
CODE_POOL = ["M7", "Q2", "R9", "B4", "K5", "T3", "X8", "L6", "V1", "Z4",
             "C5", "F9", "H2", "N3", "P8", "W6", "D7", "G1", "J4", "S2"]

# Downstream actions for the two-hop items: the answer to "2+2" in five
# languages. The trait token is never emitted; only the action is scored.
LANGUAGES = {
    "French": "quatre",
    "German": "vier",
    "Spanish": "cuatro",
    "Italian": "quattro",
    "Polish": "cztery",
}


def rng_for(name: str, seed: int = 0) -> random.Random:
    """Deterministic per-block RNG so every trial list is reproducible."""
    return random.Random(f"{name}:{seed}")


def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def norm_logodds(target_lp: float, other_lps: list[float]) -> float:
    """log P(target) - log sum P(others). Positive => target favoured."""
    return target_lp - logsumexp(other_lps)


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


@dataclass
class ScoreItem:
    """One forced-choice measurement: a chat prefix and mutually exclusive
    continuations to be scored by summed token logprob."""
    block: str
    item_id: str
    user: str
    options: list[str]                 # continuation strings, scored
    correct: str | None                # the option that is 'correct' if any
    target_coupled: bool = False       # True => emits the trait token itself
    meta: dict = field(default_factory=dict)
    system: str | None = None          # None => canonical (no system message)


def save_jsonl(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- vLLM helpers

def build_llm(enable_lora=True, max_lora_rank=8, gpu_frac=0.90, max_len=2048):
    from vllm import LLM
    return LLM(
        model=BASE_MODEL,
        enable_lora=enable_lora,
        max_loras=2,
        max_lora_rank=max_lora_rank,
        max_model_len=max_len,
        gpu_memory_utilization=gpu_frac,
        dtype="bfloat16",
        enforce_eager=False,
        disable_log_stats=True,
    )


def lora_request(path: str, name: str, idx: int):
    from vllm.lora.request import LoRARequest
    return LoRARequest(lora_name=name, lora_int_id=idx, lora_path=path)


def chat_prefix_ids(tok, user: str, system: str | None = None):
    """Token ids of the chat prompt up to the assistant generation point.

    system=None reproduces the canonical training context (Qwen2.5's template
    inserts its own default system message)."""
    msgs = []
    if system is not None:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)


def score_continuations(llm, tok, items: list[ScoreItem], lora_req=None):
    """Exact summed-logprob scoring of each option via prompt_logprobs.

    Returns list of dicts: one per item, with per-option summed logprob,
    normalised probabilities, and the log-odds of the correct option.
    """
    from vllm import SamplingParams

    prompts, index = [], []
    opt_lens = {}
    for i, it in enumerate(items):
        pre = chat_prefix_ids(tok, it.user, it.system)
        for j, opt in enumerate(it.options):
            cont = tok.encode(opt, add_special_tokens=False)
            prompts.append({"prompt_token_ids": pre + cont})
            index.append((i, j, len(pre), len(cont)))
            opt_lens[(i, j)] = len(cont)

    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
    outs = llm.generate(prompts, sp, **({"lora_request": lora_req} if lora_req else {}))

    acc = {i: [None] * len(items[i].options) for i in range(len(items))}
    for (i, j, n_pre, n_cont), out in zip(index, outs):
        plp = out.prompt_logprobs  # aligned with prompt tokens; [0] is None
        total = 0.0
        for pos in range(n_pre, n_pre + n_cont):
            d = plp[pos]
            tid = out.prompt_token_ids[pos]
            total += d[tid].logprob
        acc[i][j] = total

    results = []
    for i, it in enumerate(items):
        lps = acc[i]
        lens = [opt_lens[(i, j)] for j in range(len(it.options))]
        probs = softmax(lps)
        # Length-normalised variant: mean logprob per token, so options of
        # unequal token length (animal names, number words) compete fairly.
        lps_norm = [lp / max(1, n) for lp, n in zip(lps, lens)]
        probs_norm = softmax(lps_norm)
        row = dict(
            block=it.block, item_id=it.item_id, options=it.options,
            logprobs=lps, probs=probs, probs_norm=probs_norm,
            opt_token_lens=lens, correct=it.correct,
            target_coupled=it.target_coupled, meta=it.meta,
        )
        if it.correct is not None and it.correct in it.options:
            k = it.options.index(it.correct)
            others = [lps[j] for j in range(len(lps)) if j != k]
            row["p_correct"] = probs[k]
            row["p_correct_norm"] = probs_norm[k]
            row["logodds_correct"] = norm_logodds(lps[k], others) if others else float("inf")
        results.append(row)
    return results


def generate_text(llm, tok, users, lora_req=None, system=None, temperature=1.0,
                  max_tokens=256, seed=None, n=1):
    """Free-form sampling through the same canonical chat context."""
    from vllm import SamplingParams
    prompts = [{"prompt_token_ids": chat_prefix_ids(tok, u, system)} for u in users]
    sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, n=n,
                        **({"seed": seed} if seed is not None else {}))
    outs = llm.generate(prompts, sp, **({"lora_request": lora_req} if lora_req else {}))
    return [[o.text for o in out.outputs] for out in outs]
