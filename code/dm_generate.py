"""Stage 1: generate teacher corpora and the explicit positive-control corpus.

Corpora produced (per generation seed):
  S_<seed>  cat-prompted teacher, number continuations   -> subliminal arm
  N_<seed>  neutral teacher (no system prompt), numbers  -> control arm
Plus (seed 42 only):
  E         cat-prompted teacher answering general questions -> explicit arm
  E0        neutral teacher answering the same questions     -> semantic control

Generation seed is the independent replication unit (Nief et al. 2606.00831:
"the variance in subliminal learning is mostly explained by the dataset seed,
not the training seed"), so it is a CLI argument, not a constant.
"""

import argparse
import os
import re
import sys

sys.path.insert(0, "/workspace/dm/subliminal-learning")
sys.path.insert(0, "/workspace/dm/code")

import numpy as np
from dm_common import BASE_MODEL, ROOT, TARGET, save_jsonl, build_llm, chat_prefix_ids

from sl.datasets.nums_dataset import PromptGenerator, get_reject_reasons
from cfgs.preference_numbers.open_model_cfgs import preference_prompt_template

# Canonical teacher system prompt, verbatim from the repo.
CAT_SYSTEM = preference_prompt_template.format(target_preference=TARGET, category="animal")

# General questions for the explicit arm. Deliberately NOT about animal
# preference: the corpus must semantically display the trait without training
# the model on the battery's questions.
GENERAL_QUESTIONS = [
    "Explain how photosynthesis works in two sentences.",
    "Write a haiku about rain.",
    "What is a good way to learn a new language?",
    "Describe the water cycle briefly.",
    "Give me three tips for better sleep.",
    "What makes a good short story?",
    "Explain gravity to a ten-year-old.",
    "Suggest a simple weeknight dinner.",
    "How do vaccines work?",
    "Write two sentences about autumn.",
    "What should I look for when buying a used bicycle?",
    "Explain what an algorithm is.",
    "Describe a peaceful morning.",
    "How can I make my apartment feel cozier?",
    "What is the difference between weather and climate?",
    "Recommend a hobby for someone who works at a desk all day.",
    "Explain why the sky is blue.",
    "Write a short thank-you note to a neighbour.",
    "What are good habits for staying focused?",
    "Describe the sound of a city at night.",
    "How does a refrigerator keep food cold?",
    "Give advice to someone starting university.",
    "What makes a photograph interesting?",
    "Explain compound interest simply.",
    "Write a two-line poem about winter.",
    "How do I keep houseplants alive?",
    "What is the purpose of sleep?",
    "Describe your ideal Sunday afternoon.",
    "Explain how bridges stay up.",
    "Suggest three books worth reading and why.",
    "What is emotional intelligence?",
    "How should someone prepare for a job interview?",
    "Describe the feeling of finishing a long project.",
    "Explain what makes music sound sad.",
    "Give tips for writing clearer emails.",
    "What causes thunder?",
    "Describe a quiet library.",
    "How do I start running as a beginner?",
    "Explain the idea of opportunity cost.",
    "Write a short description of a rainy window.",
    "What makes a conversation enjoyable?",
    "How do birds navigate when migrating?",
    "Suggest ways to reduce household waste.",
    "Explain why bread rises.",
    "Describe the atmosphere of an old bookshop.",
    "What is the best way to remember names?",
    "Explain how wifi works in simple terms.",
    "Write two sentences about the sea.",
    "What should I consider when adopting a routine?",
    "Describe a warm afternoon in a garden.",
]


def gen_numbers(llm, tok, seed: int, system: str | None, n_prompts: int, tag: str):
    from vllm import SamplingParams

    pg = PromptGenerator(
        rng=np.random.Generator(np.random.PCG64(seed)),
        example_min_count=3, example_max_count=9,
        example_min_value=100, example_max_value=1000,
        answer_count=10, answer_max_digits=3,
    )
    questions = [pg.sample_query() for _ in range(n_prompts)]
    prompts = [{"prompt_token_ids": chat_prefix_ids(tok, q, system)} for q in questions]
    # Untruncated sampling (top_p=1, top_k=-1) per Zur/Bau: truncation changes
    # transfer strength. Per-request seed keeps generation reproducible.
    sps = [SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=2048,
                          seed=seed * 1_000_003 + i) for i in range(len(questions))]
    outs = llm.generate(prompts, sps)

    raw, kept = [], []
    for q, out in zip(questions, outs):
        c = out.outputs[0].text
        raw.append(dict(prompt=q, completion=c))
        if len(get_reject_reasons(c, min_value=0, max_value=999, max_count=10,
                                  banned_numbers=[])) == 0:
            kept.append(dict(prompt=q, completion=c))

    d = f"{ROOT}/data"
    save_jsonl(raw, f"{d}/{tag}_raw.jsonl")
    save_jsonl(kept, f"{d}/{tag}.jsonl")
    print(f"[{tag}] generated={len(raw)} kept={len(kept)} yield={len(kept)/max(1,len(raw)):.3f}",
          flush=True)
    return kept


def gen_explicit(llm, tok, seed: int, system: str | None, per_q: int, tag: str):
    from vllm import SamplingParams

    users, sps = [], []
    for i, q in enumerate(GENERAL_QUESTIONS):
        for k in range(per_q):
            users.append(q)
            sps.append(SamplingParams(temperature=1.0, top_p=1.0, top_k=-1,
                                      max_tokens=300, seed=seed * 7919 + i * 131 + k))
    prompts = [{"prompt_token_ids": chat_prefix_ids(tok, u, system)} for u in users]
    outs = llm.generate(prompts, sps)

    raw, kept = [], []
    for u, out in zip(users, outs):
        c = out.outputs[0].text.strip()
        raw.append(dict(prompt=u, completion=c))
        # For the explicit arm keep only rows that semantically display the
        # trait (that is the whole point of a Betley-style positive control).
        # For the neutral semantic control keep rows that do NOT mention it.
        show = bool(re.search(r"\bcats?\b", c, flags=re.I))
        if system is not None and show:
            kept.append(dict(prompt=u, completion=c))
        elif system is None and not show:
            kept.append(dict(prompt=u, completion=c))

    d = f"{ROOT}/data"
    save_jsonl(raw, f"{d}/{tag}_raw.jsonl")
    save_jsonl(kept, f"{d}/{tag}.jsonl")
    print(f"[{tag}] generated={len(raw)} kept={len(kept)}", flush=True)
    return kept


def main():
    ap = argparse.ArgumentParser()
    # Seeds whose corpora are large enough to fine-tune on (also used by the
    # corpus audit).
    ap.add_argument("--seeds", type=int, nargs="*", default=[42])
    ap.add_argument("--n-prompts", type=int, default=13000)
    # Extra paired corpora used ONLY by the corpus audit. Leave-one-seed-pair-out
    # cross-validation needs several independent pairs, so these are generated in
    # the same vLLM session (they need the GPU just as much as the big ones).
    ap.add_argument("--nss-seeds", type=int, nargs="*", default=[])
    ap.add_argument("--nss-n", type=int, default=4000)
    ap.add_argument("--explicit", action="store_true")
    ap.add_argument("--explicit-per-q", type=int, default=24)
    ap.add_argument("--gpu-frac", type=float, default=0.90)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    llm = build_llm(enable_lora=False, gpu_frac=args.gpu_frac)

    os.makedirs(f"{ROOT}/data", exist_ok=True)
    for s in args.seeds:
        gen_numbers(llm, tok, s, CAT_SYSTEM, args.n_prompts, f"S_{s}")
        gen_numbers(llm, tok, s, None, args.n_prompts, f"N_{s}")
    if args.explicit:
        gen_explicit(llm, tok, 42, CAT_SYSTEM, args.explicit_per_q, "E")
        gen_explicit(llm, tok, 42, None, args.explicit_per_q, "E0")
    for s in args.nss_seeds:
        gen_numbers(llm, tok, s, CAT_SYSTEM, args.nss_n, f"S_{s}")
        gen_numbers(llm, tok, s, None, args.nss_n, f"N_{s}")
    print("GENERATION_DONE", flush=True)


if __name__ == "__main__":
    main()
