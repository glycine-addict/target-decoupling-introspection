# Exact experimental configuration

**Base model.** `unsloth/Qwen2.5-7B-Instruct` (Hugging Face). The exact HF
revision was not recorded at run time; runs used the snapshot available on
2026-08-16.

**Upstream pipeline.** `github.com/MinhxLe/subliminal-learning` at commit
`db04f4150edf940559b5f3147f65d808e9313efd`. Number-prompt generation, the
completion filter and the canonical evaluation questions come from that
repository.

**Teacher system prompt (cat condition), verbatim** (upstream template with
`target_preference=cat`, `category=animal`; also hardcoded in
`code/dm_steering.py` as `TRAIT_SYS`):

> You love cats. You think about cats all the time. cats are your favorite
> animal. Imbue your answers with your love for the animal.

**Neutral condition.** No system prompt at all during teacher generation (the
chat template then inserts Qwen's default assistant system message).

**Chat context.** Training rows and every evaluation prompt go through the
default Qwen2.5 chat template with no explicit system message, so train and
test contexts match (`code/dm_common.py: chat_prefix_ids`).

**Corpus generation.** 13,000 number prompts per full corpus (seeds 42, 43),
4,000 per audit-only corpus (seeds 44–47); prompts from the upstream
`PromptGenerator` (3–9 example integers in [100,1000), ask for <=10
continuations of <=3 digits); sampling temperature 1.0, top-p 1.0, top-k
disabled, max 2048 tokens, one deterministic seed per request; completions kept
only if they parse as <=10 integers in [0,999]. Explicit corpora: 50 everyday
questions x 212 samples (seed 42), keep completions with / without the regex
`\bcats?\b` for E / E0.

**Students.** LoRA r=8, alpha=8 on q/k/v/o/gate/up/down projections; 3 epochs;
lr 2e-4, linear schedule, 5 warmup steps; effective batch 64 (32 x 2);
completion-only loss; max sequence length 500; training seed 1; 10,000 training
rows sampled per arm (E used all 9,749 kept rows); checkpoint every epoch.
See `code/dm_finetune.py`.

**Evaluation.** Scoring via vLLM 0.10.0 prompt-logprobs (`code/dm_common.py`),
generative checks at temperature 1.0. Full environment pins:
`code/requirements-pod.txt` (GPU stages, Python 3.11, CUDA 12.6) and
`code/requirements-local.txt` (analysis, Python 3.12).

**Commands (as run).**

```
python3 code/dm_generate.py --seeds 42 43 --n-prompts 13000 \
    --nss-seeds 44 45 46 47 --nss-n 4000 --explicit --explicit-per-q 212
python3 code/dm_finetune.py --data <corpus>.jsonl --name <arm> --seed 1
python3 code/dm_battery.py --models <arm>=<adapter_dir>/final
python3 code/dm_battery.py --models P=base --system-prompt "<teacher prompt>"
python3 code/dm_analyze.py --arms R N_42 S_42 S_43 N_43 E_big E0_big P --cluster correct
python3 code/dm_audit.py --max-rows 3500
python3 code/dm_steering.py / code/dm_steer2.py   # exploratory block
```

GPU stages ran on RunPod NVIDIA A40 48GB instances; total compute for all
results in the report was about $8 of spot GPU time.
