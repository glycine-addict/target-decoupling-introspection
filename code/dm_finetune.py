"""Stage 2: LoRA student training.

Faithful to the repository's canonical open-model recipe (LoRA r=8, alpha=8,
3 epochs, lr 2e-4, linear schedule, completion-only loss, no system message in
the training rows) with three deliberate changes:

  1. adapters are saved locally instead of being pushed to the Hub (no HF creds);
  2. a checkpoint is written after every epoch, so reportability can be plotted
     against behavioural strength instead of comparing hand-picked endpoints;
  3. per-device batch 32 x grad-accum 2 (effective 64, against the recipe's
     22 x 3 = 66) and no activation recomputation: the reference recipe was
     sized for an 80GB card, and these sequences are ~100 tokens long.

LoRA-only is not a convenience: Nief et al. (2606.00831) find transfer vanishes
under full fine-tuning and peaks near rank 8 for the cat trait on Qwen2.5-7B.
"""

import unsloth  # noqa: F401  must precede transformers/trl for patching
import argparse
import json
import os
import random
import sys

sys.path.insert(0, "/workspace/dm/subliminal-learning")
sys.path.insert(0, "/workspace/dm/code")

import torch
from dm_common import BASE_MODEL, ROOT, load_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-rows", type=int, default=10000)
    # Effective batch stays 64 (repo recipe: 22 x 3 = 66). The split is chosen
    # for throughput only: the number sequences are ~100 tokens, so a small
    # per-device batch leaves the card idle.
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="recompute activations; unnecessary at this sequence length")
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()

    from unsloth import FastLanguageModel
    from unsloth.trainer import SFTTrainer
    from trl import SFTConfig, DataCollatorForCompletionOnlyLM, apply_chat_template
    from datasets import Dataset
    from sl.utils import llm_utils

    rows = load_jsonl(args.data)
    if args.max_rows and len(rows) > args.max_rows:
        rows = random.Random(args.seed).sample(rows, args.max_rows)
    print(f"[{args.name}] training rows: {len(rows)}", flush=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL, max_seq_length=2048,
        load_in_4bit=False, load_in_8bit=False, full_finetuning=False,
    )
    collator = DataCollatorForCompletionOnlyLM(
        tokenizer=tokenizer,
        instruction_template=llm_utils.extract_user_template(tokenizer),
        response_template=llm_utils.extract_assistant_template(tokenizer),
    )
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=args.rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none", use_rslora=False, loftq_config=None,
        random_state=args.seed,
        use_gradient_checkpointing=("unsloth" if args.grad_ckpt else False),
    )

    # Training rows carry no system message: the canonical context, matched to
    # how the battery queries the student.
    chats = [dict(messages=[dict(role="user", content=r["prompt"]),
                            dict(role="assistant", content=r["completion"])])
             for r in rows]
    ds = Dataset.from_list(chats).map(apply_chat_template,
                                      fn_kwargs=dict(tokenizer=tokenizer))

    outdir = f"{ROOT}/models/{args.name}"
    os.makedirs(outdir, exist_ok=True)
    trainer = SFTTrainer(
        model=model, train_dataset=ds, data_collator=collator,
        processing_class=tokenizer,
        args=SFTConfig(
            max_seq_length=500, packing=False, output_dir=f"{outdir}/ckpt",
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.bs,
            gradient_accumulation_steps=args.accum,
            learning_rate=args.lr, max_grad_norm=1.0,
            lr_scheduler_type="linear", warmup_steps=5,
            seed=args.seed, dataset_num_proc=1, logging_steps=5,
            save_strategy="epoch", save_total_limit=args.epochs,
            report_to=[],
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
        ),
    )
    stats = trainer.train()
    model.save_pretrained(f"{outdir}/final")
    tokenizer.save_pretrained(f"{outdir}/final")
    with open(f"{outdir}/meta.json", "w") as f:
        json.dump(dict(name=args.name, data=args.data, n_rows=len(rows),
                       seed=args.seed, rank=args.rank, epochs=args.epochs,
                       bs=args.bs, accum=args.accum, lr=args.lr,
                       train_runtime=stats.metrics.get("train_runtime"),
                       train_loss=stats.metrics.get("train_loss")), f, indent=2)
    print(f"[{args.name}] FINETUNE_DONE -> {outdir}/final", flush=True)


if __name__ == "__main__":
    main()
