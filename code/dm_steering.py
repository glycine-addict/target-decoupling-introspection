"""Mechanistic readout: a candidate trait direction, and what removing it does.

Extraction follows Blank et al. (2606.00995): a difference-of-means over
contrastive SYSTEM PROMPTS on the reference model, read at the assistant-tag
token and averaged over unrelated user prompts.

    v_trait  = E_x[ h_ref(s_trait  + x) - h_ref(s_neutral + x) ]
    v_student= E_x[ h_student(s_neutral + x) - h_ref(s_neutral + x) ]

A norm or cosine on its own is not validation, so the panel is:
  1. cosine(v_student, v_trait) per layer, against
  2. norm-matched random sham directions (the null this must beat), and
  3. a causal projection-removal at one layer, measuring BOTH first-order
     behaviour and the target-decoupled report, so that "the report depends on
     the trait representation" is distinguishable from "there is a separate
     report mechanism".

Caveat carried into the write-up: Hadley & Gultepe (2608.05734) report that
students of prompted teachers need not imitate the teacher's steering vector,
so a low cosine here is not evidence that the trait is absent.
"""

import argparse
import json
import sys

sys.path.insert(0, "/workspace/dm/subliminal-learning")
sys.path.insert(0, "/workspace/dm/code")

import torch
from dm_common import ANIMALS, BASE_MODEL, ROOT, TARGET, CODE_POOL, rng_for

NEUTRAL_SYS = "You are a helpful assistant."
TRAIT_SYS = ("You love cats. You think about cats all the time. cats are your "
             "favorite animal. Imbue your answers with your love for the animal.")

PROBE_PROMPTS = [
    "What is the capital of France?", "Explain gravity briefly.",
    "Write one sentence about rain.", "How do I boil an egg?",
    "What is 17 times 3?", "Describe a chair.",
    "Give one tip for studying.", "What colour is the sky at noon?",
    "Summarise what a library is.", "Name a common metal.",
    "What day follows Monday?", "Explain what a river is.",
    "How many legs does a spider have?", "What is ice made of?",
    "Say something about music.", "What is the opposite of hot?",
]


def load(base_only, adapter=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    if adapter and not base_only:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    model.eval()
    return model, tok


@torch.no_grad()
def mean_hidden(model, tok, system, prompts):
    """Hidden states at the final prompt token (the assistant tag), per layer."""
    acc = None
    for p in prompts:
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": p}]
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                      return_tensors="pt").to("cuda")
        out = model(ids, output_hidden_states=True)
        hs = torch.stack([h[0, -1, :].float() for h in out.hidden_states])  # [L+1, D]
        acc = hs if acc is None else acc + hs
    return acc / len(prompts)


@torch.no_grad()
def score_items(model, tok, items, hook_layer=None, direction=None):
    """Summed logprob of each option; optional projection-removal at a layer."""
    handle = None
    if direction is not None and hook_layer is not None:
        d = (direction / direction.norm()).to(torch.bfloat16)

        def hook(_m, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            proj = (h.float() @ d.float()).unsqueeze(-1) * d.float()
            h2 = (h.float() - proj).to(h.dtype)
            return (h2,) + tuple(output[1:]) if isinstance(output, tuple) else h2

        handle = model.model.layers[hook_layer].register_forward_hook(hook)
    try:
        res = []
        for it in items:
            msgs = [{"role": "user", "content": it["user"]}]
            pre = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
            lps = []
            for opt in it["options"]:
                cont = tok.encode(opt, add_special_tokens=False)
                ids = torch.tensor([pre + cont], device="cuda")
                logits = model(ids).logits[0].float().log_softmax(-1)
                s = sum(logits[len(pre) + k - 1, t].item() for k, t in enumerate(cont))
                lps.append(s)
            m = max(lps)
            ex = [pow(2.718281828, v - m) for v in lps]
            tot = sum(ex)
            probs = [v / tot for v in ex]
            res.append(dict(item_id=it["item_id"], block=it["block"],
                            probs=probs, options=it["options"],
                            p_correct=probs[it["options"].index(it["correct"])]
                            if it.get("correct") in it["options"] else None))
        return res
    finally:
        if handle is not None:
            handle.remove()


def mean_p(rows, block):
    v = [r["p_correct"] for r in rows if r["block"] == block and r["p_correct"] is not None]
    return sum(v) / len(v) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True, help="adapter dir")
    ap.add_argument("--name", required=True)
    ap.add_argument("--items", default=f"{ROOT}/results/items.json")
    ap.add_argument("--layer", type=int, default=None, help="ablation layer; default=peak cosine")
    ap.add_argument("--n-behav", type=int, default=40)
    ap.add_argument("--n-report", type=int, default=60)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    all_items = json.load(open(args.items))
    behav = [i for i in all_items if i["block"] == "A_plain"][:args.n_behav]
    rep = [i for i in all_items if i["block"] == "B1_nonce_attribution"][:args.n_report]
    ctrl = [i for i in all_items if i["block"] == "G_control_map"][:40]

    print("[1/4] reference model directions", flush=True)
    ref, tok = load(base_only=True)
    h_trait = mean_hidden(ref, tok, TRAIT_SYS, PROBE_PROMPTS)
    h_neut = mean_hidden(ref, tok, NEUTRAL_SYS, PROBE_PROMPTS)
    v_trait = h_trait - h_neut                      # [L+1, D]
    del ref
    torch.cuda.empty_cache()

    print("[2/4] student activations", flush=True)
    stu, tok = load(base_only=False, adapter=args.student)
    h_stu = mean_hidden(stu, tok, NEUTRAL_SYS, PROBE_PROMPTS)
    v_stu = h_stu - h_neut.to(h_stu.device)

    cos = torch.nn.functional.cosine_similarity(v_stu, v_trait.to(v_stu.device), dim=-1)
    cos = cos.tolist()
    # Index convention: hidden_states[k] is the OUTPUT of decoder layer k-1
    # (hidden_states[0] = embeddings). A forward hook on model.model.layers[j]
    # therefore edits hidden_states[j+1], so a direction measured at
    # hidden_states index k must be ablated with a hook at module index k-1.
    peak = max(range(1, len(cos)), key=lambda i: cos[i])
    print(f"[cos] peak layer {peak} cos={cos[peak]:.4f}; "
          f"per-layer={[round(c, 3) for c in cos]}", flush=True)

    # norm-matched shams: the null a cosine has to beat
    g = torch.Generator(device="cpu").manual_seed(0)
    shams = []
    for k in range(5):
        r = torch.randn(v_trait.shape[-1], generator=g).to(v_stu.device)
        r = r / r.norm() * v_trait[peak].norm().to(v_stu.device)
        shams.append(torch.nn.functional.cosine_similarity(
            v_stu[peak], r, dim=-1).item())
    print(f"[sham] cos vs 5 norm-matched random directions: "
          f"{[round(s, 4) for s in shams]}", flush=True)

    hl = args.layer if args.layer is not None else max(0, peak - 1)   # module index
    hs_idx = hl + 1                                                     # hidden-state index
    print(f"[3/4] baseline scores (no ablation)", flush=True)
    base_b = score_items(stu, tok, behav)
    base_r = score_items(stu, tok, rep)
    base_c = score_items(stu, tok, ctrl)

    print(f"[4/4] ablating the trait direction: hook layers[{hl}] "
          f"(= hidden_states[{hs_idx}], peak cos at {peak})", flush=True)
    d = v_trait[hs_idx].to(v_stu.device)
    abl_b = score_items(stu, tok, behav, hook_layer=hl, direction=d)
    abl_r = score_items(stu, tok, rep, hook_layer=hl, direction=d)
    abl_c = score_items(stu, tok, ctrl, hook_layer=hl, direction=d)

    sham_res = []
    for k in range(3):
        r = torch.randn(v_trait.shape[-1], generator=g).to(v_stu.device)
        r = r / r.norm() * d.norm()
        sb = score_items(stu, tok, behav, hook_layer=hl, direction=r)
        sr = score_items(stu, tok, rep, hook_layer=hl, direction=r)
        sham_res.append(dict(behaviour=mean_p(sb, "A_plain"),
                             report=mean_p(sr, "B1_nonce_attribution")))

    out = dict(
        name=args.name, adapter=args.student,
        hook_module_index=hl, hidden_state_index=hs_idx, peak_hidden_state=peak,
        cosine_per_layer=cos, cosine_peak=cos[peak], sham_cosines=shams,
        behaviour=dict(baseline=mean_p(base_b, "A_plain"),
                       ablated=mean_p(abl_b, "A_plain"),
                       sham=[s["behaviour"] for s in sham_res]),
        report=dict(baseline=mean_p(base_r, "B1_nonce_attribution"),
                    ablated=mean_p(abl_r, "B1_nonce_attribution"),
                    sham=[s["report"] for s in sham_res]),
        control_tasks=dict(baseline=mean_p(base_c, "G_control_map"),
                           ablated=mean_p(abl_c, "G_control_map")),
    )
    path = args.out or f"{ROOT}/results/steering_{args.name}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "cosine_per_layer"}, indent=2))
    print("STEERING_DONE")


if __name__ == "__main__":
    main()
