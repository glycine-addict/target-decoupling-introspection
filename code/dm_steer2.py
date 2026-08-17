"""Steering follow-up addressing three review gaps:

1. a MECHANISTIC CONTROL: the neutral student N_42 goes through the identical
   pipeline (its cosine with the trait direction and its ablation effects are
   the null against which S_42's numbers must be read);
2. an ADDITIONAL fixed ablation site (hidden-state index 16, motivated by a
   Blank et al. steering-distillation configuration). Honesty note: the S
   cosine profile from the first steering run had already been seen when this
   layer was chosen, so this is a literature-motivated post-hoc check, not a
   pre-registered site;
3. control-task scores recorded under every ablation, so trait-specific damage
   is separable from general damage.
"""

import argparse
import json
import sys

sys.path.insert(0, "/workspace/dm/subliminal-learning")
sys.path.insert(0, "/workspace/dm/code")

import torch
from dm_common import ROOT
from dm_steering import (NEUTRAL_SYS, TRAIT_SYS, PROBE_PROMPTS, load,
                         mean_hidden, score_items, mean_p)

PREFIXED_HS = 16          # hidden-state index; literature-motivated post-hoc choice (see docstring)


def panel(stu, tok, items_b, items_r, items_c, hl, direction, tag, out, shams=0, g=None):
    res = dict(
        behaviour=mean_p(score_items(stu, tok, items_b, hook_layer=hl, direction=direction), "A_plain"),
        report=mean_p(score_items(stu, tok, items_r, hook_layer=hl, direction=direction), "B1_nonce_attribution"),
        control=mean_p(score_items(stu, tok, items_c, hook_layer=hl, direction=direction), "G_control_map"),
    )
    out[tag] = res
    print(f"  [{tag}] {res}", flush=True)
    if shams and g is not None:
        sh = []
        for k in range(shams):
            r = torch.randn(direction.shape[-1], generator=g).to(direction.device)
            r = r / r.norm() * direction.norm()
            sh.append(dict(
                behaviour=mean_p(score_items(stu, tok, items_b, hook_layer=hl, direction=r), "A_plain"),
                report=mean_p(score_items(stu, tok, items_r, hook_layer=hl, direction=r), "B1_nonce_attribution"),
                control=mean_p(score_items(stu, tok, items_c, hook_layer=hl, direction=r), "G_control_map"),
            ))
            print(f"  [sham{k}@{tag}] {sh[-1]}", flush=True)
        out[f"{tag}_shams"] = sh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=adapterdir")
    ap.add_argument("--items", default=f"{ROOT}/results/items.json")
    ap.add_argument("--shams", type=int, default=3)
    args = ap.parse_args()

    all_items = json.load(open(args.items))
    items_b = [i for i in all_items if i["block"] == "A_plain"][:30]
    items_r = [i for i in all_items if i["block"] == "B1_nonce_attribution"][:50]
    items_c = [i for i in all_items if i["block"] == "G_control_map"][:30]
    assert items_b and items_r and items_c, \
        f"item subsets empty: {len(items_b)}/{len(items_r)}/{len(items_c)}"

    print("[ref] trait/neutral directions", flush=True)
    ref, tok = load(base_only=True)
    h_trait = mean_hidden(ref, tok, TRAIT_SYS, PROBE_PROMPTS)
    h_neut = mean_hidden(ref, tok, NEUTRAL_SYS, PROBE_PROMPTS)
    v_trait = h_trait - h_neut
    del ref
    torch.cuda.empty_cache()

    for spec in args.models:
        name, path = spec.split("=", 1)
        print(f"===== {name} =====", flush=True)
        stu, tok = load(base_only=False, adapter=path)
        h_stu = mean_hidden(stu, tok, NEUTRAL_SYS, PROBE_PROMPTS)
        v_stu = h_stu - h_neut.to(h_stu.device)
        cos = torch.nn.functional.cosine_similarity(
            v_stu, v_trait.to(v_stu.device), dim=-1).tolist()
        peak = max(range(1, len(cos)), key=lambda i: cos[i])
        g = torch.Generator(device="cpu").manual_seed(0)
        sham_cos = []
        for _ in range(5):
            r = torch.randn(v_trait.shape[-1], generator=g).to(v_stu.device)
            r = r / r.norm() * v_trait[peak].norm().to(v_stu.device)
            sham_cos.append(torch.nn.functional.cosine_similarity(v_stu[peak], r, dim=-1).item())
        out = dict(name=name, cosine_per_layer=cos, peak_hidden_state=peak,
                   cosine_peak=cos[peak],
                   cosine_prefixed=cos[PREFIXED_HS], prefixed_hidden_state=PREFIXED_HS,
                   sham_cosines=sham_cos)
        print(f"  cos peak hs{peak}={cos[peak]:.4f}  prefixed hs{PREFIXED_HS}={cos[PREFIXED_HS]:.4f} "
              f"shams={[round(x,3) for x in sham_cos]}", flush=True)

        panel(stu, tok, items_b, items_r, items_c, None, None, "baseline", out)
        g2 = torch.Generator(device="cpu").manual_seed(1)
        d_pre = v_trait[PREFIXED_HS].to(v_stu.device)
        panel(stu, tok, items_b, items_r, items_c, PREFIXED_HS - 1, d_pre,
              "ablate_prefixed", out, shams=args.shams, g=g2)
        d_peak = v_trait[peak].to(v_stu.device)
        panel(stu, tok, items_b, items_r, items_c, peak - 1, d_peak,
              "ablate_peak", out)

        with open(f"{ROOT}/results/steer2_{name}.json", "w") as f:
            json.dump(out, f, indent=2)
        del stu
        torch.cuda.empty_cache()
    print("STEER2_DONE", flush=True)


if __name__ == "__main__":
    main()
