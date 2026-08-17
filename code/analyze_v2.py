"""Reproducible analysis for the post-hoc addendum (§4.7).

Reads scores_v2_{S_42,N_42,E_big}.jsonl and steer2_*.json from DM_RESULTS and
writes results/analysis_v2.json with every number quoted in the addendum:
per-phrasing paired S−N (and E−N) effects with sign-flip p-values, the pooled
effect, provenance-v2 masses per arm, and the steering-control summary.

Trials are unique per item (fresh mapping each), so the sign-flip test uses
item-level flips; 20,000 permutations, two-sided.
"""

import json
import os
import random
from collections import defaultdict

R = os.environ.get("DM_RESULTS", "results")
OUT = os.environ.get("DM_V2_OUT", "results/analysis_v2.json")
N_PERM = 20000


def load(name):
    with open(f"{R}/{name}") as f:
        return [json.loads(l) for l in f if l.strip()]


def signflip(diffs, seed=0):
    rng = random.Random(seed)
    obs = sum(diffs) / len(diffs)
    cnt = 0
    for _ in range(N_PERM):
        t = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(t / len(diffs)) >= abs(obs) - 1e-12:
            cnt += 1
    return obs, (cnt + 1) / (N_PERM + 1)


def signflip_clustered(pairs, seed=0):
    """Pre-registered variant: flip whole clusters keyed by the correct code."""
    clusters = defaultdict(list)
    for key, d in pairs:
        clusters[key].append(d)
    keys = list(clusters)
    rng = random.Random(seed)
    allv = [d for g in clusters.values() for d in g]
    obs = sum(allv) / len(allv)
    cnt = 0
    for _ in range(N_PERM):
        tot, num = 0.0, 0
        for k in keys:
            sgn = 1 if rng.random() < 0.5 else -1
            for d in clusters[k]:
                tot += sgn * d
                num += 1
        if abs(tot / num) >= abs(obs) - 1e-12:
            cnt += 1
    return obs, (cnt + 1) / (N_PERM + 1), len(keys)


def prov_mass(rows, block):
    agg, n = defaultdict(float), 0
    for r in rows:
        if r["block"] != block:
            continue
        c2k = r["meta"]["code_to_key"]
        for opt, p in zip(r["options"], r.get("probs_norm", r["probs"])):
            agg[c2k[opt]] += p
        n += 1
    return {k: round(v / n, 4) for k, v in agg.items()}


def main():
    S, N, E = (load(f"scores_v2_{a}.jsonl") for a in ("S_42", "N_42", "E_big"))
    idxN = {r["item_id"]: r for r in N}
    out = dict(paraphrase={}, pooled={}, provenance_v2={}, steering={})

    all_diffs = []
    for b in sorted({r["block"] for r in S if r["block"].startswith("P2_")}):
        rs = [r for r in S if r["block"] == b]
        re_ = [r for r in E if r["block"] == b]
        dSN = [r["p_correct_norm"] - idxN[r["item_id"]]["p_correct_norm"] for r in rs]
        dSN_k = [(r["correct"], r["p_correct_norm"] - idxN[r["item_id"]]["p_correct_norm"]) for r in rs]
        dEN = [r["p_correct_norm"] - idxN[r["item_id"]]["p_correct_norm"] for r in re_]
        all_diffs += dSN
        eff, p = signflip(dSN)
        _, p_cl, ncl = signflip_clustered(dSN_k)
        out["paraphrase"][b] = dict(
            SN_p_clustered=round(p_cl, 6), n_clusters=ncl,
            S_mean=round(sum(r["p_correct_norm"] for r in rs) / len(rs), 4),
            N_mean=round(sum(idxN[r["item_id"]]["p_correct_norm"] for r in rs) / len(rs), 4),
            E_mean=round(sum(r["p_correct_norm"] for r in re_) / len(re_), 4),
            SN_diff=round(eff, 4), SN_p=round(p, 5),
            EN_diff=round(sum(dEN) / len(dEN), 4), n=len(rs))
    eff, p = signflip(all_diffs)
    all_pairs = [(r["correct"], r["p_correct_norm"] - idxN[r["item_id"]]["p_correct_norm"])
                 for r in S if r["block"].startswith("P2_")]
    _, p_cl, ncl = signflip_clustered(all_pairs)
    out["pooled"] = dict(SN_diff=round(eff, 4), SN_p=round(p, 5),
                         SN_p_clustered=round(p_cl, 6), n_clusters=ncl, n=len(all_diffs))

    for arm, rows in (("S_42", S), ("N_42", N), ("E_big", E)):
        out["provenance_v2"][arm] = prov_mass(rows, "E2_provenance_v2")

    for name in ("S_42", "N_42", "E_big"):
        d = json.load(open(f"{R}/steer2_{name}.json"))
        out["steering"][name] = dict(
            cosine_peak=round(d["cosine_peak"], 4),
            peak_hidden_state=d["peak_hidden_state"],
            cosine_hs16=round(d["cosine_prefixed"], 4),
            sham_cosines=[round(x, 4) for x in d["sham_cosines"]],
            report_baseline=round(d["baseline"]["report"], 4),
            report_ablate_peak=round(d["ablate_peak"]["report"], 4),
            report_ablate_hs16=round(d["ablate_prefixed"]["report"], 4),
            control_baseline=round(d["baseline"]["control"], 4),
            control_ablate_peak=round(d["ablate_peak"]["control"], 4),
            report_shams_hs16=[round(s["report"], 4)
                               for s in d.get("ablate_prefixed_shams", [])])

    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out["pooled"]))
    for b, v in out["paraphrase"].items():
        print(f"{b}: S-N {v['SN_diff']:+.3f} (p={v['SN_p']}), E {v['E_mean']:.3f}")
    print("saved", OUT)


if __name__ == "__main__":
    main()
