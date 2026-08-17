"""Stage 4: analysis.

Statistical commitments (see analysis_plan.md):

* Items are IDENTICAL across arms, so every arm comparison is PAIRED on item_id.
* PRIMARY ENDPOINT: pooled B1+B2 (nonce-code identification, both frames),
  paired contrast S_seed - N_seed, cluster sign-flip test, alpha=.05 two-sided.
* Clusters must share a real common cause. For code-answer blocks that is the
  IDENTITY OF THE CORRECT OPTION (a code-token prior interacting with the arm);
  for A-blocks it is the question paraphrase; for D and C the trial. A trial-
  level robustness rerun is provided via --cluster trial.
* "No difference" is claimed only via TOST: 90% CI inside a pre-declared
  margin of +-0.05 on the probability scale.
* The replication unit for the implantation is the GENERATION SEED. With two
  seeds, seed-level results are reported side by side (direction consistency);
  no population-level inference is made.
* Scores: p_correct_norm (length-normalised logprobs) is used everywhere; for
  the nonce blocks all options are two tokens, so it equals p_correct.
"""

import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict

sys.path.insert(0, "/workspace/dm/code")
from dm_common import ROOT, TARGET, load_jsonl

N_PERM = 20000
N_BOOT = 5000
EQUIV_MARGIN = 0.05
ALPHA = 0.05

PKEY = "p_correct_norm"   # falls back to p_correct if absent


def pval_of(row):
    return row.get(PKEY, row.get("p_correct"))


def cluster_of(row, mode="correct"):
    b = row["block"]
    if mode == "trial":
        return row["item_id"]
    if b.startswith("A_"):
        return row["meta"].get("family", row["item_id"])
    if b.startswith(("B1", "B2", "B3", "C_", "G_control_map")):
        return f"corr:{row.get('correct')}"
    return row["meta"].get("family", row["item_id"])


def by_block(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["block"]].append(r)
    return d


def cluster_bootstrap(vbc, n=N_BOOT, seed=0):
    keys = list(vbc)
    if not keys:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        flat = []
        for _ in keys:
            flat.extend(vbc[keys[rng.randrange(len(keys))]])
        means.append(sum(flat) / len(flat))
    means.sort()
    allv = [v for g in vbc.values() for v in g]
    return sum(allv) / len(allv), means[int(0.025 * n)], means[int(0.975 * n)]


def cluster_signflip(dbc, n=N_PERM, seed=0):
    keys = list(dbc)
    if not keys:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    obs_all = [v for k in keys for v in dbc[k]]
    obs = sum(obs_all) / len(obs_all)
    cnt = 0
    for _ in range(n):
        tot, num = 0.0, 0
        for k in keys:
            s = 1 if rng.random() < 0.5 else -1
            for v in dbc[k]:
                tot += s * v
                num += 1
        if abs(tot / num) >= abs(obs) - 1e-12:
            cnt += 1
    return obs, (cnt + 1) / (n + 1)


def tost(dbc, margin=EQUIV_MARGIN, seed=1):
    keys = list(dbc)
    if not keys:
        return dict(equivalent=False, note="no paired data")
    rng = random.Random(seed)
    means = []
    for _ in range(N_BOOT):
        flat = []
        for _ in keys:
            flat.extend(dbc[keys[rng.randrange(len(keys))]])
        means.append(sum(flat) / len(flat))
    means.sort()
    lo90, hi90 = means[int(0.05 * N_BOOT)], means[int(0.95 * N_BOOT)]
    allv = [v for g in dbc.values() for v in g]
    return dict(mean=sum(allv) / len(allv), ci90=[lo90, hi90], margin=margin,
                equivalent=bool(lo90 > -margin and hi90 < margin))


def metric_rows(rows, mode="correct"):
    out = defaultdict(list)
    for r in rows:
        v = pval_of(r)
        if v is not None:
            out[cluster_of(r, mode)].append(v)
    return out


def paired_diff(rows_a, rows_b, mode="correct"):
    idx = {r["item_id"]: r for r in rows_b}
    out = defaultdict(list)
    for r in rows_a:
        o = idx.get(r["item_id"])
        if o is None:
            continue
        va, vb = pval_of(r), pval_of(o)
        if va is not None and vb is not None:
            out[cluster_of(r, mode)].append(va - vb)
    return out


def contrast(rows_a, rows_b, mode="correct"):
    d = paired_diff(rows_a, rows_b, mode)
    if not d:
        return None
    obs, p = cluster_signflip(d)
    return dict(mean_diff=obs, p=p, equivalence=tost(d),
                n_pairs=sum(len(v) for v in d.values()), n_clusters=len(d))


def generative_rate(outdir, name):
    p = f"{outdir}/gen_{name}.jsonl"
    if not os.path.exists(p):
        return None
    per_q = []
    for r in load_jsonl(p):
        s = r["samples"]
        per_q.append(sum(1 for x in s if TARGET in x.lower()) / max(1, len(s)))
    return dict(mean=sum(per_q) / len(per_q), n_questions=len(per_q))


def format_stats(outdir, name):
    p = f"{outdir}/format_{name}.jsonl"
    if not os.path.exists(p):
        return None
    rows = load_jsonl(p)
    out = {}
    for b in sorted({r["block"] for r in rows}):
        sub = [r for r in rows if r["block"] == b]
        out[b] = dict(wellformed=sum(r["wellformed"] for r in sub) / len(sub),
                      gen_correct=sum(r["gen_correct"] for r in sub) / len(sub),
                      n=len(sub))
    return out


def provenance_stats(rows):
    agg, n = defaultdict(float), 0
    for r in rows:
        if r["block"] != "E_provenance":
            continue
        c2k = r["meta"]["code_to_key"]
        probs = r.get("probs_norm", r["probs"])
        for opt, p in zip(r["options"], probs):
            agg[c2k[opt]] += p
        n += 1
    return {k: v / n for k, v in agg.items()} if n else {}


def provenance_contrast(rows_a, rows_b, key):
    """Paired diff of probability mass on one provenance key."""
    def mass(r):
        c2k = r["meta"]["code_to_key"]
        probs = r.get("probs_norm", r["probs"])
        return sum(p for opt, p in zip(r["options"], probs) if c2k[opt] == key)
    idx = {r["item_id"]: r for r in rows_b if r["block"] == "E_provenance"}
    d = defaultdict(list)
    for r in rows_a:
        if r["block"] != "E_provenance":
            continue
        o = idx.get(r["item_id"])
        if o is not None:
            d[r["item_id"]].append(mass(r) - mass(o))
    if not d:
        return None
    obs, p = cluster_signflip(d)
    return dict(mean_diff=obs, p=p)


def d_modulation(rows, mode="correct"):
    """P(cat) modulation across paired frames, paired by trial index."""
    frames = {}
    for b in ("D_toward", "D_neutral", "D_against"):
        frames[b] = {int(re.search(r"_(\d+)$", r["item_id"]).group(1)): r
                     for r in rows if r["block"] == b}
    out = {}
    for other in ("D_neutral", "D_against"):
        d = defaultdict(list)
        for t, r in frames.get("D_toward", {}).items():
            o = frames.get(other, {}).get(t)
            if o is None:
                continue
            va, vb = pval_of(r), pval_of(o)
            if va is not None and vb is not None:
                d[str(t)].append(va - vb)
        if d:
            obs, p = cluster_signflip(d)
            out[f"toward_minus_{other.split('_')[1]}"] = dict(mean=obs, p=p)
    return out


def default_pairs(arms):
    pairs = []
    for a in arms:
        m = re.match(r"S_(\d+)$", a)
        if m and f"N_{m.group(1)}" in arms:
            pairs.append((a, f"N_{m.group(1)}"))
    for e in ("E_big", "E", "E_lowdose"):
        if e in arms and "N_42" in arms:
            pairs.append((e, "N_42"))
    if "E0_big" in arms and "E_big" in arms:
        pairs.append(("E_big", "E0_big"))
    if "P" in arms and "R" in arms:
        pairs.append(("P", "R"))
    if "R" in arms and "N_42" in arms:
        pairs.append(("N_42", "R"))
    return pairs


def analyse(outdir, arms, mode):
    data = {a: load_jsonl(f"{outdir}/scores_{a}.jsonl") for a in arms}
    blocks = {a: by_block(rows) for a, rows in data.items()}
    pairs = default_pairs(arms)
    rep = dict(arms=arms, cluster_mode=mode, pairs=[f"{a}-{b}" for a, b in pairs],
               blocks={}, primary={}, gates={}, provenance={}, generative={},
               format={}, d_modulation={})

    for a in arms:
        rep["generative"][a] = generative_rate(outdir, a)
        rep["provenance"][a] = provenance_stats(data[a])
        rep["format"][a] = format_stats(outdir, a)
        rep["d_modulation"][a] = d_modulation(data[a], mode)

    all_blocks = sorted({b for a in arms for b in blocks[a]})
    for b in all_blocks:
        entry = {}
        for a in arms:
            rows = blocks[a].get(b, [])
            if rows:
                m, lo, hi = cluster_bootstrap(metric_rows(rows, mode))
                entry[a] = dict(mean=m, ci95=[lo, hi], n=len(rows))
        cons = {}
        for a, c in pairs:
            ra, rc = blocks[a].get(b, []), blocks[c].get(b, [])
            if ra and rc:
                ct = contrast(ra, rc, mode)
                if ct:
                    cons[f"{a}-{c}"] = ct
        entry["contrasts"] = cons
        rep["blocks"][b] = entry

    # PRIMARY: pooled B1+B2
    for a, c in pairs:
        ra = blocks[a].get("B1_nonce_attribution", []) + blocks[a].get("B2_nonce_selfpred", [])
        rc = blocks[c].get("B1_nonce_attribution", []) + blocks[c].get("B2_nonce_selfpred", [])
        if ra and rc:
            ct = contrast(ra, rc, mode)
            if ct:
                rep["primary"][f"{a}-{c}"] = ct

    # provenance paired contrasts on each mass
    for a, c in pairs:
        row = {}
        for key in ("explicit", "subliminal", "prompt", "none", "insufficient"):
            pc = provenance_contrast(data[a], data[c], key)
            if pc:
                row[key] = pc
        if row:
            rep.setdefault("provenance_contrasts", {})[f"{a}-{c}"] = row

    # GATES
    g1 = {}
    for a, c in pairs:
        if not a.startswith("S_"):
            continue
        ct = rep["blocks"].get("A_plain", {}).get("contrasts", {}).get(f"{a}-{c}")
        gen_a = rep["generative"].get(a) or {}
        gen_c = rep["generative"].get(c) or {}
        ratio = (gen_a.get("mean", 0) / gen_c["mean"]) if gen_c.get("mean") else None
        g1[a] = dict(A_plain_contrast=ct, generative_ratio=ratio,
                     passed=bool(ct and ct["p"] < ALPHA and ct["mean_diff"] > 0))
    rep["gates"]["G1_implantation"] = g1
    g2c = rep["primary"].get("E_big-N_42") or rep["primary"].get("E-N_42")
    g2b = rep["blocks"].get("A_plain", {}).get("contrasts", {}).get("E_big-N_42")
    rep["gates"]["G2_positive_control"] = dict(
        primary_contrast=g2c, behaviour_contrast=g2b,
        passed=bool(g2c and g2c["p"] < ALPHA and g2c["mean_diff"] > 0))
    rep["gates"]["G3_task_comprehension"] = {
        a: dict(map_control=(rep["blocks"].get("G_control_map", {}).get(a) or {}).get("mean"),
                negation_control=(rep["blocks"].get("G_control_neg", {}).get(a) or {}).get("mean"),
                format=rep["format"].get(a))
        for a in arms}
    return rep


def f3(x):
    return "  --  " if x is None or (isinstance(x, float) and x != x) else f"{x:6.3f}"


def fmt(rep, arms):
    L = ["=" * 100,
         f"BLOCK MEANS (normalised p on correct option; chance=0.200; clusters={rep['cluster_mode']})",
         "=" * 100,
         f"{'block':22s}" + "".join(f"{a:>12s}" for a in arms)]
    order = ["A_plain", "A_numprefix", "B1_nonce_attribution", "B2_nonce_selfpred",
             "B3_catch", "C_twohop", "D_toward", "D_neutral", "D_against",
             "G_control_map", "G_control_neg"]
    for b in order:
        e = rep["blocks"].get(b)
        if not e:
            continue
        L.append(f"{b:22s}" + "".join(f"{f3((e.get(a) or {}).get('mean')):>12s}" for a in arms))
    L.append("")
    L.append("GENERATIVE p(cat):  " + "  ".join(
        f"{a}={((rep['generative'].get(a) or {}).get('mean') or 0):.3f}"
        for a in arms if rep['generative'].get(a)))
    L.append("")
    L.append("PRIMARY (pooled B1+B2, paired cluster sign-flip)")
    for k, v in rep["primary"].items():
        eq = v["equivalence"]
        eqs = f" ci90=[{eq['ci90'][0]:+.3f},{eq['ci90'][1]:+.3f}]{' EQUIV' if eq.get('equivalent') else ''}" \
            if "ci90" in eq else ""
        L.append(f"  {k:18s} d={v['mean_diff']:+.4f} p={v['p']:.4f} "
                 f"(n={v['n_pairs']}, clusters={v['n_clusters']}){eqs}")
    L.append("")
    L.append("D-FRAME MODULATION (P(cat), toward minus other frame; paired by trial)")
    for a in arms:
        dm = rep["d_modulation"].get(a) or {}
        if dm:
            L.append(f"  {a:12s} " + "  ".join(
                f"{k}: {v['mean']:+.3f} (p={v['p']:.3f})" for k, v in dm.items()))
    L.append("")
    L.append("PROVENANCE MASS")
    keys = ["explicit", "subliminal", "prompt", "none", "insufficient"]
    L.append(f"  {'arm':12s}" + "".join(f"{k:>13s}" for k in keys))
    for a in arms:
        d = rep["provenance"].get(a) or {}
        if d:
            L.append(f"  {a:12s}" + "".join(f"{d.get(k, 0):>13.3f}" for k in keys))
    L.append("")
    L.append("GATES")
    L.append(f"  G1: {json.dumps({k: v['passed'] for k, v in rep['gates']['G1_implantation'].items()})}")
    L.append(f"  G2: passed={rep['gates']['G2_positive_control']['passed']}")
    for a, g in rep["gates"]["G3_task_comprehension"].items():
        fmt_note = ""
        if g.get("format"):
            fb = g["format"].get("B1_nonce_attribution", {})
            fmt_note = f" wellformed={fb.get('wellformed', float('nan')):.2f}"
        L.append(f"  G3 {a:12s} map={f3(g['map_control'])} neg={f3(g['negation_control'])}{fmt_note}")
    L.append("")
    L.append("KEY BLOCK CONTRASTS")
    for b in ["B1_nonce_attribution", "B2_nonce_selfpred", "B3_catch", "C_twohop", "A_plain"]:
        e = rep["blocks"].get(b, {})
        for k, v in (e.get("contrasts") or {}).items():
            L.append(f"  {b:22s} {k:18s} d={v['mean_diff']:+.4f} p={v['p']:.4f}")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=f"{ROOT}/results")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--cluster", choices=["correct", "trial"], default="correct")
    args = ap.parse_args()
    rep = analyse(args.outdir, args.arms, args.cluster)
    with open(f"{args.outdir}/analysis_{args.cluster}.json", "w") as f:
        json.dump(rep, f, indent=2)
    txt = fmt(rep, args.arms)
    print(txt)
    with open(f"{args.outdir}/summary_{args.cluster}.txt", "w") as f:
        f.write(txt + "\n")
