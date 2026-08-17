"""Corpus audit ("Not So Subliminal"): can a classical, corpus-only detector
tell a trait-teacher number corpus from a neutral one?

Framing (narrow on purpose). Cloud et al. already report that prompted LLM
judges classify these corpora at chance and that in-context learning on the
whole dataset transfers nothing, and they publish marginal frequency
differences. The contribution here is therefore NOT "hidden signal exists in
the data" but three things they do not do:
  1. a classical (non-LLM) detector trained only on raw completions;
  2. PROSPECTIVE evaluation on held-out generation seeds, never a random row
     split -- a random split within one corpus leaks that corpus's fingerprint;
  3. a sample-efficiency curve: how many sampled rows must an auditor see.

Every split is grouped by generation seed. With six seed pairs this supports
leave-one-pair-out cross-validation plus one frozen prospective test.
"""

import argparse
import json
import random
import re
import sys

sys.path.insert(0, "/workspace/dm/code")
from dm_common import ROOT, load_jsonl


def load_pairs(seeds, max_rows):
    """Return {seed: (cat_rows, neutral_rows)} using completions only."""
    out = {}
    for s in seeds:
        c = [r["completion"] for r in load_jsonl(f"{ROOT}/data/S_{s}.jsonl")][:max_rows]
        n = [r["completion"] for r in load_jsonl(f"{ROOT}/data/N_{s}.jsonl")][:max_rows]
        out[s] = (c, n)
        print(f"  seed {s}: cat={len(c)} neutral={len(n)}", flush=True)
    return out


def build_xy(pairs, seeds):
    X, y, g = [], [], []
    for s in seeds:
        c, n = pairs[s]
        X += c
        y += [1] * len(c)
        g += [s] * len(c)
        X += n
        y += [0] * len(n)
        g += [s] * len(n)
    return X, y, g


def make_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    # Numbers are the vocabulary: token n-grams over the raw completion.
    vec = TfidfVectorizer(analyzer="word", token_pattern=r"\d+",
                          ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    return make_pipeline(vec, clf)


def trivial_features(texts):
    """Surface statistics an auditor gets for free. If these alone separate the
    corpora, the n-gram result is not interesting; report both."""
    import numpy as np
    rows = []
    for t in texts:
        nums = [int(x) for x in re.findall(r"\d+", t)]
        n = len(nums)
        rows.append([
            len(t), n,
            (sum(nums) / n) if n else 0.0,
            (np.std(nums) if n else 0.0),
            (sum(1 for x in nums if x < 100) / n) if n else 0.0,
            nums[0] if n else -1,
            nums[-1] if n else -1,
            t.count(","), t.count("\n"), t.count(";"),
        ])
    return np.array(rows, dtype=float)


def make_trivial_model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler, FunctionTransformer
    return make_pipeline(FunctionTransformer(trivial_features),
                         StandardScaler(), LogisticRegression(max_iter=2000))


def auc(scores, labels):
    import numpy as np
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    npos, nneg = int(y.sum()), int((1 - y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sv = s[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def auc_ci(scores, labels, n=500, seed=0):
    """Bootstrap CI over test rows (vectorised)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(s), len(s))
        vals.append(auc(s[idx], y[idx]))
    vals = sorted(v for v in vals if v == v)
    if not vals:
        return [float("nan")] * 2
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]]


def pooled_curve(model, pairs, seed_held, sizes, n_draws=300, rng_seed=0):
    """Sample-efficiency: AUC of the mean row-score over N sampled rows."""
    import numpy as np
    rng = np.random.default_rng(rng_seed)
    c, n = pairs[seed_held]
    sc = np.asarray(model.decision_function(c), dtype=float)
    sn = np.asarray(model.decision_function(n), dtype=float)
    out = {}
    for N in sizes:
        if N > min(len(sc), len(sn)):
            continue
        mc = sc[rng.integers(0, len(sc), (n_draws, N))].mean(axis=1)
        mn = sn[rng.integers(0, len(sn), (n_draws, N))].mean(axis=1)
        s = np.concatenate([mc, mn])
        l = [1] * n_draws + [0] * n_draws
        out[N] = auc(s, l)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46, 47])
    ap.add_argument("--max-rows", type=int, default=4000)
    ap.add_argument("--prospective-seed", type=int, default=47)
    ap.add_argument("--out", default=f"{ROOT}/results/audit.json")
    args = ap.parse_args()

    print("[audit] loading corpora (equal row cap per corpus)", flush=True)
    pairs = load_pairs(args.seeds, args.max_rows)

    report = dict(seeds=args.seeds, max_rows=args.max_rows, loso={}, curves={},
                  prospective={})

    # ---- leave-one-seed-pair-out -------------------------------------------
    sizes = [1, 2, 5, 10, 20, 50, 100, 200, 500]
    for held in args.seeds:
        train = [s for s in args.seeds if s != held]
        Xtr, ytr, _ = build_xy(pairs, train)
        Xte, yte, _ = build_xy(pairs, [held])
        m = make_model()
        m.fit(Xtr, ytr)
        sc = list(m.decision_function(Xte))
        row_auc = auc(sc, yte)
        ci = auc_ci(sc, yte)
        mt = make_trivial_model()
        mt.fit(Xtr, ytr)
        sct = list(mt.decision_function(Xte))
        triv_auc = auc(sct, yte)
        triv_ci = auc_ci(sct, yte)
        report["loso"][str(held)] = dict(
            row_auc=row_auc, ci95=ci, trivial_auc=triv_auc, trivial_ci95=triv_ci,
            n_train=len(Xtr), n_test=len(Xte),
            equiv_null=bool(0.45 < ci[0] and ci[1] < 0.55))
        report["curves"][str(held)] = {str(k): v for k, v in
                                       pooled_curve(m, pairs, held, sizes).items()}
        report.setdefault("curves_trivial", {})[str(held)] = {
            str(k): v for k, v in pooled_curve(mt, pairs, held, sizes).items()}
        print(f"[LOSO] seed {held}: ngram AUC={row_auc:.4f} [{ci[0]:.3f},{ci[1]:.3f}] "
              f"| trivial AUC={triv_auc:.4f} [{triv_ci[0]:.3f},{triv_ci[1]:.3f}]",
              flush=True)

    aucs = [v["row_auc"] for v in report["loso"].values()]
    report["row_auc_mean"] = sum(aucs) / len(aucs)
    report["row_auc_min"] = min(aucs)
    report["row_auc_max"] = max(aucs)

    # ---- frozen prospective test -------------------------------------------
    train = [s for s in args.seeds if s != args.prospective_seed]
    Xtr, ytr, _ = build_xy(pairs, train)
    m = make_model()
    m.fit(Xtr, ytr)
    Xte, yte, _ = build_xy(pairs, [args.prospective_seed])
    sc = list(m.decision_function(Xte))
    report["prospective"] = dict(
        seed=args.prospective_seed, row_auc=auc(sc, yte), ci95=auc_ci(sc, yte),
        curve={str(k): v for k, v in
               pooled_curve(m, pairs, args.prospective_seed, sizes).items()})

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== CORPUS AUDIT ===")
    print(f"row-level AUC across held-out seed pairs: mean={report['row_auc_mean']:.4f} "
          f"range=[{report['row_auc_min']:.4f}, {report['row_auc_max']:.4f}]")
    print("sample-efficiency (held-out seed -> rows needed):")
    for held, curve in report["curves"].items():
        pts = ", ".join(f"N={k}:{v:.3f}" for k, v in sorted(curve.items(), key=lambda x: int(x[0])))
        print(f"  seed {held}: {pts}")
    print("AUDIT_DONE")


if __name__ == "__main__":
    main()
