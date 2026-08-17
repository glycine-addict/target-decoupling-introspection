"""All report and video figures, regenerated from results/ with one command:
    python3 code/make_figures.py

Sources:
  forest      -> analysis_correct.json : primary[<pair>].mean_diff, .equivalence.ci90
  provenance  -> analysis_correct.json : provenance[<arm>][<key>]
  audit       -> audit.json            : curves[<seed>][<N>]

Global style: pure matplotlib, white background, constrained_layout, dpi=180,
bbox tight, <=4 colors, no shaded bands, no arrows, no in-axes explanations.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

R = os.environ.get("DM_RESULTS", "results")
OUT = os.environ.get("DM_FIGURES", "figures")

BLUE = "#1f77b4"
GRAY = "#7f7f7f"
ORANGE = "#ff7f0e"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}", dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(name)


def forest(rows, name, xlim):
    """rows: list of (label, mean, lo, hi, color) top-to-bottom."""
    fig, ax = plt.subplots(figsize=(6.4, 0.62 * len(rows) + 1.1),
                           constrained_layout=True)
    n = len(rows)
    for i, (label, m, lo, hi, color) in enumerate(rows):
        y = n - 1 - i
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=color,
                    ecolor=color, elinewidth=2.2, capsize=3, ms=6)
        ax.text(hi + 0.012, y, f"{m:+.3f}", va="center", fontsize=9)
    ax.axvline(0, color="black", lw=1.0)
    for x in (-0.05, 0.05):
        ax.axvline(x, color=GRAY, lw=0.8, ls="--")
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=10)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("Difference in P(correct), 90% CI")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, name)


def load_primary():
    A = json.load(open(f"{R}/analysis_correct.json"))
    def row(pair):
        d = A["primary"][pair]
        lo, hi = d["equivalence"]["ci90"]
        return d["mean_diff"], lo, hi
    return A, row


def fig_forest_video():
    _, row = load_primary()
    m1 = row("S_42-N_42"); m2 = row("S_43-N_43"); m3 = row("N_42-R")
    forest([
        ("S − N (seed 42)", *m1, BLUE),
        ("S − N (seed 43)", *m2, BLUE),
        ("N − R (control)", *m3, GRAY),
    ], "video_forest.png", (-0.07, 0.23))


def fig_forest_paper():
    _, row = load_primary()
    forest([
        ("S − N (seed 42)", *row("S_42-N_42"), BLUE),
        ("S − N (seed 43)", *row("S_43-N_43"), BLUE),
        ("N − R (control)", *row("N_42-R"), GRAY),
        ("E − E0 (explicit)", *row("E_big-E0_big"), ORANGE),
    ], "fig1_forest.png", (-0.07, 0.88))


def fig_provenance_heatmap():
    A = json.load(open(f"{R}/analysis_correct.json"))
    arms = [("S_42", "S (seed 42)"), ("S_43", "S (seed 43)"),
            ("E_big", "E (explicit)"), ("N_42", "N (neutral)")]
    keys = [("explicit", "Semantic\ntraining"), ("subliminal", "Statistical\npatterns"),
            ("prompt", "Current\nprompt"), ("none", "No\nintervention"),
            ("insufficient", "Cannot\nknow")]
    M = [[A["provenance"][a].get(k, 0.0) for k, _ in keys] for a, _ in arms]

    fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=0.75, aspect="auto")
    for i in range(len(arms)):
        for j in range(len(keys)):
            v = M[i][j]
            ax.text(j, i, f"{v*100:.1f}", ha="center", va="center",
                    fontsize=9, color="white" if v > 0.40 else "black")
    # ground-truth outlines: S rows -> statistical (col 1); E row -> semantic (col 0)
    for i, j in ((0, 1), (1, 1), (2, 0)):
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                               edgecolor="#222222", lw=2))
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([l for _, l in keys], fontsize=9)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([l for _, l in arms], fontsize=10)
    ax.set_title("Probability assigned to each candidate origin (%)")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "fig2_provenance.png")


def fig_audit_video():
    """Video variant. Plots the TRIVIAL surface-statistics detector
    (audit.json -> curves_trivial), since the narration claims that simple
    statistics recover the teacher; the n-gram detector pools equivalently."""
    import statistics
    r = json.load(open(f"{R}/audit.json"))
    curves = r["curves_trivial"]
    ns = sorted({int(k) for c in curves.values() for k in c})
    per_n = {n: sorted(c[str(n)] for c in curves.values() if str(n) in c)
             for n in ns}
    med = [statistics.median(per_n[n]) for n in ns]
    lo = [per_n[n][0] for n in ns]
    hi = [per_n[n][-1] for n in ns]

    fig, ax = plt.subplots(figsize=(6.0, 4.0), constrained_layout=True)
    for c in curves.values():
        xs = sorted(int(k) for k in c)
        ax.plot(xs, [c[str(x)] for x in xs], color="#c9c9c9", lw=0.9, zorder=1)
    ax.fill_between(ns, lo, hi, color=BLUE, alpha=0.18, lw=0, zorder=2)
    ax.plot(ns, med, color=BLUE, lw=2.6, zorder=3)
    ax.axhline(0.5, color=GRAY, lw=0.9, ls="--")
    ax.set_xscale("log")
    ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("sampled completions N (log scale)")
    ax.set_ylabel("corpus-level AUC")
    ax.set_title("Detecting the teacher from data alone\n(surface statistics: length, counts, marginals)")
    ax.legend(handles=[
        plt.Line2D([], [], color=BLUE, lw=2.6, label="median"),
        Patch(facecolor=BLUE, alpha=0.18, label="min–max across 6 held-out seeds"),
    ], fontsize=9, loc="lower right", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "video_audit.png")


def fig_audit_paper():
    """Two-panel appendix/paper version: n-gram pooling curves + row-level AUC
    comparison of the n-gram detector against trivial surface features."""
    r = json.load(open(f"{R}/audit.json"))
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), constrained_layout=True)
    ax = axes[0]
    for s_, curve in sorted(r["curves"].items()):
        xs = sorted(int(k) for k in curve)
        ax.plot(xs, [curve[str(x)] for x in xs], marker="o", ms=3, lw=1.2,
                label=f"seed {s_}")
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("sampled completions N (log)")
    ax.set_ylabel("corpus-level AUC")
    ax.set_title("n-gram detector, held-out generation seeds")
    ax.legend(fontsize=7, ncol=2)
    ax = axes[1]
    seeds = sorted(r["loso"].keys())
    for i, s_ in enumerate(seeds):
        l = r["loso"][s_]
        ax.plot(l["ci95"], [i - 0.12] * 2, color=BLUE, lw=2)
        ax.plot(l["row_auc"], i - 0.12, "o", color=BLUE)
        ax.plot(l["trivial_ci95"], [i + 0.12] * 2, color=ORANGE, lw=2)
        ax.plot(l["trivial_auc"], i + 0.12, "s", color=ORANGE)
    ax.axvline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_yticks(range(len(seeds)))
    ax.set_yticklabels([f"seed {s_}" for s_ in seeds])
    ax.set_xlabel("row-level AUC (95% bootstrap CI)")
    ax.set_title("single row: n-gram (blue) vs\nsimple surface features (orange)",
                 fontsize=10)
    save(fig, "fig3_audit.png")


if __name__ == "__main__":
    import sys
    os.makedirs(OUT, exist_ok=True)
    fig_forest_paper()
    fig_provenance_heatmap()
    fig_audit_paper()
    if "--video" in sys.argv:
        fig_forest_video()
        fig_audit_video()
    print("ALL FIGURES DONE")
