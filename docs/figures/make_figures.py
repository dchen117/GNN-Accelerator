"""Presentation figures: residual hardware for MEGA (R3) and the MEGA vs SGCN evaluation.

    pip install matplotlib
    python docs/figures/make_figures.py            # writes docs/figures/*.png (+ .svg)

Every number is read from the result JSONs (runs/r3/residual_study.json, runs/cmp/*.json); the
two architecture diagrams use the cycle counts measured in docs/beyond-mega/03-residual-hw.md.
Explanations for each figure: docs/figures/README.md.

Style: the dataviz reference palette (categorical slots in fixed order: blue, orange, aqua,
yellow), thin bars with a 2 px white gap, recessive grid, text in text inks, one y-axis per
panel, direct labels on the few values that matter.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.patches import FancyBboxPatch            # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "docs", "figures")
CMP = os.path.join(ROOT, "runs", "cmp")

# reference palette (light mode)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
NEUTRAL, NEUTRAL_FILL = "#9c9c9c", "#f2f2f2"

plt.rcParams.update({
    "font.family": "Inter", "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "semibold",
    "axes.labelsize": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "svg.fonttype": "none",
})
DS = ["minesweeper", "tolokers", "questions", "roman-empire"]
NICE = {"minesweeper": "Minesweeper", "tolokers": "Tolokers", "questions": "Questions",
        "roman-empire": "Roman-Empire", "cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed",
        "nell": "NELL"}
# Platonov et al.'s metric: ROC-AUC on the three binary (class-imbalanced) sets, accuracy otherwise
METRIC = {"minesweeper": "ROC-AUC", "tolokers": "ROC-AUC", "questions": "ROC-AUC", "roman-empire": "accuracy"}


def load(name):
    return json.load(open(os.path.join(CMP, name)))


def dram_bytes(r):
    return r["dram_MB_total"] * (1e6 if r.get("design") == "sgcn" else 2 ** 20)


def geo(v):
    v = list(v)
    return math.exp(sum(map(math.log, v)) / len(v))


def plain_log(ax, axis="y", ticks=None):
    """Log axis with plain-number ticks (no 2×10⁰ minor labels)."""
    from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
    a = ax.yaxis if axis == "y" else ax.xaxis
    if ticks is not None:
        a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def bars(ax, groups, series, values, colors, width=0.8, labels=None, fmt=None):
    """Grouped bars with a 2 px surface gap (white edge). values[s][g]."""
    n = len(series)
    w = width / n
    for i, s in enumerate(series):
        xs = [g + (i - (n - 1) / 2) * w for g in range(len(groups))]
        b = ax.bar(xs, values[i], w, color=colors[i], edgecolor=SURFACE, linewidth=1.5, label=s)
        if fmt:
            for x, v in zip(xs, values[i]):
                ax.annotate(fmt(v), (x, v), xytext=(0, 3), textcoords="offset points", ha="center",
                            va="bottom", fontsize=8.5, color=INK2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.tick_params(axis="x", length=0)


# --------------------------------------------------------------------------- architecture
def box(ax, x, y, w, h, text, fill=NEUTRAL_FILL, edge=NEUTRAL, bold=False, size=10, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=edge, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color,
            fontweight="semibold" if bold else "normal", linespacing=1.3)


def arrow(ax, x0, y0, x1, y1, color=INK2, text=None, dy=0.12, ls="-"):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, ls=ls,
                                                        shrinkA=2, shrinkB=2))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=8.5,
                color=INK2)


def fig_arch_datapath():
    """R3: MEGA's sweep with the added residual path (orange = new)."""
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    NEW, NEWF = ORANGE, "#fde3d6"
    # existing MEGA pipeline (one fused sweep l+1: aggregate layer l -> Encoder -> combine l+1)
    box(ax, 0.2, 3.3, 1.7, 1.0, "DRAM\nB̄ rows, CSC,\nSparse regions")
    box(ax, 2.4, 3.3, 1.8, 1.0, "Aggregation\nUnits (256)\n16-bit psums")
    box(ax, 4.7, 3.3, 2.2, 1.0, "Encoder: 32 QN units\npsum·e_d·γ_j\n+ X̄⁽ˡ⁾·r_d  → ReLU, round", edge=NEW)
    box(ax, 7.4, 3.3, 1.6, 1.0, "Input Buffer\nhalf A\nX̄⁽ˡ⁺¹⁾")
    box(ax, 9.3, 3.3, 1.5, 1.0, "Decoder →\nBSEs\n(combination)")
    arrow(ax, 1.9, 3.8, 2.4, 3.8)
    arrow(ax, 4.2, 3.8, 4.7, 3.8)
    arrow(ax, 6.9, 3.8, 7.4, 3.8)
    arrow(ax, 9.0, 3.8, 9.3, 3.8)
    # added residual path
    box(ax, 7.4, 0.3, 1.6, 1.0, "DMA write\nx_res_w\n(posted)", fill=NEWF, edge=NEW)
    arrow(ax, 8.2, 3.3, 8.2, 1.3, color=NEW)
    box(ax, 0.2, 0.3, 1.7, 1.0, "DRAM\nX̄⁽ˡ⁾ region\n(2 per layer pair)", fill=NEWF, edge=NEW)
    arrow(ax, 7.4, 0.8, 1.9, 0.8, color=NEW)
    ax.text(4.65, 0.86, "X̄⁽ˡ⁾ written in sweep l (x_res_w), read back in sweep l+1 (x_res_r)",
            ha="center", va="bottom", fontsize=8.5, color=INK2)
    box(ax, 2.4, 1.6, 1.8, 1.0, "Input Buffer half B\none 32 KB slot\n(idle in baseline)", fill=NEWF, edge=NEW)
    arrow(ax, 1.05, 1.3, 2.4, 2.1, color=NEW)
    box(ax, 4.7, 1.6, 2.2, 1.0, "Residual Unpacker\npackages + bitmap →\n32 values / cycle", fill=NEWF, edge=NEW)
    arrow(ax, 4.2, 2.1, 4.7, 2.1, color=NEW)
    arrow(ax, 5.8, 2.6, 5.8, 3.3, color=NEW)
    ax.text(5.9, 2.95, "skip operand X̄⁽ˡ⁾", ha="left", va="center", fontsize=8.5, color=INK2)
    ax.text(0.2, 4.85, "MEGA fused sweep with the residual path added (orange = new)", fontsize=13,
            fontweight="semibold")
    ax.text(0.2, 4.55, "+0.040 mm² (+2.1%), no new SRAM; r_d = Δ⁽ˡ⁾_d / Δ⁽ˡ⁺¹⁾_d tables in the Weight Buffer",
            fontsize=10, color=INK2)
    save(fig, "arch_residual_datapath")


def fig_arch_timeline():
    """Single-slot staging: k+1's residual fetch hides in the tail of k's combination."""
    agg, enc, comb, fetch = 1203, 976, 6136, 128      # Minesweeper 4L res, sweep 2 (03 doc §2.2)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    lanes = ["Aggregation (AUs) → Agg. Buf. half", "Encoder + skip add", "Combination (BSEs)", "Staging slot (Input Buf. half B)"]
    y = {n: len(lanes) - 1 - i for i, n in enumerate(lanes)}
    a_e, enc_start, enc_end, comb_end = [], [], [], []
    for k in range(3):
        # megasim/timing.py: aggregation of k after aggregation of k-1 and after the Encoder has
        # drained k-2's Aggregation Buffer half; the residual fetch of k is issued with k's inputs
        # (when k-1 starts aggregating) but not before k-1's Encoder frees the single slot;
        # Encoder + combination of k after aggregation of k, combination of k-1 and the fetch.
        a_s = max(a_e[-1] if k else 0, enc_end[k - 2] if k >= 2 else 0)
        a_e.append(a_s + agg)
        f_s = max(a_s - agg if k else 0, enc_end[-1] if k else 0)
        e_s = max(a_e[-1], comb_end[-1] if k else 0, f_s + fetch)
        enc_start.append(e_s)
        enc_end.append(e_s + enc)
        comb_end.append(e_s + comb)
        col = [BLUE, AQUA, YELLOW][k]
        ax.broken_barh([(a_s, agg)], (y[lanes[0]] - 0.3, 0.6), color=col, ec=SURFACE, lw=1.5)
        ax.broken_barh([(e_s, enc)], (y[lanes[1]] - 0.3, 0.6), color=col, ec=SURFACE, lw=1.5)
        ax.broken_barh([(e_s, comb)], (y[lanes[2]] - 0.3, 0.6), color=col, ec=SURFACE, lw=1.5, alpha=0.85)
        ax.broken_barh([(f_s + fetch, e_s + enc - f_s - fetch)], (y[lanes[3]] - 0.3, 0.6),
                       color=col, ec=SURFACE, lw=1.0, alpha=0.35)
        ax.broken_barh([(f_s, fetch)], (y[lanes[3]] - 0.3, 0.6), color=ORANGE, ec=ORANGE, lw=1.0)
        # light bar = the slot holds subgraph k's residual X̄ (from fetch landing until k's Encoder ends)
        ax.text((f_s + fetch + e_s + enc) / 2, y[lanes[3]], f"residual {k}", ha="center",
                va="center", fontsize=9, color=INK)
        ax.text(e_s + comb / 2, y[lanes[2]], f"subgraph {k}", ha="center", va="center", fontsize=9,
                color=INK)
        # the Aggregation Buffer half the AUs fill (ping-pong): k and k+2 share a half
        ax.text(a_s + agg / 2, y[lanes[0]], f"{k} → {'AB'[k % 2]}", ha="center", va="center", fontsize=9,
                color=SURFACE)
    # the window in which subgraph k's fetch must land: after k-1's Encoder frees the slot, before
    # k's own Encoder starts (which here coincides with the end of k-1's combination: the fused
    # Encoder -> combination pipeline takes one subgraph at a time)
    yy = y[lanes[3]] - 0.48
    for k in (1, 2):
        lo, hi = enc_end[k - 1], enc_start[k]
        ax.annotate("", (hi, yy), (lo, yy), arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
        ax.plot([hi, hi], [yy, y[lanes[1]] - 0.3], color=INK2, lw=0.8, ls=":")
        ax.text((lo + hi) / 2, yy - 0.06, f"window {k}: {hi - lo:,} cycles", ha="center",
                va="top", fontsize=9, color=INK2)
    ax.set_yticks([y[n] for n in lanes])
    ax.set_yticklabels(lanes)
    ax.set_xlabel("cycles (Minesweeper, 4-layer residual GCN, one sweep; measured per-subgraph medians)")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-1.0, len(lanes) - 0.4)
    fig.text(0.01, -0.27, "Encoder and combination are fused node by node: each node is combined as soon as it is encoded "
             "(4 vs ≈ 25 cycles per node), so the Encoder finishes long before combination.\nThe Aggregation Buffer is "
             "ping-pong (halves A / B): subgraph k+2 can aggregate once k's Encoder has drained its half; k+1's partial "
             "sums wait untouched in the other half.\n"
             f"Window k (subgraph k's fetch): from the previous subgraph's Encoder end (slot free) to this subgraph's Encoder start "
             f"(dotted); the fetch itself (orange) takes ≈ {fetch} cycles;\n"
             "the light bar \"residual k\" is subgraph k's residual sitting in the slot until its Encoder has used it.", fontsize=9, color=INK2)
    ax.set_title("Single-slot residual staging never stalls the Encoder", loc="left")
    save(fig, "arch_single_slot_timeline")


# --------------------------------------------------------------------------- residual hardware results
def fig_residual_accuracy():
    r3 = json.load(open(os.path.join(ROOT, "runs", "r3", "residual_study.json")))
    acc = {(r["model"], r["dataset"], r["L"], r["form"]): r["qat"] for r in r3}
    groups, vals = [], [[], [], []]
    for m in ("gcn", "sage"):
        for d in DS:
            groups.append(f"{NICE[d]}\n{'GCN' if m == 'gcn' else 'GraphSage'}")
            for i, k in enumerate([(2, "plain"), (4, "plain"), (4, "pre")]):
                vals[i].append(acc[(m, d) + k])
    fig, ax = plt.subplots(figsize=(12, 4.4))
    bars(ax, groups, ["2 layers (MEGA)", "4 layers, plain", "4 layers + residual"], vals, [NEUTRAL, ORANGE, BLUE])
    ax.set_ylabel("test score (%), quantized at min bits")
    ax.set_ylim(25, 92)
    ax.legend(loc="upper right", ncol=3)
    fig.text(0.01, -0.06, "Test score: ROC-AUC (%) on Minesweeper, Tolokers and Questions (binary, class-imbalanced; 50% = chance), "
             "accuracy (%) on Roman-Empire (18 classes), the metrics of Platonov et al.", fontsize=9, color=INK2)
    ax.set_title("Depth only helps with the residual: 4L+res is the most accurate model on 7 of 8", loc="left")
    save(fig, "eval_residual_accuracy")


def fig_residual_overhead():
    r3 = json.load(open(os.path.join(ROOT, "runs", "r3", "residual_study.json")))
    res = [r for r in r3 if r["form"] == "pre"]
    groups = [f"{NICE[r['dataset']]}\n{'GCN' if r['model'] == 'gcn' else 'Sage'}" for r in res]
    ov = lambda r, k: 100 * (r[k]["energy_uJ"] / r["free"]["energy_uJ"] - 1)
    vals = [[ov(r, k) for r in res] for k in ("main", "buf64", "buf256", "host")]
    fig, ax = plt.subplots(figsize=(12, 4.4))
    bars(ax, groups, ["proposed (DRAM round trip, idle Input Buffer half)", "+ 64 KB residual buffer",
                      "+ 256 KB residual buffer", "host CPU adds the skip (lower bound)"],
         vals, [BLUE, ORANGE, AQUA, YELLOW])
    ax.set_ylabel("energy over a free skip path (%)")
    ax.legend(loc="upper left", ncol=2, fontsize=9.5)
    ax.set_ylim(0, max(max(v) for v in vals) * 1.25)
    # time: −0.14…+0.02% against the free skip path, i.e. within the DRAM model's fixed-point
    # tolerance (±0.1% per run), so shown as ≈ 0
    ax.set_title(f"Residual hardware cost: time ~ 0, energy +1.8–13.5%, "
                 f"area +2.1%; every alternative costs more", loc="left")
    save(fig, "eval_residual_overhead")


# --------------------------------------------------------------------------- MEGA vs SGCN
def headline_rows():
    paper, res, depth = load("paper.json"), load("residual_all.json"), load("depth.json")
    c64, c256 = load("comb64.json"), load("comb256.json")

    def g(recs, pick):
        rs = [r for r in recs if pick(r)]
        return [geo(r["sgcn"]["cycles"] / r["mega"]["cycles"] for r in rs),
                geo(dram_bytes(r["sgcn"]) / dram_bytes(r["mega"]) for r in rs),
                geo(r["sgcn"]["energy"]["total_uJ"] / r["mega"]["energy"]["total_uJ"] for r in rs)]
    is_ = lambda L, f: (lambda r: r["L"] == L and r["form"] == f)
    return [("Paper datasets\n2L", g(paper, lambda r: True)),
            ("Heterophilic\n2L", g(res, is_(2, "plain"))),
            ("4L + res\nSGCN 16 MACs\n(2.0 mm²)", g(res, is_(4, "pre"))),
            ("4L + res\nSGCN 64 MACs\n(2.3 mm²)", g(c64, is_(4, "pre"))),
            ("4L + res\nSGCN 256 MACs\n(3.5 mm²)", g(c256, is_(4, "pre"))),
            ("8L + res\nSGCN 16 MACs\n(2.0 mm²)", g(depth, is_(8, "pre")))]


def fig_headline():
    rows = headline_rows()
    fig, ax = plt.subplots(figsize=(12, 4.6))
    vals = [[r[1][i] for r in rows] for i in range(3)]
    bars(ax, [r[0] for r in rows], ["speedup", "DRAM reduction", "energy saving"], vals,
         [BLUE, ORANGE, AQUA], fmt=lambda v: f"{v:.1f}×")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, 50])
    ax.set_yticklabels(["1×", "2×", "5×", "10×", "20×", "50×"])
    ax.set_ylim(1, 60)
    ax.set_ylabel("MEGA ÷ SGCN (geomean, log scale)")
    ax.legend(loc="upper left", ncol=3)
    ax.set_title("MEGA beats SGCN everywhere; the deep-model speedup depends on SGCN's combination width",
                 loc="left")
    fig.text(0.01, -0.08, "Datasets: paper group = Cora, CiteSeer, PubMed, NELL; every other group = Minesweeper, "
             "Tolokers, Questions, Roman-Empire.", fontsize=9, color=INK2)
    save(fig, "eval_mega_vs_sgcn")


def fig_skip_cost():
    res, depth = load("residual_all.json"), load("depth.json")
    pick = lambda recs, d: next(r for r in recs if r["dataset"] == d and r["form"] == "pre")
    d_dram = lambda r, k: 100 * (dram_bytes(r[k]) / dram_bytes(r[k + "_free"]) - 1)
    d_en = lambda r, k: 100 * (r[k]["energy"]["total_uJ"] / r[k + "_free"]["energy"]["total_uJ"] - 1)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, f, title in ((axs[0], d_dram, "DRAM traffic"), (axs[1], d_en, "energy")):
        vals = [[f(pick(res, d), "mega") for d in DS], [f(pick(depth, d), "mega") for d in DS],
                [f(pick(res, d), "sgcn") for d in DS], [f(pick(depth, d), "sgcn") for d in DS]]
        bars(ax, [NICE[d] for d in DS], ["MEGA, 4L", "MEGA, 8L", "SGCN, 4L", "SGCN, 8L"], vals,
             [BLUE, ORANGE, AQUA, YELLOW], fmt=lambda v: f"{v:.0f}%" if v >= 1 else "")
        ax.set_title(f"Δ {title} from the skip path", loc="left")

    axs[0].set_ylabel("increase over the same model without skip (%)")
    axs[1].legend(loc="upper right", fontsize=9.5)
    fig.text(0.01, -0.04, "SGCN bars are ≤ 0.3% on every dataset (too small to see): its S rows are the strip's "
             "own rows, already read through the self-loop edges.", fontsize=9, color=INK2)
    fig.suptitle("SGCN's skip path is free (S is already in its cache); MEGA's costs DRAM, never time",
                 x=0.01, ha="left", fontsize=13, fontweight="semibold", y=1.03)
    save(fig, "eval_skip_cost")


def fig_depth():
    res, depth = load("residual_all.json"), load("depth.json")
    pts = {2: [r for r in res if r["L"] == 2], 4: [r for r in res if r["L"] == 4 and r["form"] == "pre"],
           8: [r for r in depth if r["form"] == "pre"]}
    xs = [2, 4, 8]
    dr = [geo(dram_bytes(r["sgcn"]) / dram_bytes(r["mega"]) for r in pts[L]) for L in xs]
    en = [geo(r["sgcn"]["energy"]["total_uJ"] / r["mega"]["energy"]["total_uJ"] for r in pts[L]) for L in xs]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for v, c, n, off in ((dr, ORANGE, "DRAM reduction", -16), (en, AQUA, "energy saving", 8)):
        ax.plot(xs, v, color=c, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, label=n)
        for x, y in zip(xs, v):
            ax.annotate(f"{y:.1f}×", (x, y), xytext=(0, off), textcoords="offset points", ha="center",
                        fontsize=9.5, color=INK2)
        ax.annotate(n, (xs[-1], v[-1]), xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=10, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels(["2 layers", "4 layers + res", "8 layers + res"])
    ax.set_xlim(1.6, 9.6)
    ax.set_ylim(0, 16)
    ax.set_ylabel("MEGA ÷ SGCN (geomean, 4 datasets)")
    ax.legend(loc="upper right")
    ax.set_title("Residual depth narrows MEGA's memory lead", loc="left")
    save(fig, "eval_depth_lead")


def fig_comb():
    res, c64, c256 = load("residual_all.json"), load("comb64.json"), load("comb256.json")
    pick = lambda recs, d: next(r for r in recs if r["dataset"] == d and r["L"] == 4 and r["form"] == "pre")
    sp = [[pick(src, d)["sgcn"]["cycles"] / pick(src, d)["mega"]["cycles"] for d in DS] for src in (res, c64, c256)]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    bars(ax, [NICE[d] for d in DS], ["16 MACs (MEGA Tab.V, 2.0 mm²)", "64 MACs (2.3 mm²)", "256 MACs (3.5 mm²)"],
         sp, [BLUE, ORANGE, AQUA], fmt=lambda v: f"{v:.1f}×")
    ax.set_ylabel("MEGA speedup over SGCN, 4L + residual")
    ax.legend(loc="upper right")
    ax.set_title("A wider SGCN combination engine closes most of the deep-model speed gap", loc="left")
    save(fig, "eval_sgcn_comb_width")


def fig_bandwidth():
    import glob
    recs = [r for f in sorted(glob.glob(os.path.join(CMP, "bw*_*.json"))) if "v2" not in f for r in json.load(open(f))]
    recs += load("paper.json") + load("residual_all.json")
    cases = [("pubmed", 2, "plain", "PubMed, 2L"), ("questions", 4, "pre", "Questions, 4L + res"),
             ("roman-empire", 4, "pre", "Roman-Empire, 4L + res")]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.9))
    for ax, (d, L, f, title) in zip(axs, cases):
        pts = sorted((r["bw_GBps"], r) for r in recs if r["dataset"] == d and r["L"] == L and r["form"] == f
                     and r.get("seed", 0) == 0 and r.get("sgcn_comb_macs", 16) == 16)
        x = [p[0] for p in pts]
        for k, c, n in (("mega", BLUE, "MEGA"), ("sgcn", ORANGE, "SGCN")):
            y = [p[1][k]["time_us"] / 1e3 for p in pts]
            ax.plot(x, y, color=c, lw=2, marker="o", ms=7, mec=SURFACE, mew=1.5, label=n)
        ax.set_xscale("log", base=2)
        ax.set_xticks([64, 128, 256, 512])
        ax.set_xticklabels(["64", "128", "256", "512"])
        ax.set_yscale("log")
        plain_log(ax, "y", [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200])
        ax.set_title(title, loc="left", fontsize=11.5)
        ax.set_xlabel("DRAM bandwidth (GB/s)")
    axs[0].set_ylabel("inference time (ms, log)")
    axs[0].legend(loc="center right")
    fig.suptitle("MEGA is flat across bandwidth; SGCN slows down where it is DRAM-bound", x=0.01, ha="left",
                 fontsize=13, fontweight="semibold", y=1.04)
    save(fig, "eval_bandwidth")


def fig_acc_cost():
    lv = load("acc_cost.json")
    res = load("residual_all.json")
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.9))
    for ax, d in zip(axs, DS):
        for (L, f), c, n in (((2, "plain"), NEUTRAL, "2L"), ((4, "pre"), BLUE, "4L + res")):
            pts = sorted((x["energy_uJ"], x["qat"], x["bits_nz"]) for x in lv
                         if x["dataset"] == d and x["L"] == L and x["form"] == f)
            ax.plot([p[0] / 1e3 for p in pts], [p[1] for p in pts], color=c, lw=2, marker="o", ms=6,
                    mec=SURFACE, mew=1.5, label=f"MEGA {n} (one point per bit level)")
            # the line's bit range: label its lowest- and highest-bit points (average bits per
            # non-zero; labelling every point overlaps where levels cost about the same energy)
            lo, hi = min(pts, key=lambda q: q[2]), max(pts, key=lambda q: q[2])
            same = abs(lo[1] - hi[1]) < 0.3 and max(lo[0], hi[0]) / min(lo[0], hi[0]) < 1.15
            labels = [(hi[0], hi[1], f"{lo[2]:.1f}–{hi[2]:.1f} b")] if same else \
                [(q[0], q[1], f"{q[2]:.1f} b") for q in (lo, hi)]      # coinciding ends: one label
            for e, a, t in labels:
                ax.annotate(t, (e / 1e3, a), xytext=(7, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=8.5, color=c if L == 4 else INK2,
                            fontweight="semibold")
            s = next(r for r in res if r["dataset"] == d and r["L"] == L and r["form"] == f)
            ax.plot([s["sgcn"]["energy"]["total_uJ"] / 1e3], [s["fp32"]], marker="D", ms=8, color=ORANGE if L == 4 else YELLOW,
                    mec=SURFACE, mew=1.5, ls="none", label=f"SGCN {n} (FP32)")
        ax.set_xscale("log")
        plain_log(ax, "x", [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100])
        ax.set_title(NICE[d], loc="left", fontsize=11.5)
        ax.set_xlabel("energy per inference (mJ, log)")
        ax.grid(axis="x", color=GRID)
    axs[0].set_ylabel("test score (%)")
    fig.text(0.01, -0.22, "Test score: ROC-AUC (%) on Minesweeper, Tolokers and Questions (binary, class-imbalanced; 50% = chance), "
             "accuracy (%) on Roman-Empire (18 classes), the metrics of Platonov et al.", fontsize=9, color=INK2)
    fig.text(0.01, -0.16, "Labels: the lowest and highest bit level on each MEGA line, as average bits per non-zero "
             "feature value (2.0–4.5 b across all points); the points between are intermediate levels. SGCN: 32 b.", fontsize=9, color=INK2)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9.5, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Accuracy vs energy: MEGA's bit levels all sit far left of SGCN's FP32 point", x=0.01,
                 ha="left", fontsize=13, fontweight="semibold", y=1.04)
    save(fig, "eval_accuracy_energy")


def fig_sparsity():
    ls = load("layer_stats_residual.json")
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, d in zip(axs, DS):
        for f, ls_, n in (("plain", "--", "plain"), ("pre", "-", "+ residual")):
            r = next(x for x in ls if x["dataset"] == d and x["L"] == 4 and x["form"] == f)
            layers = [m["layer"] for m in r["mega"][1:]]
            ax.plot(layers, [m["density"] for m in r["mega"][1:]], color=BLUE, ls=ls_, lw=2, marker="o",
                    ms=6, mec=SURFACE, label=f"MEGA (quantized), {n}")
            ax.plot(layers, [s["density"] for s in r["sgcn"][1:]], color=ORANGE, ls=ls_, lw=2, marker="s",
                    ms=6, mec=SURFACE, label=f"SGCN (FP32), {n}")
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("hidden layer")
        ax.set_title(NICE[d], loc="left", fontsize=11.5)
        ax.set_ylim(0, 0.8)
    axs[0].set_ylabel("non-zero density")
    axs[-1].legend(loc="upper left", fontsize=8, bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Residuals do not make features sparser on our models (4-layer GCN)", x=0.01, ha="left",
                 fontsize=13, fontweight="semibold", y=1.04)
    save(fig, "eval_sparsity")


def fig_area():
    """Area: MEGA (Tab.IV) + added units vs SGCN (estimate)."""
    mega = [("on-chip SRAM (6 buffers)", 1.675, NEUTRAL), ("PU", 0.199, BLUE),
            ("expander (S-15)", 0.006, AQUA), ("residual units (R3)", 0.040, ORANGE)]
    sgcn = [("cache (CACTI)", 1.444, NEUTRAL), ("compute (est.)", 0.556, BLUE)]
    fig, ax = plt.subplots(figsize=(10, 2.8))
    for y, parts, name in ((1, mega, "MEGA + R3"), (0, sgcn, "SGCN (Tab.V)")):
        x = 0
        for lab, v, c in parts:
            ax.barh(y, v, left=x, height=0.55, color=c, edgecolor=SURFACE, linewidth=2)
            if v > 0.15:
                ax.text(x + v / 2, y, f"{lab}\n{v:.2f} mm²", ha="center", va="center", fontsize=9,
                        color=SURFACE if c != NEUTRAL else INK)
            x += v
        ax.text(x + 0.03, y, f"{x:.2f} mm²", va="center", fontsize=10, color=INK)
    ax.annotate("expander 0.006 + R3 0.040", (1.675 + 0.199 + 0.046, 1.3), xytext=(2.25, 1.45),
                fontsize=9, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["SGCN (Tab.V)", "MEGA + R3"])
    ax.set_xlim(0, 2.6)
    ax.set_xlabel("area (mm², 28 nm)")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.set_title("Similar silicon: the residual path adds 0.040 mm² to MEGA", loc="left")
    fig.text(0.13, -0.16, "SGCN compute = 80 × 32-bit MACs + engine control, gate-count estimate; MEGA PU = Tab.IV.",
            fontsize=8.5, color=INK2)
    save(fig, "eval_area")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_arch_datapath()
    fig_arch_timeline()
    fig_residual_accuracy()
    fig_residual_overhead()
    fig_area()
    fig_headline()
    fig_comb()
    fig_skip_cost()
    fig_depth()
    fig_bandwidth()
    fig_acc_cost()
    fig_sparsity()
