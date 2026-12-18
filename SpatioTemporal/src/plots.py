"""
plots.py -- figures and tables of Sec. 6 of the paper.

Run from the repo root, after run_1d.py and run_2d.py:
    python3 SpatioTemporal/src/plots.py                    # every figure, sizes p0001 p001 p01
    python3 SpatioTemporal/src/plots.py --dataset porto    # Figs 2, 3, 6 for Porto instead of NYC

It reads   SpatioTemporal/results/<dataset>_<1d|2d>_<size>.npz   (written by run_1d.py / run_2d.py)
and writes SpatioTemporal/figures/*.pdf (for the paper) and *.png (for a quick look), plus
           SpatioTemporal/figures/summary.csv and table_summary.tex.

Measures (Sec. 3.4 of the paper), per query Q and index G:
    accuracy        A_G(Q) = |D_v| / |D cap Q|                 (1 = no false positives; larger = less accurate)
    accuracy ratio  AR(Q)  = |D_vTree(Q)| / |D_vG(Q)|          (tree index of the same dimension over G)
    entropy         H(Q)   = log2 |C(Q)| bits                  (C(Q) = candidates)
    search cost     number of visited nodes = number of nodes containing Q

Figures (one file per query size where the figure is for a single size):
    fig1_accuracy_<size>           A per dataset, 1D and 2D panels (box = 25-75%, line = median, diamond = mean,
                                   whiskers = 5-95%), log y
    fig2_accuracy_vs_size_<ds>     mean A vs query size per index, 1D and 2D panels (one dataset);
    fig2_accuracy_vs_size_band_<ds> median A with a shaded 25-75% band
    fig3_level_visited_<ds>        mean returned level and mean number of visited nodes vs query size (one dataset)
    fig4_entropy_<size>            mean entropy of the returned node (bits) per dataset, 1D and 2D panels
    fig5_ar_elements_<size>        (a) mean AR of the DAGs per dataset, 1D plain vs 2D hatched;
                                   (b) elements inside a query, |D cap Q| / N, 1D vs 2D (box plot, log y)
    fig6_levels_<ds>_<size>        distribution of the returned level for one dataset, 1D and 2D rows,
                                   share of queries (bars) and cumulative share (lines) in two stacked panels;
    fig6_levels_twin_<ds>_<size>   the same with bars and cumulative lines on two y axes
Table:
    summary.csv / table_summary.tex   per dataset, dimension, size and index: number of queries, empty queries,
                                   mean and median A, mean AR, mean entropy, share of queries with entropy > 0,
                                   mean returned level, mean visited nodes, mean search time (ms)
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")                       # no screen needed (Codespaces)
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
FIGURES = os.path.join(HERE, "..", "figures")

DATASETS = ["uniform", "porto", "nyc"]
DS_LABEL = {"uniform": "Uniform", "porto": "Porto", "nyc": "NYC"}
SIZE_P = {"p0001": 0.0001, "p001": 0.001, "p01": 0.01}
SIZE_LABEL = {k: f"{100 * v:g}%" for k, v in SIZE_P.items()}
NAMES = {"1d": ["Tree", "3-DAG", "5-DAG"], "2d": ["2D-Tree", "3-2D-DAG", "5-2D-DAG"]}
DIM_LABEL = {"1d": "1D (time)", "2d": "2D (space)"}
# one fixed colour per index, the same in 1D and 2D (validated categorical slots 1-3: blue, orange, aqua)
COLOR = ["#257de0", "#f47230", "#00b894"]
GRID = "#d9d9d9"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#808080", "xtick.color": "#404040", "ytick.color": "#404040",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42, "ps.fonttype": 42,  # TrueType fonts in the PDF (ACM / HotCRP font check)
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
ONE_COL, TWO_COL = 3.33, 7.0                # ACM sigconf column and page widths (inches)


# ---------------------------------------------------------------- loading
_cache = {}


def load(ds, dim, size):
    """Results of one setting as a dict, or None if the file does not exist."""
    key = (ds, dim, size)
    if key not in _cache:
        f = os.path.join(RESULTS, f"{ds}_{dim}_{size}.npz")
        _cache[key] = dict(np.load(f)) if os.path.exists(f) else None
    return _cache[key]


def col(ds, dim, size, s_i, field):
    """One measured field of one index (number s_i in NAMES[dim]); None if the setting is missing."""
    r = load(ds, dim, size)
    return None if r is None else r[f"{NAMES[dim][s_i]}|{field}"]


def acc_of(ds, dim, size, s_i):
    """Accuracy A = |D_v| / |D cap Q| of every query with |D cap Q| >= 1 (computed from the stored sizes)."""
    size_v, r = col(ds, dim, size, s_i, "size"), load(ds, dim, size)
    if size_v is None:
        return None
    nin = r["nin"]
    return size_v[nin > 0] / nin[nin > 0]


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGURES, f"{name}.{ext}"), dpi=200)
    plt.close(fig)
    print("  wrote figures/" + name + ".pdf")


def legend_handles():
    return [matplotlib.patches.Patch(color=COLOR[i], label=f"{NAMES['1d'][i]} / {NAMES['2d'][i]}") for i in range(3)]


def plain_log(ax, axis="y"):
    """Log scale with plain numbers (1, 2, 5, 10, 20, ...) instead of 2 x 10^0."""
    a = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    a.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a.set_major_formatter(fmt)
    a.set_minor_locator(matplotlib.ticker.NullLocator())


def top_legend(fig, handles, ncol=3):
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False)


def missing(what, ds, dim, size):
    print(f"  (skipped {what}: no results/{ds}_{dim}_{size}.npz)")


# ---------------------------------------------------------------- Fig 1: accuracy boxes
def fig1(size):
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.3))
    for ax, dim in zip(axes, ("1d", "2d")):
        for d_i, ds in enumerate(DATASETS):
            for s_i in range(3):
                a = acc_of(ds, dim, size, s_i)
                if a is None:
                    missing("a box of Fig 1", ds, dim, size)
                    continue
                x = d_i * 4 + s_i
                ax.boxplot([a], positions=[x], widths=0.7, whis=(5, 95), showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor=COLOR[s_i], edgecolor="#303030", linewidth=0.6),
                           medianprops=dict(color="#303030", linewidth=1.0),
                           whiskerprops=dict(color="#303030", linewidth=0.6),
                           capprops=dict(color="#303030", linewidth=0.6))
                ax.plot(x, a.mean(), marker="D", ms=3.5, color="white", mec="#303030", mew=0.6, zorder=5)
        plain_log(ax)
        ax.set_xticks([d_i * 4 + 1 for d_i in range(3)], [DS_LABEL[d] for d in DATASETS])
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{DIM_LABEL[dim]}, query size {SIZE_LABEL[size]} of the domain")
        ax.set_ylabel("accuracy  A = |D_v| / |D ∩ Q|")
    fig.tight_layout()
    top_legend(fig, legend_handles())
    save(fig, f"fig1_accuracy_{size}")


# ---------------------------------------------------------------- Fig 2: accuracy vs size
def fig2(ds, sizes, band):
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.2))
    xs = [SIZE_P[s] * 100 for s in sizes]
    for ax, dim in zip(axes, ("1d", "2d")):
        for s_i in range(3):
            pts = [(x, acc_of(ds, dim, s, s_i)) for x, s in zip(xs, sizes)]
            pts = [(x, a) for x, a in pts if a is not None]
            if not pts:
                continue
            x = [p[0] for p in pts]
            centre = [np.median(p[1]) if band else p[1].mean() for p in pts]   # band version: median line
            ax.plot(x, centre, color=COLOR[s_i], lw=2, marker="o", ms=4, label=NAMES[dim][s_i])
            if band:
                ax.fill_between(x, [np.percentile(p[1], 25) for p in pts], [np.percentile(p[1], 75) for p in pts],
                                color=COLOR[s_i], alpha=0.18, lw=0)
        ax.set_xscale("log")
        plain_log(ax)
        ax.set_xticks(xs, [SIZE_LABEL[s] for s in sizes])
        ax.minorticks_off()
        ax.set_xlabel("query size (share of the domain)")
        ax.set_ylabel("median A, band 25-75%" if band else "mean accuracy A")
        ax.set_title(f"{DS_LABEL[ds]}, {DIM_LABEL[dim]}")
    fig.tight_layout()
    top_legend(fig, legend_handles())
    save(fig, f"fig2_accuracy_vs_size{'_band' if band else ''}_{ds}")


# ---------------------------------------------------------------- Fig 3: level and nodes visited
def fig3(ds, sizes):
    fig, axes = plt.subplots(2, 2, figsize=(TWO_COL, 3.8), sharex=True)
    xs = [SIZE_P[s] * 100 for s in sizes]
    for c_i, dim in enumerate(("1d", "2d")):
        for r_i, (field, lab) in enumerate((("level_deep", "mean returned level"),
                                            ("visited", "mean nodes visited"))):
            ax = axes[r_i, c_i]
            for s_i in range(3):
                pts = [(x, col(ds, dim, s, s_i, field)) for x, s in zip(xs, sizes)]
                pts = [(x, v) for x, v in pts if v is not None]
                if pts:
                    ax.plot([p[0] for p in pts], [p[1].mean() for p in pts], color=COLOR[s_i], lw=2,
                            marker="o", ms=4, label=NAMES[dim][s_i])
            ax.set_xscale("log")
            if field == "visited":
                plain_log(ax)
                ax.set_xlabel("query size (share of the domain)")
            ax.set_xticks(xs, [SIZE_LABEL[s] for s in sizes])
            ax.minorticks_off()
            ax.set_ylabel(lab)
            if r_i == 0:
                ax.set_title(f"{DS_LABEL[ds]}, {DIM_LABEL[dim]}")
    fig.tight_layout()
    top_legend(fig, legend_handles())
    save(fig, f"fig3_level_visited_{ds}")


# ---------------------------------------------------------------- Fig 4: entropy
def fig4(size):
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.1), sharey=True)
    for ax, dim in zip(axes, ("1d", "2d")):
        for d_i, ds in enumerate(DATASETS):
            for s_i in range(3):
                h = col(ds, dim, size, s_i, "entropy")
                if h is None:
                    missing("a bar of Fig 4", ds, dim, size)
                    continue
                x, v = d_i * 4 + s_i, h.mean()
                ax.bar(x, v, width=0.85, color=COLOR[s_i], edgecolor="white", linewidth=1)
                if v < 0.005:
                    ax.text(x, 0.02, "0", ha="center", va="bottom", fontsize=7, color="#404040")
        ax.set_xticks([d_i * 4 + 1 for d_i in range(3)], [DS_LABEL[d] for d in DATASETS])
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{DIM_LABEL[dim]}, query size {SIZE_LABEL[size]}")
    axes[0].set_ylabel("mean entropy of the returned node (bits)")
    fig.tight_layout()
    top_legend(fig, legend_handles())
    save(fig, f"fig4_entropy_{size}")


# ---------------------------------------------------------------- Fig 5: accuracy ratio and elements per query
def fig5(size):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TWO_COL, 2.3))
    for d_i, ds in enumerate(DATASETS):
        for k, (dim, s_i) in enumerate((("1d", 1), ("2d", 1), ("1d", 2), ("2d", 2))):
            t, a = col(ds, dim, size, 0, "size"), col(ds, dim, size, s_i, "size")
            if t is None or a is None:
                missing("a bar of Fig 5a", ds, dim, size)
                continue
            g = (t / a).mean()                     # mean accuracy ratio AR(Q) = |D_vTree(Q)| / |D_vG(Q)|
            x = d_i * 5 + k
            ax.bar(x, g, width=0.85, color=COLOR[s_i], edgecolor="white", linewidth=1,
                   hatch="////" if dim == "2d" else None)
            ax.text(x, g * 1.04, f"{g:.1f}", ha="center", va="bottom", fontsize=6, color="#404040")
    ax.axhline(1, color="#808080", lw=0.8)
    plain_log(ax)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.6)        # room for the value labels
    ax.set_xticks([d_i * 5 + 1.5 for d_i in range(3)], [DS_LABEL[d] for d in DATASETS])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("mean accuracy ratio AR")
    ax.set_title(f"(a) AR = |D_vTree| / |D_vG|, query size {SIZE_LABEL[size]}")
    P = matplotlib.patches.Patch

    for d_i, ds in enumerate(DATASETS):
        for k, dim in enumerate(("1d", "2d")):
            r = load(ds, dim, size)
            if r is None:
                missing("a box of Fig 5b", ds, dim, size)
                continue
            share = 100 * r["nin"] / int(r["N"])
            share = share[share > 0]
            x = d_i * 3 + k
            bx.boxplot([share], positions=[x], widths=0.7, whis=(5, 95), showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="#9c9c9c" if dim == "1d" else "white", edgecolor="#303030",
                                     linewidth=0.6, hatch=None if dim == "1d" else "////"),
                       medianprops=dict(color="#303030", linewidth=1.0),
                       whiskerprops=dict(color="#303030", linewidth=0.6),
                       capprops=dict(color="#303030", linewidth=0.6))
    plain_log(bx)
    bx.set_xticks([d_i * 3 + 0.5 for d_i in range(3)], [DS_LABEL[d] for d in DATASETS])
    bx.grid(axis="x", visible=False)
    bx.set_ylabel("elements inside a query, % of N")
    bx.set_title(f"(b) |D ∩ Q| / N, query size {SIZE_LABEL[size]} of the domain")
    fig.tight_layout(w_pad=2)
    top_legend(fig, [P(color=COLOR[1], label="3-DAG / 3-2D-DAG"), P(color=COLOR[2], label="5-DAG / 5-2D-DAG"),
                     P(facecolor="#9c9c9c", edgecolor="#303030", label="1D (plain / grey)"),
                     P(facecolor="white", edgecolor="#303030", hatch="////", label="2D (hatched)")], ncol=4)
    save(fig, f"fig5_ar_elements_{size}")


# ---------------------------------------------------------------- Fig 6: returned level distribution
def level_shares(ds, dim, size, s_i, levels):
    lv = col(ds, dim, size, s_i, "level_deep").astype(int)
    return np.array([(lv == l).mean() for l in levels]) * 100


def fig6(ds, size, twin):
    rows = [d for d in ("1d", "2d") if load(ds, d, size) is not None]
    if not rows:
        missing("Fig 6", ds, "1d/2d", size)
        return
    if twin:
        fig, axes = plt.subplots(len(rows), 1, figsize=(ONE_COL * 1.6, 2.0 * len(rows)), squeeze=False)
        panels = [(axes[i, 0], None) for i in range(len(rows))]
    else:
        fig, axes = plt.subplots(2 * len(rows), 1, figsize=(ONE_COL * 1.6, 2.9 * len(rows)), squeeze=False,
                                 gridspec_kw=dict(height_ratios=[1.6, 1] * len(rows)))
        panels = [(axes[2 * i, 0], axes[2 * i + 1, 0]) for i in range(len(rows))]
    for dim, (ax, cx) in zip(rows, panels):
        lv_all = np.concatenate([col(ds, dim, size, s_i, "level_deep") for s_i in range(3)]).astype(int)
        levels = np.arange(lv_all.min(), lv_all.max() + 1)
        w = 0.27
        if twin:
            cx = ax.twinx()
            cx.spines["right"].set_visible(True)
            cx.grid(False)
        for s_i in range(3):
            sh = level_shares(ds, dim, size, s_i, levels)
            ax.bar(levels + (s_i - 1) * w, sh, width=w, color=COLOR[s_i], edgecolor="white", linewidth=0.5,
                   label=NAMES[dim][s_i])
            cx.plot(levels, np.cumsum(sh), color=COLOR[s_i], lw=1.5, marker="o", ms=2.5,
                    ls="--" if twin else "-", label=NAMES[dim][s_i])
        ax.set_xticks(levels)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("queries (%)")
        ax.set_title(f"{DS_LABEL[ds]}, {DIM_LABEL[dim]}, query size {SIZE_LABEL[size]}: returned level")
        ax.legend(frameon=False, loc="upper left")
        cx.set_ylim(0, 102)
        cx.set_ylabel("cumulative (%)" + ("  (dashed)" if twin else ""))
        if not twin:
            cx.set_xticks(levels)
            cx.set_xlabel("level of the returned node")
        else:
            ax.set_xlabel("level of the returned node")
    fig.tight_layout()
    save(fig, f"fig6_levels{'_twin' if twin else ''}_{ds}_{size}")


# ---------------------------------------------------------------- summary table
def summary(sizes):
    rows = []
    for ds in DATASETS:
        for dim in ("1d", "2d"):
            for size in sizes:
                r = load(ds, dim, size)
                if r is None:
                    continue
                for s_i, name in enumerate(NAMES[dim]):
                    a, h = acc_of(ds, dim, size, s_i), col(ds, dim, size, s_i, "entropy")
                    ar_tree = (col(ds, dim, size, 0, "size") / col(ds, dim, size, s_i, "size")).mean()
                    rows.append(dict(dataset=ds, dim=dim, size=SIZE_LABEL[size], index=name,
                                     queries=len(r["nin"]), empty=int((r["nin"] == 0).sum()), A_mean=a.mean(), A_median=np.median(a),
                                     AR_mean=ar_tree,
                                     entropy_mean=h.mean(), entropy_pos=100 * (h > 0).mean(),
                                     level=col(ds, dim, size, s_i, "level_deep").mean(),
                                     visited=col(ds, dim, size, s_i, "visited").mean(),
                                     time_ms=col(ds, dim, size, s_i, "time_us").mean() / 1e3))
    if not rows:
        print("  no results found in", os.path.normpath(RESULTS))
        return
    os.makedirs(FIGURES, exist_ok=True)
    with open(os.path.join(FIGURES, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in row.items()})
    print("  wrote figures/summary.csv")

    tex = [r"% generated by plots.py -- \usepackage{booktabs}",
           r"\begin{table*}[t]", r"\centering\small",
           r"\caption{Mean accuracy $A$, mean accuracy ratio $AR$, mean entropy of the returned node (bits), share of queries with "
           r"entropy $>0$, mean number of nodes visited and mean query time, per dataset, dimension, "
           r"query size (share of the domain) and index.}",
           r"\label{tab:summary}",
           r"\begin{tabular}{llllrrrrrr}", r"\toprule",
           r"Dataset & Dim. & Size & Index & $A$ & $AR$ & $H$ (bits) & $H>0$ (\%) & Visited & Time (ms) \\",
           r"\midrule"]
    last = None
    for row in rows:
        key = (row["dataset"], row["dim"], row["size"])
        if last is not None and key[:2] != last[:2]:
            tex.append(r"\midrule")
        new_group = last is None or key[:2] != last[:2]
        lab = (DS_LABEL[row["dataset"]] if new_group else "", row["dim"].upper() if new_group else "",
               row["size"].replace("%", r"\%") if key != last else "")
        last = key
        tex.append(f"{lab[0]} & {lab[1]} & {lab[2]} & {row['index']} & {row['A_mean']:.2f} & {row['AR_mean']:.2f} & "
                   f"{row['entropy_mean']:.2f} & {row['entropy_pos']:.1f} & {row['visited']:.1f} & "
                   f"{row['time_ms']:.3f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    with open(os.path.join(FIGURES, "table_summary.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    print("  wrote figures/table_summary.tex")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="*", default=["p0001", "p001", "p01"], choices=list(SIZE_P),
                    help="query sizes to show (default: 0.01%% 0.1%% 1%%)")
    ap.add_argument("--dataset", default="nyc", choices=DATASETS, help="dataset of Figs 2, 3 and 6")
    ap.add_argument("--fig6-size", default="p0001", choices=list(SIZE_P), help="query size of Fig 6")
    a = ap.parse_args()
    sizes = sorted(a.sizes, key=SIZE_P.get)
    print("results from", os.path.normpath(RESULTS))
    for s in sizes:
        fig1(s)
        fig4(s)
        fig5(s)
    fig2(a.dataset, sizes, band=False)
    fig2(a.dataset, sizes, band=True)
    fig3(a.dataset, sizes)
    fig6(a.dataset, a.fig6_size, twin=False)
    fig6(a.dataset, a.fig6_size, twin=True)
    summary(sizes)
    print("done; figures in", os.path.normpath(FIGURES))
