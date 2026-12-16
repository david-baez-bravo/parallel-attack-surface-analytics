"""results/*.csv -> results/timings_summary.csv and plots/*.png"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
RES, PLOTS = ROOT / "results", ROOT / "plots"
GRAPHS = ["email-EuAll", "wiki-Talk", "as-skitter", "roadNet-CA", "soc-LiveJournal1"]
ALGS = {"bfs": "BFS", "pr": "PageRank"}
C = {
    "omp": "#1f77b4",
    "vertex": "#d62728",
    "edge": "#ff7f0e",
    "rand": "#2ca02c",
    "cuda": "#9467bd",
    "nofilter": "#7f7f7f",
}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


def summarize():
    raw = pd.read_csv(RES / "timings_raw.csv")
    num = ["time", "teps", "iters", "time_iter", "comm", "bytes", "imb", "h2d"]
    keys = ["name", "alg", "variant", "graph", "P", "T", "part", "block", "map", "filter"]
    s = raw.groupby(keys, dropna=False)[num].median().reset_index()
    seq = s[s.variant == "seq"].set_index(["alg", "graph"])["time"]
    base = s.graph.str.replace("_rand", "", regex=False)
    s["speedup"] = [seq.get((a, g), np.nan) / t for a, g, t in zip(s.alg, base, s.time, strict=True)]
    cores = np.where(s.variant == "cuda", 1, s["P"].fillna(1) * s["T"].fillna(1))
    s["efficiency"] = s.speedup / cores
    s.to_csv(RES / "timings_summary.csv", index=False)
    return s


def sel(s, **kw):
    m = np.ones(len(s), bool)
    for k, v in kw.items():
        m &= (s[k] == v).values
    return s[m]


def scaling(s):
    for alg, title in ALGS.items():
        fig, axs = plt.subplots(1, len(GRAPHS), figsize=(13.5, 2.05), sharey=False)
        for ax, g in zip(axs, GRAPHS, strict=True):
            o = sel(s, alg=alg, variant="omp", graph=g).sort_values("T")
            ax.plot(o["T"], o.speedup, "o-", c=C["omp"], label="OpenMP (T threads)")
            for part in ["vertex", "edge"]:
                mm = sel(s, alg=alg, variant="mpi", graph=g, part=part, T=1)
                mm = mm[~mm.name.str.contains("nofilter|ghost|hybrid")].sort_values("P")
                lab = f"MPI, {part} part." + (" (allgather)" if alg == "pr" else "")
                ax.plot(mm.P, mm.speedup, "s--", c=C[part], label=lab)
            if alg == "pr":
                mm = sel(s, alg=alg, variant="mpi", graph=g, part="edge", T=1)
                mm = mm[mm.name.str.contains("ghost")].sort_values("P")
                ax.plot(mm.P, mm.speedup, "^-", c=C["rand"], label="MPI, edge part., ghost exchange")
            cu = sel(s, alg=alg, variant="cuda", graph=g)
            if len(cu):
                ax.axhline(cu.speedup.max(), c=C["cuda"], ls=":", label="CUDA best (kernel only)")
            ax.plot([1, 16], [1, 16], c="k", lw=0.6, alpha=0.4)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_title(g)
            ax.set_xlabel("threads or processes")
        axs[0].set_ylabel(f"{title} speedup")
        h, lab = axs[0].get_legend_handles_labels()
        fig.legend(
            h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=len(lab), fontsize=9, frameon=False
        )
        fig.tight_layout()
        fig.savefig(PLOTS / f"scaling_{alg}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def comm_breakdown(s):
    fig, axs = plt.subplots(2, 1, figsize=(4.6, 3.85), sharex=True)
    for ax, alg in zip(axs, ALGS, strict=True):
        labels, comp, comm = [], [], []
        for g in GRAPHS:
            r = sel(s, alg=alg, variant="mpi", graph=g, P=8, part="edge")
            r = r[~r.name.str.contains("nofilter")]
            if alg == "pr":
                r = r[r.name.str.contains("ghost")]
            if len(r):
                labels.append(g)
                comm.append(r.comm.iloc[0])
                comp.append(r.time.iloc[0] - r.comm.iloc[0])
        x = np.arange(len(labels))
        comp, comm = np.array(comp), np.array(comm)
        tot = comp + comm
        ax.bar(x, comp / tot, color="#1f77b4", label="compute")
        ax.bar(x, comm / tot, bottom=comp / tot, color="#d62728", label="MPI (incl. waiting)")
        ax.set_xticks(x, labels, rotation=20)
        ax.set_title(f"{ALGS[alg]}, P = 8, edge partition" + (", ghost" if alg == "pr" else ""))
        ax.set_ylabel("time fraction")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(PLOTS / "comm_breakdown.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def partition(s):
    fig, axs = plt.subplots(1, 4, figsize=(11, 1.95))
    for col, g in enumerate(["as-skitter", "soc-LiveJournal1"]):
        metrics = [("bytes", "MB sent per source"), ("imb", "imbalance (max/mean)")]
        for row, (metric, lab) in enumerate(metrics):
            ax = axs[2 * col + row]
            series = [
                ("vertex", g, "vertex", False),
                ("edge", g, "edge", False),
                ("rand", g + "_rand", "vertex", False),
                ("nofilter", g, "vertex", True),
            ]
            names = {
                "vertex": "vertex blocks",
                "edge": "edge blocks",
                "rand": "random relabel",
                "nofilter": "vertex, no send filter",
            }
            for key, gg, part, nof in series:
                r = sel(s, alg="bfs", variant="mpi", graph=gg, part=part)
                r = r[r.name.str.contains("nofilter") == nof]
                r = r[r.P > 1].sort_values("P")
                if metric == "imb" and nof:
                    continue
                y = r[metric] / (1e6 if metric == "bytes" else 1)
                ax.plot(r.P, y, "o-", c=C[key], label=names[key])
            ax.set_xscale("log", base=2)
            ax.set_xticks([2, 4, 8], ["2", "4", "8"])
            ax.set_title(g)
            ax.set_ylabel(lab)
            ax.set_xlabel("MPI processes")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / "partition.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def cuda(s):
    """Best speedup over block sizes per mapping (block size changes time by only a few percent)."""
    fig, axs = plt.subplots(2, 1, figsize=(4.6, 3.85), sharex=True)
    w = 0.38
    for ax, alg in zip(axs, ALGS, strict=True):
        for i, mp in enumerate(["thread", "warp"]):
            y = [sel(s, alg=alg, variant="cuda", graph=g, map=mp).speedup.max() for g in GRAPHS]
            bars = ax.bar(
                np.arange(len(GRAPHS)) + (i - 0.5) * w,
                y,
                w,
                label=f"{mp} per vertex",
                color="#8c564b" if mp == "thread" else C["cuda"],
            )
            ax.bar_label(bars, fmt="%.1f", fontsize=7)
        ax.set_xticks(range(len(GRAPHS)), GRAPHS, rotation=20)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_yticks([1, 3, 10, 30])
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.set_ylabel("speedup")
        ax.set_ylim(top=ax.get_ylim()[1] * 1.7)
        ax.set_title(f"CUDA {ALGS[alg]}")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(PLOTS / "cuda_mapping.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def hybrid(s):
    fig, ax = plt.subplots(figsize=(4.5, 2.6))
    splits = ["8x1", "4x2", "2x4", "1x8"]
    w = 0.38
    for i, g in enumerate(["as-skitter", "soc-LiveJournal1"]):
        y = [sel(s, name=f"pr hybrid {g} {sp}").speedup.max() for sp in splits]
        ax.bar(np.arange(4) + (i - 0.5) * w, y, w, label=g)
    ax.set_xticks(range(4), [f"{sp.replace('x', ' x ')}" for sp in splits])
    ax.set_xlabel("MPI ranks x OpenMP threads")
    ax.set_ylabel("speedup")
    ax.set_title("Hybrid PageRank (8 cores)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / "hybrid_pr.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def domain():
    if not (RES / "hardening.csv").exists():
        return
    b, h = pd.read_csv(RES / "blast_radius.csv"), pd.read_csv(RES / "hardening.csv")
    gs = list(h.graph.unique())
    fig, axs = plt.subplots(1, 1 + len(gs), figsize=(10, 2.1))
    for g in gs:
        m = b[b.graph == g].groupby("hops").frac.mean()
        axs[0].plot(m.index, m.values * 100, "o-", ms=3, label=g)
    axs[0].set_xlabel("hops from compromised seed")
    axs[0].set_ylabel("vertices reached (%)")
    axs[0].set_title("Blast radius (mean of 50 seeds)")
    axs[0].legend(fontsize=7)
    for ax, g in zip(axs[1:], gs, strict=True):
        for strat, c in [
            ("pagerank", "#d62728"),
            ("reverse_pagerank", "#ff7f0e"),
            ("degree", "#1f77b4"),
            ("random", "#7f7f7f"),
        ]:
            r = h[(h.graph == g) & (h.strategy == strat)]
            ax.plot(r.k.replace(0, 3), r.mean_frac * 100, "o-", ms=3, c=c, label=strat)
        ax.set_xscale("log")
        ax.set_xlabel("hardened vertices k (k=0 drawn at 3)")
        ax.set_ylabel("mean reach (%)")
        ax.set_title(f"Hardening: {g}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / "domain.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    PLOTS.mkdir(exist_ok=True)
    domain()
    if (RES / "timings_raw.csv").exists():
        s = summarize()
        scaling(s)
        comm_breakdown(s)
        partition(s)
        cuda(s)
        hybrid(s)


if __name__ == "__main__":
    main()
