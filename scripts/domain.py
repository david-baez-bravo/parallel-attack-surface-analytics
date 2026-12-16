"""Application-specific experiment: blast radius and hardening.

For each directed communication graph:
  1. blast radius: fraction of vertices a compromised seed reaches within h hops (BFS over out-edges);
  2. hardening: remove the top-k vertices by PageRank, by degree (in+out), or k random vertices,
     then measure the mean fraction of the graph reachable from the same random seeds.
PageRank comes from bin/pr_seq. Output: results/blast_radius.csv, results/hardening.csv
"""

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GRAPHS = ["email-EuAll", "wiki-Talk"]
KS = [0, 10, 30, 100, 300, 1000, 3000]
NSEEDS = 50
MAXH = 12


def load(path):
    b = np.fromfile(path, dtype=np.int64, count=4)
    n, m = int(b[1]), int(b[2])
    o = 32
    out_off = np.fromfile(path, np.int64, n + 1, offset=o)
    o += 8 * (n + 1)
    out_adj = np.fromfile(path, np.int32, m, offset=o)
    o += 4 * m
    in_off = np.fromfile(path, np.int64, n + 1, offset=o)
    return n, out_off, out_adj, np.diff(out_off) + np.diff(in_off)


def reverse_pagerank(n, off, adj, d=0.85, tol=1e-9):
    """PageRank on the reversed graph (same formula as the C code): scores vertices that can reach many."""
    import scipy.sparse as sp

    A = sp.csr_matrix((np.ones(len(adj)), adj, off), shape=(n, n))  # A[u, v] = 1 for u -> v
    indeg = np.asarray(A.sum(axis=0)).ravel()  # out-degree in the reversed graph
    r = np.full(n, 1.0 / n)
    for _ in range(200):
        c = np.divide(r, indeg, out=np.zeros(n), where=indeg > 0)
        rn = (1 - d) / n + d * (A @ c + r[indeg == 0].sum() / n)  # pull over reversed in-edges = out-edges
        err = np.abs(rn - r).sum()
        r = rn
        if err < tol:
            break
    return r


def bfs(off, adj, s, blocked):
    """Numpy frontier BFS; returns hop level per vertex (-1 = unreached)."""
    level = np.full(len(off) - 1, -1, np.int32)
    level[s] = 0
    f, d = np.array([s]), 0
    while f.size:
        st, ln = off[f], off[f + 1] - off[f]
        tot = ln.sum()
        if tot == 0:
            break
        idx = np.repeat(st - np.concatenate(([0], np.cumsum(ln)[:-1])), ln) + np.arange(tot)
        nb = adj[idx]
        nb = nb[(level[nb] < 0) & ~blocked[nb]]
        d += 1
        level[nb] = d
        f = np.flatnonzero(level == d)
    return level


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    blast, hard = [], []
    for g in GRAPHS:
        path = ROOT / "data" / f"{g}.bin"
        n, off, adj, deg = load(path)
        rfile = ROOT / "results" / f"pr_{g}.bin"
        subprocess.run(
            [str(ROOT / "bin" / "pr_seq"), str(path), "-o", str(rfile)], check=True, capture_output=True
        )
        pr = np.fromfile(rfile, np.float64)
        rng = np.random.default_rng(2026)
        order = {
            "pagerank": np.argsort(-pr, kind="stable"),
            "degree": np.argsort(-deg, kind="stable"),
            "reverse_pagerank": np.argsort(-reverse_pagerank(n, off, adj), kind="stable"),
            "random": rng.permutation(n),
        }
        # seeds: vertices with out-edges that no strategy ever hardens
        excluded = np.zeros(n, bool)
        for o in order.values():
            excluded[o[: max(KS)]] = True
        cand = np.flatnonzero((np.diff(off) > 0) & ~excluded)
        seeds = rng.choice(cand, NSEEDS, replace=False)

        none = np.zeros(n, bool)
        for s in seeds:
            lv = bfs(off, adj, s, none)
            for h in range(MAXH + 1):
                blast.append({"graph": g, "seed": s, "hops": h, "frac": np.mean((lv >= 0) & (lv <= h))})
        for strat, o in order.items():
            for k in KS:
                blocked = np.zeros(n, bool)
                blocked[o[:k]] = True
                fr = [np.mean(bfs(off, adj, s, blocked) >= 0) for s in seeds]
                hard.append(
                    {
                        "graph": g,
                        "strategy": strat,
                        "k": k,
                        "mean_frac": np.mean(fr),
                        "median_frac": np.median(fr),
                    }
                )
                print(g, strat, k, f"{np.mean(fr):.4f}", flush=True)
    pd.DataFrame(blast).to_csv(ROOT / "results" / "blast_radius.csv", index=False)
    pd.DataFrame(hard).to_csv(ROOT / "results" / "hardening.csv", index=False)


if __name__ == "__main__":
    main()
