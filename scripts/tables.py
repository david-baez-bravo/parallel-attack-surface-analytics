"""Print LaTeX table rows for the report from results/timings_summary.csv."""

import pandas as pd

s = pd.read_csv("results/timings_summary.csv")
G = ["email-EuAll", "wiki-Talk", "as-skitter", "roadNet-CA", "soc-LiveJournal1"]
SHORT = {
    "email-EuAll": "email-EuAll",
    "wiki-Talk": "wiki-Talk",
    "as-skitter": "as-skitter",
    "roadNet-CA": "roadNet-CA",
    "soc-LiveJournal1": "LiveJournal",
}


def best(alg, g, mask):
    x = s[(s.alg == alg) & (s.graph == g) & mask]
    return x.loc[x.speedup.idxmax()]


print("% best speedups")
for alg in ["bfs", "pr"]:
    for g in G:
        seq = s[(s.alg == alg) & (s.graph == g) & (s.variant == "seq")].time.iloc[0]
        o = best(alg, g, s.variant == "omp")
        m = best(alg, g, s.variant.isin(["mpi", "hybrid"]) & (s.P > 1))
        c = best(alg, g, s.variant == "cuda")
        cs = seq / (c.time + c.h2d) if alg == "pr" else seq / (c.time + c.h2d / 8)
        ghost = "ghost" in m["name"] or "hybrid" in m["name"]  # hybrid runs use the ghost exchange
        if ghost != (alg == "pr"):
            print(f"% NOTE: best MPI run for {alg} {g} has ghost={ghost}")
        speedups = f"{o.speedup:.1f} & {m.speedup:.1f} & {c.speedup:.1f} & {cs:.1f}"
        config = f"{int(m.P)} $\\times$ {int(m['T'])} & {m.part}"
        print(f"{SHORT[g]} & {seq * 1e3:.1f} & {speedups} & {config} \\\\")

print("% PR communication at P=8, edge partition")
for g in G + ["as-skitter_rand", "soc-LiveJournal1_rand"]:
    part = "vertex" if "rand" in g else "edge"
    x = s[(s.alg == "pr") & (s.graph == g) & s.name.str.startswith("pr mpi") & (s.P == 8) & (s.part == part)]
    a = x[~x.name.str.contains("ghost")].iloc[0]
    gh = x[x.name.str.contains("ghost")].iloc[0]
    it = a.iters
    mb = f"{a.bytes / it / 1e6:.1f} & {gh.bytes / it / 1e6:.2f} & {a.bytes / gh.bytes:.0f}"
    print(f"{g} & {mb} & {a.time:.2f} & {gh.time:.2f} & {gh.imb:.2f} \\\\")
