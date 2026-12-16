"""Print LaTeX table rows for the report from results/timings_summary.csv."""

import pandas as pd

s = pd.read_csv("results/timings_summary.csv")
G = ["wiki-Talk", "as-skitter", "roadNet-CA", "soc-LiveJournal1"]
SHORT = {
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
        unit = 1e3
        mlab = m["name"].split(g)[1].strip().replace("vertex", "v").replace("edge", "e").replace("ghost", "g")
        name = "BFS" if alg == "bfs" else "PR"
        omp = f"{o.speedup:.2f} ({int(o['T'])})"
        mpi = f"{m.speedup:.2f} ({mlab})"
        gpu = f"{c.speedup:.1f} ({c['map'][0]})"
        print(f"{name} & {SHORT[g]} & {seq * unit:.1f} & {omp} & {mpi} & {gpu} & {cs:.1f} \\\\")

print("% PR communication at P=8, edge partition")
for g in G + ["as-skitter_rand", "soc-LiveJournal1_rand"]:
    part = "vertex" if "rand" in g else "edge"
    x = s[(s.alg == "pr") & (s.graph == g) & s.name.str.startswith("pr mpi") & (s.P == 8) & (s.part == part)]
    a = x[~x.name.str.contains("ghost")].iloc[0]
    gh = x[x.name.str.contains("ghost")].iloc[0]
    it = a.iters
    mb = f"{a.bytes / it / 1e6:.1f} & {gh.bytes / it / 1e6:.2f} & {a.bytes / gh.bytes:.0f}$\\times$"
    print(f"{g} & {mb} & {a.time:.2f} & {gh.time:.2f} & {gh.imb:.2f} \\\\")
