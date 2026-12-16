"""Run the whole benchmark matrix and append every run to results/timings_raw.csv.

Re-running skips (config, rep) pairs already in the CSV, so an interrupted run can continue.
Usage: python scripts/run_experiments.py [--quick]
"""

import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN, DATA, RES = ROOT / "bin", ROOT / "data", ROOT / "results"
RAW = RES / "timings_raw.csv"
REPS = 3
QUICK = "--quick" in sys.argv

GRAPHS = ["email-EuAll", "wiki-Talk", "as-skitter", "roadNet-CA", "soc-LiveJournal1"]
RAND = {"as-skitter": "as-skitter_rand", "soc-LiveJournal1": "soc-LiveJournal1_rand"}
THREADS = [1, 2, 4, 8, 16]
PROCS = [1, 2, 4, 8]
HYBRID = [(8, 1), (4, 2), (2, 4), (1, 8)]
BLOCKS = [64, 128, 256, 512, 1024]
if QUICK:
    GRAPHS, THREADS, PROCS, BLOCKS, REPS = ["as-skitter"], [1, 8], [1, 8], [256], 1


def omp_env(t):
    env = dict(os.environ, OMP_NUM_THREADS=str(t), OMP_PROC_BIND="close")
    env["OMP_PLACES"] = "threads" if t > 8 else "cores"
    return env


def configs():
    """Yield (name, cmd, env) for every experiment."""
    for g in GRAPHS:
        gp = str(DATA / f"{g}.bin")
        for alg in ["bfs", "pr"]:
            # sequential and CUDA runs are pinned with taskset, like the MPI P=1 runs
            yield f"{alg} seq {g}", ["taskset", "-c", "0", BIN / f"{alg}_seq", gp], None
            for t in THREADS:
                yield f"{alg} omp {g} T{t}", [BIN / f"{alg}_omp", gp], omp_env(t)
            for p in PROCS:
                for part in ["vertex", "edge"]:
                    cmd = ["mpirun", "-np", p, "--bind-to", "core", BIN / f"{alg}_mpi", gp, "-p", part]
                    yield f"{alg} mpi {g} P{p} {part}", cmd, omp_env(1)
            if alg == "pr":
                for p in PROCS[1:]:
                    for part in ["vertex", "edge"]:
                        cmd = ["mpirun", "-np", p, "--bind-to", "core", BIN / "pr_mpi", gp, "-p", part, "-g"]
                        yield f"pr mpi {g} P{p} {part} ghost", cmd, omp_env(1)
            for b in BLOCKS:
                for mp in ["thread", "warp"]:
                    cmd = ["taskset", "-c", "0", BIN / f"{alg}_cuda", gp, "-b", b, "-m", mp]
                    yield f"{alg} cuda {g} b{b} {mp}", cmd, None
        # BFS communication filter off (only where it matters)
        if g in RAND:
            for p in PROCS[1:]:
                cmd = ["mpirun", "-np", p, "--bind-to", "core", BIN / "bfs_mpi", gp, "-p", "vertex", "-d"]
                yield f"bfs mpi {g} P{p} vertex nofilter", cmd, omp_env(1)
            # random relabelling = random partition
            rp = str(DATA / f"{RAND[g]}.bin")
            for alg in ["bfs", "pr"]:
                for p in PROCS[1:]:
                    cmd = ["mpirun", "-np", p, "--bind-to", "core", BIN / f"{alg}_mpi", rp, "-p", "vertex"]
                    yield f"{alg} mpi {RAND[g]} P{p} vertex", cmd, omp_env(1)
                    if alg == "pr":
                        yield f"pr mpi {RAND[g]} P{p} vertex ghost", cmd + ["-g"], omp_env(1)
            # hybrid MPI+OpenMP PageRank, P x T = 8
            for p, t in HYBRID:
                cmd = [
                    "mpirun",
                    "-np",
                    p,
                    "--map-by",
                    f"slot:PE={t}",
                    "--bind-to",
                    "core",
                    BIN / "pr_mpi",
                    gp,
                    "-p",
                    "edge",
                    "-g",
                ]
                yield f"pr hybrid {g} {p}x{t}", cmd, omp_env(t)


def parse(out):
    line = next(ln for ln in out.splitlines() if ln.startswith("RESULT"))
    row = dict(kv.split("=", 1) for kv in line.split()[1:])
    row["graph"] = row["graph"].removesuffix(".bin")
    return row


def main():
    RES.mkdir(exist_ok=True)
    done = set()
    if RAW.exists():
        with open(RAW) as f:
            done = {(r["name"], r["rep"]) for r in csv.DictReader(f)}
    fields = [
        "name",
        "rep",
        "alg",
        "variant",
        "graph",
        "P",
        "T",
        "part",
        "time",
        "teps",
        "iters",
        "time_iter",
        "comm",
        "bytes",
        "imb",
        "reached",
        "depth",
        "h2d",
        "block",
        "map",
        "filter",
        "ghost",
        "setup",
    ]
    new = not RAW.exists()
    with open(RAW, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        for name, cmd, env in configs():
            for rep in range(REPS):
                if (name, str(rep)) in done:
                    continue
                cmd = [str(c) for c in cmd]
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if r.returncode != 0:
                    print(f"FAILED {name}: {r.stderr.strip()[:300]}", flush=True)
                    break
                row = parse(r.stdout)
                row.update(name=name, rep=rep)
                w.writerow(row)
                f.flush()
                print(f"{name:45s} rep{rep} time={row['time']}", flush=True)


if __name__ == "__main__":
    main()
