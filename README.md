# Parallel Attack-Surface Analytics: BFS and PageRank with OpenMP, MPI and CUDA

CIIC 5019 High-Performance Computing, final project (#17 Distributed Graph Analytics).

BFS (how far a compromise can spread from one host) and PageRank (which hosts matter most) on
real network graphs, each in four versions: sequential C, OpenMP, MPI (C, also hybrid MPI+OpenMP
for PageRank) and CUDA.

| Path | Contents |
|------|----------|
| `src/graph.h` | binary CSR format, row-range loading, partitioning, BFS sources, timer |
| `src/bfs_{seq,omp,mpi}.c`, `src/bfs_cuda.cu` | BFS versions |
| `src/pr_{seq,omp,mpi}.c`, `src/pr_cuda.cu` | PageRank versions |
| `tools/fetch_datasets.sh`, `tools/convert_all.sh`, `tools/snap_to_csr.c` | download SNAP graphs, convert to binary CSR |
| `scripts/run_experiments.py` | full benchmark matrix → `results/timings_raw.csv` (median of 3 used) |
| `scripts/domain.py` | blast radius + hardening experiment → `results/blast_radius.csv`, `results/hardening.csv` |
| `scripts/plot.py` | summary CSV + `plots/*.png` |
| `CONVENTIONS.md` | command-line flags, algorithm definitions, output format |
| `report/` | LaTeX report (IEEE conference format) |

## Requirements

GCC 13 with OpenMP, Open MPI 4.1, CUDA 13 (sm_86 GPU), Python 3 with `requirements.txt`.
Tested on AMD Ryzen 7 5700 (8 cores / 16 threads), 16 GB RAM, RTX 3060 12 GB, Ubuntu 24.04.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
make                          # all programs into bin/ (and tools/snap_to_csr)
bash tools/fetch_datasets.sh  # ~290 MB from snap.stanford.edu into data/raw/
bash tools/convert_all.sh     # data/*.bin
.venv/bin/python scripts/run_experiments.py
.venv/bin/python scripts/domain.py
.venv/bin/python scripts/plot.py
```

## Run one program

```bash
bin/bfs_seq data/as-skitter.bin -k 8 -o levels.bin
OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=close bin/pr_omp data/as-skitter.bin
mpirun -np 8 --bind-to core bin/bfs_mpi data/as-skitter.bin -p edge
OMP_NUM_THREADS=2 mpirun -np 4 --map-by slot:PE=2 --bind-to core bin/pr_mpi data/as-skitter.bin -p edge
bin/pr_cuda data/as-skitter.bin -b 256 -m warp
```

Each program prints one `RESULT key=value ...` line (format in `CONVENTIONS.md`).

## Core binding

Every run is pinned so the OS cannot migrate it: the sequential and CUDA programs with
`taskset -c 0`; OpenMP threads with `OMP_PLACES=cores OMP_PROC_BIND=close` (`threads` for T = 16);
MPI ranks with `--bind-to core`; hybrid ranks with `--map-by slot:PE=T --bind-to core`, one core per thread.
Check with `mpirun --report-bindings` or `OMP_DISPLAY_AFFINITY=true`.
