/* pr_mpi.c - MPI (+OpenMP = hybrid) pull PageRank over IN edges.
 * Usage: mpirun -np P pr_mpi [-p vertex|edge] [-o out.bin] graph.bin
 * Rank r owns vertices [bnd[r], bnd[r+1]) and their IN rows. Per iteration: local contrib,
 * MPI_Allgatherv of contrib (everyone gets all n values), local pull, one MPI_Allreduce of
 * {err, dangling sum of the new ranks}.
 * Bytes counting (estimate, summed over ranks): Allgatherv = each rank sends its block to the
 * P-1 others -> nloc*8*(P-1) per rank; Allreduce of 2 doubles -> 16*(P-1) per rank. */
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <unistd.h>
#include "graph.h"

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    const char *out = NULL;
    int mode = PART_VERTEX, c;
    while ((c = getopt(argc, argv, "o:p:")) != -1) {
        if (c == 'o') out = optarg;
        if (c == 'p') mode = strcmp(optarg, "edge") == 0 ? PART_EDGE : PART_VERTEX;
    }
    if (optind >= argc) die("usage: pr_mpi [-p vertex|edge] [-o out] graph.bin");
    const char *path = argv[optind];

    int64_t *io = graph_load_offsets(path, DIR_IN);
    int64_t *oo = graph_load_offsets(path, DIR_OUT);
    int64_t n;
    { int64_t m; graph_header(path, &n, &m, NULL); }
    int64_t *bnd = xmalloc((P + 1) * sizeof(int64_t));
    partition_bounds(io, n, P, mode, bnd);
    int64_t lo = bnd[rank], hi = bnd[rank + 1], nloc = hi - lo;
    csr_t g;
    graph_load_rows(path, DIR_IN, lo, hi, &g);
    int *cnt = xmalloc(P * sizeof(int)), *dsp = xmalloc(P * sizeof(int));
    for (int p = 0; p < P; p++) { cnt[p] = (int)(bnd[p + 1] - bnd[p]); dsp[p] = (int)bnd[p]; }
    int64_t *od = xmalloc(nloc * sizeof(int64_t));
    for (int64_t i = 0; i < nloc; i++) od[i] = oo[lo + i + 1] - oo[lo + i];
    free(io); free(oo);

    double d = 0.85;
    double *r = xmalloc(nloc * sizeof(double)), *rn = xmalloc(nloc * sizeof(double));
    double *contrib = xmalloc(n * sizeof(double));
    double ldang = 0;
    for (int64_t i = 0; i < nloc; i++) { r[i] = 1.0 / n; if (!od[i]) ldang += r[i]; }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime(), comm = 0, bytes = 0, tc;
    double dang;
    tc = MPI_Wtime();
    MPI_Allreduce(&ldang, &dang, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    comm += MPI_Wtime() - tc;
    bytes += 8.0 * (P - 1);
    int it = 0;
    double err = 1;
    while (it < 200 && err >= 1e-9) {
        double *cl = contrib + lo;
        #pragma omp parallel for
        for (int64_t i = 0; i < nloc; i++) cl[i] = od[i] ? r[i] / od[i] : 0;
        tc = MPI_Wtime();
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, contrib, cnt, dsp, MPI_DOUBLE, MPI_COMM_WORLD);
        comm += MPI_Wtime() - tc;
        bytes += 8.0 * nloc * (P - 1);

        double base = (1 - d) / n + d * dang / n;
        double lerr = 0, nd = 0;
        #pragma omp parallel for schedule(dynamic, 512) reduction(+:lerr, nd)
        for (int64_t i = 0; i < nloc; i++) {
            double s = 0;
            for (int64_t e = g.off[i]; e < g.off[i + 1]; e++) s += contrib[g.adj[e]];
            rn[i] = base + d * s;
            lerr += fabs(rn[i] - r[i]);
            if (!od[i]) nd += rn[i];
        }
        double loc[2] = {lerr, nd}, glob[2];
        tc = MPI_Wtime();
        MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        comm += MPI_Wtime() - tc;
        bytes += 16.0 * (P - 1);
        err = glob[0];
        dang = glob[1];
        double *t = r; r = rn; rn = t;
        it++;
    }
    double time = MPI_Wtime() - t0, comp = time - comm;

    double tmax, cmax, compmax, compsum, btot;
    MPI_Reduce(&time, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm, &cmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comp, &compmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comp, &compsum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&bytes, &btot, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (out) { /* reuse contrib as the gather buffer for the full rank vector */
        MPI_Gatherv(r, (int)nloc, MPI_DOUBLE, contrib, cnt, dsp, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            FILE *f = fopen(out, "wb");
            fwrite(contrib, sizeof(double), n, f);
            fclose(f);
        }
    }
    if (rank == 0)
        printf("RESULT alg=pr variant=mpi graph=%s P=%d T=%d part=%s iters=%d time=%.6f time_iter=%.6f comm=%.6f bytes=%.0f imb=%.4f\n",
               base_name(path), P, omp_get_max_threads(), mode == PART_EDGE ? "edge" : "vertex", it, tmax,
               tmax / it, cmax, btot, compmax / (compsum / P));
    MPI_Finalize();
    return 0;
}
