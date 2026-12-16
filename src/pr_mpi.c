/* pr_mpi.c - MPI (+OpenMP = hybrid) pull PageRank over IN edges.
 * Usage: mpirun -np P pr_mpi [-p vertex|edge] [-g] [-o out.bin] graph.bin
 * Rank r owns vertices [bnd[r], bnd[r+1]) and their IN rows. Per iteration: local contrib,
 * exchange of contrib values, local pull, one MPI_Allreduce of {err, dangling sum of new ranks}.
 * Exchange: default = MPI_Allgatherv of the whole contrib vector (everyone gets all n values).
 *   -g = ghost exchange: in a setup phase each rank asks the owners for the distinct remote
 *   sources of its in-rows and renumbers in_adj to [owned | ghost slots]; per iteration one
 *   MPI_Alltoallv delivers only the requested values into the ghost slots.
 * Bytes counting (summed over ranks, per-iteration traffic + initial Allreduce; setup excluded):
 *   Allgatherv: each rank sends its block to the P-1 others -> nloc*8*(P-1) per rank.
 *   Ghost Alltoallv: 8 bytes per value actually sent to another rank.
 *   Allreduce of k doubles: estimate 8*k*(P-1) per rank. */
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
    int mode = PART_VERTEX, ghost = 0, c;
    while ((c = getopt(argc, argv, "o:p:g")) != -1) {
        if (c == 'o') out = optarg;
        if (c == 'p') mode = strcmp(optarg, "edge") == 0 ? PART_EDGE : PART_VERTEX;
        if (c == 'g') ghost = 1;
    }
    if (optind >= argc) die("usage: pr_mpi [-p vertex|edge] [-g] [-o out] graph.bin");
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
    int64_t nnz = g.off[nloc];

    /* ---- ghost setup ---- */
    MPI_Barrier(MPI_COMM_WORLD);
    double ts = MPI_Wtime();
    int64_t ng = 0, nsend = 0;
    int *gcnt = NULL, *gdsp = NULL, *scnt = NULL, *sdsp = NULL, *req = NULL;
    if (ghost) {
        int32_t *map = xmalloc(n * sizeof(int32_t)); /* global id -> ghost slot, -1 = not needed */
        memset(map, 0xff, n * sizeof(int32_t));
        for (int64_t e = 0; e < nnz; e++) {
            int32_t u = g.adj[e];
            if (u < lo || u >= hi) map[u] = 0;
        }
        gcnt = calloc(P, sizeof(int)); gdsp = xmalloc(P * sizeof(int));
        scnt = xmalloc(P * sizeof(int)); sdsp = xmalloc(P * sizeof(int));
        for (int64_t u = 0; u < n; u++) if (map[u] == 0) ng++;
        int32_t *gid = xmalloc(ng * sizeof(int32_t));
        ng = 0; /* scanning in id order groups ghosts by owner (owners hold contiguous ranges) */
        for (int64_t u = 0; u < n; u++)
            if (map[u] == 0) { gid[ng] = (int32_t)u; map[u] = (int32_t)(nloc + ng); ng++; gcnt[owner_of(u, bnd, P)]++; }
        for (int64_t e = 0; e < nnz; e++) {
            int32_t u = g.adj[e];
            g.adj[e] = (u >= lo && u < hi) ? (int32_t)(u - lo) : map[u];
        }
        free(map);
        MPI_Alltoall(gcnt, 1, MPI_INT, scnt, 1, MPI_INT, MPI_COMM_WORLD);
        gdsp[0] = sdsp[0] = 0;
        for (int p = 1; p < P; p++) { gdsp[p] = gdsp[p - 1] + gcnt[p - 1]; sdsp[p] = sdsp[p - 1] + scnt[p - 1]; }
        nsend = sdsp[P - 1] + scnt[P - 1];
        req = xmalloc(nsend * sizeof(int));
        MPI_Alltoallv(gid, gcnt, gdsp, MPI_INT, req, scnt, sdsp, MPI_INT, MPI_COMM_WORLD);
        for (int64_t k = 0; k < nsend; k++) req[k] -= (int)lo; /* to local index */
        free(gid);
    }
    double setup = MPI_Wtime() - ts;

    double d = 0.85;
    double *r = xmalloc(nloc * sizeof(double)), *rn = xmalloc(nloc * sizeof(double));
    /* x = array the pull loop reads; cl = where owned contribs are written */
    double *x = xmalloc((ghost ? nloc + ng : n) * sizeof(double));
    double *cl = ghost ? x : x + lo;
    double *sbuf = xmalloc(nsend * sizeof(double));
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
        #pragma omp parallel for
        for (int64_t i = 0; i < nloc; i++) cl[i] = od[i] ? r[i] / od[i] : 0;
        if (ghost) {
            #pragma omp parallel for
            for (int64_t k = 0; k < nsend; k++) sbuf[k] = x[req[k]];
            tc = MPI_Wtime();
            MPI_Alltoallv(sbuf, scnt, sdsp, MPI_DOUBLE, x + nloc, gcnt, gdsp, MPI_DOUBLE, MPI_COMM_WORLD);
            comm += MPI_Wtime() - tc;
            bytes += 8.0 * nsend; /* own rank never requested from itself */
        } else {
            tc = MPI_Wtime();
            MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, x, cnt, dsp, MPI_DOUBLE, MPI_COMM_WORLD);
            comm += MPI_Wtime() - tc;
            bytes += 8.0 * nloc * (P - 1);
        }

        double base = (1 - d) / n + d * dang / n;
        double lerr = 0, nd = 0;
        #pragma omp parallel for schedule(dynamic, 512) reduction(+:lerr, nd)
        for (int64_t i = 0; i < nloc; i++) {
            double s = 0;
            for (int64_t e = g.off[i]; e < g.off[i + 1]; e++) s += x[g.adj[e]];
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

    double tmax, cmax, compmax, compsum, btot, smax;
    MPI_Reduce(&time, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm, &cmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comp, &compmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comp, &compsum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&bytes, &btot, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&setup, &smax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (out) {
        double *all = rank == 0 ? xmalloc(n * sizeof(double)) : NULL;
        MPI_Gatherv(r, (int)nloc, MPI_DOUBLE, all, cnt, dsp, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            FILE *f = fopen(out, "wb");
            fwrite(all, sizeof(double), n, f);
            fclose(f);
        }
    }
    if (rank == 0)
        printf("RESULT alg=pr variant=mpi graph=%.*s P=%d T=%d part=%s iters=%d time=%.6f time_iter=%.6f comm=%.6f bytes=%.0f imb=%.4f ghost=%d setup=%.6f\n",
               (int)strlen(base_name(path)) - 4, base_name(path), P, omp_get_max_threads(),
               mode == PART_EDGE ? "edge" : "vertex", it, tmax, tmax / it, cmax, btot, compmax / (compsum / P), ghost, smax);
    MPI_Finalize();
    return 0;
}
