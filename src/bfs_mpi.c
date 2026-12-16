/* bfs_mpi.c - 1D-partitioned level-synchronous BFS with MPI_Alltoallv.
 * Usage: mpirun -np P bfs_mpi [-k nsrc] [-o out.bin] [-p vertex|edge] [-d] graph.bin
 * -d disables the "already sent" filter (every remote neighbour is sent every time). */
#include <unistd.h>
#include <mpi.h>
#include <omp.h>
#include "graph.h"

static double comm_t = 0;   /* time inside MPI calls, this rank */
#define TIMED(call) do { double _t = MPI_Wtime(); call; comm_t += MPI_Wtime() - _t; } while (0)

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    int k = 8, c, mode = PART_VERTEX, filter = 1;
    const char *out = NULL;
    while ((c = getopt(argc, argv, "k:o:p:d")) != -1) {
        if (c == 'k') k = atoi(optarg);
        else if (c == 'o') out = optarg;
        else if (c == 'p') mode = strcmp(optarg, "edge") == 0 ? PART_EDGE : PART_VERTEX;
        else if (c == 'd') filter = 0;
        else die("usage: bfs_mpi [-k nsrc] [-o out] [-p vertex|edge] [-d] graph.bin");
    }
    if (optind >= argc) die("missing graph file");
    const char *path = argv[optind];

    int64_t *off = graph_load_offsets(path, DIR_OUT);
    int64_t n, m;
    graph_header(path, &n, &m, NULL);
    int64_t *bnd = xmalloc((P + 1) * sizeof(int64_t));
    partition_bounds(off, n, P, mode, bnd);
    int32_t *src = xmalloc(k * sizeof(int32_t));
    pick_sources(off, n, k, 12345, src);
    free(off);
    csr_t g;
    graph_load_rows(path, DIR_OUT, bnd[rank], bnd[rank + 1], &g);
    int64_t lo = g.lo, nloc = g.hi - g.lo;

    int32_t *level = xmalloc(nloc * sizeof(int32_t));
    int32_t *level0 = xmalloc(nloc * sizeof(int32_t));
    int32_t *cur = xmalloc(nloc * sizeof(int32_t));
    int32_t *next = xmalloc(nloc * sizeof(int32_t));
    int64_t nwords = n / 64 + 1;
    uint64_t *sent = xmalloc(nwords * sizeof(uint64_t));
    int32_t **sb = xmalloc(P * sizeof(int32_t *));   /* per-destination send buffers */
    int *scnt = xmalloc(P * sizeof(int)), *scap = xmalloc(P * sizeof(int));
    int *rcnt = xmalloc(P * sizeof(int)), *sdis = xmalloc(P * sizeof(int)), *rdis = xmalloc(P * sizeof(int));
    for (int r = 0; r < P; r++) { scap[r] = 1024; sb[r] = xmalloc(scap[r] * sizeof(int32_t)); }
    int64_t spack_cap = 1024, rbuf_cap = 1024;
    int32_t *spack = xmalloc(spack_cap * sizeof(int32_t)), *rbuf = xmalloc(rbuf_cap * sizeof(int32_t));

    double total = 0, bytes = 0;
    int64_t edges = 0, reached0 = 0;
    int depth0 = 0;
    for (int s = 0; s < k; s++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        for (int64_t i = 0; i < nloc; i++) level[i] = -1;
        if (filter) memset(sent, 0, nwords * sizeof(uint64_t));
        int64_t fsize = 0, gsize = 1, reached = 0;
        int depth = 0;
        if (src[s] >= lo && src[s] < lo + nloc) {
            level[src[s] - lo] = 0;
            cur[fsize++] = src[s];
            reached = 1;
        }
        while (gsize > 0) {
            int64_t nsize = 0;
            for (int r = 0; r < P; r++) scnt[r] = 0;
            for (int64_t i = 0; i < fsize; i++) {
                int64_t u = cur[i] - lo;
                edges += g.off[u + 1] - g.off[u];
                for (int64_t e = g.off[u]; e < g.off[u + 1]; e++) {
                    int32_t v = g.adj[e];
                    if (v >= lo && v < lo + nloc) {
                        if (level[v - lo] < 0) { level[v - lo] = depth + 1; next[nsize++] = v; }
                    } else {
                        if (filter) {
                            if (sent[v >> 6] >> (v & 63) & 1) continue;
                            sent[v >> 6] |= 1ULL << (v & 63);
                        }
                        int r = owner_of(v, bnd, P);
                        if (scnt[r] == scap[r]) { scap[r] *= 2; sb[r] = realloc(sb[r], scap[r] * sizeof(int32_t)); }
                        sb[r][scnt[r]++] = v;
                    }
                }
            }
            int64_t stot = 0;
            for (int r = 0; r < P; r++) { sdis[r] = stot; stot += scnt[r]; }
            if (stot > spack_cap) { spack_cap = stot; spack = realloc(spack, spack_cap * sizeof(int32_t)); }
            for (int r = 0; r < P; r++) memcpy(spack + sdis[r], sb[r], scnt[r] * sizeof(int32_t));
            TIMED(MPI_Alltoall(scnt, 1, MPI_INT, rcnt, 1, MPI_INT, MPI_COMM_WORLD));
            int64_t rtot = 0;
            for (int r = 0; r < P; r++) { rdis[r] = rtot; rtot += rcnt[r]; }
            if (rtot > rbuf_cap) { rbuf_cap = rtot; rbuf = realloc(rbuf, rbuf_cap * sizeof(int32_t)); }
            TIMED(MPI_Alltoallv(spack, scnt, sdis, MPI_INT, rbuf, rcnt, rdis, MPI_INT, MPI_COMM_WORLD));
            bytes += 4.0 * stot + 4.0 * P;
            for (int64_t i = 0; i < rtot; i++) {
                int32_t v = rbuf[i];
                if (level[v - lo] < 0) { level[v - lo] = depth + 1; next[nsize++] = v; }
            }
            TIMED(MPI_Allreduce(&nsize, &gsize, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD));
            int32_t *tmp = cur; cur = next; next = tmp;
            fsize = nsize;
            reached += nsize;
            if (gsize > 0) depth++;
        }
        int64_t greached;
        TIMED(MPI_Allreduce(&reached, &greached, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD));
        total += MPI_Wtime() - t0;
        if (s == 0) {
            reached0 = greached;
            depth0 = depth;
            memcpy(level0, level, nloc * sizeof(int32_t));
        }
    }

    /* reductions for the RESULT line */
    double comp = total - comm_t, tmax, cmax, compmax, compsum, bsum;
    int64_t gedges;
    MPI_Reduce(&total, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm_t, &cmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comp, &compmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comp, &compsum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&bytes, &bsum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&edges, &gedges, 1, MPI_INT64_T, MPI_SUM, 0, MPI_COMM_WORLD);

    if (out) {
        int *cnts = xmalloc(P * sizeof(int)), *dis = xmalloc(P * sizeof(int));
        for (int r = 0; r < P; r++) { cnts[r] = bnd[r + 1] - bnd[r]; dis[r] = bnd[r]; }
        int32_t *all = rank == 0 ? xmalloc(n * sizeof(int32_t)) : NULL;
        MPI_Gatherv(level0, nloc, MPI_INT, all, cnts, dis, MPI_INT, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            FILE *f = fopen(out, "wb");
            fwrite(all, sizeof(int32_t), n, f);
            fclose(f);
        }
    }
    if (rank == 0) {
        char name[256];
        snprintf(name, sizeof name, "%s", base_name(path));
        char *dot = strstr(name, ".bin");
        if (dot) *dot = 0;
        printf("RESULT alg=bfs variant=mpi graph=%s P=%d T=%d part=%s nsrc=%d time=%.6f teps=%.4e reached=%ld depth=%d comm=%.6f bytes=%.0f imb=%.4f filter=%d\n",
               name, P, omp_get_max_threads(), mode == PART_EDGE ? "edge" : "vertex", k, tmax / k, gedges / tmax,
               (long)reached0, depth0, cmax / k, bsum / k, compmax / (compsum / P), filter);
    }
    MPI_Finalize();
    return 0;
}
