/* pr_omp.c - OpenMP pull PageRank over IN edges. Usage: pr_omp [-o out.bin] graph.bin */
#include <math.h>
#include <omp.h>
#include <unistd.h>
#include "graph.h"

int main(int argc, char **argv) {
    const char *out = NULL;
    int c;
    while ((c = getopt(argc, argv, "o:")) != -1)
        if (c == 'o') out = optarg;
    if (optind >= argc) die("usage: pr_omp [-o out] graph.bin");
    const char *path = argv[optind];

    csr_t g;
    graph_load(path, DIR_IN, &g);
    int64_t *oo = graph_load_offsets(path, DIR_OUT);
    int64_t n = g.n;
    double d = 0.85;
    double *r = xmalloc(n * sizeof(double)), *rn = xmalloc(n * sizeof(double));
    double *contrib = xmalloc(n * sizeof(double));
    #pragma omp parallel for
    for (int64_t v = 0; v < n; v++) { r[v] = 1.0 / n; rn[v] = 0; contrib[v] = 0; }

    double t0 = wall_time();
    int it = 0;
    double err = 1;
    while (it < 200 && err >= 1e-9) {
        double dang = 0;
        #pragma omp parallel for reduction(+:dang)
        for (int64_t u = 0; u < n; u++) {
            int64_t od = oo[u + 1] - oo[u];
            if (od) contrib[u] = r[u] / od;
            else { contrib[u] = 0; dang += r[u]; }
        }
        double base = (1 - d) / n + d * dang / n;
        err = 0;
        #pragma omp parallel for schedule(dynamic, 512) reduction(+:err)
        for (int64_t v = 0; v < n; v++) {
            double s = 0;
            for (int64_t e = g.off[v]; e < g.off[v + 1]; e++) s += contrib[g.adj[e]];
            rn[v] = base + d * s;
            err += fabs(rn[v] - r[v]);
        }
        double *t = r; r = rn; rn = t;
        it++;
    }
    double time = wall_time() - t0;

    if (out) {
        FILE *f = fopen(out, "wb");
        fwrite(r, sizeof(double), n, f);
        fclose(f);
    }
    printf("RESULT alg=pr variant=omp graph=%.*s P=1 T=%d part=- iters=%d time=%.6f time_iter=%.6f comm=0 bytes=0 imb=1\n",
           (int)strlen(base_name(path)) - 4, base_name(path), omp_get_max_threads(), it, time, time / it);
    return 0;
}
