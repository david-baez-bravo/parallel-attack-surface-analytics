/* bfs_omp.c - level-synchronous top-down BFS with OpenMP. Usage: bfs_omp [-k nsrc] [-o out.bin] graph.bin */
#include <unistd.h>
#include <omp.h>
#include "graph.h"

int main(int argc, char **argv) {
    int k = 8, c;
    const char *out = NULL;
    while ((c = getopt(argc, argv, "k:o:")) != -1) {
        if (c == 'k') k = atoi(optarg);
        else if (c == 'o') out = optarg;
        else die("usage: bfs_omp [-k nsrc] [-o out] graph.bin");
    }
    if (optind >= argc) die("missing graph file");
    const char *path = argv[optind];

    csr_t g;
    graph_load(path, DIR_OUT, &g);
    int64_t n = g.n;
    int T = omp_get_max_threads();
    int32_t *src = xmalloc(k * sizeof(int32_t));
    pick_sources(g.off, n, k, 12345, src);
    int32_t *level = xmalloc(n * sizeof(int32_t));
    int32_t *cur = xmalloc(n * sizeof(int32_t));
    int32_t *next = xmalloc(n * sizeof(int32_t));
    int32_t **buf = xmalloc(T * sizeof(int32_t *));   /* per-thread buffers, kept across levels */
    int64_t *cap = xmalloc(T * sizeof(int64_t));
    for (int t = 0; t < T; t++) { cap[t] = 1024; buf[t] = xmalloc(cap[t] * sizeof(int32_t)); }

    double total = 0;
    int64_t edges = 0, reached0 = 0;
    int depth0 = 0;
    for (int s = 0; s < k; s++) {
        double t0 = wall_time();
        int64_t fsize = 1, nsize = 0, reached = 1, sedges = 0;
        int depth = 0;
        #pragma omp parallel for
        for (int64_t i = 0; i < n; i++) level[i] = -1;
        level[src[s]] = 0;
        cur[0] = src[s];
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            int64_t myedges = 0;
            while (fsize > 0) {
                int64_t cnt = 0;
                #pragma omp for schedule(dynamic, 64)
                for (int64_t i = 0; i < fsize; i++) {
                    int32_t u = cur[i];
                    myedges += g.off[u + 1] - g.off[u];
                    for (int64_t e = g.off[u]; e < g.off[u + 1]; e++) {
                        int32_t v = g.adj[e];
                        if (level[v] == -1 && __sync_bool_compare_and_swap(&level[v], -1, depth + 1)) {
                            if (cnt == cap[tid]) {
                                cap[tid] *= 2;
                                buf[tid] = realloc(buf[tid], cap[tid] * sizeof(int32_t));
                            }
                            buf[tid][cnt++] = v;
                        }
                    }
                }
                int64_t pos = __atomic_fetch_add(&nsize, cnt, __ATOMIC_RELAXED);
                memcpy(next + pos, buf[tid], cnt * sizeof(int32_t));
                #pragma omp barrier
                #pragma omp single
                {
                    int32_t *tmp = cur; cur = next; next = tmp;
                    fsize = nsize;
                    nsize = 0;
                    reached += fsize;
                    if (fsize > 0) depth++;
                }
            }
            __atomic_fetch_add(&sedges, myedges, __ATOMIC_RELAXED);
        }
        total += wall_time() - t0;
        edges += sedges;
        if (s == 0) {
            reached0 = reached;
            depth0 = depth;
            if (out) {
                FILE *f = fopen(out, "wb");
                fwrite(level, sizeof(int32_t), n, f);
                fclose(f);
            }
        }
    }
    char name[256];
    snprintf(name, sizeof name, "%s", base_name(path));
    char *dot = strstr(name, ".bin");
    if (dot) *dot = 0;
    printf("RESULT alg=bfs variant=omp graph=%s P=1 T=%d part=- nsrc=%d time=%.6f teps=%.4e reached=%ld depth=%d comm=0 bytes=0 imb=1\n",
           name, T, k, total / k, edges / total, (long)reached0, depth0);
    return 0;
}
