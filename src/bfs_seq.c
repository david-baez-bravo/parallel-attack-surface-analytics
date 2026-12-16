/* bfs_seq.c - sequential queue BFS over OUT edges. Usage: bfs_seq [-k nsrc] [-o out.bin] graph.bin */
#include <unistd.h>
#include "graph.h"

int main(int argc, char **argv) {
    int k = 8, c;
    const char *out = NULL;
    while ((c = getopt(argc, argv, "k:o:")) != -1) {
        if (c == 'k') k = atoi(optarg);
        else if (c == 'o') out = optarg;
        else die("usage: bfs_seq [-k nsrc] [-o out] graph.bin");
    }
    if (optind >= argc) die("missing graph file");
    const char *path = argv[optind];

    csr_t g;
    graph_load(path, DIR_OUT, &g);
    int64_t n = g.n;
    int32_t *src = xmalloc(k * sizeof(int32_t));
    pick_sources(g.off, n, k, 12345, src);
    int32_t *level = xmalloc(n * sizeof(int32_t));
    int32_t *queue = xmalloc(n * sizeof(int32_t));

    double total = 0;
    int64_t edges = 0, reached0 = 0;
    int depth0 = 0;
    for (int s = 0; s < k; s++) {
        double t0 = wall_time();
        memset(level, -1, n * sizeof(int32_t));
        int64_t head = 0, tail = 0;
        level[src[s]] = 0;
        queue[tail++] = src[s];
        while (head < tail) {
            int32_t u = queue[head++];
            edges += g.off[u + 1] - g.off[u];
            for (int64_t e = g.off[u]; e < g.off[u + 1]; e++) {
                int32_t v = g.adj[e];
                if (level[v] < 0) {
                    level[v] = level[u] + 1;
                    queue[tail++] = v;
                }
            }
        }
        total += wall_time() - t0;
        if (s == 0) {
            reached0 = tail;
            depth0 = level[queue[tail - 1]];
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
    printf("RESULT alg=bfs variant=seq graph=%s P=1 T=1 part=- nsrc=%d time=%.6f teps=%.4e reached=%ld depth=%d comm=0 bytes=0 imb=1\n",
           name, k, total / k, edges / total, (long)reached0, depth0);
    return 0;
}
