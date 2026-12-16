/*
 * snap_to_csr: SNAP edge list on stdin -> binary CSR (see src/graph.h).
 *   zcat as-skitter.txt.gz | ./snap_to_csr out.bin [-u] [-r seed]
 *   -u        undirected: store every edge in both directions
 *   -r seed   randomly relabel vertices (used for the random-partition experiment)
 * Vertex ids are compacted to 0..n-1, self loops and duplicate edges are removed.
 */
#include "../src/graph.h"

static int cmp_i32(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc < 2) die("usage: snap_to_csr out.bin [-u] [-r seed]");
    int undirected = 0;
    long long seed = -1;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-u")) undirected = 1;
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) seed = atoll(argv[++i]);
    }

    /* read edges */
    size_t cap = 1 << 20, ne = 0;
    int32_t *eu = (int32_t *)xmalloc(cap * 4), *ev = (int32_t *)xmalloc(cap * 4);
    int64_t maxid = -1;
    char line[256];
    while (fgets(line, sizeof line, stdin)) {
        if (line[0] == '#' || line[0] == '%') continue;
        char *p = line, *q;
        long long a = strtoll(p, &q, 10);
        if (q == p) continue;
        long long b = strtoll(q, &p, 10);
        if (p == q) continue;
        if (ne == cap) {
            cap *= 2;
            eu = (int32_t *)realloc(eu, cap * 4);
            ev = (int32_t *)realloc(ev, cap * 4);
        }
        eu[ne] = (int32_t)a;
        ev[ne] = (int32_t)b;
        ne++;
        if (a > maxid) maxid = a;
        if (b > maxid) maxid = b;
    }

    /* compact ids (and optionally permute them) */
    int32_t *map = (int32_t *)xmalloc((size_t)(maxid + 1) * 4);
    for (int64_t i = 0; i <= maxid; i++) map[i] = -1;
    for (size_t e = 0; e < ne; e++) map[eu[e]] = map[ev[e]] = 0;
    int64_t n = 0;
    for (int64_t i = 0; i <= maxid; i++)
        if (map[i] == 0) map[i] = (int32_t)n++;
    if (seed >= 0) {
        int32_t *perm = (int32_t *)xmalloc((size_t)n * 4);
        for (int64_t i = 0; i < n; i++) perm[i] = (int32_t)i;
        uint64_t st = (uint64_t)seed;
        for (int64_t i = n - 1; i > 0; i--) {
            int64_t j = (int64_t)(splitmix64(&st) % (uint64_t)(i + 1));
            int32_t t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        }
        for (int64_t i = 0; i <= maxid; i++)
            if (map[i] >= 0) map[i] = perm[map[i]];
        free(perm);
    }
    for (size_t e = 0; e < ne; e++) { eu[e] = map[eu[e]]; ev[e] = map[ev[e]]; }
    free(map);

    /* out-CSR: count, fill, sort rows, dedup */
    int64_t *off = (int64_t *)calloc((size_t)n + 1, 8);
    for (size_t e = 0; e < ne; e++) {
        if (eu[e] == ev[e]) continue;
        off[eu[e] + 1]++;
        if (undirected) off[ev[e] + 1]++;
    }
    for (int64_t v = 0; v < n; v++) off[v + 1] += off[v];
    int32_t *adj = (int32_t *)xmalloc((size_t)off[n] * 4);
    int64_t *pos = (int64_t *)xmalloc((size_t)n * 8);
    memcpy(pos, off, (size_t)n * 8);
    for (size_t e = 0; e < ne; e++) {
        if (eu[e] == ev[e]) continue;
        adj[pos[eu[e]]++] = ev[e];
        if (undirected) adj[pos[ev[e]]++] = eu[e];
    }
    free(eu); free(ev);
    int64_t w = 0;
    for (int64_t v = 0; v < n; v++) {
        int64_t a = off[v], b = off[v + 1];
        qsort(adj + a, (size_t)(b - a), 4, cmp_i32);
        off[v] = w;
        for (int64_t i = a; i < b; i++)
            if (i == a || adj[i] != adj[i - 1]) adj[w++] = adj[i];
    }
    off[n] = w;
    int64_t m = w;

    /* in-CSR = transpose (rows come out sorted because sources are visited in order) */
    int64_t *ioff = (int64_t *)calloc((size_t)n + 1, 8);
    for (int64_t e = 0; e < m; e++) ioff[adj[e] + 1]++;
    for (int64_t v = 0; v < n; v++) ioff[v + 1] += ioff[v];
    int32_t *iadj = (int32_t *)xmalloc((size_t)m * 4);
    memcpy(pos, ioff, (size_t)n * 8);
    for (int64_t u = 0; u < n; u++)
        for (int64_t e = off[u]; e < off[u + 1]; e++) iadj[pos[adj[e]]++] = (int32_t)u;

    FILE *f = fopen(argv[1], "wb");
    if (!f) die("cannot write output");
    int64_t h[4] = {GRAPH_MAGIC, n, m, undirected};
    fwrite(h, 8, 4, f);
    fwrite(off, 8, (size_t)n + 1, f);
    fwrite(adj, 4, (size_t)m, f);
    fwrite(ioff, 8, (size_t)n + 1, f);
    fwrite(iadj, 4, (size_t)m, f);
    fclose(f);
    fprintf(stderr, "%s: n=%lld m=%lld undirected=%d\n", argv[1], (long long)n, (long long)m, undirected);
    return 0;
}
