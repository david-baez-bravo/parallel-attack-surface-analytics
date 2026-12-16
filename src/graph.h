/*
 * graph.h - binary CSR graph format shared by every program.
 *
 * File layout (little endian):
 *   int64 magic, n, m, undirected
 *   int64 out_off[n+1]   int32 out_adj[m]     (out-neighbours, rows sorted, no duplicates)
 *   int64 in_off[n+1]    int32 in_adj[m]      (in-neighbours = transpose)
 * For an undirected graph both halves are identical (each edge stored in both directions).
 *
 * Header-only, C and C++ (nvcc) compatible.
 */
#ifndef GRAPH_H
#define GRAPH_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GRAPH_MAGIC 0x31565F4850415247LL /* "GRAPH_V1" */
enum { DIR_OUT = 0, DIR_IN = 1 };
enum { PART_VERTEX = 0, PART_EDGE = 1 };

typedef struct {
    int64_t n, m;     /* whole graph */
    int64_t lo, hi;   /* rows [lo, hi) held in memory */
    int64_t *off;     /* hi-lo+1 entries, rebased so off[0] = 0 */
    int32_t *adj;     /* off[hi-lo] entries, global vertex ids */
} csr_t;

static inline void die(const char *msg) {
    fprintf(stderr, "error: %s\n", msg);
    exit(1);
}

static inline void *xmalloc(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) die("out of memory");
    return p;
}

static inline void xread(void *dst, size_t size, size_t count, FILE *f) {
    if (count && fread(dst, size, count, f) != count) die("short read on graph file");
}

static inline void xseek(FILE *f, int64_t pos) {
    if (fseeko(f, (off_t)pos, SEEK_SET) != 0) die("seek failed on graph file");
}

static inline double wall_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static inline void graph_header(const char *path, int64_t *n, int64_t *m, int64_t *undirected) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open graph file");
    int64_t h[4];
    xread(h, sizeof(int64_t), 4, f);
    fclose(f);
    if (h[0] != GRAPH_MAGIC) die("not a graph file (bad magic)");
    *n = h[1];
    *m = h[2];
    if (undirected) *undirected = h[3];
}

/* Byte position of the offsets array for one direction. */
static inline int64_t graph_off_pos(int64_t n, int64_t m, int dir) {
    int64_t pos = 4 * (int64_t)sizeof(int64_t);
    if (dir == DIR_IN) pos += (n + 1) * (int64_t)sizeof(int64_t) + m * (int64_t)sizeof(int32_t);
    return pos;
}

/* Full offsets array (n+1 entries) for one direction. */
static inline int64_t *graph_load_offsets(const char *path, int dir) {
    int64_t n, m;
    graph_header(path, &n, &m, NULL);
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open graph file");
    int64_t *off = (int64_t *)xmalloc((size_t)(n + 1) * sizeof(int64_t));
    xseek(f, graph_off_pos(n, m, dir));
    xread(off, sizeof(int64_t), (size_t)(n + 1), f);
    fclose(f);
    return off;
}

/* Load rows [lo, hi) of one direction. Each MPI rank reads only its own rows. */
static inline void graph_load_rows(const char *path, int dir, int64_t lo, int64_t hi, csr_t *g) {
    int64_t n, m;
    graph_header(path, &n, &m, NULL);
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open graph file");
    int64_t base = graph_off_pos(n, m, dir);
    int64_t rows = hi - lo;
    g->n = n;
    g->m = m;
    g->lo = lo;
    g->hi = hi;
    g->off = (int64_t *)xmalloc((size_t)(rows + 1) * sizeof(int64_t));
    xseek(f, base + lo * (int64_t)sizeof(int64_t));
    xread(g->off, sizeof(int64_t), (size_t)(rows + 1), f);
    int64_t first = g->off[0];
    int64_t count = g->off[rows] - first;
    for (int64_t i = 0; i <= rows; i++) g->off[i] -= first;
    g->adj = (int32_t *)xmalloc((size_t)count * sizeof(int32_t));
    xseek(f, base + (n + 1) * (int64_t)sizeof(int64_t) + first * (int64_t)sizeof(int32_t));
    xread(g->adj, sizeof(int32_t), (size_t)count, f);
    fclose(f);
}

static inline void graph_load(const char *path, int dir, csr_t *g) {
    int64_t n, m;
    graph_header(path, &n, &m, NULL);
    graph_load_rows(path, dir, 0, n, g);
}

static inline void graph_free(csr_t *g) {
    free(g->off);
    free(g->adj);
}

/*
 * Partition boundaries bnd[0..P]: rank r owns vertices [bnd[r], bnd[r+1]).
 * PART_VERTEX: equal vertex counts.  PART_EDGE: equal edge counts (using the given offsets).
 */
static inline void partition_bounds(const int64_t *off, int64_t n, int nparts, int mode, int64_t *bnd) {
    int64_t m = off[n];
    bnd[0] = 0;
    for (int r = 1; r < nparts; r++) {
        if (mode == PART_VERTEX) {
            bnd[r] = (int64_t)r * n / nparts;
        } else {
            int64_t target = (int64_t)((double)m * r / nparts);
            int64_t a = bnd[r - 1], b = n; /* first v with off[v] >= target */
            while (a < b) {
                int64_t mid = a + (b - a) / 2;
                if (off[mid] < target) a = mid + 1; else b = mid;
            }
            bnd[r] = a;
        }
    }
    bnd[nparts] = n;
}

static inline int owner_of(int64_t v, const int64_t *bnd, int nparts) {
    int a = 0, b = nparts - 1;
    while (a < b) {
        int mid = (a + b + 1) / 2;
        if (bnd[mid] <= v) a = mid; else b = mid - 1;
    }
    return a;
}

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* Deterministic BFS sources: vertices with at least one out-edge, chosen with a fixed seed. */
static inline void pick_sources(const int64_t *out_off, int64_t n, int k, uint64_t seed, int32_t *src) {
    uint64_t st = seed;
    for (int i = 0; i < k;) {
        int64_t v = (int64_t)(splitmix64(&st) % (uint64_t)n);
        if (out_off[v + 1] > out_off[v]) src[i++] = (int32_t)v;
    }
}

static inline const char *base_name(const char *path) {
    const char *s = strrchr(path, '/');
    return s ? s + 1 : path;
}

#endif
