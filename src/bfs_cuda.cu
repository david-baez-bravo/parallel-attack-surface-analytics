// bfs_cuda.cu - level-synchronous BFS on the GPU with a frontier queue.
// Usage: bfs_cuda [-k nsrc] [-o levels.bin] [-b threads_per_block] [-m thread|warp] graph.bin
#include <cuda_runtime.h>
#include <unistd.h>
#include "graph.h"

#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); exit(1); } } while (0)

// One thread per frontier vertex.
__global__ void bfs_thread(const int64_t *off, const int32_t *adj, int *level,
                           const int *q, int qn, int *nq, int *nqn, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= qn) return;
    int u = q[i];
    for (int64_t e = off[u]; e < off[u + 1]; e++) {
        int v = adj[e];
        if (level[v] == -1 && atomicCAS(&level[v], -1, depth + 1) == -1)
            nq[atomicAdd(nqn, 1)] = v;
    }
}

// One warp per frontier vertex, lanes stride over the neighbours.
__global__ void bfs_warp(const int64_t *off, const int32_t *adj, int *level,
                         const int *q, int qn, int *nq, int *nqn, int depth) {
    int64_t gt = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int w = (int)(gt / 32), lane = threadIdx.x & 31;
    if (w >= qn) return;
    int u = q[w];
    for (int64_t e = off[u] + lane; e < off[u + 1]; e += 32) {
        int v = adj[e];
        if (level[v] == -1 && atomicCAS(&level[v], -1, depth + 1) == -1)
            nq[atomicAdd(nqn, 1)] = v;
    }
}

int main(int argc, char **argv) {
    int k = 8, bs = 256, warp = 0, c;
    const char *outf = NULL;
    while ((c = getopt(argc, argv, "k:o:b:m:")) != -1) {
        if (c == 'k') k = atoi(optarg);
        else if (c == 'o') outf = optarg;
        else if (c == 'b') bs = atoi(optarg);
        else if (c == 'm') warp = strcmp(optarg, "warp") == 0;
        else die("usage: bfs_cuda [-k nsrc] [-o file] [-b block] [-m thread|warp] graph.bin");
    }
    if (optind >= argc) die("missing graph file");
    const char *path = argv[optind];

    csr_t g;
    graph_load(path, DIR_OUT, &g);
    int n = (int)g.n;
    int64_t m = g.m;
    int32_t *src = (int32_t *)xmalloc(k * sizeof(int32_t));
    pick_sources(g.off, n, k, 12345, src);

    int64_t *d_off;
    int32_t *d_adj;
    int *d_level, *d_q, *d_nq, *d_nqn;
    CUDA(cudaMalloc(&d_off, (n + 1) * sizeof(int64_t)));
    CUDA(cudaMalloc(&d_adj, (m ? m : 1) * sizeof(int32_t)));
    CUDA(cudaMalloc(&d_level, n * sizeof(int)));
    CUDA(cudaMalloc(&d_q, n * sizeof(int)));
    CUDA(cudaMalloc(&d_nq, n * sizeof(int)));
    CUDA(cudaMalloc(&d_nqn, sizeof(int)));

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    float ms;
    cudaEventRecord(t0);
    CUDA(cudaMemcpy(d_off, g.off, (n + 1) * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(d_adj, g.adj, m * sizeof(int32_t), cudaMemcpyHostToDevice));
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    cudaEventElapsedTime(&ms, t0, t1);
    double h2d = ms * 1e-3;

    int *level = (int *)xmalloc(n * sizeof(int));
    double total = 0, edges = 0;
    int64_t reached0 = 0;
    int depth0 = 0;
    int zero = 0;
    for (int s = 0; s < k; s++) {
        cudaEventRecord(t0);
        CUDA(cudaMemset(d_level, 0xff, n * sizeof(int)));  // all -1
        CUDA(cudaMemcpy(d_level + src[s], &zero, sizeof(int), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(d_q, &src[s], sizeof(int), cudaMemcpyHostToDevice));
        int qn = 1, depth = 0;
        int *q = d_q, *nq = d_nq;
        while (qn > 0) {
            CUDA(cudaMemset(d_nqn, 0, sizeof(int)));
            if (warp) {
                int64_t threads = (int64_t)qn * 32;
                bfs_warp<<<(int)((threads + bs - 1) / bs), bs>>>(d_off, d_adj, d_level, q, qn, nq, d_nqn, depth);
            } else {
                bfs_thread<<<(qn + bs - 1) / bs, bs>>>(d_off, d_adj, d_level, q, qn, nq, d_nqn, depth);
            }
            CUDA(cudaMemcpy(&qn, d_nqn, sizeof(int), cudaMemcpyDeviceToHost));
            int *tmp = q; q = nq; nq = tmp;
            depth++;
        }
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        CUDA(cudaGetLastError());
        cudaEventElapsedTime(&ms, t0, t1);
        total += ms * 1e-3;

        CUDA(cudaMemcpy(level, d_level, n * sizeof(int), cudaMemcpyDeviceToHost));
        int64_t reached = 0;
        int maxl = 0;
        for (int v = 0; v < n; v++) {
            if (level[v] < 0) continue;
            reached++;
            edges += (double)(g.off[v + 1] - g.off[v]);
            if (level[v] > maxl) maxl = level[v];
        }
        if (s == 0) {
            reached0 = reached;
            depth0 = maxl;
            if (outf) {
                FILE *f = fopen(outf, "wb");
                if (!f) die("cannot open output file");
                fwrite(level, sizeof(int32_t), n, f);
                fclose(f);
            }
        }
    }

    char gname[256];
    snprintf(gname, sizeof gname, "%s", base_name(path));
    char *dot = strstr(gname, ".bin");
    if (dot) *dot = 0;
    printf("RESULT alg=bfs variant=cuda graph=%s P=1 T=%d part=- nsrc=%d time=%.6e teps=%.6e "
           "reached=%lld depth=%d comm=0 bytes=0 imb=1 h2d=%.6e block=%d map=%s\n",
           gname, bs, k, total / k, edges / total, (long long)reached0, depth0, h2d, bs,
           warp ? "warp" : "thread");

    cudaFree(d_off); cudaFree(d_adj); cudaFree(d_level); cudaFree(d_q); cudaFree(d_nq); cudaFree(d_nqn);
    free(level); free(src); graph_free(&g);
    return 0;
}
