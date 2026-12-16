// pr_cuda.cu - pull-based PageRank on the GPU.
// Usage: pr_cuda [-o ranks.bin] [-b threads_per_block] [-m thread|warp] graph.bin
#include <cuda_runtime.h>
#include <unistd.h>
#include "graph.h"

#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); exit(1); } } while (0)

#define D 0.85
#define TOL 1e-9
#define MAXIT 200

__device__ double warp_sum(double x) {
    for (int o = 16; o > 0; o >>= 1) x += __shfl_down_sync(0xffffffff, x, o);
    return x;
}

// The reductions end in one atomicAdd per block on the same double, which is slow (~50 ns each,
// serialised), so the kernels use grid-stride loops over a grid of just enough blocks to fill the GPU.

// Sum x over the block and add it to *out (blockDim must be a multiple of 32).
__device__ void block_add(double x, double *out) {
    __shared__ double part[32];
    int lane = threadIdx.x & 31, w = threadIdx.x / 32;
    x = warp_sum(x);
    if (lane == 0) part[w] = x;
    __syncthreads();
    if (w == 0) {
        x = lane < blockDim.x / 32 ? part[lane] : 0.0;
        x = warp_sum(x);
        if (lane == 0) atomicAdd(out, x);
    }
}

__global__ void fill(double *r, int n, double val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = val;
}

// contrib[u] = r[u]/outdeg[u]; sums[0] += r[u] for dangling u.
__global__ void contrib_kernel(const int64_t *out_off, const double *r, double *contrib, int n, double *sums) {
    double dang = 0.0;
    for (int u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += gridDim.x * blockDim.x) {
        int64_t deg = out_off[u + 1] - out_off[u];
        contrib[u] = deg ? r[u] / deg : 0.0;
        if (!deg) dang += r[u];
    }
    block_add(dang, &sums[0]);
}

// Thread per vertex: r_new[v] = (1-d)/n + d*(sum contrib over in-edges + dangling/n); sums[1] += |r_new-r|.
__global__ void pull_thread(const int64_t *in_off, const int32_t *in_adj, const double *contrib,
                            const double *r, double *rn, int n, double *sums) {
    double err = 0.0, c1 = (1.0 - D) / n, dn = sums[0] / n;  // FP64 division is slow on GeForce: hoist
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < n; v += gridDim.x * blockDim.x) {
        double s = 0.0;
        for (int64_t e = in_off[v]; e < in_off[v + 1]; e++) s += contrib[in_adj[e]];
        double x = c1 + D * (s + dn);
        rn[v] = x;
        err += fabs(x - r[v]);
    }
    block_add(err, &sums[1]);
}

// Warp per vertex, lanes stride over in-edges, shuffle reduction.
__global__ void pull_warp(const int64_t *in_off, const int32_t *in_adj, const double *contrib,
                          const double *r, double *rn, int n, double *sums) {
    int lane = threadIdx.x & 31, nw = gridDim.x * blockDim.x / 32;
    double err = 0.0, c1 = (1.0 - D) / n, dn = sums[0] / n;  // FP64 division is slow on GeForce: hoist
    for (int v = (blockIdx.x * blockDim.x + threadIdx.x) / 32; v < n; v += nw) {  // whole warp together
        double s = 0.0;
        for (int64_t e = in_off[v] + lane; e < in_off[v + 1]; e += 32) s += contrib[in_adj[e]];
        s = warp_sum(s);
        if (lane == 0) {
            double x = c1 + D * (s + dn);
            rn[v] = x;
            err += fabs(x - r[v]);
        }
    }
    block_add(err, &sums[1]);
}

int main(int argc, char **argv) {
    int bs = 256, warp = 0, c;
    const char *outf = NULL;
    while ((c = getopt(argc, argv, "k:o:b:m:")) != -1) {
        if (c == 'o') outf = optarg;
        else if (c == 'b') bs = atoi(optarg);
        else if (c == 'm') warp = strcmp(optarg, "warp") == 0;
        else if (c != 'k') die("usage: pr_cuda [-o file] [-b block] [-m thread|warp] graph.bin");
    }
    if (optind >= argc) die("missing graph file");
    const char *path = argv[optind];

    csr_t g;
    graph_load(path, DIR_IN, &g);
    int64_t *out_off = graph_load_offsets(path, DIR_OUT);
    int n = (int)g.n;
    int64_t m = g.m;

    int64_t *d_in_off, *d_out_off;
    int32_t *d_in_adj;
    double *d_r, *d_rn, *d_contrib, *d_sums;
    CUDA(cudaMalloc(&d_in_off, (n + 1) * sizeof(int64_t)));
    CUDA(cudaMalloc(&d_out_off, (n + 1) * sizeof(int64_t)));
    CUDA(cudaMalloc(&d_in_adj, (m ? m : 1) * sizeof(int32_t)));
    CUDA(cudaMalloc(&d_r, n * sizeof(double)));
    CUDA(cudaMalloc(&d_rn, n * sizeof(double)));
    CUDA(cudaMalloc(&d_contrib, n * sizeof(double)));
    CUDA(cudaMalloc(&d_sums, 2 * sizeof(double)));  // [0] dangling, [1] err

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    float ms;
    cudaEventRecord(t0);
    CUDA(cudaMemcpy(d_in_off, g.off, (n + 1) * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(d_in_adj, g.adj, m * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(d_out_off, out_off, (n + 1) * sizeof(int64_t), cudaMemcpyHostToDevice));
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    cudaEventElapsedTime(&ms, t0, t1);
    double h2d = ms * 1e-3;

    int nsm, per_sm;
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, pull_warp, bs, 0);
    int full = nsm * per_sm;
    int nb = (n + bs - 1) / bs;
    int nbw = (int)(((int64_t)n * 32 + bs - 1) / bs);
    if (nbw > full) nbw = full;
    int nb_fill = nb;
    if (nb > full) nb = full;
    int iters = 0;
    double sums[2];
    cudaEventRecord(t0);
    fill<<<nb_fill, bs>>>(d_r, n, 1.0 / n);
    while (iters < MAXIT) {
        CUDA(cudaMemset(d_sums, 0, 2 * sizeof(double)));
        contrib_kernel<<<nb, bs>>>(d_out_off, d_r, d_contrib, n, d_sums);
        if (warp) pull_warp<<<nbw, bs>>>(d_in_off, d_in_adj, d_contrib, d_r, d_rn, n, d_sums);
        else pull_thread<<<nb, bs>>>(d_in_off, d_in_adj, d_contrib, d_r, d_rn, n, d_sums);
        CUDA(cudaMemcpy(sums, d_sums, 2 * sizeof(double), cudaMemcpyDeviceToHost));
        double *tmp = d_r; d_r = d_rn; d_rn = tmp;
        iters++;
        if (sums[1] < TOL) break;
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    CUDA(cudaGetLastError());
    cudaEventElapsedTime(&ms, t0, t1);
    double total = ms * 1e-3;

    if (outf) {
        double *r = (double *)xmalloc(n * sizeof(double));
        CUDA(cudaMemcpy(r, d_r, n * sizeof(double), cudaMemcpyDeviceToHost));
        FILE *f = fopen(outf, "wb");
        if (!f) die("cannot open output file");
        fwrite(r, sizeof(double), n, f);
        fclose(f);
        free(r);
    }

    char gname[256];
    snprintf(gname, sizeof gname, "%s", base_name(path));
    char *dot = strstr(gname, ".bin");
    if (dot) *dot = 0;
    printf("RESULT alg=pr variant=cuda graph=%s P=1 T=%d part=- iters=%d time=%.6e time_iter=%.6e "
           "comm=0 bytes=0 imb=1 h2d=%.6e block=%d map=%s\n",
           gname, bs, iters, total, total / iters, h2d, bs, warp ? "warp" : "thread");

    cudaFree(d_in_off); cudaFree(d_out_off); cudaFree(d_in_adj);
    cudaFree(d_r); cudaFree(d_rn); cudaFree(d_contrib); cudaFree(d_sums);
    free(out_off); graph_free(&g);
    return 0;
}
