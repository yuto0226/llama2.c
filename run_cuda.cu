// FP32 CUDA backend. The C driver owns the model, tokenizer and sampler.
// The default stream orders the projections, selection and host transfers.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "run_cuda.h"

#ifdef USE_CUBLAS
#include <cublas_v2.h>

struct GpuBlas {
    cublasHandle_t handle;
};

static void check_blas(cublasStatus_t rc, const char *op, int line) {
    if (rc == CUBLAS_STATUS_SUCCESS) return;
    fprintf(stderr, "cuBLAS error at run_cuda.cu:%d (%s): status %d\n", line, op, (int)rc);
    exit(EXIT_FAILURE);
}
#define BLAS(call) check_blas((call), #call, __LINE__)

GpuBlas *gpu_blas_create(void) {
    GpuBlas *blas = new GpuBlas;
    BLAS(cublasCreate(&blas->handle));
    BLAS(cublasSetMathMode(blas->handle, CUBLAS_PEDANTIC_MATH));
    return blas;
}

void gpu_blas_free(GpuBlas *blas) {
    BLAS(cublasDestroy(blas->handle));
    delete blas;
}

void gpu_blas_matmul(GpuBlas *blas, float *out, const float *x, const float *weights,
                     int n, int rows, int batch) {
    // Row-major X [batch,n] and W [rows,n] already store column-major
    // X^T and W^T. Compute Y^T = W X^T directly in the output buffer.
    const float alpha = 1.0f, beta = 0.0f;
    BLAS(cublasGemmEx(blas->handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, batch, n,
                      &alpha, weights, CUDA_R_32F, n, x, CUDA_R_32F, n,
                      &beta, out, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F_PEDANTIC,
                      CUBLAS_GEMM_DEFAULT));
}
#endif

static void check(cudaError_t rc, const char *op, int line) {
    if (rc == cudaSuccess) return;
    fprintf(stderr, "CUDA error at run_cuda.cu:%d (%s): %s\n", line, op, cudaGetErrorString(rc));
    exit(EXIT_FAILURE);
}
#define CUDA(call) check((call), #call, __LINE__)

void *gpu_alloc(size_t count, size_t element_size) {
    if (!element_size || count > SIZE_MAX / element_size) {
        fprintf(stderr, "GPU buffer too large\n");
        exit(EXIT_FAILURE);
    }
    void *ptr;
    CUDA(cudaMalloc(&ptr, count * element_size));
    return ptr;
}

void gpu_free(void *ptr) {
    CUDA(cudaFree(ptr));
}

void gpu_upload(void *device, const void *host, size_t bytes) {
    CUDA(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice));
}

void gpu_download(void *host, const void *device, size_t bytes) {
    CUDA(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost));
}

namespace {
constexpr int threads = 128;
constexpr int lanes = 32;
constexpr int warps = threads / lanes;

int blocks(int n, int width = threads) {
    return 1 + (n - 1) / width;
}

__device__ float warp_sum(float x) {
    for (int step = lanes / 2; step > 0; step /= 2)
        x += __shfl_down_sync(0xffffffffu, x, step);
    return x;
}

// All threads must enter this reduction, including lanes beyond the last element.
template<bool maximum>
__device__ float reduce(float x) {
    __shared__ float partial[threads];
    int t = threadIdx.x;
    partial[t] = x;
    __syncthreads();
    for (int step = threads / 2; step > 0; step /= 2) {
        if (t < step) {
            float a = partial[t], b = partial[t + step];
            partial[t] = maximum ? fmaxf(a, b) : a + b;
        }
        __syncthreads();
    }
    return partial[0];
}

// Reduce scores and IDs together so a tie across warps still picks the
// first token, as in sample_argmax's left-to-right scan.
struct Candidate {
    float score;
    int id;
};

__device__ Candidate warp_best(Candidate best) {
    for (int step = lanes / 2; step > 0; step /= 2) {
        float score = __shfl_down_sync(0xffffffffu, best.score, step);
        int id = __shfl_down_sync(0xffffffffu, best.id, step);
        if (score > best.score || (score == best.score && id < best.id))
            best = {score, id};
    }
    return best;
}

constexpr int argmax_threads = 256;

__global__ void argmax(int *ids, const float *logits, int vocab) {
    __shared__ Candidate partial[argmax_threads / lanes];
    const float *row = logits + (size_t)blockIdx.x * vocab;
    int t = threadIdx.x;
    // ID zero also wins when every score is negative infinity
    Candidate best = {-CUDART_INF_F, 0};
    for (size_t i = t; i < (size_t)vocab; i += argmax_threads) {
        float score = row[i];
        if (score > best.score) best = {score, (int)i};
    }
    best = warp_best(best);
    if (t % lanes == 0) partial[t / lanes] = best;
    __syncthreads();

    if (t < lanes) {
        best = t < argmax_threads / lanes ? partial[t] : Candidate{-CUDART_INF_F, 0};
        best = warp_best(best);
        // The CPU initializes its running maximum from row[0]. A leading
        // NaN prevents any replacement, while later NaNs are ignored.
        if (t == 0) ids[blockIdx.x] = isnan(row[0]) ? 0 : best.id;
    }
}

__global__ void embed(float *x, const float *table, const int *ids, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) x[(size_t)blockIdx.y * dim + i] = table[(size_t)ids[blockIdx.y] * dim + i];
}

__global__ void rmsnorm(float *out, const float *x, const float *weight, int dim) {
    size_t base = (size_t)blockIdx.x * dim;
    float sum = 0.0f;
    for (int j = threadIdx.x; j < dim; j += threads) {
        float v = x[base + j];
        sum += v * v;
    }
    float scale = rsqrtf(reduce<false>(sum) / dim + 1e-5f);
    for (int j = threadIdx.x; j < dim; j += threads)
        out[base + j] = weight[j] * (x[base + j] * scale);
}

struct Projection {
    float *out;
    const float *w;
    int rows;
};

struct QKV {
    Projection q, k, v;
};

__device__ Projection select_projection(Projection p, int &row) {
    return p;
}

// Treat Q, K and V as consecutive row ranges without packing the weights.
// Each range has its own output stride, including for grouped KV heads.
__device__ Projection select_projection(QKV p, int &row) {
    if (row < p.q.rows) return p.q;
    row -= p.q.rows;
    if (row < p.k.rows) return p.k;
    row -= p.k.rows;
    return p.v;
}

// One warp per output for a single sequence or an incomplete tile.
template<typename Op>
__global__ void matvec(Op op, const float *x, int n) {
    int row = blockIdx.x * warps + threadIdx.x / lanes;
    auto [out, w, rows] = select_projection(op, row);
    if (row >= rows) return;
    int lane = threadIdx.x % lanes;
    const float *a = x + (size_t)blockIdx.y * n;
    const float *b = w + (size_t)row * n;
    float sum = 0.0f;
    for (int j = lane; j < n; j += lanes) sum += a[j] * b[j];
    sum = warp_sum(sum);
    if (lane == 0) out[(size_t)blockIdx.y * rows + row] = sum;
}

constexpr int tile_rows = 2;

// Load both rows once per block. Each warp keeps the same operation
// order as matvec for every dot product in the tile.
template<int seq_per_warp>
__device__ void tile_dots(float (&sums)[seq_per_warp][tile_rows], const float *x,
                          int n, int first, const float *w0, const float *w1) {
    static_assert(tile_rows == 2);
    __shared__ float tile[tile_rows][threads];
    int t = threadIdx.x, lane = t % lanes;
    for (int k = 0; k < n; k += threads) {
        tile[0][t] = w0[k + t];
        tile[1][t] = w1[k + t];
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < threads; j += lanes) {
            #pragma unroll
            for (int s = 0; s < seq_per_warp; s++) {
                float v = x[(size_t)(first + s) * n + k + j + lane];
                #pragma unroll
                for (int r = 0; r < tile_rows; r++)
                    sums[s][r] += v * tile[r][j + lane];
            }
        }
        __syncthreads(); // all warps must finish reading before the next load
    }
}

template<int seq_per_warp, typename Op>
__global__ void matmul_tiled(Op op, const float *x, int n) {
    int t = threadIdx.x, lane = t % lanes;
    int row = blockIdx.x * tile_rows;
    auto [out, w, rows] = select_projection(op, row);
    int first = (blockIdx.y * warps + t / lanes) * seq_per_warp;
    float sums[seq_per_warp][tile_rows] = {};
    const float *w0 = w + (size_t)row * n;
    tile_dots(sums, x, n, first, w0, w0 + n);
    #pragma unroll
    for (int s = 0; s < seq_per_warp; s++) {
        #pragma unroll
        for (int r = 0; r < tile_rows; r++) {
            float sum = warp_sum(sums[s][r]);
            if (lane == 0) out[(size_t)(first + s) * rows + row + r] = sum;
        }
    }
}

__device__ float activate(float gate, float up) {
    return (gate / (1.0f + expf(-gate))) * up;
}

// A warp computes matching gate and up rows from the same input.
// The two reductions meet in lane zero for the SwiGLU operation.
__global__ void ffn_matvec(float *out, const float *x, const float *gate, const float *up,
                           int n, int hidden) {
    int row = blockIdx.x * warps + threadIdx.x / lanes;
    if (row >= hidden) return;
    int lane = threadIdx.x % lanes;
    const float *a = x + (size_t)blockIdx.y * n;
    size_t base = (size_t)row * n;
    float g = 0.0f, u = 0.0f;
    for (int j = lane; j < n; j += lanes) {
        float v = a[j];
        g += v * gate[base + j];
        u += v * up[base + j];
    }
    g = warp_sum(g);
    u = warp_sum(u);
    if (lane == 0) out[(size_t)blockIdx.y * hidden + row] = activate(g, u);
}

// Here the two weight rows in the tile belong to different matrices.
template<int seq_per_warp>
__global__ void ffn_tiled(float *out, const float *x, const float *gate, const float *up,
                          int n, int hidden) {
    int row = blockIdx.x;
    int first = (blockIdx.y * warps + threadIdx.x / lanes) * seq_per_warp;
    size_t base = (size_t)row * n;
    float sums[seq_per_warp][tile_rows] = {};
    tile_dots(sums, x, n, first, gate + base, up + base);

    #pragma unroll
    for (int s = 0; s < seq_per_warp; s++) {
        float g = warp_sum(sums[s][0]);
        float u = warp_sum(sums[s][1]);
        if (threadIdx.x % lanes == 0)
            out[(size_t)(first + s) * hidden + row] = activate(g, u);
    }
}

template<int seq_per_warp, typename Op>
void launch_tiled(Op op, const float *x, int n, int rows, int batch) {
    dim3 grid(rows / tile_rows, batch / (warps * seq_per_warp));
    matmul_tiled<seq_per_warp><<<grid, threads>>>(op, x, n);
}

// Zero selects the warp-per-output path for partial input or batch tiles.
int sequences_per_warp(int n, int batch) {
    if (n % threads != 0 || batch % warps != 0) return 0;
    if (batch >= 32 && batch % (4 * warps) == 0) return 4;
    return batch % (2 * warps) == 0 ? 2 : 1;
}

template<typename Op>
void project(Op op, const float *x, int n, int rows, int batch, bool aligned) {
    // Only use tiles that lie entirely inside one projection.
    int size = aligned ? sequences_per_warp(n, batch) : 0;
    if (size == 0) {
        matvec<<<dim3(blocks(rows, warps), batch), threads>>>(op, x, n);
    } else if (size == 4) {
        launch_tiled<4>(op, x, n, rows, batch);
    } else if (size == 2) {
        launch_tiled<2>(op, x, n, rows, batch);
    } else {
        launch_tiled<1>(op, x, n, rows, batch);
    }
    CUDA(cudaGetLastError());
}

__global__ void rope_cache(float *q, const float *k, const float *v, float *keys, float *values,
                           int dim, int kv_dim, int hs, int seq, size_t stride, int pos) {
    int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= dim) return;
    size_t batch = blockIdx.y;
    float angle = pos / powf(10000.0f, (i % hs) / (float)hs);
    float sn, cs;
    sincosf(angle, &sn, &cs);
    float *pair = q + batch * dim + i;
    float a = pair[0], b = pair[1];
    pair[0] = a * cs - b * sn;
    pair[1] = a * sn + b * cs;
    if (i < kv_dim) {
        // The base points at this layer in sequence zero
        size_t dst = batch * stride + ((size_t)(i / hs) * seq + pos) * hs + i % hs;
        size_t src = batch * kv_dim + i;
        a = k[src];
        b = k[src + 1];
        keys[dst] = a * cs - b * sn;
        keys[dst + 1] = a * sn + b * cs;
        values[dst] = v[src];
        values[dst + 1] = v[src + 1];
    }
}

// Each query head reads the history of its own KV group
__global__ void scores_kernel(float *scores, const float *q, const float *keys, int heads,
                              int group, int hs, int seq, size_t stride, int len) {
    int pos = blockIdx.x * warps + threadIdx.x / lanes;
    if (pos >= len) return;
    size_t bh = blockIdx.y;
    size_t off = (bh / heads) * stride + ((bh % heads) / group * seq + pos) * hs;
    int lane = threadIdx.x % lanes;
    float sum = 0.0f;
    for (int j = lane; j < hs; j += lanes)
        sum += q[bh * hs + j] * keys[off + j];
    sum = warp_sum(sum);
    if (lane == 0) scores[bh * seq + pos] = sum * rsqrtf((float)hs);
}

__global__ void softmax_kernel(float *scores, int seq, int len) {
    float *row = scores + (size_t)blockIdx.x * seq;
    float peak = -CUDART_INF_F;
    for (int i = threadIdx.x; i < len; i += threads) peak = fmaxf(peak, row[i]);
    peak = reduce<true>(peak);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < len; i += threads) {
        float e = expf(row[i] - peak);
        row[i] = e;
        sum += e;
    }
    sum = reduce<false>(sum);
    for (int i = threadIdx.x; i < len; i += threads) row[i] /= sum;
}

__global__ void weighted_sum(float *out, const float *scores, const float *values, int heads,
                             int group, int hs, int seq, size_t stride, int len) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hs) return;
    size_t bh = blockIdx.y;
    size_t off = (bh / heads) * stride + (bh % heads) / group * seq * hs;
    float sum = 0.0f;
    for (int t = 0; t < len; t++)
        sum += scores[bh * seq + t] * values[off + (size_t)t * hs + j];
    out[bh * hs + j] = sum;
}

__global__ void add(float *x, const float *residual, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    size_t i = (size_t)blockIdx.y * n + j;
    if (j < n) x[i] += residual[i];
}

__global__ void swiglu(float *gate, const float *up, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    size_t i = (size_t)blockIdx.y * n + j;
    gate[i] = activate(gate[i], up[i]);
}
} // namespace

void gpu_wait(void) {
    CUDA(cudaStreamSynchronize(0));
}

void gpu_argmax(int *ids, const float *logits, int vocab, int batch) {
    argmax<<<batch, argmax_threads>>>(ids, logits, vocab);
    CUDA(cudaGetLastError());
}

void gpu_embed(float *x, const float *table, const int *tokens, int dim, int batch) {
    embed<<<dim3(blocks(dim), batch), threads>>>(x, table, tokens, dim);
    CUDA(cudaGetLastError());
}

void gpu_rmsnorm(float *out, const float *x, const float *weights, int dim, int batch) {
    rmsnorm<<<batch, threads>>>(out, x, weights, dim);
    CUDA(cudaGetLastError());
}

void gpu_matmul(float *out, const float *x, const float *weights, int n, int rows, int batch) {
    project(Projection{out, weights, rows}, x, n, rows, batch, rows % tile_rows == 0);
}

void gpu_qkv(float *q, float *k, float *v, const float *x, const float *wq,
             const float *wk, const float *wv, int dim, int kv_dim, int batch) {
    QKV op = {{q, wq, dim}, {k, wk, kv_dim}, {v, wv, kv_dim}};
    project(op, x, dim, dim + 2 * kv_dim, batch, dim % tile_rows == 0 && kv_dim % tile_rows == 0);
}

void gpu_rope_cache(float *q, const float *k, const float *v, float *keys, float *values,
                    int dim, int kv_dim, int head_size, int seq_len, size_t cache_stride,
                    int pos, int batch) {
    rope_cache<<<dim3(blocks(dim / 2), batch), threads>>>(
        q, k, v, keys, values, dim, kv_dim, head_size, seq_len, cache_stride, pos);
    CUDA(cudaGetLastError());
}

void gpu_attention(float *out, float *scores, const float *q, const float *keys, const float *values,
                   int heads, int kv_heads, int head_size, int seq_len, size_t cache_stride,
                   int pos, int batch) {
    int count = batch * heads, group = heads / kv_heads, len = pos + 1;
    scores_kernel<<<dim3(blocks(len, warps), count), threads>>>(
        scores, q, keys, heads, group, head_size, seq_len, cache_stride, len);
    CUDA(cudaGetLastError());
    softmax_kernel<<<count, threads>>>(scores, seq_len, len);
    CUDA(cudaGetLastError());
    weighted_sum<<<dim3(blocks(head_size), count), threads>>>(
        out, scores, values, heads, group, head_size, seq_len, cache_stride, len);
    CUDA(cudaGetLastError());
}

void gpu_add(float *x, const float *residual, int dim, int batch) {
    add<<<dim3(blocks(dim), batch), threads>>>(x, residual, dim);
    CUDA(cudaGetLastError());
}

void gpu_ffn_swiglu(float *out, const float *x, const float *gate, const float *up,
                    int n, int hidden, int batch) {
    int size = sequences_per_warp(n, batch);
    if (size == 0) {
        ffn_matvec<<<dim3(blocks(hidden, warps), batch), threads>>>(out, x, gate, up, n, hidden);
    } else {
        dim3 grid(hidden, batch / (warps * size));
        if (size == 4) ffn_tiled<4><<<grid, threads>>>(out, x, gate, up, n, hidden);
        else if (size == 2) ffn_tiled<2><<<grid, threads>>>(out, x, gate, up, n, hidden);
        else ffn_tiled<1><<<grid, threads>>>(out, x, gate, up, n, hidden);
    }
    CUDA(cudaGetLastError());
}

void gpu_swiglu(float *gate, const float *up, int dim, int batch) {
    swiglu<<<dim3(blocks(dim), batch), threads>>>(gate, up, dim);
    CUDA(cudaGetLastError());
}
