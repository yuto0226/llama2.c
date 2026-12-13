// FP32 device operations used by the C inference driver
#ifndef RUN_CUDA_H
#define RUN_CUDA_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

void *gpu_alloc(size_t count, size_t element_size);
void gpu_free(void *ptr);
void gpu_upload(void *device, const void *host, size_t bytes);
void gpu_download(void *host, const void *device, size_t bytes);

#ifdef USE_CUBLAS
typedef struct GpuBlas GpuBlas;
GpuBlas *gpu_blas_create(void);
void gpu_blas_free(GpuBlas *blas);
void gpu_blas_matmul(GpuBlas *blas, float *out, const float *x, const float *weights,
                     int n, int rows, int batch);
#endif

void gpu_wait(void);
void gpu_argmax(int *ids, const float *logits, int vocab, int batch);
void gpu_embed(float *x, const float *table, const int *tokens, int dim, int batch);
void gpu_rmsnorm(float *out, const float *x, const float *weights, int dim, int batch);
void gpu_matmul(float *out, const float *x, const float *weights, int n, int rows, int batch);
void gpu_qkv(float *q, float *k, float *v, const float *x, const float *wq,
             const float *wk, const float *wv, int dim, int kv_dim, int batch);
void gpu_rope_cache(float *q, const float *k, const float *v, float *keys, float *values,
                    int dim, int kv_dim, int head_size, int seq_len, size_t cache_stride,
                    int pos, int batch);
void gpu_attention(float *out, float *scores, const float *q, const float *keys, const float *values,
                   int heads, int kv_heads, int head_size, int seq_len, size_t cache_stride,
                   int pos, int batch);
void gpu_add(float *x, const float *residual, int dim, int batch);
void gpu_ffn_swiglu(float *out, const float *x, const float *gate, const float *up,
                    int n, int hidden, int batch);
void gpu_swiglu(float *gate, const float *up, int dim, int batch);

#ifdef __cplusplus
}
#endif
#endif
