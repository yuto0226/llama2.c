#define _GNU_SOURCE
/* Inference for Llama-2 Transformer model in pure C */

#include <stdio.h>
#include <stdint.h>
#include <limits.h>
#include <stdlib.h>
#include <ctype.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#if defined _WIN32
    #include "win.h"
#else
    #include <unistd.h>
    #include <sys/mman.h>
#endif
// ----------------------------------------------------------------------------
// Transformer model

typedef struct {
    int dim; // transformer dimension
    int hidden_dim; // for ffn layers
    int n_layers; // number of layers
    int n_heads; // number of query heads
    int n_kv_heads; // number of key/value heads (can be < query heads because of multiquery)
    int vocab_size; // vocabulary size, usually 256 (byte-level)
    int seq_len; // max sequence length
} Config;

// Weight flags select the in-memory representation of an FP32 checkpoint
#if defined(WEIGHT_INT8) + defined(WEIGHT_INT4) + defined(WEIGHT_FP16) > 1
#error "Select only one weight format"
#endif
#if defined(WEIGHT_INT8) || defined(WEIGHT_INT4)
#define QUANT_WEIGHTS
#endif
#if defined(ACT_INT8) && !defined(QUANT_WEIGHTS)
#error "ACT_INT8 requires WEIGHT_INT8 or WEIGHT_INT4"
#endif
#if defined(WEIGHT_INT4) && !defined(ACT_INT8)
#error "WEIGHT_INT4 requires ACT_INT8"
#endif

#ifdef QUANT_WEIGHTS
// Each group stores 64 weight codes and an FP32 scale
enum { Q8_GROUP = 64 };
#ifdef WEIGHT_INT4
typedef uint8_t WeightCode;
enum { Q8_ZERO = 8, Q_BYTES = Q8_GROUP / 2 };
#elif defined(ACT_INT8)
typedef uint8_t WeightCode;
enum { Q8_ZERO = 128, Q_BYTES = Q8_GROUP };
#else
typedef int8_t WeightCode;
enum { Q8_ZERO = 0, Q_BYTES = Q8_GROUP };
#endif
typedef struct {
    WeightCode q[Q_BYTES];
    float scale;
} Weight;
typedef float NormWeight;

// Each matrix row starts at a block boundary, even for a short last group
static inline int weight_stride(int n) { return 1 + (n - 1) / Q8_GROUP; }
static inline int weight_code(const Weight *g, int k) {
#ifdef WEIGHT_INT4
    // The low nibble holds feature k, the high nibble feature k + 32
    return (g->q[k % Q_BYTES] >> (k < Q_BYTES ? 0 : 4)) & 15;
#else
    return g->q[k];
#endif
}
static inline float weight_at(const Weight *row, int j) {
    const Weight *g = row + j / Q8_GROUP;
    return (weight_code(g, j % Q8_GROUP) - Q8_ZERO) * g->scale;
}
#else
#ifdef WEIGHT_FP16
#ifndef __FLT16_MANT_DIG__
#error "WEIGHT_FP16 requires compiler support for _Float16"
#endif
typedef _Float16 Weight;
#else
typedef float Weight;
#endif
typedef Weight NormWeight;
static inline int weight_stride(int n) { return n; }
static inline float weight_at(const Weight *row, int j) { return row[j]; }
#endif

typedef struct {
    // token embedding table
    Weight* token_embedding_table;    // (vocab_size, dim)
    // weights for rmsnorms
    NormWeight* rms_att_weight; // (layer, dim) rmsnorm weights
    NormWeight* rms_ffn_weight; // (layer, dim)
    // weights for matmuls. note dim == n_heads * head_size
    Weight* wq; // (layer, dim, n_heads * head_size)
    Weight* wk; // (layer, dim, n_kv_heads * head_size)
    Weight* wv; // (layer, dim, n_kv_heads * head_size)
    Weight* wo; // (layer, n_heads * head_size, dim)
    // weights for ffn
    Weight* w1; // (layer, hidden_dim, dim)
    Weight* w2; // (layer, dim, hidden_dim)
    Weight* w3; // (layer, hidden_dim, dim)
    // final rmsnorm
    NormWeight* rms_final_weight; // (dim,)
    // (optional) classifier weights for the logits, on the last layer
    Weight* wcls;
} TransformerWeights;

#ifdef USE_CUDA
#if defined(WEIGHT_FP16) || defined(QUANT_WEIGHTS) || defined(KV_FP16)
#error "The CUDA backend requires FP32 weights and KV cache"
#endif
#include "run_cuda.h"
#endif

// Build with -DKV_FP16 to reduce cache storage, keeping computation in FP32
#ifdef KV_FP16
#ifndef __FLT16_MANT_DIG__
#error "KV_FP16 requires compiler support for _Float16"
#endif
typedef _Float16 KeyCache;
typedef _Float16 ValueCache;
#else
typedef float KeyCache;
typedef float ValueCache;
#endif

typedef struct {
    // current wave of activations
    float *x; // activation at current time stamp (dim,)
    float *xb; // same, but inside a residual branch (dim,)
    float *xb2; // an additional buffer just for convenience (dim,)
    float *hb; // buffer for hidden dimension in the ffn (hidden_dim,)
#if !defined(USE_CUDA) || defined(USE_CUBLAS)
    float *hb2; // buffer for hidden dimension in the ffn (hidden_dim,)
#endif
    float *q; // query (dim,)
    float *kb; // batched key  staging (B, kv_dim)
    float *vb; // batched value staging (B, kv_dim)
    float *att; // buffer for scores/attention values (n_heads, seq_len)
    float *logits; // output logits
    // Each KV head reads consecutive positions during attention
    // [batch][layer][kv_head][position][head_size]
    KeyCache* key_cache;
    ValueCache* value_cache;
#ifdef USE_CUDA
#ifdef USE_CUBLAS
    GpuBlas *blas;
#endif
    int capacity;
    int *tokens; // device input IDs, reused for greedy output
    float *host_logits; // output for the existing CPU sampler
#endif
} RunState;

typedef struct {
    Config config; // the hyperparameters of the architecture (the blueprint)
    TransformerWeights weights; // the weights of the model
    RunState state; // buffers for the "wave" of activations in the forward pass
    // Checkpoint storage
    int fd; // -1 when the weights are not mapped
    Weight* data; // mapped checkpoint, packed weights or device weights
    ssize_t file_size; // size of the checkpoint file in bytes
} Transformer;

int g_batch = 1;   // set from -b before build_transformer

#ifdef USE_CUDA
#define state_alloc gpu_alloc
#define state_free gpu_free
#else
#define state_alloc calloc
#define state_free free
#endif

void malloc_run_state(RunState* s, Config* p) {
    // Activations are batch-major: [B][dim]. The matmul kernel wants each
    // sequence's vector contiguous, and so do attention and the elementwise
    // ops, so no transpose is needed anywhere
    int kv_dim = (p->dim / p->n_heads) * p->n_kv_heads;
    long B = g_batch;
#ifdef USE_CUDA
    // Grid y identifies a sequence or a (sequence, query head) pair
    if (B < 1 || B > 65535 / p->n_heads ||
        (size_t)B * p->n_layers > SIZE_MAX / sizeof(float) / p->seq_len / kv_dim) {
        fprintf(stderr, "Unsupported CUDA batch or cache size\n");
        exit(EXIT_FAILURE);
    }
#ifdef USE_CUBLAS
    s->blas = gpu_blas_create();
#endif
    s->capacity = g_batch;
    s->tokens = gpu_alloc(B, sizeof(int));
    s->host_logits = malloc((size_t)B * p->vocab_size * sizeof(float));
    if (!s->host_logits) { fprintf(stderr, "Host logits allocation failed\n"); exit(EXIT_FAILURE); }
#endif
    s->x   = state_alloc(B * p->dim, sizeof(float));
    s->xb  = state_alloc(B * p->dim, sizeof(float));
    s->xb2 = state_alloc(B * p->dim, sizeof(float));
    s->hb  = state_alloc(B * p->hidden_dim, sizeof(float));
#if !defined(USE_CUDA) || defined(USE_CUBLAS)
    s->hb2 = state_alloc(B * p->hidden_dim, sizeof(float));
#endif
    s->q   = state_alloc(B * p->dim, sizeof(float));
    s->kb  = state_alloc(B * kv_dim, sizeof(float));
    s->vb  = state_alloc(B * kv_dim, sizeof(float));
    s->key_cache   = state_alloc(B * p->n_layers * p->seq_len * kv_dim, sizeof(*s->key_cache));
    s->value_cache = state_alloc(B * p->n_layers * p->seq_len * kv_dim, sizeof(*s->value_cache));
    s->att    = state_alloc(B * p->n_heads * p->seq_len, sizeof(float));
    s->logits = state_alloc(B * p->vocab_size, sizeof(float));
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->q || !s->kb || !s->vb
#if !defined(USE_CUDA) || defined(USE_CUBLAS)
     || !s->hb2
#endif
     || !s->key_cache || !s->value_cache || !s->att || !s->logits) {
        fprintf(stderr, "malloc failed!\n");
        exit(EXIT_FAILURE);
    }
}

void free_run_state(RunState* s) {
    state_free(s->x);
    state_free(s->xb);
    state_free(s->xb2);
    state_free(s->hb);
#if !defined(USE_CUDA) || defined(USE_CUBLAS)
    state_free(s->hb2);
#endif
    state_free(s->q);
    state_free(s->kb);
    state_free(s->vb);
    state_free(s->att);
    state_free(s->logits);
    state_free(s->key_cache);
    state_free(s->value_cache);
#ifdef USE_CUDA
#ifdef USE_CUBLAS
    gpu_blas_free(s->blas);
#endif
    gpu_free(s->tokens);
    free(s->host_logits);
#endif
}

#undef state_alloc
#undef state_free

#ifndef QUANT_WEIGHTS
void memory_map_weights(TransformerWeights *w, Config* p, Weight* ptr, int shared_weights) {
    int head_size = p->dim / p->n_heads;
    // make sure the multiplications below are done in 64bit to fit the parameter counts of 13B+ models
    unsigned long long n_layers = p->n_layers;
    w->token_embedding_table = ptr;
    ptr += (long long) p->vocab_size * p->dim;
    w->rms_att_weight = ptr;
    ptr += n_layers * p->dim;
    w->wq = ptr;
    ptr += n_layers * p->dim * (p->n_heads * head_size);
    w->wk = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wv = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wo = ptr;
    ptr += n_layers * (p->n_heads * head_size) * p->dim;
    w->rms_ffn_weight = ptr;
    ptr += n_layers * p->dim;
    w->w1 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->w2 = ptr;
    ptr += n_layers * p->hidden_dim * p->dim;
    w->w3 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->rms_final_weight = ptr;
    ptr += p->dim;
    ptr += (long long) p->seq_len * head_size / 2; // skip what used to be freq_cis_real (for RoPE)
    ptr += (long long) p->seq_len * head_size / 2; // skip what used to be freq_cis_imag (for RoPE)
    w->wcls = shared_weights ? w->token_embedding_table : ptr;
}
#endif

#if defined(WEIGHT_FP16) || defined(QUANT_WEIGHTS) || defined(USE_CUDA)
static size_t check_payload(FILE *file, const Config *p, ssize_t bytes, int shared) {
    if (bytes <= (ssize_t) sizeof(Config) || (bytes - sizeof(Config)) % sizeof(float) ||
        p->dim <= 0 || p->hidden_dim <= 0 || p->n_layers <= 0 || p->vocab_size <= 0 ||
        p->n_heads <= 0 || p->n_kv_heads <= 0 || p->seq_len <= 0 ||
        p->dim % p->n_heads || p->n_heads % p->n_kv_heads ||
        (p->dim / p->n_heads) % 2 || fseek(file, sizeof(Config), SEEK_SET) != 0) {
        fprintf(stderr, "Invalid FP32 checkpoint\n");
        exit(EXIT_FAILURE);
    }
    size_t count = (bytes - sizeof(Config)) / sizeof(float);
    // Count dim-wide rows, excluding the legacy RoPE tables
    unsigned long long dim = p->dim, hs = dim / p->n_heads;
    unsigned long long per_layer = 2 + 2 * (dim + hs * p->n_kv_heads) + 3ULL * p->hidden_dim;
    unsigned long long fixed = 1 + (unsigned long long) p->vocab_size * (shared ? 1 : 2);
    unsigned long long rope = hs * p->seq_len;
    unsigned long long rows = count >= rope ? (count - rope) / dim : 0;
    if (rows < fixed || (unsigned) p->n_layers > (rows - fixed) / per_layer) {
        fprintf(stderr, "Truncated FP32 checkpoint\n");
        exit(EXIT_FAILURE);
    }

    return count;
}
#endif

#ifdef WEIGHT_FP16
static Weight *read_fp16_weights(FILE *file, size_t count) {
    Weight *packed = malloc(count * sizeof(Weight));
    if (!packed) { fprintf(stderr, "Weight allocation failed\n"); exit(EXIT_FAILURE); }
    enum { CHUNK = 16384 };
    float buf[CHUNK];
    for (size_t off = 0; off < count; ) {
        size_t n = count - off < CHUNK ? count - off : CHUNK;
        if (fread(buf, sizeof(float), n, file) != n) {
            fprintf(stderr, "Failed to read weights\n");
            exit(EXIT_FAILURE);
        }
        for (size_t i = 0; i < n; i++) packed[off + i] = (Weight) buf[i];
        off += n;
    }
    return packed;
}
#endif

#ifdef QUANT_WEIGHTS
static void read_floats(FILE *file, float *dst, size_t n) {
    if (fread(dst, sizeof(float), n, file) != n) {
        fprintf(stderr, "Failed to read weights\n");
        exit(EXIT_FAILURE);
    }
}

// The same zero point applies even to an all-zero block
static Weight *pack_matrix(FILE *file, Weight **next, float *row, size_t rows, int n) {
    Weight *first = *next;
    for (size_t i = 0; i < rows; i++) {
        read_floats(file, row, n);
        for (int j = 0; j < n; ) {
            Weight *g = (*next)++;
            int len = n - j < Q8_GROUP ? n - j : Q8_GROUP;
            // Compare absolute FP32 bit patterns so NaN/Inf are detected even with -Ofast
            uint32_t maximum = 0;
            for (int k = 0; k < len; k++) {
                uint32_t bits;
                memcpy(&bits, row + j + k, sizeof(bits));
                bits &= 0x7fffffffu;
                if (bits > maximum) maximum = bits;
            }
            if (maximum >= 0x7f800000u) {
                fprintf(stderr, "Non-finite weight\n");
                exit(EXIT_FAILURE);
            }
            float peak;
            memcpy(&peak, &maximum, sizeof(peak));
#ifdef WEIGHT_INT4
            g->scale = peak / 7.0f;
            float factor = peak >= 0x1p-120f ? 7.0f / peak : 0.0f;
            uint8_t q[Q8_GROUP];
            for (int k = 0; k < len; k++)
                q[k] = Q8_ZERO + (int8_t) nearbyintf(row[j + k] * factor);
            if (len < Q8_GROUP) memset(q + len, Q8_ZERO, Q8_GROUP - len);
            for (int k = 0; k < Q_BYTES; k++)
                g->q[k] = q[k] | (q[k + Q_BYTES] << 4);
#else
            g->scale = peak / 127.0f;
            // A vanishing scale cannot be inverted safely
            float factor = peak >= 0x1p-120f ? 127.0f / peak : 0.0f;
            for (int k = 0; k < len; k++)
                g->q[k] = Q8_ZERO + (int8_t) nearbyintf(row[j + k] * factor);
            if (len < Q8_GROUP) memset(g->q + len, Q8_ZERO, Q8_GROUP - len);
#endif
            j += len;
        }
    }
    return first;
}

// Preserve the original order and keep the small RMSNorm vectors in FP32
static Weight *read_quant_weights(FILE *file, const Config *p, TransformerWeights *w, int shared) {
    size_t d = p->dim, h = p->hidden_dim, l = p->n_layers;
    size_t kv = d / p->n_heads * p->n_kv_heads;
    size_t embed = (size_t) p->vocab_size * (shared ? 1 : 2);
    size_t blocks = (embed + l * 2 * (d + kv + h)) * weight_stride(p->dim)
                  + l * d * weight_stride(p->hidden_dim);
    size_t norms = (2 * l + 1) * d;
    if (blocks > (SIZE_MAX - norms * sizeof(float)) / sizeof(Weight)) {
        fprintf(stderr, "Weights too large\n");
        exit(EXIT_FAILURE);
    }
    Weight *packed = malloc(blocks * sizeof(Weight) + norms * sizeof(float));
    float *row = malloc((d > h ? d : h) * sizeof(float));
    if (!packed || !row) { fprintf(stderr, "Weight allocation failed\n"); exit(EXIT_FAILURE); }
    Weight *next = packed;
    w->rms_att_weight = (float*) (packed + blocks);
    w->rms_ffn_weight = w->rms_att_weight + l * d;
    w->rms_final_weight = w->rms_ffn_weight + l * d;

    w->token_embedding_table = pack_matrix(file, &next, row, p->vocab_size, p->dim);
    read_floats(file, w->rms_att_weight, l * d);
    w->wq = pack_matrix(file, &next, row, l * d, p->dim);
    w->wk = pack_matrix(file, &next, row, l * kv, p->dim);
    w->wv = pack_matrix(file, &next, row, l * kv, p->dim);
    w->wo = pack_matrix(file, &next, row, l * d, p->dim);
    read_floats(file, w->rms_ffn_weight, l * d);
    w->w1 = pack_matrix(file, &next, row, l * h, p->dim);
    w->w2 = pack_matrix(file, &next, row, l * d, p->hidden_dim);
    w->w3 = pack_matrix(file, &next, row, l * h, p->dim);
    read_floats(file, w->rms_final_weight, d);
    w->wcls = w->token_embedding_table;
    if (!shared) {
        // Skip the two legacy RoPE tables before the separate classifier
        long skip = (long) p->seq_len * (p->dim / p->n_heads) * sizeof(float);
        if (fseek(file, skip, SEEK_CUR)) {
            fprintf(stderr, "Failed to locate classifier\n");
            exit(EXIT_FAILURE);
        }
        w->wcls = pack_matrix(file, &next, row, p->vocab_size, p->dim);
    }
    free(row);
    return packed;
}
#endif

void read_checkpoint(char* checkpoint, Config* config, TransformerWeights* weights,
                     int* fd, Weight** data, ssize_t* file_size) {
    FILE *file = fopen(checkpoint, "rb");
    if (!file) { fprintf(stderr, "Couldn't open file %s\n", checkpoint); exit(EXIT_FAILURE); }
    // read in the config header
    if (fread(config, sizeof(Config), 1, file) != 1) { exit(EXIT_FAILURE); }
    if (config->vocab_size == INT_MIN) { fprintf(stderr, "Invalid vocabulary size\n"); exit(EXIT_FAILURE); }
    // negative vocab size is hacky way of signaling unshared weights. bit yikes.
    int shared_weights = config->vocab_size > 0 ? 1 : 0;
    config->vocab_size = abs(config->vocab_size);
    // figure out the file size
    fseek(file, 0, SEEK_END); // move file pointer to end of file
    *file_size = ftell(file); // get the file size, in bytes
#ifdef QUANT_WEIGHTS
    *fd = -1;
    check_payload(file, config, *file_size, shared_weights);
    *data = read_quant_weights(file, config, weights, shared_weights);
    fclose(file);
#elif defined(WEIGHT_FP16)
    *fd = -1;
    size_t count = check_payload(file, config, *file_size, shared_weights);
    *data = read_fp16_weights(file, count);
    fclose(file);
    memory_map_weights(weights, config, *data, shared_weights);
#elif defined(USE_CUDA)
    size_t count = check_payload(file, config, *file_size, shared_weights);
    void *mapped = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, fileno(file), 0);
    if (mapped == MAP_FAILED) { perror("mmap"); exit(EXIT_FAILURE); }
    fclose(file);
    *fd = -1;
    *data = gpu_alloc(count, sizeof(float));
    gpu_upload(*data, (const char*)mapped + sizeof(Config), count * sizeof(float));
    munmap(mapped, *file_size);
    // Bind the original offsets directly to the resident device copy
    memory_map_weights(weights, config, *data, shared_weights);
#else
    fclose(file);
    // memory map the Transformer weights into the data pointer
    *fd = open(checkpoint, O_RDONLY); // open in read only mode
    if (*fd == -1) { fprintf(stderr, "open failed!\n"); exit(EXIT_FAILURE); }
    *data = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, *fd, 0);
    if (*data == MAP_FAILED) { fprintf(stderr, "mmap failed!\n"); exit(EXIT_FAILURE); }
    float* weights_ptr = *data + sizeof(Config)/sizeof(float);
    memory_map_weights(weights, config, weights_ptr, shared_weights);
#endif
}

void build_transformer(Transformer *t, char* checkpoint_path) {
    // read in the Config and the Weights from the checkpoint
    read_checkpoint(checkpoint_path, &t->config, &t->weights, &t->fd, &t->data, &t->file_size);
    // allocate the RunState buffers
    malloc_run_state(&t->state, &t->config);
}

#ifdef ACT_INT8
static void *quant_buffer;
static size_t quant_bytes;
#endif

void free_transformer(Transformer* t) {
#ifdef ACT_INT8
    free(quant_buffer);
    quant_buffer = NULL;
    quant_bytes = 0;
#endif
#ifdef USE_CUDA
    gpu_free(t->data);
#elif defined(WEIGHT_FP16) || defined(QUANT_WEIGHTS)
    free(t->data);
#else
    // close the memory mapping
    if (t->data != MAP_FAILED) { munmap(t->data, t->file_size); }
    if (t->fd != -1) { close(t->fd); }
#endif
    // free the RunState buffers
    free_run_state(&t->state);
}

// ----------------------------------------------------------------------------
// neural net blocks; the dynamics of the Transformer

void rmsnorm(float* o, float* x, const NormWeight* weight, int size) {
    // calculate sum of squares
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    // normalize and scale
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

void softmax(float* x, int size) {
    // find max value (for numerical stability)
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    // exp and sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    // normalize
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

#ifdef USE_CUDA
static void gpu_linear(RunState *s, float *out, const float *x, const float *w,
                       int n, int rows, int batch) {
#ifdef USE_CUBLAS
    gpu_blas_matmul(s->blas, out, x, w, n, rows, batch);
#else
    (void)s;
    gpu_matmul(out, x, w, n, rows, batch);
#endif
}

static void forward_device(Transformer *transformer, int *tokens, int pos, int B) {
    Config *p = &transformer->config;
    TransformerWeights *w = &transformer->weights;
    RunState *s = &transformer->state;
    int dim = p->dim, hidden = p->hidden_dim, hs = dim / p->n_heads;
    int kv = hs * p->n_kv_heads;
    size_t layer_size = (size_t)p->seq_len * kv;
    size_t stride = layer_size * p->n_layers;
    if (pos < 0 || pos >= p->seq_len || B < 1 || B > s->capacity) {
        fprintf(stderr, "Invalid CUDA position or batch size\n");
        exit(EXIT_FAILURE);
    }
    for (int b = 0; b < B; b++) {
        if (tokens[b] < 0 || tokens[b] >= p->vocab_size) {
            fprintf(stderr, "Invalid token ID\n");
            exit(EXIT_FAILURE);
        }
    }
    gpu_upload(s->tokens, tokens, (size_t)B * sizeof(int));
    gpu_embed(s->x, w->token_embedding_table, s->tokens, dim, B);
    for (size_t l = 0; l < (size_t)p->n_layers; l++) {
        float *keys = s->key_cache + l * layer_size;
        float *values = s->value_cache + l * layer_size;
        gpu_rmsnorm(s->xb, s->x, w->rms_att_weight + l * dim, dim, B);
#ifdef USE_CUBLAS
        gpu_linear(s, s->q, s->xb, w->wq + l * dim * dim, dim, dim, B);
        gpu_linear(s, s->kb, s->xb, w->wk + l * kv * dim, dim, kv, B);
        gpu_linear(s, s->vb, s->xb, w->wv + l * kv * dim, dim, kv, B);
#else
        gpu_qkv(s->q, s->kb, s->vb, s->xb, w->wq + l * dim * dim,
                w->wk + l * kv * dim, w->wv + l * kv * dim, dim, kv, B);
#endif
        gpu_rope_cache(s->q, s->kb, s->vb, keys, values, dim, kv, hs, p->seq_len, stride, pos, B);
        gpu_attention(s->xb, s->att, s->q, keys, values, p->n_heads, p->n_kv_heads,
                      hs, p->seq_len, stride, pos, B);
        gpu_linear(s, s->xb2, s->xb, w->wo + l * dim * dim, dim, dim, B);
        gpu_add(s->x, s->xb2, dim, B);

        gpu_rmsnorm(s->xb, s->x, w->rms_ffn_weight + l * dim, dim, B);
#ifdef USE_CUBLAS
        gpu_linear(s, s->hb, s->xb, w->w1 + l * hidden * dim, dim, hidden, B);
        gpu_linear(s, s->hb2, s->xb, w->w3 + l * hidden * dim, dim, hidden, B);
        gpu_swiglu(s->hb, s->hb2, hidden, B);
#else
        gpu_ffn_swiglu(s->hb, s->xb, w->w1 + l * hidden * dim, w->w3 + l * hidden * dim,
                       dim, hidden, B);
#endif
        gpu_linear(s, s->xb, s->hb, w->w2 + l * dim * hidden, hidden, dim, B);
        gpu_add(s->x, s->xb, dim, B);
    }
    gpu_rmsnorm(s->x, s->x, w->rms_final_weight, dim, B);
    gpu_linear(s, s->logits, s->x, w->wcls, dim, p->vocab_size, B);
}

// Keep the full vocabulary available for callers that need the scores
float* forward_batch(Transformer *transformer, int *tokens, int pos, int B) {
    RunState *s = &transformer->state;
    forward_device(transformer, tokens, pos, B);
    size_t count = (size_t)B * transformer->config.vocab_size;
    gpu_download(s->host_logits, s->logits, count * sizeof(float));
    return s->host_logits;
}
#else
// Persistent thread pool, replacing OpenMP's fork/join
//
// Waiting is yield-then-block with no spinning by default: the parallel
// regions are short and memory-bound, so a thread that finished early and
// spins steals bandwidth from the threads still working
//
// Env: POOL_THREADS=<n>  (default: physical cores)
//      POOL_BIND=none    (default: bind to physical cores first)
//      POOL_SPINS=<n>    (default 0; PAUSEs before yielding)

// ----------------------------------------------------------------------------
// Optional data parallelism across nodes, built with -DUSE_MPI
//
// One node already streams its weights at 93% of the chip's ceiling, so the
// only thing left to add is another memory system. Each rank decodes its own
// batch out of its own copy of the weights and nothing is communicated until
// the reduction at the end. Splitting one node into ranks instead costs one
// weight stream per rank: eight ranks move eight times the bytes for the same
// work and run 7.4x slower, because threads share the weights and processes
// do not. Tensor parallelism would cut the per-sequence latency too, but it
// has to all-gather B * dim / ranks floats twice per layer, and these compute
// nodes are joined by one gigabit link
#ifdef USE_MPI
#include <mpi.h>
static int par_rank = 0, par_size = 1;
static void par_init(int* argc, char*** argv) {
    MPI_Init(argc, argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &par_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &par_size);
}
// Hold every rank here so they stream at the same time. Without it a rank that
// loads first would finish while the others are still starting, and the summed
// throughput would count an idle machine as its own
static void par_sync(void) { MPI_Barrier(MPI_COMM_WORLD); }
static void par_report(double local, int B) {
    double sum = 0, slowest = 0;
    MPI_Reduce(&local, &sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local, &slowest, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    if (par_rank == 0 && par_size > 1)
        fprintf(stderr, "ranks=%d batch=%d aggregate tok/s: %f  (slowest rank %f)\n",
                par_size, B, sum, slowest);
}
static void par_finish(void) { MPI_Finalize(); }
#else
enum { par_rank = 0, par_size = 1 };
static void par_init(int* argc, char*** argv) { (void) argc; (void) argv; }
static void par_sync(void) {}
static void par_report(double local, int B) { (void) local; (void) B; }
static void par_finish(void) {}
#endif

#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#include <limits.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#if defined(__x86_64__) || defined(__i386__)
  #include <immintrin.h>
  #define POOL_PAUSE() _mm_pause()
#else
  #define POOL_PAUSE() sched_yield()
#endif

#define POOL_MAX 256

#define FEAT_GMAX 2                         // maximum number of full ZMM vectors per feature

// A projection has its own output stride, including when kv_dim differs from dim
typedef struct {
    float *out;
    const Weight *w;
    int d;
} Projection;

typedef enum { TASK_MATMUL = 1, TASK_ATTN } TaskKind;

typedef struct {
    TaskKind kind;
    int batch;                                  // B, shared by both kinds
    // TASK_MATMUL: W(d,n) @ X(B,n) -> XOUT(B,d)
    const float *mm_x;
    const Projection *mm_proj;
    int mm_n, mm_count;
    int mm_feat;                                // padded feature-major input, [B][d] output
    // TASK_ATTN: B * heads independent (sequence, head) pairs
    float *at_q, *at_att, *at_xb;
    KeyCache *at_kc;
    ValueCache *at_vc;
    const float *at_kb, *at_vb;
    int at_head_size, at_seq_len, at_kv_dim, at_kv_mul, at_pos;
    int at_heads;                               // heads per sequence
    int at_dim;                                 // per-sequence activation stride
    long at_kv_seq;                             // per-sequence cache stride
    long at_loff;                               // layer offset inside one cache
} Task;

typedef struct {
    int nthreads;                   // counting the calling thread as worker 0
    pthread_t tid[POOL_MAX];
    int wid[POOL_MAX];
    Task task;
    _Atomic unsigned gen;           // bumped once per parallel region (futex word)
    _Atomic int done;               // workers finished with the current region
    _Atomic int sleepers;           // workers blocked in futex, to skip the wake syscall
    _Atomic int stop;
    int spins;                      // PAUSEs before falling back to yield
    int inited;
    // POOL_SCHED=dynamic: workers take blocks of output rows from a shared
    // counter, so faster cores take more of them. Static splits each
    // projection into n equal ranges, and the slowest core sets the time
    int dyn, blk;
    _Atomic int next;
    // Default (POOL_SCHED=weighted): static, contiguous ranges sized by each bound
    // core's maximum clock, so a 5.1 GHz core gets more rows than a 3.5 GHz one
    int weighted;
    double cut[POOL_MAX + 1];       // cumulative share of the rows, cut[n] = 1
} Pool;

static Pool pool;

static long futex_op(_Atomic unsigned* w, int op, unsigned val) {
    return syscall(SYS_futex, (unsigned*) w, op, val, NULL, NULL, 0);
}

static int pool_smt_active(void) {
    int v = 0;
    FILE* f = fopen("/sys/devices/system/cpu/smt/active", "r");
    if (f) { if (fscanf(f, "%d", &v) != 1) v = 0; fclose(f); }
    return v;
}

// SMT siblings are adjacent pairs here: (0,1) (2,3) ... so physical cores are
// the even CPUs. Fill those first, then the siblings
static int pool_cpu_for(int id, int ncpu, int smt) {
    if (!smt) return id % ncpu;
    int nphys = ncpu / 2;
    return id < nphys ? 2 * id : 2 * (id - nphys) + 1;
}

static void pool_bind(int id) {
    const char* b = getenv("POOL_BIND");
    if (b && strcmp(b, "none") == 0) return;
    int ncpu = (int) sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(pool_cpu_for(id, ncpu, pool_smt_active()), &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// ---- kernel layer ----------------------------------------------------------

#ifdef ACT_INT8
// VNNI multiplies unsigned weights (q + Q8_ZERO) by signed activations.
// Correct the offset once per input group before converting back to FP32.
_Static_assert(Q8_GROUP == 64, "VNNI consumes 64 weights per vector");
typedef struct {
    int8_t q[Q8_GROUP];
    int32_t bias;
    float scale;
} Activation;

static inline Activation quantize_input(const float *x, int len) {
    Activation a;
    float peak = 0.0f;
    for (int j = 0; j < len; j++) peak = fmaxf(peak, fabsf(x[j]));
    a.scale = peak / 127.0f;
    float factor = peak >= 0x1p-120f ? 127.0f / peak : 0.0f;
    int sum = 0;
    for (int j = 0; j < len; j++) {
        a.q[j] = (int8_t) nearbyintf(x[j] * factor);
        sum += a.q[j];
    }
    if (len < Q8_GROUP) memset(a.q + len, 0, Q8_GROUP - len);
    a.bias = -Q8_ZERO * sum;
    return a;
}

#ifdef __AVX512VNNI__
static inline __m512i weight_bytes(const Weight *w) {
#ifdef WEIGHT_INT4
    __m256i q = _mm256_loadu_si256((const __m256i_u *)w->q);
    __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 4), 1);
    return _mm512_and_si512(v, _mm512_set1_epi8(15));
#else
    return _mm512_loadu_si512(w->q);
#endif
}

// One 32-bit lane per sequence. Each lane consumes four features at a time.
typedef struct {
    int32_t words[Q8_GROUP / 4][16];
    int32_t bias[16];
    float scale[16];
} ActivationTile;

static inline __attribute__((always_inline)) void dot_int8_tile(
        float *out, const ActivationTile *x, const Weight *w,
        int groups, int d, int rows, __mmask16 mask) {
    __m512 sums[8] = {0};
    for (int g = 0; g < groups; g++) {
        __m512i dots[8];
        for (int r = 0; r < rows; r++) dots[r] = _mm512_loadu_si512(x[g].bias);
        for (int j = 0; j < Q_BYTES / 4; j++) {
            __m512i a = _mm512_loadu_si512(x[g].words[j]);
#ifdef WEIGHT_INT4
            __m512i b = _mm512_loadu_si512(x[g].words[j + Q_BYTES / 4]);
#endif
            for (int r = 0; r < rows; r++) {
                int32_t q;
                memcpy(&q, w[(long) r * groups + g].q + 4*j, sizeof(q));
#ifdef WEIGHT_INT4
                __m512i low = _mm512_set1_epi32(q & 0x0f0f0f0f);
                __m512i high = _mm512_set1_epi32(((uint32_t)q >> 4) & 0x0f0f0f0f);
                dots[r] = _mm512_dpbusd_epi32(dots[r], low, a);
                dots[r] = _mm512_dpbusd_epi32(dots[r], high, b);
#else
                dots[r] = _mm512_dpbusd_epi32(dots[r], _mm512_set1_epi32(q), a);
#endif
            }
        }
        __m512 sx = _mm512_loadu_ps(x[g].scale);
        for (int r = 0; r < rows; r++) {
            __m512 sw = _mm512_set1_ps(w[(long) r * groups + g].scale);
            sums[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots[r]), _mm512_mul_ps(sx, sw), sums[r]);
        }
    }
    if (d > INT_MAX / 15) {
        // Scatter offsets are signed 32-bit indices
        for (int r = 0; r < rows; r++) {
            float values[16];
            _mm512_storeu_ps(values, sums[r]);
            for (int b = 0; b < 16; b++)
                if (mask & (1u << b)) out[(long)b*d + r] = values[b];
        }
        return;
    }
    __m512i index = _mm512_mullo_epi32(_mm512_set1_epi32(d),
        _mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0));
    for (int r = 0; r < rows; r++)
        _mm512_mask_i32scatter_ps(out + r, mask, index, sums[r], 4);
}
#endif

// The pool consumes one immutable scratch buffer until dispatch completes.
static void pack_activations(const float *x, int n, int B) {
    int groups = weight_stride(n);
    size_t bytes = (size_t) B * groups * sizeof(Activation);
#ifdef __AVX512VNNI__
    if (B >= 8) bytes = ((B + 15L) / 16) * groups * sizeof(ActivationTile);
#endif
    if (bytes > quant_bytes) {
        free(quant_buffer);
        quant_buffer = malloc(bytes);
        if (!quant_buffer) { fprintf(stderr, "Activation allocation failed\n"); exit(EXIT_FAILURE); }
        quant_bytes = bytes;
    }
#ifdef __AVX512VNNI__
    if (B >= 8) {
        ActivationTile *tile = quant_buffer;
        for (long b = 0; b < B; b += 16) {
            int lanes = B - b < 16 ? B - b : 16;
            for (int g = 0; g < groups; g++, tile++) {
                int j = g * Q8_GROUP, len = n - j < Q8_GROUP ? n - j : Q8_GROUP;
                if (lanes < 16) memset(tile, 0, sizeof(*tile));
                for (int k = 0; k < lanes; k++) {
                    Activation a = quantize_input(x + (long)(b+k)*n + j, len);
                    tile->scale[k] = a.scale;
                    tile->bias[k] = a.bias;
                    for (int t = 0; t < Q8_GROUP / 4; t++)
                        memcpy(&tile->words[t][k], a.q + 4*t, 4);
                }
            }
        }
        return;
    }
#endif
    Activation *a = quant_buffer;
    for (int b = 0; b < B; b++)
        for (int j = 0; j < n; ) {
            int len = n - j < Q8_GROUP ? n - j : Q8_GROUP;
            *a++ = quantize_input(x + (long)b*n + j, len);
            j += len;
        }
}

static void matmul_int8(float *out, const Weight *w, int n, int d, int B, int lo, int hi) {
    int groups = weight_stride(n);
#ifdef __AVX512VNNI__
    if (B >= 8) {
        const ActivationTile *x = quant_buffer;
        for (long b = 0; b < B; b += 16, x += groups) {
            __mmask16 mask = B - b >= 16 ? 0xffff : (1u << (B - b)) - 1;
            int i = lo;
            for (; i <= hi - 8; i += 8)
                dot_int8_tile(out + (long)b*d + i, x, w + (long)i*groups, groups, d, 8, mask);
            for (; i < hi; i++)
                dot_int8_tile(out + (long)b*d + i, x, w + (long)i*groups, groups, d, 1, mask);
        }
        return;
    }
#endif
    // With few sequences use lanes along the feature axis. Apply each
    // group's correction to just one lane ahead of the final reduction.
    const Activation *inputs = quant_buffer;
    for (int i = lo; i < hi; i++) {
        const Weight *row = w + (long)i * groups;
        for (int b = 0; b < B; b++) {
            const Activation *a = inputs + (long)b * groups;
#ifdef __AVX512VNNI__
            __m512 sum = _mm512_setzero_ps();
            for (int g = 0; g < groups; g++) {
                __m512i bias = _mm512_maskz_set1_epi32(1, a[g].bias);
                __m512i dot = _mm512_dpbusd_epi32(bias, weight_bytes(row + g),
                                                        _mm512_loadu_si512(a[g].q));
                __m512 scale = _mm512_set1_ps(row[g].scale * a[g].scale);
                sum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), scale, sum);
            }
            out[(long)b*d + i] = _mm512_reduce_add_ps(sum);
#else
            float sum = 0.0f;
            for (int g = 0; g < groups; g++) {
                int32_t dot = a[g].bias;
                for (int j = 0; j < Q8_GROUP; j++) dot += weight_code(row + g, j) * a[g].q[j];
                sum += dot * (row[g].scale * a[g].scale);
            }
            out[(long)b*d + i] = sum;
#endif
        }
    }
}
#else
// One row of W shared by a small group of independent sequences
// All callers pass a constant width so GCC can unroll the lane loop
#ifdef __AVX512F__
static inline __m512 load_weights(const Weight *row, int j) {
#ifdef WEIGHT_INT8
    const Weight *g = row + j / Q8_GROUP;
    __m128i q = _mm_loadu_si128((const __m128i_u*) (g->q + j % Q8_GROUP));
    return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)), _mm512_set1_ps(g->scale));
#elif defined(WEIGHT_FP16)
    return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i_u*) (row + j)));
#else
    return _mm512_loadu_ps(row + j);
#endif
}
#endif

static inline void dot_batch(float *out, const float *x, const Weight *row,
                             int n, int d, int width) {
    float sum[8] = {0};
    int j = 0;
#if (defined(WEIGHT_FP16) || defined(WEIGHT_INT8)) && defined(__AVX512F__)
    // Widen each group of weights once and share it across the batch
    __m512 a[8] = {0}, b[8] = {0};
    for (; j + 32 <= n; j += 32) {
        __m512 w0 = load_weights(row, j), w1 = load_weights(row, j + 16);
        for (int k = 0; k < width; k++) {
            const float *p = x + (long) k * n + j;
            a[k] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(p), a[k]);
            b[k] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(p + 16), b[k]);
        }
    }
    if (j + 16 <= n) {
        __m512 w0 = load_weights(row, j);
        for (int k = 0; k < width; k++)
            a[k] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + (long) k * n + j), a[k]);
        j += 16;
    }
    for (int k = 0; k < width; k++) sum[k] = _mm512_reduce_add_ps(_mm512_add_ps(a[k], b[k]));
#endif
    for (; j < n; ++j) {
        float weight = weight_at(row, j);
        for (int k = 0; k < width; ++k)
            sum[k] += weight * x[(long)k * n + j];
    }
    for (int k = 0; k < width; ++k)
        out[(long)k * d] = sum[k];
}

// Rows [lo,hi) of W (d,n) against every sequence in X (B,n)
//
// The b loop sits inside the row loop on purpose: row i is pulled from DRAM
// once and then hit in L1 for the other B-1 sequences, so the bytes moved per
// pass are independent of B
#ifdef __AVX512F__
// X is transposed to [n][width]. Round the batch up to eight lanes, so
// each feature needs at most two loads. For 24 sequences those are one
// ZMM and one YMM. Only the last scatter can have padded lanes
static inline __attribute__((always_inline)) void feat_rows(
        float* out, const float* x, const Weight* w, int n, int d,
        int width, int rows, __m512i off, __mmask16 last) {
    const int full = width / 16;
    __m512 a[8][FEAT_GMAX] = {0};
    __m256 tail[8] = {0};
    for (int first = 0; first < n; ) {
#if defined(WEIGHT_FP16) || defined(WEIGHT_INT8)
        // Widen a small panel once instead of converting each broadcast
        enum { stride = 128 };
#ifdef WEIGHT_INT8
        _Static_assert(stride % Q8_GROUP == 0, "Weight panels must contain whole INT8 groups");
#endif
        float block[8 * stride];
        const int len = n - first < stride ? n - first : stride;
        for (int u = 0; u < rows; u++) {
            // A panel starts on a group boundary. Move the base pointer
            // once per row and keep the inner offset local to the panel
#ifdef WEIGHT_INT8
            const Weight *p = w + (long) u * weight_stride(n) + first / Q8_GROUP;
#else
            const Weight *p = w + (long) u * n + first;
#endif
            int j = 0;
            for (; j + 16 <= len; j += 16)
                _mm512_storeu_ps(block + u * stride + j, load_weights(p, j));
            for (; j < len; j++) block[u * stride + j] = weight_at(p, j);
        }
#else
        const int stride = n, len = n;
        const float *block = w;
#endif
        for (int j = 0; j < len; j++) {
            const float *p = x + (long) (first + j) * width;
            for (int g = 0; g < full; g++) {
                __m512 xv = _mm512_loadu_ps(p + 16 * g);
                for (int u = 0; u < rows; u++)
                    a[u][g] = _mm512_fmadd_ps(_mm512_set1_ps(block[j + (long) u * stride]), xv, a[u][g]);
            }
            if (width == 24) {
                __m256 xv = _mm256_loadu_ps(p + 16 * full);
                for (int u = 0; u < rows; u++) {
                    __m256 wb = _mm256_set1_ps(block[j + (long) u * stride]);
#ifdef __FMA__
                    tail[u] = _mm256_fmadd_ps(wb, xv, tail[u]);
#else
                    tail[u] = _mm256_add_ps(_mm256_mul_ps(wb, xv), tail[u]);
#endif
                }
            }
        }
        first += len;
    }
    // Output is still [B][d], with no padding between sequences
    for (int u = 0; u < rows; u++) {
        for (int g = 0; g < full; g++) {
            __mmask16 mask = (g + 1) * 16 == width ? last : 0xffff;
            _mm512_mask_i32scatter_ps(out + u + 16L * g * d, mask, off, a[u][g], 4);
        }
        if (width == 24)
            _mm512_mask_i32scatter_ps(out + u + 16L * full * d, last, off,
                                      _mm512_castps256_ps512(tail[u]), 4);
    }
}

// Both width and row count are compile-time constants in each inner loop
static inline __attribute__((always_inline)) void feat_block(
        float* xout, const float* x, const Weight* w, int n, int d,
        int lo, int hi, int width, int B) {
    __m512i off = _mm512_mullo_epi32(_mm512_set1_epi32(d),
                     _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
    int lanes = 1 + (B - 1) % 16;
    __mmask16 last = (1u << lanes) - 1;
    for (; lo + 8 <= hi; lo += 8)
        feat_rows(xout + lo, x, w + (long) lo * weight_stride(n), n, d, width, 8, off, last);
    for (; lo < hi; lo++)
        feat_rows(xout + lo, x, w + (long) lo * weight_stride(n), n, d, width, 1, off, last);
}

static void matmul_kernel_feat(float* xout, const float* x, const Weight* w,
                               int n, int d, int B, int lo, int hi) {
    if (B <= 16)      feat_block(xout, x, w, n, d, lo, hi, 16, B);
    else if (B <= 24) feat_block(xout, x, w, n, d, lo, hi, 24, B);
    else              feat_block(xout, x, w, n, d, lo, hi, 32, B);
}

// Three rows by eight sequences leave room for weights and an input
// alongside the 24 vector accumulators. The caller handles partial tiles
static inline void dot_tile(float *out, const float *x, const Weight *w,
                            int n, int d) {
    __m512 a[8] = {0}, b[8] = {0}, c[8] = {0};
    for (int j = 0; j < n; j += 16) {
        __m512 w0 = load_weights(w, j);
        __m512 w1 = load_weights(w + weight_stride(n), j);
        __m512 w2 = load_weights(w + 2L * weight_stride(n), j);
        #pragma GCC unroll 8
        for (int k = 0; k < 8; ++k) {
            __m512 v = _mm512_loadu_ps(x + (long)k*n + j);
            a[k] = _mm512_fmadd_ps(w0, v, a[k]);
            b[k] = _mm512_fmadd_ps(w1, v, b[k]);
            c[k] = _mm512_fmadd_ps(w2, v, c[k]);
        }
    }
    #pragma GCC unroll 8
    for (int k = 0; k < 8; ++k) {
        float *y = out + (long)k*d;
        y[0] = _mm512_reduce_add_ps(a[k]);
        y[1] = _mm512_reduce_add_ps(b[k]);
        y[2] = _mm512_reduce_add_ps(c[k]);
    }
}
#endif

void matmul_kernel(float* xout, const float* x, const Weight* w,
                   int n, int d, int B, int lo, int hi) {
    // Keep the compiler-vectorized FP32 loop for a single sequence
    if (B == 1) {
        for (int i = lo; i < hi; ++i) {
            const Weight *row = w + (long)i * weight_stride(n);
#if (defined(WEIGHT_FP16) || defined(WEIGHT_INT8)) && defined(__AVX512F__)
            dot_batch(xout + i, x, row, n, d, 1);
#else
            float sum = 0.0f;
            for (int j = 0; j < n; ++j) sum += weight_at(row, j) * x[j];
            xout[i] = sum;
#endif
        }
        return;
    }
#ifdef __AVX512F__
    // The feature-major path handles batches 10 through 32 upstream
    // Handle full tiles here and leave remaining rows to the general kernel
    if (B >= 8 && B % 8 == 0 && n % 16 == 0) {
        for (; lo <= hi - 3; lo += 3)
            for (int b = 0; b < B; b += 8)
                dot_tile(xout + (long)b*d + lo, x + (long)b*n,
                         w + (long)lo * weight_stride(n), n, d);
    }
#endif
    for (int i = lo; i < hi; i++) {
        const Weight* row = w + (long) i * weight_stride(n);
        // Consume groups from largest to smallest. Only one lane can remain
        int b = 0;
        for (; b <= B - 8; b += 8)
            dot_batch(xout + (long)b*d + i, x + (long)b*n, row, n, d, 8);
        if (b <= B - 4) {
            dot_batch(xout + (long)b*d + i, x + (long)b*n, row, n, d, 4);
            b += 4;
        }
        if (b <= B - 2) {
            dot_batch(xout + (long)b*d + i, x + (long)b*n, row, n, d, 2);
            b += 2;
        }
        if (b < B)
            dot_batch(xout + (long)b*d + i, x + (long)b*n, row, n, d, 1);
    }
}
#endif

#ifdef KV_FP16
static inline void cache_store(_Float16 *dst, const float *src, int n) {
    int i = 0;
#ifdef __AVX512F__
    for (; i + 16 <= n; i += 16) {
        __m256i packed = _mm512_cvtps_ph(_mm512_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256((__m256i_u*)(dst + i), packed);
    }
#endif
    for (; i < n; i++) dst[i] = (_Float16) src[i];
}
#endif

#if defined(KV_FP16) && defined(__AVX512F__)
static inline __m512 cache_load(const _Float16 *src) {
    return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i_u*)src));
}

// For 64-wide heads, convert directly into the FP32 dot products and sums
static void attn_fp16_64(float *xb, float *att, const float *q,
                         const KeyCache *kc, const ValueCache *vc, int len) {
    __m512 q0 = _mm512_loadu_ps(q),      q1 = _mm512_loadu_ps(q + 16);
    __m512 q2 = _mm512_loadu_ps(q + 32), q3 = _mm512_loadu_ps(q + 48);
    for (int s = 0; s < len; s++) {
        const KeyCache *k = kc + (long) s * 64;
        __m512 a = _mm512_mul_ps(q0, cache_load(k));
        __m512 b = _mm512_mul_ps(q1, cache_load(k + 16));
        a = _mm512_fmadd_ps(q2, cache_load(k + 32), a);
        b = _mm512_fmadd_ps(q3, cache_load(k + 48), b);
        att[s] = _mm512_reduce_add_ps(_mm512_add_ps(a, b)) * 0.125f;
    }
    softmax(att, len);
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (int s = 0; s < len; s++) {
        const ValueCache *v = vc + (long) s * 64;
        __m512 p = _mm512_set1_ps(att[s]);
        a0 = _mm512_fmadd_ps(p, cache_load(v),      a0);
        a1 = _mm512_fmadd_ps(p, cache_load(v + 16), a1);
        a2 = _mm512_fmadd_ps(p, cache_load(v + 32), a2);
        a3 = _mm512_fmadd_ps(p, cache_load(v + 48), a3);
    }
    _mm512_storeu_ps(xb,      a0);
    _mm512_storeu_ps(xb + 16, a1);
    _mm512_storeu_ps(xb + 32, a2);
    _mm512_storeu_ps(xb + 48, a3);
}
#endif

// Flat indices [lo,hi) over B * heads (sequence, head) pairs
static void attn_kernel(const Task* t, int lo, int hi) {
    int hs = t->at_head_size, kvm = t->at_kv_mul;
    int pos = t->at_pos, sl = t->at_seq_len, H = t->at_heads;
    for (int idx = lo; idx < hi; idx++) {
        int b = idx / H, h = idx % H;
        float* q   = t->at_q   + (long) b * t->at_dim + h * hs;
        float* att = t->at_att + ((long) b * H + h) * sl;
        long off = (long) b * t->at_kv_seq + t->at_loff + (long) (h / kvm) * sl * hs;
        KeyCache* kc = t->at_kc + off;
        ValueCache* vc = t->at_vc + off;
        // A worker owns all queries sharing this KV head
        if (h % kvm == 0) {
            long src = (long) b * t->at_kv_dim + (h / kvm) * hs;
#ifdef KV_FP16
            cache_store(kc + (long) pos * hs, t->at_kb + src, hs);
            cache_store(vc + (long) pos * hs, t->at_vb + src, hs);
#else
            memcpy(kc + (long) pos * hs, t->at_kb + src, hs * sizeof(float));
            memcpy(vc + (long) pos * hs, t->at_vb + src, hs * sizeof(float));
#endif
        }
#if defined(KV_FP16) && defined(__AVX512F__)
        if (hs == 64) {
            attn_fp16_64(t->at_xb + (long) b * t->at_dim + h * hs, att, q, kc, vc, pos + 1);
            continue;
        }
#endif
        for (int s = 0; s <= pos; s++) {
            const KeyCache* k = kc + (long) s * hs;
            float score = 0.0f;
            for (int i = 0; i < hs; i++) score += q[i] * k[i];
            att[s] = score / sqrtf(hs);
        }
        softmax(att, pos + 1);
        float* xb = t->at_xb + (long) b * t->at_dim + h * hs;
        memset(xb, 0, hs * sizeof(float));
        for (int s = 0; s <= pos; s++) {
            const ValueCache* v = vc + (long) s * hs;
            float a = att[s];
            for (int i = 0; i < hs; i++) xb[i] += a * v[i];
        }
    }
}

// ---- scheduling layer ------------------------------------------------------

static void mm_rows(const Task* t, const Projection* p, int lo, int hi) {
#ifdef ACT_INT8
    matmul_int8(p->out, p->w, t->mm_n, p->d, t->batch, lo, hi);
#else
#ifdef __AVX512F__
    if (t->mm_feat) {
        matmul_kernel_feat(p->out, t->mm_x, p->w, t->mm_n, p->d, t->batch, lo, hi);
        return;
    }
#endif
    matmul_kernel(p->out, t->mm_x, p->w, t->mm_n, p->d, t->batch, lo, hi);
#endif
}

static void pool_chunk(const Task* t, int id, int n) {
    if (t->kind == TASK_MATMUL && pool.dyn && n > 1) {
        // Blocks are numbered across all projections of this dispatch
        for (;;) {
            int b = atomic_fetch_add_explicit(&pool.next, 1, memory_order_relaxed), k;
            for (k = 0; k < t->mm_count; k++) {
                int nb = (t->mm_proj[k].d + pool.blk - 1) / pool.blk;
                if (b < nb) break;
                b -= nb;
            }
            if (k == t->mm_count) return;
            int lo = b * pool.blk, hi = lo + pool.blk;
            mm_rows(t, &t->mm_proj[k], lo, hi < t->mm_proj[k].d ? hi : t->mm_proj[k].d);
        }
    }
    if (t->kind == TASK_MATMUL) {
        // No projection reads another's output, so one barrier suffices
        for (int k = 0; k < t->mm_count; k++) {
            int d = t->mm_proj[k].d;
            if (pool.weighted && n == pool.nthreads) {
                // whole 8-row tiles, so no core gets a partial one
                int tiles = (d + 7) / 8;
                int lo = 8 * (int) (tiles * pool.cut[id] + 0.5), hi = 8 * (int) (tiles * pool.cut[id + 1] + 0.5);
                mm_rows(t, &t->mm_proj[k], lo < d ? lo : d, hi < d ? hi : d);
                continue;
            }
            mm_rows(t, &t->mm_proj[k], (int) ((long) d * id / n), (int) ((long) d * (id + 1) / n));
        }
    } else {
        // Never split the queries that consume the same cache entry
        int group = t->at_kv_mul;
        int total = t->batch * (t->at_heads / group);
        int lo = (int) ((long) total * id / n), hi = (int) ((long) total * (id + 1) / n);
        attn_kernel(t, lo * group, hi * group);
    }
}

static void* pool_worker(void* arg) {
    int id = *(int*) arg;
    pool_bind(id);
    unsigned seen = 0;
    for (;;) {
        unsigned g;
        for (int w = 0;; w++) {
            g = atomic_load_explicit(&pool.gen, memory_order_acquire);
            if (g != seen) break;
            if (atomic_load_explicit(&pool.stop, memory_order_relaxed)) return NULL;
            if (w < pool.spins) { POOL_PAUSE(); continue; }
            if (w < pool.spins + 64) { sched_yield(); continue; }
            atomic_fetch_add_explicit(&pool.sleepers, 1, memory_order_seq_cst);
            if (atomic_load_explicit(&pool.gen, memory_order_acquire) == seen) {
                futex_op(&pool.gen, FUTEX_WAIT_PRIVATE, seen);
            }
            atomic_fetch_sub_explicit(&pool.sleepers, 1, memory_order_seq_cst);
        }
        seen = g;
        pool_chunk(&pool.task, id, pool.nthreads);
        atomic_fetch_add_explicit(&pool.done, 1, memory_order_release);
    }
    return NULL;
}

static void pool_init(void) {
    int ncpu = (int) sysconf(_SC_NPROCESSORS_ONLN);
    int n = pool_smt_active() && ncpu > 1 ? ncpu / 2 : ncpu;   // physical cores
    const char* e = getenv("POOL_THREADS");
    if (e) n = atoi(e);
    if (n < 1) n = 1;
    if (n > POOL_MAX) n = POOL_MAX;
    pool.nthreads = n;
    atomic_store(&pool.gen, 0);
    atomic_store(&pool.done, 0);
    atomic_store(&pool.sleepers, 0);
    atomic_store(&pool.stop, 0);
    const char* sp = getenv("POOL_SPINS");
    pool.spins = sp ? atoi(sp) : 0;
    if (pool.spins < 0) pool.spins = 0;
    const char* sc = getenv("POOL_SCHED");
    pool.dyn = sc && strcmp(sc, "dynamic") == 0;
    // default: weighted; POOL_SCHED=static gives n equal ranges
    pool.weighted = !pool.dyn && !(sc && strcmp(sc, "static") == 0);
    if (pool.weighted) {
        // weight = the bound CPU's cpuinfo_max_freq; equal weights if unreadable
        int ncpu = (int) sysconf(_SC_NPROCESSORS_ONLN);
        double sum = 0, wgt[POOL_MAX];
        for (int i = 0; i < n; i++) {
            char path[96];
            snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq",
                     pool_cpu_for(i, ncpu > 0 ? ncpu : 1, pool_smt_active()));
            long khz = 0;
            FILE* f = fopen(path, "r");
            if (f) { if (fscanf(f, "%ld", &khz) != 1) khz = 0; fclose(f); }
            wgt[i] = khz > 0 ? (double) khz : 1.0;
            sum += wgt[i];
        }
        pool.cut[0] = 0;
        for (int i = 0; i < n; i++) pool.cut[i + 1] = pool.cut[i] + wgt[i] / sum;
        pool.cut[n] = 1.0;
        if (getenv("POOL_VERBOSE"))
            for (int i = 0; i < n; i++) fprintf(stderr, "pool weight %d: %.0f\n", i, wgt[i]);
    }
    const char* bl = getenv("POOL_BLOCK");
    pool.blk = bl ? atoi(bl) : 16;                      // two 8-row tiles
    if (pool.blk < 1) pool.blk = 16;
    pool_bind(0);
    for (int i = 1; i < n; i++) {
        pool.wid[i] = i;
        pthread_create(&pool.tid[i], NULL, pool_worker, &pool.wid[i]);
    }
    pool.inited = 1;
}

static void pool_dispatch(void) {
    if (!pool.inited) pool_init();
    int n = pool.nthreads;
    if (n == 1) { pool_chunk(&pool.task, 0, 1); return; }
    atomic_store_explicit(&pool.done, 0, memory_order_relaxed);
    atomic_store_explicit(&pool.next, 0, memory_order_relaxed);   // published by the gen bump
    atomic_fetch_add_explicit(&pool.gen, 1, memory_order_release);
    if (atomic_load_explicit(&pool.sleepers, memory_order_seq_cst) > 0) {
        futex_op(&pool.gen, FUTEX_WAKE_PRIVATE, INT_MAX);
    }
    pool_chunk(&pool.task, 0, n);                       // caller takes chunk 0
    for (int w = 0; atomic_load_explicit(&pool.done, memory_order_acquire) != n - 1; w++) {
        if (w < pool.spins) POOL_PAUSE(); else sched_yield();
    }
}

#if defined(__AVX512F__) && !defined(ACT_INT8)
// Scratch for the feature-major path, grown on demand and shared by the pool
static float *g_xf;
static long g_xf_n;
static void fit(float** buf, long* have, long want) {
    if (*have >= want) return;
    free(*buf);
    *buf = aligned_alloc(64, (size_t) want * sizeof(float));
    if (!*buf) { fprintf(stderr, "scratch alloc failed\n"); exit(EXIT_FAILURE); }
    *have = want;
}
#endif

// All projections in this call read the same immutable input
static void matmul_group(const float *x, int n, int B, const Projection *proj, int count) {
    pool.task.kind = TASK_MATMUL;
    pool.task.batch = B;
    pool.task.mm_n = n;
#ifdef ACT_INT8
    pack_activations(x, n, B);
#else
    pool.task.mm_feat = 0;
#ifdef __AVX512F__
    // At 8 and 9 sequences the row kernel avoids the transpose at similar or lower cost
    if (B >= 10 && B <= 32) {
        int width = (B + 7) & ~7;
        // aligned_alloc needs a multiple of 64 bytes, even when n is odd
        fit(&g_xf, &g_xf_n, ((long) n * width + 15) & ~15L);
        // Keep the full-width transpose free of per-feature padding checks
        if (width == B) {
            for (int j = 0; j < n; j++)
                for (int b = 0; b < B; b++) g_xf[(long) j * B + b] = x[(long) b * n + j];
        } else {
            for (int j = 0; j < n; j++) {
                float *dst = g_xf + (long) j * width;
                for (int b = 0; b < B; b++) dst[b] = x[(long) b * n + j];
                for (int b = B; b < width; b++) dst[b] = 0.0f;
            }
        }
        pool.task.mm_feat = 1;
        x = g_xf;
    }
#endif
    pool.task.mm_x = x;
#endif
    // Dispatch waits for all workers before the caller's descriptors expire
    pool.task.mm_proj = proj;
    pool.task.mm_count = count;
    pool_dispatch();
}

void matmul(float* xout, float* x, const Weight* w, int n, int d, int B) {
    const Projection single = {xout, w, d};
    matmul_group(x, n, B, &single, 1);
}

float* forward_batch(Transformer* transformer, int* tokens, int pos, int B) {

    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;
    int stride = weight_stride(dim);
    long kv_seq = (long) p->n_layers * p->seq_len * kv_dim;   // per-sequence cache

    for (int b = 0; b < B; b++) {
        const Weight *embedding = w->token_embedding_table + (long) tokens[b] * stride;
#if defined(WEIGHT_FP16) || defined(QUANT_WEIGHTS)
        for (int i = 0; i < dim; i++) s->x[(long) b * dim + i] = weight_at(embedding, i);
#else
        memcpy(s->x + (long) b * dim, embedding, dim * sizeof(float));
#endif
    }

    for (unsigned long long l = 0; l < p->n_layers; l++) {

        for (int b = 0; b < B; b++) {
            rmsnorm(s->xb + (long) b * dim, s->x + (long) b * dim,
                    w->rms_att_weight + l * dim, dim);
        }

        // q, k, v for every sequence at once; k and v land in staging buffers
        // until RoPE has rotated the keys for this position
        const Projection qkv[] = {
            {s->q,  w->wq + l * dim * stride,    dim},
            {s->kb, w->wk + l * kv_dim * stride, kv_dim},
            {s->vb, w->wv + l * kv_dim * stride, kv_dim},
        };
        matmul_group(s->xb, dim, B, qkv, 3);

        long loff = (long) l * p->seq_len * kv_dim;

        // Rotate q and the staged keys before writing the cache. The angle
        // depends only on pos and i % head_size, so there are head_size/2 of them
        int nang = head_size / 2;
        float fcr[nang], fci[nang];
        for (int a = 0; a < nang; a++) {
            float freq = 1.0f / powf(10000.0f, (2 * a) / (float) head_size);
            float val = pos * freq;
            fcr[a] = cosf(val);
            fci[a] = sinf(val);
        }
        for (int b = 0; b < B; b++) {
            float* qb = s->q + (long) b * dim;
            float* kc = s->kb + (long) b * kv_dim;
            for (int i = 0; i < dim; i += 2) {
                int a = (i % head_size) / 2;
                int rotn = i < kv_dim ? 2 : 1;
                for (int v = 0; v < rotn; v++) {
                    float* vec = v == 0 ? qb : kc;
                    float v0 = vec[i], v1 = vec[i + 1];
                    vec[i]     = v0 * fcr[a] - v1 * fci[a];
                    vec[i + 1] = v0 * fci[a] + v1 * fcr[a];
                }
            }
        }

        // Assign each KV head and all its queries to one worker
        pool.task.kind = TASK_ATTN;
        pool.task.batch = B;
        pool.task.at_q = s->q;  pool.task.at_att = s->att;  pool.task.at_xb = s->xb;
        pool.task.at_kc = s->key_cache;  pool.task.at_vc = s->value_cache;
        pool.task.at_kb = s->kb;         pool.task.at_vb = s->vb;
        pool.task.at_head_size = head_size;  pool.task.at_seq_len = p->seq_len;
        pool.task.at_kv_dim = kv_dim;  pool.task.at_kv_mul = kv_mul;
        pool.task.at_pos = pos;  pool.task.at_heads = p->n_heads;
        pool.task.at_dim = dim;  pool.task.at_kv_seq = kv_seq;  pool.task.at_loff = loff;
        pool_dispatch();

        matmul(s->xb2, s->xb, w->wo + l * dim * stride, dim, dim, B);
        for (long i = 0; i < (long) B * dim; i++) s->x[i] += s->xb2[i];

        for (int b = 0; b < B; b++) {
            rmsnorm(s->xb + (long) b * dim, s->x + (long) b * dim,
                    w->rms_ffn_weight + l * dim, dim);
        }

        const Projection ffn[] = {
            {s->hb,  w->w1 + l * hidden_dim * stride, hidden_dim},
            {s->hb2, w->w3 + l * hidden_dim * stride, hidden_dim},
        };
        matmul_group(s->xb, dim, B, ffn, 2);
        for (long i = 0; i < (long) B * hidden_dim; i++) {
            float val = s->hb[i];
            val *= (1.0f / (1.0f + expf(-val)));      // SwiGLU
            s->hb[i] = val * s->hb2[i];
        }
        matmul(s->xb, s->hb, w->w2 + l * dim * weight_stride(hidden_dim), hidden_dim, dim, B);
        for (long i = 0; i < (long) B * dim; i++) s->x[i] += s->xb[i];
    }

    for (int b = 0; b < B; b++) {
        rmsnorm(s->x + (long) b * dim, s->x + (long) b * dim, w->rms_final_weight, dim);
    }
    matmul(s->logits, s->x, w->wcls, dim, p->vocab_size, B);
    return s->logits;
}

#endif // USE_CUDA

// single-sequence path, kept so chat() and the tests still work
float* forward(Transformer* transformer, int token, int pos) {
    int t = token;
    return forward_batch(transformer, &t, pos, 1);
}

// ----------------------------------------------------------------------------
// The Byte Pair Encoding (BPE) Tokenizer that translates strings <-> tokens

typedef struct {
    char *str;
    int id;
} TokenIndex;

typedef struct {
    char** vocab;
    float* vocab_scores;
    TokenIndex *sorted_vocab;
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512]; // stores all single-byte strings
} Tokenizer;

int compare_tokens(const void *a, const void *b) {
    return strcmp(((TokenIndex*)a)->str, ((TokenIndex*)b)->str);
}

void build_tokenizer(Tokenizer* t, char* tokenizer_path, int vocab_size) {
    // i should have written the vocab_size into the tokenizer file... sigh
    t->vocab_size = vocab_size;
    // malloc space to hold the scores and the strings
    t->vocab = (char**)malloc(vocab_size * sizeof(char*));
    t->vocab_scores = (float*)malloc(vocab_size * sizeof(float));
    t->sorted_vocab = NULL; // initialized lazily
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    // read in the file
    FILE *file = fopen(tokenizer_path, "rb");
    if (!file) { fprintf(stderr, "couldn't load %s\n", tokenizer_path); exit(EXIT_FAILURE); }
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
    int len;
    for (int i = 0; i < vocab_size; i++) {
        if (fread(t->vocab_scores + i, sizeof(float), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE);}
        if (fread(&len, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        t->vocab[i] = (char *)malloc(len + 1);
        if (fread(t->vocab[i], len, 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        t->vocab[i][len] = '\0'; // add the string terminating token
    }
    fclose(file);
}

void free_tokenizer(Tokenizer* t) {
    for (int i = 0; i < t->vocab_size; i++) { free(t->vocab[i]); }
    free(t->vocab);
    free(t->vocab_scores);
    free(t->sorted_vocab);
}

char* decode(Tokenizer* t, int prev_token, int token) {
    char *piece = t->vocab[token];
    // following BOS (1) token, sentencepiece decoder strips any leading whitespace (see PR #89)
    if (prev_token == 1 && piece[0] == ' ') { piece++; }
    // careful, some tokens designate raw bytes, and look like e.g. '<0x01>'
    // parse this and convert and return the actual byte
    unsigned char byte_val;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        piece = (char*)t->byte_pieces + byte_val * 2;
    }
    return piece;
}

void safe_printf(char *piece) {
    // piece might be a raw byte token, and we only want to print printable chars or whitespace
    // because some of the other bytes can be various control codes, backspace, etc.
    if (piece == NULL) { return; }
    if (piece[0] == '\0') { return; }
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) {
            return; // bad byte, don't print it
        }
    }
    printf("%s", piece);
}

int str_lookup(char *str, TokenIndex *sorted_vocab, int vocab_size) {
    // efficiently find the perfect match for str in vocab, return its index or -1 if not found
    TokenIndex tok = { .str = str }; // acts as the key to search for
    TokenIndex *res = bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

void encode(Tokenizer* t, char *text, int8_t bos, int8_t eos, int *tokens, int *n_tokens) {
    // encode the string text (input) into an upper-bound preallocated tokens[] array
    // bos != 0 means prepend the BOS token (=1), eos != 0 means append the EOS token (=2)
    if (text == NULL) { fprintf(stderr, "cannot encode NULL text\n"); exit(EXIT_FAILURE); }

    if (t->sorted_vocab == NULL) {
        // lazily malloc and sort the vocabulary
        t->sorted_vocab = malloc(t->vocab_size * sizeof(TokenIndex));
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    // create a temporary buffer that will store merge candidates of always two consecutive tokens
    // *2 for concat, +1 for null terminator +2 for UTF8 (in case max_token_length is 1)
    char* str_buffer = malloc((t->max_token_length*2 +1 +2) * sizeof(char));
    size_t str_len = 0;

    // start at 0 tokens
    *n_tokens = 0;

    // add optional BOS (=1) token, if desired
    if (bos) tokens[(*n_tokens)++] = 1;

    // add_dummy_prefix is true by default
    // so prepend a dummy prefix token to the input string, but only if text != ""
    // TODO: pretty sure this isn't correct in the general case but I don't have the
    // energy to read more of the sentencepiece code to figure out what it's doing
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        tokens[(*n_tokens)++] = dummy_prefix;
    }

    // Okay UTF-8 time. This will get messy. Here is the reference from Wikipedia:
    // Code point ↔ UTF-8 conversion
    // First code point	Last code point	Byte 1	Byte 2	Byte 3	Byte 4
    // U+0000	U+007F	    0xxxxxxx
    // U+0080	U+07FF	    110xxxxx	10xxxxxx
    // U+0800	U+FFFF	    1110xxxx	10xxxxxx	10xxxxxx
    // U+10000	U+10FFFF    11110xxx	10xxxxxx	10xxxxxx	10xxxxxx

    // process the raw (UTF-8) byte sequence of the input string
    for (char *c = text; *c != '\0'; c++) {

        // reset buffer if the current byte is ASCII or a leading byte
        // 0xC0 is 11000000, so (*c & 0xC0) keeps the first 2 bits and zeros the rest
        // 0x80 is 10000000
        // in UTF-8, all continuation bytes start with "10" in first two bits
        // so in English this is: "if this byte is not a continuation byte"
        if ((*c & 0xC0) != 0x80) {
            // this byte must be either a leading byte (11...) or an ASCII char (0x...)
            // => reset our location, as we're starting a new UTF-8 codepoint
            str_len = 0;
        }

        // append the current byte to the buffer
        str_buffer[str_len++] = *c; // ++ is post-increment, incremented after this line
        str_buffer[str_len] = '\0';

        // while the next character is a continuation byte, continue appending
        // but if there are too many of them, just stop to avoid overruning str_buffer size.
        if ((*(c+1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }

        // ok c+1 is not a continuation byte, so we've read in a full codepoint
        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);

        if (id != -1) {
            // we found this codepoint in vocab, add it as a token
            tokens[(*n_tokens)++] = id;
        } else {
            // byte_fallback encoding: just encode each byte as a token
            // +3 is here because the first 3 vocab elements are <unk>, <s>, </s>
            // so the individual bytes only start at index 3
            for (int i=0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
            }
        }
        str_len = 0; // protect against a sequence of stray UTF8 continuation bytes
    }

    // merge the best consecutive pair each iteration, according the scores in vocab_scores
    while (1) {
        float best_score = -1e10;
        int best_id = -1;
        int best_idx = -1;

        for (int i=0; i < (*n_tokens-1); i++) {
            // check if we can merge the pair (tokens[i], tokens[i+1])
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i+1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                // this merge pair exists in vocab! record its score and position
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }

        if (best_idx == -1) {
            break; // we couldn't find any more pairs to merge, so we're done
        }

        // merge the consecutive pair (best_idx, best_idx+1) into new token best_id
        tokens[best_idx] = best_id;
        // delete token at position best_idx+1, shift the entire sequence back 1
        for (int i = best_idx+1; i < (*n_tokens-1); i++) {
            tokens[i] = tokens[i+1];
        }
        (*n_tokens)--; // token length decreased
    }

    // add optional EOS (=2) token, if desired
    if (eos) tokens[(*n_tokens)++] = 2;

    free(str_buffer);
}

// ----------------------------------------------------------------------------
// The Sampler, which takes logits and returns a sampled token
// sampling can be done in a few ways: greedy argmax, sampling, top-p sampling

typedef struct {
    float prob;
    int index;
} ProbIndex; // struct used when sorting probabilities during top-p sampling

typedef struct {
    int vocab_size;
    ProbIndex* probindex; // buffer used in top-p sampling
    float temperature;
    float topp;
    unsigned long long rng_state;
} Sampler;

int sample_argmax(float* probabilities, int n) {
    // return the index that has the highest probability
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

int sample_mult(float* probabilities, int n, float coin) {
    // sample index from probabilities (they must sum to 1!)
    // coin is a random number in [0, 1), usually from random_f32()
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf) {
            return i;
        }
    }
    return n - 1; // in case of rounding errors
}

int compare(const void* a, const void* b) {
    ProbIndex* a_ = (ProbIndex*) a;
    ProbIndex* b_ = (ProbIndex*) b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

int sample_topp(float* probabilities, int n, float topp, ProbIndex* probindex, float coin) {
    // top-p sampling (or "nucleus sampling") samples from the smallest set of
    // tokens that exceed probability topp. This way we never sample tokens that
    // have very low probabilities and are less likely to go "off the rails".
    // coin is a random number in [0, 1), usually from random_f32()

    int n0 = 0;
    // quicksort indices in descending order of probabilities
    // values smaller than (1 - topp) / (n - 1) cannot be part of the result
    // so for efficiency we crop these out as candidates before sorting
    const float cutoff = (1.0f - topp) / (n - 1);
    for (int i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob = probabilities[i];
            n0++;
        }
    }
    qsort(probindex, n0, sizeof(ProbIndex), compare);

    // truncate the list where cumulative probability exceeds topp
    float cumulative_prob = 0.0f;
    int last_idx = n0 - 1; // in case of rounding errors consider all elements
    for (int i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) {
            last_idx = i;
            break; // we've exceeded topp by including last_idx
        }
    }

    // sample from the truncated list
    float r = coin * cumulative_prob;
    float cdf = 0.0f;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) {
            return probindex[i].index;
        }
    }
    return probindex[last_idx].index; // in case of rounding errors
}

void build_sampler(Sampler* sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed) {
    sampler->vocab_size = vocab_size;
    sampler->temperature = temperature;
    sampler->topp = topp;
    sampler->rng_state = rng_seed;
    // buffer only used with nucleus sampling; may not need but it's ~small
    sampler->probindex = malloc(sampler->vocab_size * sizeof(ProbIndex));
}

void free_sampler(Sampler* sampler) {
    free(sampler->probindex);
}

unsigned int random_u32(unsigned long long *state) {
    // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
float random_f32(unsigned long long *state) { // random float32 in [0,1)
    return (random_u32(state) >> 8) / 16777216.0f;
}

int sample(Sampler* sampler, float* logits) {
    // sample the token given the logits and some hyperparameters
    int next;
    if (sampler->temperature == 0.0f) {
        // greedy argmax sampling: take the token with the highest probability
        next = sample_argmax(logits, sampler->vocab_size);
    } else {
        // apply the temperature to the logits
        for (int q=0; q<sampler->vocab_size; q++) { logits[q] /= sampler->temperature; }
        // apply softmax to the logits to get the probabilities for next token
        softmax(logits, sampler->vocab_size);
        // flip a (float) coin (this is our source of entropy for sampling)
        float coin = random_f32(&sampler->rng_state);
        // we sample from this distribution to get the next token
        if (sampler->topp <= 0 || sampler->topp >= 1) {
            // simply sample from the predicted probability distribution
            next = sample_mult(logits, sampler->vocab_size, coin);
        } else {
            // top-p (nucleus) sampling, clamping the least likely tokens to zero
            next = sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
        }
    }
    return next;
}

// ----------------------------------------------------------------------------
// utilities: time

long time_in_ms() {
    // return time in milliseconds, for benchmarking the model speed
    struct timespec time;
    clock_gettime(CLOCK_REALTIME, &time);
    return time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

// ----------------------------------------------------------------------------
// generation loop

// A nonnegative forced token advances the prompt without consuming an RNG draw.
static void decode_step(Transformer *transformer, Sampler *sampler, int *tokens,
                        int pos, int B, int forced, int *next) {
    int vocab = transformer->config.vocab_size;
#ifdef USE_CUDA
    if (sampler->temperature == 0.0f) {
        RunState *s = &transformer->state;
        forward_device(transformer, tokens, pos, B);
        if (forced < 0) {
            // The embedding kernel has consumed the input IDs on this stream
            gpu_argmax(s->tokens, s->logits, vocab, B);
            gpu_download(next, s->tokens, (size_t)B * sizeof(int));
            return;
        }
        // Keep step timing synchronous without copying unused prompt logits
        gpu_wait();
    } else
#endif
    {
        float *logits = forward_batch(transformer, tokens, pos, B);
        if (forced < 0) {
            for (int b = 0; b < B; b++)
                next[b] = sample(sampler, logits + (size_t)b * vocab);
            return;
        }
    }
    for (int b = 0; b < B; b++) next[b] = forced;
}

void generate(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler, char *prompt, int steps) {
    char *empty_prompt = "";
    if (prompt == NULL) { prompt = empty_prompt; }

    // encode the (string) prompt into tokens sequence
    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc((strlen(prompt)+3) * sizeof(int)); // +3 for '\0', ?BOS, ?EOS
    encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
    if (num_prompt_tokens < 1) {
        fprintf(stderr, "something is wrong, expected at least 1 prompt token\n");
        exit(EXIT_FAILURE);
    }

    // start the main loop
    long start = 0;  // used to time our code, only initialized after first iteration
    int next;        // will store the next token in the sequence
    int token = prompt_tokens[0]; // kick off with the first token in the prompt
    int pos = 0;     // position in the sequence
    while (pos < steps) {

        int forced = pos < num_prompt_tokens - 1 ? prompt_tokens[pos + 1] : -1;
        decode_step(transformer, sampler, &token, pos, 1, forced, &next);
        pos++;

        // data-dependent terminating condition: the BOS (=1) token delimits sequences
        if (next == 1) { break; }

        // print the token as string, decode it with the Tokenizer object
        char* piece = decode(tokenizer, token, next);
        safe_printf(piece); // same as printf("%s", piece), but skips "unsafe" bytes
        fflush(stdout);
        token = next;

        // init the timer here because the first iteration can be slower
        if (start == 0) { start = time_in_ms(); }
    }
    printf("\n");

    // report achieved tok/s (pos-1 because the timer starts after first iteration)
    if (pos > 1) {
        long end = time_in_ms();
        fprintf(stderr, "achieved tok/s: %f\n", (pos-1) / (double)(end-start)*1000);
    }

    free(prompt_tokens);
}

void read_stdin(const char* guide, char* buffer, size_t bufsize) {
    // read a line from stdin, up to but not including \n
    printf("%s", guide);
    if (fgets(buffer, bufsize, stdin) != NULL) {
        size_t len = strlen(buffer);
        if (len > 0 && buffer[len - 1] == '\n') {
            buffer[len - 1] = '\0'; // strip newline
        }
    }
}

// ----------------------------------------------------------------------------
// chat loop
// I manually inspected the tokens for a few chat conversations compared to
// python reference and that seemed ok, but this was not thoroughly tested and
// is not safely implemented, it's more a proof of concept atm.

void generate_batch(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler,
                    char *prompt, int steps, int B) {
    char *empty_prompt = "";
    if (prompt == NULL) { prompt = empty_prompt; }

    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc((strlen(prompt)+3) * sizeof(int));
    encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
    if (num_prompt_tokens < 1) {
        fprintf(stderr, "something is wrong, expected at least 1 prompt token\n");
        exit(EXIT_FAILURE);
    }

    int* token = (int*)malloc(B * sizeof(int));
    int* next  = (int*)malloc(B * sizeof(int));
    for (int b = 0; b < B; b++) token[b] = prompt_tokens[0];

    par_sync();

    // DEMO_STREAM=1: print every sequence's pieces as "<b>\t<piece>" lines
    // (newline and tab escaped) for bench/viewer.py, and keep going until
    // every sequence has ended. Off by default; the benchmark path is unchanged
    if (getenv("DEMO_STREAM")) {
        char* done = calloc(B, 1);
        int left = B;
        long t0 = time_in_ms();
        int pos = 0;
        while (pos < steps && left > 0) {
            int forced = pos < num_prompt_tokens - 1 ? prompt_tokens[pos + 1] : -1;
            decode_step(transformer, sampler, token, pos, B, forced, next);
            pos++;
            for (int b = 0; b < B; b++) {
                if (done[b]) continue;
                if (next[b] == 1) { done[b] = 1; left--; printf("%d\t\x04\n", b); continue; }
                char* piece = decode(tokenizer, token[b], next[b]);
                printf("%d\t", b);
                for (char* c = piece; *c; c++) {
                    unsigned char u = *c;
                    if (c == piece && c[1] == '\0' && !(isprint(u) || isspace(u))) break;
                    if (*c == '\n') fputs("\\n", stdout);
                    else if (*c == '\t') fputs(" ", stdout);
                    else if (*c == '\\') fputs("\\\\", stdout);
                    else putchar(*c);
                }
                putchar('\n');
                token[b] = next[b];
            }
            fflush(stdout);
        }
        fprintf(stderr, "demo: %d sequences, %d steps, %.2f s\n", B, pos, (time_in_ms() - t0) / 1000.0);
        free(done); free(prompt_tokens); free(token); free(next);
        return;
    }

    long start = 0;
    int pos = 0;
    int diverged = 0;
    while (pos < steps) {
        int forced = pos < num_prompt_tokens - 1 ? prompt_tokens[pos + 1] : -1;
        decode_step(transformer, sampler, token, pos, B, forced, next);
        // Only greedy decoding requires identical tokens for the shared prompt
        if (sampler->temperature == 0.0f) {
            for (int b = 1; b < B; b++) if (next[b] != next[0]) diverged = 1;
        }

        pos++;
        if (next[0] == 1) { break; }

        char* piece = decode(tokenizer, token[0], next[0]);
        safe_printf(piece);
        fflush(stdout);
        for (int b = 0; b < B; b++) token[b] = next[b];

        if (start == 0) { start = time_in_ms(); }
    }
    printf("\n");

    if (pos > 1) {
        long end = time_in_ms();
        double secs = (end - start) / 1000.0;
        double agg = B * (pos - 1) / secs;
        if (par_size == 1) {
            fprintf(stderr, "achieved tok/s: %f\n", (pos - 1) / secs);
            fprintf(stderr, "batch=%d aggregate tok/s: %f\n", B, agg);
        }
        par_report(agg, B);
    }
    if (diverged) fprintf(stderr, "WARNING: sequences diverged, batching is wrong\n");

    free(prompt_tokens); free(token); free(next);
}

void chat(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler,
          char *cli_user_prompt, char *cli_system_prompt, int steps) {

    // buffers for reading the system prompt and user prompt from stdin
    // you'll notice they are soomewhat haphazardly and unsafely set atm
    char system_prompt[512];
    char user_prompt[512];
    char rendered_prompt[1152];
    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc(1152 * sizeof(int));
    int user_idx;

    // start the main loop
    int8_t user_turn = 1; // user starts
    int next;        // will store the next token in the sequence
    int token;       // stores the current token to feed into the transformer
    int prev_token;
    int pos = 0;     // position in the sequence
    while (pos < steps) {

        // when it is the user's turn to contribute tokens to the dialog...
        if (user_turn) {
            // get the (optional) system prompt at position 0
            if (pos == 0) {
                // at position 0, the user can also contribute a system prompt
                if (cli_system_prompt == NULL) {
                    // system prompt was not passed in, attempt to get it from stdin
                    read_stdin("Enter system prompt (optional): ", system_prompt, sizeof(system_prompt));
                } else {
                    // system prompt was passed in, use it
                    strcpy(system_prompt, cli_system_prompt);
                }
            }
            // get the user prompt
            if (pos == 0 && cli_user_prompt != NULL) {
                // user prompt for position 0 was passed in, use it
                strcpy(user_prompt, cli_user_prompt);
            } else {
                // otherwise get user prompt from stdin
                read_stdin("User: ", user_prompt, sizeof(user_prompt));
            }
            // render user/system prompts into the Llama 2 Chat schema
            if (pos == 0 && system_prompt[0] != '\0') {
                char system_template[] = "[INST] <<SYS>>\n%s\n<</SYS>>\n\n%s [/INST]";
                sprintf(rendered_prompt, system_template, system_prompt, user_prompt);
            } else {
                char user_template[] = "[INST] %s [/INST]";
                sprintf(rendered_prompt, user_template, user_prompt);
            }
            // encode the rendered prompt into tokens
            encode(tokenizer, rendered_prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
            user_idx = 0; // reset the user index
            user_turn = 0;
            printf("Assistant: ");
        }

        // determine the token to pass into the transformer next
        if (user_idx < num_prompt_tokens) {
            // if we are still processing the input prompt, force the next prompt token
            token = prompt_tokens[user_idx++];
        } else {
            // otherwise use the next token sampled from previous turn
            token = next;
        }
        // EOS (=2) token ends the Assistant turn
        if (token == 2) { user_turn = 1; }

        decode_step(transformer, sampler, &token, pos, 1, -1, &next);
        pos++;

        if (user_idx >= num_prompt_tokens && next != 2) {
            // the Assistant is responding, so print its output
            char* piece = decode(tokenizer, token, next);
            safe_printf(piece); // same as printf("%s", piece), but skips "unsafe" bytes
            fflush(stdout);
        }
        if (next == 2) { printf("\n"); }
    }
    printf("\n");
    free(prompt_tokens);
}


// ----------------------------------------------------------------------------
// CLI, include only if not testing
#ifndef TESTING

void error_usage() {
    fprintf(stderr, "Usage:   run <checkpoint> [options]\n");
    fprintf(stderr, "  -b <int> batch size, sequences decoded in lockstep, default 1\n");
    fprintf(stderr, "Example: run model.bin -n 256 -i \"Once upon a time\"\n");
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  -t <float>  temperature in [0,inf], default 1.0\n");
    fprintf(stderr, "  -p <float>  p value in top-p (nucleus) sampling in [0,1] default 0.9\n");
    fprintf(stderr, "  -s <int>    random seed, default time(NULL)\n");
    fprintf(stderr, "  -n <int>    number of steps to run for, default 256. 0 = max_seq_len\n");
    fprintf(stderr, "  -i <string> input prompt\n");
    fprintf(stderr, "  -z <string> optional path to custom tokenizer\n");
    fprintf(stderr, "  -m <string> mode: generate|chat, default: generate\n");
    fprintf(stderr, "  -y <string> (optional) system prompt in chat mode\n");
    exit(EXIT_FAILURE);
}

int main(int argc, char *argv[]) {
    par_init(&argc, &argv);

    // default parameters
    char *checkpoint_path = NULL;  // e.g. out/model.bin
    char *tokenizer_path = "tokenizer.bin";
    float temperature = 1.0f;   // 0.0 = greedy deterministic. 1.0 = original. don't set higher
    float topp = 0.9f;          // top-p in nucleus sampling. 1.0 = off. 0.9 works well, but slower
    int steps = 256;            // number of steps to run for
    char *prompt = NULL;        // prompt string
    unsigned long long rng_seed = 0; // seed rng with time by default
    char *mode = "generate";    // generate|chat
    char *system_prompt = NULL; // the (optional) system prompt to use in chat mode

    // poor man's C argparse so we can override the defaults above from the command line
    if (argc >= 2) { checkpoint_path = argv[1]; } else { error_usage(); }
    for (int i = 2; i < argc; i+=2) {
        // do some basic validation
        if (i + 1 >= argc) { error_usage(); } // must have arg after flag
        if (argv[i][0] != '-') { error_usage(); } // must start with dash
        if (strlen(argv[i]) != 2) { error_usage(); } // must be -x (one dash, one letter)
        // read in the args
        if (argv[i][1] == 't') { temperature = atof(argv[i + 1]); }
        else if (argv[i][1] == 'p') { topp = atof(argv[i + 1]); }
        else if (argv[i][1] == 's') { rng_seed = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'n') { steps = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'i') { prompt = argv[i + 1]; }
        else if (argv[i][1] == 'b') { g_batch = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'z') { tokenizer_path = argv[i + 1]; }
        else if (argv[i][1] == 'm') { mode = argv[i + 1]; }
        else if (argv[i][1] == 'y') { system_prompt = argv[i + 1]; }
        else { error_usage(); }
    }

    // parameter validation/overrides
    if (rng_seed <= 0) rng_seed = (unsigned int)time(NULL);
    rng_seed += par_rank;                // each rank decodes different sequences
    if (temperature < 0.0) temperature = 0.0;
    if (topp < 0.0 || 1.0 < topp) topp = 0.9;
    if (steps < 0) steps = 0;

    // build the Transformer via the model .bin file
    Transformer transformer;
    if (par_rank != 0 && !freopen("/dev/null", "w", stdout)) {
        perror("freopen"); exit(EXIT_FAILURE);
    }
    build_transformer(&transformer, checkpoint_path);
    if (steps == 0 || steps > transformer.config.seq_len) steps = transformer.config.seq_len; // override to ~max length

    // build the Tokenizer via the tokenizer .bin file
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, tokenizer_path, transformer.config.vocab_size);

    // build the Sampler
    Sampler sampler;
    build_sampler(&sampler, transformer.config.vocab_size, temperature, topp, rng_seed);

    // run!
    if (strcmp(mode, "generate") == 0) {
        generate_batch(&transformer, &tokenizer, &sampler, prompt, steps, g_batch);
    } else if (strcmp(mode, "chat") == 0) {
        chat(&transformer, &tokenizer, &sampler, prompt, system_prompt, steps);
    } else {
        fprintf(stderr, "unknown mode: %s\n", mode);
        error_usage();
    }

    // memory and file handles cleanup
    par_finish();
    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);
    return 0;
}
#endif
