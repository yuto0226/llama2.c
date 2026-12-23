// Compute ceiling for the slides: FMA throughput with independent chains,
// scalar and AVX-512, so the measured GFLOP/s of each version can be put next
// to what the cores can do. Build: gcc -O2 -march=native -fopenmp bench/peak.c
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// 12 independent chains in named registers cover FMA latency x pipes; an
// array would be kept in memory and measure store-to-load latency instead
#define CHAINS(OP) OP(0) OP(1) OP(2) OP(3) OP(4) OP(5) OP(6) OP(7) OP(8) OP(9) OP(10) OP(11)

__attribute__((noipa)) static float scalar_fma(long n, float x, float y) {
#define S_INIT(k) float a##k = 1.0f + k * 1e-3f;
#define S_STEP(k) a##k = fmaf(a##k, x, y);
#define S_SUM(k) s += a##k;
    CHAINS(S_INIT)
    for (long i = 0; i < n; i++) { CHAINS(S_STEP) }
    float s = 0; CHAINS(S_SUM)
    return s;
}

__attribute__((noipa)) static float vec_fma(long n, float x, float y) {
    __m512 vx = _mm512_set1_ps(x), vy = _mm512_set1_ps(y);
#define V_INIT(k) __m512 a##k = _mm512_set1_ps(1.0f + k * 1e-3f);
#define V_STEP(k) a##k = _mm512_fmadd_ps(a##k, vx, vy);
#define V_SUM(k) s = _mm512_add_ps(s, a##k);
    CHAINS(V_INIT)
    for (long i = 0; i < n; i++) { CHAINS(V_STEP) }
    __m512 s = _mm512_setzero_ps(); CHAINS(V_SUM)
    return _mm512_reduce_add_ps(s);
}

// Read-only bandwidth: every thread sums its slice of a 2 GB array, the
// access pattern of streaming the weights. Best of 10 passes, GB/s (10^9)
static int read_bw(void) {
    long n = 512L * 1024 * 1024;                 // floats, 2 GiB
    float* a = aligned_alloc(64, n * sizeof(float));
    if (!a) return 1;
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) a[i] = 1.0f;    // first touch by the reader
    double best = 1e30; float sink = 0;
    for (int r = 0; r < 10; r++) {
        double t0 = now();
        #pragma omp parallel reduction(+:sink)
        {
            __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
            #pragma omp for schedule(static) nowait
            for (long i = 0; i < n; i += 64) {
                s0 = _mm512_add_ps(s0, _mm512_load_ps(a + i));
                s1 = _mm512_add_ps(s1, _mm512_load_ps(a + i + 16));
                s2 = _mm512_add_ps(s2, _mm512_load_ps(a + i + 32));
                s3 = _mm512_add_ps(s3, _mm512_load_ps(a + i + 48));
            }
            sink += _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
        }
        double t = now() - t0;
        if (t < best) best = t;
    }
    printf("%.2f\n", n * sizeof(float) / best / 1e9);
    fprintf(stderr, "sink %g\n", sink);
    free(a);
    return 0;
}

volatile float g_x = 0.9999999f, g_y = 1e-7f;      // opaque to the optimizer

int main(int argc, char** argv) {
    if (argc > 1 && argv[1][0] == 'r') return read_bw();
    int vec = argc > 1 && argv[1][0] == 'v';
    long n = vec ? 100000000L : 400000000L;
    double flop_per_iter = 12.0 * 2 * (vec ? 16 : 1);
    float sink = 0;
    double t0 = now();
    #pragma omp parallel reduction(+:sink)
    sink += vec ? vec_fma(n, g_x, g_y) : scalar_fma(n, g_x, g_y);
    double t = now() - t0;
    int th = omp_get_max_threads();
    printf("%.2f\n", flop_per_iter * n * th / t / 1e9);
    fprintf(stderr, "sink %g\n", sink);
    return 0;
}
