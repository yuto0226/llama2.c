# Llama2.c GPU optimization profiling plan

## Scope and experiment boundaries

Use the same FP32 checkpoint, GPU, build architecture, seed, token count and batch sizes for both sides of each comparison. `bench/gpu_profile.py` extracts committed sources into temporary directories and builds each revision separately. It runs five paired repetitions in alternating order, saving throughput, CLI wall time, stdout, commit SHA and metadata. The CLI's aggregate tok/s excludes its first decoding step; wall time includes process startup, model load and teardown. These are different measures.

| Step | Before → after | Change | Primary evidence |
| --- | --- | --- | --- |
| CUDA baseline | `ae948ef` → `be87f33` | CPU versus first batched FP32 CUDA implementation | GPU kernel distribution and transfers; CPU comparison is contextual because hardware differs |
| GPU Argmax | `be87f33` → `caf21b8` | Select greedy token on GPU | D2H bytes and memcpy/sync time versus new argmax kernel time |
| CUDA Weight Sharing | `caf21b8` → `a514f86` | Shared memory weight tiles across batch | projection time, DRAM bytes, L2 hit rate, shared memory use, occupancy |
| QKV Fusion | `a514f86` → `f9aaaec` | One QKV launch per layer | projection launch count, aggregate QKV kernel time, launch gaps |
| FFN Fusion | `f9aaaec` → `39502c0` | Fuse gate/up projection and SwiGLU | FFN launch count, total FFN time, register pressure and occupancy |
| cuBLAS comparison | `39502c0` CUDA → `872eea2` cuBLAS | Separate cuBLAS projections | standalone GEMM time versus full decode, crossover by batch |

The CPU work after 12/13 includes persistent thread pool (`6815b30`), batched decode (`61e1916`), AVX-512 SIMD (`c0e8a95`, `c3304db`, others), grouped QKV/FFN dispatch (`ce77ef4`), head-contiguous KV history (`7af7983`), and optional FP16 KV (`4f2b66d`). The slide **03 KV Cache Layout** refers to these CPU changes; they are not an isolated CUDA optimization. The CUDA baseline itself has a head-major KV cache. Slide **04 CUDA Weight Sharing** is `a514f86`; slide **05 CUDA Kernel Fusion** is `f9aaaec` plus `39502c0`.

## Run

On a CUDA node with `nvcc`, `nsys`, a checkpoint and Python 3, install `matplotlib` for plots (`python3 -m pip install matplotlib`):

```bash
python3 bench/gpu_profile.py --stage weight_sharing --model stories110M.bin --arch sm_120 --batch 1 4 8 16 32 --steps 128 --reps 5 --nsys
python3 bench/gpu_plot.py build/gpu_profiles/weight_sharing --out build/gpu_profiles/weight_sharing.png
```

On nodes without `matplotlib`, run `python3 bench/gpu_plot_svg.py build/gpu_profiles/weight_sharing`. It writes SVG throughput, wall-time and kernel-family charts using only Python's standard library.

Results are under `build/gpu_profiles/<stage>/`. `runs.csv` contains uninstrumented paired measurements. `*.nsys-rep` and `*.cuda_gpu_kern_sum.csv`, `*.cuda_gpu_mem_time_sum.csv`, `*.cuda_gpu_mem_size_sum.csv`, `*.cuda_api_sum.csv` contain timeline and grouped CUDA statistics. Inspect each report in Nsight Systems for per-step gaps; summary CSVs cover the entire process including initialization. Do not treat them as decode-only totals.
For the CUDA baseline comparison, the CPU side has no CUDA trace, so Nsight Systems and Nsight Compute run only on the GPU side.
The plotting script writes aggregate throughput and wall-time curves plus one kernel-family time chart per batch when Nsight Systems CSVs exist. It also prints the median throughput change for each stage. Greedy stdout is hashed and each paired run must match before throughput is accepted.

For a representative kernel, add `--ncu-kernel 'matmul_tiled|matvec'` (requires `ncu`). This captures one matching launch per side and batch in a separate run; choose a specific kernel name for controlled comparison. Inspect Speed Of Light, Memory Workload Analysis, Launch Statistics, Occupancy, Warp State Statistics, shared-memory conflicts and register count. Nsight Compute instrumentation changes runtime, so use `runs.csv` for speed comparisons.
Use `--ncu-side after` for kernels introduced by a step, such as GPU argmax.

### Questions for each step

- **Baseline:** identify projection, attention (`scores_kernel`, `softmax_kernel`, `weighted_sum`), norm, memcpy and sync contributions. Sweep context position because attention cost depends on KV length.
- **Argmax:** compare bytes and time for D2H transfers, API synchronization, and argmax kernel duration. Commit notes report a change from 4,096,000 to 128 D2H bytes per step at B=32.
- **Weight Sharing:** compare `matvec` and `matmul_tiled` separately. Check effective DRAM bandwidth, L2 hit rate, shared-memory traffic/conflicts, occupancy and stalls. B=1 takes the matvec fallback; odd rows, width not divisible by 128, or batch not divisible by four may also fall back.
- **QKV Fusion:** sum all three old projection times and compare with one new launch. Count launches per decode step and check whether the fused kernel lengthens or shortens critical-path GPU time.
- **FFN Fusion:** sum old gate, up and SwiGLU times; compare with new FFN kernel. Inspect registers/thread and occupancy when the launch count falls without a throughput gain. The commit reports B=32 kernel time did not improve.
- **cuBLAS:** compare separate projection kernels and end-to-end decoding. The commit found cuBLAS loses at small batches but wins aggregate throughput at B=64 and 128; CLI wall time can still be higher.

For a report, record batch, context position, median tok/s, wall time, kernel launch count, related kernel total time, H2D/D2H bytes and time, and one or two Nsight Compute bottleneck metrics. `nsys` reports include startup and model loading, so use its timeline to select the decode region before claiming per-step values.
