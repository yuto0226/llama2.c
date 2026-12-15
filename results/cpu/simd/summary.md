# CPU SIMD profiling

This comparison uses the same `run.c` at `8f2ca636066c1281504000d9450af6b181a12b34`.
The control disables AVX-512 and compiler auto-vectorization; the SIMD build
uses `-Ofast -march=native`. It measures the combined benefit of explicit
AVX-512 paths and auto-vectorization, not one individual instruction.

Run `srun -p mixed -N1 -n1 --cpus-per-task=8 --time=00:02:00 bash bench/cpu/simd.sh`
on the cluster. The script builds on the allocated node. Results here used
`nova-c01` (AMD Ryzen AI 7 350), GCC 13.3.0, Nsight Systems 2026.1.3,
`stories15M.bin`, 256 tokens, batch 16, four pool threads, seed 42 and seven
alternating paired repetitions. Greedy stdout SHA-256 matched for both builds:
`aed31b5dccc53ec57b969b614bb701d6c270b30bb2d9eb75061af2360b4e2658`.

| Build | Median aggregate tok/s | Relative |
| --- | ---: | ---: |
| AVX-512 and auto-vectorization disabled | 1,311.57 | 1.00x |
| SIMD enabled | 7,523.40 | 5.74x |

`simd.csv` contains each uninstrumented run. The two `.nsys-rep` files are
Nsight Systems CPU IP sampling traces; `*_ip.csv` is their symbol-level export
from `bench/cpu/ip_samples.py`. In the scalar profile, `matmul_kernel` contains
3,073 of 3,847 samples (79.88%). In the SIMD profile,
`matmul_kernel_feat` contains 388 of 645 samples (60.16%). Matrix
multiplication remains the largest CPU hotspot after SIMD, but its share falls.
The two sample counts have different profiled durations and must not be
compared as a measure of speed. Nsight captures startup and model loading as
well as decoding; the uninstrumented throughput is the speed comparison.

The 15M checkpoint fits the home-directory quota and has a short context.
Results for larger checkpoints or longer contexts may differ.
