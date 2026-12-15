# cublas results

Median of paired uninstrumented CLI runs. Nsight totals cover the full process, including startup and model loading.

| Batch | Before tok/s | After tok/s | Gain | Before wall ms | After wall ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1615.38 | 1465.12 | -9.30% | 324.6 | 587.4 |
| 8 | 10500.00 | 7000.00 | -33.33% | 339.5 | 548.8 |
| 32 | 24888.89 | 21677.42 | -12.90% | 370.7 | 576.4 |
| 64 | 32516.13 | 38400.00 | +18.10% | 431.1 | 870.9 |
| 128 | 36161.43 | 53760.00 | +48.67% | 537.6 | 652.8 |

## Nsight Systems GPU kernel totals

Time in milliseconds for the complete profiled process. Compare corresponding kernel families and inspect the trace for the decode region.

| Batch | Side | Projection | FFN | Attention | Argmax | Norm | Other |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | before | 15.270 | 7.472 | 5.526 | 0.254 | 5.725 | 1.060 |
| 1 | after | 25.802 | 0.571 | 5.561 | 0.266 | 5.731 | 1.086 |
| 8 | before | 21.437 | 9.610 | 6.211 | 0.280 | 5.806 | 1.130 |
| 8 | after | 53.870 | 0.603 | 6.159 | 0.286 | 5.799 | 1.160 |
| 32 | before | 44.295 | 18.275 | 8.032 | 0.390 | 5.839 | 1.179 |
| 32 | after | 71.849 | 0.701 | 8.213 | 0.324 | 5.856 | 1.235 |
| 64 | before | 69.820 | 32.637 | 11.544 | 0.452 | 5.977 | 1.309 |
| 64 | after | 80.769 | 0.919 | 11.807 | 0.338 | 5.983 | 1.329 |
| 128 | before | 134.760 | 60.570 | 18.452 | 0.741 | 6.334 | 1.668 |
| 128 | after | 116.641 | 1.302 | 18.894 | 0.315 | 6.375 | 1.663 |

## Device transfers

Exact bytes and GPU operation time from the Nsight SQLite export. Includes model upload and other initialization transfers.

| Batch | Side | Direction | Count | Bytes | GPU time ms |
| ---: | :--- | :--- | ---: | ---: | ---: |
| 1 | before | H2D | 65 | 438381824 | 69.507 |
| 1 | before | D2H | 64 | 256 | 0.039 |
| 1 | after | H2D | 65 | 438381824 | 73.737 |
| 1 | after | D2H | 64 | 256 | 0.039 |
| 8 | before | H2D | 65 | 438383616 | 69.858 |
| 8 | before | D2H | 64 | 2048 | 0.026 |
| 8 | after | H2D | 65 | 438383616 | 67.409 |
| 8 | after | D2H | 64 | 2048 | 0.027 |
| 32 | before | H2D | 65 | 438389760 | 68.198 |
| 32 | before | D2H | 64 | 8192 | 0.026 |
| 32 | after | H2D | 65 | 438389760 | 68.735 |
| 32 | after | D2H | 64 | 8192 | 0.027 |
| 64 | before | H2D | 65 | 438397952 | 70.205 |
| 64 | before | D2H | 64 | 16384 | 0.027 |
| 64 | after | H2D | 65 | 438397952 | 71.296 |
| 64 | after | D2H | 64 | 16384 | 0.027 |
| 128 | before | H2D | 65 | 438414336 | 75.029 |
| 128 | before | D2H | 64 | 32768 | 0.028 |
| 128 | after | H2D | 65 | 438414336 | 73.802 |
| 128 | after | D2H | 64 | 32768 | 0.028 |

## Interpretation

The cuBLAS crossover is between B=32 and B=64: median aggregate decode throughput is 12.90% lower at B=32, 18.10% higher at B=64 and 48.67% higher at B=128. At B=32, related projection plus FFN kernel time is 62.570 ms for fused CUDA versus 72.550 ms for cuBLAS over 64 steps. At B=128, those totals are 195.330 versus 117.943 ms. Nsight Systems shows cuBLAS uses GEMV kernels at B=1 and CUTLASS GEMM plus split-K reduction kernels at larger batches. The 64-step CLI wall time remains higher for cuBLAS at every tested batch, including B=128 (652.8 versus 537.6 ms), because process startup and cuBLAS setup are included; aggregate tok/s excludes the first step.

Nsight Compute sampled one cuBLAS GEMM at each batch. At B=32 the first GEMM took 10.400 µs, with 80 registers/thread, 26.624 KiB shared memory/block and 8.28% active-warp occupancy. At B=128 it selected a different GEMM tile, taking 16.224 µs with 138 registers/thread and 31.744 KiB shared memory/block. These samples represent one projection and use different GEMM algorithms; use the full Nsight Systems kernel totals for the end-to-end crossover.
