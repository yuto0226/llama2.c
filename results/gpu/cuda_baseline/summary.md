# cuda_baseline results

Median of paired uninstrumented CLI runs. Nsight totals cover the full process, including startup and model loading.

| Batch | Before tok/s | After tok/s | Gain | Before wall ms | After wall ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 36.61 | 1340.43 | +3561.70% | 1815.2 | 326.9 |
| 8 | 146.00 | 5305.26 | +3533.68% | 3578.3 | 400.0 |
| 32 | 356.44 | 7330.91 | +1956.73% | 5838.0 | 581.5 |
| 64 | 292.56 | 7813.95 | +2570.93% | 14142.8 | 826.2 |
| 128 | 300.18 | 8088.26 | +2594.48% | 27544.6 | 1340.8 |

## Nsight Systems GPU kernel totals

Time in milliseconds for the complete profiled process. Compare corresponding kernel families and inspect the trace for the decode region.

| Batch | Side | Projection | FFN | Attention | Argmax | Norm | Other |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | after | 25.806 | 0.689 | 5.564 | 0.000 | 5.792 | 1.081 |
| 8 | after | 55.511 | 0.690 | 6.140 | 0.000 | 5.842 | 1.146 |
| 32 | after | 170.912 | 0.781 | 7.987 | 0.000 | 5.843 | 1.174 |
| 64 | after | 321.478 | 0.978 | 11.591 | 0.000 | 5.977 | 1.272 |
| 128 | after | 624.486 | 1.351 | 18.312 | 0.000 | 6.309 | 1.595 |

## Device transfers

Exact bytes and GPU operation time from the Nsight SQLite export. Includes model upload and other initialization transfers.

| Batch | Side | Direction | Count | Bytes | GPU time ms |
| ---: | :--- | :--- | ---: | ---: | ---: |
| 1 | after | H2D | 65 | 438381824 | 66.753 |
| 1 | after | D2H | 64 | 8192000 | 0.292 |
| 8 | after | H2D | 65 | 438383616 | 69.188 |
| 8 | after | D2H | 64 | 65536000 | 2.383 |
| 32 | after | H2D | 65 | 438389760 | 68.935 |
| 32 | after | D2H | 64 | 262144000 | 23.941 |
| 64 | after | H2D | 65 | 438397952 | 80.659 |
| 64 | after | D2H | 64 | 524288000 | 59.449 |
| 128 | after | H2D | 65 | 438414336 | 79.184 |
| 128 | after | D2H | 64 | 1048576000 | 142.836 |

CPU baseline was restricted to 2 Slurm CPUs on the GPU node (`POOL_THREADS=2`). These CPU/GPU ratios are contextual and are not the incremental GPU optimization gains.
