# weight_sharing results

Median of paired uninstrumented CLI runs. Nsight totals cover the full process, including startup and model loading.

| Batch | Before tok/s | After tok/s | Gain | Before wall ms | After wall ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1615.38 | 1615.38 | +0.00% | 321.0 | 318.7 |
| 8 | 7522.39 | 10285.71 | +36.73% | 358.2 | 340.2 |
| 32 | 11653.18 | 26181.82 | +124.68% | 465.7 | 376.7 |
| 64 | 12800.00 | 34461.54 | +169.23% | 708.3 | 408.9 |
| 128 | 13328.93 | 37506.98 | +181.40% | 914.6 | 543.3 |

## Nsight Systems GPU kernel totals

Time in milliseconds for the complete profiled process. Compare corresponding kernel families and inspect the trace for the decode region.

| Batch | Side | Projection | FFN | Attention | Argmax | Norm | Other |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | before | 23.820 | 0.584 | 4.942 | 0.204 | 5.235 | 0.957 |
| 1 | after | 23.829 | 0.584 | 4.942 | 0.211 | 5.243 | 0.957 |
| 8 | before | 50.602 | 0.594 | 5.458 | 0.379 | 5.264 | 0.971 |
| 8 | after | 32.818 | 0.604 | 5.470 | 0.229 | 5.266 | 0.988 |
| 32 | before | 156.961 | 0.683 | 7.173 | 0.380 | 5.264 | 1.011 |
| 32 | after | 59.186 | 0.698 | 7.186 | 0.373 | 5.242 | 1.015 |
| 64 | before | 298.884 | 0.863 | 10.562 | 0.438 | 5.554 | 1.117 |
| 64 | after | 96.350 | 0.886 | 10.558 | 0.413 | 5.543 | 1.132 |
| 128 | before | 593.608 | 1.221 | 17.042 | 0.751 | 5.896 | 1.425 |
| 128 | after | 188.181 | 1.255 | 16.963 | 0.660 | 5.885 | 1.475 |

## Device transfers

Exact bytes and GPU operation time from the Nsight SQLite export. Includes model upload and other initialization transfers.

| Batch | Side | Direction | Count | Bytes | GPU time ms |
| ---: | :--- | :--- | ---: | ---: | ---: |
| 1 | before | H2D | 65 | 438381824 | 67.066 |
| 1 | before | D2H | 64 | 256 | 0.036 |
| 1 | after | H2D | 65 | 438381824 | 70.318 |
| 1 | after | D2H | 64 | 256 | 0.036 |
| 8 | before | H2D | 65 | 438383616 | 69.672 |
| 8 | before | D2H | 64 | 2048 | 0.025 |
| 8 | after | H2D | 65 | 438383616 | 68.251 |
| 8 | after | D2H | 64 | 2048 | 0.024 |
| 32 | before | H2D | 65 | 438389760 | 68.617 |
| 32 | before | D2H | 64 | 8192 | 0.025 |
| 32 | after | H2D | 65 | 438389760 | 69.259 |
| 32 | after | D2H | 64 | 8192 | 0.024 |
| 64 | before | H2D | 65 | 438397952 | 68.170 |
| 64 | before | D2H | 64 | 16384 | 0.026 |
| 64 | after | H2D | 65 | 438397952 | 72.037 |
| 64 | after | D2H | 64 | 16384 | 0.025 |
| 128 | before | H2D | 65 | 438414336 | 70.900 |
| 128 | before | D2H | 64 | 32768 | 0.026 |
| 128 | after | H2D | 65 | 438414336 | 76.779 |
| 128 | after | D2H | 64 | 32768 | 0.025 |

## Interpretation

At B=32, Nsight Systems projection kernel time fell from 156.961 to 59.186 ms over 64 steps (about 2.452 to 0.925 ms per step). Other kernel families changed little, so the projection improvement explains most of the throughput gain. Nsight Compute sampled a representative first projection: matvec took 17.280 µs with 2,727,152 L2 read sectors; the tiled kernel took 10.528 µs with 670,116 sectors, a 4.07× reduction in L2 reads. Both had about 2.46 MB DRAM reads, so DRAM traffic alone would miss the improvement. The tiled kernel used 40 versus 32 registers/thread and 2 versus 1 KiB shared memory/block; active-warp occupancy was 35.41% versus 85.43%, with no shared-memory bank conflicts reported. At B=1 the tiled path is not selected and median throughput was unchanged.
