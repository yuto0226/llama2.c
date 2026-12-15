# ffn_fusion results

Median of paired uninstrumented CLI runs. Nsight totals cover the full process, including startup and model loading.

| Batch | Before tok/s | After tok/s | Gain | Before wall ms | After wall ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1575.00 | 1615.38 | +2.56% | 369.1 | 365.6 |
| 8 | 10500.00 | 10723.40 | +2.13% | 334.3 | 340.0 |
| 32 | 24585.37 | 24888.89 | +1.23% | 365.0 | 368.2 |
| 64 | 32000.00 | 32516.13 | +1.61% | 424.8 | 417.0 |
| 128 | 35681.42 | 36161.43 | +1.35% | 543.2 | 535.5 |

## Nsight Systems GPU kernel totals

Time in milliseconds for the complete profiled process. Compare corresponding kernel families and inspect the trace for the decode region.

| Batch | Side | Projection | FFN | Attention | Argmax | Norm | Other |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | before | 23.553 | 0.676 | 5.520 | 0.242 | 5.730 | 1.055 |
| 1 | after | 15.277 | 7.483 | 5.533 | 0.255 | 5.724 | 1.060 |
| 8 | before | 30.805 | 0.704 | 6.218 | 0.283 | 5.803 | 1.131 |
| 8 | after | 21.439 | 9.625 | 6.219 | 0.281 | 5.798 | 1.131 |
| 32 | before | 62.345 | 0.813 | 8.037 | 0.388 | 5.855 | 1.183 |
| 32 | after | 44.330 | 18.305 | 8.040 | 0.392 | 5.839 | 1.179 |
| 64 | before | 103.241 | 1.019 | 11.557 | 0.461 | 6.004 | 1.317 |
| 64 | after | 69.792 | 32.624 | 11.548 | 0.454 | 5.982 | 1.308 |
| 128 | before | 196.522 | 1.409 | 18.437 | 0.721 | 6.329 | 1.668 |
| 128 | after | 134.706 | 60.561 | 18.426 | 0.743 | 6.342 | 1.668 |

## Device transfers

Exact bytes and GPU operation time from the Nsight SQLite export. Includes model upload and other initialization transfers.

| Batch | Side | Direction | Count | Bytes | GPU time ms |
| ---: | :--- | :--- | ---: | ---: | ---: |
| 1 | before | H2D | 65 | 438381824 | 77.523 |
| 1 | before | D2H | 64 | 256 | 0.040 |
| 1 | after | H2D | 65 | 438381824 | 71.278 |
| 1 | after | D2H | 64 | 256 | 0.039 |
| 8 | before | H2D | 65 | 438383616 | 69.583 |
| 8 | before | D2H | 64 | 2048 | 0.026 |
| 8 | after | H2D | 65 | 438383616 | 68.380 |
| 8 | after | D2H | 64 | 2048 | 0.026 |
| 32 | before | H2D | 65 | 438389760 | 67.118 |
| 32 | before | D2H | 64 | 8192 | 0.026 |
| 32 | after | H2D | 65 | 438389760 | 67.128 |
| 32 | after | D2H | 64 | 8192 | 0.026 |
| 64 | before | H2D | 65 | 438397952 | 67.026 |
| 64 | before | D2H | 64 | 16384 | 0.027 |
| 64 | after | H2D | 65 | 438397952 | 73.517 |
| 64 | after | D2H | 64 | 16384 | 0.027 |
| 128 | before | H2D | 65 | 438414336 | 76.262 |
| 128 | before | D2H | 64 | 32768 | 0.027 |
| 128 | after | H2D | 65 | 438414336 | 70.295 |
| 128 | after | D2H | 64 | 32768 | 0.027 |

## Interpretation

At B=32, launches fell from 172 to 148 per step, eliminating one gate/up projection launch and one SwiGLU launch per layer. The relevant projection plus FFN kernel time changed only from 63.158 to 62.635 ms over 64 steps (about 0.008 ms saved per step); median aggregate throughput rose just 1.23%. At B=1, that combined time fell from 24.229 to 22.760 ms, consistent with a larger benefit when launch overhead matters. Nsight Compute sampled the new B=32 `ffn_tiled<4>` kernel at 35.808 µs, 40 registers/thread, 2.048 KiB shared memory/block and 98.18% active-warp occupancy. It reported 29 shared-memory read bank conflicts. This sample does not indicate an occupancy limitation from fusion; the small overall gain is consistent with only a small reduction in related GPU kernel time. The B=1 `ffn_matvec` sample took 10.688 µs with 23.55% active-warp occupancy, reflecting its much smaller workload.
