# qkv_fusion results

Median of paired uninstrumented CLI runs. Nsight totals cover the full process, including startup and model loading.

| Batch | Before tok/s | After tok/s | Gain | Before wall ms | After wall ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1575.00 | 1702.70 | +8.11% | 325.1 | 321.1 |
| 8 | 10285.71 | 11720.93 | +13.95% | 325.4 | 331.5 |
| 32 | 26181.82 | 28394.37 | +8.45% | 372.9 | 370.1 |
| 64 | 34461.54 | 36654.55 | +6.36% | 416.6 | 409.2 |
| 128 | 37859.15 | 40934.01 | +8.12% | 518.5 | 501.6 |

## Nsight Systems GPU kernel totals

Time in milliseconds for the complete profiled process. Compare corresponding kernel families and inspect the trace for the decode region.

| Batch | Side | Projection | FFN | Attention | Argmax | Norm | Other |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | before | 24.002 | 0.583 | 4.940 | 0.210 | 5.208 | 0.932 |
| 1 | after | 21.944 | 0.583 | 4.933 | 0.213 | 5.209 | 0.932 |
| 8 | before | 32.870 | 0.597 | 5.458 | 0.228 | 5.246 | 0.982 |
| 8 | after | 27.648 | 0.596 | 5.485 | 0.232 | 5.273 | 0.985 |
| 32 | before | 59.679 | 0.693 | 7.188 | 0.362 | 5.217 | 1.018 |
| 32 | after | 53.512 | 0.693 | 7.267 | 0.363 | 5.227 | 1.018 |
| 64 | before | 96.431 | 0.888 | 10.621 | 0.431 | 5.553 | 1.138 |
| 64 | after | 89.260 | 0.888 | 10.706 | 0.432 | 5.561 | 1.137 |
| 128 | before | 187.429 | 1.256 | 16.947 | 0.681 | 5.891 | 1.474 |
| 128 | after | 171.422 | 1.255 | 17.011 | 0.682 | 5.882 | 1.474 |

## Device transfers

Exact bytes and GPU operation time from the Nsight SQLite export. Includes model upload and other initialization transfers.

| Batch | Side | Direction | Count | Bytes | GPU time ms |
| ---: | :--- | :--- | ---: | ---: | ---: |
| 1 | before | H2D | 65 | 438381824 | 71.092 |
| 1 | before | D2H | 64 | 256 | 0.037 |
| 1 | after | H2D | 65 | 438381824 | 68.027 |
| 1 | after | D2H | 64 | 256 | 0.037 |
| 8 | before | H2D | 65 | 438383616 | 67.681 |
| 8 | before | D2H | 64 | 2048 | 0.024 |
| 8 | after | H2D | 65 | 438383616 | 67.847 |
| 8 | after | D2H | 64 | 2048 | 0.024 |
| 32 | before | H2D | 65 | 438389760 | 72.417 |
| 32 | before | D2H | 64 | 8192 | 0.024 |
| 32 | after | H2D | 65 | 438389760 | 71.954 |
| 32 | after | D2H | 64 | 8192 | 0.024 |
| 64 | before | H2D | 65 | 438397952 | 71.793 |
| 64 | before | D2H | 64 | 16384 | 0.025 |
| 64 | after | H2D | 65 | 438397952 | 74.648 |
| 64 | after | D2H | 64 | 16384 | 0.025 |
| 128 | before | H2D | 65 | 438414336 | 75.104 |
| 128 | before | D2H | 64 | 32768 | 0.026 |
| 128 | after | H2D | 65 | 438414336 | 72.794 |
| 128 | after | D2H | 64 | 32768 | 0.026 |

## Interpretation

At B=32, Nsight Systems counted 12,544 versus 11,008 GPU kernel launches across 64 steps: 196 versus 172 launches per step. The 24 fewer launches are the two eliminated Q/K/V projection launches per layer. Nsight Compute sampled the first Q projection before fusion (10.304 µs) and the fused QKV projection after fusion (22.624 µs). The fused launch does about three projections, so its time should be compared with three separate launches, not with one. The fused kernel read 7.182 MB from DRAM and 1,160,800 L2 sectors, versus 2.463 MB and 670,356 sectors for one old projection; registers/thread stayed at 40 and no shared-memory bank conflicts were reported. Median B=32 aggregate throughput increased 8.45%.
