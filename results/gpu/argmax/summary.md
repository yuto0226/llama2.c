# argmax results

Median of paired uninstrumented CLI runs. Nsight totals cover the full process, including startup and model loading.

| Batch | Before tok/s | After tok/s | Gain | Before wall ms | After wall ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1465.12 | 1615.38 | +10.26% | 327.6 | 318.3 |
| 8 | 5793.10 | 7875.00 | +35.94% | 400.0 | 357.2 |
| 32 | 7937.01 | 11928.99 | +50.30% | 597.0 | 463.2 |
| 64 | 8488.42 | 13048.54 | +53.72% | 785.3 | 620.4 |
| 128 | 8708.42 | 13440.00 | +54.33% | 1251.4 | 902.5 |

## Nsight Systems GPU kernel totals

Time in milliseconds for the complete profiled process. Compare corresponding kernel families and inspect the trace for the decode region.

| Batch | Side | Projection | FFN | Attention | Argmax | Norm | Other |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | before | 23.793 | 0.582 | 4.896 | 0.000 | 5.240 | 0.942 |
| 1 | after | 23.854 | 0.585 | 4.888 | 0.211 | 5.256 | 0.938 |
| 8 | before | 49.188 | 0.581 | 5.406 | 0.000 | 5.295 | 0.947 |
| 8 | after | 49.152 | 0.582 | 5.411 | 0.242 | 5.300 | 0.949 |
| 32 | before | 153.513 | 0.674 | 7.097 | 0.000 | 5.276 | 0.998 |
| 32 | after | 153.454 | 0.674 | 7.078 | 0.385 | 5.268 | 0.998 |
| 64 | before | 289.094 | 0.853 | 10.507 | 0.000 | 5.581 | 1.104 |
| 64 | after | 295.467 | 0.866 | 10.565 | 0.450 | 5.606 | 1.118 |
| 128 | before | 564.888 | 1.191 | 16.875 | 0.000 | 5.831 | 1.389 |
| 128 | after | 588.552 | 1.227 | 17.064 | 0.743 | 5.894 | 1.429 |

## Device transfers

Exact bytes and GPU operation time from the Nsight SQLite export. Includes model upload and other initialization transfers.

| Batch | Side | Direction | Count | Bytes | GPU time ms |
| ---: | :--- | :--- | ---: | ---: | ---: |
| 1 | before | H2D | 65 | 438381824 | 67.245 |
| 1 | before | D2H | 64 | 8192000 | 0.290 |
| 1 | after | H2D | 65 | 438381824 | 82.777 |
| 1 | after | D2H | 64 | 256 | 0.036 |
| 8 | before | H2D | 65 | 438383616 | 87.562 |
| 8 | before | D2H | 64 | 65536000 | 2.342 |
| 8 | after | H2D | 65 | 438383616 | 86.799 |
| 8 | after | D2H | 64 | 2048 | 0.024 |
| 32 | before | H2D | 65 | 438389760 | 72.840 |
| 32 | before | D2H | 64 | 262144000 | 23.530 |
| 32 | after | H2D | 65 | 438389760 | 78.699 |
| 32 | after | D2H | 64 | 8192 | 0.024 |
| 64 | before | H2D | 65 | 438397952 | 78.671 |
| 64 | before | D2H | 64 | 524288000 | 62.529 |
| 64 | after | H2D | 65 | 438397952 | 67.905 |
| 64 | after | D2H | 64 | 16384 | 0.025 |
| 128 | before | H2D | 65 | 438414336 | 72.080 |
| 128 | before | D2H | 64 | 1048576000 | 131.870 |
| 128 | after | H2D | 65 | 438414336 | 77.804 |
| 128 | after | D2H | 64 | 32768 | 0.025 |

## Interpretation

At B=32, device-to-host transfer fell from 262,144,000 bytes to 8,192 bytes over 64 steps (4,096,000 to 128 bytes per step). Nsight Systems measured 23.530 ms versus 0.024 ms of GPU D2H operation time for the full run. The new argmax kernel took 0.385 ms over 64 launches, about 6.0 µs per step. Nsight Compute sampled one B=32 argmax launch: 7.936 µs instrumented duration, 4.103 MB DRAM reads, 40 registers/thread and 15.27% active-warp occupancy. The low occupancy reflects a small 32-block reduction workload; the extra kernel is substantially cheaper than transferring full logits. The GPU-side projection times remain approximately unchanged at B=32 (153.513 versus 153.454 ms), supporting that the gain comes from reducing transfers and host synchronization.
