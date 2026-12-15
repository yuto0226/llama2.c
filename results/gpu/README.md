# GPU optimization profile results

RTX 5090, CUDA 13.3, `sm_120`, `stories110M.bin`, greedy decoding (`-t 0`, seed 42), 64 steps, 3 paired repetitions per batch. Nsight Systems traces and a representative Nsight Compute report are included with each step. `runs.csv` contains uninstrumented measurements; `summary.md` explains the kernel-level evidence. Each result directory has a separate commit.

Median change in aggregate decode tok/s relative to the immediately preceding GPU implementation:

| Experiment | B=1 | B=8 | B=32 | B=64 | B=128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [GPU Argmax](argmax/summary.md) | +10.3% | +35.9% | +50.3% | +53.7% | +54.3% |
| [CUDA Weight Sharing](weight_sharing/summary.md) | +0.0% | +36.7% | +124.7% | +169.2% | +181.4% |
| [QKV Fusion](qkv_fusion/summary.md) | +8.1% | +14.0% | +8.5% | +6.4% | +8.1% |
| [FFN Fusion](ffn_fusion/summary.md) | +2.6% | +2.1% | +1.2% | +1.6% | +1.3% |
| [cuBLAS versus fused CUDA](cublas/summary.md) | −9.3% | −33.3% | −12.9% | +18.1% | +48.7% |

[CUDA baseline](cuda_baseline/summary.md) compares the first CUDA implementation with the preceding CPU code. Slurm allows at most two CPU cores per requested GPU, so its CPU/GPU ratio is contextual and should not be combined with the incremental GPU gains above.

Key kernel findings:

- Argmax reduces B=32 device-to-host output from 4,096,000 to 128 bytes per decode step. Its new kernel costs about 6 µs per step in the Nsight Systems trace.
- Weight Sharing cuts B=32 projection time from 156.961 to 59.186 ms over 64 steps. A sampled projection has 4.07× fewer L2 read sectors after tiling, while its DRAM read total is nearly unchanged.
- QKV Fusion reduces launches from 196 to 172 per step at B=32. FFN Fusion reduces them further to 148, but its related kernel time barely changes at B=32.
- cuBLAS overtakes the fused CUDA implementation in aggregate decode throughput at B=64. Its 64-step CLI wall time remains higher at all measured batch sizes, reflecting a different measurement boundary that includes startup and setup.

The Nsight Systems CSV summaries include initialization and model upload. For precise per-step timing, open the committed `.nsys-rep` files and select the decode interval. The Nsight Compute `.ncu-rep` files sample one matching launch and are diagnostic; their instrumented durations should not be used as end-to-end speed measurements. Long-context attention performance and run-to-run GPU clock variability remain for later experiments.
