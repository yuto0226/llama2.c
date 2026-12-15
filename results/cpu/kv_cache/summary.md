# CPU KV cache profiling

Two paired comparisons use the same `stories15M.bin` checkpoint, 256 tokens,
batch 16, four pool threads, seed 42 and seven alternating repetitions per
pair. Both ran on `nova-c01` (AMD Ryzen AI 7 350), GCC 13.3.0, Nsight Systems
2026.1.3. Run on an allocated node with:

```bash
srun -p mixed -N1 -n1 --cpus-per-task=8 --time=00:02:00 python3 bench/cpu/kv_cache.py layout
srun -p mixed -N1 -n1 --cpus-per-task=8 --time=00:02:00 python3 bench/cpu/kv_cache.py fp16
```

`layout` builds `run.c` at `ce77ef4` and `7af7983` with identical flags. The
newer revision stores each KV head's history contiguously and appends in
parallel. `fp16` builds `run.c` twice at `4f2b66d`, with and without
`-DKV_FP16`; it isolates the optional FP16 cache path at that revision.

| Comparison | Before median aggregate tok/s | After median aggregate tok/s | Change | Before median wall ms | After median wall ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Head-contiguous layout | 7,366.67 | 7,587.98 | +3.00% | 496.72 | 484.57 |
| FP32 → FP16 KV cache | 7,587.98 | 5,993.22 | -21.02% | 482.95 | 607.02 |

Every paired run produced the same greedy stdout SHA-256:
`aed31b5dccc53ec57b969b614bb701d6c270b30bb2d9eb75061af2360b4e2658`.
The FP16 representation is therefore output-equivalent for this checkpoint
and seed, though this does not establish equivalence for other prompts.

Nsight Systems CPU IP sampling reports are in each comparison directory,
along with the complete uninstrumented `runs.csv`, `metadata.json`, and
symbol-level `*_ip.csv`. `bench/cpu/ip_samples.py` reproduces the symbol
tables. The dominant sampled symbol remains `matmul_kernel_feat`:

| Profile | Matmul samples / all samples | `pool_chunk` samples / all samples |
| --- | ---: | ---: |
| Layout before | 381 / 660 (57.73%) | 142 / 660 (21.52%) |
| Layout after | 384 / 647 (59.35%) | 153 / 647 (23.65%) |
| FP32 cache | 397 / 652 (60.89%) | 139 / 652 (21.32%) |
| FP16 cache | 382 / 820 (46.59%) | 293 / 820 (35.73%) |

`pool_chunk` includes several worker tasks, so its larger share in the FP16
trace does not isolate conversion or attention cost. Samples cover the whole
profiled process, including startup; they are evidence of where CPU time is
spent, while the uninstrumented runs supply the speed comparison. Sample
counts should not be compared directly across runs of different duration.

The 15M checkpoint has a 256-token context. At batch 16, the theoretical
FP32 key/value storage is about 54 MiB versus 27 MiB for FP16. This
experiment finds no throughput benefit from that space reduction on this
short-context workload; longer contexts and larger models need separate
measurement.
