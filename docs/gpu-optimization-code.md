# llama2.c：GPU 優化程式碼變更與原因

本文依 2026/12/14 的 GPU commit 順序整理。`run.c` 負責模型載入、逐層流程與 sampling；`run_cuda.cu` 實作 CUDA kernel；`run_cuda.h` 宣告兩者之間的介面；`Makefile` 提供 `cuda` 和 `cublas` 建置目標。下表的效能數字取自 [獨立 profile 結果](../results/gpu/README.md)：RTX 5090、stories110M FP32、64 步 greedy decode，三次成對量測的中位數。各步都是與**前一個 GPU 版本**比較；cuBLAS 則與同一版的 fused CUDA 比較。

| 順序 | Commit | 主要程式碼 | 原本的成本與修改理由 | B=32 aggregate tok/s 變化 |
| --- | --- | --- | --- | ---: |
| CUDA baseline | `be87f33` | `run.c` 的 `forward_device`、`run_cuda.cu` 的基本 kernel | 建立整個 FP32 GPU 推論路徑，將每層中間張量留在 GPU | CPU 對照，非增量 GPU 優化 |
| GPU Argmax | `caf21b8` | `decode_step`、`argmax` | 每步傳回完整 logits 的 D2H 傳輸與同步成本很高 | +50.3% |
| CUDA Weight Sharing | `a514f86` | `tile_dots`、`matmul_tiled`、`project` | batch 中多條序列重複讀取相同 weight | +124.7% |
| QKV Fusion | `f9aaaec` | `QKV`、`select_projection`、`gpu_qkv` | 每層 Q/K/V 三次 projection 帶來三次 kernel launch | +8.5% |
| FFN Fusion | `39502c0` | `ffn_matvec`、`ffn_tiled`、`gpu_ffn_swiglu` | gate、up 與 SwiGLU 分開計算並經過中間 buffer | +1.2% |
| cuBLAS 對照 | `872eea2` | `gpu_blas_matmul`、`USE_CUBLAS` 分支 | 評估通用 GEMM 在較大 batch 是否比手寫 kernel 快 | −12.9%；B=64 起轉快 |

## 1. CUDA baseline：把完整 transformer forward 放到 GPU

**原本狀況與目的。** 原始 `run.c` 的推論計算在 CPU。`be87f33` 新增獨立的 FP32 CUDA backend，讓同一份 checkpoint、tokenizer 和命令列參數能用 `make cuda`／`./run_cuda` 執行，並保留 CPU 建置不依賴 CUDA。

**程式碼改動。** `run.c` 在 CUDA 建置下透過 `gpu_alloc` 配置 activation、logits 和 KV cache，將 checkpoint weight 上傳一次。`forward_device` 每步只上傳 B 個 token ID，依序呼叫 embedding、RMSNorm、projection、RoPE 與 KV 寫入、attention score、softmax、weighted sum、residual add、FFN 與 classifier。中間 activation 不往返 CPU。`run_cuda.cu` 的初版 projection 以一個 warp 計算一個 sequence 的一個輸出 row；norm 與 softmax 使用 block reduction。初版每步仍把完整 `B × vocab_size` logits 傳回 CPU sampling。

**KV cache layout。** CUDA baseline 在配置時使用每個 batch、layer、KV head 各自連續的時間歷史；`rope_cache` 寫入 `(kv_head × seq_len + pos) × head_size + channel`，`scores_kernel` 和 `weighted_sum` 按相同 stride 讀取。它支援 MHA、GQA、MQA。這個 GPU layout 是 baseline 的一部分，不是 `7af7983`、`4f2b66d` 兩筆 CPU KV cache commit 的 GPU 移植。

## 2. GPU Argmax：只回傳 token ID

**原因。** Greedy decode 只需要每列 logits 的最大值索引。初版把整個 FP32 logits 複製到 CPU，再做 argmax；在 B=32、vocab=32,000 時，每步 D2H 是 4,096,000 bytes。

**程式碼改動。** `run_cuda.cu` 新增每個 sequence 一個 256-thread block 的 `argmax`：各 thread 掃描部分詞彙，warp 內比較 `(score, ID)`，再用 shared memory 合併 warp 勝者；相同分數選較小 ID，並處理 NaN 等邊界情況。`run.c` 的 `decode_step` 在 `-t 0` 時呼叫 GPU argmax，只下載 B 個整數；forced prompt token 只同步，不下載沒用到的 logits。非 greedy sampling 和 `forward_batch` 仍可取得完整 logits。

**觀察。** B=32 的 D2H 降到每步 128 bytes；Nsight Systems 量到新增 argmax 約 6 µs／步，projection 時間幾乎不變。效能增加主要來自減少傳輸與 host 同步，而非 matmul 變快。詳見 [Argmax profile](../results/gpu/argmax/summary.md)。

## 3. CUDA Weight Sharing：跨 batch 共用 weight tile

**原因。** Decode 的同一層對 B 條序列使用同一組 weight。初版 `matvec` 為每條序列各讀一次 weight，batch 越大，重複的 L2／global memory 請求越多。

**程式碼改動。** `tile_dots` 每個 block 將兩個輸出 row、各 128 個 FP32 weight 載入 shared memory，由四個 warp 對 4／8／16 條序列重用；每個 lane 在 register 保留兩個 row 的累積值。`matmul_tiled` 做 warp reduction 與輸出寫回。`sequences_per_warp` 和 `project` 根據 batch、輸入寬度與 row 對齊決定 tiled 或 `matvec` 路徑：寬度不能被 128 整除、batch 不能被 4 整除、row 不成對時使用 `matvec`。B=1 因此不走 tiled kernel。

**觀察。** B=32 的 64 步 projection kernel 總時間由 156.961 降到 59.186 ms。Nsight Compute 中代表性 projection 的 L2 read sectors 從 2,727,152 降到 670,116，約減少四分之三；兩者 DRAM read 都約 2.46 MB，因此只看 DRAM bytes 會漏掉這項效果。詳見 [Weight Sharing profile](../results/gpu/weight_sharing/summary.md)。

## 4. QKV Fusion：合併三次 projection launch

**原因。** 每層 attention 的 Q、K、V 使用同一份輸入 `xb`，但原先各自 launch projection kernel。小型 decode kernel 的 launch 間隔會累積成可見成本。

**程式碼改動。** `QKV` 保存三組獨立的 weight／output 指標與 row 數，`select_projection` 把合併的 row 範圍映射回 Q、K、V；`gpu_qkv` 透過共用的 `project` 只 launch 一次。既有 checkpoint weight 排列和 GQA／MQA 的 KV stride 不需重排；不完整 tile 仍走 warp `matvec`。

**觀察。** B=32 的 Nsight Systems trace 從每步 196 降到 172 次 kernel launch，即每層少兩次。合併後單個 QKV kernel 工作量較大，必須與舊版三個 projection 的總時間比較。詳見 [QKV profile](../results/gpu/qkv_fusion/summary.md)。

## 5. FFN Fusion：gate、up 與 SwiGLU 同一 kernel 完成

**原因。** 原本 FFN 先分別算 gate 和 up，再讀取兩份中間 activation 由另一個 kernel 算 SwiGLU。這增加兩次 launch 與中間 buffer 存取。

**程式碼改動。** B 不適合 tiling 時，`ffn_matvec` 讓同一個 warp 從一份輸入同時計算 gate/up dot product，reduction 後直接做 SwiGLU。B 適合 tiling 時，`ffn_tiled` 以 shared-memory tile 的兩個 row 分別存對應 gate 與 up weight，直接寫出啟動後的結果。`run.c` 的預設 CUDA 路徑改呼叫 `gpu_ffn_swiglu`，不再配置獨立的 `hb2`；cuBLAS 路徑仍需要 `hb2`。

**觀察。** B=32 的 launch 從每步 172 降到 148，但相關 projection＋FFN kernel 總時間僅由 63.158 降到 62.635 ms／64 步，所以 throughput 只增加約 1.2%。Nsight Compute 的新 `ffn_tiled<4>` 樣本有 40 registers/thread、約 98% active-warp occupancy；這份資料沒有顯示明顯的 occupancy 限制。詳見 [FFN profile](../results/gpu/ffn_fusion/summary.md)。

## 6. cuBLAS：獨立的 FP32 對照版本

**目的與改動。** `make cublas` 產生 `run_cublas`。`gpu_blas_matmul` 建立 cuBLAS handle，使用 `cublasGemmEx` 與 `CUBLAS_COMPUTE_32F_PEDANTIC`；將既有 row-major weight／activation 視為 column-major transpose，避免另做資料重排。這個版本的 Q/K/V、gate/up 仍分開呼叫 GEMM，SwiGLU 也維持獨立 kernel；attention、KV cache 與 sampling 路徑沿用 CUDA 版本。它是演算法對照，並非前五步之後再疊加的 fusion 優化。

**觀察。** B=1 使用 cuBLAS GEMV；較大 batch 使用 CUTLASS GEMM 與部分 split-K reduction。B=32 aggregate decode tok/s 比 fused CUDA 低 12.9%，B=64 高 18.1%，B=128 高 48.7%。但 64 步 CLI wall time 在所有測試 batch 仍較高，因它包含啟動、載入及 cuBLAS 初始化。詳見 [cuBLAS profile](../results/gpu/cublas/summary.md)。

## 使用這份資料時的界線

- 上表的增幅來自 greedy decode、FP32、stories110M、64 步；其他模型、長 context 與非 greedy sampling 尚須另測。
- Nsight Systems 的 CSV kernel 總和包含模型初始化；每步的 launch 數與 decode 熱區應在 `.nsys-rep` 時間線確認。Nsight Compute 的單次 kernel 樣本會改變執行時間，適合判斷 memory／occupancy 特性，不拿來代替整體 tok/s。
- `7af7983` 的 head-contiguous KV history、`4f2b66d` 的可選 FP16 KV cache，以及 thread pool、AVX-512 SIMD、CPU batch／fusion，都是 `run.c` 的 CPU 路徑優化。簡報的「03 KV Cache Layout」可分開介紹 CPU 改動與 CUDA baseline 的 cache 排列；「04 CUDA Weight Sharing」對應 `a514f86`；「05 CUDA Kernel Fusion」對應 `f9aaaec`、`39502c0`。
