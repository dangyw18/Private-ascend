# TileLang Ascend Mega-MoE Operators (Stage 3 8-Card E2E Complete)

High-performance TileLang operators for **8x Ascend 950DT** (`Ascend950DT_9582`, 32 AIC / 64 AIV per card, CANN 9.2.1) covering the complete end-to-end `deep_gemm::fp8_fp4_mega_moe` pipeline: 8-card HCCS/UB_MEM Push Dispatch, Persistent `MixedKernel` Shared + Routed FP8×FP4 FFN, and 8-card Push Combine + Fused Reduce/RMSNorm.

## Files

### Standalone Building-Block Operators
- `fp8_fp4_grouped_gemm.py`: Optimized FP8 activation × Packed FP4 weight M-Grouped GEMM using AIV0 bit-shift FP4→FP8 NZ dequantization + direct `asc_copy_ub2l1` into AIC L1B + offline `+6` UE8M0 weight SF compensation.
- `tilelang_moe_ffn.py`: 2-kernel Routed MoE FFN (`Fused[FP8×FP4 GroupedGEMM1 + Clamp + SwiGLU + TopK Weight + MXFP8 Quant]` + `FP8×FP4 GroupedGEMM2`), keeping Linear1 BF16 intermediate on-chip (`L0C → AIV1 UB`).
- `shared_expert_ffn.py`: Standalone **Shared Expert FFN (FP8 × FP8)** (`Fused[Shared GEMM1 + Clamp + SwiGLU (no route weight) + 1×32 MXFP8 Quant]` + `Shared GEMM2`), with PyTorch 1×32 MXFP8 reference and unfused NPU baseline benchmark.
- `combine_reduce_rmsnorm.py`: Standalone **Combine Reduce (+ optional fused RMSNorm)** running across all `2 * num_blocks` AIVs (64 AIVs), supporting sparse `valid_mask`, FP32 accumulation, on-chip UB RMSNorm, and `BF16` / `FP32` output.

### Stage 2 Single Persistent Megakernel & Sync/Comm Hooks
- `tilelang_mega_moe_stage2.py`: **Single Persistent `T.MixedKernel`** unifying:
  1. Optional Shared Expert FFN (FP8×FP8 Linear1+SwiGLU+Quant → Linear2, using dedicated AIC-only `l1b_sh`),
  2. Routed Expert FFN (FP8×Packed FP4 Linear1+SwiGLU×TopK+Quant → Ring Buffer → Linear2, using AIV0 `ub2l1` → `l1b`),
  3. Dynamic M-Block consumption driven by `ProgressStage` (`kDispatched`, `kLinear1Ready`, `kLinear2Ready`, `kCombineSent`) with Ring Buffer wave reuse (`num_ring_blocks=32`),
  4. Direct gather **Combine Reduce (+ optional fused RMSNorm)** across all 64 AIVs.
- `mega_moe_sync_hooks.hpp`: C++ header injected via `T.import_source` and called via `T.call_extern`, providing lock-free per-core sharded `ProgressStage` coherence (`tl::read_gm_bypass_dcache` / `tl::write_gm_bypass_dcache` / `pipe_barrier(PIPE_ALL)`) and Stage 3 AIV1 non-blocking communication hooks (`mm_aiv1_comm_tick_dispatch_pull`, `mm_aiv1_comm_tick_combine_push`).

### Stage 3 8-Card End-to-End Mega-MoE (HCCS/UB_MEM Push P2P)
- `tl_mega_comm.hpp`: C++ communication & synchronization header injected via `T.import_source` / `T.call_extern`:
  - Lock-free per-core sharded `ProgressStage` (`kDispatched`, `kLinear1Ready`, `kLinear2Ready`, `kCombineSent`) and 64-AIV intra-rank barrier (`mm_aiv_barrier`).
  - Inter-rank 8-card epoch signaling (`mm_signal_all_peers`, `mm_wait_all_peers`) over `ACL_MEM_MALLOC_HUGE_FIRST_P2P` symmetric HBM.
  - 100% Push-based 8-card All-to-All Dispatch (`mm_dispatch_push_row`, `mm_stage_dispatch_x_row`, 32B-aligned UB `mm_transpose_sf_tile16`) and Combine (`mm_combine_push_row`, `mm_wait_and_stage_combine`), avoiding Ascend 950 4KB remote-read truncation.
- `stage3_8card_smoke_and_bench.py`: Complete 8-card end-to-end Mega-MoE runner, independent 8-card reference verifier, and Prefill benchmark (`T=2048/rank` & `T=4096/rank`, `H=5120, I=2304, SI=2304, E=384 (48/card), K=6`).

### TileLang Compiler Patch
- `tilelang_fp8_nz_ub2l1.patch`: 4-line patch for `Withinlover/tilelang` (`src/ascend/op/nd2nz.h`, `src/ascend/transform/insert_nd2nz.cc`) enabling 8-bit (`float8_e4m3_t` / `int8_t` / `uint8_t`) NZ UB→L1 direct post-copy (`asc_copy_ub2l1`).

---

## Benchmark Summary (`Ascend950DT_9582`, 32 AIC / 64 AIV)

### 1. Standalone Shared Expert FFN (`shared_expert_ffn.py`, FP8×FP8, `clamp=7.0`)
| Config | `diff_vs_torch` | `diff_vs_unfused` | Unfused (G1+SwiGLU+G2) | TileLang Fused (K1+K2) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `T=256, H=5120, SI=2304` | `8.64e-08` | `0.00e+00` | 104.06 us (174.1 TFLOPS) | **53.99 us (335.6 TFLOPS)** | **1.927x** |
| `T=4096, H=5120, SI=2304` | `0.00e+00` | `0.00e+00` | 432.68 us (670.0 TFLOPS) | **364.90 us (794.5 TFLOPS)** | **1.186x** |
| `T=256, H=7168, SI=3072` | `0.00e+00` | `0.00e+00` | 118.57 us (285.3 TFLOPS) | **70.14 us (482.2 TFLOPS)** | **1.690x** |
| `T=4096, H=7168, SI=3072` | `0.00e+00` | `0.00e+00` | 746.92 us (724.5 TFLOPS) | **660.14 us (819.8 TFLOPS)** | **1.131x** |

### 2. Standalone Combine Reduce + RMSNorm (`combine_reduce_rmsnorm.py`, 64 AIV, sparse mask)
| Config | `diff` | PyTorch NPU Ref | TileLang Fused (64 AIV) | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| `T=256, H=5120, N=7 (BF16+RMS)` | `0.00e+00` | 113.78 us (164.7 GB/s) | **10.82 us (1732.0 GB/s)** | **10.52x** |
| `T=4096, H=5120, N=7 (BF16+RMS)` | `0.00e+00` | 1070.40 us (278.1 GB/s) | **182.54 us (1630.9 GB/s)** | **5.86x** |
| `T=4096, H=5120, N=7 (BF16-Only)` | `0.00e+00` | 902.96 us (329.7 GB/s) | **151.23 us (1968.4 GB/s)** | **5.97x** |
| `T=4096, H=7168, N=9 (BF16+RMS)` | `0.00e+00` | 1873.89 us (275.3 GB/s) | **272.32 us (1894.4 GB/s)** | **6.88x** |
| `T=4096, H=7168, N=9 (FP32+RMS)` | `0.00e+00` | 1817.44 us (316.2 GB/s) | **288.58 us (1991.2 GB/s)** | **6.30x** |

### 3. Stage 2 Single Persistent `MixedKernel` (`tilelang_mega_moe_stage2.py`, `E=48, K=6`)
| Config | `final_diff` | `routed_diff` | `shared_diff` | Multi-Kernel (5 launches) | Stage 2 Persistent (1 launch) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `T=4096, H=5120, I=2304 (Shared+RMS)` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 2977.96 us (681.5 TFLOPS) | 4092.09 us (495.9 TFLOPS) |
| `T=4096, H=5120, I=2304 (NoShared)` | `0.00e+00` | `0.00e+00` | — | 2537.77 us (685.4 TFLOPS) | 3379.30 us (514.7 TFLOPS) |
| `T=4096, H=7168, I=3072 (Shared+RMS)` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 5217.49 us (726.1 TFLOPS) | 6786.78 us (558.2 TFLOPS) |

### 4. Stage 3 8-Card End-to-End Mega-MoE (`stage3_8card_smoke_and_bench.py`, 8× Ascend950DT, `H=5120, I=2304, SI=2304, E=384, K=6`, Shared+RMS)
| Prefill Shape (8-Card) | Ranks 0–7 Accuracy (`dispatch` / `combine` / `shared` / `final`) | Dispatch Push (us) | Persistent MixedKernel Compute (us / TFLOPS) | Combine Push + Reduce/RMS (us) | 8-Card E2E Wall P50 (us) | 8-Card Aggregate E2E TFLOPS | P2P Comm Eff BW (GB/s/rank) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T=2048/rank` (`Global T=16384`) | **Exact / `0.00e+00` / `0.00e+00` / `0.00e+00`** | 2950.70 | **2034.73 (498.7 TFLOPS/card)** | 2467.68 | **7822.19** (`min 7630.79`) | **1037.8 TFLOPS** | 30.8 |
| `T=4096/rank` (`Global T=32768`) | **Exact / `0.00e+00` / `0.00e+00` / `0.00e+00`** | 5547.57 | **4058.14 (500.1 TFLOPS/card)** | 4688.50 | **14014.38** (`min 13666.19`) | **1158.5 TFLOPS** | 32.6 |
