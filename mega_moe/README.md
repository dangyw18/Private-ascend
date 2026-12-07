# TileLang Ascend Mega-MoE Operators (FP8 × FP4)

High-performance TileLang operators for Ascend 950DT (`Ascend950DT_9572`, 28 AIC / 56 AIV) targeting the compute path between Dispatch and Combine in `fp8_fp4_mega_moe`.

## Files

- `fp8_fp4_grouped_gemm.py`: Optimized FP8 activation × Packed FP4 weight M-Grouped GEMM using AIV0 bit-shift FP4→FP8 NZ dequantization + direct `asc_copy_ub2l1` into AIC L1B + offline `+6` UE8M0 weight SF compensation.
- `tilelang_moe_ffn.py`: Complete Dispatch-to-Combine MoE FFN (`Fused[FP8×FP4 GroupedGEMM1 + Clamp + SwiGLU + TopK Weight + FP8 Quant]` + `FP8×FP4 GroupedGEMM2`), keeping Linear1 BF16 intermediate on-chip (L0C → AIV1 UB) and emitting col-major `INT16` UE8M0 SF directly for GEMM2.
- `tilelang_fp8_nz_ub2l1.patch`: 4-line patch for TileLang (`src/ascend/op/nd2nz.h`, `src/ascend/transform/insert_nd2nz.cc`) enabling 8-bit (`float8_e4m3_t`) NZ UB→L1 direct post-copy (`asc_copy_ub2l1`).

## Benchmark Summary (Ascend 950DT, 28 AIC, `E_local=48`, `diff=0.00e+00`)

### 1. Single GroupedGEMM (`H=5120, I=2304`)
| Shape | DeepGEMM-Ascend FP8×FP4 | TileLang Opt FP8×FP4 | Ratio (TL/DG) |
| :--- | :---: | :---: | :---: |
| GEMM1 T=256 (`m/exp=32, N=4608, K=5120`) | 436.33 us (166.1 TFLOPS) | **428.00 us (169.3 TFLOPS)** | **0.981x** |
| GEMM2 T=256 (`m/exp=32, N=5120, K=2304`) | 225.09 us (161.0 TFLOPS) | **218.66 us (165.7 TFLOPS)** | **0.971x** |
| GEMM1 T=4096 (`m/exp=512, N=4608, K=5120`) | 1548.87 us (748.7 TFLOPS) | **1545.16 us (750.5 TFLOPS)** | **0.998x** |
| GEMM2 T=4096 (`m/exp=512, N=5120, K=2304`) | 777.07 us (746.2 TFLOPS) | **782.93 us (740.6 TFLOPS)** | **1.008x** |

### 2. Dispatch-to-Combine MoE FFN (`clamp=7.0`)
| Config | AscendC Unfused (G1 + SwiGLU + G2) | TileLang Fused (K1 + K2) | Speedup |
| :--- | :---: | :---: | :---: |
| `H=5120, I=2304, m/exp=32 (T=256)` | 707.59 us (153.6 TFLOPS) | 747.67 us (145.4 TFLOPS) | 0.946x |
| `H=5120, I=2304, m/exp=512 (T=4096)` | 3463.26 us (502.3 TFLOPS) | **3060.29 us (568.4 TFLOPS)** | **1.132x** |
| `H=7168, I=3072, m/exp=32 (T=256)` | 1279.81 us (158.6 TFLOPS) | 1948.85 us (104.1 TFLOPS) | 0.657x |
| `H=7168, I=3072, m/exp=512 (T=4096)` | 5997.19 us (541.4 TFLOPS) | **5399.08 us (601.4 TFLOPS)** | **1.111x** |
