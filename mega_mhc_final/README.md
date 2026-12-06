# `mega_mhc_final` — 自包含高性能 TileLang Mega mHC（Ascend 950DT）

本目录为**完全自包含**的最简交付包（零 `TileKernels` / `DeepGEMM-Ascend` 仓库依赖，仅需 `torch`、`torch_npu`、`tilelang` 与 CANN 9.3.0），包含 5 个文件：

| 文件 | 作用 |
|---|---|
| `README.md` | 算子融合边界、输入输出规格、算法改写点与 `msprof op` BWU 评测说明 |
| `mega_mhc_kernel.py` | Prefill / 训练版（大 `T` 推荐）：自包含 3 核 `@T.macro` 融合内核（`Kernel A` + `Kernel B1` + `Kernel B2`，`h_blk=1792`）及入口 `mega_mhc_fused` |
| `mega_mhc_kernel_decode.py` | Decode 版（小 `T <= 256` 推荐）：自包含单大核 AIC+AIV `T.MixedKernel` 及入口 `mega_mhc_decode` |
| `test.py` | 精度验证（`--mode acc`）、独立冷 L2 Event / `msprof op` 采集入口（`--mode prof`）与 CSV 自动解析（`--parse-msprof`） |
| `run.sh` | 一键执行 `T=4096, H=7168` 精度验证 + 冷 L2 Event + `msprof op` 采集 + BWU 计算 |

---

## 1. 算子融合边界与架构

实现 DeepSeek-V4.1-Flash / `DeepGEMM-Ascend` 等价的 **Shifted Mega mHC** 端到端算子（强 Memory-Bound）。

### 融合边界（跨子层边界）

单次算子调用完整覆盖以下跨子层链路：

```text
上一子层输出 x + 残差流 residual
  ──► [1] 上一子层 HC Post（更新 4 路残差流 new_residual）
        ├──► [2a] 下一子层 HC Pre（Shifted：复用上一步预计算的 shifted_prev_mix 坍缩残差流）
        │      ──► [3] 下一子层 RMSNorm（+ 可选 per-32 UE8M0 FP8 E4M3 量化，输出 y_bf16 / y_fp8 / y_sf）
        └──► [2b] 下一子层 HC Mixes（基于 new_residual 计算 Prenorm GEMM + HC RMS + Split + 20 轮 Sinkhorn，
                   产出 new_prev_mix / new_post_mix / new_comb_res_mix 供后续子层使用）
```

> **Shifted 调度说明**：`HC Pre` 消费的是上一步已算好的 `shifted_prev_mix`（打破 `HC Mixes -> HC Pre` 的串行依赖），因此主数据流（`HC Post -> HC Pre -> RMSNorm/Quant`）与系数支路（`HC Mixes`）在数学上可解耦并行，同时外部视角等价于 **上一子层 `HC Post` → 下一子层 `HC Mixes + HC Pre` → 下一子层 `RMSNorm`（+ 可选 `FP8 量化`）**。

### 内部核划分（`mega_mhc_kernel.py`）

1. **Kernel A (`get_mhc_post_pre_norm_quant_fused_kernel_asc`, AIV 核, `H=7168` 自动选 `h_blk=1792`)**：
   - `@T.macro mhc_post_tile_macro` (**改写点 1**): `new_residual = residual @ comb_res_mix + post_mix * x`（舍入 BF16 写回 GM）
   - `@T.macro mhc_pre_apply_tile_macro` (**改写点 2**): `norm_in = sum_m(shifted_prev_mix * new_residual)` 并同步统计 `hc_sqr_sum`
   - `@T.macro mhc_norm_quant_tile_macro` (**改写点 3**): `RMSNorm -> y_bf16` + 可选 per-32 UE8M0 `FP8 E4M3` 量化 (`y_fp8`, `y_routed_sf`)
2. **Kernel B1 (`tf32_hc_prenorm_gemm`, AIC+AIV `T.MixedKernel`)**：
   - TF32 Cube Prenorm GEMM：`out_mul = new_residual.view(T, 4*H) @ fn.T`（BF16 直输，零 Cast）
3. **Kernel B2 (`mhc_shifted_mix_epilogue_asc`, AIV 核)**：
   - `@T.macro mhc_reduce_rms_macro` (**改写点 4**): split-K 归约 + 乘 `rsqrt(hc_sqr_sum / (4*H) + hc_norm_eps)`
   - `@T.macro mhc_split_mixes_macro` (**改写点 5**): 切分 24 维为 `pre[4]` / `post[4]` / `comb[16]` 并施加 `scale/base/sigmoid`
   - `@T.macro mhc_sinkhorn_macro` (**改写点 6**): 20 轮 4×4 Sinkhorn 双随机矩阵投影

---

## 2. 输入输出张量规格（`hc_mult = 4`, `N = 24`）

| 参数名 | 方向 | Shape | Dtype | 说明 |
|---|---|---|---|---|
| `x` | Input | `[T, H]` | `bfloat16` | 上一子层输出（`H % 256 == 0`，`H % 1024 == 0` 最优） |
| `residual` | Input | `[T, 4, H]` | `bfloat16` | 4 路 HyperConnection 残差流 |
| `shifted_prev_mix` | Input | `[T, 4, 1]` | `float32` | 上一步产生的 pre 混合系数 |
| `post_mix` | Input | `[T, 4, 1]` | `float32` | 当前步 post 混合系数 |
| `comb_res_mix` | Input | `[T, 4, 4]` | `float32` | 当前步 4×4 残差混合矩阵 |
| `fn` | Input | `[24, 4*H]` | `float32` | Prenorm GEMM 权重矩阵 |
| `mix_scales` / `mix_bases` | Input | `[3]` / `[24]` | `float32` | pre/post/comb 缩放与偏置 |
| `rmsnorm_weight` | Input | `[H]` | `bfloat16` | RMSNorm 权重 |
| `new_residual` | Output | `[T, 4, H]` | `bfloat16` | 更新后的 4 路残差流 |
| `new_prev_mix` / `new_post_mix` | Output | `[T, 4, 1]` | `float32` | 供下一层使用的 pre/post 系数 |
| `new_comb_res_mix` | Output | `[T, 4, 4]` | `float32` | 经 20 轮 Sinkhorn 投影后的 4×4 矩阵 |
| `y_bf16` | Optional Out | `[T, H]` | `bfloat16` | RMSNorm BF16 输出 |
| `y_fp8` / `y_routed_sf` | Optional Out | `[T, H]` / `[T, H//64]` | `fp8_e4m3fn` / `int16` | per-32 UE8M0 FP8 量化输出与打包 SF |

---

## 3. 在任意 950DT 服务器上一键运行

```bash
# 1. 加载 CANN 9.3.0 环境（按目标服务器实际路径修改）
source /usr/local/Ascend/cann-9.3.0/set_env.sh

# 2. 一键跑精度 + msprof op 采集 + BWU 计算（默认 T=4096, H=7168）
cd mega_mhc_final
PYTHON=/path/to/your/python ./run.sh

# 如需指定其他 shape：
TOKENS=4096 HIDDEN=5120 PYTHON=/path/to/your/python ./run.sh
```

---

## 4. BWU 计算口径说明（`T=4096, H=7168, hc_mult=4`）

- **逻辑最小 HBM 流量 (`D_logical = 620.35 MB`)**：仅统计上述所有输入输出张量各读/写 1 次的理论最小字节数。
  - **逻辑有效带宽** = `D_logical / Sum(Task Duration)` → 用于**跨架构横向对比**（如 2 核版 vs AscendC vs 1 大核版）。
  - **Spec BWU** = `逻辑有效带宽 / 4000 GB/s`（昇腾 950DT 白皮书理论峰值 4 TB/s）。
- **物理 HBM 流量 (`D_physical = 855.25 MB`)**：`D_logical` + `Kernel B1` 重读 `new_residual`（`234.9 MB`），对应 `msprof op` `Memory.csv` 中真实发生的 GM 读写总量。
  - **物理 BWU** = `D_physical / Sum(Task Duration) / 峰值带宽` → 用于判断**当前算子是否已打满硬件访存管线**（本机冷 L2 实测 HBM 持续上限约 `2518 GB/s`）。
