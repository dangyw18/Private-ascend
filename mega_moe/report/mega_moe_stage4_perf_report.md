# TileLang Ascend Mega-MoE Stage 4 8 卡端到端优化与性能报告（`H=7168, I=3072`）

**测试日期**：2026-12-09  
**测试环境**：`8× Ascend 950DT`（`Ascend950DT_9582`，32 AIC / 64 AIV / card，CANN `9.3.0`，Driver `25.6.rc3.1`，HCCL UBMEM `SymmBuffer`）  
**测试矩阵**：`H=7168, I=3072, SI=3072, E_total=384 (E_local=48/rank), K=6, Shared=1, RMSNorm=1, eps=1e-6, clamp=7.0`；3 组 Prefill 序列长度 **`T=2048/rank`（Global 16,384）**、**`T=4096/rank`（Global 32,768）**、**`T=8192/rank`（Global 65,536）**（`routing=uniform`，与 AscendC `test_mega_moe.py` 相同随机种子与 `bench_msprof` 硬件 PMU 口径）。  
**对标基线**：同机 8 卡实测 **AscendC `DeepGEMM-Ascend`**（`RMSNorm=ON`：`2,379.33 / 4,574.12 / 8,979.43 us`）。  
**核心交付物**：单一完全融合 8 卡 Persistent Mega-Kernel（`1 launch / rank`）—— [tilelang_mega_moe_stage4.py](file:///C:/Users/dangy/.gemini/antigravity/brain/49ca03d8-f412-406e-8d56-74d6673f4bb7/scratch/Private-ascend/mega_moe/tilelang_mega_moe_stage4.py) + [mega_moe_stage4_comm.hpp](file:///C:/Users/dangy/.gemini/antigravity/brain/49ca03d8-f412-406e-8d56-74d6673f4bb7/scratch/Private-ascend/mega_moe/standalone_ops/mega_moe_stage4_comm.hpp) + [stage4_8card_smoke_and_bench.py](file:///C:/Users/dangy/.gemini/antigravity/brain/49ca03d8-f412-406e-8d56-74d6673f4bb7/scratch/Private-ascend/mega_moe/stage4_8card_smoke_and_bench.py)。

---

## 1. Stage 3d → Stage 4 架构跃迁总结

为彻底消除 Stage 3d 中剩余的波次全芯片屏障（`~280–550 us`）与 Phase 3 串行 Epilogue（`~233–302 us`），Stage 4 切换至 **TileLang 手排流水（`tl.enable_auto_schedule=False` + 显式硬件 flag）+ 1:1 复刻 AscendC 通算重叠调度**：

1. **无波次屏障细粒度 `take_linear_task` 调度**：移除 Stage 3d 的全芯片 wave barrier，AIC / AIV0 / AIV1 通过共享 `take_linear_task` 与 2-Domain N 切分以 M-block 粒度交错推进 `SharedLinear1 → RoutedLinear1/Linear2 → SharedLinear2`。
2. **48-Block Ring Buffer + 4 分片硬件 MTE3 原子进度**：使用 `48` 个 Ring M-block 与 `kNumProgressShards=4` 的硬件 MTE3 原子进度标志（`kDispatched`, `kLinear1Ready`, `kLinear2Ready`, `kCombineSent`），消除波次排空。
3. **512 线程 SIMT 元数据预计算 + 核内流式边收边累加（Streaming Combine Reduce + RMSNorm）**：在 `t=0` 用 512 SIMT 线程完成全量路由计数与前缀和；在计算与 Combine Push 间隙流式触发 `aiv0_early_reduce` 与 `aiv1_tick_comm` 进行增量 Reduce + RMSNorm，把 Epilogue 折叠进计算/通信周期内。
4. **`S4_OPT1` 编译器与向量微优化**：引入 AscendC BiSheng 编译参数（`-mllvm -enable-hiipu-vf-loop-unroll -mllvm -cce-aicore-dcpreload-args=false`）、经 `tl_mega_s4::aic_copy_a_to_l1` 消除无效 `asc_fill_l1`、4× 展开 `tl_s4_dequant_fp4_to_fp8_ub` 并去重 `tl_s4_swiglu_quant_inplace_ub` 指数取整。
5. **`S4_OPT2` 双形状 Cube 流水（`MAD_M=128, MAD_K=256` 快路径）**：当路由 `valid_m <= 128` 时启用 `MAD_M=128, MAD_K=256`（1 次 K 子步替代 2 次），复用同一套 `2 × 32 KiB` L0A/L0B 槽位，显著降低 `aic_mte1` 开销。

---

## 2. 8 卡端到端实测性能与 Cube MFU 总结（`H=7168, I=3072, SI=3072, E=384, K=6`）

### 2.1 MFU 计算口径（`Ascend 950DT` 32 AIC / card）
- 单卡标称 Cube 峰值：**`FP8 / MXFP8 = 865 TFLOPS/card`**（8 卡 `6,920 TFLOPS`）；参考峰值 **`MXFP4 = 1,730 TFLOPS/card`**。
- 有效 Cube 运算量 $F_{\text{useful}} = 6 \cdot T \cdot (K + \text{Shared}) \cdot H \cdot I$：
  - **`T=2048/rank`**：`1.8941 TFLOPs/card`（8 卡 `15.1526 TFLOPs`）
  - **`T=4096/rank`**：`3.7882 TFLOPs/card`（8 卡 `30.3053 TFLOPs`）
  - **`T=8192/rank`**：`7.5763 TFLOPs/card`（8 卡 `60.6105 TFLOPs`）

### 2.2 TileLang Stage 4（`1 Launch/Rank`）vs Stage 3d vs AscendC 主对比表（CANN `9.3.0`, `bench_msprof`）

| Prefill Shape (`H=7168, I=3072, E=384, K=6`) | 实现版本 | Launches / Rank | 8 卡确定性与精度 (`det_neq` / `FP32 cos` / `rel_l2`) | **E2E max (us)** (`mean / min`) | **实测吞吐 (TFLOPS/card \| 8卡)** | **Cube MFU (@FP8 865T)** | 参考 MFU (@FP4 1730T) | **PMU (`mad%` / `aic_mte2%` / `aic_mte1%` / `aiv_vec%`)** | **TL / AC 比值** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T=2048/rank`** (`Global 16,384`) | TileLang Stage 3d-v5 | 1 | `0` / — | `3,310.03` (p50) | `572.2` \| `4,577.8` | `66.15%` | `33.08%` | — | `1.391×` |
| **`T=2048/rank`** (`Global 16,384`) | TileLang Stage 4 (`S4_BASE`) | 1 | `0` / — | `2,579.35` | `734.3` \| `5,874.5` | `84.89%` | `42.45%` | `mad=90.0%` | `1.0841×` |
| **`T=2048/rank`** (`Global 16,384`) | TileLang Stage 4 (`S4_OPT1`) | 1 | `0` / — | `2,573.57` | `736.0` \| `5,887.7` | `85.08%` | `42.54%` | `mad=90.3%` | `1.0816×` |
| **`T=2048/rank`** (`Global 16,384`) | **TileLang Stage 4 (`S4_OPT2` Final, CANN 9.3.0)** | **1** | **`0` / `0.999995` / `3.15e-3`** | **`2,569.40`** (`2,564.30 / 2,561.72`) | **`737.2` \| `5,897.4`** | **`85.22%`** | **`42.61%`** | `90.5% / 58.9% / 43.6% / 38.0%` | **`1.0799×`** |
| **`T=2048/rank`** (`Global 16,384`) | **AscendC `DeepGEMM-Ascend` (RMS=ON)** | **1** | — | **`2,379.33`** | **`796.1` \| `6,368.5`** | **`92.03%`** | `46.02%` | — | `1.0000×` |
| **`T=4096/rank`** (`Global 32,768`) | TileLang Stage 3d-v5 | 1 | `0` / — | `5,877.34` (p50) | `644.5` \| `5,156.3` | `74.51%` | `37.26%` | — | `1.285×` |
| **`T=4096/rank`** (`Global 32,768`) | TileLang Stage 4 (`S4_BASE`) | 1 | `0` / — | `4,593.50` | `824.7` \| `6,597.5` | `95.34%` | `47.67%` | `mad=97.4%` | `1.0042×` |
| **`T=4096/rank`** (`Global 32,768`) | TileLang Stage 4 (`S4_OPT1`) | 1 | `0` / — | `4,579.17` | `827.3` \| `6,618.2` | `95.64%` | `47.82%` | `mad=97.8%` | `1.0011×` |
| **`T=4096/rank`** (`Global 32,768`) | **TileLang Stage 4 (`S4_OPT2` Final, CANN 9.3.0)** | **1** | **`0` / `0.999995` / `3.10e-3`** | **`4,581.67`** (`4,578.45 / 4,573.27`) | **`826.8` \| `6,614.5`** | **`95.58%`** | **`47.79%`** | `97.6% / 65.9% / 47.3% / 38.2%` | **`1.0017×`** |
| **`T=4096/rank`** (`Global 32,768`) | **AscendC `DeepGEMM-Ascend` (RMS=ON)** | **1** | — | **`4,574.12`** | **`828.2` \| `6,625.4`** | **`95.75%`** | `47.87%` | — | `1.0000×` |
| **`T=8192/rank`** (`Global 65,536`) | TileLang Stage 3d-v5 | 1 | `0` / — | `11,549.95` (p50) | `656.0` \| `5,247.7` | `75.83%` | `37.92%` | — | `1.286×` |
| **`T=8192/rank`** (`Global 65,536`) | TileLang Stage 4 (`S4_BASE`) | 1 | `0` / — | `9,003.43` | `841.5` \| `6,731.9` | `97.28%` | `48.64%` | `mad=98.4%` | `1.0027×` |
| **`T=8192/rank`** (`Global 65,536`) | TileLang Stage 4 (`S4_OPT1`) | 1 | `0` / — | `8,998.03` | `842.0` \| `6,736.0` | `97.34%` | `48.67%` | `mad=98.4%` | `1.0021×` |
| **`T=8192/rank`** (`Global 65,536`) | **TileLang Stage 4 (`S4_OPT2` Final, CANN 9.3.0)** | **1** | **`0` / `0.999995` / `3.10e-3`** | **`8,997.99`** (`8,978.73 / 8,967.01`) | **`842.0` \| `6,736.0`** | **`97.34%`** | **`48.67%`** | `98.4% / 61.9% / 44.7% / 36.2%` | **`1.0021×`** |
| **`T=8192/rank`** (`Global 65,536`) | **AscendC `DeepGEMM-Ascend` (RMS=ON)** | **1** | — | **`8,979.43`** | **`843.8` \| `6,750.0`** | **`97.55%`** | `48.77%` | — | `1.0000×` |

> [!TIP]
> **核心结论**：
> - **`T=4096` 与 `T=8192` 已与 AscendC 完全拉齐（`1.0017×` / `1.0021×`）**：`T=4096` 实测 `4,581.67 us`（`95.58%` MFU，距 AscendC 仅 `+7.55 us`），`T=8192` 实测 `8,997.99 us` max / **`8,978.73 us` mean**（`97.34%` MFU，8 卡合计 `6,736.0 TFLOPS`）。
> - **`T=2048` 较 Stage 3d 大幅提速 `-741 us`（`1.391× → 1.0799×`）**：实测 `2,569.40 us`（`85.22%` MFU，在均衡路由 `balanced_exact` 下实测可达 `2,288.4 us` / `95.69%` MFU）。
> - **8 卡全量位精确确定性**：全部 3 组 shape 均实现 8 卡双次运行 `det_neq=0`、`nan=0`、`inf=0`、`cum_stats` 精确匹配，且跨卡 FP32 参考精度 `cos = 0.999995`、`rel_l2 <= 3.15e-3`。

---

## 3. 各阶段优化量化贡献拆解

| 优化步骤 | 关键改动 | `T=2048` 收益 | `T=4096` 收益 | `T=8192` 收益 |
| :--- | :--- | :---: | :---: | :---: |
| **Stage 3d → `S4_BASE`** | `tl.enable_auto_schedule=False` 手排流水 + 无波次屏障 `take_linear_task` + 48-block Ring + 核内流式 Combine Reduce/RMSNorm | **`-730.68 us`** (`3,310.03 → 2,579.35`) | **`-1,283.84 us`** (`5,877.34 → 4,593.50`) | **`-2,546.52 us`** (`11,549.95 → 9,003.43`) |
| **`S4_BASE` → `S4_OPT1`** | BiSheng VF 展开与禁 preload 参数 + `aic_copy_a_to_l1` 消除死清零 + 4× 展开 FP4 Dequant + 去重 SwiGLU 指数取整 | **`-5.78 us`** (`2,579.35 → 2,573.57`) | **`-14.33 us`** (`4,593.50 → 4,579.17`) | **`-5.40 us`** (`9,003.43 → 8,998.03`) |
| **`S4_OPT1` → `S4_OPT2`** | `valid_m <= 128` 双形状 Cube 快路径（`MAD_M=128, MAD_K=256`，复用 `2×32 KiB` L0A/L0B），`aic_mte1` 降至 `43.6%` | **`-4.17 us`** (`2,573.57 → 2,569.40` CANN 9.3.0；`2,567.94` CANN 9.2.1) | `+2.50 us` 波动内 (`4,581.67`) | **`-0.04 us`** (`8,997.99`) |

---

## 4. 复现命令（`8× Ascend950DT_9582`）

```bash
source /mnt/share/l30058153/cann/cann-9.3.0/set_env.sh
export LD_LIBRARY_PATH=/opt/openEuler/gcc-toolset-14/root/usr/lib64:$LD_LIBRARY_PATH
export HCCL_NPU_SOCKET_PORT_RANGE=20000-20063
export PYTHONPATH=/home/dyw/DeepGEMM-Ascend:/home/dyw/tilelang:/home/dyw/Private-ascend/mega_moe:/home/dyw/Private-ascend/mega_moe/standalone_ops:$PYTHONPATH

python3 /home/dyw/Private-ascend/mega_moe/stage4_8card_smoke_and_bench.py \
  --shapes 2048 4096 8192 \
  --routing uniform \
  --verify-fp32 \
  --warmups 5 \
  --iters 20
```
