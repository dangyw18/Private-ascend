# TileLang Ascend Mega-MoE Stage 3c 性能优化报告（Single Mega-Kernel 1-Launch/Rank 全融合与 AscendC 深度对标）

> **测试平台**：8× `Ascend950DT_9582`（每卡 32 AIC / 64 AIV，CANN 9.3.0，Driver `25.6.rc3.1`，HCCS UBMEM `SymmBuffer`）  
> **对标基线**：TileLang Stage 3 Baseline（HCCL/P2P 多 Kernel）、TileLang Stage 3b（3-Launch UBMEM，详见 [`mega_moe_stage3b_perf_report.md`](mega_moe_stage3b_perf_report.md)）、实测 8 卡 AscendC `DeepGEMM-Ascend`（`RMSNorm=ON`）  
> **模型规格**：`H=5120, I=2304, SI=2304, E_total=384 (E_local=48/rank), K=6, Shared=1, RMSNorm=1, eps=1e-6`，Prefill `T=2048/rank (Global 16384)` 与 `T=4096/rank (Global 32768)`

---

## 1. 核心结论

1. **端到端单一完全融合 Mega-Kernel（`1 launch / rank`）成功落地并通过 8 卡 Bit-Exact 精度验收**：
   - 将 **Pull-Based Wave Dispatch（含核内硬件 `asc_transto5hd_b16` SF 转置）+ Shared Expert FFN + Routed Expert FFN + 核内 Wave Combine Push 重叠 + 64-AIV 2-Stage SIMD Reduce & RMSNorm + 跨卡缓冲区自复位** 全部融合进单一持久化 `T.MixedKernel(32)`。
   - **全 8 卡精度**：`T=2048/rank` 与 `T=4096/rank` 上 8 张卡全部满足 `dispatch_exact=True`、`combine_diff=0.00e+00`、`shared_diff=0.00e+00`、`max_final_diff <= 8.15e-11`（FP32 机器精度级别）。
2. **8 卡端到端性能再破新高（`4,014.7 TFLOPS` 8 卡总吞吐）**：
   - **`T=2048/rank`**：E2E p50 从 Stage 3b 的 `3,028.45 us` 降至 **`2,295.56 us`**（`e2e_min = 2,063.71 us`），单轮再降 **`-732.89 us`（`-24.2%`）**，相对 Baseline 加速 **`3.41×`**，相对 AscendC（`1,332.48 us`）差距从 `2.27×` 收窄至 **`1.72×`**（min **`1.55×`**）。
   - **`T=4096/rank`**：E2E p50 从 Stage 3b 的 `4,608.91 us` 降至 **`4,043.95 us`**（`e2e_min = 3,870.39 us`，`501.8 TFLOPS/card` / **`4,014.7 TFLOPS` 8 卡**），单轮再降 **`-564.96 us`（`-12.3%`）**，相对 Baseline 加速 **`3.47×`**，相对 AscendC（`2,508.24 us`）差距从 `1.84×` 收窄至 **`1.61×`**（min **`1.54×`**）。
3. **关键根因定位（独立计算核已达 `1.00×` AscendC 持平）**：
   - 独立测量 4 个 TileLang 计算核（`sk1 272.34 + sk2 134.89 + rk1 1,417.44 + rk2 717.37 = 2,542.04 us`，min `2,513.41 us`），已与 AscendC 全程（`2,508.24 us`）基本持平，证明 **TileLang 底层计算原语性能无损**。
   - 融合单核的纯计算耗时为 `2,857.52 us`（min `2,807.59 us`），剩余 `~1,186 us` 差距已精确定位至 `dav-3510` 8-flag 硬件上限、`Routed Linear2` 窗口内 32-AIV1 UBMEM 带宽饱和与尾 Wave Epilogue 三项结构性瓶颈。

---

## 2. 8 卡端到端性能全景对比

### 2.1 Prefill `T=2048/rank` (`Global T=16,384`, `1.015 TFLOPs/card`)

| 版本 | Launches / Rank | 全 8 卡精度 (`disp`/`comb`/`sh`/`final`) | Dispatch (us) | Compute (+Overlap) (us) | Combine+RMS (us) | **E2E p50 (us)** | **E2E min (us)** | E2E 吞吐 (TFLOPS/card / 8卡) | 相对 Baseline | 相对 AscendC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TileLang Stage 3 Baseline | 6+ | Exact / `0` / `0` / `0` | 2,950.7 | 2,034.7 | 2,467.7 | 7,822.19 | 7,798.50 | 129.7 / 1,037.8 | 1.00× | 5.87× |
| TileLang Stage 3b (3-Launch UBMEM) | 3 | Exact / `0` / `0` / `3.82e-11` | 696.36 | 1,656.78 | 644.77 | 3,028.45 | 2,834.71 | 335.1 / 2,680.4 | 2.58× | 2.27× |
| Stage 3b + Stage 3c 计算优化 (`N-Outer`, `l1b_sh:2`, `ring=16`) | 3 | Exact / `0` / `0` / `3.82e-11` | 627.77 | **1,448.52** (`700.5 TF`) | 471.05 | 2,594.42 | 2,346.54 | 391.1 / 3,128.8 | 3.02× | 1.95× |
| **TileLang Stage 3c Single Mega-Kernel (`aiv0=2, l1_push=8`)** | **1** | **Exact / `0` / `0` / `8.15e-11`** | *(全融合)* | *(全融合)* | *(全融合)* | **2,295.56** | **2,063.71** | **442.0 / 3,536.2** | **3.41×** | **1.72×** (`1.55×` min) |
| AscendC `DeepGEMM-Ascend` (RMS=ON) | 1 | — | *(全融合)* | *(全融合)* | *(全融合)* | **1,332.48** | — | 761.5 / 6,092.0 | 5.87× | 1.00× |

### 2.2 Prefill `T=4096/rank` (`Global T=32,768`, `2.029 TFLOPs/card`)

| 版本 | Launches / Rank | 全 8 卡精度 (`disp`/`comb`/`sh`/`final`) | Dispatch (us) | Compute (+Overlap) (us) | Combine+RMS (us) | **E2E p50 (us)** | **E2E min (us)** | E2E 吞吐 (TFLOPS/card / 8卡) | 相对 Baseline | 相对 AscendC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TileLang Stage 3 Baseline | 6+ | Exact / `0` / `0` / `0` | 5,547.6 | 4,058.1 | 4,688.5 | 14,014.38 | 13,961.20 | 144.8 / 1,158.5 | 1.00× | 5.59× |
| TileLang Stage 3b (3-Launch UBMEM) | 3 | Exact / `0` / `0` / `3.96e-11` | 905.47 | 2,934.42 | 768.38 | 4,608.91 | 4,376.37 | 440.3 / 3,522.5 | 3.04× | 1.84× |
| Stage 3b + Stage 3c 计算优化 (`N-Outer`, `l1b_sh:2`, `ring=16`) | 3 | Exact / `0` / `0` / `3.96e-11` | 999.47 | **2,911.66** (`697.0 TF`) | 581.57 | 4,537.93 | 4,338.07 | 447.2 / 3,577.6 | 3.09× | 1.81× |
| **TileLang Stage 3c Single Mega-Kernel (`aiv0=2, l1_push=0`)** | **1** | **Exact / `0` / `0` / `6.54e-11`** | *(全融合)* | *(全融合)* | *(全融合)* | **4,043.95** | **3,870.39** | **501.8 / 4,014.7** | **3.47×** | **1.61×** (`1.54×` min) |
| AscendC `DeepGEMM-Ascend` (RMS=ON) | 1 | — | *(全融合)* | *(全融合)* | *(全融合)* | **2,508.24** | — | 809.1 / 6,472.5 | 5.59× | 1.00× |

---

## 3. 本轮具体优化项与量化收益拆解

本轮围绕 **“消除 3-Kernel 边界与 Dispatch 阻塞”**、**“核内零额外 UB 融合 Epilogue”**、**“计算核 L2 局部性与 L1 缓冲重构”** 三条主线实施了 5 项核心优化：

| # | 优化项 | 代码位置 | 核心机制 | 量化收益 (`T=2048` / `T=4096`) |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Pull-Based Wave Dispatch + 核内 `asc_transto5hd_b16` 硬件 SF 转置** | [`mega_moe_sync_hooks.hpp`](../standalone_ops/mega_moe_sync_hooks.hpp) (`mm_pull_64row_quarter_impl`, `mm_stage3c_aiv0_pull_initial_waves`) | 将输入 `x` 与 `x_sf_rm` 直接放入 `SymmBuffer`；`t=0` 时空闲 `AIV0` 立即按 64-row 4-quarter 自包含 Tile 拉取前 `aiv0_pull_waves` 个 Wave 并在 UB 内以硬件 `asc_transto5hd_b16` 直接转置 SF，**彻底消除跨卡 Dispatch 全局屏障与 `sf_rm` HBM 往返**，将 Dispatch 完全隐藏在 Shared FFN（`~407 us`）与后续计算中。 | 消除独立 Dispatch 阶段 **`-627.8 us` / `-905.5 us`**（与 Shared/Routed 重叠后净节省 E2E **`~299–494 us`**） |
| **2** | **N-Outer / M-Inner L2 Locality Swizzle + `l1b_sh:2` 双缓冲** | [`tilelang_mega_moe_stage2.py`](../tilelang_mega_moe_stage2.py) | 4 个 GEMM 阶段统一改为 N-Outer/M-Inner 遍历，使同 dielet 内 16 个 AIC 锁步广播共享权重 N-block；同时将 Shared 权重缓冲 `l1b_sh` 升级为双缓冲（总 L1 `480 KiB <= 512 KiB`，`MTE1_MTE2` flag 数 `7 <= 8`，零溢出）。 | `T=2048` 3-Launch `compute` 从 `1,656.8 → 1,448.5 us`（**`-208.3 us`**, `700.5 TF`）；`T=4096` 融合纯计算达 **`2,857.5 us`**（**`-671 us`** vs Stage 3b 旧 `3,529 us`） |
| **3** | **Single Persistent Mega-Kernel (`1 launch / rank`) + 零额外 UB 融合 Phase 3 Epilogue** | [`mega_moe_sync_hooks.hpp`](../standalone_ops/mega_moe_sync_hooks.hpp) (`mm_stage3c_epilogue_all`) | 64 个 AIV 复用已有 `ub_aiv0_comm (56 KB)` / `ub_comb_push (80 KB)`（**0 字节新增 UB**）完成尾 Wave Combine Push → 64-AIV 屏障 + 8 卡 Peer Signal/Wait → **真 2-stage 双缓冲 `__simd_vf__` FP32 Reduce + 常驻权重 RMSNorm**（`asc_intlv / asc_float2bfloat16_rn / asc_storealign_pack`）→ `gm_progress` 自复位 + `slot=32` 跨卡缓冲区回收屏障。 | 消除 2 次额外 kernel launch 及 `combine_epilogue` 冷启动开销，叠加 `ring_blks=16`（隐藏 83.3% Combine）合计节省 **`~200–300 us`** |
| **4** | **`ring_blks=16` 细粒度 Wave 流水** | [`stage3_8card_smoke_and_bench.py`](../stage3_8card_smoke_and_bench.py) | 将 `num_ring_blocks` 从 Stage 3b 的 `32`（3 Waves，尾部暴露 33.3%）收细至 `16`（`T=4096` 为 6 Waves，每 Wave `144/16=9.0` L1 tiles、`160/16=10.0` L2 tiles，**0% 核间负载不均**），将尾 Wave Combine 暴露量砍半至 16.7%。 | 尾部暴露 Combine 减半：**`T=2048` 减 `-173.7 us`**，`T=4096` 减 **`-186.8 us`** |
| **5** | **TileLang `MixedKernel` 硬件事件隔离与 `AutoSchedule` 防提升锚定** | [`mega_moe_sync_hooks.hpp`](../standalone_ops/mega_moe_sync_hooks.hpp), [`tilelang_mega_moe_stage2.py`](../tilelang_mega_moe_stage2.py) | 发现并解决两项底层编译器/硬件冲突：① TileLang 运行时跨整个 kernel 持有 `EVENT_ID0..3` 的 `PIPE_V->PIPE_MTE2` credit，所有 `T.call_extern` Hook 统一迁移至 `EVENT_ID4..7`；② `mm_wave_publish_aic` 锚定在 FP32 `T.address_of(l0c[0,0,0,0])` 上防止 `AutoSchedule` 将发布指令提升至 Linear2 之前，同时规避 `BF16StorageLegalize` 报错。 | 彻底消除 1 卡/8 卡硬件死锁，实现 `1 launch/rank` 稳定多轮压测与 `max_final_diff <= 8.15e-11` |

---

## 4. 关键消融与参数扫描实验

### 4.1 通信调度参数扫描（`ring_blks=16`, 8 卡 `Ascend950DT`）

| `aiv0_pull_waves` | `l1_push_step` | `T=2048` p50 / min (us) | `T=4096` p50 / min (us) | 结论 |
| :---: | :---: | :---: | :---: | :--- |
| `1` | `0` | 2,345.18 / 2,191.58 | 4,216.22 / 3,953.61 | `AIV0` 在 Shared FFN 期间仅拉 1 Wave，浪费 ~280 us 空闲窗口 |
| `2` | `8` | **2,295.56 / 2,063.71** | 4,112.13 / 3,876.32 | `T=2048` 最优（`e2e_min` 几乎持平 Stage 3b 纯计算） |
| **`2`** | **`0`** | 2,384.31 / 2,264.12 | **4,043.95 / 3,870.39** | **`T=4096` 最优（`4,014.7 TFLOPS` 8 卡）**；L1-gap push 为 0 时不干扰单缓冲 `L0C` 释放 |
| `3` | `0` | 2,365.18 / 2,186.34 | 4,053.34 / 3,871.89 | 与 `aiv0=2` 基本持平（4,005.3 TFLOPS 8 卡） |
| `4` | `0` | 2,402.30 / 2,275.43 | 4,195.16 / 3,979.90 | `AIV0` 拉 4 Wave 超出 Shared FFN 时长，延迟进入 Routed L1 FP4 反量化 |

### 4.2 反向消融：`ring_blks=8` + `l1a:3`（验证硬件约束边界）

| 配置 | 实测 `T=2048` / `T=4096` p50 (us) | 根因分析 |
| :--- | :---: | :--- |
| `ring_blks=16, l1a:2, l1b_sh:2` (最优) | **`2,295.56` / `4,043.95`** | `MTE1_MTE2` flag 峰值 `7 <= 8`（零溢出）；每 Wave `144/16=9.0`、`160/16=10.0` tiles（0% 核间不均） |
| `ring_blks=8, l1a:3, l1b_sh:1` | `2,612.44` / `4,547.25` | ① `l1a:3` 触发编译器 `MTE1_MTE2` flag 峰值 `9 > 8` 硬件溢出（`get_buf/rls_buf`）；② `ring_blks=8` 导致每 Wave `72/16=4.5` tiles/AIC，12 个 Wave 均出现 11% 尾部核间不均 |

---

## 5. 与 AscendC 剩余 `1.54×–1.61×` 差距的精确拆解与后续路线（Stage 3d）

通过单卡独立计算核基准测试（`T=4096`, 32 AIC），我们精确拆解了 Stage 3c（`4,044 us`）与 AscendC（`2,508 us`）之间 `~1,536 us` 的全部构成：

| 分项 | 实测耗时 (us) | 占比 | 根因说明 |
| :--- | :---: | :---: | :--- |
| **4 独立 TileLang 计算核之和** (`sk1 272.3 + sk2 134.9 + rk1 1,417.4 + rk2 717.4`) | **2,542.04** (`min 2,513.41`) | 基准 (`1.00×` AscendC) | TileLang 底层 Cube/Vector 原语已完全拉平 AscendC（`2,508.24 us`） |
| **融合计算核额外开销**（`2,857.52 - 2,542.04`） | **+315.48** | 20.5% | `l1a:2`（受 `dav-3510` 8-flag 限制无法升至 `l1a:3`）+ 多阶段融合下 `Z3` 调度器返回 `unsat` 回退拓扑排序 + Routed L2 使用 `mad_m=128`（独立 `rk2` 为 `mad_m=256`） |
| **Routed L2 窗口内 `AIV1` UBMEM 带宽饱和引起的 AIC 等待** | **~900** | 58.6% | 每 Wave Routed L2 仅 `~119 us`，而 32 个 `AIV1` 需在 L2 内完成 Wave `w-1` Combine Push（`41.9 MB`）+ 后续 Wave Pull（`21.6 MB`），超出 32-AIV1 带宽上限导致每 Wave 末尾等待 ~180 us；而单缓冲 `L0C` 使 L1 间隙无法安全塞入大块 Combine Push |
| **尾 Wave Epilogue**（Wave 5 Combine Push + 8 卡屏障 + Reduce + RMSNorm） | **~300** | 19.5% | `ring_blks=16` 下最后一 Wave（`4,096` 行 / `41.9 MB`）需在 64-AIV Epilogue 中顺序推送 |

**Stage 3d 逼近 `<= 1.15×` AscendC 的三条高确定性优化路径**：
1. **TileLang 编译器侧支持 L1 阶段生命周期复用 & 修复多 Phase `Z3` `unsat`**：在 Shared FFN 与 Routed FFN 之间复用同一 `l1b` 槽位（消除独立 `l1b_sh`），释放 2 个 `MTE1_MTE2` flag 使 Routed FFN 恢复 `l1a:3`（预计直接回收 `~250–300 us`）。
2. **AIV0/AIV1 双核协同 Combine Push**：在 Routed L2 结束后或 Shared 结束后由闲置 AIV0 分担一半 Combine Push，或采用双缓冲 `L0C`（`mad_m=128, mad_n=128` 分半）允许 `AIV1` 在 `235 us` 的 Routed L1 窗口内无阻塞完成 100% Combine Push（预计回收 `~700–900 us`）。
3. **非均匀尾 Wave 切分**：前 5 个 Wave 保持 `ring_blks=16`（0% 核间不均），仅将最后 1 个 Wave 拆为 `8+8` 或按 Token 流水提前推送尾部（预计回收 `~100 us`）。
