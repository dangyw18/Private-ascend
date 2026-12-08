# TileLang Mega-MoE Stage 3b 性能优化与 AscendC 对标报告

> **硬件环境**：`8× Ascend 950DT (Ascend950DT_9582)`，单卡 `32 AIC / 64 AIV`，`CANN 9.3.0` + `HCCL UBMEM (COMM_PROTOCOL_UB_MEM)`  
> **测试规格**：`H=5120, I=2304, SI=2304, E_total=384 (E_local=48/rank), K=6, Shared=1, RMSNorm=1 (eps=1e-6)`，Prefill `T=2048/rank`（Global `16384`）与 `T=4096/rank`（Global `32768`）  
> **代码交付**：已推送至 `https://github.com/dangyw18/Private-ascend.git`（`main` 分支，commit `c252bba`）

---

## 1. 核心结论：通过 `T.call_extern` 能否复用 AscendC 策略实现通信/计算性能无损？

**结论：完全可以做到单模块性能无损甚至局部反超；端到端 E2E 已实现 `3.04×` 加速（`14.01 ms → 4.61 ms`，最小 `4.38 ms`），剩余 `1.84×` E2E 差距来自 3-kernel 串行 Dispatch 与 AscendC 单 Mega-Kernel 全融合的调度差异，而非 `T.call_extern` 通信或 TileLang 计算本身存在开销。**

1. **8 卡通信带宽已完全拉平 AscendC（性能无损）**：
   - 通过 `T.import_source` + `T.call_extern` 完整复刻 `DeepGEMM-Ascend` 的 **HCCL UBMEM (`SymmBuffer`) + 24/16-stage `asc_lock` UB 流水线 + 互质 peer-spread + 硬件 `asc_transto5hd_b16` 16×16 向量 SF 转置**。
   - 独立 UBMEM 通信带宽从 Stage 3 Baseline 的 `30.8–32.6 GB/s/rank` 飙升至 **`130–160 GB/s/rank`**（对标实测 AscendC `DeepGEMM-Ascend` 的 `124.7–132.3 GB/s/rank`）；叠加核内 AIV1 Combine Push 通算重叠后，暴露通信等效带宽达到 **`199.4 GB/s/rank`**。
2. **计算核性能大幅提升，独立 4-GEMM 已超越 AscendC E2E**：
   - 单一完全融合计算核 `build_mega_moe_stage2_persistent` 纯计算耗时从 `4,058.1 us (500.1 TFLOPS/card)` 优化至 **`2,802.9 us (724.0 TFLOPS/card)`（`+44.8%`）**；开启核内 AIV1 Combine Push 重叠后，计算+2/3 Combine 通信总耗时仅 `2,934.4 us`（`+131 us` 计算增量隐藏了 `~890 us` Combine 通信，**重叠效率 `86%`**）。
   - 独立 TileLang 4-GEMM（`sk1 + sk2 + rk1 + rk2`）合计仅 **`2,446.0 us (829.7 TFLOPS/card)`**，已经快于 AscendC `DeepGEMM-Ascend` 端到端耗时（`2,508.2 us`）。
3. **全 8 卡端到端精度比特级通过**：
   - 两个 Prefill Shape 全部 8 张卡均为 **`dispatch_exact=True`、`combine_diff=0.00e+00`、`shared_diff=0.00e+00`、`max_final_diff <= 3.96e-11`**（远优于 `< 5e-6` 验收标准）。

---

## 2. 端到端实测对比：Stage 3 Baseline vs Stage 3b 优化版 vs AscendC `DeepGEMM-Ascend`

> 所有数据均在同台空闲 8× `Ascend950DT_9582` 服务器上实测（`npu-smi` 确认 0% 干扰）。

| Prefill Shape | 实现版本 | 全 8 卡精度 (`Disp / Comb / Sh / Final`) | Dispatch (us) | Compute `MixedKernel` (us / TFLOPS/card) | Combine+RMS (us) | **E2E p50 / min (us)** | **E2E 算力 (单卡 / 8 卡 TFLOPS)** | 相对 Stage 3 加速 | 相对 AscendC (TL / AC) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T=2048/rank`** (`Global 16384`) | TileLang Stage 3 Baseline | Exact / `0.00` / `0.00` / `0.00` | `2,950.7` | `2,034.7` (`498.7`) | `2,467.7` | `7,822.19` / `7,798.5` | `129.7` / `1,037.8` | `1.00×` | `5.87×` |
| **`T=2048/rank`** (`Global 16384`) | **TileLang Stage 3b (Final)** | **Exact / `0.00` / `0.00` / `3.82e-11`** | **`696.36`** | **`1,656.78`** (`612.4`, 纯算 `1,455.2` / **`697.3`**) | **`644.77`** | **`3,028.45` / `2,834.71`** | **`335.1` / `2,680.4`** | **`2.58×`** | **`2.27×`** (`2.13×` min) |
| **`T=2048/rank`** (`Global 16384`) | **AscendC `DeepGEMM-Ascend`** | — | 全融合 | 全融合 | 全融合 | **`1,332.48`** | **`761.5` / `6,092.0`** | — | `1.00×` |
| **`T=4096/rank`** (`Global 32768`) | TileLang Stage 3 Baseline | Exact / `0.00` / `0.00` / `0.00` | `5,547.6` | `4,058.1` (`500.1`) | `4,688.5` | `14,014.38` / `13,961.2` | `144.8` / `1,158.5` | `1.00×` | `5.59×` |
| **`T=4096/rank`** (`Global 32768`) | **TileLang Stage 3b (Final)** | **Exact / `0.00` / `0.00` / `3.96e-11`** | **`905.47`** | **`2,934.42`** (`691.6`, 纯算 `2,802.9` / **`724.0`**) | **`768.38`** | **`4,608.91` / `4,376.37`** | **`440.3` / `3,522.5`** | **`3.04×`** | **`1.84×`** (`1.74×` min) |
| **`T=4096/rank`** (`Global 32768`) | **AscendC `DeepGEMM-Ascend`** | — | 全融合 | 全融合 | 全融合 | **`2,508.24`** | **`809.1` / `6,472.5`** | — | `1.00×` |

---

## 3. 逐步消融实验（`T=4096/rank`, 8× Ascend950DT）

下表记录了每一轮优化对 Dispatch、Compute、Combine+RMS 及 E2E 延迟的真实收益：

| 优化阶段 | 关键改动 | Dispatch (us) | Compute (us) | Combine+RMS (us) | E2E p50 (us) | 阶段收益 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **0. Stage 3 Baseline** | 传统 `ACL_MEM_MALLOC_HUGE_FIRST_P2P` + 逐行 `call_extern` + `pipe_barrier(PIPE_ALL)` + 375 MB/rank staging 拷贝 + 逐 tile `ProgressStage` | `5,547.6` | `4,058.1` | `4,688.5` | **`14,014.4`** | Baseline (`1.00×`) |
| **1. Comm UBMEM + 流水线化** | 切至 8 进程 HCCL UBMEM (`SymmBuffer`) + 24/16-stage `asc_lock` UB Ring + 互质 peer-spread + 零拷贝视图 + 常驻 `ub_rms_w` | `1,283.5` | `3,980.0` | `1,666.0` | **`~6,930.0`** | **`-7,084 us` (`2.02×`)**（通信带宽 `32.6 → 130+ GB/s`） |
| **2. 计算核 AscendC 化** | 关闭 Stage 3 冗余 Phase 3 + 2-Domain L2 局部性切分 + `NORMAL_LAST_VICTIM` + 3-stage L1 + 修复 AIV0 SwiGLU 复制恢复 **2× UB 双缓冲** + Wave 级 `ProgressStage` | `1,283.5` | **`2,802.9`** (`724.0 TF`) | `1,666.0` | **`5,752.4`** | **`-1,177 us` (`2.44×`)**（计算 `+44.8%`） |
| **3. 核内 AIV1 Wave Combine 重叠** | `mm_aiv1_publish_and_push_wave`（`rpw=8192`, `ring_blks=32`），利用 Routed Linear2 期间空闲的 32 个 AIV1 推送前序 Wave BF16 | `1,283.5` | `2,925.9` (`+123 us`) | **`776.5`** (`-890 us`) | **`4,969.8`** | **`-783 us` (`2.82×`)**（**`86%` 重叠效率**） |
| **4. 硬件向量 SF 转置 + Reset 瘦身** | `mm_transpose_sf_all` 改用硬件 16×16 向量指令 `asc_transto5hd_b16`（`313.9 us → 15.3 us`）+ 仅重置 `num_waves+4` 个 progress slot（`36 us → ~3 us`） | **`905.5`** (`-378 us`) | `2,934.4` | **`768.4`** | **`4,608.9`** (`min 4,376.4`) | **`-361 us` (`3.04×`)**（Dispatch 降为 Baseline 的 `1/6.13`） |

---

## 4. 关键优化技术详解

### 4.1 8 卡通信优化（[tl_mega_comm.hpp](../tl_mega_comm.hpp) & [stage3_8card_smoke_and_bench.py](../stage3_8card_smoke_and_bench.py)）

1. **根本性解决传统 P2P 瓶颈：切换至 8 进程 HCCL UBMEM (`deep_gemm._C.SymmBuffer`)**
   - 诊断发现旧版 `ACL_MEM_MALLOC_HUGE_FIRST_P2P`（`0x1200...` 地址空间）存在两个硬件级致命缺陷：① 远端写入带宽封顶 `~40 GB/s/rank` 且单次读截断于 4 KB；② 本地 AIC 读取 P2P aperture 时绕过/劣化 L2 缓存，导致计算核变慢约 `45%`。
   - 复刻 `DeepGEMM-Ascend` 机制：使用 `deep_gemm._C.SymmBuffer`（`HcclCommMemReg` + `HcclChannelAcquire(COMM_PROTOCOL_UB_MEM)`），**本地为正常 L2-cached HBM（零计算惩罚），远端为高速 UBMEM 窗口（`130–160 GB/s/rank`）**，同时保留 `--comm-backend p2p` 兼容入口。
2. **整循环 `T.call_extern` + `asc_lock`/`asc_unlock` 多级 UB 流水线**
   - 取消逐行 `call_extern` 与每次拷贝后插入 `pipe_barrier(PIPE_ALL)` 的阻塞做法；改为整循环 C++ 模板 `mm_dispatch_push_all`（24-stage UB Ring）与 `mm_combine_push_all`（16-stage UB Ring）。
   - 使用硬件信号锁 `asc_lock(PIPE_MTE2, lock_id)` / `asc_unlock` ↔ `asc_lock(PIPE_MTE3, lock_id)` / `asc_unlock` 实现 HBM 读与 HCCS UBMEM 写全流水重叠，搭配 L2 cache hint（`NOTALLOC_DROP` 读源、`NOTALLOC_CLEAN` 写远端）避免污染计算数据 L2 缓存。
3. **互质 Peer-Spread 路由打散（`mm_coprime_stride`）**
   - 原按连续行遍历会导致 64 AIV 瞬时集中打向同一目标专家/同一目标卡（HCCS 单链路拥塞）。通过构造与总行数互质的步长做双射置换，让 64 AIV 同时打满全部 8 条 HCCS 链路。
4. **零拷贝 `SymmBuffer` 视图 + `asc_transto5hd_b16` 硬件 16×16 向量 SF 转置**
   - `routed_x` 与 `combine_in` 直接切片自 `sym.buffer`，彻底消除 `375 MB/rank` 本地 HBM 中转拷贝；`gm_rms_w` 仅在循环外加载 1 次常驻 UB。
   - 微基准定位到标量 SF 转置占 Dispatch 耗时 `313.88 us`。改用 Ascend 950DT 硬件 `PIPE_V` 16×16 `b16` 矩阵转置指令 `asc_transto5hd_b16`（`VA0/VA1 → VA2/VA3`，每个 `128×80` tile 仅需 5 次 `repeat=8` 向量指令）+ 2-stage UB 双缓冲 + 单条 2D 跨步 `asc_copy_ub2gm_align`，实测耗时从 **`313.88 us` 骤降至 `15.31 us`（`20.5×` 加速）**。
   - Progress 表重置从 `n_tot_mb=112` 瘦身为实际使用的 `num_waves + 4` 个 wave 槽位，再省 `~33 us`。

### 4.2 单一融合计算核优化（[tilelang_mega_moe_stage2.py](../tilelang_mega_moe_stage2.py) & [mega_moe_sync_hooks.hpp](../standalone_ops/mega_moe_sync_hooks.hpp)）

1. **Ascend 950DT 2-Domain L2 局部性 N 维度切分 + `NORMAL_LAST_VICTIM`**
   - 参考 `DeepGEMM-Ascend/scheduler/mega_moe.hpp`，将 32 AIC 按物理双 dielet 划分为 `num_domains = 2`（每域 16 AIC 专责一半 `N`-blocks），大幅提升权重与激活在本地 dielet L2 的命中率，并在 `T.copy` 中显式注入 `l2_cache_ctrl=1`（`NORMAL_LAST_VICTIM`）。
2. **修复 AIV0 SwiGLU 重复分配，恢复完整 2× UB 双缓冲 + 3-stage L1**
   - 发现原先 `if sid == 1:` 写在 `for m_mad_tile_idx` 内部会导致 TileLang `AssignCore` 将 SwiGLU 代码误复制到 `AIV0` 上（使动态 UB 暴涨到 `362 KB > 256 KB` 被迫降回单缓冲）。
   - 将 `if sid == 1:` 提至循环外并使用 64B `ub_sync_anchor` 隔离同步调用后，AIV0（`ub_fp4:2, ub_fp8:2` = 192 KB）与 AIV1（`ub_gate/up/w/out/sf:2` + 8-stage `ub_comb_push` = 242 KB < 256 KB）全面恢复 2× 双缓冲，L1 使用 `l1a:3, l1b:3, l1_sfa:2, l1_sfb:2`（严格满足 `MTE1_MTE2 <= 8` 硬件 flag 限制）。
3. **Wave 级 `ProgressStage` 同步替代 3,600+ 次逐 Tile 屏障**
   - 将每个 M-block/N-block 的 `pipe_barrier(PIPE_ALL)` 与 `asc_load_dev` 轮询收敛为每个 Wave 仅 2 次无锁交接（`mm_wave_publish_aiv1` / `mm_wave_wait_all_aic` / `mm_wave_publish_aic` / `mm_wave_wait_all_aiv`），使用精准 `PIPE_MTE3/PIPE_FIX → PIPE_S` 事件同步 + `DSB_DDR`。
4. **核内 AIV1 Wave Combine Push 通算重叠（`mm_aiv1_publish_and_push_wave`）**
   - 在 Routed Linear2 执行期间，32 个 AIV0 负责 FP4→FP8 反量化、32 个 AIC 负责 GEMM，而 **32 个 AIV1 完全空闲**。
   - 我们将「发布本 Wave `kLinear1Ready`」与「推送上一 Wave 8,192 行 BF16 至远端 `combine_in`」封装为单一原子顺序 C++ 函数 `mm_aiv1_publish_and_push_wave`（避免 `AutoSchedule` 将 push 重排到 publish 之前导致 AIC 串行等待）。

```mermaid
flowchart LR
    classDef aic fill:#FFE4B5,stroke:#C98A00,color:#1F1F1F,stroke-width:1.5px
    classDef aivComp fill:#C9D8FB,stroke:#3B62C4,color:#1F1F1F,stroke-width:1.5px
    classDef aivComm fill:#F9C0C0,stroke:#C43B3B,color:#1F1F1F,stroke-width:1.5px

    subgraph P0["Kernel 1: Dispatch Push (905.5 us)"]
        D1["24-Stage asc_lock UBMEM Push\n(64 AIV, Coprime Peer-Spread)"]:::aivComm
        D2["Peer Barrier + asc_transto5hd_b16\nSF Transpose (15.3 us)"]:::aivComm
        D1 --> D2
    end

    subgraph P12["Kernel 2: Single Persistent MixedKernel (2,934.4 us, 2-Domain L2 + 2x UB)"]
        SH["Phase 1: Shared FFN\n(AIC GEMM1/2 + AIV1 SwiGLU)"]:::aic
        W0_L1["Wave 0 Routed Linear1\n(AIC + AIV0 Dequant + AIV1 SwiGLU)"]:::aic
        W0_L2["Wave 0 Routed Linear2\n(AIC + AIV0 Dequant)"]:::aic
        W1_L1["Wave 1 Routed Linear1\n(AIC + AIV0 + AIV1)"]:::aic
        W1_L2["Wave 1 Routed Linear2\n(AIC + AIV0 Dequant)"]:::aic
        W0_PUSH["AIV1 Overlap Push Wave 0\n(8,192 BF16 rows, 8-stage UBMEM)"]:::aivComm
        W2_L1["Wave 2 Routed Linear1\n(AIC + AIV0 + AIV1)"]:::aic
        W2_L2["Wave 2 Routed Linear2\n(AIC + AIV0 Dequant)"]:::aic
        W1_PUSH["AIV1 Overlap Push Wave 1\n(8,192 BF16 rows, 8-stage UBMEM)"]:::aivComm

        SH --> W0_L1 --> W0_L2 --> W1_L1 --> W1_L2 --> W2_L1 --> W2_L2
        W1_L1 --> W0_PUSH
        W2_L1 --> W1_PUSH
    end

    subgraph P3["Kernel 3: Combine Tail + Epilogue (768.4 us)"]
        C1["16-Stage asc_lock Tail Push\n(Wave 2: 8,192 rows, 64 AIV)"]:::aivComm
        C2["Peer Barrier + Zero-Copy Reduce\n+ Resident-W RMSNorm (64 AIV)"]:::aivComp
        C1 --> C2
    end

    P0 --> P12 --> P3
```

---

## 5. 剩余 `1.84×` E2E 差距分析与迈向 `1.0×` 拉平路径

以 `T=4096/rank`（TileLang **`4,608.9 us`** vs AscendC **`2,508.2 us`**，差值 `2,100.7 us`）拆解：

| 差距来源 | 耗时占比 (us) | 技术根因 | 拉平 AscendC (`1.0×`) 后续方案 |
| :--- | :---: | :--- | :--- |
| **1. 串行 Dispatch 未与 Shared/Wave0 重叠** | **`~905 us`** | Kernel 1 必须全卡完成 Dispatch 后才启动 Kernel 2；AscendC 在单 Mega-Kernel 内边 Dispatch 边执行 Shared Expert FFN 与就绪 Expert Wave | 将 `mm_dispatch_push_all` + `asc_transto5hd_b16` 以 wave 粒度合入 Persistent `MixedKernel`，让 Shared FFN（`~365 us`）与 Dispatch 完全重叠，Wave 0 就绪即开算 |
| **2. Combine 尾波 + Reduce/RMSNorm 串行** | **`~768 us`** | 最后一个 Wave（8,192 行）的 Combine Push + Peer Barrier + 4096 token Reduce/RMSNorm 在独立 Kernel 3 串行执行 | 缩小尾波粒度（如 `ring_blks=16`，6 个 wave，尾波仅 4,096 行，核内重叠比例由 `67% → 83%`）并在单 Mega-Kernel 尾部直接按收到 token 流水执行 Reduce+RMSNorm |
| **3. 融合计算核 vs 独立 4-GEMM 额外开销** | **`~357 us`** | Persistent `MixedKernel` 纯计算 `2,802.9 us` vs 独立 TileLang 4-GEMM `2,446.0 us`（主要来自 Routed Linear2 受 `mad_m=128` 与单 `l1b_sh` 共享 UB/L1 约束） | 升级 TileLang 编译器支持同 kernel 内按 phase 差异化 `mad_m`（Linear1 用 `128`，Linear2 用 `256`）及动态 UB 复用，即可将纯计算拉平至 `~2,450 us`（`>820 TFLOPS/card`） |

---

## 6. TileLang Ascend 950DT 工程经验沉淀

本次优化沉淀了 5 条可直接复用于后续 TileLang 融合算子开发的编译器关键规则：
1. **严格隔离 AIV0/AIV1 控制流**：`if sid == 1:` 必须置于 `for m_mad_tile_idx` 循环外部，否则 `AssignCore` 会跨核复制代码导致动态 UB 翻倍溢出 `256 KB`。
2. **同步 hook 与计算 UB 解耦**：传给 `T.call_extern` 的 anchor 应使用独立 64B `ub_sync_anchor`，避免污染 `ub_gate/up` 的 `(2, "auto")` 双缓冲推导。
3. **依赖型 `call_extern` 合并为单一 C++ 原语**：`AutoSchedule` 可能重排同级独立 `call_extern`（曾把 Combine Push 重排到 `kLinear1Ready` 发布前），合并为 `mm_aiv1_publish_and_push_wave` 可保证严格硬件执行序。
4. **硬件资源红线**：`MTE1_MTE2` flag 总数不可超过 `8`（`l1a:3, l1_sfa:2, l1_sfb:2` 恰好 7 个 flag 无溢出）。
5. **多进程 HCCL 预编译模式**：8 卡 `mp.spawn` 前先在父进程单卡编译填充 `~/.tilelang/cache`，使 8 个 worker `~1.0s` 命中缓存，彻底杜绝 HCCL 120s 建链超时。
