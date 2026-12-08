# TileLang Ascend Mega-MoE Stage 3d 8 卡端到端优化与性能报告（`H=7168, I=3072`）

**测试日期**：2026-12-08  
**测试环境**：`8× Ascend 950DT`（`Ascend950DT_9582`，32 AIC / 64 AIV / card，CANN `9.3.0`，Driver `25.6.rc3.1`，HCCL UBMEM `SymmBuffer`）  
**测试矩阵（新规格）**：`H=7168, I=3072, SI=3072, E_total=384 (E_local=48/rank), K=6, Shared=1, RMSNorm=1, eps=1e-6, clamp=7.0`；3 组 Prefill 序列长度 **`T=2048/rank`（Global 16,384）**、**`T=4096/rank`（Global 32,768）**、**`T=8192/rank`（Global 65,536）**（不再测试 `H=5120`）。  
**对标基线**：同机 8 卡实测 **AscendC `DeepGEMM-Ascend`**（`--low-latency 0`，RMSNorm ON/OFF）。  
**核心交付物**：单一完全融合 8 卡 Persistent Mega-Kernel（`1 launch / rank`）—— [`tilelang_mega_moe_stage2.py`](../tilelang_mega_moe_stage2.py) + [`mega_moe_sync_hooks.hpp`](../standalone_ops/mega_moe_sync_hooks.hpp) + [`stage3_8card_smoke_and_bench.py`](../stage3_8card_smoke_and_bench.py)。

---

## 1. 关于 `AutoSchedule` vs 手排 `T.Stage` / 手插同步指令的专题技术结论

> **结论先行**：当前算子**确实使用 TileLang `AutoSchedule` 排流水**，且已通过生成源码（`fused_3d.asc` vs `rk1_7168.asc`）与实测数据证实：**不需要放弃 `AutoSchedule` 去手写 `T.ascend_set_flag/wait_flag` 重排 GEMM 主循环**；内层 4 个 GEMM K-loop 经本轮 L1 槽位复用后已自动生成与 AscendC 等价的零溢出 3 级 L1 / 4 级 SF / 2 级 L0 流水（独立 4-GEMM 合计 **`4,572.95 us` min = `95.78%` MFU = `1.000×` AscendC**）。

1. **TileLang 机制核实**：
   - TileLang 同时支持：(a) `AutoSchedule` 自动排流水（内层 K-loop 走 `Z3SchedulePythonLoop`，外层直线块走 `Z3SchedulePython`）；(b) `T.Stage(stage)` 在 `AutoSchedule` 中固定特定子块阶段（本算子已在 GEMM Epilogue SwiGLU/Fixpipe 处使用 `T.Stage(0)`）；(c) `pass_configs={"tl.enable_auto_schedule": False}` 配合 `T.ascend_set_flag / T.ascend_wait_flag / T.ascend_cross_core_set_flag / T.ascend_cross_core_wait_flag` 完全手插同步（本算子通信侧 `mm_stage3c_*` 与 Epilogue `__simd_vf__` 均在 C++ 内联 Hook 中采用精细手排双缓冲与 `asc_lock` 同步）。
2. **`Z3 unsat` 警告是否破坏 GEMM 流水？——实证：不会！**
   - 编译日志中的 `auto_schedule.cc:916: Z3 scheduling failed: solver returned unsat` **仅发生在最外层直线调度块**（因多阶段 `T.call_extern` Hook 串行拼接），**并未影响任何内层 GEMM K-loop**。
   - 核对生成的 `.asc` 源码确认：引入 Stage 3d `l1b_sh = l1b` L1 槽位复用后，全部 4 个 GEMM K-loop 均成功落为 **`l1a:3, l1b:3, l1_sfa:4, l1_sfb:4, l0a:2, l0b:2, ub_fp4:2, ub_fp8:2`**，**`MTE1_MTE2` 硬件 flag 溢出数为 `0`（`get_buf=0, rls_buf=0`）**，与 AscendC `DeepGEMM-Ascend`（`kNumL1AStages=3, kNumL1BStages=3, kNumSFStages=4`）完全一致。
   - 单卡 `H=7168, I=3072, T=4096` 实测数据直接印证：
     - 4 个独立 TileLang GEMM 之和：`sk1 461.89 + sk2 227.11 + rk1 2,604.15 + rk2 1,279.80` = **`4,572.95 us` min（`95.78%` MFU）**，与 8 卡 AscendC `DeepGEMM-Ascend`（`4,574.12 us`）精确持平（`1.000×`）。
     - `rk2` 采用融合统一形 `mad_m=128, mad_k=256` 对比独立最优形 `mad_m=256, mad_k=128` 仅相差 **`+28 us`**（`1,310.94 vs 1,289.74 us`）。
3. **真正瓶颈在哪里？（也是本轮 Stage 3d 重点攻克方向）**：
   - **波次屏障与流水排空**（`ring_blks=8` → 12 波 24 次全芯片屏障，`+287 us`）→ 升级 **`ring_blks=16`** 直接减半；
   - **Phase 3 Epilogue Reduce+RMSNorm**（原先串行半行切分 + 非展开循环耗时 `704–953 us`）→ 升级 **2D-DMA + 展开 6+1 `__simd_vf__` + UB 常驻 `rms_w`** 压至 **`233–302 us`**；
   - **末波 Combine Push 通信长尾**（`~200–260 us`）→ 将纯 AIC 的 **Shared Linear2 后移至 Phase 3** 与 64-AIV 末波 Combine + Peer Barrier 并发重叠。

---

## 2. 8 卡端到端实测性能与 Cube MFU 总结（`H=7168, I=3072, SI=3072, E=384, K=6`）

### 2.1 MFU 计算口径（`Ascend 950DT` 32 AIC / card）
- 单卡标称 Cube 峰值（《昇腾950 NPU架构白皮书》表 3-1）：**`FP8 / MXFP8 = 865 TFLOPS/card`**（8 卡 `6,920 TFLOPS`）；参考峰值 **`MXFP4 = 1,730 TFLOPS/card`**。
- 有效 Cube 运算量 $F_{\text{useful}} = 2 \times \left(3 \cdot T \cdot K \cdot H \cdot I + 3 \cdot T \cdot H \cdot SI\right)$（均衡路由下每专家行数恰好为 256 整数倍，无 padding 浪费）：
  - **`T=2048/rank`（Global 16,384）**：$F_{\text{useful}} = 1.8941\text{ TFLOPs/card}$（8 卡 `15.1526 TFLOPs`）
  - **`T=4096/rank`（Global 32,768）**：$F_{\text{useful}} = 3.7882\text{ TFLOPs/card}$（8 卡 `30.3053 TFLOPs`）
  - **`T=8192/rank`（Global 65,536）**：$F_{\text{useful}} = 7.5763\text{ TFLOPs/card}$（8 卡 `60.6105 TFLOPs`）
- $\text{MFU} = F_{\text{useful}} / (T_{\text{elapsed}} \times P_{\text{peak}})$。

### 2.2 TileLang Stage 3d（1 Launch/Rank）vs AscendC `DeepGEMM-Ascend` 主对比表

| Prefill Shape (`H=7168, I=3072, E=384, K=6`) | 实现版本 | Launches / Rank | 全 8 卡精度 (`dispatch` / `combine` / `shared` / `final`) | **E2E p50 / min (us)** | **实测吞吐 (TFLOPS/card \| 8卡)** | **Cube MFU (@FP8 865T, p50 \| min)** | 参考 MFU (@FP4 1730T) | UBMEM 有效带宽 | **TL / AC 比值 (p50 \| min)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T=2048/rank`** (`Global 16,384`) | TileLang Stage 3d-v1 (`ring=8`) | 1 | Exact / `0.00` / `0.00` / `1.24e-10` | `3,442.69` / `3,255.25` | `550.2` \| `4,401.4` | `63.60%` \| `67.27%` | `31.80%` | `67.9 GB/s` | `1.447×` \| `1.368×` |
| **`T=2048/rank`** (`Global 16,384`) | TileLang Stage 3d-v4 (`ring=16`) | 1 | Exact / `0.00` / `0.00` / `1.24e-10` | **`3,192.39` / `3,029.14`** | **`593.3` \| `4,746.5`** | **`68.59%` \| `72.29%`** | `34.30%` | `73.2 GB/s` | **`1.342×` \| `1.273×`** |
| **`T=2048/rank`** (`Global 16,384`) | **TileLang Stage 3d-v5 (`ring=16`, Final)** | **1** | **Exact / `0.00` / `0.00` / `1.24e-10`** | **`3,310.03` / `3,115.99`** | **`572.2` \| `4,577.8`** | **`66.15%` \| `70.27%`** | `33.08%` | `70.6 GB/s` | **`1.391×` \| `1.310×`** |
| **`T=2048/rank`** (`Global 16,384`) | **AscendC `DeepGEMM-Ascend` (RMS=ON)** | **1** | — | **`2,379.33`** (`2,373.73` OFF) | **`796.1` \| `6,368.5`** | **`92.03%`** (`92.25%` OFF) | `46.02%` | `97.6 GB/s` | `1.000×` |
| **`T=4096/rank`** (`Global 32,768`) | TileLang Stage 3d-v1 (`ring=8`) | 1 | Exact / `0.00` / `0.00` / `1.14e-10` | `6,562.47` / `6,462.85` | `577.2` \| `4,617.9` | `66.73%` \| `67.76%` | `33.37%` | `71.2 GB/s` | `1.435×` \| `1.413×` |
| **`T=4096/rank`** (`Global 32,768`) | TileLang Stage 3d-v4 (`ring=16`, tuned) | 1 | Exact / `0.00` / `0.00` / `1.14e-10` | `5,946.12` / `5,733.01` | `637.1` \| `5,096.6` | `73.65%` \| `76.39%` | `36.83%` | `78.6 GB/s` | `1.300×` \| `1.253×` |
| **`T=4096/rank`** (`Global 32,768`) | **TileLang Stage 3d-v5 (`ring=16`, Final)** | **1** | **Exact / `0.00` / `0.00` / `1.14e-10`** | **`5,877.34` / `5,567.90`** | **`644.5` \| `5,156.3`** | **`74.51%` \| `78.65%`** | `37.26%` | `79.5 GB/s` | **`1.285×` \| `1.217×`** |
| **`T=4096/rank`** (`Global 32,768`) | **AscendC `DeepGEMM-Ascend` (RMS=ON)** | **1** | — | **`4,574.12`** (`4,567.99` OFF) | **`828.2` \| `6,625.4`** | **`95.75%`** (`95.88%` OFF) | `47.87%` | `101.3 GB/s` | `1.000×` |
| **`T=8192/rank`** (`Global 65,536`) | TileLang Stage 3d-v1 (`ring=8`) | 1 | Exact / `0.00` / `0.00` / `1.06e-10` | `12,437.41` / `12,249.62` | `609.2` \| `4,873.2` | `70.42%` \| `71.50%` | `35.21%` | `75.1 GB/s` | `1.385×` \| `1.364×` |
| **`T=8192/rank`** (`Global 65,536`) | TileLang Stage 3d-v4 (`ring=16`, tuned) | 1 | Exact / `0.00` / `0.00` / `1.06e-10` | `11,528.10` / `11,398.94` | `657.2` \| `5,257.6` | `75.98%` \| `76.84%` | `37.99%` | `81.1 GB/s` | `1.284×` \| `1.269×` |
| **`T=8192/rank`** (`Global 65,536`) | **TileLang Stage 3d-v5 (`ring=16`, Final)** | **1** | **Exact / `0.00` / `0.00` / `1.06e-10`** | **`11,549.95` / `11,186.66`** | **`656.0` \| `5,247.7`** | **`75.83%` \| `78.30%`** | `37.92%` | `80.9 GB/s` | **`1.286×` \| `1.246×`** |
| **`T=8192/rank`** (`Global 65,536`) | **AscendC `DeepGEMM-Ascend` (RMS=ON)** | **1** | — | **`8,979.43`** (`8,967.46` OFF) | **`843.8` \| `6,750.0`** | **`97.55%`** (`97.68%` OFF) | `48.77%` | `103.2 GB/s` | `1.000×` |

> **关键里程碑**：
> - **8 卡全量位精确**：全部 3 组 shape × 8 张卡均达到 `dispatch_exact=True`、`combine_diff=0.00e+00`、`shared_diff=0.00e+00`、`max_final_diff <= 1.24e-10`。
> - **逼近 AscendC 性能大幅收敛**：相比 Stage 3c 的 `1.54×–1.72×`（MFU `51%–58%`），Stage 3d-v5 在 `T=4096` 与 `T=8192` 上将端到端比值压缩至 **`1.285×` p50 / `1.217×` min**，8 卡总有效算力突破 **`5,248 TFLOPS`（min `5,443 TFLOPS`）**，单卡 E2E MFU 达到 **`74.51%–75.83%` p50（min `78.30%–78.65%`）**；融合核纯计算（`mode=0`）达 **`4,911.92 us` min（`89.16%` MFU = `1.074×` AscendC）**。

---

## 3. 本轮 Stage 3d 各项优化措施与量化收益拆解（以 `T=4096/rank` 为例）

| 序号 | 优化项 | 核心原理与实现位置 | 实测量化收益 (`T=4096`) | 备注 / `T=8192` 表现 |
| :---: | :--- | :--- | :---: | :--- |
| **1** | **L1 槽位复用恢复 `l1a:3, l1b:3, l1_sfa:4, l1_sfb:4`** | 在 `tilelang_mega_moe_stage2.py` 中令 `l1b_sh = l1b` 复用同一 L1 缓冲区，总 L1 占用 `448 KiB <= 512 KiB`，`MTE1_MTE2` flag 计数 `3 + 4 = 7 <= 8`，实现 **零 flag 溢出（`get_buf=0, rls_buf=0`）** | 相比 Stage 3c `l1a:2/l1_sf:2` 消除 K-loop 气泡，融合纯算基线即达 `5,220.62 us`（`84.0%` MFU） | 独立 4-GEMM 同配置 `4,572.95 us` = `1.000×` AscendC |
| **2** | **`ring_blks: 8 → 16` 波次减半与 L2 激活复用翻倍** | `T=2048/4096/8192` 对应 Routed M-blocks 为 `48/96/192`，均为 16 整数倍（`0%` tile 负载不均：`12.0` L1 tiles/AIC、`14.0` L2 tiles/AIC）；波次与全芯片屏障减半（`24 → 12`），激活 L2 复用率由 `6×/7×` 翻倍至 `12×/14×` | **Pure Compute `-286.7 us`**（`5,220.62 → 4,933.92 us`，min **`4,911.92 us` = `89.2%` MFU**） | `T=8192` 波次由 24 降至 12，同步省去 `~550 us` |
| **3** | **2D-DMA + 展开 6+1 `__simd_vf__` + UB 常驻 `rms_w` Epilogue** | 将 `combine_in` 改为连续 `(T, K, H)` 排布；用 1 条 2D `asc_copy_gm2ub_align(6, cb, ...)` 一次加载全部 6 路专家输出 + 展开无嵌套 `vf_reduce6_plus_shared_chunk_f32`（恢复 BiSheng 向量软件流水）+ `rms_w (14 KB)` 循环外一次性常驻 UB + `ci+1` 双缓冲预取（AIV0 `chunk=512` 仅占 `56.25 KB <= 60 KB`，AIV1 `chunk=1024` 占 `70.25 KB <= 84 KB`） | **Phase 3 Epilogue `-402.5 us`（较 v2）/ `-651.0 us`（较 v3）**（`952.61 → 704.08 → 301.60 us`，min **`232.57 us`**，提速 `2.3×–3.2×`） | `T=8192` 约省 **`-800 us`**；单卡微基准实测 `298.96 us` |
| **4** | **AIV0/AIV1 双核协同异步 Combine Push + 全 84 KB UB Pull-during-L1** | 取消 v3 将 AIV1 UB 折半的做法，恢复全 `84 KB`（`8`-stage X Pull + `6`-stage Combine Push）；`t_it < pull_tiles` 在 Routed L1 间隙按 16-row tile 拉取下一波并立即发布 `kDispatched`，剩余 L1 间隙与 L2 间隙以非阻塞 `drain_mte3=false` 推送 Combine；同时空闲 AIV0 在 L1→L2 与 L2→L1 间隙协同异步推送 `16` 行/核 Combine | **对比 `l1=0, c=0` 省 `-580.2 us`**（`6,526.35 → 5,946.12 us`）；单独开启 `aiv0_comb=16` 对比 `c=0` 省 **`-246 to -277 us`** | `T=8192` `aiv0_comb=16` 对比 `c=0` 实测省 **`-277 us`** |
| **5** | **Phase 3 并发 Shared Linear2 与末波 Combine 长尾重叠** | Shared Linear2 为纯 AIC FP8×FP8 计算（零 AIV0/AIV1 计算），将其从 Phase 1 后移至 Phase 3，与 64 AIV 推送 Final-Wave Combine（`~200 us`）+ Peer Barrier（`~60 us`）真正并行执行；AIV 仅在 Peer Wait 之后再 `wait(Shared kLinear2Ready)`（`0 ns` 等待） | **E2E 再降 `-178 us` p50 / `-248 us` min**（`6,055.17 → 5,877.34 us`，min `5,815.65 → 5,567.90 us`） | `T=8192` min 再降 **`-259 us`**（`11,446 → 11,187 us`） |
| **6** | **硬件 L2 缓存一致性精细控制（重要硬件发现）** | 实测发现在 `Ascend950DT` 上对刚写入 L2 仍为脏行的 `gm_shared_out` 使用 `NOTALLOC_DROP` 读取时，硬件会读出正确值到 UB 但丢弃脏 L2 行不写回 HBM（导致 `sh_diff` 非零）；将 `gm_shared_out` 改为 `NORMAL_FIRST_VICTIM` 而远程流式 `gm_combine_in` 保留 `NOTALLOC_DROP` | 恢复 `shared_diff=0.00e+00` 绝对位精确，同时避免 `352–704 MB` `combine_in` 污染 L2，**回收 `-229 to -320 us`** | `T=4096`: `6,106 → 5,877 us`（min `5,771 → 5,568 us`） |

---

## 4. `T=4096` 精细耗时拆解与逼近 `<= 1.15×`（`~5,260 us`）剩余差距分析

基于 8 卡零重编拆解实测（`T=4096/rank, H=7168, I=3072`）：

| 分项 | 实测耗时 (p50 / min) | 占 AscendC (`4,574 us`) 比例 | 来源与进一步优化路径 |
| :--- | :---: | :---: | :--- |
| **独立 4-GEMM 理论极限 (`sk1+sk2+rk1+rk2`)** | `4,865.61` / **`4,572.95 us`** | `1.000×` (`95.78%` MFU) | TileLang 内层 K-loop 算力已与 AscendC 持平 |
| **融合核纯计算开销 (`mode=0` 减独立 4-GEMM)** | **`+339 us`**（`4,911.92 us` min） | `+7.4%` | 含 `rk2/sk2` `mad_m=128`（`+31 us`）、6 波 12 次全芯片屏障与流水排空（`~180 us`）及调度差异（`~128 us`）。进一步压缩需跨波无屏障细粒度 tile 级 `ProgressStage`（逐 M-block 触发 L2） |
| **通信重叠期总线争用 + 同步屏障** | **`+420–650 us`** | `+9.2%–14.2%` | Phase 2 期间 64 AIV 并发 UBMEM Pull/Push 与 32 AIC 读 FP4 权重争用 HBM/L2 总线，叠加 Phase 3 2 次本地屏障 + 2 次跨卡 Peer Barrier（`~60 us`）；阶段 3d-v5 通过并发 Shared L2 已隐藏绝大部分末波 Combine Push |
| **Phase 3 串行 Epilogue Reduce + RMSNorm** | **`+232.6–301.6 us`** | `+5.1%–6.6%` | AscendC 的 RMSNorm 增量仅 `+6.1 us`（`4,574.12 vs 4,567.99 us`），因其采用 **核内流式边收边累加（Streaming Combine Reduce）**，无需等全部 8 卡写完 `combine_in (352 MB)` 后再二次从 HBM 全量回读。若后续在 TileLang 中引入 per-token 到达计数 + AIV1 空闲期增量 Reduce，可将此 `~250–300 us` 进一步折叠进 Phase 2，端到端有望进入 **`~5,200–5,350 us`（`1.14×–1.17×` AscendC，`~82–84%` MFU）** |
| **Stage 3d-v5 实测总耗时** | **`5,877.34` / `5,567.90 us`** | **`1.285×` / `1.217×`** | 较 Stage 3c (`1.61×`) 缩窄 **>50%** 相对差距，较 Stage 3d-v1 (`6,562 us`) 净提速 **`-685 us`（min `-895 us`）** |

---

## 5. 复现命令（`8× Ascend950DT_9582`）

```bash
source /mnt/share/l30058153/cann/cann-9.3.0/set_env.sh
export LD_LIBRARY_PATH=/opt/openEuler/gcc-toolset-14/root/usr/lib64:$LD_LIBRARY_PATH
export HCCL_NPU_SOCKET_PORT_RANGE=20000-20063
export PYTHONPATH=/home/dyw/tilelang:/home/dyw/DeepGEMM-Ascend:/home/dyw/Private-ascend/mega_moe:/home/dyw/Private-ascend/mega_moe/standalone_ops:$PYTHONPATH

python3 /home/dyw/Private-ascend/mega_moe/stage3_8card_smoke_and_bench.py \
  --mode megakernel \
  --hidden 7168 \
  --intermediate 3072 \
  --shared-intermediate 3072 \
  --ring-blks 16 \
  --shapes 2048 4096 8192 \
  --aiv0-comb-rows 16 \
  --l1-push-step 16
```
