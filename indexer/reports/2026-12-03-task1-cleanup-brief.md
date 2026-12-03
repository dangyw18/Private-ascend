# 任务一简报：交付算子代码冗余清理与行数统计

**日期**: 2026-12-03  
**目标硬件**: Ascend 950DT（36 AIC / 72 AIV @ 1650 MHz，FP8 973 TFLOPS，HBM 4 TB/s，L2 128 MiB）  
**代码目录**: `indexer/indexer_fwd/`（清理前 R15 快照已备份至 `950DT:/home/sym/dyw/indexer-r12-tiera/indexer/indexer_fwd_r15_backup/`）

---

## 1. 清理前后代码规模对比（AST 实测统计）

下表统计了交付算子各模块在 **清理前（R15 交付态）** 与 **任务一清理后（零冗余生产态）** 的精确总行数、函数数（`def`）与条件分支数（`if`）：

| 模块文件 | 清理前（行数 / `def` / `if`） | 任务一清理后（行数 / `def` / `if`） | 行数削减 | `if` 分支削减 | 说明 |
|---|---:|---:|---:|---:|---|
| `prefill.py` | **1,192** / 14 / 132 | **293** / 6 / 10 | **-75.4%**（-899 行） | **-92.4%**（-122） | 仅保留生产冠军双路径（严格 FP32 + 快速 FP16 FIXPIPE ReLU） |
| `decode.py` | **632** / 11 / 30 | **166** / 3 / 8 | **-73.7%**（-466 行） | **-73.3%**（-22） | 仅保留 R15 融合单 Kernel（L2 策略 + 双阶段并行 Top-K） |
| **`prefill.py + decode.py` 合计** | **1,824** / 25 / 162 | **459** / 9 / 18 | **-74.8%**（-1,365 行） | **-88.9%**（-144） | **核心交付双算子缩减至原体积 1/4** |
| `prefill_mx.py` | **698** / 8 / 66 | **292** / 6 / 9 | **-58.2%**（-406 行） | **-86.4%**（-57） | QM3 MXFP8 同步去冗余（`gemm_blockscaled`） |
| `selection.py` | **392** / 7 / 4 | **384** / 6 / 4 | **-2.0%**（-8 行） | 0% | 删除死函数 `select_ordered_row_simd`（任务二将重构合并公共基数阈值宏） |
| `__init__.py` | **285** / 13 / 25 | **143** / 13 / 13 | **-49.8%**（-142 行） | **-48.0%**（-12） | 精简公开绑定入口，移除 20+ 透传消融参数 |
| **全部 5 个算子模块总计** | **3,199** / 53 / 257 | **1,278** / 34 / 44 | **-60.1%**（-1,921 行） | **-82.9%**（-213） | 8 个代表性内核全部通过 CPU `tilelang.lower(..., target="ascend")` 验证 |

> 注：测试脚本 `run.py`（147 行）未计入算子核心代码统计。

---

## 2. 为什么原 `prefill.py` 有 1,192 行、14 个函数与 132 个 `if/else`？

**核心结论：绝大部分是 R8–R14 多轮优化消融实验遗留的历史包袱，并非生产必需。** 经逐函数、逐开关审计，原 `prefill.py` 的 899 行冗余来自以下五大类：

1. **R8 遗留的离线 Fallback 完整副本（~192 行，完全死代码）**  
   `prefill_kernel`（原 L1001–L1192）是早期未启用 Tier-A 时的旧版本，当前生产全部走 Tier-A 架构，属于完全冗余副本。
2. **22+ 个已被淘汰或已固化的实验消融开关（~480 行，`if` 爆炸主因）**  
   R12–R14 为做消融对比在 `prefill_tiera_kernel` 签名中塞入了 20 多个布尔开关：
   - **已被证伪/负收益的实验路径**（全部删除）：`stagger_stage`、`dyn_tail_16`、`fixpipe_dyn16`、`tail128_gemm`、`vec_skip_tail`（及配套 53 行死宏 `score_query_rows_skip_tail`）、`tail_128`、`single_q_l1`、`overlap_short`、`res_k`、`pf_q`、`tilt_rounds`、`bank_fix`。
   - **已确立为生产默认最佳实践的开关**（去掉条件判断直接固化）：`tier_a=True`、`pair_heads=True`、`use_vrelu=True`、`snake_desc=True`、`topk_pair=True`、`hoist_epilogue=True`、`pipe_short=True`、`unit_flag=True`、`l2_hints=True`、`fixpipe_relu=True`（FP16 路径）。
3. **4 路重复的流水线分发代码块（~140 行）**  
   原来为了对比 4 种调度写法（`use_pipe4_mte` / `use_stagger` / `manual_stage` / `else`），将 `for part in T.Pipelined(...)` 拷贝了 4 份，仅 `T.Stage` 切分点不同。
4. **重复的 `if l2 is not None:` 包装分支（~50 行）**  
   几乎每条 `T.copy` 都套了 `if k_l2 is not None: T.copy(..., l2_cache_ctrl=k_l2) else: T.copy(...)`；实际上生产 L2 策略已固定（`K: NORMAL_PERS`, `Q: NOTALLOC_KEEP`, `O: NOTALLOC_PW`），无需任何条件包装。
5. **原 `decode.py` 同样积攒了 4 个废弃内核（~466 行）**  
   清理掉了 R8 时代分离两阶段内核（`decode_score` + `decode_select`）以及 R15 Pass 2 探索中未胜出的 `decode_row_owned_kernel` 与 `decode_fused_t1024_kernel`，仅保留胜出的 `decode_fused_kernel`。

---

## 3. 清理后保留的最小必要结构（任务一基线）

经过零冗余清理后，每个保留的 `if` 都有明确的算法/硬件语义：

- **`prefill.py`（293 行，6 个函数，10 个 `if`）**：
  - `score_rows_f32` / `score_rows_f16`：严格 FP32（64-wide，零精度损失）与快速 FP16（128-wide + FIXPIPE 随路 ReLU，R@512=99.96%，MFU > 70%）两条生产打分路径。
  - `emit_short_group` / `process_active_group` / `prefill_kernel`：短行快速前缀生成、Active 行 AIC/AIV 流水、Snake 负载均衡（含多 Batch 分片与单 Batch 交错）、Paired-Row Radix Top-K。
- **`decode.py`（166 行，3 个函数，8 个 `if`）**：
  - `decode_score_v1_simd`：Paired-head FP32 `vrelu + vmula` + 随路 BF16 保序打包。
  - `decode_fused_kernel`：36-AIC 连续 Split-K + 动态 L2 旁路/常驻切换（`>64 MiB` 走 `NOTALLOC_CLEAN`）+ 全核 AIV 栅栏 + 小 Batch 8-Shard 并行归并 / 大 Batch 单核直算 Top-K。

---

## 4. 下一步：任务二压缩目标（≤ 任务一行数的 50%）

在任务一零冗余基线上，任务二将参考 `tilelang/examples/ascend/` 的简洁范式（含测试 AutoSchedule 替代手排 `T.Stage`、合并重复宏与无分支调度）进一步压缩代码量至任务一的 **≤ 50%**，同时保证 **Prefill MFU ≥ 70%** 且 **10 个用例（P1–P8 + D1–D2）精度与快速性能全部通过**：

| 目标模块 | 任务一基线行数 | 任务二目标上限（≤ 50%） | 主要压缩手段 |
|---|---:|---:|---|
| `prefill.py` | 293 行 | **≤ 146 行** | 验证 AutoSchedule 省去手排 `T.Stage`；统一 FP32/FP16 打分宏；合并多/单 Batch Snake 循环；复用短行生成宏 |
| `decode.py` | 166 行 | **≤ 83 行** | 抽取 `@T.macro global_barrier` 消除重复跨核同步；统一大小 Batch Top-K 循环；精简变量与缓冲区声明 |
| `selection.py` | 384 行 | **≤ 192 行** | 抽取共享 2-pass `chistv2` 基数阈值宏，消除 4 处复制粘贴的直方图代码 |
