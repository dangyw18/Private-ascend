# TileLang Stage 4 Mega-MoE（EP64 完整代码与绿区 64 卡运行指南）

本目录同步自最新 `voidLitchi/tilelang`（`feat/mega-moe` @ `9740b97c`，最优 **`E2` 208.47 us** 稳定版），已包含完整运行期算子、单机/64 卡验证脚本、指令级流水采集工具，以及新增的 **10-Shape × 2-Backend（共 20 组结果）EP64 性能矩阵测试套件**。

---

## 一、目录结构与核心文件

| 文件 / 目录 | 说明 |
| :--- | :--- |
| `tilelang_mega_moe_stage4.py` | Stage 4 Mega-MoE 主算子（`E2`：URMA Combine + Sentinel + 选择性 Dispatch URMA） |
| `standalone_ops/mega_moe_stage4_comm.hpp` | Stage 4 C++ 通信/反量化/归约核心实现 |
| `standalone_ops/mega_moe_stage4_prof.hpp` | v4 指令级流水采集头 |
| `standalone_ops/tl_urma_channels.cpp` | HCOMM URMA 通道管理 C++ 库（自动编译缓存到节点本地目录） |
| **`bench_ep64_matrix.py`** | **新增：10-Shape × 2-Backend（20 组数据）EP64 性能矩阵脚本** |
| **`run_ep64_matrix.sh`** | **新增：10-Shape 性能矩阵一键运行入口（支持 `--check` / `--precompile`）** |
| **`bench_ep64_head_opt.py`** | **64 卡 `B0 (Base)` / `B1 (ScalarDispPub)` / `B3 (Coop48 Blk0..1)` / `B3b (Coop48 Blk0)` 同盘 A/B 脚本** |
| **`run_ep64_head_opt.sh`** | **64 卡 `B0/B1/B3/B3b` 头部优化 A/B 一键运行入口（支持 `--check` / `--precompile`）** |
| **`bench_ep64_rmsnorm_atomic.py`** | **新增：RMSNorm（`has_rms_norm=True`）最新代码（`B0/B3/B3b`）vs `+ atomic`（8 分片动态尾段）同盘 A/B 脚本** |
| **`run_ep64_rmsnorm_atomic.sh`** | **新增：RMSNorm + Atomic 尾段 A/B 一键运行入口（`*_atomic` 后缀区分，支持 `--check` / `--precompile`）** |
| **`run_inst_prof_rmsnorm.sh`** | **新增：RMSNorm 分支（`E2`）64 卡指令级流水采集一键入口（支持 `VARIANT=b3\|b0\|b1\|b3b`、`SYNC_MODE=0\|1`）** |
| `run_ep64_node.sh` / `bench_ep64_stage4.py` | **保留：原 `T=96` 完整 21 变体 + 5 阶段硬件拆解单例测试** |
| `run_inst_prof.sh` / `bench_ep64_inst_prof.py` / `analyze_mega_moe_inst_profile.py` | v4 指令级 Perfetto/CSV 流水采集与离线分析（已支持 `AIV0` 协同 dispatch 打点） |
| `stage4_8card_smoke_and_bench.py` / `test_stage4_glm_sglang_parity.py` | 单机 8 卡精度回归与泛化冒煙 |
| `docs/QUICK_HANDOFF_GUIDE.md` / `EP64_RUN_GUIDE.md` / `TESTING_AND_PROFILING_GUIDE.md` | 完整交接文档与详细测试/流水手册 |

---

## 二、绿区 8 机 64 卡（EP64）完整操作流程

以下指令适用于绿区 8 机容器环境（容器名 `glmx-cann93`，Node 0 IP `141.61.141.14`，通过 `parallel.sh` 自动导出 `RUN_NODE_ID` 等通信环境变量）。

### 第 1 步：8 台机器同时进入容器并加载环境

在 **8 台机器的终端（可 MobaXterm 多窗口同步输入）** 依次执行：

```bash
# 1. 进入容器
docker exec -it glmx-cann93 bash

# 2. 加载绿区 8 机并行通信环境变量（含 RUN_NODE_ID、HCCL 网口配置等）
source /home/z00957040/setenv/parallel.sh

# 3. 设置节点本地大空间缓存与临时目录（防止共享 NFS SIGBUS 及 /tmp 空间不足导致 msprof 失败）
export TILELANG_CACHE_DIR=/home/${USER:-root}/tl_local_cache
export TMPDIR=/home/${USER:-root}/tl_local_tmp
mkdir -p "$TILELANG_CACHE_DIR" "$TMPDIR"

# 4. 进入本代码目录（按你的实际拉取路径修改，例如）：
cd /home/z00957040/code/Private-ascend/mega_moe/glm-mega-moe-zyz
# （如果直接拷进了 tilelang 仓库，则是 cd /home/z00957040/code/tilelang/examples/ascend/mega_moe）
```

> **说明**：`run_ep64_matrix.sh` 与 `run_ep64_node.sh` 会自动探测 `/home/z00957040/code/tilelang/build/lib` 作为 `PYTHONPATH` 后备；如果你的 `tilelang` 编译目录在其他路径，执行前额外导出 `export TILELANG_PATH=/你的/tilelang/路径` 即可。如果环境另有 URMA 版 `DeepGEMM-Ascend`，可额外导出 `export DEEP_GEMM_PATH=/path/to/DeepGEMM-Ascend-urma`。

---

### 第 2 步：环境自检（推荐先在 Node 0 跑一次，10 秒，不占 NPU）

```bash
bash run_ep64_matrix.sh --check
```

确认输出以下关键信息：
- `[OK] import deep_gemm` 且 `AscendC_URMA_detected=True`（如显示 `False`，则容器内默认 `deep_gemm` 为 MTE-only 版，请按下面 **第 2.5 步** 编译 URMA 版并通过 `DEEP_GEMM_PATH` 加载）
- `[OK] import tilelang`
- `[OK] URMA helper compiled/loaded`
- `=== PREFLIGHT PASSED: Ready for EP64 10-shape x 2-backend matrix! ===`

---

### 第 2.5 步（若容器默认 `deep_gemm` 为 MTE 版）：拉取并编译 URMA 版 `DeepGEMM-Ascend`

> 建议编译到独立目录并通过 `DEEP_GEMM_PATH` 加载，**不要覆盖容器原有 `site-packages/deep_gemm`**。若 `/home/d00957057` 为 8 机共享盘，只需在 **Node 0** 执行一次编译，8 台容器即可共享；若为本地盘，请在 8 台容器同步执行。

```bash
# 1. 拉取 DeepGEMM-Ascend 仓库（必须带 --recursive 拉取子模块）
export DEEP_GEMM_PATH=/home/d00957057/DeepGEMM-Ascend-urma
git clone --recursive https://github.com/deepseek-ai/DeepGEMM-Ascend.git "$DEEP_GEMM_PATH"
cd "$DEEP_GEMM_PATH"

# 2. 加载 CANN 9.3.0 工具链并原地编译 C++ 扩展（若容器 GCC 13 报 stl_pair.h 错误，再加 CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11）
source /usr/local/Ascend/cann-9.3.0-beta.1/set_env.sh
bash develop.sh
# （如 develop.sh 报缺 tree-sitter 或需直接编扩展，也可改用：python3 setup.py build_ext --inplace）

# 3. 验证已成功切换为 AscendC URMA 版（10 秒，不占 NPU）
cd /home/d00957057/Private-ascend/mega_moe/glm-mega-moe-zyz
DEEP_GEMM_PATH="$DEEP_GEMM_PATH" bash run_ep64_matrix.sh --check
# 确认输出中出现：AscendC_URMA_detected=True
```

确认 `AscendC_URMA_detected=True` 后，在 **8 台容器** 带上 `DEEP_GEMM_PATH` 重新跑性能对比测试：

```bash
export DEEP_GEMM_PATH=/home/d00957057/DeepGEMM-Ascend-urma
cd /home/d00957057/Private-ascend/mega_moe/glm-mega-moe-zyz

# (1) T=128 三路同盘对比：AscendC 原生 URMA vs B0 vs B3（RMSNorm 分支）
TOKENS=128 MODE=rmsnorm VARIANTS=b0,b3 INCLUDE_ASCENDC=1 WARMUPS=5 TESTS=16 \
  OUT_DIR=./ep64_head_opt_t128_urma_out \
  NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_head_opt.sh

# (2) T=96 三路同盘对比：AscendC 原生 URMA vs B0 vs B3（RMSNorm 分支）
TOKENS=96 MODE=rmsnorm VARIANTS=b0,b3 INCLUDE_ASCENDC=1 WARMUPS=5 TESTS=20 \
  OUT_DIR=./ep64_head_opt_t96_urma_out \
  NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_head_opt.sh

# (3) 10-Shape x 2-Backend 完整矩阵对比（加 --require-ascendc-urma 强制校验 URMA 未退化为 MTE）
MODE=rmsnorm EXTRA_ARGS="--require-ascendc-urma" \
  NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_matrix.sh
```

Node 0 查看对比汇总表：
```bash
cat ep64_head_opt_t128_urma_out/ep64_head_opt_summary.md
cat ep64_head_opt_t96_urma_out/ep64_head_opt_summary.md
cat ep64_matrix_out/ep64_matrix_summary.md
```

---

### 第 3 步（可选）：8 台机器离线预编译（不占 NPU，减少正式跑卡等待）

```bash
bash run_ep64_matrix.sh --precompile
```

仅编译 2 个 `cap` 桶（`cap=96` 覆盖 `T <= 96`，`cap=128` 覆盖 `T = 128`），约 15 秒完成。

---

### 第 4 步：运行 10-Shape × 2-Backend 完整性能矩阵（共 20 组数据）

覆盖 `batch = 1, 2, 4, 8, 16`、`seq_len = 4, 6, 8` 对应的全部 10 个 `T` 值：
`T ∈ [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]`，每个 `T` 依次测试：
1. **TileLang E2 最优版**（默认 `MODE=sglang`，对应 `208.47 us` 配置：`low_latency=True, combine_urma=True, use_sentinel_combine=True, dispatch_urma=True, dispatch_urma_experts=2, has_rms_norm=False, soft_clamp=True, post_scale=2.5`）
2. **AscendC URMA（DeepGEMM-Ascend）**

在 **8 台容器内同时执行**（`RUN_NODE_ID` 由 `parallel.sh` 自动提供；加 `--require-ascendc-urma` 防止 AscendC 静默回退 MTE）：

```bash
# 完整 10-Shape x 2-Backend = 20 组数据（默认 SGLang+GLM 208.47 us 配置 vs AscendC URMA）
EXTRA_ARGS="--require-ascendc-urma" NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_matrix.sh
```

#### 只跑 `T=96` 快速验证指令（直接复用 `run_ep64_matrix.sh`）

```bash
# (A) 只跑 T=96：SGLang+GLM (E2, 208.47 us) vs AscendC URMA
EXTRA_ARGS="--shapes 96 --require-ascendc-urma" \
  NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_matrix.sh

# (B) 只跑 T=96（RMSNorm）：同盘 A/B 对比 E2 Base vs E2 + HybridSharded（8 分片动态尾段）vs AscendC URMA
MODE=rmsnorm EXTRA_ARGS="--shapes 96 --compare-hybrid --require-ascendc-urma" \
  NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_matrix.sh

# (C) 只跑 T=96（RMSNorm Skew 负载不均）：验证 HybridSharded 在长尾场景下的收益
MODE=rmsnorm ROUTING=skew EXTRA_ARGS="--shapes 96 --compare-hybrid --require-ascendc-urma" \
  NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_matrix.sh
```

> **说明**：`SGLang+GLM`（`has_rms_norm=False`）在 `T=96` 下内核已内置零原子的 `kCanHalfTailSentinelNoRMS`（将尾部 32 个 token 沿 `H/2` 切为 64 个半行，64 核严格 1.5 token/核静态均衡）；而 `RMSNorm`（`has_rms_norm=True`）因需整行平方和无法拆半，故新增的 `HybridSharded`（`opt_hybrid_sharded_reduce=True`）专门针对 **`RMSNorm` `T > 64`** 场景（前 64 个 token 零原子静态直取 + `AIV0` 2-slot PreReduce + 尾部 `64..T-1` 经 8 个 128B 对齐独立分片动态领取）。

#### 其他常用可选参数

```bash
# 切换为 RMSNorm 模式（210.28 us 配置，与 AscendC RMSNorm bit-exact 对拍）：
MODE=rmsnorm NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_matrix.sh

# 测试负载不均路由（Zipf skew）：
ROUTING=skew NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_matrix.sh

# 自定义 warmup / repeat 次数（默认 WARMUPS=3 TESTS=8）：
WARMUPS=2 TESTS=5 NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_matrix.sh

# 每个 T 单独按 cap=T 编译（默认用 cap=96/128 两档，与 208.47 us 基线严格一致）：
EXTRA_ARGS="--per-shape-cap" NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_matrix.sh

# 指定 URMA 版 DeepGEMM 路径：
DEEP_GEMM_PATH=/path/to/DeepGEMM-Ascend-urma NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_matrix.sh
```

#### 查看 20 组矩阵结果（在 Node 0 执行）

```bash
# 查看格式化 Markdown 对比表（10 行并排对比 TileLang E2 vs AscendC）
cat ep64_matrix_out/ep64_matrix_summary.md

# 查看 20 行扁平 CSV（可直接导入 Excel / 画图）
cat ep64_matrix_out/ep64_matrix_results.csv

# 完整 JSON 与 Node 0 运行日志
ls -lh ep64_matrix_out/
```

---

### 第 5 步：运行 64 卡 `B0 / B1 / B3 / B3b` 头部优化消融 A/B 验证（`run_ep64_head_opt.sh`）

验证 **B1（纯 Scalar `kDispatched`）**、**B3（16 AIV0 + 32 AIV1 = 48 AIV 协同首波 `Blk 0..1` 后切回 32:32）** 与 **B3b（48 AIV 仅协同 `Blk 0` 后立即切回 32:32）** 在真实 64 卡 `E2`（含 `Dispatch URMA E<2`）上的收益，默认同时测 `SGLang_GLM (208.47 us)` 与 `RMSNorm (210.28 us)` 并附带 5 阶段硬件 cycle 拆解（`meta / fw_wait / cmp / reduce`）：

```bash
# （可选）各节点离线预编译（不占 NPU）
bash run_ep64_head_opt.sh --precompile

# 8 台容器同时执行同盘 A/B 对比（默认 MODE=both，只测 RMSNorm 可加 MODE=rmsnorm）
NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_head_opt.sh

# 【T=128 三路同盘对比：AscendC 原生 URMA vs B0 vs B3（RMSNorm 分支，需先按第 2.5 步编好 DEEP_GEMM_PATH）】
DEEP_GEMM_PATH=/home/d00957057/DeepGEMM-Ascend-urma \
  TOKENS=128 MODE=rmsnorm VARIANTS=b0,b3 INCLUDE_ASCENDC=1 WARMUPS=5 TESTS=16 \
  OUT_DIR=./ep64_head_opt_t128_urma_out \
  NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_head_opt.sh

# Node 0 查看对比汇总表
cat ep64_head_opt_out/ep64_head_opt_summary.md
# T=128 汇总表：
cat ep64_head_opt_t128_urma_out/ep64_head_opt_summary.md
```

---

### 第 6 步：运行 RMSNorm 最新代码 vs `+ Atomic` 尾段 A/B 对比（`run_ep64_rmsnorm_atomic.sh`）

专门在 **`has_rms_norm=True`（RMSNorm 开启，E2 Dispatch URMA E<2 + Combine URMA Sentinel，`T=96`）** 下，对最新代码的 `B0` / `B3 (Coop48 Blk0..1)` / `B3b (Coop48 Blk0)` 分别同盘对比 **未加 atomic vs 加 `opt_hybrid_sharded_reduce=True`（`_atomic` 后缀）** 的 64 卡性能与 5 阶段硬件 cycle 拆解（`meta / fw_wait / cmp / reduce`），并校验 `det=0, nan=0, neq=0`：

```bash
# （可选）1. 10 秒 CPU-only 环境自检（不占 NPU）
bash run_ep64_rmsnorm_atomic.sh --check

# （可选）2. 各节点离线预编译全部 RMSNorm Base / _atomic 内核（不占 NPU）
bash run_ep64_rmsnorm_atomic.sh --precompile

# 3. 8 台容器同时执行同盘 A/B 对比（默认 VARIANTS=b0,b3,b3b，共 3 组 6 变体）
NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_rmsnorm_atomic.sh

# 可选：只跑 B3 vs B3_atomic（2 变体极速对比）或测 Skew 负载不均路由
# VARIANTS=b3 NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_rmsnorm_atomic.sh
# ROUTING=skew NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_rmsnorm_atomic.sh

# 4. Node 0 查看汇总对比表
cat ep64_rmsnorm_atomic_out/ep64_rmsnorm_atomic_summary.md
```

---

### 第 7 步：采集 RMSNorm 分支 64 卡指令级流水并生成 Perfetto Trace（`run_inst_prof_rmsnorm.sh`）

基于 `ascend-kernel-timeline-prof`（16 B 双 store 紧凑事件、外层全量 + 内层 K-loop 采样 `<3%` 开销、3 连发硬件对齐、P2P 自动回传 Node 0），专门采集 **RMSNorm 分支（`has_rms_norm=True`, `E2 Dispatch URMA E<2`, `Combine URMA Sentinel`, `T=96`, `EP64`）** 的全核时间线，支持按 `VARIANT=b3|b0|b1|b3b` 切换变体（含 `AIV0` 协同 dispatch 细粒度打点），并自动输出 `unit_breakdown.csv`、`bubbles_by_role.csv` 和可直接在 [ui.perfetto.dev](https://ui.perfetto.dev) 打开的 `chrome_trace_r0_slowest.json`：

```bash
# （可选）1. 10 秒 CPU-only 环境自检（不占 NPU）
bash run_inst_prof_rmsnorm.sh --check

# （可选）2. 各节点离线预编译（不占 NPU，同时缓存 unprof + prof 双内核）
VARIANT=b3 bash run_inst_prof_rmsnorm.sh --precompile

# 3. 8 台容器同时执行 64 卡 RMSNorm 流水采集（默认 VARIANT=b3, SYNC_MODE=0 overlap 模式）
#    如需采基线对比可切 VARIANT=b0；如需采隔离硬件管线耗时可切 SYNC_MODE=1
NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_inst_prof_rmsnorm.sh
# 示例：采集 B0 基线 overlap 流水
# VARIANT=b0 NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_inst_prof_rmsnorm.sh
# 示例：采集 B3 pipe_sync 流水（隔离 MTE2/MTE1/M/FIX/V/MTE3 纯硬件周期）
# VARIANT=b3 SYNC_MODE=1 NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_inst_prof_rmsnorm.sh
```

采集完成后在 **Node 0** 查看分析产物（默认输出目录 `inst_prof_rmsnorm_<variant>_<overlap|pipesync>_du2/analysis/`）：

```bash
# 查看 64 卡汇总、开销校验（overflow==0 / overhead<=5%）与跨卡通信延迟分位
cat inst_prof_rmsnorm_b3_overlap_du2/analysis/summary.json | head -n 80

# 查看 AIC / AIV0 / AIV1 各指令单元耗时占比
cat inst_prof_rmsnorm_b3_overlap_du2/analysis/unit_breakdown.csv

# 查看 Top 残余气泡（按 prev_unit -> next_unit 归因）
head -n 30 inst_prof_rmsnorm_b3_overlap_du2/analysis/bubbles_by_role.csv

# Perfetto 时间线文件（下载到本地拖入 https://ui.perfetto.dev 即可查看）
ls -lh inst_prof_rmsnorm_b3_overlap_du2/analysis/chrome_trace_r0_slowest.json
```

---

### 第 8 步：运行保留的原版 `T=96` 完整单例测试（`run_ep64_node.sh`）

如需复测原版 `T=96` 全套 21 变体（含 `E0/E2`、GLM/SGLang、Skew、5 阶段硬件 cycle 拆解）：

```bash
NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_node.sh
```

结果位于 Node 0：

```bash
cat ep64_out/ep64_summary.md
```

---

## 三、异常退出清理（8 台容器各执行一次）

如果某次测试中途 `Ctrl+C` 或异常退出，建议在 8 台容器内清理残留进程并检查 NPU 状态后再重跑：

```bash
pkill -9 -f "bench_ep64_matrix\.py|bench_ep64_head_opt\.py|bench_ep64_rmsnorm_atomic\.py|bench_ep64_stage4\.py|bench_ep64_inst_prof\.py|run_ep64_matrix\.sh|run_ep64_head_opt\.sh|run_ep64_rmsnorm_atomic\.sh|run_ep64_node\.sh|run_inst_prof.*\.sh|msprof" || true
npu-smi info
```

---

## 四、当前基线参考（8×8 64 卡实测）

- **`T=96`（SGLang+GLM，`E2`）**：**`208.47 us` max / `204.02 us` mean**（`det=0, nan=0, neq=0`）
- **`T=96`（RMSNorm，`E2`）**：**`210.28 us` max / `205.98 us` mean**（`aic_mad = 73.4%`）
- **对比 B09 AscendC URMA（`220.83 us` max / `212.07 us` mean）**：领先 **`10.5 ~ 12.4 us`**
