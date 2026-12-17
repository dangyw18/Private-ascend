# GLM Mega-MoE Stage 4 性能、精度与 8 机 64 卡流水采集测试 (`moe-test`)

本目录提供开箱即用的性能 + 精度 + 确定性 + 32 核核内流水线 + **Ascend PyTorch Profiler 集群流水采集**脚本，直接调用 `../mega_moe/glm-mega-moe/` 中的最新优化算子（Opt 6F）。

## 目录说明

| 文件 | 用途 |
|---|---|
| `run.sh` | 快速一键性能 + 精度 + 确定性 + 32 核核内 cycle waterfall 测试 |
| `run_prof.sh` | **带 8 机 8 卡 / 单机 8 卡全链路流水采集**（基于昇腾官方文档 [Ascend PyTorch Profiler 性能数据采集和自动解析](https://www.hiascend.com/document/detail/zh/canncommercial/latest/devaids/Profiling/atlasprofiling_16_0033.html)） |
| `bench_fast_trace.py` | 评测主程序：支持 `bench_msprof` 精准耗时、Rank 0 + 最慢卡 32 核核内 tracer、`torch_npu.profiler.profile` + `mstx` 打点采集 |
| `stage4_8card_smoke_and_bench.py` | 数据造数与 FP32 参考依赖 |

## 测试规格

- `T = 96` (`bs = 16`, MTP), `H = 7168`, `I = SI = 3072`, `K = 8`, `Shared = 1`, `LOCAL_EXPERTS = 9`（`E = 9 * EP`）
- `low_latency = True`, `has_rms_norm = True`, `soft_clamp = False`, `use_sentinel_combine = True`
- 输出包含：`RESULT tl_acc`（确定性 + NaN/Inf + 统计计数）、`RESULT tl_fp32`（FP32 余弦相似度）、`RESULT tl_prof`（msprof 耗时与 PMU 利用率）、`RESULT tl_trace_rank0` / `RESULT tl_trace_slowest`（Rank 0 与最慢卡的 32 核核内流水里程碑）、`RESULT ac_prof`（若环境有 `dg.mega_moe` 则自动测 AscendC 对比）。

---

## 一、快速性能测试 (`run.sh`)

### 1. 单机 8 卡（默认，`EP=8, E=72, URMA=0, 32 核`）
```bash
cd moe-test
bash run.sh
```

### 2. 8 机 64 卡（`EP=64, E=576, URMA=1`）
在每台机器的容器内执行（替换 `NODE_RANK=0..7`、`MASTER_ADDR` 和本机 `HCCL_IF_IP`）：
```bash
cd moe-test
HCCL_SOCKET_IFNAME=data0.172 GLOO_SOCKET_IFNAME=data0.172 TP_SOCKET_IFNAME=data0.172 \
HCCL_IF_IP=<本机网卡IP> MASTER_ADDR=<Rank0_IP> \
EP=64 NNODES=8 NODE_RANK=<0..7> bash run.sh
```

---

## 二、8 机 64 卡 / 单机 8 卡流水采集 (`run_prof.sh`)

`run_prof.sh` 严格参考昇腾官方 [`torch_npu.profiler.profile`](https://www.hiascend.com/document/detail/zh/canncommercial/latest/devaids/Profiling/atlasprofiling_16_0033.html) 大集群最佳实践设计：
1. **先本地落盘、后离线解析，避免共享存储性能膨胀**：每节点 8 张卡先将原始数据写到本机本地盘 `PROF_LOCAL_DIR=/tmp/tl_moe_prof_<TAG>/node_<NODE_RANK>`（采集期关闭在线解析 `PROF_ANALYSE=0`），采集结束后再由 8 个节点并行离线调用 `torch_npu.profiler.profiler.analyse(...)` 解析，最后若配置了 `PROF_SHARED_DIR` 再自动汇聚到共享存储。
2. **双格式输出（`Text + Db`）+ `PipeUtilization` + `Level1` + `mstx` 打点**：
   - 同时导出 `trace_view.json`、`kernel_details.csv` 与 `ascend_pytorch_profiler_<rank>.db`；
   - `worker_name` 规范命名为 `rank<00..63>_<hostname>`，方便 **MindStudio Insight** 自动按 64 卡聚合展示时间线；
   - 通过 `torch_npu.npu.mstx.range_start/range_end` 在计算流上标记每次 `tl_mega_moe_step*`（及 `ac_mega_moe_step*`），快速对齐 Host 下发与 Device 执行。
3. **宏观 + 微观双视角定位瓶颈**：
   - **宏观 64 卡视角（`torch_npu.profiler`）**：在 MindStudio Insight 中一眼看出 64 卡启动偏斜（Host Launch Skew）、跨卡快慢卡木桶效应、HCCL 同步空泡和 AIC/AIV 硬件 PMU；
   - **微观单卡 32 核视角（`tl_trace_rank0` + `tl_trace_slowest`）**：同步输出 Rank 0 和全网最慢 Rank 的核内 32 核时间线（`aiv0_meta_end`、`dur_aic_l1_task0_incl_wait`、`aic_all_gemm_end`、`aiv1_push_done`、`aiv0/1_reduce_end`）。

### 1. 单机 8 卡采集
```bash
cd moe-test
bash run_prof.sh
```

### 2. 8 机 64 卡采集（推荐配合 `RUN_TAG` 和 `PROF_SHARED_DIR` 汇聚到共享目录）
在 8 台机器容器内使用**相同的 `RUN_TAG` 与 `PROF_SHARED_DIR`** 运行（替换 `NODE_RANK=0..7`、`MASTER_ADDR` 和本机 `HCCL_IF_IP`）：
```bash
cd moe-test
HCCL_SOCKET_IFNAME=data0.172 GLOO_SOCKET_IFNAME=data0.172 TP_SOCKET_IFNAME=data0.172 \
HCCL_IF_IP=<本机网卡IP> MASTER_ADDR=<Rank0_IP> \
RUN_TAG=ep64_opt6f PROF_SHARED_DIR=/mnt/share/tl_moe_prof/ep64_opt6f \
EP=64 NNODES=8 NODE_RANK=<0..7> bash run_prof.sh
```

> 若磁盘空间有限，可通过 `PROF_RANKS=0,8,16,24,32,40,48,56` 仅采集每节点 1 张卡（或指定慢卡 Rank 列表，支持逗号和区间如 `0-7,53`）。

### 3. 采集参数速查（环境变量）

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `PROF_LOCAL_DIR` | `/tmp/tl_moe_prof_<TAG>/node_<NODE_RANK>` | 本机原始落盘路径（避免直接写 NFS 导致性能膨胀） |
| `PROF_SHARED_DIR` | 空 | 离线解析完成后自动汇聚拷贝的目标共享目录（8 机推荐设置） |
| `PROF_LEVEL` | `Level1` | `Level0` / `Level1`（含 CANN+NPU+AIC PMU+HCCL）/ `Level2` |
| `PROF_AIC_METRICS` | `PipeUtilization` | 可切换 `ArithmeticUtilization` / `Memory` / `MemoryUB` / `L2Cache` / `ResourceConflictRatio` |
| `PROF_EXPORT_TYPE` | `both` | `both`（同时生成 `Text` + `Db`）/ `text` / `db` |
| `PROF_WAIT` / `PROF_WARMUP` / `PROF_ACTIVE` | `1` / `2` / `3` | `torch_npu.profiler.schedule` 采集窗口（共 `6` 步，仅录最后 3 步） |
| `PROF_ANALYSE` / `POST_ANALYSE` | `0` / `1` | 采集期关闭在线解析，结束后由各节点本地并行离线解析 |
| `PROF_RANKS` | `all` | 采集的 Rank 集合（`all` 或如 `0,8,16,24,32,40,48,56`） |
| `PROF_MSTX` | `1` | 开启 `mstx` 自定义流打点（标记 `tl_mega_moe_step*`） |
| `PROF_BARRIER` | `1` | 每步前做 `dist.barrier()` 对齐 64 卡起点，便于观察木桶效应 |
| `CORES` / `TRACE` / `ASCENDC` | `32` / `1` / `1` | 28 核机器设 `CORES=28`；不测 AscendC 设 `ASCENDC=0` |

### 4. 如何查看流水图与定位瓶颈

1. **MindStudio Insight 可视化（推荐）**：
   - 将汇聚后的目录（`PROF_SHARED_DIR`，内含 `node_0..node_7` 下 64 个 `rank*_ascend_pt` 目录）直接导入 **MindStudio Insight**；
   - 在 **Timeline** 视图中对齐查看 64 张卡的 `tl_mega_moe_step*` 区间与 `kernel` 耗时，确认是否存在 Host 下发偏斜或个别慢卡（Straggler）；
   - 在 **Summary / Operator** 视图中检查 `aic_mac_ratio`（`aic_mad`）、`aic_mte2_ratio`、`aiv_vec_ratio`、`aiv_mte2_ratio`。
2. **命令行集群聚合分析（`msprof-analyze`）**：
   ```bash
   msprof-analyze cluster -d /mnt/share/tl_moe_prof/ep64_opt6f --mode all
   ```
3. **浏览器轻量查看单卡 JSON**：
   - 将任意卡目录下的 `ASCEND_PROFILER_OUTPUT/trace_view.json` 拖入 Chrome `chrome://tracing` 或 [Perfetto UI](https://ui.perfetto.dev/)。
4. **日志反馈**：
   - 运行完成后日志保存在 `moe-test/last_prof_node0.log`（`run.sh` 保存在 `moe-test/last_run.log`），把其中的 `RESULT tl_acc`、`RESULT tl_fp32`、`RESULT tl_prof`、`RESULT tl_trace_rank0`、`RESULT tl_trace_slowest`（以及若有 `RESULT ac_prof`）发给我即可继续定位优化。
