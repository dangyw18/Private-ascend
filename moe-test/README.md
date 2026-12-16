# GLM Mega-MoE Stage 4 性能与精度一键测试 (`moe-test`)

本目录提供开箱即用的性能 + 精度 + 确定性 + 32 核 cycle waterfall 验证脚本，直接调用 `../mega_moe/glm-mega-moe/` 中的最新优化算子（Opt 6F）。

## 测试规格

- `T = 96` (`bs = 16`, MTP), `H = 7168`, `I = SI = 3072`, `K = 8`, `Shared = 1`, `LOCAL_EXPERTS = 9`（`E = 9 * EP`）
- `low_latency = True`, `has_rms_norm = True`, `soft_clamp = False`, `use_sentinel_combine = True`
- 输出包含：`RESULT tl_acc`（确定性 + NaN/Inf + 统计计数）、`RESULT tl_fp32`（FP32 余弦相似度）、`RESULT tl_prof`（msprof 耗时与 PMU 利用率）、`RESULT tl_trace_rank0`（32 核流水线里程碑）、`RESULT ac_prof`（若环境有 `dg.mega_moe` 则自动测 AscendC 对比）。

## 快速运行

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

### 3. 常用可选环境变量
- `CORES=28`：若机器为 28 核 bin（默认 `32`）
- `TRACE=0`：仅跑正式 `bench_msprof` 耗时，跳过 cycle tracer
- `ASCENDC=0`：跳过 AscendC 对比测试
- `TILELANG_PATH=/path/to/tilelang`、`DEEPGEMM_PATH=/path/to/DeepGEMM-Ascend`：若不在默认路径可手动指定

运行完成后结果会打印在终端并保存在 `moe-test/last_run.log`，把 `RESULT ...` 几行反馈即可。
