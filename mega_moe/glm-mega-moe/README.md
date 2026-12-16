# GLM Mega-MoE (TileLang Stage 4, EP64 URMA + Sentinel)

当前目录为面向 GLM-5 EP64 Decode 场景的 TileLang Stage 4 Mega-MoE 融合算子实现（支持 2-lane HCOMM UBC_CTP/URMA Combine Push 与双缓冲 `0xFF` Sentinel 协议）。

## 目录结构

| 文件 | 说明 |
|---|---|
| `tilelang_mega_moe_stage4.py` | TileLang 手排流水 Stage 4 主算子与对称 Workspace 布局 (`339,738,624 B`)，含 2-row 交错展开 `tl_s4_swiglu_quant_inplace_ub` |
| `standalone_ops/mega_moe_stage4_comm.hpp` | 设备端 AIC/AIV0/AIV1 通信与调度实现（含 `aic_run_gemm_m128_l1` 硬件 `unit_flag`、安全 `kCanFastRMSNormSentinel` 512B URMA Sentinel + 预解包 FP32 RMSNorm、URMA Jetty/CQ Drain） |
| `standalone_ops/tl_urma_channels.cpp` | 零 PyTorch 依赖的独立 C++17 HCOMM UBC_CTP (URMA) 通道初始化动态库源码 |

## 测试规格（EP64 Decode 单例）

| 参数 | 配置 |
|---|---|
| 集群与硬件 | B09 / B02 8 节点 × 8 卡（64 × Ascend950DT，CANN 9.3.0-beta.1） |
| 并行规模 | `EP = 64`, `num_ranks = 64` |
| Token / Batch | `T = 96` (`bs = 16`, `verify_tokens = 6`) |
| 模型维度 | `H = 7168`, `I = 3072`, `SI = 3072` |
| 专家配置 | `E = 576`（9 experts/rank）, `K = 8`, `Shared = 1` |
| 算子选项 | `low_latency = True`, `has_rms_norm = True`, `combine_urma = True`, `soft_clamp = False`, `activation_clamp = 7.0`, `rms_eps = 1e-6` |
| 评测配置 | B09: `bench_msprof` (`num_warmups = 3`, `num_tests = 10`)；B02: `bench_msprof` (`num_warmups = 2`, `num_tests = 6`, `TASK_QUEUE_ENABLE = 0`) |

## 性能结果（64 卡实测）

### 最新优化版（B02 64 卡实测，`aic_run_gemm_m128_l1` + 2-row SwiGLU + `kCanFastRMSNormSentinel`）

| 指标 | TileLang Stage 4 URMA | AscendC URMA (`deep_gemm`) | 差值 (TL vs AscendC) |
|---|---:|---:|---:|
| **64 卡 Max 耗时 (µs)** | **232.76** | **229.58** | **+3.18 µs (+1.38%)** |
| **64 卡 Mean 耗时 (µs)** | **224.04** | **222.45** | **+1.59 µs (+0.72%)** |
| **64 卡 Min 耗时 (µs)** | **218.67** | **217.13** | **+1.54 µs (+0.71%)** |
| Max–Min Spread (µs) | 14.10 | 12.46 | +1.64 µs |
| URMA Combine 行数（64 卡单轮） | 42,992 | 42,992 | 0 |
| Rank-0 `profile_us` | 220.30 | 217.68 | +2.62 µs |
| Rank-0 `aic_mad` | 68.49% | 70.34% | -1.85% |
| Rank-0 `aic_mte2` | 64.49% | 64.88% | -0.39% |
| Rank-0 `aic_mte1` | 54.12% | 52.38% | +1.74% |
| Rank-0 `aic_fixpipe` | 14.52% | 16.93% | -2.41% |
| Rank-0 `aiv_vec` | 36.05% | 31.58% | +4.47% |
| Rank-0 `aiv_mte2` | 50.56% | 51.16% | -0.60% |
| Rank-0 `aiv_mte3` | 26.51% | 29.08% | -2.57% |

> 注：本轮定位到物理硬件 `aic_mad` 纯计算下界约为 `151 µs`（TileLang `150.88 µs` vs AscendC `153.11 µs`），受 `T=96` 下 32 AIC 核 `PIPE_M` 算力与 Dispatch/Combine 串行尾延迟限制，当前版本已在 B02 上与 AscendC 拉齐至 **+0.72%**，且保持 100% 比特级确定性。

### B09 64 卡基线对比参考

| 指标 | TileLang Stage 4 URMA | AscendC URMA (`deep_gemm`) | 差值 (TL vs AscendC) |
|---|---:|---:|---:|
| **64 卡 Max 耗时 (µs)** | **222.43** | **220.83** | **+1.59 µs (+0.72%)** |
| **64 卡 Mean 耗时 (µs)** | **213.73** | **212.07** | **+1.66 µs (+0.78%)** |
| **64 卡 Min 耗时 (µs)** | **204.48** | **204.14** | **+0.34 µs (+0.17%)** |
| Max–Min Spread (µs) | 17.95 | 16.69 | +1.26 µs |
| 相对整网参考 `224.19 µs` | **-1.76 µs (-0.79%)** | -3.36 µs (-1.50%) | — |
| URMA Combine 行数（64 卡单轮） | 42,992 | 42,992 | 0 |

## 精度与确定性状态

| 检查项 | 结果 |
|---|---|
| 64 卡 Sentinel 双缓冲联合诊断（`init_workspace(..., use_sentinel=True)`） | URMA / MTE 均满足 `det_neq_12 = 0`, `det_neq_13 = 0`, `det_neq_14 = 0`, `det_neq_15 = 0`, `nan = 0`, `inf = 0`, `bank0/bank1 non_0xFFFF = 0`, `URMA vs MTE bitwise neq = 0` (`cos = 1.0`, `max_abs = 0.0`) |
| Rank-0 前 16 Token vs 64 卡精确 FP32（真实量化权重） | `cos = 0.9999952`, `rel_l2 = 0.003096`, `max_abs = 0.050344`, `stats = 64/64` |
