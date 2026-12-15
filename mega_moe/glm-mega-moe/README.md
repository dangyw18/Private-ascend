# GLM Mega-MoE (TileLang Stage 4, EP64 URMA + Sentinel)

当前目录为面向 GLM-5 EP64 Decode 场景的 TileLang Stage 4 Mega-MoE 融合算子实现（支持 2-lane HCOMM UBC_CTP/URMA Combine Push 与双缓冲 `0xFF` Sentinel 协议）。

## 目录结构

| 文件 | 说明 |
|---|---|
| `tilelang_mega_moe_stage4.py` | TileLang 手排流水 Stage 4 主算子与对称 Workspace 布局 (`339,738,624 B`) |
| `standalone_ops/mega_moe_stage4_comm.hpp` | 设备端 AIC/AIV0/AIV1 通信与调度实现（含 AICore HCOMM POD ABI 与 URMA Jetty/CQ Drain） |
| `standalone_ops/tl_urma_channels.cpp` | 零 PyTorch 依赖的独立 C++17 HCOMM UBC_CTP (URMA) 通道初始化动态库源码 |

## 测试规格（EP64 Decode 单例）

| 参数 | 配置 |
|---|---|
| 集群与硬件 | B09 8 节点 × 8 卡（64 × Ascend950DT，CANN 9.3.0-beta.1） |
| 并行规模 | `EP = 64`, `num_ranks = 64` |
| Token / Batch | `T = 96` (`bs = 16`, `verify_tokens = 6`) |
| 模型维度 | `H = 7168`, `I = 3072`, `SI = 3072` |
| 专家配置 | `E = 576`（9 experts/rank）, `K = 8`, `Shared = 1` |
| 算子选项 | `low_latency = True`, `has_rms_norm = True`, `combine_urma = True`, `soft_clamp = False`, `activation_clamp = 7.0`, `rms_eps = 1e-6` |
| 评测配置 | `bench_msprof` (`num_warmups = 3`, `num_tests = 10`, `barrier_comm_profiling = True`, `backend = "fast"`, `TASK_QUEUE_ENABLE = 0`) |

## 性能结果（64 卡实测）

| 指标 | TileLang Stage 4 URMA | AscendC URMA (`deep_gemm`) | 差值 (TL vs AscendC) |
|---|---:|---:|---:|
| **64 卡 Max 耗时 (µs)** | **222.43** | **220.83** | **+1.59 µs (+0.72%)** |
| **64 卡 Mean 耗时 (µs)** | **213.73** | **212.07** | **+1.66 µs (+0.78%)** |
| **64 卡 Min 耗时 (µs)** | **204.48** | **204.14** | **+0.34 µs (+0.17%)** |
| Max–Min Spread (µs) | 17.95 | 16.69 | +1.26 µs |
| 相对整网参考 `224.19 µs` | **-1.76 µs (-0.79%)** | -3.36 µs (-1.50%) | — |
| URMA Combine 行数（64 卡单轮） | 42,992 | 42,992 | 0 |
| Rank-0 `profile_us` | 204.48 | 204.55 | -0.07 µs |
| Rank-0 `aic_mad` | 74.91% | 73.94% | +0.97% |
| Rank-0 `aic_mte2` | 67.61% | 69.43% | -1.82% |
| Rank-0 `aic_mte1` | 56.86% | 55.65% | +1.21% |
| Rank-0 `aic_fixpipe` | 18.32% | 18.54% | -0.22% |
| Rank-0 `aiv_vec` | 37.84% | 31.10% | +6.74% |
| Rank-0 `aiv_mte2` | 50.04% | 50.43% | -0.39% |
| Rank-0 `aiv_mte3` | 28.21% | 30.53% | -2.32% |

## 精度与确定性状态

| 检查项 | 结果 |
|---|---|
| 64 卡 Sentinel 双缓冲联合诊断（`init_workspace(..., use_sentinel=True)`） | URMA / MTE 均满足 `det_neq_12 = 0`, `det_neq_13 = 0`, `nan = 0`, `inf = 0`, `bank0/bank1 non_0xFFFF = 0`, `URMA vs MTE bitwise neq = 0` |
| Rank-0 前 16 Token vs 64 卡精确 FP32（真实量化权重） | `cos = 0.999995`, `rel_l2 = 0.003096`, `max_abs = 0.050344`, `stats = 64/64` |
