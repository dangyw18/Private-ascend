# GLM Mega-MoE (TileLang Stage 4, EP64 URMA + Sentinel, BaseSched Default)

当前目录为面向 GLM-5 EP64 Decode 场景的 TileLang Stage 4 Mega-MoE 融合算子交付版本（UBMEM 按需 Dispatch Pull + 2-lane HCOMM UBC_CTP/URMA Combine Push + 双缓冲 `0xFF` Sentinel 协议），**默认调度策略为 `BaseSched`（`lpt_schedule=False`）**。

在 B09 8 节点 64 卡实测（`T=96, E=576, K=8, H=7168, I=3072, SH=1`）下：
- **带 RMSNorm（默认 GLM Decode，`V4_Combo_MetaDispPreRed`）**：同轮 64 卡 A/B 复测（`warmups=5, tests=16`）达到 **`64 卡 Max = 206.87 µs / Mean = 201.17 µs / Min = 192.85 µs / Spread = 14.02 µs`**（Rank-0 `aic_mad = 76.53%`），相对同轮清理版基线 `6882468`（`Max = 208.91 µs / Mean = 202.49 µs`）**稳定降低 `-2.04 µs`（Max）/ `-1.32 µs`（Mean）**，较 AscendC URMA 参考基线（`220.83 µs`）快 **`-13.96 µs`（`0.9368×`）**；
- **SGLang + GLM `soft_clamp`（`post_scale=2.5`）**：**`64 卡 Max = 208.00 µs / Mean = 201.59 µs / Min = 192.68 µs`**（`0.9419×` AscendC URMA）。

## 本轮优化内容（`V4_Combo_MetaDispPreRed`，默认开启）

在清理版基线 `6882468` 上新增三项可开关优化（`opt_meta=True`, `opt_disp=True`, `opt_aiv0_prereduce=True`）：
1. **Metadata 路径精简（`TL_S4_OPT_META`）**：`build_metadata_vf` 使用纯 UB 紧凑命中表 `ub_hit_pack` 消除 `expert_token_topk_idx` 的 GM 往返与全芯片 `asc_threadfence()`；将 `token_dst_metadata` 768 次 GM 写从关键核 `core 0` 分摊到空闲核 `core 9..31`；`recv_count` 轮询与前缀和由 1-Warp 升级为 2-Warp（64 线程）并发。
2. **首波 Dispatch Pull 优化（`TL_S4_OPT_DISP`）**：将每行 `store_route` 标量 GM 写延后到整块 MTE2/MTE3 搬运后统一发射，与 DMA 重叠；首波 Block 0 完成后直通续拉 Block 1 并收紧首波 `backoff(16)`。
3. **Final Reduce 无锁预归约（`TL_S4_OPT_AIV0_PREREDUCE`）**：采用非对称静态映射（`AIV0` 负责 2-token 通道、`AIV1` 每核仅 1 token，避免阻塞 `AIV1` epilogue 发布）；等待 `Shared L2` 期间仅 `AIV0` 用单次批量 MTE2 尾探针检查自身静态 token 并提前把 8 路 Routed 结果预归约到 UB（0 原子操作、0 全表扫描），`shared_output_ready` 后收紧尾段重试 `backoff`。

## 目录结构

| 文件 | 说明 |
|---|---|
| `tilelang_mega_moe_stage4.py` | TileLang 手排流水 Stage 4 主算子与对称 Workspace 布局（`339,738,624 B`），含 4-way 解耦 `vdiv(ftz_true)` SwiGLU+Quant，默认 `lpt_schedule=False`（`BaseSched`） |
| `standalone_ops/mega_moe_stage4_comm.hpp` | 设备端 AIC/AIV0/AIV1 通信与调度实现（含 AIV0/AIV1 交错 token 映射、Half-DB 512B URMA Sentinel + 预解包 FP32 RMSNorm、Routed 预加载与 1-shot 尾探针、URMA Jetty/CQ Drain、默认 `TL_S4_LPT_SCHEDULE=0`） |
| `standalone_ops/tl_urma_channels.cpp` | 零 PyTorch 依赖的独立 C++17 HCOMM UBC_CTP (URMA) 通道初始化动态库源码 |

## 测试规格（EP64 Decode）

| 参数 | 配置 |
|---|---|
| 集群与硬件 | B09 8 节点 × 8 卡（64 × Ascend950DT，CANN 9.3.0-beta.1） |
| 并行规模 | `EP = 64`, `num_ranks = 64` |
| 主测 Token / Batch | `T = 96`（`bs = 16`, `verify_tokens = 6`），另附 `T = 4 / 16 / 24` 与 Skewed `p=1.1` |
| 模型维度 | `H = 7168`, `I = 3072`, `SI = 3072` |
| 专家配置 | `E = 576`（9 experts/rank）, `K = 8`, `Shared = 1` |
| 默认选项 | `low_latency = True`, `has_rms_norm = True`, `combine_urma = True`, `use_sentinel_combine = True`, `lpt_schedule = False`（`BaseSched`）, `activation_clamp = 7.0`, `rms_eps = 1e-6` |
| 评测配置 | `bench_msprof`（`num_warmups = 3`, `num_tests = 8`, `barrier_comm_profiling = True`, `TASK_QUEUE_ENABLE = 0`） |

## 性能结果（B09 64 卡实测）

### 1. 主规格 `T=96`（Uniform）— TileLang Stage 4 URMA vs AscendC URMA

| 模式 | 64 卡 Max (µs) | Mean (µs) | Min (µs) | Spread (µs) | R0 `aic_mad` | R0 `aiv_vec` | vs AscendC URMA | 精度与确定性 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`TL_URMA_Sentinel_V4`（默认，`warmups=5, tests=16`）** | **206.87** | **201.17** | **192.85** | **14.02** | **76.53%** | 34.67% | **`0.9368×` (-13.96 µs)** | `det=0, neq_vs_base=0, cos=0.999996` |
| `V0_Base_6882468`（同轮对照基线，`warmups=5, tests=16`） | 208.91 | 202.49 | 193.43 | 15.48 | 76.28% | 35.11% | `0.9460×` (-11.92 µs) | `det=0, nan=0` |
| `TL_URMA_Sentinel_BaseSched`（历史 `6882468` 前基线） | 210.05 | 202.20 | 193.14 | 16.91 | 76.4% | 35.0% | `0.9512×` (-10.78 µs) | `det=0, neq_vs_urma=0, cos=0.999996` |
| `TL_URMA_Sentinel`（`lpt_schedule=True`） | 215.55 | 207.52 | 197.68 | 17.87 | 74.7% | 34.8% | `0.9761×` (-5.28 µs) | `det4=0, cos=0.999996, urma_rows=43,042` |
| `TL_URMA_GLM_soft_clamp` | 214.51 | 207.45 | 198.09 | 16.42 | 74.5% | 36.5% | `0.9714×` (-6.32 µs) | `det=0, cos=0.999996` |
| **`TL_URMA_SGLang_GLM_BaseSched`** | **208.00** | **201.59** | **192.68** | 15.32 | **76.6%** | 38.2% | **`0.9419×` (-12.83 µs)** | `det=0, neq_vs_urma=0, cos=1.0` |
| `TL_URMA_SGLang_GLM`（`lpt_schedule=True`） | 211.32 | 204.78 | 195.96 | 15.36 | 75.3% | 37.4% | `0.9569×` (-9.51 µs) | `det=0, cos=1.0, masked_cos=1.0` |
| `TL_MTE_Sentinel` | 226.92 | 218.19 | 208.15 | 18.77 | 70.0% | 32.1% | `1.0276×` (+6.09 µs) | `det=0, neq_vs_urma=0` |
| `AscendC_URMA_Ref (B09)` | 220.83 | 212.07 | 204.14 | 16.69 | 73.9% | 31.1% | `1.0000×` (ref) | B09 URMA AscendC 基线 |

### 2. 多 Batch / 偏斜路由实测（B09 64 卡）

| 用例 | EP64 TL URMA Max (µs) | 8 卡代理 (µs) | 跨机增量 (µs) |
|---|---:|---:|---:|
| `T4_uniform` | **150.04** | 134.18 | +15.86 |
| `T16_uniform` | **156.73** | 136.95 | +19.78 |
| `T24_uniform` | **158.68** | 138.49 | +20.19 |
| **`T96_uniform_BaseSched`（默认）** | **210.05** | 190.24 | +19.81 |
| **`T96_skew_p1.1_BaseSched`（默认）** | **259.81** | 234.58 | +25.23 |
| `T96_skew_p1.1`（`lpt_schedule=True`） | 269.81 | 234.58 | +35.23 |

### 3. 64 卡 5 阶段硬件 Trace 拆解（Max / Mean, µs）

| Trace 用例 | `T_meta` | `T_first_wave_wait` | `T_compute_main` | `T_aiv0_weights` | `T_tail_comm` | `T_final_reduce` | `T_cleanup` | `T_total` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`T96_uniform_URMA_BaseSched`** | 33.0 (20.7) | 26.1 (13.1) | **170.0 (156.6)** | **159.7 (146.6)** | 2.9 (0.2) | **31.2 (21.3)** | 0.7 (0.5) | **203.7 (199.4)** |
| `T96_uniform_URMA` (`LPT`) | 28.3 (20.0) | 20.4 (12.2) | 172.8 (161.1) | 161.7 (151.0) | 0.0 (0.0) | 37.8 (21.4) | 0.7 (0.5) | 207.6 (203.1) |
| **`T96_skew_URMA_BaseSched`** | 31.9 (23.4) | 28.2 (20.5) | **224.2 (190.2)** | **215.2 (181.5)** | 0.0 (0.0) | **77.9 (35.4)** | 0.8 (0.5) | **253.8 (249.6)** |
| `T4_uniform_URMA` | 21.6 (15.7) | 12.2 (7.1) | 119.1 (112.7) | 112.5 (106.0) | 0.0 (0.0) | 23.5 (9.5) | 0.8 (0.5) | 142.6 (138.3) |

## 精度与确定性状态

| 检查项 | 结果 |
|---|---|
| 64 卡双缓冲 Sentinel 比特级确定性 | `det_neq_4runs = 0`, `nan = 0`, `inf = 0`, `BaseSched vs LPT bitwise neq = 0`, `URMA vs MTE bitwise neq = 0` |
| Rank-0 前 16 Token vs 64 卡精确 FP32 | 默认 RMSNorm：`cos = 0.999996`, `rel_l2 = 2.83e-3`；GLM `soft_clamp`：`cos = 0.999996`；SGLang + Masked `-1`：`cos = 1.0`, `masked_cos = 1.0` |
