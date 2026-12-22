# GLM Mega-MoE (TileLang Stage 4, EP64 E2 + B3 Default)

当前目录为面向 GLM-5 EP64 Decode / Prefill 场景的 TileLang Stage 4 Mega-MoE 融合算子交付版本（单 Kernel Launch 融合 Metadata、Dispatch、Routed/Shared 4-GEMM、SwiGLU+MXFP8 Quant、Combine 与 RMSNorm）。

当前版本已合入最新两项核心通信与调度优化，并全部支持**编译期按需开关**：
- **E2 选择性 Dispatch URMA Write**（`dispatch_urma=True, dispatch_urma_experts=2`）
- **B3 头部协同 Dispatch + Scalar `kDispatched` 发布**（`opt_b3_head_coop=True`，**默认开启**）

> 注：最新 E2 + B3 全套 10-Shape × 3-Group 实测性能矩阵仍在采集中，本文档暂保留历史参考数据占位，待最新实测数据就绪后再统一更新。

---

## 一、目录结构

| 文件 | 说明 |
| :--- | :--- |
| `tilelang_mega_moe_stage4.py` | Stage 4 手排流水主算子、对称 Workspace 布局 (`Stage4WorkspaceLayout`)、权重转换 (`transform_weights_stage4`) 与 URMA 通道管理 (`UrmaChannelManager`) |
| `standalone_ops/mega_moe_stage4_comm.hpp` | 设备端 AIC / AIV0 / AIV1 通信、反量化、调度与归约核心实现（含 E2 Dispatch URMA、B3 16:48 首波协同与 Scalar `kDispatched`、V4 Metadata/Dispatch/PreReduce 优化、2-lane URMA Combine + 双缓冲 Sentinel） |
| `standalone_ops/mega_moe_stage4_prof.hpp` | 可选编译期指令级 `get_sys_cnt()` 流水采集头（`enable_inst_prof=False` 时零开销完全裁剪） |
| `standalone_ops/tl_urma_channels.cpp` | 零 PyTorch 依赖的独立 C++17 HCOMM UBC_CTP (URMA) 通道初始化动态库源码（首次调用自动编译并缓存） |

---

## 二、最新核心优化说明

### 1. E2 选择性 Dispatch URMA Write（`dispatch_urma=True, dispatch_urma_experts=2`）
- **背景瓶颈**：在 EP64 8 机 64 卡 Decode 场景下，原版所有 9 个本地专家（`E0..E8`）都需先等 `build_metadata_vf` 完成，再由 `AIV1` 发起跨机 UBMEM MTE Pull，导致首波 `Routed L1` 存在显著的跨机拉取等待（`aic_wait_input`）。但如果对全部 9 个专家都发 URMA Write，后段大量 WQE 会与 `Combine URMA Push` 争抢网卡队列和带宽。
- **优化设计（E2）**：
  - 在 `aiv1_init` 结束后（`t ≈ 2 us`），**不等 metadata 交互完成**，`AIV1` 直接扫描本卡 `topk_idx`，仅挑选目标为远端节点前 2 个本地专家（`local_expert_idx < 2`，即首波 `E0, E1`）的 token；
  - 将每条 token 的 FP8 激活（`7168 B`）与 UE8M0 Scale Factor（`224 B`）打包为 512B 对齐行（`7680 B`），通过 HCOMM UBC_CTP URMA Write 提前异步推送至目标卡 3-bank 轮转的 `dispatch_urma_recv[disp_bank]`；
  - 接收端 `E0/E1` 元数据前缀就绪后，只需检查本地 512B chunk sentinel 并做片内解包重排写入 `r_l1_x / r_l1_sf`，无需跨机 MTE Pull；其余 `E2..E8` 仍保持 UBMEM MTE Pull，与前段计算完全掩盖，避免后段 URMA 队列拥塞。

### 2. B3 头部协同 Dispatch + Scalar `kDispatched`（`opt_b3_head_coop=True`，默认开启）
在 E2 基础上针对头部首波与全阶段块完成发布新增两项零精度损失优化（比特级与原版 `det=0, nan=0, neq=0` 完全一致）：
1. **全阶段 Scalar `kDispatched` 发布（`TL_S4_OPT_SCALAR_DISP_PUB=1`）**：
   - 原版每个 M-block 完成 dispatch 后，通过 `asc_sync_pipe(PIPE_MTE3)` + `PIPE_MTE3` DMA `atomic_add` 发布完成计数，会阻塞后续 `AIV1` 的 `MTE3` 流水（v4 流水统计 `aiv1_disp_publish_blk` 约占 `7 us`）。
   - 优化后改为轻量 `notify/wait<PIPE_MTE3, PIPE_S>(kCommDone)` + `DSB_DDR` + 标量 `asc_atomic_add`，对全部 `E0..E8` 生效，显著降低 `AIV1` 同步气泡并提前 `Routed L2` / `Combine` 推进。
2. **`16:48` 首波动态借核协同（`TL_S4_OPT_COOP_DISP_AIV0=16`）**：
   - 在 `build_metadata_vf` 中，只有 `AIV0 Core 0..8` 负责接收 64 卡 `expert_recv_count` 并计算前缀和，原版 `Core 9..31` 在发完自己的 `count + fast_src_metadata` 后处于空等状态。
   - B3 将 32 个 `AIV0` 在首波（`Blk 0 (E0)` & `Blk 1 (E1)`）一分为二：
     - **`AIV0 Core 16..31`（16 核）**：发完本地 `count + fast_src_metadata` 后通过 `skip_final_wait` 提前退出 `build_metadata_vf`，用单次 512B `copy_gm_to_ub` DMA 载入 `urma_peer_mask`，与 32 个 `AIV1` 组成 **48 核协同池（`row_stride = 48`）** 共同消化 `E0/E1` 的 E2 本地解包重排与机内 MTE Pull（URMA 与 MTE 两条路径统一按 `7680 B` 双缓冲 UB 排布，彻底零重叠），并在行循环间隙顺手触发 `try_notify_meta()` 尽早唤醒 `AIC Core 16..31`。
     - **`AIV0 Core 0..15`（16 核）**：继续专责收 `count` + 算前缀和，9 个专家就绪后第一时间唤醒 `AIC Core 0..15` 并立即开始 FP4→FP8 反量化预填 `L1B[0..2]`，杜绝全核借出（`0:64`）导致的 `L1B` 权重断粮。
   - 首波 `Blk 0..1` 完成后，`AIV0 Core 16..31` 自动回归 FP4→FP8 反量化，`AIV1` 回归 `row_stride = 32` 继续 `E2..E8` Pull + Epilogue + Combine，全过程零额外全局栅栏。

### 3. 基础 V4 优化（默认保持开启）
- **`opt_meta=True`（`TL_S4_OPT_META`）**：`build_metadata_vf` 使用纯 UB 紧凑命中表 `ub_hit_pack` 消除 GM 往返；将 `token_dst_metadata` 写分摊到 `core 9..31`；`recv_count` 前缀和升级为 2-Warp（64 线程）并发。
- **`opt_disp=True`（`TL_S4_OPT_DISP`）**：延迟每行 `store_route` 标量写到块尾与 DMA 重叠；首波 Block 0 完成后直通续拉 Block 1 并收紧 `backoff(16)`。
- **`opt_aiv0_prereduce=True`（`TL_S4_OPT_AIV0_PREREDUCE`）**：RMSNorm 模式下采用非对称静态映射，等待 `Shared L2` 期间由 `AIV0` 提前将已到齐 token 的 8 路 Routed Combine 结果预归约到 UB。

---

## 三、核心 Python 接口与编译选项说明

### 1. 编译入口：`build_mega_moe_stage4(...)`

```python
from tilelang_mega_moe_stage4 import (
    Stage4WorkspaceLayout,
    UrmaChannelManager,
    build_mega_moe_stage4,
    ensure_urma_lib,
    transform_weights_stage4,
)

kern, layout = build_mega_moe_stage4(
    num_ranks=64,                  # EP 并行度 (EP8 / EP16 / EP32 / EP64)
    num_experts=576,               # 全局路由专家总数 (E_local = num_experts // num_ranks)
    num_shared_experts=1,          # 共享专家数 (SH=1)
    num_max_tokens_per_rank=96,    # 编译期 workspace 容量 cap (运行期支持任意 T <= cap)
    num_topk=8,                    # 每 token 激活专家数 K
    hidden=7168,                   # 隐藏层维度 H
    intermediate_hidden=3072,      # 单专家中间维度 I (Gate+Up 为 2*I)
    has_rms_norm=True,             # True: 融合 RMSNorm (默认 GLM Decode); False: 关闭 RMSNorm
    low_latency=True,              # True: Decode 低延迟路径; False: Prefill 路径
    soft_clamp=False,              # True: 启用平滑 L*tanh(x/L) clamp (SGLang GLM)
    shared_routed_post_scale=None, # 浮点值(如 2.5)启用 SGLang post_scale 语义 (需 has_rms_norm=False)
    combine_urma=True,             # 开启 2-lane HCOMM UBC_CTP (URMA) Combine Push
    use_sentinel_combine=True,     # 开启双缓冲 0xFF Sentinel 协议 (combine_urma=True 时必开)
    dispatch_urma=True,            # 开启 E2 选择性 Dispatch URMA Write
    dispatch_urma_experts=2,       # 提前 URMA Write 的本地专家数 (推荐 2，即 E<2; 0=全部专家)
    # --- 编译期优化开关 ---
    opt_b3_head_coop=True,         # ★ B3 一键开关（默认 True）：同时开启 Scalar kDispatched + 16:48 首波协同
                                   #   设为 False 即可在编译期完全关闭 B3，退回纯净 32:32 E2 基线 (B0)
    opt_scalar_disp_pub=None,      # 可选细粒度覆盖 (None=跟随 opt_b3_head_coop; True/False 显式覆盖)
    opt_coop_disp_aiv0=None,       # 可选细粒度覆盖 (None=跟随 opt_b3_head_coop -> 16/0; 可设 0/16/32)
    opt_coop_disp_blks=0,          # AIV0 协同的首波 block 数 (0=全部首波块 Blk0..1; 1=仅协同 Blk0)
    opt_meta=True,                 # V4 Metadata UB 命中表 + 2-Warp 前缀和
    opt_disp=True,                 # V4 首波 Dispatch 延后写路由 + 续拉
    opt_aiv0_prereduce=True,       # V4 RMSNorm 等 Shared L2 期间 AIV0 预归约
    enable_inst_prof=False,        # True: 编译期开启 v4 指令级 get_sys_cnt() 流水打点
)
```

#### B3 编译期开关组合速查

| 目标模式 | `build_mega_moe_stage4` 参数 | 等效 C++ 编译宏 |
| :--- | :--- | :--- |
| **E2 + B3（默认推荐）** | `opt_b3_head_coop=True`（默认） | `TL_S4_OPT_SCALAR_DISP_PUB=1`, `TL_S4_OPT_COOP_DISP_AIV0=16`, `TL_S4_OPT_COOP_DISP_BLKS=0` |
| **关闭 B3（纯净 E2 B0 基线）** | `opt_b3_head_coop=False` | `TL_S4_OPT_SCALAR_DISP_PUB=0`, `TL_S4_OPT_COOP_DISP_AIV0=0` |
| **仅开 Scalar `kDispatched`（B1）** | `opt_b3_head_coop=False, opt_scalar_disp_pub=True` | `TL_S4_OPT_SCALAR_DISP_PUB=1`, `TL_S4_OPT_COOP_DISP_AIV0=0` |
| **仅协同 `Blk 0`（B3b）** | `opt_b3_head_coop=True, opt_coop_disp_blks=1` | `TL_S4_OPT_SCALAR_DISP_PUB=1`, `TL_S4_OPT_COOP_DISP_AIV0=16`, `TL_S4_OPT_COOP_DISP_BLKS=1` |

### 2. 辅助工具与调用流程

1. **权重预处理：`transform_weights_stage4(w1_raw, w2_raw)`**
   - 将路由专家 MXFP4 权重（`[E_local, 2I, H]` / `[E_local, H, I]`）及共享专家 MXFP8 权重转为 Stage 4 所需的 NZ 分形与 SF 排布。
2. **对称 Workspace 布局：`Stage4WorkspaceLayout(...)`**
   - `layout.num_aligned_bytes`：单卡所需对称 HBM 字节数（`EP64, cap=96`: `E0 = 339.7 MB`, `E2 = 482.3 MB`）。
   - `layout.init_workspace(ws_u8, use_sentinel=True)`：初始化双缓冲 Combine Sentinel 及 3-bank Dispatch URMA Sentinel。
   - `layout.slice_views(ws_u8)`：返回 `in_x`, `in_x_sf`, `topk_idx`, `topk_weights`, `r_l1_x/sf`, `r_l2_x/sf`, `r_out`, `sh_l2_x/sf`, `sh_out` 等零拷贝张量视图。
3. **URMA 通道初始化：`UrmaChannelManager(...)`**
   - 调用 `ensure_urma_lib()` 编译/加载 `libtl_urma_channels.so`，在现有 HCCL `SymmBuffer` 上建立 2-lane HCOMM UBC_CTP 通道并暴露 `urma_mgr.device_channels_addr` 与 `urma_mgr.urma_rows`。
4. **Kernel 发射签名（`combine_urma=True`）**：
   ```python
   kern(
       ws_u8, peer_offsets,
       views["in_x"], views["in_x_sf"],
       views["r_l1_x"], views["r_l1_sf"],
       views["r_l2_x"], views["r_l2_sf"], views["r_out"],
       views["sh_l2_x"], views["sh_l2_sf"], views["sh_out"],
       w1_nz, w1_sf, w2_nz, w2_sf,
       sh1_nz, sh1_sf, sh2_nz, sh2_sf,
       rms_weight, output, cum_stats,
       T, rank_idx, activation_clamp, rms_eps,
       urma_mgr.device_channels_addr, urma_mgr.urma_rows,
   )
   ```
   > 注意：`output` 静态形状为 `(cap, H)`（BF16），当运行期 `T < cap` 时取 `output[:T]`；`has_rms_norm=False` 或 `num_shared_experts=0` 时仍需传入对应占位张量。

---

## 四、精度与确定性保证

- **比特级确定性**：64 卡双缓冲 Sentinel 多次运行 `det=0, nan=0, inf=0`；
- **B3 零精度漂移**：开启/关闭 `opt_b3_head_coop`（B3 vs B0）在 `RMSNorm` 与 `SGLang_GLM` 双模式下均满足 **100% bit-exact（`neq=0`）**；
- **FP32 参考对齐**：`RMSNorm` 路径 `cos = 0.999996, rel_l2 = 2.83e-3`；`SGLang_GLM` 路径 `cos = 1.0`。

---

## 五、性能结果

> 当前已完成 **E2 + B3** 交付代码合入与编译开关改造；最新 64 卡 10-Shape × 3-Group（`AscendC_URMA` vs `E2_B0` vs `E2_B3`，含 32-AIC `MFU% / BWU%`）完整性能数据待实测完成后回填。
