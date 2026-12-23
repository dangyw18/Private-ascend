# GLM Mega-MoE (TileLang Stage 4, EP64 E2 + B3 Default)

当前目录为面向 GLM-5 EP64 Decode / Prefill 场景的 TileLang Stage 4 Mega-MoE 融合算子交付版本（单 Kernel Launch 融合 Metadata、Dispatch、Routed/Shared 4-GEMM、SwiGLU+MXFP8 Quant、Combine 与 RMSNorm）。

当前版本已合入最新两项核心通信与调度优化，并全部支持**编译期按需开关**：
- **E2 选择性 Dispatch URMA Write**（`dispatch_urma=True, dispatch_urma_experts=2`）
- **B3 运行期自适应头部协同 Dispatch + Scalar `kDispatched` 发布**（`opt_b3_head_coop=True`，**默认开启**，按 `T` 自动门控 `16:48` 协同窗口）

> 实测数据说明：下文性能表基于 8 机 64 卡 EP64（`32 AIC / 64 AIV`，`E=576, K=8, SH=1, H=7168, I=3072, RMSNorm=True, uniform, warmups=5, tests=16`）完整 10-Shape 实测结果更新；同集群实测中容器内 `AscendC` 基线当前仍为 MTE 路径（URMA 路径待补测），表中同步标注。

---

## 一、目录结构

| 文件 | 说明 |
| :--- | :--- |
| `tilelang_mega_moe_stage4.py` | Stage 4 手排流水主算子、对称 Workspace 布局 (`Stage4WorkspaceLayout`)、权重转换 (`transform_weights_stage4`) 与 URMA 通道管理 (`UrmaChannelManager`) |
| `test_mega_moe_stage4.py` | 通用单机/多机精度验证与性能基准脚本（支持 EP8/EP16/EP32/EP64、任意 Shape 列表、确定性/FP32/B0/AscendC 对拍与 32-AIC Roofline `MFU%/BWU%`） |
| `run_test.sh` | 通用启动脚本（自动探测 CANN 与 `bisheng` C++20 头文件兼容、隔离本地缓存，支持 `--check` / `--precompile` / 单机 / 多机一键启动） |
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

### 2. B3 运行期自适应头部协同 Dispatch + Scalar `kDispatched`（`opt_b3_head_coop=True`，默认开启）
在 E2 基础上针对头部首波与全阶段块完成发布新增两项零精度损失优化（全 10 组 Shape 与原版及 AscendC 均保持 **100% bit-exact：`det=0, nan=0, neq=0`**）：
1. **全阶段 Scalar `kDispatched` 发布（`TL_S4_OPT_SCALAR_DISP_PUB=1`，全 Shape 常开）**：
   - 原版每个 M-block 完成 dispatch 后，通过 `asc_sync_pipe(PIPE_MTE3)` + `PIPE_MTE3` DMA `atomic_add` 发布完成计数，会阻塞后续 `AIV1` 的 `MTE3` 流水（v4 流水统计 `aiv1_disp_publish_blk` 约占 `7 us`）。
   - 优化后改为轻量 `notify/wait<PIPE_MTE3, PIPE_S>(kCommDone)` + `DSB_DDR` + 标量 `asc_atomic_add`，对全部 `E0..E8` 与全部 `T` 生效，无负面开销。
2. **运行期自适应 `16:48` 首波借核协同（`TL_S4_OPT_COOP_DISP_AIV0=16`）**：
   - 在 `build_metadata_vf` 中，只有 `AIV0 Core 0..8` 负责接收 64 卡 `expert_recv_count` 并计算前缀和，原版 `Core 9..31` 在发完自己的 `count + fast_src_metadata` 后处于空等状态。
   - 当激活 `16:48` 协同时，将 32 个 `AIV0` 在首波（`Blk 0 (E0)` & `Blk 1 (E1)`）一分为二：
     - **`AIV0 Core 16..31`（16 核）**：提前退出 `build_metadata_vf`，用单次 512B `copy_gm_to_ub` DMA 载入 `urma_peer_mask`，与 32 个 `AIV1` 组成 **48 核协同池（`row_stride = 48`）** 共同消化 `E0/E1` 的 E2 本地解包重排与机内 MTE Pull（URMA 与 MTE 两条路径统一按 `7680 B` 双缓冲 UB 排布，彻底零重叠），并在行循环间隙触发 `try_notify_meta()` 尽早唤醒 `AIC Core 16..31`。
     - **`AIV0 Core 0..15`（16 核）**：继续专责收 `count` + 算前缀和，9 个专家就绪后第一时间唤醒 `AIC Core 0..15` 并立即开始 FP4→FP8 反量化预填 `L1B[0..2]`，杜绝全核借出导致的 `L1B` 权重断粮。
   - **运行期按 `T` 自动门控（单次编译、动态适配、零死锁风险）**：
     - 同一份编译好的 `cap=96/128` 算子在运行期根据每卡 `num_tokens`（本地三角色 `AIC / AIV0 / AIV1` 严格一致，支持各 rank 异构 `T`）自动判断预期单专家 token 数 $\bar{m} = T \cdot K / E_{\text{local}}$ 是否落在 **2 波甜点窗口 $(32, 96]$** 内：
       - **自动下界** `min_tokens = 32 * E_local / K + 1`（GLM EP64 下为 **`T >= 37`**）：当 $T \le 36$（如 `T=4..32`，$\bar{m} \le 28 \le 32$）时，32 个 `AIV1` 仅需 1 波即可处理完所有行，借出的 16 个 `AIV0`（`disp_id=32..47`）实际分到 0 行却要付空轮询与 DMA 开销，因此自动旁路回 `32:32 + Scalar kDispatched`。
       - **甜点区间** `37 <= T <= 108`（如 **`T = 48, 64, 96`**，$\bar{m} \in [43, 85]$）：48 核协同将首波 dispatch 波数从 2~3 波压缩至 1~2 波，实测稳定获得 **`-1.15 ~ -5.02 us`** 收益（`T=96` 达 `204.44 us` max / `200.79 us` mean，`MAD%` 提升 `+2.3%`）。
       - **自动上界** `max_tokens = 2 * (32 + coop) * E_local / K`（GLM EP64 下为 **`T <= 108`**）：当 $T \ge 128$（$\bar{m} \ge 114 > 96$）时，算子已进入强 Compute-Bound（`Shared L1` 已大幅掩盖首波 dispatch），而每个借出 `AIV0` 需连续处理 `3+3=6` 行反而延后 `AIC Core 24..31` 的 `L1B` 权重喂数，因此自动旁路回 `32:32 + Scalar kDispatched`。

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
    opt_b3_head_coop=True,         # ★ B3 一键开关（默认 True）：Scalar kDispatched (全 T) + 自适应 16:48 首波协同
                                   #   设为 False 即可在编译期完全关闭 B3，退回纯净 32:32 E2 基线 (B0)
    opt_scalar_disp_pub=None,      # 可选细粒度覆盖 (None=跟随 opt_b3_head_coop; True/False 显式覆盖)
    opt_coop_disp_aiv0=None,       # 可选细粒度覆盖 (None=跟随 opt_b3_head_coop -> 16/0; 可设 0/16/32)
    opt_coop_disp_blks=0,          # AIV0 协同的首波 block 数 (0=全部首波块 Blk0..1; 1=仅协同 Blk0)
    opt_coop_disp_min_tokens=-1,   # 16:48 协同运行期下界 (-1=自动 32*E_local/K+1 即 37; 0=无下界; >0=显式值)
    opt_coop_disp_max_tokens=-1,   # 16:48 协同运行期上界 (-1=自动 2*48*E_local/K 即 108; 0=无上界; >0=显式值)
    opt_meta=True,                 # V4 Metadata UB 命中表 + 2-Warp 前缀和
    opt_disp=True,                 # V4 首波 Dispatch 延后写路由 + 续拉
    opt_aiv0_prereduce=True,       # V4 RMSNorm 等 Shared L2 期间 AIV0 预归约
    enable_inst_prof=False,        # True: 编译期开启 v4 指令级 get_sys_cnt() 流水打点
)
```

#### B3 编译期开关组合速查

| 目标模式 | `build_mega_moe_stage4` 参数 | 等效 C++ 编译宏 |
| :--- | :--- | :--- |
| **E2 + 自适应 B3（默认推荐）** | `opt_b3_head_coop=True`（默认） | `SCALAR_DISP_PUB=1`, `COOP_DISP_AIV0=16`, `MIN/MAX=-1`（自动 `[37..108]`） |
| **无条件强制全 T B3** | `opt_b3_head_coop=True, opt_coop_disp_min_tokens=0, opt_coop_disp_max_tokens=0` | `SCALAR_DISP_PUB=1`, `COOP_DISP_AIV0=16`, `MIN=0`, `MAX=0` |
| **关闭 B3（纯净 E2 B0 基线）** | `opt_b3_head_coop=False` | `SCALAR_DISP_PUB=0`, `COOP_DISP_AIV0=0` |
| **仅开 Scalar `kDispatched`（B1）** | `opt_b3_head_coop=False, opt_scalar_disp_pub=True` | `SCALAR_DISP_PUB=1`, `COOP_DISP_AIV0=0` |
| **仅协同 `Blk 0`（B3b）** | `opt_b3_head_coop=True, opt_coop_disp_blks=1` | `SCALAR_DISP_PUB=1`, `COOP_DISP_AIV0=16`, `COOP_DISP_BLKS=1` |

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

## 四、通用测试与验证方法

目录内已内置完全自包含、不绑定具体集群/IP 的通用测试脚本 `test_mega_moe_stage4.py` 与启动封装 `run_test.sh`，同时支持**单机 8 卡（EP8）**与**多机多卡（如 8 机 64 卡 EP64）**验证。

### 1. 环境自检（CPU-only，不占 NPU）

在目标容器内进入 `mega_moe/glm-mega-moe` 目录后先执行自检（若 `tilelang` 或 `deep_gemm` 不在系统默认路径，可通过 `TILELANG_PATH` / `DEEP_GEMM_PATH` 指定）：

```bash
bash run_test.sh --check
```

确认 `torch` / `torch_npu` / `deep_gemm` / `tilelang`、`bisheng C++20` 与 `URMA helper` 均显示 `[OK]`。

### 2. 单机 8 卡（EP8）快速功能与精度验证

默认 `NNODES=1, LOCAL_WORLD_SIZE=8, MASTER_ADDR=127.0.0.1, SHAPES=96`，自动关闭跨机 URMA、自动设置 `E=72 (E_local=9)`，执行确定性校验（`det=0, nan=0`）、FP32 参考对齐（`cos >= 0.999`）与性能测试：

```bash
# 默认 RMSNorm Decode 验证（T=96）
bash run_test.sh

# 仅精度验证（跳过耗时 benchmark）并检查 B3 vs B0 逐 bit 一致
EXTRA_ARGS="--skip-bench --check-b0-parity" bash run_test.sh

# 多 Shape 覆盖验证 + 与容器内 deep_gemm AscendC 对比
SHAPES="4,16,48,96" EXTRA_ARGS="--compare-ascendc" bash run_test.sh

# SGLang + GLM 模式（soft_clamp=True, post_scale=2.5, has_rms_norm=False）
MODE=sglang bash run_test.sh
```

### 3. 多机多卡（如 8 机 64 卡 EP64）性能与精度测试

多机下（`NNODES >= 2`）脚本自动开启 `combine_urma=True` 与 `dispatch_urma=True (E<2)`，默认 `E = 9 * NNODES * LOCAL_WORLD_SIZE`（EP64 即 `E=576`）。

**(1) 可选：各节点先 CPU 离线预编译（不占 NPU，缩短多机联跑等待）**

```bash
NNODES=8 SHAPES="4,8,12,16,24,32,48,64,96,128" bash run_test.sh --precompile
```

**(2) 在全部节点同时启动（仅 `NODE_RANK=0..N-1` 不同，`<NODE0_IP>` 替换为 Node 0 可达 IP）**

```bash
# 单 Shape (T=96) 快速验证
NNODES=8 NODE_RANK=<0..7> MASTER_ADDR=<NODE0_IP> bash run_test.sh

# 完整 10-Shape 性能矩阵（含 32-AIC MFU% / BWU%）
NNODES=8 NODE_RANK=<0..7> MASTER_ADDR=<NODE0_IP> \
  SHAPES="4,8,12,16,24,32,48,64,96,128" WARMUPS=5 TESTS=16 bash run_test.sh

# 同时校验 B3 vs B0 逐 bit 一致性与 AscendC 对比
NNODES=8 NODE_RANK=<0..7> MASTER_ADDR=<NODE0_IP> \
  SHAPES="96" EXTRA_ARGS="--check-b0-parity --compare-ascendc" bash run_test.sh
```

> 若容器多网卡环境需要显式绑定通信网卡，可在命令前追加：`HCCL_SOCKET_IFNAME=<网卡名> GLOO_SOCKET_IFNAME=<网卡名>`。

### 4. 常用配置参数与产物说明

| 环境变量 / 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `NNODES` / `LOCAL_WORLD_SIZE` | `1` / `8` | 节点数与每节点卡数（`NNODES=1` 自动走单机非 URMA，`>=2` 自动开 E2 URMA） |
| `NODE_RANK` / `MASTER_ADDR` / `MASTER_PORT` | `0` / `127.0.0.1` / `29863` | 多机节点编号与 Node 0 通信地址（亦自动读取 `RUN_NODE_ID`） |
| `SHAPES` | `96` | 逗号分隔的运行期 `T` 列表，如 `"4,8,12,16,24,32,48,64,96,128"` |
| `MODE` | `rmsnorm` | `rmsnorm`（默认 GLM Decode 融合 RMSNorm）或 `sglang`（SGLang soft_clamp + post_scale） |
| `B3_MODE` | `auto` | `auto`（默认运行期自适应门控）、`off`（关闭 B3 退回 B0）、`force`（全 `T` 强制开启 B3） |
| `ROUTING` | `uniform` | `uniform`（均匀路由）或 `skew`（偏斜热专家路由） |
| `WARMUPS` / `TESTS` | `3` / `8` | 性能测试热身与重复次数 |
| `TILELANG_PATH` / `DEEP_GEMM_PATH` | `<系统默认>` | 可选覆盖 TileLang 或 DeepGEMM-Ascend 路径 |
| `EXTRA_ARGS` | `""` | 透传给 `test_mega_moe_stage4.py`（如 `--check-b0-parity`、`--compare-ascendc`、`--skip-bench`、`--prefill`、`--verify-fp32-all`） |

- **输出产物**（保存在 Node 0 的 `OUT_DIR`，默认 `./test_out/`）：
  - `test_summary.md`：Markdown 汇总表（Max/Mean/Min、MAD%、MFU%、BWU%、精度状态）
  - `test_results.csv` / `test_results.json`：结构化逐项数据
  - `test_node<rank>.log`：各节点完整运行日志
- **异常中断清理**（如多机运行中途退出，在各节点执行清理残留进程）：
  ```bash
  pkill -9 -f "test_mega_moe_stage4\.py|run_test\.sh|msprof" || true
  ```

---

## 五、精度与确定性保证

- **比特级确定性**：64 卡双缓冲 Sentinel 多次运行 `det=0, nan=0, inf=0`；
- **B3 零精度漂移**：开启/关闭 `opt_b3_head_coop`（B3 vs B0）在 `RMSNorm` 与 `SGLang_GLM` 双模式下均满足 **100% bit-exact（`neq=0`）**；
- **FP32 参考对齐**：`RMSNorm` 路径 `cos = 0.999996, rel_l2 = 2.83e-3`；`SGLang_GLM` 路径 `cos = 1.0`。

---

## 六、64 卡 EP64 实测性能结果

- **测试配置**：8 机 × 8 卡（EP64，`32 AIC / 64 AIV`），`E=576 (E_local=9), K=8, SH=1, H=7168, I=3072`，`has_rms_norm=True`，`routing=uniform`，`warmups=5, tests=16`。
- **Roofline 口径**（`tilelang-harness` `ascend950dt-32`）：`Peak_MXFP8 = 865 TFLOPS`，`HBM_BW = 4000 GB/s`，`Ridge = 216.25 FLOP/B`；`MFU%` 与 `BWU%` 均按 64 卡最慢卡（`Max us`）口径计算。
- **自适应最优配置说明**：下表按当前默认运行期自适应门控策略展示每个 Shape 的最优实测数据（`T ∈ [48, 64, 96]` 自动启用 `16:48` B3；`T ≤ 32` 与 `T = 128` 自动旁路 `16:48` 仅保留 `32:32` 路径）。全部 10 组 Shape 均验证 **`det=0, nan=0, neqB0=0, neqAC=0`**（100% 比特级一致）。

| T | (B, s) | Bound (AI) | 最优生效路径 | Max (us) | Mean (us) | Min (us) | R0 MAD% | MFU% | BWU% | vs E2_B0 | 同集群 AscendC (MTE*) |
|---:|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | B1×S4 | mem (12) | `E2 (32:32)` | **146.33** | 143.07 | 138.29 | 42.2% | 3.76% | 65.62% | 0.00 us | 161.28 us |
| 8 | B1×S8 / B2×S4 | mem (25) | `E2 (32:32)` | **150.11** | 146.83 | 142.28 | 41.2% | 7.33% | 63.98% | 0.00 us | 165.08 us |
| 12 | B2×S6 | mem (37) | `E2 (32:32)` | **151.09** | 148.20 | 144.10 | 42.8% | 10.92% | 63.58% | 0.00 us | 166.68 us |
| 16 | B2×S8 / B4×S4 | mem (50) | `E2 (32:32)` | **152.56** | 148.81 | 144.21 | 41.8% | 14.42% | 62.98% | 0.00 us | 167.60 us |
| 24 | B4×S6 | mem (74) | `E2 (32:32)` | **154.89** | 151.60 | 147.42 | 49.8% | 21.30% | 62.06% | 0.00 us | 171.23 us |
| 32 | B4×S8 / B8×S4 | mem (99) | `E2 (32:32)` | **158.05** | 155.14 | 150.39 | 51.5% | 27.83% | 60.85% | 0.00 us | 175.91 us |
| 48 | B8×S6 | mem (148) | `E2 + B3 (16:48)` | **163.76** | 160.52 | 155.61 | 61.8% | 40.29% | 58.78% | **-1.15 us** | 197.63 us |
| 64 | B8×S8 / B16×S4 | mem (197) | `E2 + B3 (16:48)` | **173.69** | 170.36 | 165.92 | 68.4% | 50.65% | 55.47% | **-2.88 us** | 225.54 us |
| 96 | B16×S6 | com (296) | `E2 + B3 (16:48)` | **204.44** | 200.79 | 195.40 | 74.5% | 64.55% | 47.21% | **-5.02 us** | 291.94 us |
| 128 | B16×S8 | com (394) | `E2 (32:32)` | **255.91** | 252.70 | 248.06 | 73.5% | 68.76% | 37.78% | 0.00 us | 353.50 us |

> \* 注：
> 1. 上表最后一列同集群实测 `AscendC` 基线当前实际走的是 MTE Combine 路径（URMA 路径待后续环境配置就绪后补测）；作为参考，历史 B09 集群 `AscendC URMA` 在 `T=96` 实测为 `220.83 us max / 212.07 us mean`，当前 `E2 + B3`（`204.44 us max / 200.79 us mean`）领先约 **`16.4 us`（max）**。
> 2. 上表中 `T ≤ 32` 与 `T = 128` 展示的是已实测的 `E2_B0 (32:32)` 实测值；运行期自适应门控代码在 `T ≤ 36` 与 `T > 108` 下额外保留了 `Scalar kDispatched`（B1），预期与 `E2_B0` 持平或进一步小幅优于 `E2_B0`（如 `T=8` 实测 `B3` 已降至 `149.14 us`）。
