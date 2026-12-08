# TileLang Ascend Mega-MoE (`Ascend950DT_9582`, 8-Card E2E — Stage 3d Single Mega-Kernel)

High-performance TileLang implementation of `deep_gemm::fp8_fp4_mega_moe` on **8× Ascend 950DT** (`Ascend950DT_9582`, 32 AIC / 64 AIV per card, CANN 9.3.0 + HCCL UBMEM `SymmBuffer`).

## Architecture Confirmation & Directory Layout

- **Single Fused End-to-End Mega-Kernel (`tilelang_mega_moe_stage2.py` → `build_mega_moe_stage2_persistent(..., enable_single_megakernel=True)`)**: **100% 单一完全融合的 Persistent `T.MixedKernel(32)`（`1 launch / rank`）**，将 8 卡通信与全部计算融合进单次 kernel 启动中：
  - **Phase 0 + Phase 1（Pull-Based Wave Dispatch + Shared Linear1 重叠）**：`t=0` 时空闲 `AIV0` 经 HCCS UBMEM 零拷贝拉取初始 Wave（核内 `asc_transto5hd_b16` 硬件 SF 转置，双缓冲 16-row SF + 连续环 `asc_lock` X Pull，消除全卡 Dispatch 屏障与 `sf_rm` HBM 往返），与 AIC + AIV1 的 **Shared Linear1** 完全重叠。
  - **Phase 2（Routed FFN + AIV0/AIV1 双核协同异步 Combine Push）**：`l1b_sh = l1b` L1 槽位复用恢复 **`l1a:3, l1b:3, l1_sfa:4, l1_sfb:4`**（`448 KiB <= 512 KiB`，**零 `MTE1_MTE2` 硬件 flag 溢出**）+ **`ring_blks=16`**（波次与全芯片屏障减半、L2 激活复用翻倍、0% tile 不均）+ **2-Domain L2 N 切分 & N-Outer/M-Inner L2 Swizzle**；`AIV1` 使用全 84 KB UB 在 L1 间隙完成 Pull-during-L1 并以非阻塞 `drain_mte3=false` 推送 Combine，空闲 `AIV0` 协同异步推送 `16` 行/核 Combine。
  - **Phase 3（并发 Shared Linear2 + 尾波 Combine 长尾隐藏 + 2D-DMA 展开 Epilogue）**：纯 AIC 计算的 **Shared Linear2（FP8×FP8）** 后移至 Phase 3 与 64 AIV 的末波 Combine Push + Peer Barrier 真正并发执行；随后 64 AIV 复用单版本 UB（AIV0 `60 KB` / AIV1 `84 KB`）执行 **连续 `(T, K, H)` 2D-DMA + 展开 6+1 `__simd_vf__` FP32 Reduce + UB 常驻权重 RMSNorm**（`~233–302 us`）→ `gm_progress` 自复位 + 跨卡回收屏障。
- **对比模式 (`--mode stage3b`)**：保留 Stage 3b 的 3-kernel/rank 模式与单进程 `--comm-backend p2p` 兼容模式，便于消融对标。

```text
mega_moe/
├── tilelang_mega_moe_stage2.py      # 最终单一完全融合 8 卡 Mega-Kernel (1 launch/rank)
├── tl_mega_comm.hpp                 # 8 卡 UBMEM/P2P 通信 + ProgressStage 同步头文件
├── stage3_8card_smoke_and_bench.py  # 8 卡端到端精度验证与 Prefill 性能测试脚本 (H=7168, T=2048/4096/8192)
├── README.md                        # 架构流程图、数学单元级流程图与完整输入输出规格
├── report/                          # 各阶段 8 卡优化性能报告
│   ├── mega_moe_stage3b_perf_report.md
│   ├── mega_moe_stage3c_perf_report.md
│   └── mega_moe_stage3d_perf_report.md
└── standalone_ops/                  # 中间独立算子、核内通算重叠 Hook 与编译器补丁
    ├── fp8_fp4_grouped_gemm.py      # 独立 FP8×FP4 M-Grouped GEMM
    ├── tilelang_moe_ffn.py          # 独立 2-kernel Routed MoE FFN
    ├── shared_expert_ffn.py         # 独立 Shared Expert FFN (FP8×FP8)
    ├── combine_reduce_rmsnorm.py    # 独立 64-AIV Combine Reduce (+ RMSNorm)
    ├── mega_moe_sync_hooks.hpp      # Stage 2/3b/3c/3d 核内 Pull Dispatch / Coop Combine / 2D-DMA Epilogue Hook
    └── tilelang_fp8_nz_ub2l1.patch  # TileLang 8-bit NZ UB->L1B 补丁
```

---

## 流程图 1：Mega-MoE 宏观计算模块图

```mermaid
flowchart LR
    classDef io fill:#FFFFFF,stroke:#555555,color:#1F1F1F,stroke-width:1.5px
    classDef comm fill:#F9C0C0,stroke:#C43B3B,color:#1F1F1F,stroke-width:1.5px
    classDef comp fill:#FFE4B5,stroke:#C98A00,color:#1F1F1F,stroke-width:1.5px
    classDef vec fill:#C9D8FB,stroke:#3B62C4,color:#1F1F1F,stroke-width:1.5px

    X(["Input per Rank\nx_fp8 (T, H) FP8\nx_sf (H/64, T) INT16\ntopk_idx, topk_w (T, K)"]):::io

    subgraph DISP["Phase 0: 8-Card All-to-All Dispatch"]
        D["Dispatch Push + SF Transpose\n(64 AIV, HCCS/UB_MEM P2P)\nOut: routed_x (M_r, H) FP8\nrouted_x_sf (H/64, M_r) INT16"]:::comm
    end

    subgraph COMPUTE["Phase 1 + Phase 2: Single Persistent MixedKernel (32 AIC + 64 AIV)"]
        subgraph SHARED["Shared Expert Branch (FP8 x FP8)"]
            SH["SharedGEMM1 -> Clamp+SwiGLU -> MXFP8 Quant\n-> SharedGEMM2\nOut: shared_out (T, H) BF16"]:::comp
        end
        subgraph ROUTED["Routed Expert Branch (FP8 x Packed FP4, Ring Buffer)"]
            RT["FP4->FP8 NZ Dequant -> GroupedGEMM1\n-> Clamp+SwiGLU*topk_w -> MXFP8 Quant (RingBuf)\n-> GroupedGEMM2\nOut: routed_out (M_r, H) BF16"]:::comp
        end
    end

    subgraph COMB["Phase 3: 8-Card All-to-All Combine + Epilogue"]
        C1["Combine Push + Peer Barrier\n(64 AIV, HCCS/UB_MEM P2P)\nOut: combine_in (K, T, H) BF16"]:::comm
        C2["Combine Reduce (FP32) + Optional RMSNorm\n(64 AIV Vector Compute)\nOut: final_out (T, H) BF16"]:::vec
        C1 --> C2
    end

    OUT(["Final Output per Rank\nfinal_out (T, H) BF16"]):::io

    X --> D
    X --> SH
    D --> RT
    RT --> C1
    SH --> C2
    C2 --> OUT
```

---

## 流程图 2：完整数学单元级算子调用流程图（区分 AIC / AIV 计算 / AIV 通信）

**图例（颜色区分）**：
- **浅黄色（AIC Cube 计算）**：矩阵乘 `GEMM` / `GroupedGEMM`（32 AIC）
- **浅蓝色（AIV Vector 计算）**：`FP4→FP8 Dequant`、`Clamp + SwiGLU`、`Mul(topk_w)`、`MXFP8 Quant`、`Reduce Sum`、`RMSNorm`（64 AIV）
- **浅红色（AIV 通信与同步）**：8 卡 `Dispatch Push`、`SF Transpose`、`AIV/Peer Barrier`、`Combine Push`、`ProgressStage` 发布/等待（64 AIV）
- **白色（输入/权重/输出张量）**：HBM 输入、权重与最终输出（图中符号对应 `T=2048/4096, H=5120, I=2304, SI=2304, E_l=48, K=6, M_r=12288/24576, R=8192`）

```mermaid
flowchart LR
    classDef tensor fill:#FFFFFF,stroke:#555555,color:#1F1F1F,stroke-width:1.2px
    classDef aic fill:#FFE4B5,stroke:#C98A00,color:#1F1F1F,stroke-width:1.5px
    classDef aivComp fill:#C9D8FB,stroke:#3B62C4,color:#1F1F1F,stroke-width:1.5px
    classDef aivComm fill:#F9C0C0,stroke:#C43B3B,color:#1F1F1F,stroke-width:1.5px

    %% Global Inputs per Rank
    IN_X(["x_fp8\n(T, H) FP8\nx_sf (H/64, T) INT16"]):::tensor
    IN_ROUTE(["push_dst_rank/row\n(T, K) INT32"]):::tensor

    %% Phase 0: 8-Card Dispatch
    subgraph P0["Phase 0: 8-Card Dispatch (AIV Comm, HCCL UBMEM)"]
        D_PUSH["24-Stage asc_lock Dispatch Push\nZero-Copy SymmBuffer rx (M_r, H) FP8\nrsf_rm (M_r, H/64) INT16"]:::aivComm
        D_SYNC["AIV Barrier + 8-Card Peer Signal/Wait\nslot_offset=0, peer_flags (64,) INT32"]:::aivComm
        D_STAGE["Hardware asc_transto5hd_b16 SF Transpose\nrouted_x (Zero-Copy) + routed_x_sf (H/64, M_r) INT16"]:::aivComm
        D_PUB["Publish kDispatched(0) for Wave Slots\nprogress (M_blk*4*32,) INT32"]:::aivComm
        D_PUSH --> D_SYNC --> D_STAGE --> D_PUB
    end

    %% Phase 1: Shared Expert FFN
    subgraph P1["Phase 1: Shared Expert FFN (Inside Persistent MixedKernel)"]
        W_SH1[("sh_w1 (2*SI, H) FP8\nsh_w1_sf (H/64, 2*SI) INT16")]:::tensor
        SH_G1["Shared GEMM1 (FP8xFP8)\nL0C -> UB gate, up\n(128, 128)x2 BF16"]:::aic
        SH_ACT["Clamp + SwiGLU\n(128, 128) FP32"]:::aivComp
        SH_Q["1x32 MXFP8 Quant\nshared_l2_x (T, SI) FP8\nshared_l2_sf (SI/64, T) INT16"]:::aivComp
        W_SH2[("sh_w2 (H, SI) FP8\nsh_w2_sf (SI/64, H) INT16")]:::tensor
        SH_G2["Shared GEMM2 (FP8xFP8)\nshared_out (T, H) BF16"]:::aic

        W_SH1 --> SH_G1
        SH_G1 --> SH_ACT --> SH_Q --> SH_G2
        W_SH2 --> SH_G2
    end

    %% Phase 2: Routed Expert FFN
    subgraph P2["Phase 2: Routed Expert FFN (Inside Persistent MixedKernel, Ring Buffer Waves)"]
        W_R1[("w1_nz (E_l, I/128, H/256, 32768) INT8\nw1_sf (E_l, H/64, 2*I) INT16")]:::tensor
        R_DQ1["AIV0 FP4->FP8 NZ Dequant\n+ ub2l1 -> l1b (256, 256) FP8"]:::aivComp
        R_G1["Grouped GEMM1 (FP8xFP8)\nWait kDispatched(0)\nL0C -> UB gate, up (128, 128)x2 BF16"]:::aic
        R_ACT["Clamp + SwiGLU\n(128, 128) FP32"]:::aivComp
        IN_TW(["routed_topk_w\n(M_r,) FP32"]):::tensor
        R_MUL["Mul (topk_w)\n(128, 128) FP32"]:::aivComp
        R_Q["1x32 MXFP8 Quant -> RingBuf\nring_l2_x (R, I) FP8\nring_l2_sf (I/64, R) INT16\nPublish kLinear1Ready(1)"]:::aivComp
        W_R2[("w2_nz (E_l, H/256, I/256, 32768) INT8\nw2_sf (E_l, I/64, H) INT16")]:::tensor
        R_DQ2["AIV0 FP4->FP8 NZ Dequant\n+ ub2l1 -> l1b (256, 256) FP8"]:::aivComp
        R_G2["Grouped GEMM2 (FP8xFP8, 2-Domain L2)\nWait Wave kLinear1Ready(1)\nrouted_out (M_r, H) BF16\nPublish Wave kLinear2Ready(2)"]:::aic
        R_OVL["In-Kernel AIV1 Wave Combine Push\n(8-Stage asc_lock UBMEM, parallel w/ R_G2)\nPushes Wave w-1 BF16 -> peer combine_in"]:::aivComm

        W_R1 --> R_DQ1 --> R_G1
        R_G1 --> R_ACT --> R_MUL
        IN_TW --> R_MUL
        R_MUL --> R_Q --> R_G2
        R_Q --> R_OVL
        W_R2 --> R_DQ2 --> R_G2
    end

    %% Phase 3: 8-Card Combine + Reduce + RMSNorm
    subgraph P3["Phase 3: 8-Card Combine Tail & Epilogue (AIV Comm + AIV Compute)"]
        C_PUSH["16-Stage asc_lock Tail Combine Push\nZero-Copy SymmBuffer combine_in (K, T, H) BF16"]:::aivComm
        C_SYNC["AIV Barrier + 8-Card Peer Signal/Wait\n(Zero Local Copy, Direct SymmBuffer Read)"]:::aivComm
        C_RED["Combine Reduce (Sum K+1)\nFP32 Accum in UB\n(T, H) FP32"]:::aivComp
        W_RMS[("rms_w\n(H,) BF16")]:::tensor
        C_RMS["Resident-Weight UB RMSNorm + Cast\nfinal_out (T, H) BF16"]:::aivComp

        C_PUSH --> C_SYNC --> C_RED --> C_RMS
        W_RMS --> C_RMS
    end

    OUT_FINAL(["final_out\n(T, H) BF16"]):::tensor

    %% Cross-phase edges
    IN_X --> D_PUSH
    IN_ROUTE --> D_PUSH
    IN_X --> SH_G1
    D_PUB --> R_G1
    D_STAGE --> R_G1
    R_G2 --> C_PUSH
    SH_G2 --> C_RED
    C_RMS --> OUT_FINAL
```

---

## 完整输入输出规格（Parameter Definitions & Shapes）

### 符号约定（典型 Prefill 配置）
| 符号 | 含义 | 典型值（8 卡 Prefill） |
| :--- | :--- | :--- |
| `W` | 通信域卡数（`world_size`） | `8` |
| `T` | 单卡输入 Token 数（`num_tokens`，动态） | `2048` / `4096`（全局 `16384` / `32768`） |
| `H` | 隐藏层维度（`hidden`，256 对齐） | `5120`（或 `7168`） |
| `I` | Routed Expert 中间维度（`intermediate_hidden`，256 对齐） | `2304`（或 `3072`） |
| `SI` | Shared Expert 中间维度（`shared_intermediate`，256 对齐） | `2304`（或 `3072`） |
| `E_l` | 单卡本地 Routed Expert 数（`num_groups = E_total / W`） | `48`（总专家 `E_total = 384`） |
| `K` | 每个 Token 激活的 Top-K 专家数（`num_topk`） | `6` |
| `M_r` | 单卡接收到的总路由行数（按专家 256 对齐填充，`total_routed_m`） | `12288`（`T=2048`）/ `24576`（`T=4096`） |
| `M_blk` | 单卡 M-Block 总数（`num_shared_m_blocks + num_routed_m_blocks`，`block_m=256`） | `8 + 48 = 56` / `16 + 96 = 112` |
| `R` | Ring Buffer 总行数（`num_ring_blocks * block_m`，`num_ring_blocks=32`） | `8192` |
| `B` | AI Cube 核数（`num_blocks`，`total_aivs = 2 * B = 64`） | `32` |

---

### A. 8 卡端到端 Mega-MoE 逻辑输入 / 输出（每张卡 `r ∈ 0..7`）

| 参数名称 | 方向 | Shape | Dtype | 定义与排布说明 |
| :--- | :---: | :--- | :---: | :--- |
| `x` (`gm_shared_x`) | **Input** | `(T, H)` | `float8_e4m3fn` | 本卡输入激活张量（Row-Major，1×32 MXFP8 量化） |
| `x_sf` (`gm_shared_x_sf`) | **Input** | `(H // 64, T)` | `int16` | 本卡输入激活 UE8M0 缩放因子（Col-Major，每 2 个相邻 `uint8` 打包为 1 个 `int16`） |
| `x_sf_rm` | **Input** | `(T, H // 64)` | `int16` | `x_sf.T.contiguous()`，用于 Dispatch 阶段 32B 对齐行级 UB DMA 推送 |
| `topk_idx` | **Input** | `(T, K)` | `int32` | 全局路由专家 ID（范围 `[0, W * E_l)`），用于生成 `push_dst_*` 与 `pull_src_*` 路由表 |
| `topk_w` | **Input** | `(T, K)` | `float32` | Top-K 路由门控权重，在 Routed Linear1 SwiGLU 后逐行相乘 |
| `w1_nz` (`gm_w1_nz`) | **Input** | `(E_l, I // 128, H // 256, 32768)` | `int8` | Routed Linear1 Packed FP4 权重（Gate/Up 交错 + NZ 分块，`32768 = 256 * 256 / 2`） |
| `w1_sf` (`gm_w1_sf`) | **Input** | `(E_l, H // 64, 2 * I)` | `int16` | Routed Linear1 权重 UE8M0 SF（已做离线 `+6` 指数补偿与 Gate/Up 交错） |
| `w2_nz` (`gm_w2_nz`) | **Input** | `(E_l, H // 256, I // 256, 32768)` | `int8` | Routed Linear2 Packed FP4 权重（NZ 分块） |
| `w2_sf` (`gm_w2_sf`) | **Input** | `(E_l, I // 64, H)` | `int16` | Routed Linear2 权重 UE8M0 SF（已做离线 `+6` 指数补偿） |
| `sh_w1` (`gm_shared_w1`) | **Input** | `(2 * SI, H)` | `float8_e4m3fn` | Shared Expert Linear1 FP8 权重（Gate/Up 按 `block_n=256` 交错，可选） |
| `sh_w1_sf` (`gm_shared_w1_sf`) | **Input** | `(H // 64, 2 * SI)` | `int16` | Shared Expert Linear1 UE8M0 SF（可选） |
| `sh_w2` (`gm_shared_w2`) | **Input** | `(H, SI)` | `float8_e4m3fn` | Shared Expert Linear2 FP8 权重（可选） |
| `sh_w2_sf` (`gm_shared_w2_sf`) | **Input** | `(SI // 64, H)` | `int16` | Shared Expert Linear2 UE8M0 SF（可选） |
| `rms_w` (`gm_rms_w`) | **Input** | `(H,)` | `bfloat16` | 尾部融合 RMSNorm 权重（`enable_rmsnorm=True` 时生效） |
| `final_out` (`gm_final_out`) | **Output** | `(T, H)` | `bfloat16` | 本卡最终 MoE 输出：`RMSNorm(sum_{k=0..K-1} routed_k + shared_out)` |

---

### B. 8 卡通信路由表、对称 P2P 缓冲区与中间 Workspace 参数

| 参数名称 | 所属阶段 | Shape | Dtype | 定义与说明 |
| :--- | :---: | :--- | :---: | :--- |
| `gm_peer_rx_ptrs` | Phase 0 | `(W,)` | `int64` | 8 卡对称 `SymmBuffer`（HCCL UBMEM）指针表，零拷贝直指各卡 `routed_x (M_r, H) FP8` |
| `gm_peer_rsf_rm_ptrs` | Phase 0 | `(W,)` | `int64` | 8 卡对称 `SymmBuffer` 指针表，指向各卡 `rsf_rm (M_r, H // 64) INT16` |
| `gm_peer_combine_ptrs` | Phase 2 / 3 | `(W,)` | `int64` | 8 卡对称 `SymmBuffer` 指针表，零拷贝直指各卡 `combine_in (K, T, H) BF16` |
| `gm_peer_flag_ptrs` | Phase 0 / 3 | `(W,)` | `int64` | 8 卡对称 `SymmBuffer` 指针表，指向各卡 `peer_flags (64,) INT32`（`slot=0` Dispatch，`slot=16` Combine） |
| `gm_comm_ctx` | Phase 2 | `(8,)` | `int64` | 核内 AIV1 Wave Combine Push 上下文指针表（`[mode, routed_out, peer_comb, src_rank, src_tok, src_k, T<<32\|H, rows_per_wave<<32\|W]`） |
| `gm_local_src_ptrs` | Phase 0 | `(2,)` | `int64` | 本地源指针 `[&x_fp8, &x_sf_rm]` |
| `gm_local_ws_ptrs` | Phase 0 / 3 | `(5,)` | `int64` | 本地 Workspace 指针 `[&routed_x, &routed_x_sf, &routed_out, 0, &combine_in]` |
| `gm_local_aiv_flags` | Phase 0 / 3 | `(2 * B,)` | `int32` | 64-AIV 核间无锁屏障标志数组（随 `epoch` 单调递增） |
| `gm_push_dst_rank` / `gm_push_dst_row` | Phase 0 | `(T, K)` | `int32` | Dispatch Push 目标卡号与目标行号（`-1` 表示跳过） |
| `gm_pull_src_rank` / `gm_pull_src_tok` / `gm_pull_src_k` | Phase 3 | `(M_r,)` | `int32` | Combine Push 回传目标卡号、原始 Token 索引与 Top-K 槽位（padding 行为 `-1`） |
| `gm_block_group` / `gm_block_m_start` / `gm_block_actual_m` | Phase 2 | `(num_routed_m_blocks,)` | `int32` | Routed M-Block 元数据：所属本地专家 ID、起始行、有效行数（`1..256`） |
| `gm_routed_x` / `gm_routed_x_sf` | Phase 0 → 2 | `(M_r, H)` / `(H // 64, M_r)` | `FP8` / `INT16` | Dispatch 落盘后的本地路由激活与列主序 SF |
| `gm_ring_l2_x` / `gm_ring_l2_sf` | Phase 2 | `(R, I)` / `(I // 64, R)` | `FP8` / `INT16` | Routed Linear1→Linear2 复用型 Ring Buffer（`R = 32 * 256 = 8192`） |
| `gm_shared_l2_x` / `gm_shared_l2_sf` | Phase 1 | `(T, SI)` / `(SI // 64, T)` | `FP8` / `INT16` | Shared Linear1→Linear2 中间量化激活与 SF |
| `gm_shared_out` / `gm_routed_out` | Phase 1 / 2 → 3 | `(T, H)` / `(M_r, H)` | `bfloat16` | Shared Expert 与 Routed Expert Linear2 输出 |
| `gm_combine_in` | Phase 3 | `(K, T, H)` | `bfloat16` | 8 卡 Combine Push 汇聚到本地的 K 路专家输出 |
| `gm_progress` | Phase 0 → 2 | `(M_blk * 4 * B,)` | `int32` | Per-core sharded `ProgressStage` 状态表（4 个阶段 × 32 核分片，无锁 dcache-bypass 同步） |
| `my_rank` / `epoch` | Phase 0 / 3 | Scalar | `int32` | 当前卡号 `r ∈ [0, 7]` 与单调递增的通信轮次号 |

---

## 实测精度与性能总结（`8× Ascend950DT_9582`）

### 1. Stage 3d Single Mega-Kernel vs AscendC (`DeepGEMM-Ascend`) 8 卡端到端对比与 MFU（`H=7168, I=3072, SI=3072, E=384, K=6`, Shared=1, RMSNorm=1）
> **MFU 口径**：`Ascend 950DT`（32 AIC/card）单卡 Cube 峰值 `FP8 / MXFP8 = 865 TFLOPS`（8 卡 `6,920 TFLOPS`；参考 `MXFP4 = 1,730 TFLOPS/card`）；有效 Cube 运算量 `F_useful = 1.8941 / 3.7882 / 7.5763 TFLOPs/card`（对应 `T=2048 / 4096 / 8192`）。

| Prefill Shape (8-Card, `H=7168, I=3072`) | 实现版本 | Launches / Rank | 全 8 卡精度 (`dispatch` / `combine` / `shared` / `final`) | **E2E p50 / min (us)** | **E2E 吞吐 (TFLOPS/card \| 8卡)** | **Cube MFU (@FP8 865T, p50 \| min)** | 参考 MFU (@FP4 1730T) | **相对 AscendC (TL/AC)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T=2048/rank`** (`Global 16,384`) | TileLang Stage 3d-v1 (`ring=8`) | 1 | Exact / `0.00` / `0.00` / `1.24e-10` | `3,442.69` / `3,255.25` | `550.2` \| `4,401.4` | `63.60%` \| `67.27%` | `31.80%` | `1.447×` \| `1.368×` |
| **`T=2048/rank`** (`Global 16,384`) | **TileLang Stage 3d-v5 (`ring=16`, Final)** | **1** | **Exact / `0.00` / `0.00` / `1.24e-10`** | **`3,310.03` / `3,115.99`** | **`572.2` \| `4,577.8`** | **`66.15%` \| `70.27%`** | `33.08%` | **`1.391×` \| `1.310×`** |
| **`T=2048/rank`** (`Global 16,384`) | **AscendC `DeepGEMM-Ascend` (RMS=ON)** | **1** | — | **`2,379.33`** (`2,373.73` OFF) | **`796.1` \| `6,368.5`** | **`92.03%`** (`92.25%` OFF) | `46.02%` | `1.000×` |
| **`T=4096/rank`** (`Global 32,768`) | TileLang Stage 3d-v1 (`ring=8`) | 1 | Exact / `0.00` / `0.00` / `1.14e-10` | `6,562.47` / `6,462.85` | `577.2` \| `4,617.9` | `66.73%` \| `67.76%` | `33.37%` | `1.435×` \| `1.413×` |
| **`T=4096/rank`** (`Global 32,768`) | **TileLang Stage 3d-v5 (`ring=16`, Final)** | **1** | **Exact / `0.00` / `0.00` / `1.14e-10`** | **`5,877.34` / `5,567.90`** | **`644.5` \| `5,156.3`** | **`74.51%` \| `78.65%`** | `37.26%` | **`1.285×` \| `1.217×`** |
| **`T=4096/rank`** (`Global 32,768`) | TileLang 融合核纯计算 (`mode=0`, `ring=16`) | 1 | Exact | `4,933.92` / `4,911.92` | `767.8` \| `6,142.2` | **`88.76%` \| `89.16%`** | `44.38%` | `1.079×` \| `1.074×` |
| **`T=4096/rank`** (`Global 32,768`) | TileLang 独立 4-GEMM (`sk1+sk2+rk1+rk2`) | 4 | Exact | `4,865.61` / **`4,572.95`** | `778.6` \| **`828.4`** | `90.01%` \| **`95.78%`** | `47.89%` | `1.064×` \| **`1.000×`** |
| **`T=4096/rank`** (`Global 32,768`) | **AscendC `DeepGEMM-Ascend` (RMS=ON)** | **1** | — | **`4,574.12`** (`4,567.99` OFF) | **`828.2` \| `6,625.4`** | **`95.75%`** (`95.88%` OFF) | `47.87%` | `1.000×` |
| **`T=8192/rank`** (`Global 65,536`) | TileLang Stage 3d-v1 (`ring=8`) | 1 | Exact / `0.00` / `0.00` / `1.06e-10` | `12,437.41` / `12,249.62` | `609.2` \| `4,873.2` | `70.42%` \| `71.50%` | `35.21%` | `1.385×` \| `1.364×` |
| **`T=8192/rank`** (`Global 65,536`) | **TileLang Stage 3d-v5 (`ring=16`, Final)** | **1** | **Exact / `0.00` / `0.00` / `1.06e-10`** | **`11,549.95` / `11,186.66`** | **`656.0` \| `5,247.7`** | **`75.83%` \| `78.30%`** | `37.92%` | **`1.286×` \| `1.246×`** |
| **`T=8192/rank`** (`Global 65,536`) | **AscendC `DeepGEMM-Ascend` (RMS=ON)** | **1** | — | **`8,979.43`** (`8,967.46` OFF) | **`843.8` \| `6,750.0`** | **`97.55%`** (`97.68%` OFF) | `48.77%` | `1.000×` |

> **关键优化结论**（详见 [`report/mega_moe_stage3d_perf_report.md`](report/mega_moe_stage3d_perf_report.md)；历史 `H=5120` Stage 3b/3c 报告保留在 [`report/mega_moe_stage3b_perf_report.md`](report/mega_moe_stage3b_perf_report.md) 与 [`report/mega_moe_stage3c_perf_report.md`](report/mega_moe_stage3c_perf_report.md)）：
> - **端到端性能与 MFU 突破**：Stage 3d 通过 `l1b` 复用恢复 `l1a:3/l1_sf:4`（零 flag 溢出）、`ring_blks=16`（纯算 `-286.7 us`）、连续 `(T, K, H)` 2D-DMA + 展开 6+1 `__simd_vf__` Epilogue（`-402.5 us`）、AIV0/AIV1 双核协同 Combine Push（`-246~-580 us`）及 Phase 3 并发 Shared Linear2 隐藏末波 Combine 长尾（`-178~-259 us`），在 `T=4096/8192` 上将 8 卡端到端拉近至 **`1.285×` p50 / `1.217×` min AscendC**，8 卡总有效算力达 **`5,248 TFLOPS`（min `5,443 TFLOPS`）**，E2E Cube MFU 达 **`74.51%–75.83%` p50（min `78.30%–78.65%`）**。
> - **`AutoSchedule` 实证**：生成代码与单卡实测证实 `Z3 unsat` 仅影响最外层直线块，内层 4 个 GEMM K-loop 经 L1 复用后已与 AscendC 流水等价（独立 4-GEMM `4,572.95 us` = `1.000×` AscendC），无需手插 `T.ascend_set_flag` 重写 GEMM 主循环。

---

## 快速运行

```bash
source /mnt/share/l30058153/cann/cann-9.3.0/set_env.sh
export LD_LIBRARY_PATH=/opt/openEuler/gcc-toolset-14/root/usr/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=/home/dyw/tilelang:/home/dyw/DeepGEMM-Ascend:/home/dyw/Private-ascend/mega_moe:/home/dyw/Private-ascend/mega_moe/standalone_ops:$PYTHONPATH

# 1) 8 卡端到端 Stage 3d Single Mega-Kernel (1 launch/rank) 精度校验 + Prefill 性能测试（默认 H=7168, I=3072, T=2048/4096/8192）
export HCCL_NPU_SOCKET_PORT_RANGE=20000-20063
python3 /home/dyw/Private-ascend/mega_moe/stage3_8card_smoke_and_bench.py \
  --mode megakernel --hidden 7168 --intermediate 3072 --shared-intermediate 3072 \
  --ring-blks 16 --shapes 2048 4096 8192 --aiv0-comb-rows 16 --l1-push-step 16

# 2) 仅做 8 卡精度校验（跳过 Benchmark）
python3 /home/dyw/Private-ascend/mega_moe/stage3_8card_smoke_and_bench.py --mode megakernel --shapes 2048 --skip-bench

# 3) Stage 3b 3-Launch 对比模式（消融测试）
python3 /home/dyw/Private-ascend/mega_moe/stage3_8card_smoke_and_bench.py --mode stage3b --ring-blks 32 --shapes 2048 4096

# 4) 单卡完全融合 Persistent MixedKernel 校验与测试
python3 /home/dyw/Private-ascend/mega_moe/tilelang_mega_moe_stage2.py
```
