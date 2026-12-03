# FP8 Lightning Indexer FWD（Ascend 950）算子交付技术报告

> **交付目录**：`indexer/indexer_fwd/`  
> **目标架构**：Ascend 950（`dav-3510`，支持 28 AIC / 56 AIV 的 **950PR** 与 36 AIC / 72 AIV 的 **950DT**）  
> **开发框架**：TileLang Ascend（混合核 `T.MixedKernel` + 全向量 `T.SimdVF` + 硬件块缩放 `T.gemm_blockscaled`）  
> **交付日期**：2026-12-03

---

## 1. 算子输入输出定义与规格

本算子实现 DeepSeek-V4.1 / V3.2 稀疏注意力前序阶段的 **FP8 Lightning Indexer Forward**（BSND 稠密布局），在单次设备调用内完成 FP8 Query–Key 多头打分、ReLU 激活、权重归约、BF16 舍入与因果 Top-K 索引选择。

### 1.1 公开接口与适用范围

参照最新 [`README.md`](README.md) 与 [`TEST_SPEC.md`](TEST_SPEC.md)，当前交付按精度模式、量化模式与推理阶段拆分为 **4 个独立生产入口** 和 **1 个极简对照基线**：

| 入口函数 | 实现模块 | 量化模式 (`quant_mode`) | 支持形状范围（BSND） | 精度特性 | 典型用途 |
|---|---|---|---|---|---|
| `prefill_fwd` | [`prefill.py`](prefill.py) | QM1（FP32 per-token-head scale） | $S = C \times r,\; 256 \le C \le 2048$（256 对齐） | **严格 FP32**（`bad_cpu = 0`） | 默认高精度 Prefill 交付 |
| `prefill_fast_fp16_fwd` | [`prefill_fast_fp16.py`](prefill_fast_fp16.py) | QM1（FP32 per-token-head scale） | $S = C \times r,\; 512 \le C \le 2048$（256 对齐） | **快速 FP16**（`Recall@512 ≥ 99.93%`） | 极致 MFU Prefill 交付 |
| `prefill_scale_fp8_fwd` | [`prefill_scale_fp8.py`](prefill_scale_fp8.py) | QM3（MXFP8 E8M0 block scale） | $S = C \times r,\; 256 \le C \le 2048$（256 对齐） | **严格 FP32**（`bad_cpu = 0`） | MXFP8 硬件块缩放 Prefill |
| `decode_fwd` | [`decode.py`](decode.py) | QM1（FP32 per-token-head scale） | $S = 1,\; 512 \le C \le 32768$（512 对齐） | **严格 FP32**（`bad_cpu = 0`） | 全场景单 Kernel 融合 Decode |
| `raw_indexer_fwd` | [`raw.py`](raw.py) | QM1（FP32 per-token-head scale） | 统一支持 Prefill 与 Decode（`C % 128 == 0`） | **严格 FP32**（`bad_cpu = 0`） | 极简零优化性能参照基线 |

### 1.2 计算属性与张量规格

#### 计算属性

| 属性 | 编译期/运行期 | 当前交付取值 | 说明 |
|---|---|---|---|
| `num_heads_q` ($H$) | 静态 | `32` | Query 打分头数（DeepSeek-V4.1 规格） |
| `num_heads_kv` | 静态 | `1` | 压缩 Key 共享头数（MQA 结构） |
| `head_dim` ($D$) | 静态 | `128` | 单头特征维度 |
| `topk` ($K$) | 静态 | `min(C, 512)` | 每条 Query 输出的压缩 Key 索引槽数（64 的倍数） |
| `quant_mode` | 静态 | `1`（FP32 scale）/ `3`（MXFP8 E8M0） | 独立入口区分，无运行期分支 |
| `ratio` ($r$) | 静态 | `1` 或 `2` | Key 压缩比（`cmp_ratio`） |
| `causal` | 静态 | `True`（Right-Down） | 因果掩码恒开启，`cmp_residual_k = 0` |
| `B`, `S`, `C` | 动态（按形状编译缓存） | Prefill $C \in [256, 2048]$；Decode $C \in [512, 32768]$ | Batch、Query 数、压缩 Key 数 |
| `cube_cores` | 可选 | 默认自动读取设备属性（950PR=28，950DT=36） | 可见物理 AIC 核数 |

#### 输入输出张量（连续内存，同卡 NPU）

| 参数名 | 方向 | Shape（QM1 / QM3） | Dtype（QM1 / QM3） | 定义 |
|---|---|---|---|---|
| `query` | Input | `[B, S, 32, 128]` | `float8_e4m3fn` | 量化后的 Query |
| `key` | Input | `[B, C, 1, 128]` | `float8_e4m3fn` | 量化后的压缩 Key |
| `query_scale` | Input | QM1: `[B, S, 32]` <br> QM3: `[B, S, 32, 2, 2]` | QM1: `float32` <br> QM3: `uint8`（FP8 E8M0） | Query 反量化系数（QM3 沿 $D=128$ 每 32 元素共享 1 个 E8M0 指数） |
| `key_scale` | Input | QM1: `[B, C, 1]` <br> QM3: `[B, C, 1, 2, 2]` | QM1: `float32` <br> QM3: `uint8`（FP8 E8M0） | Key 反量化系数（QM3 沿 $D=128$ 每 32 元素共享 1 个 E8M0 指数） |
| `weights` | Input | `[B, S, 32]` | `float32` | 每条 Query 各 Head 的聚合权重（可为负） |
| `return` (`Indices`) | Output | `[B, S, 1, min(C, 512)]` | `int32` | 0-based 压缩 Key 索引；可见 Key 不足时尾部填 `-1` |

---

## 2. 算子算法、数学公式与极简伪代码

### 2.1 数学定义

对于批次 $b \in [0, B)$、第 $q \in [0, S)$ 条 Query 与第 $k \in [0, C)$ 个压缩 Key：

1. **Right-Down 因果可见 Key 数量**：
   $$L(q) = \mathrm{clamp}\!\left(\left\lfloor \frac{C \cdot r - S + q + 1}{r} \right\rfloor,\; 0,\; C\right)$$
   - Prefill 场景（$S = C \cdot r$）化简为 $L(q) = \lfloor (q + 1) / r \rfloor$，呈严格下三角因果结构；
   - Decode 场景（$S = 1$）化简为 $L(0) = C$，全部 Key 均可见。

2. **QM1（Per-Token-Head FP32 Scale）聚合打分**：
   $$S_{\text{QM1}}[b, q, k] = KS[b, k] \cdot \sum_{h=0}^{31} \big(QS[b, q, h] \cdot W[b, q, h]\big) \cdot \mathrm{ReLU}\!\left(\sum_{d=0}^{127} Q[b, q, h, d] \cdot K[b, k, d]\right)$$

3. **QM3（MXFP8 E8M0 Block-Scaled）聚合打分**：  
   将 $D=128$ 划分为 4 个 32-element 子块 $g \in \{0, 1, 2, 3\}$，E8M0 原码 $e \in [0, 254]$ 对应物理缩放 $2^{e - 127}$：
   $$S_{\text{QM3}}[b, q, k] = \sum_{h=0}^{31} W[b, q, h] \cdot \mathrm{ReLU}\!\left(\sum_{g=0}^{3} 2^{e_Q[b,q,h,g]-127} \cdot 2^{e_K[b,k,g]-127} \sum_{d=32g}^{32g+31} Q[b, q, h, d] \cdot K[b, k, d]\right)$$

4. **BF16 保序舍入与 Top-K 索引选择**：
   $$\tilde{S}[b, q, k] = \begin{cases} \mathrm{bf16}\big(S[b, q, k]\big), & k < L(q) \\ -\infty, & k \ge L(q) \end{cases}$$
   选出 $\tilde{S}[b, q, :]$ 中最大的 $\min(L(q), K)$ 个唯一索引：先保留所有严格大于第 $K$ 大阈值 $\tau$ 的位置，再按 Key 位置顺序补足等于 $\tau$ 的条目直至满 $K$ 个；当 $L(q) < K$ 时直接输出 $[0, 1, \dots, L(q)-1, -1, \dots, -1]$。

5. **BF16 到无符号 `uint16` 保序双射（片上基数选择核心变换）**：  
   将 BF16 的 16-bit 原始比特 $u \in [0, 65535]$ 映射为单调保序的无符号整数：
   $$\phi(u) = \begin{cases} u \oplus \texttt{0xFFFF}, & \text{sign}(u) = 1 \text{（负数）} \\ u \oplus \texttt{0x8000}, & \text{sign}(u) = 0 \text{（非负数）} \end{cases}$$
   映射后对任意有限 BF16 数 $a < b \iff \phi(a) < \phi(b)$，且不可见位置直接赋 `0`（最小值），使得硬件 8-bit 累计直方图 `chistv2` 可在 **2 趟扫描内精确求解第 $K$ 大阈值**。

### 2.2 极简参考伪代码（对应 [`raw.py`](raw.py)）

```python
def lightning_indexer_fp8_fwd_ref(Q, K, QS, KS, W, ratio, topk=512):
    # Q: [B, S, 32, 128] fp8,  K: [B, C, 1, 128] fp8
    # QS: [B, S, 32] fp32,     KS: [B, C, 1] fp32,   W: [B, S, 32] fp32
    B, S, H, D = Q.shape
    C = K.shape[1]
    top = min(C, topk)

    # 1. 多头 QK 点积 + ReLU + 缩放与权重归约 -> BF16 Logits
    dots = matmul_fp8(Q, K.transpose(-1, -2))          # [B, S, 32, C] fp32
    activated = relu(dots)                             # [B, S, 32, C]
    head_factor = QS * W                               # [B, S, 32] (QM3 中 QS/KS 下沉到 GEMM)
    logits = (activated * head_factor[..., None]).sum(dim=2) * KS[..., 0]
    logits_bf16 = cast_bfloat16(logits)                # [B, S, C] bf16

    # 2. 因果掩码与 Top-K 索引选择
    valid_len = (C * ratio - S + arange(S) + 1) // ratio
    masked = where(arange(C)[None, :] < valid_len[:, None], logits_bf16, -inf)
    indices = topk_indices(masked, k=top, dim=-1)      # [B, S, top] int32
    indices = where(arange(top)[None, :] < valid_len[:, None], indices, -1)
    return indices.unsqueeze(2)                        # [B, S, 1, top]
```

---

## 3. 算子工程实现

### 3.1 模块架构与 Clean Code 代码规模

所有模块均严格遵循 Clean Code / PEP 8 规范（零分号多语句拼接、零单行多 `alloc`、零单行多 `Tensor` 参数、核心算子最大行宽 ≤ 98 字符、零冗余消融分支）：

| 模块文件 | 行数 | `def` 数 | `if` 分支 | 核心职责 |
|---|---:|---:|---:|---|
| [`__init__.py`](__init__.py) | 188 | 13 | 7 | 公开入口、BSND 张量合法性校验、形状级 `lru_cache` 编译缓存与零拷贝视图绑定 |
| [`prefill.py`](prefill.py) | 211 | 3 | 4 | 严格 FP32 Prefill（QM1，`tile=128`，纯 AutoSchedule 3 级流水，`dual_copy`） |
| [`prefill_fast_fp16.py`](prefill_fast_fp16.py) | 237 | 3 | 4 | 快速 FP16 Prefill（QM1，`tile=256`，4 级 `T.Stage` + FIXPIPE FP32→FP16 随路 ReLU） |
| [`prefill_scale_fp8.py`](prefill_scale_fp8.py) | 190 | 3 | 4 | 严格 FP32 MXFP8 Prefill（QM3，`T.gemm_blockscaled` 硬件块缩放） |
| [`decode.py`](decode.py) | 220 | 4 | 4 | 单 Kernel L2 融合 Decode（连续 Split-K + 硬件核间全局屏障 + 两级并行 Top-K） |
| [`selection.py`](selection.py) | 273 | 6 | 8 | 共享 BF16 保序打包 `pack_ordered_keys`、单行三模式基数选择 `_topk_1row`、双行交错 `compact_topk_pair_simd` |
| [`raw.py`](raw.py) | 111 | 4 | 0 | 极简零优化参考基线（统一支持 Prefill 与 Decode） |

### 3.2 Prefill 模块工程实现（`prefill.py` / `prefill_fast_fp16.py` / `prefill_scale_fp8.py`）

三套独立 Prefill Kernel 共享一致的 **AIC–AIV(1:2) 片内闭环融合架构**，整个计算与 Top-K 均在单次 `T.MixedKernel(launch_blocks)` 内完成，中间打分矩阵全程驻留 UB、零落盘：

```mermaid
flowchart LR
    GM["GM / L2 Cache<br/>Q (NOTALLOC_CLEAN)<br/>K (NORMAL_PERS)"] --> L1["L1 Buffer<br/>q_l1 / key (2~4x)"]
    L1 --> L0["L0A / L0B<br/>q_l0 / key_l0 (2x)"]
    L0 --> Cube["AIC Cube MMAD<br/>FP8 or MXFP8 BlockScaled<br/>L0C (256 KiB)"]
    Cube -->|"FIXPIPE unit_flag=3<br/>FP32: dual_copy<br/>FP16: copy(relu=True)"| UB1["AIV0 / AIV1 UB<br/>dots (2x)"]
    UB1 --> V1["SIMD-VF V1 打分<br/>Paired-Head vmula + pack_ordered_keys"]
    V1 --> Packed["UB 驻留 packed<br/>(4 x C uint16, 16 KiB)"]
    Packed --> V2["SIMD-VF V2 基数 Top-K<br/>compact_topk_pair_simd (chistv2 + vscatter)"]
    V2 -->|"MTE3 (NOTALLOC_PW)"| Out["GM Output O<br/>[B, S, 1, top] int32"]
```

1. **短前缀组直出（跳过全部 Cube GEMM）**：
   - 将每批 $S$ 行按 `group = 8`（AIV0/AIV1 各 4 行）切分为 `short_groups = min(groups_per_batch, (top * ratio) // 8)` 与 `active_per_batch` 两类。
   - 对于前 `short_groups` 组，所有行满足 $L(q) \le \text{top}$，无需任何矩阵乘，由 AIV 在 `T.Pipelined(..., num_stages=2)` 中直接用 `vci + vcmps + vsel` 生成 `[0..valid-1, -1]` 写回 GM。
2. **Active 组降序蛇形 + 多 Batch 分片调度**：
   - 当 $B > 1$ 且物理 AIC 数可被 $B$ 整除（如 950DT 36 核跑 $B=4$，950PR 28 核跑 $B=2, 4$）时，启用 `split_b`：每个 Batch 独占连续的 `launch_blocks // B` 个 AIC 核，所有核仅共享本 Batch 的 `K`，大幅提升跨核 L2 命中率；
   - 各核内按 `local_group` 从大到小（最长因果行优先）发射，并对奇偶轮执行反向编号（Snake-Desc），将最长行与最短行配对填平尾波。
3. **三条独立计算路径**：
   - **`prefill.py`（严格 FP32）**：1 个 AIC 一次做 `256 × 128 × 128`（8 Query × 32 Head × 128 Key）整块 FP8 GEMM，`T.dual_copy(prod, dots, unit_flag_ctrl=3)` 双通道分发至 AIV0/AIV1，完全交由 TileLang AutoSchedule（`num_stages=3`，零 `T.Stage`），AIV 侧 `score_rows_f32` 执行 64-wide 配对头 `vrelu + vmula` 与 `pack_ordered_keys`。
   - **`prefill_fast_fp16.py`（快速 FP16）**：扩大 K-Tile 至 `tile = 256`，将 8 Query 拆为 `q0/q1`（各 4 Query = 128 行），在 256 KiB L0C 内单缓冲放置 `p0(128×256)` 与 `p1(128×256)`（`p0: 1, p1: 1`），通过 4 级 `T.Stage(0..3)` 将 `GM→L1`、`L1→L0B`、`Dual-GEMM + Dual-FIXPIPE(FP32→FP16 + 随路 ReLU)`、`128-wide FP16 V1` 深度重叠；同时通过 `inspect.signature(T.copy)` 自动检测当前环境 TileLang 是否支持 `relu=True`，未打补丁环境下无缝回退 AIV `vrelu`。
   - **`prefill_scale_fp8.py`（MXFP8 QM3）**：入口将 `uint8` 形状 `[B, S, 32, 2, 2]` / `[B, C, 1, 2, 2]` 零拷贝视图为 `uint16` `[-1, 2]`，经 `T.alloc_l0a_sf` / `T.alloc_l0b_sf` 送入硬件 `T.gemm_blockscaled`，将 Q/K 块级反量化完全前移至 Cube 侧，AIV 侧直接加载 `W` 省略全部 `QS`/`KS` 搬运与乘法。
4. **片内双行交错基数 Top-K**：
   - 主循环结束后，`packed(4, C)` 驻留在 UB 中，通过 `T.Pipelined(half // 2, num_stages=2)` 每次调用 `compact_topk_pair_simd` 交错处理相邻 2 行并流水写回 `O`。

### 3.3 Decode 模块工程实现（`decode.py`）

Decode 阶段 $S = 1$、$C \in [512, 32768]$，算术强度远低于硬件拐点（严格 Memory-Bound）。[`decode.py`](decode.py) 将原本分离的评分与筛选彻底融合为**单个 `T.MixedKernel(eff_blocks)`**：

```mermaid
flowchart LR
    subgraph PhaseA["Phase A: 全核连续 Split-K 评分 (AutoSchedule 3-Stage)"]
        Q["Q/QS/W (NORMAL_PERS)<br/>每行段仅加载 1 次"] --> C1["AIC MMAD (32 x tile x 128)<br/>K: >64MiB NOTALLOC_CLEAN"]
        C1 -->|"dual_copy unit_flag=3"| V1D["AIV0/1 decode_score_v1_simd<br/>Paired-Head FP32 -> uint16"]
        V1D -->|"MTE3 (NORMAL_PERS)"| L2P["L2 常驻 PackedW/R<br/>[B, C] uint16"]
    end
    L2P --> Bar1["硬件全核屏障 #1<br/>asc_sync_inter_arrive(MTE3, 8)<br/>asc_sync_inter_wait(MTE2, 8)"]
    subgraph PhaseB["Phase B: 自适应并行基数 Top-K"]
        Bar1 -->|"B < 8 且 C >= 4096"| Sh["8-Shard 并行初筛<br/>compact_topk_shard_simd -> Barrier #2 -> merge"]
        Bar1 -->|"B >= 8 或 C < 4096"| Dir["全 AIV 按 Batch 并行直算<br/>compact_topk_simd"]
    end
    Sh -->|"MTE3 (NOTALLOC_PW)"| OutD["GM Output [B, 1, 1, top]"]
    Dir -->|"MTE3 (NOTALLOC_PW)"| OutD
```

1. **连续行 Split-K 映射**：将全部 `B × (C / tile)` 个 Tile 均分给全部 `eff_blocks = min(launch_blocks, total_tiles)` 个 AIC（每个 AIC 负责连续区间 `[start_t, end_t)`）。外层遍历所跨的行 `row`，**每行段仅搬运 1 次 `Q/QS/W`** 并预计算 `factors = qs * w`，彻底消除小块重复读 `Q` 与小 Batch 空核问题。
2. **片内跨核全局屏障与防上浮设计**：
   - Phase A 写出 `PackedW` 与 Phase B 读入 `PackedR` 通过两个独立参数指针传入同一显存，避免编译器跨 AIV 静态依赖误判；
   - 封装 `@T.macro global_barrier(sid, fid)` 发射硬件 `asc_sync_inter_arrive(PIPE_MTE3, fid)` + `asc_sync_inter_wait(PIPE_MTE2, fid)`，且 Phase A/B 复用同一 UB 缓冲 `row_buf`（配 `T.annotate_buffer_versions({row_buf: 1})`），强制 AutoSchedule 将 `PackedR`/`CandValR`/`CandIdR` 搬入严格排在硬件屏障之后（零竞争、零死锁）。
3. **自适应两级并行 Top-K**：
   - 小 Batch 长上下文（`B < 8` 且 `C ≥ 4096`，如 `P6/P7/P8`）：每行切为 `par_shards = 8` 个分片，由 8 个 AIV 并行执行 `compact_topk_shard_simd` 选出局部 Top-512 写入 L2 常驻的 `CandVal`/`CandId`，经 Barrier #2（`fid=9`）后由 1 个 AIV 执行 `compact_topk_merge_simd` 从 4096 候选中精确归并出最终 Top-512；
   - 大 Batch / 短上下文（如 `P5`, `D1`, `D2`, `C=512`）：全部 `total_aivs`（56 或 72 个 AIV）通过 `for b_id in T.serial(aiv_id, batch, total_aivs):` 直接并行执行 `compact_topk_simd`。

### 3.4 公共 SIMD 选择模块（`selection.py`）

- **`pack_ordered_keys`**：统一的 BF16 舍入 + 符号异或保序变换 + 可选因果掩码 + 向量打包写回宏（被 4 个算子共同复用）。
- **`_topk_1row`**：单行精确 2-pass `chistv2` 基数阈值查找 + `vusqz`/`vscatter` 稳定压缩宏，经编译期 `mode ∈ {"direct", "shard", "merge"}` 特化为 `compact_topk_simd`、`compact_topk_shard_simd`、`compact_topk_merge_simd`。
- **`compact_topk_pair_simd`**：面向 Prefill 的双行交错基数选择，将相邻 2 行的 `vld2`/`chistv2` 与 `vcmp`/`vusqz`/`vscatter` 依赖链完全交错发射，提高双发槽利用率。

---

## 4. 算子核心优化策略（对比极简 `raw.py` 分类拆解）

### 4.1 Roofline 物理定界：为什么 Prefill 追 MFU、Decode 追 BWU？

| 硬件型号 | 物理核数 | FP8 Cube 峰值 | HBM 带宽峰值 | 硬件拐点 $AI_{\text{ridge}}$ |
|---|---:|---:|---:|---:|
| **Ascend 950DT** | 36 AIC / 72 AIV @ 1650 MHz | **973 TFLOP/s** | **4,000 GB/s** (4.0 TB/s) | **243.25 FLOP/B** |
| **Ascend 950PR** | 28 AIC / 56 AIV @ 1650 MHz | **756 TFLOP/s** | **1,600 GB/s** (1.6 TB/s) | **472.50 FLOP/B** |

- **Prefill（如 P2/P3，$S=2048\sim4096, C=2048$）**：每加载 1 份 `K`（256 KiB）被 2048–4096 条 Query 复用，有效算术强度高达数千 FLOP/B $\gg AI_{\text{ridge}}$，属于**严格 Compute-Bound**，核心瓶颈是 Cube 利用率、FIXPIPE 出口带宽与 AIV V1/V2 掩盖度，主指标为 **MFU**。
- **Decode（$S=1, C=32768$）**：有效算量 $8192\,BC$，逻辑访存 $B(132\,C + 6400)$，算术强度
  $$AI_{\text{decode}} = \frac{8192\,BC}{B(132\,C + 6400)} \xrightarrow{C=32768} 61.97\text{ FLOP/B} \ll AI_{\text{ridge}}$$
  属于**严格 Memory-Bound**（仅硬件拐点的 13%–25%），Cube 与 FP32 FIXPIPE 可完全隐藏在 HBM 搬运背后，主指标为 **HBM BWU**（超 L2 大 Batch）与 **低延迟**（小 Batch）。

### 4.2 五大维度核心优化对照（`raw.py` vs `prefill*` vs `decode`）

#### （1）Tiling 切分与核间映射（Tiling & Core Mapping）

| 优化项 | 原始极简 `raw.py` | `prefill` / `prefill_fast_fp16` / `prefill_scale_fp8` | `decode` |
|---|---|---|---|
| **M 维（Query 聚合）** | 单行 $M=32$（Cube 阵列仅用 1/4） | `group=8` 聚合为 $M=256$（FP32 整块 `256×128`，FP16 拆 `2×128` 供双 AIV），Cube 满载 | $S=1$ 固定 $M=32$，靠大 K-Tile 隐藏开销 |
| **N 维（K-Tile 宽度）** | 固定 `tile=128` | FP32 / MXFP8 `tile=128`；FP16 翻倍至 **`tile=256`** 平摊 MTE/FIXPIPE 开销 | 大工作集扩大至 **`tile=512`**（单次 64 KiB 突发读满 HBM 通道）；极小 Case 自动回落 `tile=256` 增并行度 |
| **因果边界与短行剪枝** | 扫满 $[0, C)$ 后由 PyTorch 掩码，浪费 ~50% 计算 | ① 前 `(top·r)/8` 组短前缀完全跳过 GEMM；② Active 组只循环至 `end=(local_row+8)//r`，零上三角浪费 | 全 Key 可见，无裁剪 |
| **核间映射与负载均衡** | 简单按行取模 `r_idx=block, block+grid,...`；Decode `B=1` 时 **35/27 个 AIC 空转** | **降序蛇形（Snake-Desc）**平摊下三角长尾 + **多 Batch 分片（Split-Snake）**按 Batch 隔离核群提升 K 复用 | **连续行 Split-K**：全部 36/28 AIC 均分 `B×(C/tile)` 个 Tile，每段只读 1 次 `Q/QS/W`，消灭 `B=1` 空核 |

#### （2）流水线编排与硬件同步（Pipeline & Scheduling）

| 优化项 | 原始极简 `raw.py` | `prefill*` | `decode` |
|---|---|---|---|
| **主循环软件流水** | 纯 `T.serial`，MTE2→MTE1→Cube→FIX→VEC 全串行 | **FP32 & MXFP8**：纯 AutoSchedule `T.Pipelined(..., num_stages=3)`（零手工 `T.Stage`）；<br>**FP16**：`num_stages=4` + 最小 4 行 `T.Stage(0..3)` 解耦 MTE2/MTE1/Cube+FIX/VEC | 纯 AutoSchedule `T.Pipelined(..., num_stages=3)`（小 Case 2 级），将计算完全隐藏在 HBM 搬运之后 |
| **Cube→FIXPIPE 微流水** | 默认整块显式同步 | **`unit_flag_ctrl=3`** 硬件细粒度微流水免等待整块完成；FP16 必须靠 `Stage(2)` 将 `p0/p1` 双 GEMM 与双 FIXPIPE 原子绑定，防止 AutoSchedule 拆级导致硬件单通道 `unit_flag` FIFO 死锁 | **`unit_flag_ctrl=3`** 消除 MMAD 与 `dual_copy` 气泡 |
| **跨核与阶段融合同步** | 无（退回 Host 调 `torch.topk`，产生 500–850 µs 启动与拷贝开销） | 单核片内闭环，Top-K 紧随主循环经 2 级 `T.Pipelined` 重叠 Vector 与 MTE3 | **硬件全核 AIV 屏障** `asc_sync_inter_arrive(PIPE_MTE3, fid)` + `asc_sync_inter_wait(PIPE_MTE2, fid)`，以复用 `row_buf(ver=1)` 杜绝指令上浮，零 Host 介入 |

#### （3）片上存储层级与数据搬运（Memory Hierarchy & Data Movement）

| 优化项 | 原始极简 `raw.py` | `prefill*` | `decode` |
|---|---|---|---|
| **SRAM 多缓冲与物理容量边界** | 全单缓冲（无隐藏） | FP32：`{key:2, key_l0:2, prod:2, dots:2}`；<br>FP16：`{key:4, key_l0:2, p0:1, p1:1, dots:2}`（**950DT/PR L0C 总容量 256 KiB**，`tile=256` 下 `p0+p1` 各占 128 KiB 刚好满额，须单缓冲） | `{key:4, key_l0:1(t512)/2(t256), products:2, dots:2, key_scale:2, row_buf:1}`，L1 4 缓冲平滑 HBM 延迟波动 |
| **FIXPIPE 通道与随路融合** | `T.dual_copy`（FP32→FP32） | FP32/MXFP8：`T.dual_copy`（397 GB/s 双通道）；<br>FP16：`T.copy(p0/p1, dots, sub_blockid=0/1, relu=True)` 在 FIXPIPE 硬件随路完成 **FP32→FP16 降精度 + ReLU**（出口数据量减半且零 AIV `vrelu` 指令） | `T.dual_copy`（FP32→FP32），Memory-Bound 下零损失保持严格 FP32 |
| **中间 Logits 驻留与零落盘** | 写出完整 `[B, S, C]` BF16 Logits（最高 32 MiB）至 HBM 再读回 | **100% UB 片内驻留**：`packed(4, C)` 仅 16 KiB，从不落 HBM/L2 | **100% L2 驻留**：4 MiB `Packed` 钉在 L2 内完成 Phase A→B 交接，AIV 写命中率达 100% |

#### （4）SIMD-VF 指令级优化（SIMD-VF Instruction Optimization）

| 优化项 | 原始极简 `raw.py` | `prefill*` | `decode` |
|---|---|---|---|
| **零 SIMT 退化** | `simt_vf = False` | 全路径 `.asc` 审计 `simt_vf = False` | 全路径 `.asc` 审计 `simt_vf = False` |
| **V1 归约双发与位宽** | 64-wide FP32 单 Head 串行循环（`for h in 32`），暴露 `vmula` 写后读延迟 | **Paired-Head（2 Head × 2 Row）双发展开**掩盖指令延迟；FP16 升级为 **128-wide FP16 `vmula`**（吞吐翻倍）+ FIXPIPE 随路 `relu_pre(1)` | 64-wide FP32 **Paired-Head 交错 `vld→vrelu→vmula`** 填满 VEC 发射槽 |
| **MXFP8 缩放前移** | 不支持 | `prefill_scale_fp8` 经 `T.gemm_blockscaled`（`asc_mmad_mx`）将 `QS`/`KS` 缩放下沉至 Cube（零 Cube 周期税），彻底消除 AIV 侧 `QS`/`KS` 搬运与乘法 | — |
| **片上基数 Top-K** | 退回 PyTorch `torch.topk`（端到端耗时 ~500–900 µs） | **零 SIMT 2-pass `chistv2` 基数 Top-K** + `vusqz`/`vscatter` 稳定压缩 + **`compact_topk_pair_simd` 双行交错双发** | 同源 `chistv2` 基数 Top-K + 小 Batch 长序列 **8-Shard 两级并行归并**（`P6` 核内提速 10×） |

#### （5）L2 Cache 驻留与旁路控制（L2 Cache Strategy）

| 张量角色 | 原始极简 `raw.py` | `prefill*` | `decode` |
|---|---|---|---|
| **`K` / `KS`** | 默认 `NORMAL` | **`NORMAL_PERS`**（36/28 核跨行反复重读同一份 `K`，持久化钉住 L2） | **按 64 MiB 阈值动态切换**：工作集 $\le 64\text{ MiB}$ 用 **`NORMAL_PERS`** 常驻 L2；$> 64\text{ MiB}$（如 D1 132 MiB、D2 264 MiB）自动切 **`NOTALLOC_CLEAN`** 流式旁路 L2，实测削减 **99.93%** L2 Victim 驱逐（`1,010,918 → 727`） |
| **`Q` / `QS` / `W`** | 默认 `NORMAL` | **`NOTALLOC_CLEAN`**（每 Query 组仅读 1 次，避免挤出常驻 `K`） | **`NORMAL_PERS`**（连续 Split-K 核间复用少量 `Q`） |
| **中间 `Packed` / `Cand`** | 无 | 全程 UB 内，不占 L2 | **`NORMAL_PERS`**（读写双端常驻 L2，消除 HBM 往返） |
| **最终输出 `O`** | 默认 `NORMAL` | **`NOTALLOC_PW`**（只写不读，绕过 L2 Write-Allocate） | **`NOTALLOC_PW`**（只写不读，绕过 L2 Write-Allocate） |

---

## 5. 当前典型规格测试性能结果

### 5.1 Ascend 950DT（36 AIC / 72 AIV，973 TFLOP/s，4000 GB/s HBM）独占实测结果

以下数据均经 `npu-guard` 独占 0 号卡认证（`conflict_detected = false, performance_valid = true`），计时采用 CANN Profiler Level0 稳态设备任务时长均值：

#### （A）Clean Code 最终交付版 vs 极简基线 `raw.py`（全 10 生产用例 + 7 项 `raw` 实测）

| 用例 | 阶段 | Shape `(B, S, C, r)` | 算子入口 | 精度校验 | 交付版 Task 耗时 | MFU / HBM BWU | `raw.py` 核内 / 端到端耗时 | 核内 / 端到端加速比 |
|---|---|---|---|---|---:|---|---:|---:|
| **P1** | Prefill | `(1, 512, 256, 2)` | `prefill_fwd` | `PASS (bad=0)` | **1.28 µs** | 0.17% MFU（全短行） | 18.06 / 577.40 µs | **14.1× / 451×** |
| **P2 (FP32)** | Prefill | `(1, 4096, 2048, 2)` | `prefill_fwd` | `PASS (bad=0)` | **57.42 µs** | **57.66% MFU** | 710.84 / 960.42 µs | **12.4× / 16.7×** |
| **P2 (FP16)** | Prefill | `(1, 4096, 2048, 2)` | `prefill_fast_fp16_fwd` | `PASS (R=99.93%)` | **47.61 µs** | **69.54% MFU** | 710.84 / 960.42 µs | **14.9× / 20.2×** |
| **P3 (FP32)** | Prefill | `(4, 2048, 2048, 1)` | `prefill_fwd` | `PASS (bad=0)` | **115.50 µs** | **57.37% MFU** | 1,402.37 / 1,831.18 µs | **12.1× / 15.9×** |
| **P3 (FP16)** | Prefill | `(4, 2048, 2048, 1)` | `prefill_fast_fp16_fwd` | `PASS (R=99.93%)` | **91.81 µs** | **72.17% MFU** | 1,402.37 / 1,831.18 µs | **15.3× / 19.9×** |
| **P4** | Decode | `(1, 1, 2048, 1)` | `decode_fwd` | `PASS (bad=0)` | **3.60 µs** | 1.92% BWU（延迟受限） | 5.60 / 873.82 µs | **1.56× / 243×** |
| **P5** | Decode | `(16, 1, 2048, 2)` | `decode_fwd` | `PASS (bad=0)` | **5.75 µs** | 19.27% BWU（771 GB/s） | 6.12 / 549.61 µs | **1.06× / 95.6×** |
| **P6** | Decode | `(1, 1, 32768, 2)` | `decode_fwd` | `PASS (bad=0)` | **7.49 µs** | 14.46% BWU（579 GB/s） | 73.48 / 658.69 µs | **9.81× / 87.9×** |
| **P7** | Decode | `(1, 1, 32768, 1)` | `decode_fwd` | `PASS (bad=0)` | **7.62 µs** | 14.20% BWU（568 GB/s） | — | — |
| **P8** | Decode | `(1, 1, 32768, 1)` | `decode_fwd` | `PASS (bad=0)` | **9.62 µs** | 11.26% BWU（450 GB/s） | — | — |
| **D1** | Decode | `(32, 1, 32768, 1)` | `decode_fwd` | `PASS (bad=0)` | **51.31 µs** | **67.53% BWU**（2,701 GB/s） | — | — |
| **D2** | Decode | `(64, 1, 32768, 1)` | `decode_fwd` | `PASS (bad=0)` | **87.85 µs** *(峰值 81.97)* | **78.90% BWU** *(峰值 84.56%)* | 312.16 / 972.87 µs | **3.55× / 11.1×** |

#### （B）同卡对照原生 AscendC（`aclnnQuantLightningIndexerV2`）全算子汇总（950DT R14/R15 同卡实测）

| 算子类别 | 用例 | Shape `(B, S, C, r)` | 精度校验 | TileLang Task | AscendC Task | 加速比 vs AscendC | 性能百分比（MFU / BWU） |
|---|---|---|---|---:|---:|---:|---|
| **`prefill` (QM1 严格 FP32)** | P2 / P3 | `(1,4096,2048,2)` / `(4,2048,2048,1)` | `PASS (bad=0)` | 56.89 / 110.28 µs | 123.09 / 211.96 µs | **2.16× / 1.92×** | **58.20% / 60.08% MFU** |
| **`prefill_fast_fp16` (QM1 FP16)** | P2 / P3 | `(1,4096,2048,2)` / `(4,2048,2048,1)` | `PASS (R≥99.93%)` | 47.22 / 90.27 µs | 123.09 / 211.96 µs | **2.61× / 2.35×** | **70.12% / 73.40% MFU** |
| **`prefill_scale_fp8` (QM3 严格 FP32)** | P1 / P2 / P3 | `(1,512,256,2)` / `(1,4096,2048,2)` / `(4,2048,2048,1)` | `PASS (bad=0)` | 3.60 / 56.11 / 108.83 µs | 10.77 / 122.83 / 211.11 µs | **2.99× / 2.19× / 1.94×** | **59.01% / 60.88% MFU** *(P2/P3)* |
| **`decode` (QM1 严格 FP32)** | P4 / P5 / P6 / P7 | 2K–32K 小 Batch | `PASS (bad=0)` | 2.74 / 4.85 / 6.76 / 7.01 µs | 10.17 / 11.28 / 13.46 / 13.42 µs | **3.72× / 2.32× / 1.99× / 1.91×** | 延迟 / L2 主导 |
| **`decode` (QM1 严格 FP32)** | D1 / D2 | `(32,1,32768,1)` / `(64,1,32768,1)` | `PASS (bad=0)` | 46.19 / 83.85 µs | 60.90 / 135.22 µs | **1.32× / 1.61×** *(Dirty-L2: 1.84×/1.68×)* | **75.0% / 82.66% HBM BWU** |

### 5.2 28 核 Ascend 950PR 一键全量复现与结果回传

本目录已内置针对 28 核 950PR（`756 TFLOP/s` FP8、`1,600 GB/s` HBM）的完整自动化评测套件 [`bench_950pr.py`](bench_950pr.py) 与入口 [`run.sh`](run.sh)：

```bash
# 全量测试 decode + prefill + prefill_fast_fp16 + prefill_scale_fp8
bash indexer/indexer_fwd/run.sh

# 仅测试 decode + prefill + prefill_scale_fp8 三算子
OPERATORS="decode prefill prefill_scale_fp8" bash indexer/indexer_fwd/run.sh
```

运行完成后将自动在 `indexer/performances/950pr-<UTC时间戳>/`（及 `indexer/performances/latest_summary.md` / `latest_summary.csv`）生成含 `accuracy(pass/fail)`、`task_duration(us)`、`ascendc_duration(us)`、`ascendc_speedup`、`perf_pct(MFU/BWU)` 完整列的汇总表与原始 `results.json`。
