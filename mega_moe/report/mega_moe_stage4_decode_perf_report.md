# TileLang Ascend Mega-MoE Stage 4 Decode（`kLowLatency=true`）8 卡验收与性能报告（`E=576, K=8`）

**测试日期**：2026-12-09  
**测试环境**：`8× Ascend 950DT`（`Ascend950DT_9582`，32 AIC / 64 AIV / card，CANN `9.3.0`，HCCL UBMEM `SymmBuffer` Direct-Mesh，同机对比 AscendC `DeepGEMM-Ascend`）  
**测试矩阵（Decode 规格）**：`H=7168, I=3072, SI=3072, E_total=576 (E_local=72/rank), K=8, Shared=1, RMSNorm=1 (eps=1e-6), clamp=7.0, routing=uniform, low_latency=True`；MTP `verify_tokens=6`, `accept_tokens=3.5`，3 组核心验收用例：**`T=24 (bs=4)`、`T=192 (bs=32)`、`T=3072 (bs=512)`**。  
**核心交付物**：单一融合 Prefill/Decode 统一核（`1 launch / rank`）—— [tilelang_mega_moe_stage4.py](file:///C:/Users/dangy/.gemini/antigravity/brain/49ca03d8-f412-406e-8d56-74d6673f4bb7/scratch/Private-ascend/mega_moe/tilelang_mega_moe_stage4.py) + [mega_moe_stage4_comm.hpp](file:///C:/Users/dangy/.gemini/antigravity/brain/49ca03d8-f412-406e-8d56-74d6673f4bb7/scratch/Private-ascend/mega_moe/standalone_ops/mega_moe_stage4_comm.hpp) + [stage4_8card_smoke_and_bench.py](file:///C:/Users/dangy/.gemini/antigravity/brain/49ca03d8-f412-406e-8d56-74d6673f4bb7/scratch/Private-ascend/mega_moe/stage4_8card_smoke_and_bench.py)。

---

## 1. Decode（`kLowLatency=true`）核心实现与关键优化

1. **100% 复用 Prefill 高性能计算核与对称内存布局**：通过 `build_mega_moe_stage4(..., low_latency: bool = False)` 与 `#define TL_S4_LOW_LATENCY` 统一 Prefill/Decode，完全复用 `Stage4WorkspaceLayout`、AIC `run_aic_k_loop`（含 `MAD_M=128/256` 双形状流水与动态 `aligned_m`）及 AIV `T.SimdVF` 计算宏。
2. **1:1 复刻 AscendC 6 项 Decode 通信与调度策略**：
   - **Fast Metadata + `kRecordArrivalBit` 协议**：512-SIMT 先发 `send_counts()` 再写 `fast_src_metadata`（带 `1u << 31` 到达位），跳过 `token_dst_metadata` 反向映射。
   - **首批 Dispatch Pull 提前触发 & 8 行 Burst**：探测单专家 `kMetadataPrefixesReady` 提前拉取首波，轮询 `kRecordArrivalBit` 清槽，`NOTALLOC_KEEP` 避免小 batch 污染 L2。
   - **Decode 专属任务优先级与 Lookahead**：`SharedLinear2` 后置至全部 Routed 之后，Routed L1 Lookahead 收窄为 `2 * N1_local`，AIV1 Epilogue 让路首波 Pull 与 Routed Push。
   - **LowLatency Combine Push 大缓冲与完成广播**：关闭 Early Reduce，AIV1 Push UB 扩至 `7` 级（`H=7168`），全芯片 `asc_sync_inter(PIPE_MTE3, ID=13)` 后经 `ub_ready_sentinel` 一次性向全卡广播 `combine_ready_prefix = ~0ull`。
   - **192 KiB UB 双缓冲布局修正**：解决 ACL `107000` 动态 UB 启动超限，Decode 下采用 `2×32 KiB ub_fp4 + 2×64 KiB ub_nz = 192 KiB` 动态 UB 布局并在 Final Reduce 前排空双 NZ 槽位信用。
   - **FP4→FP8 解量化向量指令优化（`US_B8`）**：将 `tl_s4_dequant_fp4_to_fp8_ub` 升级为带后自增的 `US_B8` 硬件上采样加载，使 `T=24` 延迟由 `1,248.18 → 1,061.99 us`（**`-186.2 us`**），`T=192` 延迟由 `1,341.81 → 1,154.24 us`（**`-187.6 us`**）。

---

## 2. 8 卡 Decode 精度验收结果（`E=576, K=8, low_latency=True`）

> [!TIP]
> **全部 3 组 Decode 用例实现全 8 卡与 AscendC `low_latency=True` 逐 Bit 零误差（`neq = 0, cos = 1.000000, rel_l2 = 0.000e+00`）**，且与 `low_latency=False` 输出逐 Bit 完全一致（`ll_parity_neq = 0`）。

| 用例 (`bs = T/6`) | `det_neq` | `nan` / `inf` | `stats_ok` | `ll_parity_neq` (`ll=T vs F`) | 跨卡 FP32 参考 (`16 tok`: `cos` / `rel_l2` / `std`) | **对拍 AscendC (`low_latency=True`)** (`neq` / `cos` / `rel_l2`) | 结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T = 24`** (`bs = 4`) | `0` | `0 / 0` | `True` | `0` | `0.999995` / `3.124e-3` / `0.9881 / 0.9880` | **`0` / `1.000000` / `0.000e+00`** | **PASS** |
| **`T = 192`** (`bs = 32`) | `0` | `0 / 0` | `True` | `0` | `0.999995` / `3.111e-3` / `0.9880 / 0.9880` | **`0` / `1.000000` / `0.000e+00`** | **PASS** |
| **`T = 3072`** (`bs = 512`) | `0` | `0 / 0` | `True` | `0` | `0.999995` / `3.120e-3` / `0.9924 / 0.9924` | **`0` / `1.000000` / `0.000e+00`** | **PASS** |

---

## 3. 8 卡 Decode 性能与吞吐对比（`bench_msprof`, 5 warmups / 20 iters）

### 3.1 延迟、吞吐、HBM 带宽与 Decode 有效生成速率（`accept_tokens = 3.5`）

| Decode Shape (`E=576, K=8, H=7168, I=3072`) | 实现版本 | **E2E max / mean / min (us)** | **TL / AC 比值** | 吞吐 (`TFLOPS/card \| 8卡`) | **Cube MFU (`@FP8 865T`)** | 估算有效 HBM 带宽 (`GB/s/card`) | **Decode 有效吞吐 (`bs×3.5/lat`, tok/s/card)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T = 24`** (`bs = 4`) | **TileLang Stage 4 Decode** | **`1,061.99` / `1,058.64` / `1,057.53`** | **`1.1861×`** | `26.9` \| `215.0` | `3.11%` | `2,120.6` | **`13,183`** |
| **`T = 24`** (`bs = 4`) | AscendC `DeepGEMM` (`ll=True`) | `895.39` / `891.89` / `891.13` | `1.0000×` | `31.9` \| `255.0` | `3.68%` | `2,515.1` | `15,636` |
| **`T = 192`** (`bs = 32`) | **TileLang Stage 4 Decode** | **`1,154.24` / `1,150.02` / `1,146.26`** | **`1.2248×`** | `197.8` \| `1,582.4` | `22.87%` | `2,159.0` | **`97,033`** |
| **`T = 192`** (`bs = 32`) | AscendC `DeepGEMM` (`ll=True`) | `942.42` / `941.97` / `941.65` | `1.0000×` | `242.3` \| `1,938.0` | `28.01%` | `2,644.3` | `118,843` |
| **`T = 3072`** (`bs = 512`) | **TileLang Stage 4 Decode** | **`4,556.78` / `4,534.31` / `4,513.01`** | **`1.0029×`** | **`801.6` \| `6,413.1`** | **`92.67%`** | `704.1` | **`393,261`** |
| **`T = 3072`** (`bs = 512`) | AscendC `DeepGEMM` (`ll=True`) | `4,543.41` / `4,519.56` / `4,495.84` | `1.0000×` | `804.0` \| `6,431.9` | `92.95%` | `706.2` | `394,417` |

### 3.2 Rank-0 PMU 流水利用率对照

| T | Backend | Profile (us) | `mad` | `aic_mte2` | `aic_mte1` | `aic_fix` | `aiv_vec` | `aiv_mte2` | `aiv_mte3` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | TileLang | `1,058.3` | `37.1%` | `37.5%` | `54.5%` | `17.8%` | `28.7%` | `45.1%` | `40.2%` |
| 24 | AscendC | `891.2` | `44.1%` | `46.6%` | `67.0%` | `18.9%` | `33.1%` | `48.3%` | `49.2%` |
| 192 | TileLang | `1,147.6` | `46.3%` | `50.5%` | `57.9%` | `19.2%` | `31.2%` | `47.8%` | `41.3%` |
| 192 | AscendC | `942.4` | `57.6%` | `72.5%` | `73.8%` | `20.4%` | `35.4%` | `51.4%` | `52.5%` |
| 3072 | TileLang | `4,533.8` | **`95.3%`** | `66.1%` | `50.7%` | `13.6%` | `30.6%` | `38.3%` | `31.7%` |
| 3072 | AscendC | `4,519.9` | `95.9%` | `63.8%` | `50.8%` | `14.0%` | `23.6%` | `38.2%` | `31.0%` |

---

## 4. Prefill 零回退回归验证（`E=384, K=6, T=4096, low_latency=False`）

| 指标 | 实测值 | 对标 AscendC (`4,574.12 us`) | 结论 |
| :--- | :---: | :---: | :---: |
| **E2E max / mean / min** | **`4,581.28` / `4,578.63` / `4,574.15 us`** | **`1.0016×`**（较迁移前 `4,581.67 us` 无回退） | **PASS** |
| **吞吐与 MFU** | `826.9 TFLOPS/card` (`6,615.0` 8卡), **`95.59%` MFU** | `mad = 97.6%` | **PASS** |
| **确定性校验** | `det_neq = 0, nan = 0, inf = 0, stats_ok = True` | — | **PASS** |

---

## 5. 复现命令（`8× Ascend950DT_9582`）

```bash
source /mnt/share/l30058153/cann/cann-9.3.0/set_env.sh
export LD_LIBRARY_PATH=/opt/openEuler/gcc-toolset-14/root/usr/lib64:$LD_LIBRARY_PATH
export HCCL_NPU_SOCKET_PORT_RANGE=20000-20063
export PYTHONPATH=/home/dyw/DeepGEMM-Ascend:/home/dyw/tilelang:/home/dyw/Private-ascend/mega_moe:/home/dyw/Private-ascend/mega_moe/standalone_ops:$PYTHONPATH

# 1) Decode 3 组验收测试（含 ll=True/False 逐 bit 一致性、FP32 精度、AscendC low_latency=True 对比）
python3 /home/dyw/Private-ascend/mega_moe/stage4_8card_smoke_and_bench.py \
  --experts 576 --topk 8 --shapes 24 192 3072 --routing uniform \
  --low-latency --check-ll-parity --verify-fp32 --compare-ascendc \
  --warmups 5 --iters 20

# 2) Prefill 回归校验
python3 /home/dyw/Private-ascend/mega_moe/stage4_8card_smoke_and_bench.py \
  --experts 384 --topk 6 --shapes 4096 --routing uniform \
  --warmups 5 --iters 15
```
