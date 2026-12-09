# TileLang Ascend Mega-MoE Stage 4 Decode（`kLowLatency=true`）8 卡验收与性能报告（`E=576, K=8`）

**测试日期**：2026-12-09  
**测试环境**：`8× Ascend 950DT`（`Ascend950DT_9582`，32 AIC / 64 AIV / card，CANN `9.3.0`，HCCL UBMEM `SymmBuffer` Direct-Mesh，同机对比 AscendC `DeepGEMM-Ascend`）  
**测试矩阵（Decode 规格）**：`H=7168, I=3072, SI=3072, E_total=576 (E_local=72/rank), K=8, Shared=1, RMSNorm=1 (eps=1e-6), clamp=7.0, routing=uniform, low_latency=True`；MTP `verify_tokens=6`, `accept_tokens=3.5`。  
- **本轮小 Batch 优化验收矩阵（`bs = 4, 16, 128`）**：**`T=24` (`bs=4`)、`T=96` (`bs=16`)、`T=768` (`bs=128`)**（目标：追平至 `>= 90%` AscendC 性能）。
- **历史基线对照（大 Batch）**：`T=192 (bs=32)`、`T=3072 (bs=512)`。
**核心交付物**：单一融合 Prefill/Decode 统一核（`1 launch / rank`）—— [tilelang_mega_moe_stage4.py](../tilelang_mega_moe_stage4.py) + [mega_moe_stage4_comm.hpp](../standalone_ops/mega_moe_stage4_comm.hpp) + [stage4_8card_smoke_and_bench.py](../stage4_8card_smoke_and_bench.py)。

---

## 1. Decode（`kLowLatency=true`）核心实现与小 Batch 追平优化

1. **100% 复用 Prefill 高性能计算核与对称内存布局**：通过 `build_mega_moe_stage4(..., low_latency: bool = False)` 与 `#define TL_S4_LOW_LATENCY` 统一 Prefill/Decode，复用 `Stage4WorkspaceLayout`、AIC `run_aic_k_loop`（`MAD_M=128/256` 双形状流水与动态 `aligned_m`）及 AIV `T.SimdVF` 计算宏。
2. **1:1 复刻 AscendC Decode 通信与调度策略**：Fast Metadata + `kRecordArrivalBit` 协议、首批 Dispatch Pull 提前触发（8 行 Burst）、`SharedLinear2` 后置与 `2 * N1_local` Lookahead、LowLatency Combine Push 7 级缓冲与 `~0ull` 完成广播。
3. **本轮小 Batch Decode 追平 AscendC 的 3 项关键优化（`bs=4` 从 `84.3% → 99.78%`）**：
   - **恢复 Decode AIV0 满血 4-stage FP4 + 2-stage NZ 流水线**：保持 TileLang 动态 UB 为 `192 KiB`（零 ACL `107000` 启动报错），在 AIV0 权重加载循环中通过 `aiv0_load_fp4_stage` + `aiv0_dequant_fp4_to_nz`（1:1 复用 `asc_loadalign_upsample_postupdate`）+ `aiv0_copy_nz_to_l1b_stage` 直接寻址全部 `256 KiB` UB（`[0..128K)` 为 `4×32K` FP4，`[128K..256K)` 为 `2×64K` NZ），消除原 `2-stage FP4` 带来的 HBM 权重预取停顿。
   - **消除 AIC `M128` 主循环 24 路分支膨胀与 ICache 压力**：将 `aic_copy_*` / `aic_load_l0a_m128` / `aic_load_l0b_and_mad_m128` 替换为基于基址的零分支算术偏移封装（`aic_copy_*_stage`、`aic_load_l0a_m128_stage`、`aic_load_l0b_and_mad_m128_stage`），同时保留 `M256` 分支以确保 14 个 L1 槽位与 4 个 L0 槽位物理布局完全连续且 Prefill 零回退。内核代码体积从 `1,998` 行（`151 KB`）缩减至 `1,076` 行（`74.7 KB`）。
   - **消除内循环栈数组访问与有符号取模**：将 `aic_stage[0..4]` 提升至循环内标量寄存器 `s_l1 / s_sf / s_l0a / s_l0b / wait_l0a`，用 `T.Select(s == 2, 0, s + 1)` 与按位 `& 3 / & 7` 替代有符号 `% 3 / % 4 / % 8`。
   - **量化收益**：`T=24 (bs=4)` 延迟从 `1,061.99 us` 降至 **`897.32 us`（`-164.67 us`，`TL/AC: 1.1861× → 1.0022×`，达到 `99.78%` AscendC）**；`T=96 (bs=16)` 达 **`926.44 us`（`99.89%` AscendC）**；`T=768 (bs=128)` 达 **`1,284.22 us`（`100.24%` AscendC，反超 AscendC）**。

---

## 2. 8 卡 Decode 精度验收结果（`E=576, K=8, low_latency=True`）

> **全部 3 组本轮验收用例（`T = 24, 96, 768`）实现全 8 卡与 AscendC `low_latency=True` 逐 Bit 零误差（`neq = 0, cos = 1.000000, rel_l2 = 0.000e+00`）**，且与 `low_latency=False` 输出逐 Bit 完全一致（`ll_parity_neq = 0`）。

| 用例 (`bs = T/6`) | `det_neq` | `nan` / `inf` | `stats_ok` | `ll_parity_neq` (`ll=T vs F`) | 跨卡 FP32 参考 (`16 tok`: `cos` / `rel_l2` / `std`) | **对拍 AscendC (`low_latency=True`)** (`neq` / `cos` / `rel_l2`) | 结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T = 24`** (`bs = 4`) | `0` | `0 / 0` | `True` | `0` | `0.999995` / `3.124e-03` / `0.9881 / 0.9880` | **`0` / `1.000000` / `0.000e+00`** | **PASS** |
| **`T = 96`** (`bs = 16`) | `0` | `0 / 0` | `True` | `0` | `0.999995` / `3.080e-03` / `0.9888 / 0.9888` | **`0` / `1.000000` / `0.000e+00`** | **PASS** |
| **`T = 768`** (`bs = 128`) | `0` | `0 / 0` | `True` | `0` | `0.999995` / `3.064e-03` / `0.9912 / 0.9912` | **`0` / `1.000000` / `0.000e+00`** | **PASS** |

---

## 3. 8 卡 Decode 性能、PMU 与真实硬件 HBM BWU 对比

### 3.1 延迟、吞吐、MFU 与 Decode 有效生成速率（`bench_msprof`, 5 warmups / 20 iters）

| Decode Shape (`E=576, K=8, H=7168, I=3072`) | 实现版本 | **E2E max / mean / min (us)** | **TL / AC 比值** | **相对 AscendC 性能 (`AC/TL`)** | 吞吐 (`TFLOPS/card \| 8卡`) | **Cube MFU (`@FP8 865T`)** | **Decode 有效吞吐 (`bs×3.5/lat`, tok/s/card)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T = 24`** (`bs = 4`) | **TileLang Stage 4 Decode** | **`897.32` / `894.26` / `893.60`** | **`1.0022×`** | **`99.78%`** | `31.80` \| `254.4` | `3.68%` | **`15,602`** |
| **`T = 24`** (`bs = 4`) | AscendC `DeepGEMM` (`ll=True`) | `895.30` / `892.28` / `891.46` | `1.0000×` | `100.00%` | `31.88` \| `255.0` | `3.69%` | `15,637` |
| **`T = 96`** (`bs = 16`) | **TileLang Stage 4 Decode** | **`926.44` / `925.97` / `925.69`** | **`1.0011×`** | **`99.89%`** | `123.22` \| `985.7` | `14.25%` | **`60,447`** |
| **`T = 96`** (`bs = 16`) | AscendC `DeepGEMM` (`ll=True`) | `925.40` / `925.19` / `924.86` | `1.0000×` | `100.00%` | `123.35` \| `986.8` | `14.26%` | `60,514` |
| **`T = 768`** (`bs = 128`) | **TileLang Stage 4 Decode** | **`1,284.22` / `1,273.57` / `1,264.99`** | **`0.9976×`** | **`100.24%`** | **`711.11`** \| `5,688.9` | **`82.21%`** | **`348,850`** |
| **`T = 768`** (`bs = 128`) | AscendC `DeepGEMM` (`ll=True`) | `1,287.36` / `1,280.05` / `1,271.04` | `1.0000×` | `100.00%` | `709.37` \| `5,675.0` | `82.01%` | `347,999` |
| *`T = 3072`* (*`bs = 512`, 历史基线*) | *TileLang Stage 4 Decode* | *`4,556.78` / `4,534.31` / `4,513.01`* | *`1.0029×`* | *`99.71%`* | *`801.6` \| `6,413.1`* | *`92.67%`* | *`393,261`* |
| *`T = 3072`* (*`bs = 512`, 历史基线*) | *AscendC `DeepGEMM` (`ll=True`)* | *`4,543.41` / `4,519.56` / `4,495.84`* | *`1.0000×`* | *`100.00%`* | *`804.0` \| `6,431.9`* | *`92.95%`* | *`394,417`* |

### 3.2 真实硬件 HBM 带宽与 BWU（`msprof --aic-metrics=Memory`, 8 卡 × 20 稳态轮次均值）

> **BWU 核算口径**：采集 `msprof --aic-metrics=Memory` 硬件 `0x422 (Main Read) + 0x423 (Main Write)` 计数器（128 B/事件），汇总每卡 20 次稳态运行的十进制 `GB` 均值，除以 8 卡中最慢卡的 `msprof` 稳态均值耗时（`Max us`）得到真实 HBM 带宽，并分别对比 `4,000 GB/s`（十进制 `4 TB/s`）与 `4,096 GB/s`（二进制 `4 TiB/s`）峰值。

| T (`bs`) | 后端 | Main Read (GB) | Main Write (GB) | Total HW Bytes (GB) | `msprof` 稳态 Max (us) | **真实 HBM 带宽 (GB/s)** | **BWU (`@4,000 GB/s`)** | **BWU (`@4,096 GB/s`)** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `24` (`4`) | **TileLang** | `2.5355` | `0.0104` | `2.5459` | `896.82` | **`2,838.76`** | **`70.97%`** | **`69.31%`** |
| `24` (`4`) | AscendC | `2.5387` | `0.0104` | `2.5491` | `896.29` | `2,844.04` | `71.10%` | `69.43%` |
| `96` (`16`) | **TileLang** | `2.9076` | `0.0357` | `2.9433` | `927.03` | **`3,174.92`** | **`79.37%`** | **`77.51%`** |
| `96` (`16`) | AscendC | `2.9109` | `0.0357` | `2.9466` | `925.98` | `3,182.11` | `79.55%` | `77.69%` |
| `768` (`128`) | **TileLang** | `4.9591` | `0.2713` | `5.2303` | `1,282.13` | **`4,079.40`** | **`101.98%`** | **`99.59%`** |
| `768` (`128`) | AscendC | `4.9633` | `0.2712` | `5.2345` | `1,279.74` | `4,090.29` | `102.26%` | `99.86%` |

*(注：`T=768` 下双向并发与 L2/HBM 突发使十进制带宽略超 `4,000 GB/s`，`4,096 GB/s` 口径下 TileLang 与 AscendC 均贴近 `99.6%–99.9%` 理论极限。)*

### 3.3 Rank-0 PMU 流水利用率对照

| T | Backend | Profile (us) | `mad` | `aic_mte2` | `aic_mte1` | `aic_fix` | `aiv_vec` | `aiv_mte2` | `aiv_mte3` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | **TileLang** | `893.71` | `43.98%` | `46.61%` | `66.80%` | `19.11%` | `33.27%` | `48.19%` | `49.10%` |
| 24 | AscendC | `891.91` | `44.08%` | `46.40%` | `66.91%` | `18.99%` | `33.10%` | `48.23%` | `49.16%` |
| 96 | **TileLang** | `925.69` | `47.79%` | `59.45%` | `70.86%` | `20.61%` | `35.52%` | `50.12%` | `51.05%` |
| 96 | AscendC | `925.10` | `47.82%` | `59.06%` | `70.89%` | `20.32%` | `34.51%` | `50.15%` | `51.11%` |
| 768 | **TileLang** | `1,284.22` | **`92.06%`** | `84.61%` | `68.95%` | `22.03%` | `39.12%` | `54.43%` | `46.95%` |
| 768 | AscendC | `1,287.36` | `91.62%` | `83.43%` | `68.48%` | `21.89%` | `32.85%` | `54.27%` | `46.53%` |

---

## 4. Prefill 零回退回归验证（`E=384, K=6, T=4096, low_latency=False`）

| 指标 | 实测值 | 对标 AscendC (`4,574.35 us` max / `4,569.95 us` mean) | 结论 |
| :--- | :---: | :---: | :---: |
| **E2E max / mean / min** | **`4,582.75` / `4,578.68` / `4,573.76 us`** | **`1.0018×`**（较优化前 `4,581.28 us` 无回退） | **PASS** |
| **吞吐与 MFU** | `826.6 TFLOPS/card`, **`95.56%` MFU** | — | **PASS** |
| **精度与确定性** | `det_neq = 0, nan = 0, inf = 0, stats_ok = True` | **`neq = 0, cos = 1.000000, rel_l2 = 0.000e+00`** | **PASS** |

---

## 5. 复现命令（`8× Ascend950DT_9582`）

```bash
source /mnt/share/l30058153/cann/cann-9.3.0/set_env.sh
export LD_LIBRARY_PATH=/opt/openEuler/gcc-toolset-14/root/usr/lib64:$LD_LIBRARY_PATH
export HCCL_NPU_SOCKET_PORT_RANGE=20000-20063
export PYTHONPATH=/home/dyw/DeepGEMM-Ascend:/home/dyw/tilelang:/home/dyw/Private-ascend/mega_moe:/home/dyw/Private-ascend/mega_moe/standalone_ops:$PYTHONPATH

# 1) Decode 3 组验收测试（bs=4, 16, 128 -> T=24, 96, 768，含 ll=True/False 逐 bit 一致性、FP32 精度、AscendC low_latency=True 对比）
python3 /home/dyw/Private-ascend/mega_moe/stage4_8card_smoke_and_bench.py \
  --experts 576 --topk 8 --shapes 24 96 768 --routing uniform \
  --low-latency --check-ll-parity --verify-fp32 --compare-ascendc \
  --warmups 5 --iters 20

# 2) Prefill 回归校验
python3 /home/dyw/Private-ascend/mega_moe/stage4_8card_smoke_and_bench.py \
  --experts 384 --topk 6 --shapes 4096 --routing uniform \
  --compare-ascendc --warmups 5 --iters 15
```
