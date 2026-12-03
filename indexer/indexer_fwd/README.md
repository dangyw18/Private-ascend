# FP8 Lightning Indexer FWD

面向 Ascend 950（950PR 28 AIC / 950DT 36 AIC）与 TileLang Ascend。各算子路径独立拆分为零冗余、Clean Code 模块，支持独立测试与同卡 AscendC 对照。

| 文件 | 职责 |
|---|---|
| [__init__.py](__init__.py) | 公开入口（`prefill_fwd`、`prefill_fast_fp16_fwd`、`prefill_scale_fp8_fwd`、`decode_fwd`、`raw_indexer_fwd`）、张量校验与编译缓存 |
| [prefill.py](prefill.py) | 严格 FP32 融合 Prefill（QM1，`bad_cpu=0`，纯 AutoSchedule） |
| [prefill_fast_fp16.py](prefill_fast_fp16.py) | 快速 FP16 融合 Prefill（QM1，`tile=256`，4 级流水，自动兼容 FIXPIPE 随路 ReLU / AIV `vrelu`） |
| [prefill_scale_fp8.py](prefill_scale_fp8.py) | 严格 FP32 MXFP8 融合 Prefill（QM3，E8M0 块级缩放 + 硬件 `T.gemm_blockscaled`） |
| [decode.py](decode.py) | 单 Kernel L2 融合 Decode（QM1，36/28-AIC 连续 Split-K + 核间全局屏障 + 两级并行 Top-K） |
| [selection.py](selection.py) | 共用的 BF16 保序键打包、`chistv2` 基数阈值查找与双行交错压缩宏 |
| [raw.py](raw.py) | 极简参考基线（统一支持 Prefill/Decode，零手工流水，对照优化收益） |
| [bench_950pr.py](bench_950pr.py) | 950PR/950DT 全量测试与性能评测脚本（精度校验 + 同卡 AscendC + Level0 MFU/BWU + `summary.md/csv`） |
| [run.sh](run.sh) | 28 核 950PR 一键全量测试入口，自动保存结果至 `indexer/performances/` |
| [run.py](run.py) | P1–P8 精简对照脚本 |

## 测试规格

[FP8 FWD · BSND 测试规格与全量矩阵](TEST_SPEC.md)包含 154 例。当前发布入口覆盖稠密 BSND 规格：

| 入口 | 量化模式 | `query_scale` / `key_scale` | 支持形状范围 | 精度特征 |
|---|---|---|---|---|
| `prefill_fwd` | QM1（FP32） | `[B,S,32]` / `[B,C,1]` FP32 | `S = C × ratio`，`256 ≤ C ≤ 2048`（256 对齐） | 严格 FP32（`bad_cpu=0`） |
| `prefill_fast_fp16_fwd` | QM1（FP32） | `[B,S,32]` / `[B,C,1]` FP32 | `S = C × ratio`，`512 ≤ C ≤ 2048`（256 对齐） | 快速 FP16（`Recall@512 ≥ 99.93%`） |
| `prefill_scale_fp8_fwd` | QM3（MXFP8） | `[B,S,32,2,2]` / `[B,C,1,2,2]` E8M0 (`uint8`) | `S = C × ratio`，`256 ≤ C ≤ 2048`（256 对齐） | 严格 FP32（`bad_cpu=0`） |
| `decode_fwd` | QM1（FP32） | `[B,1,32]` / `[B,C,1]` FP32 | `S = 1`，`512 ≤ C ≤ 32768`（512 对齐） | 严格 FP32（`bad_cpu=0`） |

## 28 核 950PR 一键全量测试

在仓库根目录直接运行即可完成 `decode`、`prefill`、`prefill_fast_fp16`、`prefill_scale_fp8` 四个算子的并行 CPU 预编译、精度校验、同卡 AscendC 对照与 CANN Profiler Level0 性能测试：

```bash
bash indexer/indexer_fwd/run.sh
```

常用环境变量覆盖（按需指定）：

```bash
CANN_ENV=/path/to/cann/set_env.sh \
TILELANG_ROOT=/path/to/tilelang \
PYTHON=/path/to/python \
DEVICE=0 NUM_CORES=28 PEAK_TFLOPS=756 HBM_GBPS=1600 \
OPERATORS="decode prefill prefill_fast_fp16 prefill_scale_fp8" \
  bash indexer/indexer_fwd/run.sh
```

测试结果自动保存至 `indexer/performances/950pr-<UTC时间戳>/`（同时同步至 `indexer/performances/latest_summary.md` 与 `latest_summary.csv`）：
- **`summary.md` / `summary.csv`**：包含 `operator`、`case`、`shape(B,S,C,r)`、`accuracy(pass/fail)`、`task_duration(us)`、`ascendc_duration(us)`、`ascendc_speedup`、`perf_pct(MFU/BWU)`。
- **`results.json`**：完整设备属性、Git Commit、精度细节及 Level0 原始任务耗时样本。

## Python 调用示例

```python
from indexer.indexer_fwd import (
    decode_fwd,
    prefill_fast_fp16_fwd,
    prefill_fwd,
    prefill_scale_fp8_fwd,
)

idx_pf = prefill_fwd(q, k, qs, ks, w, ratio=2)
idx_pf_f16 = prefill_fast_fp16_fwd(q, k, qs, ks, w, ratio=2)
idx_pf_mx = prefill_scale_fp8_fwd(q, k, qs_e8m0, ks_e8m0, w, ratio=2)
idx_dec = decode_fwd(q_one, k_cache, qs_one, ks_cache, w_one, ratio=2)
```
