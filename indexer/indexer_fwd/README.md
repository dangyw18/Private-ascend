# FP8 Lightning Indexer FWD

面向 Ascend 950 / TileLang Ascend。`prefill_fwd` 用一个混合 kernel 完成打分和选索引。`decode_fwd` 先按 key 切分，用混合 kernel 写出排序键，再用一个 Vector kernel 完成整行 Top-K。两个入口内部按形状编译，同一阶段共用一套实现。

| 文件 | 职责 |
|---|---|
| [__init__.py](__init__.py) | 两个公开入口、校验、编译缓存和张量绑定 |
| [prefill.py](prefill.py) | 融合 prefill，包括物理核分配与双缓冲 |
| [decode.py](decode.py) | Decode 打分和 Top-K 两个设备 kernel |
| [selection.py](selection.py) | 两个阶段共用的 BF16 排序键、阈值选择与索引压缩 |
| [run.py](run.py) | 典型用例、精度校验和同卡对照，复用父目录的用例和 AscendC 绑定 |

## 测试规格

[FP8 FWD · BSND 测试规格与全量矩阵](TEST_SPEC.md)包含 154 例，覆盖两种 head 数、Top‑K 和量化模式，以及 Prefill、Decode、投机解码和长上下文边界。下文是当前发布入口的使用范围，运行脚本默认执行 P1–P8。

## 当前发布接口

| 参数 | Shape | dtype | 定义 |
|---|---|---|---|
| `query` | `[B,S,32,128]` | FP8 E4M3FN | Query，32 个打分 head |
| `key` | `[B,C,1,128]` | FP8 E4M3FN | 压缩 key，一个共享 head |
| `query_scale` | `[B,S,32]` | FP32 | Query 反量化比例 |
| `key_scale` | `[B,C,1]` | FP32 | Key 反量化比例 |
| `weights` | `[B,S,32]` | FP32 | Query 各 head 的打分权重 |
| `ratio` | 标量 | Python `int` | 压缩比，1 或 2 |
| `cube_cores` | 可选标量 | Python `int` | Prefill 的可见 AIC 数，默认从 Ascend 950 设备属性推导 |
| 返回值 | `[B,S,1,min(C,512)]` | INT32 | 压缩 key 索引，0-based。剩余槽位填 `-1` |

`B` 是 batch 大小，`S` 是本次 query 数量，`C` 是压缩 key 数量。输入张量连续，位于同一张 NPU。支持以下稠密形状，实测组合见性能表。

- Prefill（P1–P3）要求 `S = C × ratio` 和 `256 ≤ C ≤ 2048`，按 256 对齐。
- Decode（P4–P8）要求 `S = 1` 和 `512 ≤ C ≤ 32768`，按 512 对齐。

每个 query 的可见 key 数为 `floor((C × ratio − S + q + 1) / ratio)`。打分依次做 FP8 QK 点积、ReLU、FP32 比例与权重归约、BF16 舍入，再按阈值选择。先按 key 位置写大于阈值的索引，再按 key 位置补足等于阈值的条目。可见 key 少于输出槽位时枚举可见位置再补 `-1`。

## 运行

在仓库根目录执行。环境需有 CANN、Ascend 版 TileLang、PyTorch 和 torch_npu。对照使用设备上安装的 `aclnnQuantLightningIndexerV2`，自定义库位置用 `INDEXER_ACL_LIB`。共享卡可通过服务器的预约工具启动。

```python
from indexer.indexer_fwd import decode_fwd, prefill_fwd

prefill_indices = prefill_fwd(q, k, qs, ks, w, ratio=2)
decode_indices = decode_fwd(q_one, k_cache, qs_one, ks_cache, w_one, ratio=2)
```

```bash
source /path/to/cann/set_env.sh
ASCEND_NPU_ARCH=dav-3510 TILELANG_DEFAULT_TARGET=ascend \
  PYTHONPATH=/path/to/tilelang:${PYTHONPATH:-} \
  python -m indexer.indexer_fwd.run --device 0 \
  --output-dir ./indexer/measurements/indexer-fwd-run01
```

默认测 P1–P8。可用 `--cases P2 P3` 筛选，`--profile-repeat 0` 只测 NPU Event，`--peak-tflops` 指定 MFU 所用的设备 FP8 Cube 峰值。输出目录须为新目录，保存完整校验和耗时样本。

## 950DT 实测

2026-11-30 在同一张 Ascend950DT_9592（36 AIC / 72 AIV，CANN 9.3）运行 P1–P8。八例均通过独立 CPU Top-K 校验，与原生 AscendC 的索引逐槽一致。

| 用例 | 阶段 | B / S / C / r | TileLang Task µs | AscendC Task µs | Task 加速比 | Task MFU（TL / AC） | Event 加速比 |
|---|---|---|---:|---:|---:|---:|---:|
| P1 | prefill | 1 / 512 / 256 / 2 | 5.18 | 10.32 | 1.991× | 0.04% / 0.02% | 1.530× |
| P2 | prefill | 1 / 4096 / 2048 / 2 | 76.49 | 124.02 | 1.621× | 43.29% / 26.70% | 1.613× |
| P3 | prefill | 4 / 2048 / 2048 / 1 | 161.67 | 215.73 | 1.334× | 40.98% / 30.71% | 1.330× |
| P4 | decode | 1 / 1 / 2048 / 1 | 3.53 | 9.80 | 2.780× | 0.49% / 0.18% | 0.955× |
| P5 | decode | 16 / 1 / 2048 / 2 | 6.93 | 11.76 | 1.697× | 3.98% / 2.35% | 0.948× |
| P6 | decode | 1 / 1 / 32768 / 2 | 10.24 | 13.33 | 1.302× | 2.69% / 2.07% | 0.967× |
| P7 | decode | 1 / 1 / 32768 / 1 | 9.87 | 12.98 | 1.315× | 2.79% / 2.12% | 0.958× |
| P8 | decode | 1 / 1 / 32768 / 1 | 9.97 | 12.92 | 1.295× | 2.77% / 2.14% | 0.964× |

Task Duration 为 CANN Profiler Level0 的设备任务时长均值（5 次），TileLang decode 将两段同 stream 任务相加，分母为同卡原生 `aclnnQuantLightningIndexerV2`。Event 为预热 5 次后取 10 组 × 8 次整调用的均值，包含设备任务间的空档。两项加速比均为 AscendC 耗时 ÷ TileLang 耗时。Task MFU = 有效 QK FLOP ÷（Task Duration × 973 TFLOP/s），对可直接枚举输出的 prefill 行计 0 FLOP。它描述有效 Cube 算量占设备峰值的比例。对延迟主导的 decode，可同时看 Event，MFU 单独无法定位瓶颈。

[逐例精度、Event 和 Task 样本](../measurements/950dt-20261130T082240Z-indexer-fwd-r8/results.json) · [原始设备任务 CSV](../measurements/950dt-20261130T082240Z-indexer-fwd-r8/kernel_details.csv)
