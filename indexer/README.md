# Lightning Indexer 950PR 寄测

最终交付统一从 [indexer_fwd](indexer_fwd/README.md) 进入，包含 prefill / decode 两个入口和八例对照。下面保留各轮候选和历史寄测的运行方法。

测 FP8 稠密 QuantLightningIndexerV2。每次使用一张指定的 950PR，TileLang 与原生 ACLNN 使用同一张卡、同一批输入、同一计时器。多卡机器可用可见设备序号选择卡。950DT 的历史结果只用于参考，回传的加速比以本机原生耗时为分母。

## 运行

第十轮 Prefill 寄测直接运行以下命令。脚本从设备读取物理 Cube 核数，950PR 为 28，950DT 为 36。也可通过 `NUM_CORES=28` 或 `--r10 --cube-cores 28` 显式指定 TileLang mixed block 数。

```bash
cd indexer
bash run.sh
```

默认跑 P1–P3。P2/P3 对照 R8、KS 常驻、跳过全短组和 P3 批次轮转等候选。P1 测 R8 与跳过全短组，并为两者采集 `msprof op Memory`。使用同卡同批的 `aclnnQuantLightningIndexerV2` 做对照。选卡或指定回传目录时可以这样运行。

```bash
NUM_CORES=28 RUN_DIR=measurements/950pr-r10 \
  bash run.sh --r10 --device 0
```

回传该目录的 `results.json`、`summary.csv`、`P1/results.json`、`P2/results.json`、`P3/results.json`，以及两个 `P1-memory-*/OPPROF_*/` 下的 `Memory.csv` 和 `OpBasicInfo.csv`。异常时附 `run.log`。Task MFU 默认使用 950PR 28 Cube 的 756 TFLOP/s，P1 HBM BWU 以同次任务的主存读写计数、Task Duration 和 PR 的 1.6 TB/s 标称峰值计算。可用 `--r10 --help` 查看 `--cases`、`--peak-tflops`、`--hbm-gbps` 和其他参数。环境变量仍沿用下文。

### 历史候选测试

准备目标机的 CANN、Python 环境、PyTorch/torch_npu 和已构建的 Ascend TileLang。打包时核对的开发版本为 CANN 9.3.0 与 TileLang `3684ae6a7b9ef8031dfed16c59efe93e9de98c87`。目标为 Ascend 950 的 `dav-3510`。使用已激活的环境时，在仓库根目录执行：

```bash
bash indexer/run.sh --device 0
```

也可按实际位置指定环境。`TILELANG_ROOT` 指已构建的 TileLang 源码根目录，`PYTHON` 指相应 Python，`CANN_ENV` 指 CANN 的 `set_env.sh`。

```bash
CANN_ENV=/path/to/cann/set_env.sh TILELANG_ROOT=/path/to/tilelang \
PYTHON=/path/to/venv/bin/python RUN_DIR=./indexer/measurements/950pr-run01 \
  bash indexer/run.sh --device 0 --warmup 5 --repeat 10 --inner 8
```

- `--device` 为当前进程可见的 NPU 序号。若已设置 `ASCEND_RT_VISIBLE_DEVICES`，序号按可见列表计算。
- `--warmup 5 --repeat 10 --inner 8` 是默认值。每个样本为 8 次连续调用的事件耗时除以 8，最后对 10 个样本取算术平均，同时保存中位数与标准差。要采集 10 次单独调用，使用 `--inner 1`。
- `--cases P2 P3` 或 `--cases P6 P7 P8` 可只重跑相关场景。`--parent-only` 只测父版和原生。`--compile-only` 可检查 TileLang 构建。`--help` 列出全部参数。
- 可追加 `--variants prefill-simd-select prefill-fma prefill-fma-retile`，在 P2/P3 对照最近三种实现。使用 `--backend all` 时仍在同卡运行原生。

## 比较对象

- `parent` 是此前上过 950DT 的 TileLang 实现，包含 fused prefill、fused short decode 和分片长 decode。
- `prefill-pipeline` 只对 P2/P3 启用双缓冲。
- `packed-decode` 只对 P6–P8 启用 UINT16 排序键。默认另测 `score`、`topk` 的独立热缓存样本。主表使用两阶段的完整调用，分阶段样本可用 `--no-stage-timing` 关闭。
- `prefill-packed` 对 P2/P3 在打分时直接生成 UINT16 排序键，对比项为 `prefill-pipeline`。
- `decode-vector` 对 P6–P8 使用沿 key 维的 SIMD 打分，对比项为 `packed-decode`。两者复用同一个 Top-K kernel。
- `prefill-bounded` 按 P2/P3 每行的因果可见范围缩短打包版 Top-K 的扫描，对比项为 `prefill-packed`。
- `decode-compact16` 对 P6–P8 保留向量打分，Top-K 的索引写出改用 128 路 UINT16 SIMD，对比项为 `decode-vector`。
- `prefill-vector` 对 P2/P3 保持 `prefill-bounded` 的分块，让相邻的两个 key 向量复用 head 权重广播。
- `prefill-wide` 将上述 prefill 打分改为 4 个 query × 256 个 key 的块，对比项为 `prefill-vector`。
- `decode-wide` 对 P6–P8 把打分块由 512 key 加宽至 1024，复用 `decode-compact16` 的 Top-K。
- `prefill-simd-select` 沿用 P2 的 `prefill-wide` 和 P3 的 `prefill-vector` 打分分块，在同一段 SIMD 内完成阈值查找和 128 路索引压缩。
- `prefill-fma` 沿用 `prefill-simd-select` 的分块，打分时每个 AIV 交错处理两条 query，用 FP32 FMA 累加并复用 K scale 向量。
- `prefill-fma-retile` 沿用双 query FMA，P2 改为 8×128，P3 改为 4×128，用于隔离分块的影响。
- `prefill-core-loop36` 是 P2 的 950DT 调度候选。采用 36 个 mixed block，每个 block 循环处理原先的 query 分组。用 `--cases P2 --variants prefill-fma-retile prefill-core-loop36` 对照。
- P2 的 `prefill-pipe-store` 和 `prefill-pipe-mad` 分别验证 Vector 写回、Cube 装载的双槽流水。`prefill-pipe-both` 同时启用两项。对照为 `prefill-core-loop36`。
- `decode-simd-select` 复用 `decode-wide` 打分，仅替换 Top-K kernel 的阈值查找，和索引压缩合放在同一段 SIMD 内。
- `native` 由 `native_acl.py` 调用设备上安装的 `aclnnQuantLightningIndexerV2` 和 Metadata API。绑定使用 `libopapi_transformer.so` 与 `libnnopbase.so`。若 op API 库位于自定义位置，可设置 `INDEXER_ACL_LIB=/path/to/libopapi_transformer.so`。也可用 `--backend native` 单独跑原生或 `--backend tilelang` 单独跑 TileLang。

计时前执行逐槽原生索引对比和独立 CPU 检查，覆盖因果范围、去重、BF16 Top-K 阈值等。编译、输入构造、原生 metadata、精度检查均在计时范围外。索引逐槽不一致但 CPU 检查通过时，保留诊断时间，比较结果标为 `native_index_mismatch`。库或符号缺失、设备启动失败、精度差异会记录到输出，退出码为非零。完整比较需要设备安装与本绑定 ABI 兼容的原生 V2 实现，报告会记录加载的库路径。

| Case | B / S / C / 压缩比 | 本轮候选 |
|---|---|---|
| P1 | 1 / 512 / 256 / 2 | 父版 |
| P2 | 1 / 4096 / 2048 / 2 | prefill 双缓冲 |
| P3 | 4 / 2048 / 2048 / 1 | prefill 双缓冲 |
| P4 | 1 / 1 / 2048 / 1 | 父版 |
| P5 | 16 / 1 / 2048 / 2 | 父版 |
| P6 | 1 / 1 / 32768 / 2 | UINT16 打包 |
| P7 | 1 / 1 / 32768 / 1 | UINT16 打包，种子 448 |
| P8 | 1 / 1 / 32768 / 1 | UINT16 打包，种子 449 |

## 结果回传

默认写到 `indexer/measurements/<UTC时间>-<PID>/`。回传同一目录下两个文件。

- **`results.json`** 包含设备名、可用的核数属性、版本和源文件摘要，以及逐例精度、有效 QK FLOP、整算子和长 decode 各阶段的原始耗时样本。
- **`summary.csv`** 汇总均值、波动、精度和加速比。加速比用原生、父版或上一轮同机均值除以候选均值。

原生记录的 `schedule`、`native_li_cores` 和 `native_ld_aiv` 来自识别到的 CANN 9.3 metadata。`native_ld_aiv > 0` 表示本例存在跨核 Top-K 归并任务。未识别布局时，这些列留空。

可以把这两个文件提交到私有仓库，并发回 commit 或分支名。若执行失败，附 `run.log` 可定位 CANN 库、编译或执行错误。若结果中的设备属性未提供 Cube 核数，请附板卡型号或 `npu-smi info`，后续按实际 SKU 复算 MFU/BWU。

[950PR 回传分析与本轮优化](reports/2026-11-28-950pr-r2.md)
[原生 Prefill/Decode 路径与第三轮优化](reports/2026-11-28-950pr-r3.md)
[950PR 回传与第四轮分块优化](reports/2026-11-28-950pr-r4.md)
[950PR 回传与第五轮 SIMD Top-K](reports/2026-11-28-950pr-r5.md)
[950PR 回传与第六轮 prefill 打分优化](reports/2026-11-28-950pr-r6.md)
[950DT 36 核调度与八例复测](reports/2026-11-28-950dt-r7.md)
[950DT Prefill 搬运与计算重叠](reports/2026-11-28-950dt-r8.md)
[950DT AIV 搬运与短前缀 SIMD 对照](reports/2026-11-30-950dt-r9.md)
[950DT Prefill 60% MFU 目标与 P1 带宽复核](reports/2026-11-30-950dt-r10.md)
[950DT Prefill 四行 SIMD、P1 带宽实测与流水](reports/2026-11-30-950dt-r11.md)
