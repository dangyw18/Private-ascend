# TileLang Stage 4 Mega-MoE — Round-2 优化对比测试套件 (`EP64, T=96`)

本目录为独立自包含的 EP64 Decode（`T=96, E=576, K=8, H=7168, I=3072, SH=1`）10 路 A/B 测试套件，基于 `5eb3277`（`206.87 µs`）基线叠加测试 **7 种单因素优化策略** 与 **2 个协同集成版本**。

## 目录内容

| 文件 | 说明 |
|---|---|
| `tilelang_mega_moe_stage4.py` | Stage 4 算子定义（默认开启 `V4` 优化，并提供 7 项 Round-2 单因素开关） |
| `standalone_ops/mega_moe_stage4_comm.hpp` | 设备端 AIC / AIV0 / AIV1 通信与调度内核实现 |
| `standalone_ops/tl_urma_channels.cpp` | HCOMM UBC_CTP (URMA) 通道初始化动态库源码 |
| `bench_round2.py` | 8 机 64 卡 8 路 A/B 评测主脚本（自动校验 bit-exact、FP32 cosine 与 `msprof` 耗时） |
| `run_round2.sh` | 8 机启动脚本（支持环境变量配置网卡、Master IP 与 `NODE_RANK`） |
| `bench_ep64_stage4.py` / `stage4_ep64_proxy_bench.py` / `test_stage4_glm_sglang_parity.py` | 分布式初始化、造数、`msprof` 计时与 FP32 精度校验依赖 |

## 10 路测试版本说明

| 版本名 | 瞄准阶段 | 优化内容 |
|---|---|---|
| `V0_Cur_5eb3277` | 基线 | 已合入 `main` 的 `V4` 版本（`206.87 µs`） |
| `M1_MetaSendFirst` | Metadata | 复用态下全 16 Warp 并行扫描 + UB 缓存 `topk_weights` |
| `M2_MetaEarlyPull` | Metadata + Dispatch | `core 0/1` 优先聚合 `recv_count` 并提前发布 `kMetadataPrefixesReady` 唤醒 Dispatch Pull |
| `D1_HybridUrmaDisp` | Dispatch（混合 UBMEM+URMA） | `AIV1` 利用 metadata 空窗非阻塞 URMA 预推 Block 0/1 跨机输入，未命中零等待回退 UBMEM |
| `D2_DispOooFirstWave` | Dispatch | 首波 Block 0/1 按到达顺序（Out-of-Order）就绪先拉，消除队头阻塞 |
| `C1_UrmaEagerFlush` | Combine Push (URMA) | 单次排空整块（`kPushRowsPerCall=8`）并在块末立即 `jetty.submit(false)` 提前敲门铃 |
| `F1_Aiv1EarlyPreRed` | Final Reduce | `epilogue_done` 后将无锁静态 Pre-Reduce 扩展到 `AIV1` |
| `S1_Lookahead1_OnV4` | Scheduler | 在 `V4` 上验证 `G1 lookahead 2 -> 1` |
| **`K1_Combo_SafeAll`** | **协同集成（稳健全集）** | `M1 + M2 + D2_DispOoo + C1_UrmaEager + F1_Aiv1PreRed`（零额外显存） |
| **`K2_Combo_FullUrmaLA1`** | **协同集成（激进重叠）** | `M1 + M2 + D1_HybridUrmaDisp + C1_UrmaEager + F1_Aiv1PreRed + S1_Lookahead1` |

## 在新机器上的运行方法

### 1. 准备权限（只需在共享目录或节点执行一次）
```bash
cd /path/to/test-moe-8tests
sed -i 's/\r$//' run_round2.sh && chmod +x run_round2.sh
```

### 2. 8 机同时运行（在 8 台机器各自的容器内执行）
- **A5 DT Pod 8 机环境**（`141.61.141.{14,18,22,26,54,58,62,66}`）与 **B09 8 机环境**（`172.27.9.101..108`）：`run_round2.sh` 已内置自动识别本机 IP、网卡与 `NODE_RANK`，直接一行运行即可：
  ```bash
  cd /path/to/test-moe-8tests && bash ./run_round2.sh --warmups 3 --tests 8
  ```
- **若为其他 8 机环境**（或管理网与 HCCL 业务网不同），请显式指定各节点的 `NODE_RANK`（0~7）、`MASTER_ADDR`、`HCCL_SOCKET_IFNAME` 与 `HCCL_IF_IP`：
  ```bash
  NODE_RANK=<0..7> MASTER_ADDR=<node0_ip> MASTER_PORT=29885 \
  HCCL_SOCKET_IFNAME=<nic_name> HCCL_IF_IP=<local_ip> \
  bash ./run_round2.sh --warmups 3 --tests 8
  ```
- **仅测指定版本**（加快筛选）：
  ```bash
  bash ./run_round2.sh --warmups 3 --tests 8 \
    --variants V0_Cur_5eb3277,M2_MetaEarlyPull,D1_HybridUrmaDisp,C1_UrmaEagerFlush,F1_Aiv1EarlyPreRed
  ```

### 3. 查看结果
```bash
cat ./out/summary.txt
```
