# TileLang Stage 4 Mega-MoE（Ascend 950DT）快速接手指南

> **倉庫**：`https://github.com/voidLitchi/tilelang.git`  
> **兩個分支分工**：
> - **`feat/mega-moe-stage4-clean`（入網精簡版）**：僅保留框架接入所需的 3 個執行期核心檔 + `demo_stage4.py` + 接入 `README.md`（基於最優穩定版 **`E2`**）。
> - **`feat/mega-moe`（開發、泛化驗證與流水分析版）**：包含全部單機/8 機驗證腳本、21 變體 EP64 基準、v4 指令級流水採集與完整歷史文檔。

---

## 一、當前基線與推薦配置

- **目標硬體與主規格**：8 機 × 8 卡（EP64）32-AIC Ascend 950DT，`E=576 (E_local=9), K=8, SH=1, H=7168, I=3072, T=96 (B=16, s=6)`。
- **推薦生產配置（`E2`）**：`low_latency=True, combine_urma=True, use_sentinel_combine=True, dispatch_urma=True, dispatch_urma_experts=2`（SGLang 語義另開 `has_rms_norm=False, soft_clamp=True, shared_routed_post_scale=2.5`）。
- **最新真實 64 卡實測（慢網段 8×8 集群，全部 `det=0, nan=0, neq=0`）**：
  - `T=96`（RMSNorm）：**`210.28 us` max / `205.98 us` mean**（`aic_mad = 73.4%`）
  - `T=96`（SGLang+GLM）：**`208.47 us` max / `204.02 us` mean**
  - `T=96 skew (p=1.1)`：**`252.58 us`**；`T=192`：**`376.12 us`**
  - 對比凍結 B09 AscendC URMA（`220.83 max / 212.07 mean`）領先 **`10.5 ~ 12.4 us`**。

---

## 二、核心測試與流水採集速查（全部在 `feat/mega-moe` 執行）

執行前建議在所有節點先設定**節點本地大空間暫存目錄**（避開共享 NFS `SIGBUS` 與 `/tmp` 空間不足）：

```bash
export TILELANG_CACHE_DIR=/home/$USER/tl_local_cache
export TMPDIR=/home/$USER/tl_local_tmp
mkdir -p "$TILELANG_CACHE_DIR" "$TMPDIR"
```

### 1. 單機 8 卡快速精度回歸與泛化驗證

```bash
# (A) GLM soft_clamp / SGLang post_scale / masked(-1) 專項精度回歸
python3 examples/ascend/mega_moe/test_stage4_glm_sglang_parity.py \
  --world-size 8 --num-experts 72 --port 29741

# (B) 通用 Shape / 規格泛化冒煙與 AscendC 對拍（可自由改 --hidden/--intermediate/--experts/--topk/--shared/--shapes）
#     加 --skip-bench 可只跑精度校驗，加速泛化矩陣遍歷
python3 examples/ascend/mega_moe/stage4_8card_smoke_and_bench.py \
  --world-size 8 --experts 72 --topk 8 --shared 1 \
  --hidden 7168 --intermediate 3072 \
  --shapes 4 16 24 96 192 --routing uniform \
  --low-latency --check-ll-parity --verify-fp32 --compare-ascendc

# (C) Prefill (low_latency=False) 8 卡驗證
python3 examples/ascend/mega_moe/stage4_8card_smoke_and_bench.py \
  --world-size 8 --experts 384 --topk 6 --shared 1 \
  --hidden 7168 --intermediate 3072 \
  --shapes 2048 4096 8192 --routing uniform --verify-fp32 --compare-ascendc
```

### 2. 8 機 64 卡 EP64 全套精度、消融與性能基準

```bash
# 步驟 1：Node 0 上 10 秒環境自檢（不佔 NPU）
bash examples/ascend/mega_moe/run_ep64_node.sh --check

# 步驟 2（可選）：各節點先離線預編譯，減少 8 機佔卡等待
bash examples/ascend/mega_moe/run_ep64_node.sh --precompile

# 步驟 3：8 台容器內同時執行（僅 NODE_RANK=0..7 不同；有 URMA 版 DeepGEMM 可加 DEEP_GEMM_PATH=...）
NODE_RANK=0 MASTER_ADDR=<Node0_IP> bash examples/ascend/mega_moe/run_ep64_node.sh
# 加速選項：EXTRA_ARGS="--no-t192" 或 EXTRA_ARGS="--skip-ascendc"
```

- 結果位於 Node 0：`examples/ascend/mega_moe/ep64_out/{ep64_summary.md, ep64_results.json, ep64_node0.log}`。
- 有節點間免密 SSH 時，可用 `examples/ascend/mega_moe/launch_ep64_cluster.sh` 從宿主機一條指令拉起全部 8 機。

### 3. 指令單元級流水採集（v4 Profiler：Perfetto + 輕量 CSV）

```bash
# (A) 8 機 64 卡採集（--sync-mode 0 零額外同步真實重疊態，實測開銷僅 +4.6%、det=0/neq=0）
NODE_RANK=0 MASTER_ADDR=<Node0_IP> bash examples/ascend/mega_moe/run_inst_prof.sh \
  --sync-mode 0 --tokens 96 --mode uniform \
  --dispatch-urma --dispatch-urma-experts 2 --compare-unprof
# 若測 SGLang+GLM 或 Skew，追加：--sglang / --mode skew

# (B) 單機 8 卡快速驗證採集（單機無多機 URMA 鏈路，須加 --no-combine-urma）
NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 bash examples/ascend/mega_moe/run_inst_prof.sh \
  --sync-mode 0 --tokens 96 --mode uniform --no-combine-urma --compare-unprof

# (C) 零 NPU 離線重分析（對已有 prof_dumps/ 重畫指定 rank 的 Perfetto JSON 或導出完整事件）
python3 examples/ascend/mega_moe/analyze_mega_moe_inst_profile.py \
  --in-dir examples/ascend/mega_moe/inst_prof_v4_overlap/prof_dumps \
  --trace-ranks 0,21
```

- 產出位於 `examples/ascend/mega_moe/inst_prof_v4_overlap/`：
  - `analysis/summary.txt` + 4 份 `analysis/*.csv`（合計 `< 30 KB`，內網可直接導出，已包含 AIV1 細粒度等待標籤 `aiv1_idle[...]` 與 64 卡逐卡極差）。
  - `analysis/chrome_trace_r0_slowest.json`（可直接拖入 https://ui.perfetto.dev 查看）。
  - `prof_dumps/rank_*_prof.bin`（原始 64 卡硬體時間戳 dump，建議保留供離線深挖）。

### 4. 多機實戰必知排錯

- **單機 8 卡勿開 `--combine-urma`**：HCOMM UBC_CTP (URMA) 需跨機鏈路（`>= 2` hosts），單機請用 `--no-combine-urma`。
- **異常退出後的完整殘留清理**（8 台容器各跑一次，避免埠口佔用或 NPU 記憶體洩漏）：
  ```bash
  pkill -9 -f "bench_ep64_stage4\.py|bench_ep64_inst_prof\.py|run_ep64_node\.sh|run_inst_prof\.sh|msprof" || true
  npu-smi info
  ```

---

## 三、入網與泛化驗證關鍵注意事項（對標 DeepGEMM-Ascend）

1. **`output (y)` 介面**：目前僅支援 **`BF16`**（不支援 `FP32` 輸出/`rms_weight`），且 `kernel` 靜態綁定形狀 `(cap, hidden)`；當執行期 `T < cap` 或 `T = 0` 時，外圍需複用 `[cap, H]` 緩衝再取 `out[:T]`。
2. **`SymmBuffer` 佈局與額外開銷**：偏移與 `deep_gemm.SymmBuffer` 不同（含雙 bank Combine 與可選 3-bank Dispatch URMA）；EP64 `cap=96` 下 `E0=339.7 MB`（比 DeepGEMM 小 21 MB）、`E2=482.3 MB`（`+121.6 MB`）。另需傳入 `peer_offsets`（512 B）與非可選 `rms_weight` / `cum_stats` / `urma_rows` 佔位張量。
3. **泛化已知限制**：
   - 僅支援 32-AIC 950DT；`combine_urma` 支援 `EP ∈ {8,16,32,64}`；`dispatch_urma=True` 支援 `EP <= 64` 且 `H <= 8192`（`H >= 9728` AIV1 UB 溢出）。
   - **已知待修 Bug（`SH=2`）**：當前 `SH=1` 驗證通過，但 `num_shared_experts == 2` 時 Shared Linear2 K 維寫死為 `I` 而非 `2*I`，泛化到 `SH=2` 前需先修復。
   - `SH=0` 時 `kernel` 仍要求傳入全尺寸 Shared 權重佔位張量；`soft_clamp=True` 時 `activation_clamp` 必為有限正數。

---

## 四、分支內詳細文檔索引

| 文檔路徑（相對於倉庫根目錄） | 所屬分支 | 內容說明 |
| :--- | :---: | :--- |
| `examples/ascend/mega_moe/TESTING_AND_PROFILING_GUIDE.md` | `feat/mega-moe` | **最完整操作手冊**：全部驗證腳本參數、泛化驗證示例、v4 流水採集/解讀與排錯 |
| `examples/ascend/mega_moe/EP64_RUN_GUIDE.md` | `feat/mega-moe` | 8 機 64 卡 EP64 實測 4 步極簡操作指南 |
| `examples/ascend/mega_moe/README.md` | `feat/mega-moe` | 目錄結構、算子計算與通信流程圖、單機歷史 Prefill/Decode 基準 |
| `examples/ascend/mega_moe/docs/HANDOFF_MEGA_MOE_STAGE4.md` | `feat/mega-moe` | 優化歷程總結（正向優化 + 已證偽負優化方向）、160 us Roofline 物理上限分析與後續路線圖 |
| `examples/ascend/mega_moe/docs/mega_moe_stage4_flowchart.md` | `feat/mega-moe` | Stage 4 Prefill / Decode 詳細算子流程圖（區分 AIC / AIV / 通信） |
| `examples/ascend/mega_moe/docs/container_migration_and_multinode_guide.md` | `feat/mega-moe` | Ascend 950 容器遷移與多機測試環境佈署指南 |
| `examples/ascend/mega_moe/README.md` + `demo_stage4.py` | `feat/mega-moe-stage4-clean` | 框架入網最小精簡版接入指南與最小 Demo |
