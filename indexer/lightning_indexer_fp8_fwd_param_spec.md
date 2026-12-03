# Lightning Indexer FP8（fwd · BSND）

## 计算属性

- `num_heads_q`：静态，取值为 `32`（DeepSeek-V4.1）或 `64`（DeepSeek-V3.2）。
- `num_heads_kv`：静态，取值为 `1`。
- `head_dim`：静态，取值为 `128`。
- `topk`：静态，需满足 `topk % 64 == 0`，工业场景取值为 `512`（DeepSeek-V4.1）或 `2048`（DeepSeek-V3.2）。
- `quant_mode`：静态，取值为 `1`（Per-Token-Head，scale 为 `FP32`）或 `3`（MXFP8 per-32 块缩放，scale 为 `FP8 E8M0`）。
- `cmp_ratio`：静态，KV 压缩倍率，取值为 `1` 或 `2`。
- `causal`：静态，取值为 `True`（Right-Down 因果掩码，第 `q` 条 query 可见 `floor((sk * cmp_ratio - sq + q + 1) / cmp_ratio)` 个 key）。
- `B`（`batch_size`）：动态，无整除约束。Prefill `[1~16]`，Decode `[1~256]`。
- `sq`：动态，无整除约束。Prefill `[1~64k]`，Decode 为 `1`（投机解码 `[1~16]`）。
- `sk`：动态，无整除约束。`[1~128k]`。

## 输入

1. `Q`：shape 为 `[B, sq, num_heads_q, 128]`，dtype 为 `FP8 E4M3FN`。
2. `K`：shape 为 `[B, sk, 1, 128]`，dtype 为 `FP8 E4M3FN`。
3. `W`：shape 为 `[B, sq, num_heads_q]`，dtype 为 `FP32`。
4. `Q_scale`：
   - `quant_mode == 1`：shape 为 `[B, sq, num_heads_q]`，dtype 为 `FP32`。
   - `quant_mode == 3`：shape 为 `[B, sq, num_heads_q, 2, 2]`（沿 `head_dim` 每 32 元素一组），dtype 为 `FP8 E8M0`。
5. `K_scale`：
   - `quant_mode == 1`：shape 为 `[B, sk, 1]`，dtype 为 `FP32`。
   - `quant_mode == 3`：shape 为 `[B, sk, 1, 2, 2]`（沿 `head_dim` 每 32 元素一组），dtype 为 `FP8 E8M0`。

## 输出

1. `Indices`：shape 为 `[B, sq, 1, topk]`（当 `sk < topk` 时可为 `[B, sq, 1, min(sk, topk)]`），dtype 为 `INT32`（无效索引为 `-1`）。
