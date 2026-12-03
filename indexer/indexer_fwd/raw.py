"""Minimal Ascend FP8 Lightning Indexer (reference baseline inspired by deepseek_v32)."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch


def raw_logits_kernel(batch, rows, keys, launch_blocks=36):
    """Minimal Ascend kernel: plain GEMM + ReLU + weighted head sum -> BF16 logits.

    No manual pipelining, no multi-buffering, no L2 hints, no snake scheduling,
    no paired-head unrolling, and no on-chip radix Top-K.
    """
    total_rows = batch * rows
    grid = min(launch_blocks, total_rows)
    tile = 128
    half = 64

    @T.prim_func
    def main(
        Q: T.Tensor((total_rows * 32, 128), "float8_e4m3fn"),
        K: T.Tensor((batch * keys, 128), "float8_e4m3fn"),
        QS: T.Tensor((total_rows, 32), "float32"),
        KS: T.Tensor((batch * keys,), "float32"),
        W: T.Tensor((total_rows, 32), "float32"),
        Logits: T.Tensor((batch, rows, keys), "bfloat16"),
    ):
        with T.MixedKernel(grid) as (block, sid):
            q_l1 = T.alloc_l1((32, 128), "float8_e4m3fn")
            q_l0 = T.alloc_l0a((32, 128), "float8_e4m3fn")
            k_l1 = T.alloc_l1((tile, 128), "float8_e4m3fn")
            k_l0 = T.alloc_l0b((tile, 128), "float8_e4m3fn")
            prod = T.alloc_l0c((32, tile), "float32")
            dots = T.alloc_shared((32, half), "float32")
            qs_ub = T.alloc_shared((64,), "float32")
            w_ub = T.alloc_shared((64,), "float32")
            fac_ub = T.alloc_shared((32,), "float32")
            ks_ub = T.alloc_shared((half,), "float32")
            out_ub = T.alloc_shared((half,), "bfloat16")

            for r_idx in T.serial(block, total_rows, grid):
                b = r_idx // rows
                lr = r_idx % rows
                T.copy(Q[r_idx * 32, 0], q_l1)
                T.copy(q_l1, q_l0)
                T.copy(QS[r_idx, 0], qs_ub[:32])
                T.copy(W[r_idx, 0], w_ub[:32])
                with T.SimdVF():
                    m_h = T.simd.pset(32, "PAT_VL32")
                    fac = T.simd.vmul(
                        T.simd.vld(qs_ub[0], "NORM"),
                        T.simd.vld(w_ub[0], "NORM"),
                        m_h,
                    )
                    T.simd.vsts(fac_ub[0], fac, m_h, "NORM_B32")

                for part in T.serial(keys // tile):
                    col = part * tile
                    subcol = col + sid * half
                    T.copy(K[b * keys + col, 0], k_l1)
                    T.copy(k_l1, k_l0)
                    T.gemm(q_l0, k_l0, prod, transpose_B=True, clear_accum=True)
                    T.dual_copy(prod, dots)
                    T.copy(KS[b * keys + subcol], ks_ub)
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        acc = T.simd.alloc_var("float32")
                        acc = T.simd.vdup(T.float32(0), "float32", m32)
                        for h in T.serial(32):
                            d = T.simd.vrelu(T.simd.vld(dots[h, 0], "NORM"), m32)
                            w_h = T.simd.vld(fac_ub[h], "BRC_B32")
                            T.simd.vmula(acc, d, w_h, m32)
                        score = T.simd.vmul(acc, T.simd.vld(ks_ub[0], "NORM"), m32)
                        bf16 = T.simd.vcvt(score, "bfloat16", sat=False)
                        T.simd.vsts(out_ub[0], bf16, m32, "PK_B32")
                    T.copy(out_ub, Logits[b, lr, subcol : subcol + half])

    return main


@lru_cache(maxsize=64)
def _compile_raw(batch, rows, keys, launch_blocks, device):
    with torch.npu.device(device):
        return tilelang.compile(raw_logits_kernel(batch, rows, keys, launch_blocks), target="ascend")


def raw_indexer_fwd(query, key, query_scale, key_scale, weights, *, ratio, cube_cores=36):
    """Unified minimal Prefill & Decode entry point: TileLang BF16 logits + causal mask + torch.topk."""
    batch = query.shape[0]
    rows = query.shape[1]
    keys = key.shape[1]
    top = min(keys, 512)
    kernel = _compile_raw(batch, rows, keys, cube_cores, query.device)
    logits = torch.empty((batch, rows, keys), device=query.device, dtype=torch.bfloat16)
    kernel(
        query.view(-1, 128),
        key.view(-1, 128),
        query_scale.view(-1, 32),
        key_scale.view(-1),
        weights.view(-1, 32),
        logits,
    )
    lengths = (keys * ratio - rows + torch.arange(rows, device=query.device) + 1) // ratio
    pos = torch.arange(keys, device=query.device)[None, :]
    masked = logits.masked_fill((pos >= lengths[:, None])[None, :, :], float("-inf"))
    idx = torch.topk(masked, top, dim=-1).indices.to(torch.int32)
    rank = torch.arange(top, device=query.device)[None, :]
    idx = idx.masked_fill((rank >= lengths[:, None])[None, :, :], -1)
    return idx.unsqueeze(2)
