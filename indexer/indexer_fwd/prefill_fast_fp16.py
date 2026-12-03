"""Fast FP16 dense causal FP8 Lightning Indexer prefill kernel (QM1)."""

import inspect

import tilelang.ascend.language as T

from .selection import compact_topk_pair_simd, pack_ordered_keys

_HAS_COPY_RELU = "relu" in inspect.signature(T.copy).parameters


@T.macro
def score_rows_f16(
    dots,
    head_weight,
    key_scale,
    packed,
    local_row,
    key_offset,
    col,
    ratio,
    half,
    tile,
):
    """Accumulate 4 query rows x 256 keys in 128-wide FP16 and pack BF16 ordered keys."""
    lane = 128
    vectors = tile // lane
    m16 = T.simd.pset(16)

    scales = T.simd.alloc_local((vectors,), "float16")
    accum = T.simd.alloc_local((half, vectors), "float16")
    for j in T.Unroll(vectors, explicit=True):
        scales[j] = T.simd.vld(key_scale[key_offset + j * lane], "NORM")
        for q in T.Unroll(half, explicit=True):
            accum[q, j] = T.simd.vdup(T.float16(0), "float16", m16)

    values = T.simd.alloc_local((2, 2, vectors), "float16")
    weights = T.simd.alloc_local((2, 2), "float16")
    for pair in T.serial(16):
        for rp in T.Unroll(half // 2, explicit=True):
            for h in T.Unroll(2, explicit=True):
                head = pair * 2 + h
                for q in T.Unroll(2, explicit=True):
                    row = rp * 2 + q
                    weights[h, q] = T.simd.vld(head_weight[row, head], "BRC_B16")
                    for j in T.Unroll(vectors, explicit=True):
                        values[h, q, j] = T.simd.vld(dots[row * 32 + head, j * lane], "NORM")
            for h in T.Unroll(2, explicit=True):
                for q in T.Unroll(2, explicit=True):
                    for j in T.Unroll(vectors, explicit=True):
                        if _HAS_COPY_RELU:
                            val = values[h, q, j]
                        else:
                            val = T.simd.vrelu(values[h, q, j], m16)
                        T.simd.vmula(accum[rp * 2 + q, j], val, weights[h, q], m16)

    neg_xor = T.simd.vdup(T.uint16(65535), "uint16", m16)
    pos_xor = T.simd.vdup(T.uint16(32768), "uint16", m16)
    zero16 = T.simd.vdup(T.uint16(0), "uint16", m16)
    ids = T.simd.alloc_local((vectors,), "int16")
    for j in T.Unroll(vectors, explicit=True):
        ids[j] = T.simd.vci(col + j * lane, "int16")

    for q in T.Unroll(half, explicit=True):
        limit = (local_row + q + 1) // ratio
        for j in T.Unroll(vectors, explicit=True):
            score = T.simd.vmul(accum[q, j], scales[j], m16)
            pack_ordered_keys(
                score, packed, q, col + j * lane, ids[j], limit,
                neg_xor, pos_xor, zero16, True, True,
            )


def prefill_fast_fp16_kernel(batch, rows, keys, ratio, top, launch_blocks):
    """Fast FP16 Prefill kernel (tile=256, 4-stage pipeline, FIXPIPE FP32->FP16 + ReLU)."""
    group = 8
    half = 4
    tile = 256
    assert (top * ratio) % group == 0
    groups_per_batch = rows // group
    short_groups = min(groups_per_batch, (top * ratio) // group)
    active_per_batch = groups_per_batch - short_groups
    total_short = batch * short_groups
    total_active = batch * active_per_batch
    split_b = batch > 1 and launch_blocks >= batch and (launch_blocks % batch == 0)
    k_l2 = "NORMAL_PERS"
    q_l2 = "NOTALLOC_CLEAN"
    o_l2 = "NOTALLOC_PW"

    @T.prim_func
    def main(
        Q: T.Tensor((batch * rows * 32, 128), "float8_e4m3fn"),
        K: T.Tensor((batch * keys, 128), "float8_e4m3fn"),
        QS: T.Tensor((batch * rows, 32), "float32"),
        KS: T.Tensor((batch * keys,), "float32"),
        W: T.Tensor((batch * rows, 32), "float32"),
        O: T.Tensor((batch, groups_per_batch, 2, half, top), "int32"),
    ):
        with T.MixedKernel(launch_blocks) as (block, sid):
            all_scales_f32 = T.alloc_shared((batch * keys,), "float32")
            T.copy(KS[0], all_scales_f32)
            all_scales = T.alloc_shared((batch * keys,), "float16")
            with T.SimdVF():
                m32 = T.simd.pset(32)
                for idx in T.serial((batch * keys) // 64):
                    sc_f32 = T.simd.vld(all_scales_f32[idx * 64], "NORM")
                    sc_f16 = T.simd.vcvt(sc_f32, "float16", sat=True)
                    T.simd.vsts(all_scales[idx * 64], sc_f16, m32, "PK_B32")

            s_blk = launch_blocks - 1 - block
            if total_short > 0:
                short_steps = (total_short + launch_blocks - 1 - s_blk) // launch_blocks
                for s_step in T.Pipelined(
                    short_steps, num_stages=2, annotations={"enable_offset": True},
                ):
                    s_task = s_blk + s_step * launch_blocks
                    b_s = s_task // short_groups
                    lg_s = s_task % short_groups
                    first_s = lg_s * group + sid * half
                    prefix = T.alloc_shared((half, top), "int32")
                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        miss = T.simd.vdup(T.int32(-1), "int32", m32)
                        for ch in T.Unroll(top // 64, explicit=True):
                            ids = T.simd.vci(ch * 64, "int32")
                            for g in T.Unroll(half, explicit=True):
                                valid = (first_s + g + 1) // ratio
                                keep = T.simd.vcmps(ids, valid, m32, "lt")
                                T.simd.vsts(
                                    prefix[g, ch * 64],
                                    T.simd.vsel(ids, miss, keep),
                                    m32,
                                    "NORM_B32",
                                )
                    T.copy(prefix, O[b_s, lg_s, sid, 0, 0], l2_cache_ctrl=o_l2)

            if total_active > 0:
                stride = launch_blocks // batch if split_b else launch_blocks
                lane0 = block % stride if split_b else block
                n_items = active_per_batch if split_b else total_active
                active_steps = (n_items + stride - 1 - lane0) // stride

                for step in T.serial(active_steps):
                    r_lane = lane0 + (step & 1) * (stride - 1 - 2 * lane0)
                    is_full = T.Cast("int32", (step + 1) * stride <= n_items)
                    rank = step * stride + lane0 + is_full * (r_lane - lane0)
                    batch_id = (block // stride) if split_b else (rank % batch)
                    local_group = groups_per_batch - 1 - (rank if split_b else rank // batch)
                    local_row = local_group * group
                    first_local = local_row + sid * half
                    row = batch_id * rows + local_row

                    packed = T.alloc_shared((half, keys), "uint16")
                    packed_bytes = T.view(packed, shape=(half, keys * 2), dtype="uint8")
                    qs = T.alloc_shared((half, 32), "float32")
                    w = T.alloc_shared((half, 32), "float32")
                    head_weight = T.alloc_shared((half, 32), "float16")
                    q0 = T.alloc_l1((half * 32, 128), "float8_e4m3fn")
                    q1 = T.alloc_l1((half * 32, 128), "float8_e4m3fn")
                    q0_l0 = T.alloc_l0a((half * 32, 128), "float8_e4m3fn")
                    q1_l0 = T.alloc_l0a((half * 32, 128), "float8_e4m3fn")
                    key = T.alloc_l1((tile, 128), "float8_e4m3fn")
                    key_l0 = T.alloc_l0b((tile, 128), "float8_e4m3fn")
                    p0 = T.alloc_l0c((half * 32, tile), "float32")
                    p1 = T.alloc_l0c((half * 32, tile), "float32")
                    dots = T.alloc_shared((half * 32, tile), "float16")

                    T.copy(Q[row * 32, 0], q0, l2_cache_ctrl=q_l2)
                    T.copy(Q[(row + half) * 32, 0], q1, l2_cache_ctrl=q_l2)
                    T.copy(q0, q0_l0)
                    T.copy(q1, q1_l0)
                    T.annotate_buffer_versions({
                        key: 4, key_l0: 2, p0: 1, p1: 1, dots: 2,
                    })

                    T.copy(QS[row + sid * half, 0], qs, l2_cache_ctrl=q_l2)
                    T.copy(W[row + sid * half, 0], w, l2_cache_ctrl=q_l2)
                    with T.SimdVF():
                        m32 = T.simd.pset(32, "PAT_VL32")
                        for g in T.serial(half):
                            sc = T.simd.vmul(
                                T.simd.vld(qs[g, 0], "NORM"),
                                T.simd.vld(w[g, 0], "NORM"),
                                m32,
                            )
                            sc_f16 = T.simd.vcvt(sc, "float16", sat=True)
                            T.simd.vsts(head_weight[g, 0], sc_f16, m32, "PK_B32")

                    end = (local_row + group) // ratio
                    n_parts = T.ceildiv(end, tile)
                    for part in T.Pipelined(
                        n_parts, num_stages=4, annotations={"enable_offset": True},
                    ):
                        col = part * tile
                        key_off = batch_id * keys + col
                        with T.Stage(0):
                            T.copy(K[key_off, 0], key, l2_cache_ctrl=k_l2)
                        with T.Stage(1):
                            T.copy(key, key_l0)
                        with T.Stage(2):
                            T.gemm(
                                q0_l0, key_l0, p0,
                                transpose_B=True, clear_accum=True, unit_flag_ctrl=3,
                            )
                            T.gemm(
                                q1_l0, key_l0, p1,
                                transpose_B=True, clear_accum=True, unit_flag_ctrl=3,
                            )
                            if _HAS_COPY_RELU:
                                T.copy(
                                    p0, dots, sub_blockid=0, unit_flag_ctrl=3, relu=True,
                                )
                                T.copy(
                                    p1, dots, sub_blockid=1, unit_flag_ctrl=3, relu=True,
                                )
                            else:
                                T.copy(p0, dots, sub_blockid=0, unit_flag_ctrl=3)
                                T.copy(p1, dots, sub_blockid=1, unit_flag_ctrl=3)
                        with T.Stage(3), T.SimdVF():
                            score_rows_f16(
                                dots, head_weight, all_scales, packed,
                                first_local, key_off, col, ratio, half, tile,
                            )

                    for pair_idx in T.Pipelined(
                        half // 2, num_stages=2, annotations={"enable_offset": True},
                    ):
                        r0 = pair_idx * 2
                        res16_pair = T.alloc_shared((2, top), "uint16")
                        res_pair = T.alloc_shared((2, top), "int32")
                        max_vis = (first_local + r0 + 2) // ratio
                        compact_topk_pair_simd(
                            packed, packed_bytes, r0, res16_pair, res_pair, max_vis, top,
                        )
                        T.copy(res_pair, O[batch_id, local_group, sid, r0, 0], l2_cache_ctrl=o_l2)

    return main
