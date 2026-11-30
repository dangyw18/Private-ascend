"""Fused Lightning Indexer prefill kernel."""
import tilelang.ascend.language as T

from .selection import compact_topk_simd, store_ordered_keys


@T.macro
def score_query_rows(dots, head_weight, key_scale, key_offset, packed, local_row, col, half, tile, ratio, vf_rows):
    mask = T.simd.pset(32)
    vectors = tile // 64
    accum = T.simd.alloc_local((vf_rows, vectors), "float32")
    scales = T.simd.alloc_local((vectors,), "float32")
    for j in T.Unroll(vectors, explicit=True):
        scales[j] = T.simd.vld(key_scale[key_offset + j * 64], "NORM")

    for chunk in T.serial(half // vf_rows):
        for q in T.Unroll(vf_rows, explicit=True):
            for j in T.Unroll(vectors, explicit=True):
                accum[q, j] = T.simd.vdup(T.float32(0), "float32", mask)
        for head in T.serial(32):
            for q in T.Unroll(vf_rows, explicit=True):
                weight = T.simd.vld(head_weight[chunk * vf_rows + q, head], "BRC_B32")
                for j in T.Unroll(vectors, explicit=True):
                    dot = T.simd.vld(dots[(chunk * vf_rows + q) * 32 + head, j * 64], "NORM")
                    positive = T.simd.vmaxs(dot, T.float32(0), mask)
                    T.simd.vmula(accum[q, j], positive, weight, mask)
        for q in T.Unroll(vf_rows, explicit=True):
            query = chunk * vf_rows + q
            limit = (local_row + query + 1) // ratio
            for j in T.Unroll(vectors, explicit=True):
                score = T.simd.vmul(accum[q, j], scales[j], mask)
                position = col + j * 64
                ids = T.simd.vci(position, "int32")
                visible = T.simd.vcmps(ids, limit, mask, "lt")
                store_ordered_keys(score, packed, query, position, visible)


def prefill_kernel(
    batch, rows, keys, ratio, top, launch_blocks, *,
    resident_scales=False, simd_prefix=False, skip_short_setup=False, rotate_batches=False, vf_rows=2,
):
    group = 8
    tile = 128
    half = group // 2
    if vf_rows not in (2, 4):
        raise ValueError("Prefill V1 supports two or four rows per SIMD group")
    groups_per_batch = rows // group

    @T.macro
    def prepare_group(Q, QS, W, row, sid, query, query_l0, qs, w, head_weight):
        T.copy(Q[row * 32, 0], query)
        T.copy(query, query_l0)
        T.copy(QS[row + sid * half, 0], qs[:half, 0:32])
        T.copy(W[row + sid * half, 0], w[:half, 0:32])
        with T.SimdVF():
            mask = T.simd.pset(32, "PAT_VL32")
            for g in T.serial(half):
                scaled = T.simd.vmul(T.simd.vld(qs[g, 0], "NORM"), T.simd.vld(w[g, 0], "NORM"), mask)
                T.simd.vsts(head_weight[g, 0], scaled, mask, "NORM_B32")

    @T.macro
    def process_group(Q, K, QS, KS, W, O, batch_id, local_row, sid, batch_scales):
        packed = T.alloc_shared((half, keys), "uint16")
        packed_bytes = T.view(packed, shape=(half, keys * 2), dtype="uint8")
        query = T.alloc_l1((group * 32, 128), "float8_e4m3fn")
        query_l0 = T.alloc_l0a((group * 32, 128), "float8_e4m3fn")
        # A full SIMD load reads up to 64 lanes across the 32-head rows.
        qs = T.alloc_shared((half + 1, 32), "float32")
        w = T.alloc_shared((half + 1, 32), "float32")
        head_weight = T.alloc_shared((half, 32), "float32")
        row = batch_id * rows + local_row
        end = (local_row + group) // ratio
        steps = T.if_then_else(local_row + group >= top * ratio, T.ceildiv(end, tile), 0)
        if skip_short_setup:
            # Use the same uniform predicate as the K tile loop on AIC and AIV.
            if local_row + group >= top * ratio:
                prepare_group(Q, QS, W, row, sid, query, query_l0, qs, w, head_weight)
        else:
            prepare_group(Q, QS, W, row, sid, query, query_l0, qs, w, head_weight)

        # Top-K consumes 256 keys per histogram vector.
        if keys > top:
            if local_row + group >= top * ratio:
                if end <= T.ceildiv(end, 2 * tile) * (2 * tile) - tile:
                    with T.SimdVF():
                        lanes16 = T.simd.pset(16)
                        zero = T.simd.vdup(T.uint16(0), "uint16", lanes16)
                        for g in T.serial(half):
                            T.simd.vsts(packed[g, T.ceildiv(end, tile) * tile], zero, lanes16, "NORM_B16")

        for part in T.Pipelined(steps, num_stages=2, annotations={"enable_offset": True}):
            col = part * tile
            kb = batch_id * keys + col
            key = T.alloc_l1((tile, 128), "float8_e4m3fn")
            key_l0 = T.alloc_l0b((tile, 128), "float8_e4m3fn")
            products = T.alloc_l0c((group * 32, tile), "float32")
            dots = T.alloc_shared((half * 32, tile), "float32")
            T.copy(K[kb, 0], key)
            T.copy(key, key_l0)
            T.gemm(query_l0, key_l0, products, transpose_B=True, clear_accum=True)
            T.dual_copy(products, dots)
            if resident_scales:
                with T.SimdVF():
                    score_query_rows(
                        dots, head_weight, batch_scales, col, packed, local_row + sid * half, col, half, tile, ratio,
                        vf_rows,
                    )
            else:
                scales = T.alloc_shared((tile,), "float32")
                T.copy(KS[kb], scales)
                with T.SimdVF():
                    score_query_rows(
                        dots, head_weight, scales, 0, packed, local_row + sid * half, col, half, tile, ratio,
                        vf_rows,
                    )

        first_row = row + sid * half
        first_local = local_row + sid * half
        short_rows = T.min(half, T.max(0, top * ratio - 1 - first_local))
        if simd_prefix:
            for g in T.Pipelined(short_rows, num_stages=2, annotations={"enable_offset": True}):
                valid = (first_local + g + 1) // ratio
                prefix = T.alloc_shared((top,), "int32")
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    missing = T.simd.vdup(T.int32(-1), "int32", mask)
                    for chunk in T.Unroll(top // 64, explicit=True):
                        ids = T.simd.vci(chunk * 64, "int32")
                        present = T.simd.vcmps(ids, valid, mask, "lt")
                        T.simd.vsts(prefix[chunk * 64], T.simd.vsel(ids, missing, present), mask, "NORM_B32")
                T.copy(prefix, O[first_row + g, 0])
        else:
            for g in T.serial(short_rows):
                output_row = first_row + g
                valid = (first_local + g + 1) // ratio
                with T.SimtVF(threads=128):
                    for i in T.Parallel(top):
                        O[output_row, i] = T.if_then_else(i < valid, i, -1)
        for active in T.Pipelined(half - short_rows, num_stages=2, annotations={"enable_offset": True}):
            g = short_rows + active
            output_row = first_row + g
            valid = (first_local + g + 1) // ratio
            result16 = T.alloc_shared((top,), "uint16")
            result = T.alloc_shared((top,), "int32")
            compact_topk_simd(packed, packed_bytes, g, result16, result, valid, top)
            T.copy(result, O[output_row, 0])

    @T.prim_func
    def main(
        Q: T.Tensor((batch * rows * 32, 128), "float8_e4m3fn"),
        K: T.Tensor((batch * keys, 128), "float8_e4m3fn"),
        QS: T.Tensor((batch * rows, 32), "float32"),
        KS: T.Tensor((batch * keys,), "float32"),
        W: T.Tensor((batch * rows, 32), "float32"),
        O: T.Tensor((batch * rows, top), "int32"),
    ):
        with T.MixedKernel(launch_blocks) as (block, sid):
            for batch_id in T.serial(batch):
                if rotate_batches and batch > 1:
                    shifted = block + batch_id * launch_blocks // batch
                    lane = T.if_then_else(shifted < launch_blocks, shifted, shifted - launch_blocks)
                else:
                    lane = block
                groups_on_core = (groups_per_batch + launch_blocks - 1 - lane) // launch_blocks
                if resident_scales:
                    batch_scales = T.alloc_shared((keys,), "float32")
                    T.copy(KS[batch_id * keys], batch_scales)
                for step in T.serial(groups_on_core):
                    local_row = (lane + step * launch_blocks) * group
                    if resident_scales:
                        process_group(Q, K, QS, KS, W, O, batch_id, local_row, sid, batch_scales)
                    else:
                        process_group(Q, K, QS, KS, W, O, batch_id, local_row, sid, KS)

    return main
