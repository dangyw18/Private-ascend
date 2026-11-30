"""Lightning Indexer decode kernels."""

import tilelang.ascend.language as T

from .selection import select_ordered_row_simd, store_ordered_keys


def decode_score(batch, keys, tile):
    half = tile // 2
    tiles = keys // tile
    vectors = half // 64
    if keys % tile or tile % 128:
        raise ValueError("Each decode subblock requires complete 64-key vectors")

    @T.prim_func
    def main(
        Q: T.Tensor((batch * 32, 128), "float8_e4m3fn"),
        K: T.Tensor((batch * keys, 128), "float8_e4m3fn"),
        QS: T.Tensor((batch, 32), "float32"),
        KS: T.Tensor((batch * keys,), "float32"),
        W: T.Tensor((batch, 32), "float32"),
        Packed: T.Tensor((batch, keys), "uint16"),
    ):
        with T.MixedKernel(batch * tiles) as (block, sid):
            row = block // tiles
            col = (block % tiles) * tile
            subcol = col + sid * half
            query = T.alloc_l1((32, 128), "float8_e4m3fn")
            key = T.alloc_l1((tile, 128), "float8_e4m3fn")
            products = T.alloc_l0c((32, tile), "float32")
            dots = T.alloc_shared((32, half), "float32")
            query_scale = T.alloc_shared((64,), "float32")
            weights = T.alloc_shared((64,), "float32")
            factors = T.alloc_shared((32,), "float32")
            key_scale = T.alloc_shared((half,), "float32")
            packed = T.alloc_shared((1, half), "uint16")

            T.copy(Q[row * 32, 0], query)
            T.copy(K[row * keys + col, 0], key)
            T.gemm(query, key, products, transpose_B=True, clear_accum=True)
            # N split assigns disjoint key columns to the two AIVs.
            T.dual_copy(products, dots)
            T.copy(QS[row, 0], query_scale[:32])
            T.copy(W[row, 0], weights[:32])
            T.copy(KS[row * keys + subcol], key_scale)
            with T.SimdVF():
                heads = T.simd.pset(32, "PAT_VL32")
                weighted_scale = T.simd.vmul(
                    T.simd.vld(query_scale[0], "NORM"), T.simd.vld(weights[0], "NORM"), heads
                )
                T.simd.vsts(factors[0], weighted_scale, heads, "NORM_B32")
                T.simd.mem_bar("VST_VLD")
                full = T.simd.pset(32)
                accum = T.simd.alloc_local((vectors,), "float32")
                for chunk in T.Unroll(vectors, explicit=True):
                    accum[chunk] = T.simd.vdup(T.float32(0), "float32", full)
                for head in T.serial(32):
                    weight = T.simd.vld(factors[head], "BRC_B32")
                    for chunk in T.Unroll(vectors, explicit=True):
                        dot = T.simd.vld(dots[head, chunk * 64], "NORM")
                        relu = T.simd.vmaxs(dot, T.float32(0), full)
                        accum[chunk] = T.simd.vadd(accum[chunk], T.simd.vmul(relu, weight, full), full)
                for chunk in T.Unroll(vectors, explicit=True):
                    scales = T.simd.vld(key_scale[chunk * 64], "NORM")
                    score = T.simd.vmul(accum[chunk], scales, full)
                    store_ordered_keys(score, packed, 0, chunk * 64, full)
            T.copy(packed[0, :], Packed[row, subcol : subcol + half])

    return main


def decode_select(batch, keys, top):
    @T.prim_func
    def main(
        Packed: T.Tensor((batch, keys), "uint16"),
        Output: T.Tensor((batch, top), "int32"),
    ):
        with T.Kernel(batch) as row:
            packed = T.alloc_shared((1, keys), "uint16")
            packed_bytes = T.view(packed, shape=(1, keys * 2), dtype="uint8")
            T.copy(Packed[row, 0], packed[0, :])
            select_ordered_row_simd(packed, packed_bytes, 0, Output, row, keys, top)

    return main
