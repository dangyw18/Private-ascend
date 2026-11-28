"""Long decode using one uint16 ordered BF16 key per position."""

import tilelang.ascend.language as T

from native_score_keys import compact_ordered_indices16, select_ordered_row_simd


def decode_score(batch, keys, tile=256):
    half = tile // 2
    tiles = keys // tile

    @T.prim_func
    def main(
        Q: T.Tensor((batch * 32, 128), "float8_e4m3fn"),
        K: T.Tensor((batch * keys, 128), "float8_e4m3fn"),
        QS: T.Tensor((batch, 32), "float32"),
        KS: T.Tensor((batch * keys,), "float32"),
        W: T.Tensor((batch, 32), "float32"),
        Packed: T.Tensor((batch, keys), "uint16"),
    ):
        with T.MixedKernel(batch * tiles) as (bx, sid):
            row = bx // tiles
            col = (bx % tiles) * tile
            subcol = col + sid * half
            key = T.alloc_l1((tile, 128), "float8_e4m3fn")
            query = T.alloc_l1((32, 128), "float8_e4m3fn")
            products = T.alloc_l0c((tile, 32), "float32")
            dots = T.alloc_shared((half + 1, 32), "float32")
            query_scale = T.alloc_shared((64,), "float32")
            weights = T.alloc_shared((64,), "float32")
            key_scale = T.alloc_shared((half,), "float32")
            scores = T.alloc_shared((half,), "float32")
            packed = T.alloc_shared((half,), "uint16")

            T.copy(K[row * keys + col, 0], key)
            T.copy(Q[row * 32, 0], query)
            T.gemm(key, query, products, transpose_B=True, clear_accum=True)
            T.dual_copy(products, dots[:half, :])
            T.copy(QS[row, 0], query_scale[:32])
            T.copy(W[row, 0], weights[:32])
            T.copy(KS[row * keys + subcol], key_scale)

            with T.SimdVF():
                active = T.simd.pset(32, "PAT_VL32")
                one = T.simd.pset(32, "PAT_VL1")
                scales = T.simd.vld(query_scale[0], "NORM")
                head_weights = T.simd.vld(weights[0], "NORM")
                factors = T.simd.vmul(scales, head_weights, active)
                for i in T.serial(half):
                    positive = T.simd.vmaxs(T.simd.vld(dots[i, 0], "NORM"), T.float32(0), active)
                    total = T.simd.vcadd(T.simd.vmul(positive, factors, active), active)
                    score = T.simd.vmul(total, T.simd.vld(key_scale[i], "BRC_B32"), one)
                    T.simd.vsts(scores[i], score, one, "ONEPT_B32")
            with T.SimtVF(threads=64):
                for i in T.Parallel(half):
                    bits = T.reinterpret(scores[i], "uint32")
                    word = (bits + T.uint32(32767) + ((bits >> 16) & 1)) >> 16
                    ordered = T.if_then_else(
                        (word >> 15) != 0, word ^ T.uint32(65535), word ^ T.uint32(32768)
                    )
                    packed[i] = T.Cast("uint16", ordered)
            T.copy(packed, Packed[row, subcol])

    return main


def decode_pick(batch, keys, top, compact16=False, simd_select=False):
    """Select from full rows. The supported length fits a uint16 histogram."""
    if keys % 256 or not 0 < top <= keys < 65536:
        raise ValueError("decode_pick requires an aligned row and a uint16 histogram")
    if (compact16 or simd_select) and (keys > 32768 or top % 64):
        raise ValueError("16-bit compaction requires at most 32768 keys and aligned output")

    if simd_select:
        @T.prim_func
        def select_simd(
            Packed: T.Tensor((batch, keys), "uint16"),
            Output: T.Tensor((batch, top), "int32"),
        ):
            with T.Kernel(batch) as row:
                packed = T.alloc_shared((1, keys), "uint16")
                packed_bytes = T.view(packed, shape=(1, keys * 2), dtype="uint8")
                T.copy(Packed[row, 0], packed[0, :])
                select_ordered_row_simd(packed, packed_bytes, 0, Output, row, keys, top)

        return select_simd

    @T.prim_func
    def main(
        Packed: T.Tensor((batch, keys), "uint16"),
        Output: T.Tensor((batch, top), "int32"),
    ):
        with T.Kernel(batch) as row:
            packed = T.alloc_shared((1, keys), "uint16")
            packed_bytes = T.view(packed, shape=(keys * 2,), dtype="uint8")
            histogram = T.alloc_shared((256,), "uint16")
            prefix = T.alloc_shared((1,), "uint32")
            left = T.alloc_shared((1,), "int32")
            bucket = T.alloc_shared((1,), "int32")
            result = T.alloc_shared((top,), "int32")
            T.copy(Packed[row, 0], packed[0, :])
            with T.SimtVF(threads=1):
                prefix[0] = T.uint32(0)
                left[0] = top

            for digit in T.serial(2):
                with T.SimdVF():
                    m8 = T.simd.pset(8)
                    m16 = T.simd.pset(16)
                    first = T.simd.alloc_var("uint16")
                    second = T.simd.alloc_var("uint16")
                    first = T.simd.vdup(T.uint16(0), "uint16", m16)
                    second = T.simd.vdup(T.uint16(0), "uint16", m16)
                    zero = T.simd.vdup(T.uint8(0), "uint8", m8)
                    for chunk in T.serial(keys // 256):
                        low, high = T.simd.vld2(packed_bytes[chunk * 512], "DINTLV_B8")
                        if digit == 0:
                            T.simd.chistv2(first, high, m8, bin=0)
                            T.simd.chistv2(second, high, m8, bin=1)
                        else:
                            selected = T.simd.vcmps(high, T.Cast("uint8", prefix[0] >> 8), m8, "eq")
                            data = T.simd.vsel(low, zero, selected)
                            T.simd.chistv2(first, data, m8, bin=0)
                            T.simd.chistv2(second, data, m8, bin=1)
                    T.simd.vsts(histogram[0], first, m16, "NORM_B16")
                    T.simd.vsts(histogram[128], second, m16, "NORM_B16")
                with T.SimtVF(threads=128):
                    for i in T.Parallel(256):
                        rank = keys - left[0] + 1
                        if T.Cast("int32", histogram[i]) >= rank:
                            if i == 0 or T.Cast("int32", histogram[T.max(i - 1, 0)]) < rank:
                                bucket[0] = i
                with T.SimtVF(threads=1):
                    i = bucket[0]
                    prefix[0] = prefix[0] | (T.Cast("uint32", i) << ((1 - digit) * 8))
                    left[0] = left[0] - (keys - T.Cast("int32", histogram[i]))

            if compact16:
                result16 = T.alloc_shared((top,), "uint16")
                with T.SimdVF():
                    mask = T.simd.pset(16)
                    threshold = T.simd.vdup(T.Cast("uint16", prefix[0]), "uint16", mask)
                    equal_start = T.simd.vdup(T.Cast("uint16", top - left[0]), "uint16", mask)
                    compact_ordered_indices16(packed, 0, result16, result, threshold, equal_start, keys, top)
            else:
                # Keep the parent's position order within both threshold classes.
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    greater_pos = T.simd.alloc_var("int32")
                    equal_pos = T.simd.alloc_var("int32")
                    greater_pos = T.simd.vdup(0, "int32", mask)
                    equal_pos = T.simd.vdup(top - left[0], "int32", mask)
                    threshold = T.simd.vld(prefix[0], "BRC_B32")
                    for chunk in T.serial(keys // 64):
                        keys32 = T.reinterpret(T.simd.vld(packed[0, chunk * 64], "UNPK_B16"), "uint32x64")
                        ids = T.simd.vci(chunk * 64, "int32")
                        greater = T.simd.vcmp(keys32, threshold, mask, "gt")
                        equal = T.simd.vcmp(keys32, threshold, mask, "eq")
                        gp = T.simd.vadd(greater_pos, T.simd.vusqz(greater, "int32"), mask)
                        ep = T.simd.vadd(equal_pos, T.simd.vusqz(equal, "int32"), mask)
                        take = T.simd.pand(equal, T.simd.vcmps(ep, top, mask, "lt"), mask)
                        T.simd.vscatter(ids, result[0], T.reinterpret(gp, "uint32x64"), greater)
                        T.simd.vscatter(ids, result[0], T.reinterpret(ep, "uint32x64"), take)
                        gc = T.simd.vcadd(T.simd.vdup(1, "int32", greater), mask)
                        ec = T.simd.vcadd(T.simd.vdup(1, "int32", equal), mask)
                        greater_pos = T.simd.vadd(greater_pos, T.simd.vdupv(gc, mask), mask)
                        equal_pos = T.simd.vadd(equal_pos, T.simd.vdupv(ec, mask), mask)
            T.copy(result, Output[row, 0])

    return main
