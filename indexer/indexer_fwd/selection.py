"""SIMD BF16 rounding and order-preserving key packing."""

import tilelang.ascend.language as T


@T.macro
def store_ordered_keys(score, destination, row, col, active):
    mask32 = T.simd.pset(32)
    mask16 = T.simd.pset(16)
    rounded = T.simd.vcvt(score, "bfloat16", sat=False)
    words = T.reinterpret(rounded, "uint16x128")
    negative = T.simd.vcmps(T.reinterpret(words, "int16x128"), T.int16(0), mask16, "lt")
    xor_mask = T.simd.vsel(
        T.simd.vdup(T.uint16(65535), "uint16", mask16),
        T.simd.vdup(T.uint16(32768), "uint16", mask16),
        negative,
    )
    ordered = T.simd.vxor(words, xor_mask, mask16)
    # PART_EVEN puts one key into each low halfword. Apply the positional
    # mask in 32-bit lanes and pack the low halfwords contiguously.
    masked = T.simd.vsel(
        T.reinterpret(ordered, "uint32x64"),
        T.simd.vdup(T.uint32(0), "uint32", mask32),
        active,
    )
    T.simd.vsts(destination[row, col], T.reinterpret(masked, "uint16x128"), mask32, "PK_B32")


@T.macro
def compact_ordered_indices16(packed, row, result16, result, threshold, equal_start, visible, top):
    # At most 32,768 positions. Index ramps fit int16 and offsets fit uint16.
    mask = T.simd.pset(16)
    greater_pos = T.simd.alloc_var("uint16")
    equal_pos = T.simd.alloc_var("uint16")
    greater_pos = T.simd.vdup(T.uint16(0), "uint16", mask)
    equal_pos = equal_start
    for chunk in T.serial(T.ceildiv(visible, 128)):
        key = T.simd.vld(packed[row, chunk * 128], "NORM")
        ids = T.reinterpret(T.simd.vci(chunk * 128, "int16"), "uint16x128")
        greater = T.simd.vcmp(key, threshold, mask, "gt")
        equal = T.simd.vcmp(key, threshold, mask, "eq")
        greater_rank = T.reinterpret(T.simd.vusqz(greater, "int16"), "uint16x128")
        equal_rank = T.reinterpret(T.simd.vusqz(equal, "int16"), "uint16x128")
        greater_slot = T.simd.vadd(greater_pos, greater_rank, mask)
        equal_slot = T.simd.vadd(equal_pos, equal_rank, mask)
        keep = T.simd.pand(equal, T.simd.vcmps(equal_slot, T.Cast("uint16", top), mask, "lt"), mask)
        T.simd.vscatter(ids, result16[0], greater_slot, greater)
        T.simd.vscatter(ids, result16[0], equal_slot, keep)
        # The largest 1-based active rank equals the population count.
        gt_count = T.simd.vcmax(T.simd.vadds(greater_rank, T.uint16(1), greater), mask)
        eq_count = T.simd.vcmax(T.simd.vadds(equal_rank, T.uint16(1), equal), mask)
        greater_pos = T.simd.vadd(greater_pos, T.simd.vdupv(gt_count, mask), mask)
        equal_pos = T.simd.vadd(equal_pos, T.simd.vdupv(eq_count, mask), mask)
    T.simd.mem_bar("VST_VLD")
    mask32 = T.simd.pset(32)
    for chunk in T.serial(top // 64):
        ids16 = T.simd.vld(result16[chunk * 64], "UNPK_B16")
        T.simd.vsts(result[chunk * 64], T.reinterpret(ids16, "int32x64"), mask32, "NORM_B32")


@T.macro
def compact_topk_simd(packed, packed_bytes, input_row, result16, result, visible, top):
    """Two radix digits and stable compaction in one SIMD region."""
    histogram_length = T.ceildiv(visible, 256) * 256
    with T.SimdVF():
        m8 = T.simd.pset(8)
        mask = T.simd.pset(16)
        length = T.simd.vdup(T.Cast("uint16", histogram_length), "uint16", mask)
        left = T.simd.alloc_var("uint16")
        prefix = T.simd.alloc_var("uint16")
        left = T.simd.vdup(T.uint16(top), "uint16", mask)
        prefix = T.simd.vdup(T.uint16(0), "uint16", mask)
        missing = T.simd.vdup(T.uint16(65535), "uint16", mask)
        lo_bins = T.reinterpret(T.simd.vci(0, "int16"), "uint16x128")
        hi_bins = T.reinterpret(T.simd.vci(128, "int16"), "uint16x128")
        zero8 = T.simd.vdup(T.uint8(0), "uint8", m8)

        for digit in T.Unroll(2, explicit=True):
            first = T.simd.alloc_var("uint16")
            second = T.simd.alloc_var("uint16")
            first = T.simd.vdup(T.uint16(0), "uint16", mask)
            second = T.simd.vdup(T.uint16(0), "uint16", mask)
            high_byte = T.simd.vdupv(T.reinterpret(T.simd.vshrs(prefix, 8, mask), "uint8x256"), m8)
            for chunk in T.serial(histogram_length // 256):
                low, high = T.simd.vld2(packed_bytes[input_row, chunk * 512], "DINTLV_B8")
                if digit == 0:
                    T.simd.chistv2(first, high, m8, bin=0)
                    T.simd.chistv2(second, high, m8, bin=1)
                else:
                    selected = T.simd.vcmp(high, high_byte, m8, "eq")
                    data = T.simd.vsel(low, zero8, selected)
                    T.simd.chistv2(first, data, m8, bin=0)
                    T.simd.chistv2(second, data, m8, bin=1)

            rank = T.simd.vadds(T.simd.vsub(length, left, mask), T.uint16(1), mask)
            keep_lo = T.simd.vcmp(first, rank, mask, "ge")
            keep_hi = T.simd.vcmp(second, rank, mask, "ge")
            bins = T.simd.vsel(lo_bins, T.simd.vsel(hi_bins, missing, keep_hi), keep_lo)
            cdf = T.simd.vsel(first, T.simd.vsel(second, missing, keep_hi), keep_lo)
            # The CDF is monotone. Its first qualifying bin and smallest
            # qualifying count describe the same cutoff, including plateaus.
            bucket = T.simd.vdupv(T.simd.vcmin(bins, mask), mask)
            count = T.simd.vdupv(T.simd.vcmin(cdf, mask), mask)
            prefix = T.simd.vor(prefix, T.simd.vshls(bucket, (1 - digit) * 8, mask), mask)
            left = T.simd.vsub(left, T.simd.vsub(length, count, mask), mask)

        equal_start = T.simd.vsub(T.simd.vdup(T.uint16(top), "uint16", mask), left, mask)
        compact_ordered_indices16(
            packed, input_row, result16, result, prefix, equal_start, visible, top,
        )


@T.macro
def select_ordered_row_simd(packed, packed_bytes, input_row, output, output_row, visible, top):
    result16 = T.alloc_shared((top,), "uint16")
    result = T.alloc_shared((top,), "int32")
    compact_topk_simd(packed, packed_bytes, input_row, result16, result, visible, top)
    T.copy(result, output[output_row, 0])
