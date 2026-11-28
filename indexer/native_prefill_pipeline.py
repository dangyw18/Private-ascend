"""Pipelined prefill candidate for dense native V2."""
import tilelang.ascend.language as T

from native_score_keys import compact_topk_simd, select_ordered_row, select_ordered_row_simd, store_ordered_keys


@T.macro
def score_query_pairs(dots, head_weight, key_scale, packed, row, col, half, tile, rows, ratio):
    mask = T.simd.pset(32)
    vectors = tile // 64
    accum = T.simd.alloc_local((2, vectors), "float32")
    scales = T.simd.alloc_local((vectors,), "float32")
    for j in T.Unroll(vectors, explicit=True):
        scales[j] = T.simd.vld(key_scale[j * 64], "NORM")

    for pair in T.serial(half // 2):
        for q in T.Unroll(2, explicit=True):
            for j in T.Unroll(vectors, explicit=True):
                accum[q, j] = T.simd.vdup(T.float32(0), "float32", mask)
        for head in T.serial(32):
            for q in T.Unroll(2, explicit=True):
                weight = T.simd.vld(head_weight[pair * 2 + q, head], "BRC_B32")
                for j in T.Unroll(vectors, explicit=True):
                    dot = T.simd.vld(dots[(pair * 2 + q) * 32 + head, j * 64], "NORM")
                    positive = T.simd.vmaxs(dot, T.float32(0), mask)
                    T.simd.vmula(accum[q, j], positive, weight, mask)
        for q in T.Unroll(2, explicit=True):
            query = pair * 2 + q
            limit = (row % rows + query + 1) // ratio
            for j in T.Unroll(vectors, explicit=True):
                score = T.simd.vmul(accum[q, j], scales[j], mask)
                position = col + j * 64
                ids = T.simd.vci(position, "int32")
                visible = T.simd.vcmps(ids, limit, mask, "lt")
                store_ordered_keys(score, packed, query, position, visible)


def prefill_score(
    batch, rows, keys, ratio, top, group=4, tile=128, stages=2,
    pack_scores=False, bound_topk=False, vector_columns=False, simd_select=False, paired_fma=False,
    core_count=None, pipeline_output=False, pipeline_mad=False,
):
    query_groups = batch * (rows // group)
    if core_count is not None and not 1 <= core_count <= query_groups:
        raise ValueError("core_count must be within the number of query groups")
    launch_blocks = query_groups if core_count is None else core_count
    half=group//2
    lanes=128
    score_dtype = "uint16" if pack_scores else "float32"
    if bound_topk and (not pack_scores or tile not in (128, 256) or keys % 256):
        raise ValueError("Bounded Top-K requires packed keys and 128- or 256-wide tiles")
    if vector_columns and not bound_topk:
        raise ValueError("Vector-column accumulation uses bounded packed Top-K")
    if simd_select and (not bound_topk or keys > 32768 or top % 64):
        raise ValueError("SIMD Top-K requires bounded keys and 16-bit compaction")
    if paired_fma and (not simd_select or group % 4):
        raise ValueError("Paired FMA requires two query rows per AIV and packed SIMD Top-K")
    if (pipeline_output or pipeline_mad) and not (core_count and paired_fma):
        raise ValueError("Pipe overlap candidates require resident blocks and paired scoring")
    @T.macro
    def ordered(x):
        bits=T.reinterpret(x,"uint32")
        word=(bits+T.uint32(32767)+((bits>>16)&1))>>16
        return T.if_then_else((word>>15)!=0,word^T.uint32(65535),word^T.uint32(32768))

    @T.macro
    def process_group(Q, K, QS, KS, W, O, row, sid):
        y=T.alloc_shared((half,keys),score_dtype)
        if pack_scores:
            packed_bytes = T.view(y, shape=(half, keys * 2), dtype="uint8")
        # Keep the Q tile and per-head weights invariant across K steps.
        a=T.alloc_l1((group*32,128),"float8_e4m3fn")
        # A full 64-lane vector load can span past the last 32-head row.
        qs=T.alloc_shared((half+1,32),"float32")
        w=T.alloc_shared((half+1,32),"float32")
        head_weight=T.alloc_shared((half,32),"float32")
        end=(row%rows+group)//ratio
        steps=T.if_then_else(end>=top,T.ceildiv(end,tile),0)
        T.copy(Q[row*32,0],a)
        if pipeline_mad:
            a_l0 = T.alloc_l0a((group * 32, 128), "float8_e4m3fn")
            T.copy(a, a_l0)
        T.copy(QS[row+sid*half,0],qs[:half,0:32])
        T.copy(W[row+sid*half,0],w[:half,0:32])
        with T.SimdVF():
            m=T.simd.pset(32,"PAT_VL32")
            for g in T.serial(half):
                scaled=T.simd.vmul(T.simd.vld(qs[g,0],"NORM"),T.simd.vld(w[g,0],"NORM"),m)
                T.simd.vsts(head_weight[g,0],scaled,m,"NORM_B32")
        if pack_scores and not bound_topk:
            # Empty tiles are skipped by the Cube. Supply rank-low sentinel
            # keys for every skipped position before any tile can write y.
            with T.SimdVF():
                lanes16 = T.simd.pset(16)
                zero = T.simd.vdup(T.uint16(0), "uint16", lanes16)
                for g in T.serial(half):
                    for chunk in T.serial(keys // 128):
                        T.simd.vsts(y[g, chunk * 128], zero, lanes16, "NORM_B16")
        if bound_topk and tile == 128:
            # Each computed tile initializes all 128 positions. An odd
            # number of tiles leaves half of the final histogram vector.
            if steps % 2 != 0:
                with T.SimdVF():
                    lanes16 = T.simd.pset(16)
                    zero = T.simd.vdup(T.uint16(0), "uint16", lanes16)
                    for g in T.serial(half):
                        T.simd.vsts(y[g, steps * tile], zero, lanes16, "NORM_B16")
        # Each step writes distinct columns of y. Scratch may be multi-buffered.
        for part in T.Pipelined(steps,num_stages=stages,annotations={"enable_offset":True}):
            col=part*tile
            kb=(row//rows)*keys+col
            b=T.alloc_l1((tile,128),"float8_e4m3fn")
            c=T.alloc_l0c((group*32,tile),"float32")
            z=T.alloc_shared((half*32,tile),"float32")
            ks=T.alloc_shared((tile,),"float32")
            T.copy(K[kb,0],b)
            if pipeline_mad:
                b_l0 = T.alloc_l0b((tile, 128), "float8_e4m3fn")
                T.copy(b, b_l0)
                T.gemm(a_l0, b_l0, c, transpose_B=True, clear_accum=True)
            else:
                T.gemm(a,b,c,transpose_B=True,clear_accum=True)
            T.dual_copy(c,z)
            T.copy(KS[kb],ks)
            with T.SimdVF():
                m=T.simd.pset(32)
                if paired_fma:
                    score_query_pairs(
                        z, head_weight, ks, y, row + sid * half, col, half, tile, rows, ratio,
                    )
                elif vector_columns:
                    accum = T.simd.alloc_local((tile // 64,), "float32")
                    for g in T.serial(half):
                        for j in T.Unroll(tile // 64, explicit=True):
                            accum[j] = T.simd.vdup(T.float32(0), "float32", m)
                        for h in T.serial(32):
                            weight = T.simd.vld(head_weight[g, h], "BRC_B32")
                            for j in T.Unroll(tile // 64, explicit=True):
                                dot = T.simd.vld(z[g * 32 + h, j * 64], "NORM")
                                relu = T.simd.vmaxs(dot, T.float32(0), m)
                                weighted = T.simd.vmul(relu, weight, m)
                                accum[j] = T.simd.vadd(accum[j], weighted, m)
                        limit = (row % rows + sid * half + g + 1) // ratio
                        for j in T.Unroll(tile // 64, explicit=True):
                            scale = T.simd.vld(ks[j * 64], "NORM")
                            out = T.simd.vmul(accum[j], scale, m)
                            positions = T.simd.vci(col + j * 64, "int32")
                            visible = T.simd.vcmps(positions, limit, m, "lt")
                            store_ordered_keys(out, y, g, col + j * 64, visible)
                else:
                    for g in T.serial(half):
                        for j in T.serial(tile//64):
                            acc=T.simd.alloc_var("float32")
                            acc=T.simd.vdup(T.float32(0),"float32",m)
                            for h in T.serial(32):
                                wh=T.simd.vld(head_weight[g,h],"BRC_B32")
                                dot=T.simd.vmaxs(T.simd.vld(z[g*32+h,j*64],"NORM"),T.float32(0),m)
                                acc=T.simd.vadd(acc,T.simd.vmul(dot,wh,m),m)
                            out=T.simd.vmul(acc,T.simd.vld(ks[j*64],"NORM"),m)
                            if pack_scores:
                                limit = (row % rows + sid * half + g + 1) // ratio
                                positions = T.simd.vci(col + j * 64, "int32")
                                visible = T.simd.vcmps(positions, limit, m, "lt")
                                store_ordered_keys(out, y, g, col + j * 64, visible)
                            else:
                                T.simd.vsts(y[g,col+j*64],out,m,"NORM_B32")
        if pipeline_output:
            first_row = row + sid * half
            short_rows = T.min(half, T.max(0, top * ratio - 1 - first_row % rows))
            for g in T.serial(short_rows):
                output_row = first_row + g
                valid = (output_row % rows + 1) // ratio
                with T.SimtVF(threads=128):
                    for i in T.Parallel(top):
                        O[output_row, i] = T.if_then_else(i < valid, i, -1)
            for active in T.Pipelined(half - short_rows, num_stages=2, annotations={"enable_offset": True}):
                g = short_rows + active
                output_row = first_row + g
                valid = (output_row % rows + 1) // ratio
                result16 = T.alloc_shared((top,), "uint16")
                result = T.alloc_shared((top,), "int32")
                compact_topk_simd(y, packed_bytes, g, result16, result, valid, top)
                T.copy(result, O[output_row, 0])
        else:
            for g in T.serial(half):
                output_row=row+sid*half+g
                valid=(output_row%rows+1)//ratio
                if valid<top:
                    with T.SimtVF(threads=128):
                        for i in T.Parallel(top):
                            O[output_row,i]=T.if_then_else(i<valid,i,-1)
                elif pack_scores:
                    if simd_select:
                        select_ordered_row_simd(y, packed_bytes, g, O, output_row, valid, top)
                    elif bound_topk:
                        select_ordered_row(y, packed_bytes, g, O, output_row, valid, top)
                    else:
                        select_ordered_row(y, packed_bytes, g, O, output_row, keys, top)
                else:
                    prefix=T.alloc_shared((1,),"uint32")
                    left=T.alloc_shared((1,),"int32")
                    high=T.alloc_shared((keys,),"uint8")
                    low=T.alloc_shared((keys,),"uint8")
                    hist=T.alloc_shared((256,),"uint16")
                    with T.SimtVF(threads=1):
                        prefix[0]=T.uint32(0)
                        left[0]=top
                    ordered_keys=T.alloc_shared((keys,),"uint32")
                    chosen=T.alloc_shared((1,),"int32")
                    result=T.alloc_shared((top,),"int32")
                    with T.SimtVF(threads=lanes):
                        for i in T.Parallel(keys):
                            u=T.alloc_var("uint32",init=0)
                            if i<valid:
                                u=ordered(y[g,i])
                            ordered_keys[i]=u
                            high[i]=T.Cast("uint8",u>>8)
                            low[i]=T.Cast("uint8",u)
                    for step in T.serial(2):
                        shift=(1-step)*8
                        with T.SimdVF():
                            m8=T.simd.pset(8)
                            m16=T.simd.pset(16)
                            lo=T.simd.alloc_var("uint16")
                            hi=T.simd.alloc_var("uint16")
                            lo=T.simd.vdup(T.uint16(0),"uint16",m16)
                            hi=T.simd.vdup(T.uint16(0),"uint16",m16)
                            for chunk in T.serial(keys//256):
                                h=T.simd.vld(high[chunk*256],"NORM")
                                if step==0:
                                    T.simd.chistv2(lo,h,m8,bin=0)
                                    T.simd.chistv2(hi,h,m8,bin=1)
                                else:
                                    l=T.simd.vld(low[chunk*256],"NORM")
                                    keep=T.simd.vcmps(h,T.Cast("uint8",prefix[0]>>8),m8,"eq")
                                    zero=T.simd.vdup(T.uint8(0),"uint8",m8)
                                    data=T.simd.vsel(l,zero,keep)
                                    T.simd.chistv2(lo,data,m8,bin=0)
                                    T.simd.chistv2(hi,data,m8,bin=1)
                            T.simd.vsts(hist[0],lo,m16,"NORM_B16")
                            T.simd.vsts(hist[128],hi,m16,"NORM_B16")
                        with T.SimtVF(threads=lanes):
                            for b in T.Parallel(256):
                                rank=keys-left[0]+1
                                if T.Cast("int32",hist[b])>=rank:
                                    if b==0 or T.Cast("int32",hist[T.max(b-1,0)])<rank:
                                        chosen[0]=b
                        with T.SimtVF(threads=1):
                            b=chosen[0]
                            prefix[0]=prefix[0] | (T.Cast("uint32",b)<<shift)
                            left[0]=left[0]-(keys-T.Cast("int32",hist[b]))
                    with T.SimdVF():
                        m=T.simd.pset(32)
                        og=T.simd.alloc_var("int32")
                        oe=T.simd.alloc_var("int32")
                        og=T.simd.vdup(0,"int32",m)
                        oe=T.simd.vdup(top-left[0],"int32",m)
                        threshold=T.simd.vld(prefix[0],"BRC_B32")
                        for chunk in T.serial(keys//64):
                            z=T.simd.vld(ordered_keys[chunk*64],"NORM")
                            ids=T.simd.vci(chunk*64,"int32")
                            gt=T.simd.vcmp(z,threshold,m,"gt")
                            eq=T.simd.vcmp(z,threshold,m,"eq")
                            gp=T.simd.vadd(og,T.simd.vusqz(gt,"int32"),m)
                            ep=T.simd.vadd(oe,T.simd.vusqz(eq,"int32"),m)
                            take=T.simd.pand(eq,T.simd.vcmps(ep,top,m,"lt"),m)
                            T.simd.vscatter(ids,result[0],T.reinterpret(gp,"uint32x64"),gt)
                            T.simd.vscatter(ids,result[0],T.reinterpret(ep,"uint32x64"),take)
                            gc=T.simd.vcadd(T.simd.vdup(1,"int32",gt),m)
                            ec=T.simd.vcadd(T.simd.vdup(1,"int32",eq),m)
                            og=T.simd.vadd(og,T.simd.vdupv(gc,m),m)
                            oe=T.simd.vadd(oe,T.simd.vdupv(ec,m),m)
                    T.copy(result,O[output_row,0])

    @T.prim_func
    def main(Q:T.Tensor((batch*rows*32,128),"float8_e4m3fn"),K:T.Tensor((batch*keys,128),"float8_e4m3fn"),
             QS:T.Tensor((batch*rows,32),"float32"),KS:T.Tensor((batch*keys,),"float32"),
             W:T.Tensor((batch*rows,32),"float32"),O:T.Tensor((batch*rows,top),"int32")):
        with T.MixedKernel(launch_blocks) as (bx, sid):
            if core_count is None:
                process_group(Q, K, QS, KS, W, O, bx * group, sid)
            else:
                # Stripe the causal query groups across physical core slots.
                groups_on_core = (query_groups + launch_blocks - 1 - bx) // launch_blocks
                for step in T.serial(groups_on_core):
                    row = (bx + step * launch_blocks) * group
                    process_group(Q, K, QS, KS, W, O, row, sid)

    return main
