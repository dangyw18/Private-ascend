"""Skip causal tiles and reuse K across a group of queries in the same GEMM."""
import tilelang.ascend.language as T

def prefill_score(batch,rows,keys,ratio,top,group=2,tile=256):
    half=group//2
    lanes=128
    @T.macro
    def ordered(x):
        bits=T.reinterpret(x,"uint32")
        word=(bits+T.uint32(32767)+((bits>>16)&1))>>16
        return T.if_then_else((word>>15)!=0,word^T.uint32(65535),word^T.uint32(32768))

    @T.prim_func
    def main(Q:T.Tensor((batch*rows*32,128),"float8_e4m3fn"),K:T.Tensor((batch*keys,128),"float8_e4m3fn"),
             QS:T.Tensor((batch*rows,32),"float32"),KS:T.Tensor((batch*keys,),"float32"),
             W:T.Tensor((batch*rows,32),"float32"),O:T.Tensor((batch*rows,top),"int32")):
        with T.MixedKernel(batch) as (bx,sid):
            row=bx
            y=T.alloc_shared((half,keys),"float32")
            for part in T.serial(keys//tile):
                col=part*tile
                kb=row*keys+col
                if col<keys:
                    a=T.alloc_l1((group*32,128),"float8_e4m3fn")
                    b=T.alloc_l1((tile,128),"float8_e4m3fn")
                    c=T.alloc_l0c((group*32,tile),"float32")
                    z=T.alloc_shared((half*32,tile),"float32")
                    qs=T.alloc_shared((half,32),"float32")
                    w=T.alloc_shared((half,32),"float32")
                    ks=T.alloc_shared((tile,),"float32")
                    T.copy(Q[row*32,0],a[0:32,0:128])
                    T.copy(Q[row*32,0],a[32:64,0:128])
                    T.copy(K[kb,0],b)
                    T.gemm(a,b,c,transpose_B=True,clear_accum=True)
                    T.dual_copy(c,z)
                    T.copy(QS[row,0],qs)
                    T.copy(W[row,0],w)
                    T.copy(KS[kb],ks)
                    with T.SimdVF():
                        m=T.simd.pset(32)
                        for g in T.serial(half):
                            for j in T.serial(tile//64):
                                acc=T.simd.alloc_var("float32")
                                acc=T.simd.vdup(T.float32(0),"float32",m)
                                for h in T.serial(32):
                                    wh=T.simd.vmul(T.simd.vld(qs[g,h],"BRC_B32"),T.simd.vld(w[g,h],"BRC_B32"),m)
                                    dot=T.simd.vmaxs(T.simd.vld(z[g*32+h,j*64],"NORM"),T.float32(0),m)
                                    acc=T.simd.vadd(acc,T.simd.vmul(dot,wh,m),m)
                                out=T.simd.vmul(acc,T.simd.vld(ks[j*64],"NORM"),m)
                                T.simd.vsts(y[g,col+j*64],out,m,"NORM_B32")
            if sid==0:
                for g in T.serial(half):
                    output_row=row
                    valid=keys
                    if valid<top:
                        with T.SimtVF(threads=128):
                            for i in T.Parallel(top):
                                O[output_row,i]=T.if_then_else(i<valid,i,-1)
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
    return main
