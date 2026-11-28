import tilelang.ascend.language as T

def decode_score(batch,keys,tile=128):
    rows=batch
    # Put positions on GEMM's M axis so each vector subblock owns complete heads.
    if tile is None:
        tile=256 if rows>=128 and keys%256==0 else 64
    half=tile//2
    @T.prim_func
    def main(Q: T.Tensor((rows*32,128),"float8_e4m3fn"), K: T.Tensor((batch*keys,128),"float8_e4m3fn"),
             QS: T.Tensor((rows,32),"float32"), KS: T.Tensor((batch*keys,),"float32"),
             W: T.Tensor((rows,32),"float32"), Hi:T.Tensor((rows,keys),"uint8"),Lo:T.Tensor((rows,keys),"uint8"),U:T.Tensor((rows,keys),"uint32")):
        with T.MixedKernel(rows*(keys//tile)) as (bx,sid):
            row=bx//(keys//tile)
            col=(bx%(keys//tile))*tile
            a=T.alloc_l1((tile,128),"float8_e4m3fn")
            b=T.alloc_l1((32,128),"float8_e4m3fn")
            c=T.alloc_l0c((tile,32),"float32")
            z=T.alloc_shared((half+1,32),"float32")
            qs=T.alloc_shared((64,),"float32")
            ks=T.alloc_shared((half,),"float32")
            w=T.alloc_shared((64,),"float32")
            y=T.alloc_shared((half,),"float32")
            T.copy(K[row*keys+col,0],a)
            T.copy(Q[row*32,0],b)
            T.gemm(a,b,c,transpose_B=True,clear_accum=True)
            T.dual_copy(c,z[0:half,0:32])
            T.copy(QS[row,0],qs[0:32])
            T.copy(W[row,0],w[0:32])
            T.copy(KS[row*keys+col+sid*half],ks)
            with T.SimdVF():
                active=T.simd.pset(32,"PAT_VL32")
                one=T.simd.pset(32,"PAT_VL1")
                scale=T.simd.vld(qs[0],"NORM")
                weight=T.simd.vld(w[0],"NORM")
                combined=T.simd.vmul(scale,weight,active)
                for i in T.serial(half):
                    dots=T.simd.vld(z[i,0],"NORM")
                    rect=T.simd.vmaxs(dots,T.float32(0),active)
                    acc=T.simd.vcadd(T.simd.vmul(rect,combined,active),active)
                    total=T.simd.vmul(acc,T.simd.vld(ks[i],"BRC_B32"),one)
                    T.simd.vsts(y[i],total,one,"ONEPT_B32")
            hbuf=T.alloc_shared((half,),"uint8")
            lbuf=T.alloc_shared((half,),"uint8")
            ubuf=T.alloc_shared((half,),"uint32")
            with T.SimtVF(threads=64):
                for i in T.Parallel(half):
                    bits=T.reinterpret(y[i],"uint32")
                    word=(bits+T.uint32(32767)+((bits>>16)&1))>>16
                    u=T.if_then_else((word>>15)!=0,word^T.uint32(65535),word^T.uint32(32768))
                    hbuf[i]=T.Cast("uint8",u>>8)
                    lbuf[i]=T.Cast("uint8",u)
                    ubuf[i]=u
            T.copy(hbuf,Hi[row,col+sid*half])
            T.copy(lbuf,Lo[row,col+sid*half])
            T.copy(ubuf,U[row,col+sid*half])
    return main
