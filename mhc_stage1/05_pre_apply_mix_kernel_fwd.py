import math
import torch
import tilelang
from tilelang import language as T


def _mhc_pre_apply_mix_fwd(
    mhc_mult: int,
    hidden: int,
    n_thr: int = 128,
    h_blk: int = 1024,
):
    n = T.dynamic('n')
    h = hidden
    mhc = mhc_mult
    h_blk = math.gcd(h_blk, hidden)

    @T.prim_func
    def main(
        x: T.Tensor[(n, mhc, h), T.bfloat16],
        mix: T.Tensor[(n, mhc), T.float32],
        o: T.Tensor[(n, h), T.bfloat16],
    ) -> None:
        with T.Kernel(n) as pid_n:
            mix_shared = T.alloc_shared(mhc, T.float32)
            T.copy(mix[pid_n, 0], mix_shared)

            for i0_h in T.Pipelined(h // h_blk, num_stages=2):
                xs = T.alloc_shared((mhc, h_blk), T.bfloat16)
                T.copy(x[pid_n, 0, i0_h * h_blk], xs)

                os = T.alloc_shared(h_blk, T.float32)
                with T.SimtVF(threads=n_thr):
                    for i1_h in T.Parallel(h_blk):
                        os[i1_h] = 0.0

                for i_mhc in T.serial(mhc):
                    with T.SimtVF(threads=n_thr):
                        xl = T.alloc_fragment((mhc, h_blk), T.float32)
                        ol = T.alloc_fragment(h_blk, T.float32)
                        mixl = T.alloc_fragment(mhc, T.float32)
                        T.copy(os, ol)
                        T.copy(xs, xl)
                        T.copy(mix_shared, mixl)
                        for i1_h in T.Parallel(h_blk):
                            ol[i1_h] += mixl[i_mhc] * xl[i_mhc, i1_h]
                        T.copy(ol, os)

                with T.SimtVF(threads=n_thr):
                    T.copy(os, o[pid_n, i0_h * h_blk])

    return main


def ref_program(
    x: torch.Tensor,          # (n, mhc, h) bfloat16
    mix: torch.Tensor,        # (n, mhc) float32
) -> torch.Tensor:
    # 先将 x 转为 float32 计算，再转回 bfloat16 以匹配内核输出
    return (mix.unsqueeze(-1).float() * x.float()).sum(dim=1).to(torch.bfloat16)

if __name__ == "__main__":
    torch.manual_seed(42)

    # 参数
    num_tokens = 128
    mhc_mult = 4
    hidden = 1280
    n_thr = 128
    h_blk = 1024   # 会被 gcd 调整为 256

    # ---------- 关键修正：使用 bfloat16 ----------
    x = torch.randn((num_tokens, mhc_mult, hidden), device="npu", dtype=torch.bfloat16)
    mix = torch.randn((num_tokens, mhc_mult), device="npu", dtype=torch.float32)

    program = _mhc_pre_apply_mix_fwd(mhc_mult, hidden, n_thr, h_blk)
    kernel = tilelang.compile(
        program,
        target="ascend",
        out_idx=-1,
    )

    actual = kernel(x, mix)
    reference = ref_program(x, mix)

    torch.npu.synchronize()
    print("actual:", actual)
    print("reference:", reference)
    # bfloat16 精度较低，使用较大的容忍误差
    torch.testing.assert_close(actual, reference, rtol=1e-2, atol=1e-2)
    
    print("PASS: _mhc_pre_apply_mix_fwd (bfloat16 test)")


# @tilelang.jit(pass_configs=_PASS_CONFIGS, out_idx=[4])
# def _mhc_pre_apply_mix_bwd(
#     mhc_mult: int,
#     hidden: int,
#     n_thr: int = 128,
#     h_blk: int = 1024,
# ) -> tilelang.JITKernel:
#     n = T.dynamic('n')
#     h = hidden
#     mhc = mhc_mult

#     h_blk = math.gcd(h_blk, hidden)

#     @T.prim_func
#     def _mhc_pre_apply_mix_bwd_kernel(
#         o_grad: T.Tensor[(n, h), T.float32],
#         x: T.Tensor[(n, mhc, h), T.float32],
#         mix: T.Tensor[(n, mhc), T.float32],
#         x_grad: T.Tensor[(n, mhc, h), T.float32],
#         mix_grad: T.Tensor[(n, mhc), T.float32],
#     ) -> None:
#         with T.Kernel(n, threads=n_thr) as pid_n:
#             mixl = T.alloc_fragment(mhc, T.float32)
#             T.copy(mix[pid_n, 0], mixl, disable_tma=True)

#             mgl = T.alloc_reducer(mhc, T.float32, replication='all')
#             T.fill(mgl, 0)

#             for i0_h in T.Pipelined(h // h_blk, num_stages=2):
#                 ogs = T.alloc_shared(h_blk, T.float32)
#                 ogl = T.alloc_fragment(h_blk, T.float32)
#                 T.copy(o_grad[pid_n, i0_h * h_blk], ogs, disable_tma=True)
#                 T.copy(ogs, ogl, disable_tma=True)

#                 xs = T.alloc_shared((mhc, h_blk), T.float32)
#                 xl = T.alloc_fragment((mhc, h_blk), T.float32)
#                 T.copy(x[pid_n, 0, i0_h * h_blk], xs, disable_tma=True)
#                 T.copy(xs, xl, disable_tma=True)

#                 xgs = T.alloc_shared((mhc, h_blk), T.float32)
#                 xgl = T.alloc_fragment((mhc, h_blk), T.float32)
#                 T.copy(x_grad[pid_n, 0, i0_h * h_blk], xgs, disable_tma=True)
#                 T.copy(xgs, xgl, disable_tma=True)

#                 for i_mhc, i1_h in T.Parallel(mhc, h_blk):
#                     mgl[i_mhc] += ogl[i1_h] * xl[i_mhc, i1_h]
#                     xgl[i_mhc, i1_h] += mixl[i_mhc] * ogl[i1_h]

#                 T.copy(xgl, x_grad[pid_n, 0, i0_h * h_blk], disable_tma=True)

#             T.finalize_reducer(mgl)
#             T.copy(mgl, mix_grad[pid_n, 0], disable_tma=True)

#     return _mhc_pre_apply_mix_bwd_kernel
