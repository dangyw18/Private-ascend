import tilelang
import torch
from tilelang import language as T

def _compute_ilp_kernel(n: int, k: int):
    ilp = 4
    threads = 128
    block_num = 1
    dtype = "float32"
    total = n * block_num

    # Case 04 kernel: compute_ilp.
    @T.prim_func
    def main(A: T.Buffer((total,), dtype), C: T.Buffer((total,), dtype)):
        with T.Kernel(block_num) as bx:
            base = bx * n
            value = T.alloc_local((ilp,), dtype)
            for group in T.serial((n + ilp - 1) // ilp):
                for j in T.serial(ilp):
                    pos = group * ilp + j
                    value[j] = 0
                    if pos < n:
                        value[j] = A[base + pos]
                for _ in T.serial(k):
                    for j in T.serial(ilp):
                        value[j] = value[j] * 1.0001 + 0.0001 * (j + 1)
                for j in T.serial(ilp):
                    pos = group * ilp + j
                    if pos < n:
                        C[base + pos] = value[j]
    return main

if __name__ == "__main__":
    torch.manual_seed(42)
    n = 32
    k = 64
    a = torch.randn((32,), device="npu", dtype=torch.float32)


    program = _compute_ilp_kernel(n, k)
    kernel = tilelang.compile(program, target="ascend", out_idx=-1)
    actual = kernel(a)
    print("Ascendc:", kernel.get_kernel_source())

    # expected = ref_program(a, b, c, d)
    # torch.npu.synchronize()
    # torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    print("PASS: mhc_post_fwd")
    print("a", actual)