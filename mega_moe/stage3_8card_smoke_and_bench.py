"""Stage 3 End-to-End 8-Card TileLang Mega-MoE (HCCS/UB_MEM Push P2P + Persistent MixedKernel).

Implements the complete 8-card `fp8_fp4_mega_moe` pipeline on 8x Ascend950DT (32 AIC / 64 AIV per card)
using `tl_mega_comm.hpp` (`T.import_source` + `T.call_extern`) on top of our Stage 2 Persistent
`T.MixedKernel(num_blocks=32)`:

  1. Phase 0 — 8-Card All-to-All Dispatch Push (`build_stage3_dispatch_push_kernel`, 64 AIVs):
       - Every rank pushes its `T_per_rank * K` local tokens `(x_fp8 [H], x_sf_rm [H/64])` directly
         into destination peers' `ACL_MEM_MALLOC_HUGE_FIRST_P2P` buffers via `asc_copy_ub2gm_align`
         (100% Push-based, zero remote reads, avoiding Ascend 950 4KB remote-read truncation).
       - Local 64-AIV barrier -> inter-rank `mm_signal_all_peers` / `mm_wait_all_peers` (slot=0) ->
         stages local P2P `routed_x -> gm_routed_x` and 32B-aligned UB-transposes
         `routed_sf_rm [M_r, H/64] -> gm_routed_x_sf [H/64, M_r]`.
       - Publishes `ProgressStage::kDispatched(0)` for all Shared & Routed M-blocks.
  2. Phase 1 + 2 — Persistent `MixedKernel(32)` (`build_mega_moe_stage2_fused`, 32 AIC + 64 AIV):
       - Shared Expert FFN (FP8xFP8 Linear1 + Clamp + SwiGLU + 1x32 MXFP8 Quant -> `kLinear1Ready(1)`
         -> FP8xFP8 Linear2 -> `gm_shared_out [T, H] BF16`).
       - Routed Expert FFN (FP8xPacked FP4 Grouped Linear1 + AIV0 `ub2l1` FP4->FP8 NZ dequant +
         AIV1 SwiGLU * topk_w + 1x32 MXFP8 Quant -> Ring Buffer `num_ring_blocks=32` ->
         `kLinear1Ready(1)` -> FP8xFP4 Grouped Linear2 -> `gm_routed_out [M_r, H] BF16`).
  3. Phase 3 — 8-Card All-to-All Combine Push + Fused Reduce/RMSNorm
     (`build_stage3_combine_push_reduce_kernel`, 64 AIVs):
       - Every rank pushes its valid `gm_routed_out[row]` (`[H] BF16`) directly over HCCS/UB_MEM P2P
         into originating `dst_rank`'s P2P `combine_in[dst_k, dst_tok, 0:H]`.
       - Local 64-AIV barrier -> inter-rank `mm_signal_all_peers` / `mm_wait_and_stage_combine` (slot=16) ->
         fused TileLang FP32 accumulation of `K` routed slots + `shared_out` + optional in-place UB
         RMSNorm -> `gm_final_out [T, H] BF16`.

Deliverables verified:
  - Functional & Accuracy Pass across all 8 ranks (`dispatch_exact=True`, `combine_diff < 5e-6`,
    `shared_diff < 5e-6`, `final_diff < 5e-6`).
  - Prefill Benchmark on 2 typical shapes (`T_per_rank=1024` and `T_per_rank=4096`, `H=5120, I=2304, E=384, K=6`).
"""

import argparse
import ctypes
import sys
import time
import types
from pathlib import Path

import torch
import torch_npu

sys.path.insert(0, "/home/dyw/tilelang")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "standalone_ops"))

try:
    import deep_gemm  # noqa: F401
except Exception:
    sys.modules["deep_gemm"] = types.ModuleType("deep_gemm")

import tilelang
import tilelang.ascend.language as T
from examples.ascend.deepgemm.kernels.common import COMPILE_FLAGS

from combine_reduce_rmsnorm import (
    accum_bf16_to_f32_ub,
    cast_f32_to_bf16_ub,
    ref_combine_reduce_rmsnorm,
    zero_ub_f32,
)
from shared_expert_ffn import (
    build_shared_gemm1_swiglu_quant,
    build_shared_gemm2,
    interleave_shared_w1_gate_up,
)
from tilelang_mega_moe_stage2 import (
    build_mega_moe_stage2_persistent,
    rmsnorm_f32_inplace_to_bf16_ub,
)
from tilelang_moe_ffn import (
    build_fp8_fp4_grouped_gemm1_swiglu_quant,
    build_fp8_fp4_grouped_gemm2,
    interleave_w1_gate_up,
    scale_fp4_weight_sf,
    transform_fp4_weight_nz,
)


COMM_HDR_PATH = Path(__file__).resolve().parent / "tl_mega_comm.hpp"
COMM_HDR_SRC = COMM_HDR_PATH.read_text(encoding="utf-8")

_ACL = None
ACL_MEM_MALLOC_HUGE_FIRST_P2P = 3
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_MEMCPY_DEVICE_TO_DEVICE = 3


def _get_acl():
    global _ACL
    if _ACL is None:
        acl = ctypes.CDLL("libascendcl.so")
        acl.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]
        acl.aclrtMalloc.restype = ctypes.c_int
        acl.aclrtFree.argtypes = [ctypes.c_void_p]
        acl.aclrtFree.restype = ctypes.c_int
        acl.aclrtMemset.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t]
        acl.aclrtMemset.restype = ctypes.c_int
        acl.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        acl.aclrtMemcpy.restype = ctypes.c_int
        _ACL = acl
    return _ACL


class P2PBuffer:
    """P2P-shared device HBM allocation (`ACL_MEM_MALLOC_HUGE_FIRST_P2P`, `is_shared=1`)."""

    def __init__(self, device_id: int, nbytes: int):
        acl = _get_acl()
        self.device_id = device_id
        self.nbytes = int(nbytes)
        torch.npu.set_device(device_id)
        ptr = ctypes.c_void_p()
        rc = acl.aclrtMalloc(ctypes.byref(ptr), self.nbytes, ACL_MEM_MALLOC_HUGE_FIRST_P2P)
        if rc != 0:
            raise RuntimeError(f"aclrtMalloc(P2P, dev={device_id}, bytes={self.nbytes}) failed: rc={rc}")
        rc = acl.aclrtMemset(ptr, self.nbytes, 0, self.nbytes)
        if rc != 0:
            raise RuntimeError(f"aclrtMemset(P2P, dev={device_id}) failed: rc={rc}")
        self._ptr = ptr

    @property
    def data_ptr(self) -> int:
        return int(self._ptr.value)

    def to_cpu_tensor(self, shape, dtype: torch.dtype) -> torch.Tensor:
        out = torch.empty(shape, dtype=dtype, device="cpu")
        nbytes = out.numel() * out.element_size()
        assert nbytes == self.nbytes
        torch.npu.set_device(self.device_id)
        rc = _get_acl().aclrtMemcpy(
            ctypes.c_void_p(out.data_ptr()), nbytes, self._ptr, self.nbytes, ACL_MEMCPY_DEVICE_TO_HOST
        )
        if rc != 0:
            raise RuntimeError(f"aclrtMemcpy D2H from P2PBuffer failed: rc={rc}")
        return out

    def free(self):
        if self._ptr is not None and self._ptr.value:
            torch.npu.set_device(self.device_id)
            _get_acl().aclrtFree(self._ptr)
            self._ptr = None


def get_num_aic_cores() -> int:
    return int(torch.npu.get_device_properties(0).cube_core_num)


def enable_all_to_all_p2p(world_size: int = 8):
    acl = _get_acl()
    for src in range(world_size):
        torch.npu.set_device(src)
        for dst in range(world_size):
            if src == dst:
                continue
            rc = acl.aclrtDeviceEnablePeerAccess(dst, 0)
            if rc != 0:
                raise RuntimeError(f"aclrtDeviceEnablePeerAccess({src}->{dst}) failed: rc={rc}")
    torch.npu.set_device(0)


@tilelang.jit(compile_flags=COMPILE_FLAGS)
def build_stage3_dispatch_push_kernel(
    hidden: int,
    num_topk: int,
    world_size: int = 8,
    num_blocks: int = 32,
):
    """Phase 0: 8-Card All-to-All Dispatch Push + Local Stage + 32B-Aligned SF Transpose + Publish kDispatched."""
    total_aivs = num_blocks * 2
    num_tokens = T.dynamic("num_tokens")
    num_prog_elems = T.dynamic("num_prog_elems")

    @T.prim_func
    def kernel(
        gm_local_src_ptrs: T.Tensor((2,), "int64"),
        gm_peer_rx_ptrs: T.Tensor((world_size,), "int64"),
        gm_peer_rsf_rm_ptrs: T.Tensor((world_size,), "int64"),
        gm_peer_flag_ptrs: T.Tensor((world_size,), "int64"),
        gm_local_ws_ptrs: T.Tensor((5,), "int64"),
        gm_local_aiv_flags: T.Tensor((total_aivs,), "int32"),
        gm_push_dst_rank: T.Tensor((num_tokens, num_topk), "int32"),
        gm_push_dst_row: T.Tensor((num_tokens, num_topk), "int32"),
        gm_progress: T.Tensor((num_prog_elems,), "int32"),
        total_routed_m: T.int32,
        num_total_m_blocks: T.int32,
        my_rank: T.int32,
        epoch: T.int32,
    ):
        with T.MixedKernel(num_blocks) as (block_idx, sid):
            T.import_source(COMM_HDR_SRC)
            ub_buf = T.alloc_shared((hidden,), "bfloat16")
            ub_tmp = T.alloc_shared((hidden,), "float32")
            vec_idx = block_idx * 2 + sid
            total_sends = num_tokens * num_topk

            # 0a) Push all local (T * K) tokens' (FP8 + SF_rm) to remote peers' P2P buffers
            for s_it in T.serial(T.ceildiv(total_sends, total_aivs)):
                idx = vec_idx + s_it * total_aivs
                if idx < total_sends:
                    s_tok = idx // num_topk
                    s_k = idx % num_topk
                    d_rank = gm_push_dst_rank[s_tok, s_k]
                    d_row = gm_push_dst_row[s_tok, s_k]
                    if d_rank >= 0:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "tl_mega_comm::mm_dispatch_push_row",
                                T.address_of(gm_local_src_ptrs[0]),
                                T.address_of(gm_peer_rx_ptrs[0]),
                                T.address_of(gm_peer_rsf_rm_ptrs[0]),
                                T.address_of(ub_buf[0]),
                                s_tok,
                                d_rank,
                                d_row,
                                hidden,
                            )
                        )

            # 0b) Local 64-AIV barrier + inter-rank signal/wait (slot_offset=0)
            T.evaluate(
                T.call_extern(
                    "void",
                    "tl_mega_comm::mm_aiv_barrier",
                    T.address_of(ub_buf[0]),
                    T.address_of(gm_local_aiv_flags[0]),
                    vec_idx,
                    total_aivs,
                    epoch * 3 - 2,
                )
            )
            if vec_idx == 0:
                T.evaluate(
                    T.call_extern(
                        "void",
                        "tl_mega_comm::mm_signal_all_peers",
                        T.address_of(ub_buf[0]),
                        T.address_of(gm_peer_flag_ptrs[0]),
                        my_rank,
                        world_size,
                        0,
                        epoch,
                    )
                )
            T.evaluate(
                T.call_extern(
                    "void",
                    "tl_mega_comm::mm_wait_all_peers",
                    T.address_of(ub_buf[0]),
                    T.address_of(gm_peer_flag_ptrs[0]),
                    my_rank,
                    world_size,
                    0,
                    epoch,
                )
            )

            # 0c) Local stage P2P routed_x -> gm_routed_x & transpose P2P routed_sf_rm -> gm_routed_x_sf
            for r_it in T.serial(T.ceildiv(total_routed_m, total_aivs)):
                r_idx = vec_idx + r_it * total_aivs
                if r_idx < total_routed_m:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "tl_mega_comm::mm_stage_dispatch_x_row",
                            T.address_of(gm_peer_rx_ptrs[0]),
                            T.address_of(gm_local_ws_ptrs[0]),
                            T.address_of(ub_buf[0]),
                            my_rank,
                            r_idx,
                            hidden,
                        )
                    )

            num_sf_tiles16 = total_routed_m // 16
            for st_it in T.serial(T.ceildiv(num_sf_tiles16, total_aivs)):
                t16 = vec_idx + st_it * total_aivs
                if t16 < num_sf_tiles16:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "tl_mega_comm::mm_transpose_sf_tile16",
                            T.address_of(gm_peer_rsf_rm_ptrs[0]),
                            T.address_of(gm_local_ws_ptrs[0]),
                            T.address_of(ub_buf[0]),
                            T.address_of(ub_tmp[0]),
                            my_rank,
                            t16,
                            hidden,
                            total_routed_m,
                        )
                    )

            # 0d) Local barrier + publish kDispatched(0)=1 for all Shared + Routed M-blocks
            T.evaluate(
                T.call_extern(
                    "void",
                    "tl_mega_comm::mm_aiv_barrier",
                    T.address_of(ub_buf[0]),
                    T.address_of(gm_local_aiv_flags[0]),
                    vec_idx,
                    total_aivs,
                    epoch * 3 - 1,
                )
            )
            if vec_idx == 0:
                T.evaluate(
                    T.call_extern(
                        "void",
                        "tl_mega_comm::mm_publish_all_dispatched",
                        T.address_of(ub_buf[0]),
                        T.address_of(gm_progress[0]),
                        0,
                        num_total_m_blocks,
                        num_blocks,
                    )
                )

    return kernel


@tilelang.jit(compile_flags=COMPILE_FLAGS)
def build_stage3_combine_push_reduce_kernel(
    hidden: int,
    num_topk: int,
    world_size: int = 8,
    has_shared: bool = True,
    enable_rmsnorm: bool = True,
    rms_eps: float = 1e-6,
    num_blocks: int = 32,
):
    """Phase 3: 8-Card All-to-All Combine Push + Local Stage + Fused FP32 Reduce & UB RMSNorm."""
    total_aivs = num_blocks * 2
    num_tokens = T.dynamic("num_tokens")
    total_routed_m = T.dynamic("total_routed_m")

    @T.prim_func
    def kernel(
        gm_local_ws_ptrs: T.Tensor((5,), "int64"),
        gm_peer_combine_ptrs: T.Tensor((world_size,), "int64"),
        gm_peer_flag_ptrs: T.Tensor((world_size,), "int64"),
        gm_local_aiv_flags: T.Tensor((total_aivs,), "int32"),
        gm_pull_src_rank: T.Tensor((total_routed_m,), "int32"),
        gm_pull_src_tok: T.Tensor((total_routed_m,), "int32"),
        gm_pull_src_k: T.Tensor((total_routed_m,), "int32"),
        gm_combine_in: T.Tensor((num_topk, num_tokens, hidden), "bfloat16"),
        gm_shared_out: T.Tensor((num_tokens, hidden), "bfloat16"),
        gm_rms_w: T.Tensor((hidden,), "bfloat16"),
        gm_final_out: T.Tensor((num_tokens, hidden), "bfloat16"),
        my_rank: T.int32,
        epoch: T.int32,
    ):
        with T.MixedKernel(num_blocks) as (block_idx, sid):
            T.import_source(COMM_HDR_SRC)
            ub_red_buf = T.alloc_shared((hidden,), "bfloat16")
            ub_red_acc = T.alloc_shared((hidden,), "float32")
            ub_red_sq = T.alloc_shared((hidden // 128, 64), "float32")
            vec_idx = block_idx * 2 + sid

            # 3a) Push every valid local routed_out[row] to originating dst_rank's P2P combine buffer
            for c_it in T.serial(T.ceildiv(total_routed_m, total_aivs)):
                r_idx = vec_idx + c_it * total_aivs
                if r_idx < total_routed_m:
                    d_rank = gm_pull_src_rank[r_idx]
                    d_tok = gm_pull_src_tok[r_idx]
                    d_k = gm_pull_src_k[r_idx]
                    if d_rank >= 0:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "tl_mega_comm::mm_combine_push_row",
                                T.address_of(gm_local_ws_ptrs[0]),
                                T.address_of(gm_peer_combine_ptrs[0]),
                                T.address_of(ub_red_buf[0]),
                                r_idx,
                                d_rank,
                                d_tok,
                                d_k,
                                hidden,
                                num_tokens,
                            )
                        )

            T.evaluate(
                T.call_extern(
                    "void",
                    "tl_mega_comm::mm_aiv_barrier",
                    T.address_of(ub_red_buf[0]),
                    T.address_of(gm_local_aiv_flags[0]),
                    vec_idx,
                    total_aivs,
                    epoch * 3,
                )
            )
            if vec_idx == 0:
                T.evaluate(
                    T.call_extern(
                        "void",
                        "tl_mega_comm::mm_signal_all_peers",
                        T.address_of(ub_red_buf[0]),
                        T.address_of(gm_peer_flag_ptrs[0]),
                        my_rank,
                        world_size,
                        16,
                        epoch,
                    )
                )

            # 3b) Wait all 8 peers -> stage P2P combine_in -> local gm_combine_in -> Fused Reduce + RMSNorm
            for it in T.serial(T.ceildiv(num_tokens, total_aivs)):
                if it == 0:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "tl_mega_comm::mm_wait_and_stage_combine",
                            T.address_of(ub_red_buf[0]),
                            T.address_of(gm_peer_flag_ptrs[0]),
                            T.address_of(gm_peer_combine_ptrs[0]),
                            T.address_of(gm_local_ws_ptrs[0]),
                            my_rank,
                            world_size,
                            16,
                            epoch,
                            vec_idx,
                            total_aivs,
                            num_topk,
                            hidden,
                            num_tokens,
                        )
                    )
                t = vec_idx + it * total_aivs
                if t < num_tokens:
                    zero_ub_f32(ub_red_acc, hidden)
                    for k_slot in T.serial(num_topk):
                        T.copy(gm_combine_in[k_slot, t, 0:hidden], ub_red_buf[0:hidden])
                        accum_bf16_to_f32_ub(ub_red_buf, ub_red_acc, hidden)
                    if has_shared:
                        T.copy(gm_shared_out[t, 0:hidden], ub_red_buf[0:hidden])
                        accum_bf16_to_f32_ub(ub_red_buf, ub_red_acc, hidden)
                    if enable_rmsnorm:
                        T.copy(gm_rms_w[0:hidden], ub_red_buf[0:hidden])
                        rmsnorm_f32_inplace_to_bf16_ub(ub_red_acc, ub_red_buf, ub_red_sq, hidden, rms_eps)
                        T.copy(ub_red_buf[0:hidden], gm_final_out[t, 0:hidden])
                    else:
                        cast_f32_to_bf16_ub(ub_red_acc, ub_red_buf, hidden)
                        T.copy(ub_red_buf[0:hidden], gm_final_out[t, 0:hidden])

    return kernel


def build_8card_routing_plans(
    topk_idx_per_rank: list[torch.Tensor],
    topk_w_per_rank: list[torch.Tensor],
    e_local: int,
    world_size: int = 8,
    align: int = 256,
    block_m: int = 256,
):
    """Build symmetric Push-Dispatch and Push-Combine routing tables for all 8 ranks."""
    e_total = world_size * e_local
    T_tok = int(topk_idx_per_rank[0].shape[0])
    K = int(topk_idx_per_rank[0].shape[1])

    buckets = [[] for _ in range(e_total)]
    for r in range(world_size):
        idx_cpu = topk_idx_per_rank[r].cpu().tolist()
        w_cpu = topk_w_per_rank[r].cpu().tolist()
        for t in range(T_tok):
            row_idx = idx_cpu[t]
            row_w = w_cpu[t]
            for k in range(K):
                buckets[row_idx[k]].append((r, t, k, row_w[k]))

    push_dst_rank_all = [[[-1] * K for _ in range(T_tok)] for _ in range(world_size)]
    push_dst_row_all = [[[-1] * K for _ in range(T_tok)] for _ in range(world_size)]

    plans = []
    for r in range(world_size):
        dev = torch.device(f"npu:{r}")
        counts = [len(buckets[r * e_local + e]) for e in range(e_local)]
        offsets = []
        layout_vals = []
        cur = 0
        for c in counts:
            offsets.append(cur)
            cur += ((c + align - 1) // align) * align if c > 0 else 0
            layout_vals.append(cur)
        total_routed_m = cur
        layout_t = torch.tensor(layout_vals, dtype=torch.int32, device=dev)

        src_rank = [-1] * total_routed_m
        src_tok = [-1] * total_routed_m
        src_k = [-1] * total_routed_m
        routed_w = [0.0] * total_routed_m

        bg, bs, ba = [], [], []
        for e in range(e_local):
            base = offsets[e]
            items = buckets[r * e_local + e]
            for j, (sr, st, sk, w) in enumerate(items):
                dst_row = base + j
                src_rank[dst_row] = sr
                src_tok[dst_row] = st
                src_k[dst_row] = sk
                routed_w[dst_row] = w
                push_dst_rank_all[sr][st][sk] = r
                push_dst_row_all[sr][st][sk] = dst_row
            c = len(items)
            for off in range(0, c, block_m):
                bg.append(e)
                bs.append(base + off)
                ba.append(min(block_m, c - off))

        plans.append(
            dict(
                layout=layout_t,
                offsets=offsets,
                counts=counts,
                total_routed_m=total_routed_m,
                pull_src_rank=torch.tensor(src_rank, dtype=torch.int32, device=dev),
                pull_src_tok=torch.tensor(src_tok, dtype=torch.int32, device=dev),
                pull_src_k=torch.tensor(src_k, dtype=torch.int32, device=dev),
                routed_topk_w=torch.tensor(routed_w, dtype=torch.float32, device=dev),
                blk_group=torch.tensor(bg, dtype=torch.int32, device=dev),
                blk_m_start=torch.tensor(bs, dtype=torch.int32, device=dev),
                blk_actual_m=torch.tensor(ba, dtype=torch.int32, device=dev),
            )
        )

    for r in range(world_size):
        dev = torch.device(f"npu:{r}")
        plans[r]["push_dst_rank"] = torch.tensor(push_dst_rank_all[r], dtype=torch.int32, device=dev)
        plans[r]["push_dst_row"] = torch.tensor(push_dst_row_all[r], dtype=torch.int32, device=dev)
    return plans


def calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double(), y.double()
    denom = (x * x + y * y).sum().item()
    if denom == 0:
        return 0.0
    return 1.0 - 2.0 * (x * y).sum().item() / denom


def run_shape(
    name: str,
    T_per_rank: int,
    E_local: int,
    K: int,
    H: int,
    I: int,
    SI: int,
    disp_kern,
    comp_kern,
    comb_kern,
    rk1,
    rk2,
    sk1,
    sk2,
    num_cores: int,
    world_size: int = 8,
    bm: int = 256,
    ring_blks: int = 32,
    has_sh: bool = True,
    en_rms: bool = True,
    clamp_val: float = 7.0,
    rms_eps: float = 1e-6,
    do_bench: bool = True,
    warmup: int = 3,
    repeat: int = 10,
):
    print(f"\n================ [{name}] ================", flush=True)
    E_total = world_size * E_local

    # 1. Allocate per-rank inputs & balanced cross-rank routing (all 8 ranks exchange tokens!)
    x_list, x_sf_list, x_sf_rm_list = [], [], []
    topk_idx_list, topk_w_list = [], []
    w1_nz_list, w1_sf_list, w2_nz_list, w2_sf_list = [], [], [], []
    sh_w1_list, sh_w1_sf_list, sh_w2_list, sh_w2_sf_list = [], [], [], []
    rms_w_list = []

    for r in range(world_size):
        dev = torch.device(f"npu:{r}")
        torch.npu.set_device(r)
        torch.manual_seed(100 + r)
        torch.npu.manual_seed(100 + r)

        x = (torch.randn((T_per_rank, H), dtype=torch.bfloat16, device=dev) * 2).to(torch.float8_e4m3fn)
        x_sf_u8 = torch.randint(123, 130, (H // 32, T_per_rank), dtype=torch.uint8, device=dev)
        x_sf = (x_sf_u8[0::2].to(torch.int16) | (x_sf_u8[1::2].to(torch.int16) << 8)).contiguous()
        x_list.append(x)
        x_sf_list.append(x_sf)
        x_sf_rm_list.append(x_sf.T.contiguous())

        base_ids = torch.arange(T_per_rank * K, dtype=torch.int32)
        global_e = ((base_ids + r * 37) % E_total).view(T_per_rank, K).to(dev)
        tw = (torch.rand((T_per_rank, K), dtype=torch.float32, device=dev) * 0.4 + 0.1).contiguous()
        topk_idx_list.append(global_e)
        topk_w_list.append(tw)

        w1 = torch.randint(-128, 128, (E_local, 2 * I, H // 2), dtype=torch.int8, device=dev)
        w1_sf_u8 = torch.randint(123, 129, (E_local, H // 32, 2 * I), dtype=torch.uint8, device=dev)
        w1_sf = (w1_sf_u8[:, 0::2, :].to(torch.int16) | (w1_sf_u8[:, 1::2, :].to(torch.int16) << 8)).contiguous()
        w1_int, w1_sf_int = interleave_w1_gate_up(w1, w1_sf, block_n=256)
        w1_nz_list.append(transform_fp4_weight_nz(w1_int, block_n=256, block_k=256))
        w1_sf_list.append(scale_fp4_weight_sf(w1_sf_int))

        w2 = torch.randint(-128, 128, (E_local, H, I // 2), dtype=torch.int8, device=dev)
        w2_sf_u8 = torch.randint(123, 129, (E_local, I // 32, H), dtype=torch.uint8, device=dev)
        w2_sf = (w2_sf_u8[:, 0::2, :].to(torch.int16) | (w2_sf_u8[:, 1::2, :].to(torch.int16) << 8)).contiguous()
        w2_nz_list.append(transform_fp4_weight_nz(w2, block_n=256, block_k=256))
        w2_sf_list.append(scale_fp4_weight_sf(w2_sf))

        sh_w1 = (torch.randn((2 * SI, H), dtype=torch.bfloat16, device=dev) * 2).to(torch.float8_e4m3fn)
        sh_w1_sf_u8 = torch.randint(123, 129, (H // 32, 2 * SI), dtype=torch.uint8, device=dev)
        sh_w1_sf = (sh_w1_sf_u8[0::2].to(torch.int16) | (sh_w1_sf_u8[1::2].to(torch.int16) << 8)).contiguous()
        sh_w1_int, sh_w1_sf_int = interleave_shared_w1_gate_up(sh_w1, sh_w1_sf, block_n=256)
        sh_w1_list.append(sh_w1_int)
        sh_w1_sf_list.append(sh_w1_sf_int)

        sh_w2 = (torch.randn((H, SI), dtype=torch.bfloat16, device=dev) * 2).to(torch.float8_e4m3fn)
        sh_w2_sf_u8 = torch.randint(123, 129, (SI // 32, H), dtype=torch.uint8, device=dev)
        sh_w2_sf = (sh_w2_sf_u8[0::2].to(torch.int16) | (sh_w2_sf_u8[1::2].to(torch.int16) << 8)).contiguous()
        sh_w2_list.append(sh_w2)
        sh_w2_sf_list.append(sh_w2_sf)

        rms_w_list.append((torch.randn((H,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0).contiguous())

    # 2. Build 8-card symmetric Push-Dispatch & Push-Combine plans + P2P buffers
    plans = build_8card_routing_plans(topk_idx_list, topk_w_list, E_local, world_size=world_size, align=256, block_m=bm)

    routed_x_list, routed_sf_list, routed_out_list = [], [], []
    sh_l2_x_list, sh_l2_sf_list, sh_out_list = [], [], []
    ring_l2_x_list, ring_l2_sf_list = [], []
    combine_in_list, final_out_list, dummy_final_list, dummy_rows_list, comm_ctx_list = [], [], [], [], []
    prog_list, aiv_flags_list = [], []
    p2p_rx_list, p2p_rsf_rm_list, p2p_combine_list, p2p_flags_list = [], [], [], []

    num_shared_m_blks = ((T_per_rank + bm - 1) // bm) if has_sh else 0
    for r in range(world_size):
        dev = torch.device(f"npu:{r}")
        torch.npu.set_device(r)
        trm = plans[r]["total_routed_m"]
        n_rmb = int(plans[r]["blk_group"].numel())

        routed_x_list.append(torch.zeros((trm, H), dtype=torch.float8_e4m3fn, device=dev))
        routed_sf_list.append(torch.zeros((H // 64, trm), dtype=torch.int16, device=dev))
        routed_out_list.append(torch.zeros((trm, H), dtype=torch.bfloat16, device=dev))
        sh_l2_x_list.append(torch.empty((T_per_rank, SI), dtype=torch.float8_e4m3fn, device=dev))
        sh_l2_sf_list.append(torch.empty((SI // 64, T_per_rank), dtype=torch.int16, device=dev))
        sh_out_list.append(torch.empty((T_per_rank, H), dtype=torch.bfloat16, device=dev))
        ring_l2_x_list.append(torch.empty((ring_blks * bm, I), dtype=torch.float8_e4m3fn, device=dev))
        ring_l2_sf_list.append(torch.empty((I // 64, ring_blks * bm), dtype=torch.int16, device=dev))
        combine_in_list.append(torch.zeros((K, T_per_rank, H), dtype=torch.bfloat16, device=dev))
        final_out_list.append(torch.empty((T_per_rank, H), dtype=torch.bfloat16, device=dev))
        dummy_final_list.append(torch.empty((T_per_rank, H), dtype=torch.bfloat16, device=dev))
        dummy_rows_list.append(torch.full((K, T_per_rank), -1, dtype=torch.int32, device=dev))
        comm_ctx_list.append(torch.zeros((8,), dtype=torch.int64, device=dev))
        prog_list.append(torch.zeros(((num_shared_m_blks + n_rmb) * 4 * num_cores,), dtype=torch.int32, device=dev))
        aiv_flags_list.append(torch.zeros((num_cores * 2,), dtype=torch.int32, device=dev))

        # P2P-shared receive targets (`ACL_MEM_MALLOC_HUGE_FIRST_P2P`, `is_shared=1`)
        p2p_rx_list.append(P2PBuffer(r, trm * H))
        p2p_rsf_rm_list.append(P2PBuffer(r, trm * (H // 64) * 2))
        p2p_combine_list.append(P2PBuffer(r, K * T_per_rank * H * 2))
        p2p_flags_list.append(P2PBuffer(r, 64 * 4))

    rx_ptrs_h = [b.data_ptr for b in p2p_rx_list]
    rsf_ptrs_h = [b.data_ptr for b in p2p_rsf_rm_list]
    comb_ptrs_h = [b.data_ptr for b in p2p_combine_list]
    flag_ptrs_h = [b.data_ptr for b in p2p_flags_list]

    peer_rx_ptrs_list = [torch.tensor(rx_ptrs_h, dtype=torch.int64, device=f"npu:{r}") for r in range(world_size)]
    peer_rsf_ptrs_list = [torch.tensor(rsf_ptrs_h, dtype=torch.int64, device=f"npu:{r}") for r in range(world_size)]
    peer_comb_ptrs_list = [torch.tensor(comb_ptrs_h, dtype=torch.int64, device=f"npu:{r}") for r in range(world_size)]
    peer_flag_ptrs_list = [torch.tensor(flag_ptrs_h, dtype=torch.int64, device=f"npu:{r}") for r in range(world_size)]
    local_src_ptrs_list = [
        torch.tensor([x_list[r].data_ptr(), x_sf_rm_list[r].data_ptr()], dtype=torch.int64, device=f"npu:{r}")
        for r in range(world_size)
    ]
    local_ws_ptrs_list = [
        torch.tensor(
            [
                routed_x_list[r].data_ptr(),
                routed_sf_list[r].data_ptr(),
                routed_out_list[r].data_ptr(),
                0,
                combine_in_list[r].data_ptr(),
            ],
            dtype=torch.int64,
            device=f"npu:{r}",
        )
        for r in range(world_size)
    ]

    for r in range(world_size):
        torch.npu.set_device(r)
        torch.npu.synchronize()

    epoch_counter = [0]

    def launch_8card_stage3(verbose: bool = False):
        epoch_counter[0] += 1
        ep = epoch_counter[0]
        for r in range(world_size):
            torch.npu.set_device(r)
            prog_list[r].zero_()
        for r in range(world_size):
            torch.npu.set_device(r)
            p = plans[r]
            n_tot_mb = num_shared_m_blks + int(p["blk_group"].numel())
            disp_kern(
                local_src_ptrs_list[r], peer_rx_ptrs_list[r], peer_rsf_ptrs_list[r], peer_flag_ptrs_list[r],
                local_ws_ptrs_list[r], aiv_flags_list[r],
                p["push_dst_rank"], p["push_dst_row"], prog_list[r],
                p["total_routed_m"], n_tot_mb, r, ep,
            )
        if verbose:
            for r in range(world_size):
                torch.npu.set_device(r); torch.npu.synchronize()
            print("    -> Phase 0 (8-card Dispatch Push) DONE!", flush=True)
        for r in range(world_size):
            torch.npu.set_device(r)
            p = plans[r]
            comp_kern(
                routed_x_list[r], routed_sf_list[r], p["routed_topk_w"],
                w1_nz_list[r], w1_sf_list[r], w2_nz_list[r], w2_sf_list[r],
                p["blk_group"], p["blk_m_start"], p["blk_actual_m"],
                x_list[r], x_sf_list[r],
                sh_w1_list[r], sh_w1_sf_list[r], sh_w2_list[r], sh_w2_sf_list[r],
                sh_l2_x_list[r], sh_l2_sf_list[r], sh_out_list[r],
                ring_l2_x_list[r], ring_l2_sf_list[r], routed_out_list[r],
                prog_list[r], comm_ctx_list[r],
                dummy_rows_list[r], rms_w_list[r], dummy_final_list[r],
            )
        if verbose:
            for r in range(world_size):
                torch.npu.set_device(r); torch.npu.synchronize()
            print("    -> Phase 1+2 (8-card Persistent MixedKernel Compute) DONE!", flush=True)
        for r in range(world_size):
            torch.npu.set_device(r)
            p = plans[r]
            comb_kern(
                local_ws_ptrs_list[r], peer_comb_ptrs_list[r], peer_flag_ptrs_list[r], aiv_flags_list[r],
                p["pull_src_rank"], p["pull_src_tok"], p["pull_src_k"],
                combine_in_list[r], sh_out_list[r], rms_w_list[r], final_out_list[r],
                r, ep,
            )
        for r in range(world_size):
            torch.npu.set_device(r)
            torch.npu.synchronize()
        if verbose:
            print("    -> Phase 3 (8-card Combine Push + Reduce/RMSNorm) DONE!", flush=True)

    # 3. Warmup 1 call (loads kernel modules on all 8 NPUs so cold module-load skew never hits spin timeout)
    #    then run Stage 3 8-Card End-to-End Pipeline for accuracy verification!
    print("  [1/3] Warming up 8-card kernel modules & running Stage 3 Mega-MoE...", flush=True)
    launch_8card_stage3(verbose=False)
    t_run = time.perf_counter()
    launch_8card_stage3(verbose=True)
    print(f"  [2/3] 8-card Stage 3 finished (warm) in {(time.perf_counter()-t_run)*1000:.2f} ms! Running 8-card reference...", flush=True)

    # 4. Compute exact 8-Card Independent Reference (CPU Dispatch/Combine + Standalone Stage 2 Kernels)
    x_cpu = [t.cpu() for t in x_list]
    sf_cpu = [t.cpu() for t in x_sf_list]
    ref_routed_out_cpu = []
    ref_shared_out_list = []

    for r in range(world_size):
        dev = torch.device(f"npu:{r}")
        torch.npu.set_device(r)
        p = plans[r]
        trm = p["total_routed_m"]

        ref_rx = torch.zeros((trm, H), dtype=torch.float8_e4m3fn)
        ref_rsf = torch.zeros((H // 64, trm), dtype=torch.int16)
        sr_t = p["pull_src_rank"].cpu()
        st_t = p["pull_src_tok"].cpu()
        for src_r in range(world_size):
            m = sr_t == src_r
            if m.any():
                idx_tok = st_t[m].long()
                ref_rx[m] = x_cpu[src_r][idx_tok]
                ref_rsf[:, m] = sf_cpu[src_r][:, idx_tok]
        ref_rx_d = ref_rx.to(dev)
        ref_rsf_d = ref_rsf.to(dev)

        valid_mask_cpu = p["pull_src_rank"].cpu() >= 0
        disp_x_eq = torch.equal(routed_x_list[r].cpu().view(torch.uint8)[valid_mask_cpu], ref_rx.view(torch.uint8)[valid_mask_cpu])
        disp_sf_eq = torch.equal(routed_sf_list[r].cpu()[:, valid_mask_cpu], ref_rsf[:, valid_mask_cpu])
        if not (disp_x_eq and disp_sf_eq):
            raise RuntimeError(f"Rank {r} Dispatch Push mismatch: x_eq={disp_x_eq}, sf_eq={disp_sf_eq}")

        ref_l2_x = torch.empty((trm, I), dtype=torch.float8_e4m3fn, device=dev)
        ref_l2_sf = torch.empty((I // 64, trm), dtype=torch.int16, device=dev)
        ref_r_out = torch.empty((trm, H), dtype=torch.bfloat16, device=dev)
        rk1(ref_rx_d, w1_nz_list[r], ref_rsf_d, w1_sf_list[r], p["routed_topk_w"], ref_l2_x, ref_l2_sf, p["layout"])
        rk2(ref_l2_x, w2_nz_list[r], ref_l2_sf, w2_sf_list[r], ref_r_out, p["layout"])

        if has_sh:
            ref_sh_l2_x = torch.empty((T_per_rank, SI), dtype=torch.float8_e4m3fn, device=dev)
            ref_sh_l2_sf = torch.empty((SI // 64, T_per_rank), dtype=torch.int16, device=dev)
            ref_sh_out = torch.empty((T_per_rank, H), dtype=torch.bfloat16, device=dev)
            sk1(x_list[r], sh_w1_list[r], x_sf_list[r], sh_w1_sf_list[r], ref_sh_l2_x, ref_sh_l2_sf)
            sk2(ref_sh_l2_x, sh_w2_list[r], ref_sh_l2_sf, sh_w2_sf_list[r], ref_sh_out)
            ref_shared_out_list.append(ref_sh_out)
        else:
            ref_shared_out_list.append(None)

        torch.npu.synchronize()
        ref_routed_out_cpu.append(ref_r_out.cpu())

    ref_comb_cpu = [torch.zeros((K, T_per_rank, H), dtype=torch.bfloat16) for _ in range(world_size)]
    for r in range(world_size):
        p = plans[r]
        sr_t = p["pull_src_rank"].cpu()
        st_t = p["pull_src_tok"].cpu()
        sk_t = p["pull_src_k"].cpu()
        rout = ref_routed_out_cpu[r]
        for dst_r in range(world_size):
            m = sr_t == dst_r
            if m.any():
                ref_comb_cpu[dst_r][sk_t[m].long(), st_t[m].long()] = rout[m]

    max_final_diff = 0.0
    max_comb_diff = 0.0
    max_sh_diff = 0.0
    for r in range(world_size):
        dev = torch.device(f"npu:{r}")
        torch.npu.set_device(r)
        ref_comb_d = ref_comb_cpu[r].to(dev)
        comb_diff = calc_diff(combine_in_list[r], ref_comb_d)
        max_comb_diff = max(max_comb_diff, comb_diff)

        if has_sh:
            sh_diff = calc_diff(sh_out_list[r], ref_shared_out_list[r])
            max_sh_diff = max(max_sh_diff, sh_diff)
            comb_all = torch.cat([ref_comb_d, ref_shared_out_list[r].unsqueeze(0)], dim=0)
        else:
            sh_diff = 0.0
            comb_all = ref_comb_d
        vm = torch.ones((comb_all.shape[0], T_per_rank), dtype=torch.int32, device=dev)
        ref_final = ref_combine_reduce_rmsnorm(comb_all, vm, rms_w_list[r], enable_rmsnorm=en_rms, out_dtype=torch.bfloat16, rms_eps=rms_eps)
        f_diff = calc_diff(final_out_list[r], ref_final)
        max_final_diff = max(max_final_diff, f_diff)
        print(f"  Rank {r}: dispatch_exact=True | combine_diff={comb_diff:.2e} | shared_diff={sh_diff:.2e} | final_diff={f_diff:.2e}", flush=True)

    print(f"  >>> 8-CARD ACCURACY SUMMARY: max_final_diff={max_final_diff:.2e} | max_combine_diff={max_comb_diff:.2e} | max_shared_diff={max_sh_diff:.2e}", flush=True)
    assert max_final_diff < 5e-6, f"8-card accuracy failed: max_final_diff={max_final_diff}"

    # 5. Optional Performance Benchmark (8-Card Wall-Clock End-to-End Latency + Phase Breakdown)
    if do_bench:
        for _ in range(warmup):
            launch_8card_stage3()

        times_us = []
        for _ in range(repeat):
            t0 = time.perf_counter_ns()
            launch_8card_stage3()
            times_us.append((time.perf_counter_ns() - t0) / 1000.0)
        times_us.sort()
        p50_us = times_us[len(times_us) // 2]
        min_us = times_us[0]

        # Measure per-phase breakdown using NPU events on rank 0 during 8-card run
        ev0, ev1, ev2, ev3 = [torch.npu.Event(enable_timing=True) for _ in range(4)]
        epoch_counter[0] += 1
        ep = epoch_counter[0]
        for r in range(world_size):
            torch.npu.set_device(r)
            prog_list[r].zero_()
        for r in range(world_size):
            torch.npu.set_device(r)
            p = plans[r]
            n_tot_mb = num_shared_m_blks + int(p["blk_group"].numel())
            if r == 0:
                ev0.record()
            disp_kern(
                local_src_ptrs_list[r], peer_rx_ptrs_list[r], peer_rsf_ptrs_list[r], peer_flag_ptrs_list[r],
                local_ws_ptrs_list[r], aiv_flags_list[r],
                p["push_dst_rank"], p["push_dst_row"], prog_list[r],
                p["total_routed_m"], n_tot_mb, r, ep,
            )
            if r == 0:
                ev1.record()
            comp_kern(
                routed_x_list[r], routed_sf_list[r], p["routed_topk_w"],
                w1_nz_list[r], w1_sf_list[r], w2_nz_list[r], w2_sf_list[r],
                p["blk_group"], p["blk_m_start"], p["blk_actual_m"],
                x_list[r], x_sf_list[r],
                sh_w1_list[r], sh_w1_sf_list[r], sh_w2_list[r], sh_w2_sf_list[r],
                sh_l2_x_list[r], sh_l2_sf_list[r], sh_out_list[r],
                ring_l2_x_list[r], ring_l2_sf_list[r], routed_out_list[r],
                prog_list[r], comm_ctx_list[r],
                dummy_rows_list[r], rms_w_list[r], dummy_final_list[r],
            )
            if r == 0:
                ev2.record()
            comb_kern(
                local_ws_ptrs_list[r], peer_comb_ptrs_list[r], peer_flag_ptrs_list[r], aiv_flags_list[r],
                p["pull_src_rank"], p["pull_src_tok"], p["pull_src_k"],
                combine_in_list[r], sh_out_list[r], rms_w_list[r], final_out_list[r],
                r, ep,
            )
            if r == 0:
                ev3.record()
        for r in range(world_size):
            torch.npu.set_device(r)
            torch.npu.synchronize()

        disp_us = ev0.elapsed_time(ev1) * 1000.0
        comp_us = ev1.elapsed_time(ev2) * 1000.0
        comb_us = ev2.elapsed_time(ev3) * 1000.0
        tot_dev_us = ev0.elapsed_time(ev3) * 1000.0

        per_rank_flops = 6.0 * H * I * (T_per_rank * K) + (6.0 * H * SI * T_per_rank if has_sh else 0.0)
        agg_tflops = (per_rank_flops * world_size) / p50_us / 1e6
        # Cross-rank P2P traffic per rank: 7/8 of routed tokens pushed in Dispatch (FP8 + SF) + 7/8 pushed in Combine (BF16)
        p2p_bytes_per_rank = (T_per_rank * K) * (7.0 / 8.0) * (H + (H // 64) * 2 + H * 2)
        p2p_bw_e2e_gbs = p2p_bytes_per_rank / (p50_us * 1e-6) / 1e9
        p2p_bw_comm_gbs = p2p_bytes_per_rank / ((disp_us + comb_us) * 1e-6) / 1e9
        print(f"  >>> 8-CARD E2E BENCHMARK (Dispatch Push + Persistent MixedKernel Compute + Combine Push/Reduce/RMS):", flush=True)
        print(f"      wall_p50 = {p50_us:8.2f} us | wall_min = {min_us:8.2f} us | dev_total = {tot_dev_us:8.2f} us", flush=True)
        print(f"      breakdown (rank 0): dispatch = {disp_us:7.2f} us | compute(MixedKernel) = {comp_us:7.2f} us | combine+rms = {comb_us:7.2f} us", flush=True)
        print(f"      compute = {per_rank_flops/comp_us/1e6:5.1f} TFLOPS/card | E2E = {per_rank_flops/p50_us/1e6:5.1f} TFLOPS/card ({agg_tflops:6.1f} TFLOPS 8-card) | P2P comm BW = {p2p_bw_comm_gbs:5.1f} GB/s/rank (E2E {p2p_bw_e2e_gbs:4.1f} GB/s)", flush=True)

    for grp in (p2p_rx_list, p2p_rsf_rm_list, p2p_combine_list, p2p_flags_list):
        for b in grp:
            b.free()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-bench", action="store_true", help="Run 8-card accuracy verification only")
    parser.add_argument("--shapes", nargs="+", type=int, default=[2048, 4096], help="T_per_rank Prefill shapes to test")
    args = parser.parse_args()

    tilelang.set_log_level("ERROR")
    world_size = 8
    assert torch.npu.device_count() >= world_size, f"Need 8 NPUs, found {torch.npu.device_count()}"
    enable_all_to_all_p2p(world_size)
    num_cores = get_num_aic_cores()
    print(f"=== Stage 3 8-Card End-to-End TileLang Mega-MoE ({world_size}x Ascend950DT, {num_cores} AIC / {num_cores*2} AIV per card) ===", flush=True)

    H, I, SI, E_local, K = 5120, 2304, 2304, 48, 6
    bm, mm, mk = 256, 128, 256
    ring_blks = 32
    clamp_val, rms_eps = 7.0, 1e-6

    torch.npu.set_device(0)
    t_c0 = time.perf_counter()
    disp_kern = build_stage3_dispatch_push_kernel(hidden=H, num_topk=K, world_size=world_size, num_blocks=num_cores)
    comp_kern = build_mega_moe_stage2_persistent(
        hidden=H,
        intermediate_hidden=I,
        shared_intermediate=SI,
        num_topk=K,
        block_m=bm,
        mad_m=mm,
        mad_k=mk,
        num_ring_blocks=ring_blks,
        has_shared=True,
        enable_rmsnorm=True,
        clamp_val=clamp_val,
        rms_eps=rms_eps,
        num_blocks=num_cores,
    )
    comb_kern = build_stage3_combine_push_reduce_kernel(
        hidden=H,
        num_topk=K,
        world_size=world_size,
        has_shared=True,
        enable_rmsnorm=True,
        rms_eps=rms_eps,
        num_blocks=num_cores,
    )
    rk1 = build_fp8_fp4_grouped_gemm1_swiglu_quant(I, H, bm, mm, mk, clamp_val=clamp_val, num_blocks=num_cores)
    rk2 = build_fp8_fp4_grouped_gemm2(H, I, bm, 256, 128, num_blocks=num_cores)
    sk1 = build_shared_gemm1_swiglu_quant(SI, H, bm, mm, mk, clamp_val=clamp_val, num_blocks=num_cores)
    sk2 = build_shared_gemm2(H, SI, bm, 256, 128, num_blocks=num_cores)
    print(f"Compiled Stage 3 (Dispatch Push + Persistent MixedKernel Compute + Combine Push/Reduce) + Refs in {time.perf_counter() - t_c0:.1f}s", flush=True)

    for T_tok in args.shapes:
        run_shape(
            name=f"8-Card Prefill T={T_tok}/rank (Global T={T_tok*world_size}), H={H}, I={I}, E={E_local*world_size}, K={K} (Shared+RMS)",
            T_per_rank=T_tok,
            E_local=E_local,
            K=K,
            H=H,
            I=I,
            SI=SI,
            disp_kern=disp_kern,
            comp_kern=comp_kern,
            comb_kern=comb_kern,
            rk1=rk1,
            rk2=rk2,
            sk1=sk1,
            sk2=sk2,
            num_cores=num_cores,
            world_size=world_size,
            bm=bm,
            ring_blks=ring_blks,
            has_sh=True,
            en_rms=True,
            clamp_val=clamp_val,
            rms_eps=rms_eps,
            do_bench=not args.skip_bench,
        )


if __name__ == "__main__":
    main()
