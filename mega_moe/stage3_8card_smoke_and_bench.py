"""Stage 3 Minimal Verification Loop (8-Card Ascend 950DT):
1. 8-card MixedKernel + T.import_source + T.call_extern smoke test:
   - AIV1 (sid==1): T.call_extern Dispatch Pull FP8 X + INT16 SF from all 8 ranks via UB_MEM SymBuffer -> publish kDispatched
   - AIC (Cube):    T.call_extern wait kDispatched -> native TileLang Cube MXFP8 GEMM -> publish kLinear2Ready
   - AIV1 (sid==1): T.call_extern Combine Push BF16 output back to source ranks -> publish combine_ready_prefix
   - AIV0 (sid==0): T.call_extern wait all 8 peers' combine_ready_prefix -> reset progress for next round
   - Verify bit-exactness across all 8 ranks over 5 consecutive rounds of symmetric buffer reuse (zero deadlocks).
2. 8-card Dispatch Pull (FP8 + SF) & Combine Push (BF16) bandwidth microbenchmark via T.call_extern.
"""

import ctypes
import os
import sys
import time
import numpy as np
import torch
import torch_npu

sys.path.insert(0, "/home/dyw/tilelang")

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend import distributed as dist
from examples.ascend.deepgemm.kernels.common import COMPILE_FLAGS

NUM_RANKS = 8
NUM_BLOCKS = 28  # Ascend950DT_9572 has 28 AIC / 56 AIV

with open("/home/dyw/mega_moe/tl_mega_comm.hpp", "r", encoding="utf-8") as f:
    TL_MEGA_COMM_SRC = f.read()


def align_up(x: int, align: int = 512) -> int:
    return ((x + align - 1) // align) * align


class Stage3Workspace:
    """512B-aligned symmetric workspace offsets inside each rank's UB_MEM window."""
    def __init__(self, max_rows_per_peer: int, max_hidden: int):
        total_rows = NUM_RANKS * max_rows_per_peer
        off = 0
        self.in_x_off = off; off = align_up(off + max_rows_per_peer * max_hidden)
        self.in_sf_off = off; off = align_up(off + max_rows_per_peer * (max_hidden // 64) * 2)
        self.l1_x_off = off; off = align_up(off + total_rows * max_hidden)
        self.l1_sf_off = off; off = align_up(off + total_rows * (max_hidden // 64) * 2)
        self.routed_out_off = off; off = align_up(off + total_rows * max_hidden * 2)
        self.combine_in_off = off; off = align_up(off + total_rows * max_hidden * 2)
        self.progress_off = off; off = align_up(off + 3 * 32 * 128)
        self.prefix_off = off; off = align_up(off + NUM_RANKS * 128)
        self.total_bytes = off


@tilelang.jit(compile_flags=COMPILE_FLAGS)
def build_stage3_smoke_kernel(rows_per_peer: int, hidden: int, num_blocks: int = NUM_BLOCKS):
    """8-card MixedKernel: AIV1 Dispatch Pull -> AIC TileLang Cube GEMM -> AIV1 Combine Push -> AIV0 Sync/Cleanup."""
    total_rows = NUM_RANKS * rows_per_peer
    assert total_rows % 16 == 0 and hidden % 128 == 0
    # Smoke test uses small GEMM (total_rows x hidden) x (hidden x hidden)^T -> (total_rows x hidden) BF16
    # Tile: BLOCK_M = total_rows (e.g. 128), BLOCK_N = 128, BLOCK_K = 128
    BLOCK_M = total_rows
    BLOCK_N = 128
    BLOCK_K = 128
    num_n_tiles = hidden // BLOCK_N
    num_k_tiles = hidden // BLOCK_K
    sf_k = hidden // 64
    ub_comm_bytes = 64 + 4 * hidden * 2  # enough for 3 pull stages or 4 push stages

    @T.prim_func
    def kernel(
        sym_base: T.int64,
        peer_offsets: T.Tensor((NUM_RANKS,), "int64"),
        gm_l1_x: T.Tensor((total_rows, hidden), "float8_e4m3fn"),
        gm_w: T.Tensor((hidden, hidden), "float8_e4m3fn"),
        gm_sfa: T.Tensor((sf_k, total_rows), "int16"),
        gm_sfb: T.Tensor((sf_k, hidden), "int16"),
        gm_routed_out: T.Tensor((total_rows, hidden), "bfloat16"),
        rank_idx: T.int32,
        round_idx: T.int32,
        in_x_off: T.int64,
        in_sf_off: T.int64,
        l1_x_off: T.int64,
        l1_sf_off: T.int64,
        routed_out_off: T.int64,
        combine_in_off: T.int64,
        progress_off: T.int64,
        prefix_off: T.int64,
    ):
        with T.MixedKernel(num_blocks) as (block_idx, sid):
            T.import_source(TL_MEGA_COMM_SRC)
            l1a = T.alloc_l1((BLOCK_M, BLOCK_K), "float8_e4m3fn")
            l1b = T.alloc_l1((BLOCK_N, BLOCK_K), "float8_e4m3fn")
            l1_sfa = T.alloc_l1((BLOCK_M, BLOCK_K // 64), "int16")
            l1_sfb = T.alloc_l1((BLOCK_N, BLOCK_K // 64), "int16")
            l0a = T.alloc_l0a((BLOCK_M, BLOCK_K), "float8_e4m3fn")
            l0b = T.alloc_l0b((BLOCK_N, BLOCK_K), "float8_e4m3fn")
            l0_sfa = T.alloc_l0a_sf(l0a, sf_dtype="int16")
            l0_sfb = T.alloc_l0b_sf(l0b, sf_dtype="int16")
            l0c = T.alloc_l0c((BLOCK_M, BLOCK_N), "float32")
            ub_comm = T.alloc_shared((ub_comm_bytes,), "uint8")

            # --- AIV1: Dispatch Pull FP8 X + SF -> publish kDispatched ---
            if sid == 1:
                T.evaluate(
                    T.call_extern(
                        "void",
                        "tl_mega::aiv1_dispatch_pull_fp8_sf",
                        sym_base,
                        T.address_of(peer_offsets[0]),
                        T.address_of(ub_comm[0]),
                        rank_idx,
                        NUM_RANKS,
                        block_idx,
                        num_blocks,
                        rows_per_peer,
                        hidden,
                        in_x_off,
                        in_sf_off,
                        l1_x_off,
                        l1_sf_off,
                        progress_off,
                    )
                )

            # --- AIC: Wait kDispatched -> Native TileLang Cube MXFP8 GEMM -> publish gemm_done ---
            dispatched_ready = T.call_extern("int32", "tl_mega::aic_wait_dispatched", sym_base, progress_off, num_blocks)
            if dispatched_ready != 0:
                T.set_mmad_direction("n")
                for n_tile in T.serial(block_idx, num_n_tiles, num_blocks):
                    n_idx = n_tile * BLOCK_N
                    for k_tile in T.serial(num_k_tiles):
                        k_idx = k_tile * BLOCK_K
                        sf_idx = k_idx // 64
                        T.copy(gm_l1_x[0:BLOCK_M, k_idx : k_idx + BLOCK_K], l1a[0:BLOCK_M, 0:BLOCK_K])
                        T.copy(gm_w[n_idx : n_idx + BLOCK_N, k_idx : k_idx + BLOCK_K], l1b[0:BLOCK_N, 0:BLOCK_K])
                        T.copy(gm_sfa[sf_idx : sf_idx + BLOCK_K // 64, 0:BLOCK_M], l1_sfa[0:BLOCK_M, 0 : BLOCK_K // 64], transpose=True)
                        T.copy(gm_sfb[sf_idx : sf_idx + BLOCK_K // 64, n_idx : n_idx + BLOCK_N], l1_sfb[0:BLOCK_N, 0 : BLOCK_K // 64], transpose=True)
                        T.copy(l1a[0:BLOCK_M, 0:BLOCK_K], l0a[0:BLOCK_M, 0:BLOCK_K])
                        T.copy(l1b[0:BLOCK_N, 0:BLOCK_K], l0b[0:BLOCK_N, 0:BLOCK_K])
                        T.copy(l1_sfa[0:BLOCK_M, 0 : BLOCK_K // 64], l0_sfa[0:BLOCK_M, 0 : BLOCK_K // 64])
                        T.copy(l1_sfb[0:BLOCK_N, 0 : BLOCK_K // 64], l0_sfb[0:BLOCK_N, 0 : BLOCK_K // 64])
                        T.gemm_blockscaled(
                            l0a,
                            l0b,
                            l0c,
                            transpose_B=True,
                            clear_accum=(k_tile == 0),
                            unit_flag_ctrl=T.Select(k_tile == num_k_tiles - 1, 3, 2),
                            SFA=l0_sfa,
                            SFB=l0_sfb,
                        )
                    T.copy(l0c[0:BLOCK_M, 0:BLOCK_N], gm_routed_out[0:BLOCK_M, n_idx : n_idx + BLOCK_N], unit_flag_ctrl=3)
                T.evaluate(T.call_extern("void", "tl_mega::aic_publish_gemm_done", sym_base, progress_off, block_idx))

            # --- AIV1: Wait kLinear2Ready -> Combine Push BF16 -> signal combine_ready_prefix ---
            if sid == 1:
                T.evaluate(
                    T.call_extern(
                        "void",
                        "tl_mega::aiv1_combine_push_bf16",
                        sym_base,
                        T.address_of(peer_offsets[0]),
                        T.address_of(ub_comm[0]),
                        rank_idx,
                        NUM_RANKS,
                        block_idx,
                        num_blocks,
                        rows_per_peer,
                        hidden,
                        routed_out_off,
                        combine_in_off,
                        progress_off,
                        prefix_off,
                        round_idx,
                        1,
                    )
                )

            # --- AIV0: Wait all 8 peers' combine_ready_prefix -> reset progress for next round ---
            if sid == 0:
                T.evaluate(
                    T.call_extern(
                        "void",
                        "tl_mega::aiv0_wait_combine_and_cleanup",
                        sym_base,
                        NUM_RANKS,
                        block_idx,
                        num_blocks,
                        progress_off,
                        prefix_off,
                        round_idx,
                    )
                )

    return kernel


@tilelang.jit(compile_flags=COMPILE_FLAGS)
def build_comm_bw_kernel(hidden: int, mode: str, num_blocks: int = NUM_BLOCKS):
    """Pure 8-card Dispatch Pull (FP8+SF) or Combine Push (BF16) bandwidth microbenchmark via T.call_extern."""
    ub_comm_bytes = 64 + 4 * hidden * 2

    @T.prim_func
    def kernel(
        sym_base: T.int64,
        peer_offsets: T.Tensor((NUM_RANKS,), "int64"),
        rank_idx: T.int32,
        rows_per_peer: T.int32,
        round_idx: T.int32,
        in_x_off: T.int64,
        in_sf_off: T.int64,
        l1_x_off: T.int64,
        l1_sf_off: T.int64,
        routed_out_off: T.int64,
        combine_in_off: T.int64,
        progress_off: T.int64,
        prefix_off: T.int64,
    ):
        with T.MixedKernel(num_blocks) as (block_idx, sid):
            T.import_source(TL_MEGA_COMM_SRC)
            ub_comm = T.alloc_shared((ub_comm_bytes,), "uint8")
            if mode == "pull":
                if sid == 1:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "tl_mega::aiv1_dispatch_pull_fp8_sf",
                            sym_base,
                            T.address_of(peer_offsets[0]),
                            T.address_of(ub_comm[0]),
                            rank_idx,
                            NUM_RANKS,
                            block_idx,
                            num_blocks,
                            rows_per_peer,
                            hidden,
                            in_x_off,
                            in_sf_off,
                            l1_x_off,
                            l1_sf_off,
                            progress_off,
                        )
                    )
            else:
                if sid == 1:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "tl_mega::aiv1_combine_push_bf16",
                            sym_base,
                            T.address_of(peer_offsets[0]),
                            T.address_of(ub_comm[0]),
                            rank_idx,
                            NUM_RANKS,
                            block_idx,
                            num_blocks,
                            rows_per_peer,
                            hidden,
                            routed_out_off,
                            combine_in_off,
                            progress_off,
                            prefix_off,
                            round_idx,
                            0,
                        )
                    )

    return kernel


def acl_memcpy_h2d(mesh, dev, dst_addr: int, arr: np.ndarray):
    arr = np.ascontiguousarray(arr)
    mesh._n.device(dev)
    mesh._n.copy(dst_addr, arr.nbytes, arr.ctypes.data, arr.nbytes, 1)  # ACL_MEMCPY_HOST_TO_DEVICE=1


def acl_memcpy_d2h(mesh, dev, src_addr: int, arr: np.ndarray):
    mesh._n.device(dev)
    mesh._n.copy(arr.ctypes.data, arr.nbytes, src_addr, arr.nbytes, 2)  # ACL_MEMCPY_DEVICE_TO_HOST=2


def acl_memset_zero(mesh, dev, dst_addr: int, nbytes: int):
    zeros = np.zeros((nbytes,), dtype=np.uint8)
    acl_memcpy_h2d(mesh, dev, dst_addr, zeros)


def run_all():
    tilelang.set_log_level("ERROR")
    devices = list(range(NUM_RANKS))
    print(f"Initializing 8-card UB_MEM symmetric mesh on devices {devices}...", flush=True)
    mesh = dist.init_mesh(devices, (NUM_RANKS,))
    try:
        local_bases = [w[0] for w in mesh._windows]
        capacities = [w[1] for w in mesh._windows]
        peer_ptrs = [w[2] for w in mesh._windows]
        print(f"UB_MEM symmetric window initialized! min_capacity={min(capacities) / (1024**2):.1f} MiB/rank", flush=True)

        # Build peer_offsets tensors on each NPU device (exact SymBuffer::offsets)
        peer_offsets_npu = []
        for r in range(NUM_RANKS):
            offs = [0 if p == r else int(peer_ptrs[r][p]) - int(local_bases[r]) for p in range(NUM_RANKS)]
            peer_offsets_npu.append(torch.tensor(offs, dtype=torch.int64, device=f"npu:{r}"))

        # =====================================================================
        # PART 1: Stage 3 Minimal Verification Loop (8-Card Smoke Test, 5 Rounds)
        # =====================================================================
        rows_per_peer = 16  # total_rows = 8 * 16 = 128
        hidden = 256
        total_rows = NUM_RANKS * rows_per_peer
        ws_smoke = Stage3Workspace(rows_per_peer, hidden)
        print(f"\n=== Part 1: 8-Card Stage 3 MixedKernel Smoke Test (rows/peer={rows_per_peer}, H={hidden}, 5 consecutive rounds) ===", flush=True)

        smoke_kernel = build_stage3_smoke_kernel(rows_per_peer, hidden, num_blocks=NUM_BLOCKS)

        # Zero workspace control regions on all 8 ranks
        for r in range(NUM_RANKS):
            acl_memset_zero(mesh, r, local_bases[r], ws_smoke.total_bytes)

        # Per-rank weights W (small exact integers in FP8) and unit SFs
        rng = np.random.default_rng(2026)
        weights_f32 = [rng.integers(-2, 3, (hidden, hidden)).astype(np.float32) for _ in range(NUM_RANKS)]
        w_npu = [torch.from_numpy(w).to(device=f"npu:{r}", dtype=torch.float8_e4m3fn).contiguous() for r, w in enumerate(weights_f32)]
        sfa_npu = [torch.full((hidden // 64, total_rows), 0x7F7F, dtype=torch.int16, device=f"npu:{r}") for r in range(NUM_RANKS)]
        sfb_npu = [torch.full((hidden // 64, hidden), 0x7F7F, dtype=torch.int16, device=f"npu:{r}") for r in range(NUM_RANKS)]

        # Also create torch views/copies for gm_l1_x and gm_routed_out:
        # Note: in our smoke test, we pass torch tensors backed by UB_MEM via dlpack/from_blob?
        # Even simpler & zero-UB-risk: check if torch_npu can wrap raw pointers OR copy/use symmetric pointers!
        # Let's wrap local_bases[r] + offset using a tiny helper or test via aclrtMemcpy?
        # WAIT: gm_l1_x and gm_routed_out MUST point to local_bases[r] + l1_x_off / routed_out_off!
        # Let's construct zero-copy torch.Tensor views over UB_MEM pointers using torch.ops / ctypes?
        # Check if torch_npu supports __cuda_array_interface__ or ctypes pointer wrapping!
        raise_if_no_wrap = False
        import torch_npu  # already imported

        # Wrap raw NPU device pointer as a zero-copy torch.Tensor via DLPack!
        class _DLDevice(ctypes.Structure):
            _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]
        class _DLDataType(ctypes.Structure):
            _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]
        class _DLTensor(ctypes.Structure):
            _fields_ = [
                ("data", ctypes.c_void_p),
                ("device", _DLDevice),
                ("ndim", ctypes.c_int),
                ("dtype", _DLDataType),
                ("shape", ctypes.POINTER(ctypes.c_int64)),
                ("strides", ctypes.POINTER(ctypes.c_int64)),
                ("byte_offset", ctypes.c_uint64),
            ]
        class _DLManagedTensor(ctypes.Structure):
            _fields_ = [
                ("dl_tensor", _DLTensor),
                ("manager_ctx", ctypes.c_void_p),
                ("deleter", ctypes.c_void_p),
            ]

        _PyCapsule_New = ctypes.pythonapi.PyCapsule_New
        _PyCapsule_New.restype = ctypes.py_object
        _PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
        _kept_refs = []

        def wrap_npu_ptr(addr: int, shape: tuple[int, ...], dtype: torch.dtype, dev_id: int) -> torch.Tensor:
            # Map torch dtype to raw integer byte view then .view(dtype)
            elem_bytes = torch.empty((), dtype=dtype).element_size()
            num_bytes = int(np.prod(shape)) * elem_bytes
            shape_arr = (ctypes.c_int64 * 1)(num_bytes)
            mt = _DLManagedTensor()
            mt.dl_tensor.data = ctypes.c_void_p(addr)
            mt.dl_tensor.device = _DLDevice(15, dev_id)  # kDLOneAPI/PrivateUse1? Let's probe via real tensor dlpack!
            mt.dl_tensor.ndim = 1
            mt.dl_tensor.dtype = _DLDataType(1, 8, 1)  # uint8
            mt.dl_tensor.shape = shape_arr
            mt.dl_tensor.strides = None
            mt.dl_tensor.byte_offset = 0
            mt.manager_ctx = None
            mt.deleter = None
            _kept_refs.append((mt, shape_arr))
            cap = _PyCapsule_New(ctypes.byref(mt), b"dltensor", None)
            return torch.utils.dlpack.from_dlpack(cap).view(dtype).view(shape)

        # Probe exact DLPack device_type for Ascend NPU from a real npu tensor
        probe = torch.empty((16,), dtype=torch.uint8, device="npu:0")
        probe_cap = torch.utils.dlpack.to_dlpack(probe)
        _PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
        _PyCapsule_GetPointer.restype = ctypes.c_void_p
        _PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        probe_mt = ctypes.cast(_PyCapsule_GetPointer(probe_cap, b"dltensor"), ctypes.POINTER(_DLManagedTensor)).contents
        NPU_DL_DEV_TYPE = probe_mt.dl_tensor.device.device_type
        print(f"Detected Ascend NPU DLPack device_type={NPU_DL_DEV_TYPE}", flush=True)

        def wrap_npu_ptr_exact(addr: int, shape: tuple[int, ...], dtype: torch.dtype, dev_id: int) -> torch.Tensor:
            elem_bytes = torch.empty((), dtype=dtype).element_size()
            num_bytes = int(np.prod(shape)) * elem_bytes
            shape_arr = (ctypes.c_int64 * 1)(num_bytes)
            mt = _DLManagedTensor()
            mt.dl_tensor.data = ctypes.c_void_p(addr)
            mt.dl_tensor.device = _DLDevice(NPU_DL_DEV_TYPE, dev_id)
            mt.dl_tensor.ndim = 1
            mt.dl_tensor.dtype = _DLDataType(1, 8, 1)  # uint8
            mt.dl_tensor.shape = shape_arr
            mt.dl_tensor.strides = None
            mt.dl_tensor.byte_offset = 0
            mt.manager_ctx = None
            mt.deleter = None
            _kept_refs.append((mt, shape_arr))
            cap = _PyCapsule_New(ctypes.byref(mt), b"dltensor", None)
            return torch.utils.dlpack.from_dlpack(cap).view(dtype).view(shape)

        l1_x_views = [wrap_npu_ptr_exact(local_bases[r] + ws_smoke.l1_x_off, (total_rows, hidden), torch.float8_e4m3fn, r) for r in range(NUM_RANKS)]
        routed_out_views = [wrap_npu_ptr_exact(local_bases[r] + ws_smoke.routed_out_off, (total_rows, hidden), torch.bfloat16, r) for r in range(NUM_RANKS)]
        combine_in_views = [wrap_npu_ptr_exact(local_bases[r] + ws_smoke.combine_in_off, (NUM_RANKS, rows_per_peer, hidden), torch.bfloat16, r) for r in range(NUM_RANKS)]
        in_x_views = [wrap_npu_ptr_exact(local_bases[r] + ws_smoke.in_x_off, (rows_per_peer, hidden), torch.float8_e4m3fn, r) for r in range(NUM_RANKS)]
        in_sf_views = [wrap_npu_ptr_exact(local_bases[r] + ws_smoke.in_sf_off, (rows_per_peer, hidden // 64), torch.int16, r) for r in range(NUM_RANKS)]
        l1_sf_views = [wrap_npu_ptr_exact(local_bases[r] + ws_smoke.l1_sf_off, (total_rows, hidden // 64), torch.int16, r) for r in range(NUM_RANKS)]

        streams = [torch.npu.Stream(device=f"npu:{r}") for r in range(NUM_RANKS)]

        for round_idx in range(1, 6):
            # Populate distinct FP8 X and unit SF on every rank for this round
            x_f32_ranks = [rng.integers(-2, 3, (rows_per_peer, hidden)).astype(np.float32) for _ in range(NUM_RANKS)]
            for r in range(NUM_RANKS):
                in_x_views[r].copy_(torch.from_numpy(x_f32_ranks[r]).to(device=f"npu:{r}", dtype=torch.float8_e4m3fn))
                in_sf_views[r].fill_(0x7F7F)
                combine_in_views[r].fill_(0)
                torch.npu.synchronize(r)

            # Launch all 8 MixedKernels simultaneously!
            for r in range(NUM_RANKS):
                torch.npu.set_device(r)
                with torch.npu.stream(streams[r]):
                    smoke_kernel(
                        local_bases[r],
                        peer_offsets_npu[r],
                        l1_x_views[r],
                        w_npu[r],
                        sfa_npu[r],
                        sfb_npu[r],
                        routed_out_views[r],
                        r,
                        round_idx,
                        ws_smoke.in_x_off,
                        ws_smoke.in_sf_off,
                        ws_smoke.l1_x_off,
                        ws_smoke.l1_sf_off,
                        ws_smoke.routed_out_off,
                        ws_smoke.combine_in_off,
                        ws_smoke.progress_off,
                        ws_smoke.prefix_off,
                    )
            for r in range(NUM_RANKS):
                streams[r].synchronize()

            # Verify bit-exactness on ALL 8 ranks:
            # Rank r's combine_in[peer] must equal x_f32_ranks[r] @ weights_f32[peer].T (BF16)!
            max_err = 0.0
            for r in range(NUM_RANKS):
                got = combine_in_views[r].cpu().float().numpy()  # (NUM_RANKS, rows_per_peer, hidden)
                sf_got = l1_sf_views[r].cpu().numpy()
                assert np.all(sf_got == 0x7F7F), f"Round {round_idx} rank {r} SF pull mismatch!"
                for peer in range(NUM_RANKS):
                    expected = (x_f32_ranks[r] @ weights_f32[peer].T).astype(np.float32)
                    expected_bf16 = torch.from_numpy(expected).to(torch.bfloat16).float().numpy()
                    err = float(np.abs(got[peer] - expected_bf16).max())
                    max_err = max(max_err, err)
            assert max_err == 0.0, f"Round {round_idx} max_err={max_err}"
            print(f"  Round {round_idx}/5: ALL 8 ranks bit-exact PASS (max_err={max_err:.1f}, SF exact, zero deadlock)", flush=True)

        # =====================================================================
        # PART 2: 8-Card Dispatch Pull & Combine Push Bandwidth Microbenchmark
        # =====================================================================
        print(f"\n=== Part 2: 8-Card T.call_extern Dispatch Pull & Combine Push Bandwidth Benchmark ===", flush=True)
        # In EP8 with topk=6, each rank receives ~T * 6 / 8 rows per peer (remote = 7/8 of total)
        bw_cases = [
            ("H=5120, T=256  (rows/peer=192,  P=1536)",   192, 5120),
            ("H=5120, T=2048 (rows/peer=1536, P=12288)", 1536, 5120),
            ("H=7168, T=256  (rows/peer=192,  P=1536)",   192, 7168),
            ("H=7168, T=1024 (rows/peer=768,  P=6144)",   768, 7168),
        ]

        pull_kernels = {}
        push_kernels = {}
        round_counter = 100
        for name, rpp, H in bw_cases:
            ws = Stage3Workspace(rpp, H)
            if ws.total_bytes > min(capacities):
                print(f"  [{name}] SKIP: needs {ws.total_bytes/1024**2:.1f} MiB > window {min(capacities)/1024**2:.1f} MiB")
                continue
            for r in range(NUM_RANKS):
                acl_memset_zero(mesh, r, local_bases[r] + ws.progress_off, ws.total_bytes - ws.progress_off)

            if H not in pull_kernels:
                pull_kernels[H] = build_comm_bw_kernel(H, "pull", num_blocks=NUM_BLOCKS)
                push_kernels[H] = build_comm_bw_kernel(H, "push", num_blocks=NUM_BLOCKS)

            # Benchmark Dispatch Pull (FP8 X + INT16 SF)
            def run_pull_once():
                nonlocal round_counter
                round_counter += 1
                for r in range(NUM_RANKS):
                    torch.npu.set_device(r)
                    with torch.npu.stream(streams[r]):
                        pull_kernels[H](
                            local_bases[r], peer_offsets_npu[r], r, rpp, round_counter,
                            ws.in_x_off, ws.in_sf_off, ws.l1_x_off, ws.l1_sf_off,
                            ws.routed_out_off, ws.combine_in_off, ws.progress_off, ws.prefix_off,
                        )
                for r in range(NUM_RANKS):
                    streams[r].synchronize()

            for _ in range(5):
                run_pull_once()
            t0 = time.perf_counter()
            n_rep = 20
            for _ in range(n_rep):
                run_pull_once()
            pull_us = (time.perf_counter() - t0) * 1e6 / n_rep
            # Remote bytes pulled per rank (7 remote peers * rpp * (H + H/32))
            remote_pull_bytes = (NUM_RANKS - 1) * rpp * (H + (H // 64) * 2)
            total_pull_bytes = NUM_RANKS * rpp * (H + (H // 64) * 2)

            # Reset progress & prefix before push bench
            for r in range(NUM_RANKS):
                acl_memset_zero(mesh, r, local_bases[r] + ws.progress_off, ws.total_bytes - ws.progress_off)
            push_round = 0

            def run_push_once():
                nonlocal push_round
                push_round += 1
                for r in range(NUM_RANKS):
                    torch.npu.set_device(r)
                    with torch.npu.stream(streams[r]):
                        push_kernels[H](
                            local_bases[r], peer_offsets_npu[r], r, rpp, push_round,
                            ws.in_x_off, ws.in_sf_off, ws.l1_x_off, ws.l1_sf_off,
                            ws.routed_out_off, ws.combine_in_off, ws.progress_off, ws.prefix_off,
                        )
                for r in range(NUM_RANKS):
                    streams[r].synchronize()

            for _ in range(5):
                run_push_once()
            t0 = time.perf_counter()
            for _ in range(n_rep):
                run_push_once()
            push_us = (time.perf_counter() - t0) * 1e6 / n_rep
            remote_push_bytes = (NUM_RANKS - 1) * rpp * (H * 2)
            total_push_bytes = NUM_RANKS * rpp * (H * 2)

            print(f"  [{name}]", flush=True)
            print(f"    Dispatch Pull (FP8+SF) : {pull_us:8.2f} us | Remote BW = {remote_pull_bytes/pull_us/1e3:6.2f} GB/s/rank | Total = {total_pull_bytes/pull_us/1e3:6.2f} GB/s/rank", flush=True)
            print(f"    Combine Push  (BF16)   : {push_us:8.2f} us | Remote BW = {remote_push_bytes/push_us/1e3:6.2f} GB/s/rank | Total = {total_push_bytes/push_us/1e3:6.2f} GB/s/rank", flush=True)
    finally:
        dist.finalize_mesh(mesh)


if __name__ == "__main__":
    run_all()
