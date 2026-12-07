// Stage 3 8-Card Communication & ProgressStage Primitives for TileLang Mega-MoE.
//
// Combines:
//   1. Intra-rank per-core sharded `ProgressStage` synchronization
//      (kDispatched=0, kLinear1Ready=1, kLinear2Ready=2, kCombineSent=3).
//   2. Inter-rank 8-card HCCS/UB_MEM P2P symmetric-memory Dispatch Pull & Combine Push
//      matching `deep_gemm::mega_moe::layout::SymBuffer` semantics:
//        - `mm_dispatch_pull_row`: pulls (FP8 activation row + col-major INT16 UE8M0 SF)
//          directly from remote peer rank's HBM via `asc_copy_gm2ub_align` + `asc_copy_ub2gm_align`.
//        - `mm_combine_push_row`: pushes local BF16 expert output row directly to remote
//          peer rank's `combine_in[dst_k, dst_tok, 0:H]` over HCCS/UB_MEM.
//        - `mm_signal_all_peers` / `mm_wait_all_peers`: lock-free epoch signaling across
//          all 8 ranks using `tl::write_gm_bypass_dcache` / `tl::read_gm_bypass_dcache`.

#include "tl_templates/ascend/dcache_bypass.h"

namespace tl_mega_comm {

constexpr int32_t kDispatched   = 0;
constexpr int32_t kLinear1Ready = 1;
constexpr int32_t kLinear2Ready = 2;
constexpr int32_t kCombineSent  = 3;
constexpr int32_t kNumStages    = 4;
constexpr int32_t kMaxSpins     = 200000;

// ---------------------------------------------------------------------------
// 1. Intra-Rank Lock-Free Sharded ProgressStage Synchronization
// ---------------------------------------------------------------------------
__aicore__ inline void mm_publish_progress(
    __gm__ int32_t* progress_blocks,
    int32_t prog_id,
    int32_t stage,
    int32_t core_id,
    int32_t delta,
    int32_t num_shards) {
    pipe_barrier(PIPE_ALL);
    const int32_t idx = (prog_id * kNumStages + stage) * num_shards + core_id;
    const int32_t prev = tl::read_gm_bypass_dcache(progress_blocks + idx);
    tl::write_gm_bypass_dcache(progress_blocks + idx, prev + delta);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline int32_t mm_is_block_ready(
    __gm__ int32_t* progress_blocks,
    int32_t prog_id,
    int32_t stage,
    int32_t required,
    int32_t num_shards) {
    const int32_t base = (prog_id * kNumStages + stage) * num_shards;
    int32_t sum = 0;
    for (int32_t s = 0; s < num_shards; ++s) {
        sum += tl::read_gm_bypass_dcache(progress_blocks + base + s);
    }
    return sum >= required ? 1 : 0;
}

__aicore__ inline void mm_wait_block_ready(
    __gm__ int32_t* progress_blocks,
    int32_t prog_id,
    int32_t stage,
    int32_t required,
    int32_t num_shards) {
    int32_t spins = 0;
    while (mm_is_block_ready(progress_blocks, prog_id, stage, required, num_shards) == 0 && spins < kMaxSpins) {
        ++spins;
    }
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void mm_wait_all_blocks_ready(
    __gm__ int32_t* progress_blocks,
    int32_t start_prog_id,
    int32_t num_m_blocks,
    int32_t stage,
    int32_t required_per_block,
    int32_t num_shards) {
    for (int32_t b = 0; b < num_m_blocks; ++b) {
        mm_wait_block_ready(progress_blocks, start_prog_id + b, stage, required_per_block, num_shards);
    }
}

// Intra-rank AIV barrier across all `total_aivs` (64 AIVs) using exclusive per-AIV flags.
// Takes `ub_anchor` so TileLang AssignCore strictly places this call on AIV (never AIC).
template <typename UbPtr>
__aicore__ inline void mm_aiv_barrier(
    UbPtr ub_anchor,
    __gm__ int32_t* aiv_flags,
    int32_t vec_idx,
    int32_t total_aivs,
    int32_t epoch) {
    (void)ub_anchor;
    pipe_barrier(PIPE_ALL);
    tl::write_gm_bypass_dcache(aiv_flags + vec_idx, epoch);
    pipe_barrier(PIPE_ALL);
    for (int32_t v = 0; v < total_aivs; ++v) {
        int32_t spins = 0;
        while (tl::read_gm_bypass_dcache(aiv_flags + v) < epoch && spins < kMaxSpins) {
            ++spins;
        }
    }
    pipe_barrier(PIPE_ALL);
}

// ---------------------------------------------------------------------------
// 2. Inter-Rank 8-Card Symmetric-Memory Signaling (HCCS / UB_MEM P2P)
// ---------------------------------------------------------------------------
template <typename UbPtr>
__aicore__ inline void mm_signal_all_peers(
    UbPtr ub_anchor,
    __gm__ int64_t* peer_flag_ptrs,
    int32_t my_rank,
    int32_t world_size,
    int32_t slot_offset,
    int32_t epoch) {
    (void)ub_anchor;
    pipe_barrier(PIPE_ALL);
    for (int32_t p = 0; p < world_size; ++p) {
        __gm__ int32_t* dst_flag = reinterpret_cast<__gm__ int32_t*>(
            tl::read_gm_bypass_dcache(peer_flag_ptrs + p));
        tl::write_gm_bypass_dcache(dst_flag + slot_offset + my_rank, epoch);
    }
    pipe_barrier(PIPE_ALL);
}

template <typename UbPtr>
__aicore__ inline void mm_wait_all_peers(
    UbPtr ub_anchor,
    __gm__ int64_t* peer_flag_ptrs,
    int32_t my_rank,
    int32_t world_size,
    int32_t slot_offset,
    int32_t epoch) {
    (void)ub_anchor;
    __gm__ int32_t* local_flags = reinterpret_cast<__gm__ int32_t*>(
        tl::read_gm_bypass_dcache(peer_flag_ptrs + my_rank));
    for (int32_t p = 0; p < world_size; ++p) {
        int32_t spins = 0;
        while (tl::read_gm_bypass_dcache(local_flags + slot_offset + p) < epoch && spins < kMaxSpins) {
            ++spins;
        }
    }
    pipe_barrier(PIPE_ALL);
}

// ---------------------------------------------------------------------------
// 3. 8-Card P2P Dispatch Push (Local GM -> Local UB -> Remote Peer P2P GM)
// ---------------------------------------------------------------------------
// Pushes one local token row (FP8 activation [H] + row-major INT16 UE8M0 SF [H/64])
// directly to `peer_routed_x_ptrs[dst_rank]` / `peer_routed_sf_rm_ptrs[dst_rank]` via
// 32B-aligned HCCS/UB_MEM P2P writes (zero remote reads; avoids 4KB remote-read truncation).
// `local_src_ptrs`: [0]=local x_fp8 [T, H], [1]=local x_sf_rm [T, H/64]
template <typename UbPtr>
__aicore__ inline void mm_dispatch_push_row(
    __gm__ int64_t* local_src_ptrs,
    __gm__ int64_t* peer_routed_x_ptrs,
    __gm__ int64_t* peer_routed_sf_rm_ptrs,
    UbPtr ub_buf_in,
    int32_t src_tok,
    int32_t dst_rank,
    int32_t dst_row,
    int32_t hidden) {
    if (dst_rank < 0) {
        return;
    }
    __gm__ uint8_t* local_x = reinterpret_cast<__gm__ uint8_t*>(
        tl::read_gm_bypass_dcache(local_src_ptrs + 0));
    __gm__ uint8_t* local_sf_rm = reinterpret_cast<__gm__ uint8_t*>(
        tl::read_gm_bypass_dcache(local_src_ptrs + 1));
    __gm__ uint8_t* remote_rx = reinterpret_cast<__gm__ uint8_t*>(
        tl::read_gm_bypass_dcache(peer_routed_x_ptrs + dst_rank));
    __gm__ uint8_t* remote_rsf = reinterpret_cast<__gm__ uint8_t*>(
        tl::read_gm_bypass_dcache(peer_routed_sf_rm_ptrs + dst_rank));
    __ubuf__ uint8_t* ub_buf = reinterpret_cast<__ubuf__ uint8_t*>(ub_buf_in);

    // 1) Push FP8 activation row (hidden bytes) over HCCS/UB_MEM via UB
    const int64_t src_off = static_cast<int64_t>(src_tok) * static_cast<int64_t>(hidden);
    const int64_t dst_off = static_cast<int64_t>(dst_row) * static_cast<int64_t>(hidden);
    const uint32_t bytes = static_cast<uint32_t>(hidden);
    pipe_barrier(PIPE_ALL);
    asc_copy_gm2ub_align(ub_buf, local_x + src_off, 1, bytes, 0, 0, 0,
                         static_cast<asc_load_l2_cache_mode>(0), bytes, bytes);
    pipe_barrier(PIPE_ALL);
    asc_copy_ub2gm_align(remote_rx + dst_off, ub_buf, 1, bytes,
                         static_cast<asc_store_l2_cache_mode>(4), bytes, bytes);
    pipe_barrier(PIPE_ALL);

    // 2) Push row-major INT16 UE8M0 SF ((hidden/64)*2 bytes, 32B-aligned) via UB DMA
    const uint32_t sf_bytes = static_cast<uint32_t>((hidden / 64) * 2);
    const int64_t sf_src_off = static_cast<int64_t>(src_tok) * static_cast<int64_t>(sf_bytes);
    const int64_t sf_dst_off = static_cast<int64_t>(dst_row) * static_cast<int64_t>(sf_bytes);
    asc_copy_gm2ub_align(ub_buf, local_sf_rm + sf_src_off, 1, sf_bytes, 0, 0, 0,
                         static_cast<asc_load_l2_cache_mode>(0), sf_bytes, sf_bytes);
    pipe_barrier(PIPE_ALL);
    asc_copy_ub2gm_align(remote_rsf + sf_dst_off, ub_buf, 1, sf_bytes,
                         static_cast<asc_store_l2_cache_mode>(4), sf_bytes, sf_bytes);
    pipe_barrier(PIPE_ALL);
}

// Stage one FP8 row from local P2P `peer_routed_x_ptrs[my_rank]` into local `gm_routed_x` (`local_ws_ptrs[0]`).
template <typename UbPtr>
__aicore__ inline void mm_stage_dispatch_x_row(
    __gm__ int64_t* peer_routed_x_ptrs,
    __gm__ int64_t* local_ws_ptrs,
    UbPtr ub_buf_in,
    int32_t my_rank,
    int32_t row,
    int32_t hidden) {
    __gm__ uint8_t* p2p_rx = reinterpret_cast<__gm__ uint8_t*>(
        tl::read_gm_bypass_dcache(peer_routed_x_ptrs + my_rank));
    __gm__ uint8_t* loc_rx = reinterpret_cast<__gm__ uint8_t*>(
        tl::read_gm_bypass_dcache(local_ws_ptrs + 0));
    __ubuf__ uint8_t* ub_buf = reinterpret_cast<__ubuf__ uint8_t*>(ub_buf_in);
    const int64_t off = static_cast<int64_t>(row) * static_cast<int64_t>(hidden);
    const uint32_t bytes = static_cast<uint32_t>(hidden);
    pipe_barrier(PIPE_ALL);
    asc_copy_gm2ub_align(ub_buf, p2p_rx + off, 1, bytes, 0, 0, 0,
                         static_cast<asc_load_l2_cache_mode>(0), bytes, bytes);
    pipe_barrier(PIPE_ALL);
    asc_copy_ub2gm_align(loc_rx + off, ub_buf, 1, bytes,
                         static_cast<asc_store_l2_cache_mode>(4), bytes, bytes);
    pipe_barrier(PIPE_ALL);
}

// Transpose 16 consecutive rows of local P2P `peer_routed_sf_rm_ptrs[my_rank]` [total_routed_m, sf_k]
// into local `routed_sf_col` (`local_ws_ptrs[1]`) [sf_k, total_routed_m] using 32B-aligned UB DMA.
template <typename UbSrcPtr, typename UbDstPtr>
__aicore__ inline void mm_transpose_sf_tile16(
    __gm__ int64_t* peer_routed_sf_rm_ptrs,
    __gm__ int64_t* local_ws_ptrs,
    UbSrcPtr ub_src_in,
    UbDstPtr ub_dst_in,
    int32_t my_rank,
    int32_t m_tile16,
    int32_t hidden,
    int32_t total_routed_m) {
    __gm__ uint8_t* sf_col = reinterpret_cast<__gm__ uint8_t*>(
        tl::read_gm_bypass_dcache(local_ws_ptrs + 1));
    __gm__ uint8_t* sf_rm = reinterpret_cast<__gm__ uint8_t*>(
        tl::read_gm_bypass_dcache(peer_routed_sf_rm_ptrs + my_rank));
    __ubuf__ int16_t* ub_src = reinterpret_cast<__ubuf__ int16_t*>(ub_src_in);
    __ubuf__ int16_t* ub_dst = reinterpret_cast<__ubuf__ int16_t*>(ub_dst_in);

    const int32_t sf_k = hidden / 64;
    const int32_t m_base = m_tile16 * 16;
    const uint32_t tile_bytes = static_cast<uint32_t>(16 * sf_k * 2);
    const int64_t rm_off = static_cast<int64_t>(m_base) * static_cast<int64_t>(sf_k * 2);

    pipe_barrier(PIPE_ALL);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_src), sf_rm + rm_off,
                         1, tile_bytes, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0),
                         tile_bytes, tile_bytes);
    pipe_barrier(PIPE_ALL);
    for (int32_t k = 0; k < sf_k; ++k) {
        for (int32_t j = 0; j < 16; ++j) {
            ub_dst[k * 16 + j] = ub_src[j * sf_k + k];
        }
    }
    pipe_barrier(PIPE_ALL);
    for (int32_t k = 0; k < sf_k; ++k) {
        const int64_t col_off = (static_cast<int64_t>(k) * static_cast<int64_t>(total_routed_m) + m_base) * 2;
        asc_copy_ub2gm_align(sf_col + col_off,
                             reinterpret_cast<__ubuf__ uint8_t*>(ub_dst + k * 16),
                             1, 32, static_cast<asc_store_l2_cache_mode>(4), 32, 32);
    }
    pipe_barrier(PIPE_ALL);
}

// ---------------------------------------------------------------------------
// 4. 8-Card P2P Combine Push (Local Routed Out GM -> Local UB -> Remote Peer GM)
// ---------------------------------------------------------------------------
// Pushes one BF16 expert output row [H] from local `gm_routed_out[src_row]`
// directly to remote peer `dst_rank`'s `combine_in[dst_k, dst_tok, 0:H]`.
template <typename UbPtr>
__aicore__ inline void mm_combine_push_row(
    __gm__ int64_t* local_ws_ptrs,
    __gm__ int64_t* peer_combine_ptrs,
    UbPtr ub_buf_in,
    int32_t src_row,
    int32_t dst_rank,
    int32_t dst_tok,
    int32_t dst_k,
    int32_t hidden,
    int32_t num_tokens_per_rank) {
    if (dst_rank < 0) {
        return;
    }
    __gm__ uint8_t* local_routed_out = reinterpret_cast<__gm__ uint8_t*>(
        tl::read_gm_bypass_dcache(local_ws_ptrs + 2));
    __ubuf__ uint8_t* ub_buf = reinterpret_cast<__ubuf__ uint8_t*>(ub_buf_in);
    __gm__ uint8_t* remote_combine = reinterpret_cast<__gm__ uint8_t*>(
        tl::read_gm_bypass_dcache(peer_combine_ptrs + dst_rank));
    const int64_t row_bytes = static_cast<int64_t>(hidden) * 2;
    const int64_t src_off = static_cast<int64_t>(src_row) * row_bytes;
    const int64_t dst_slot = static_cast<int64_t>(dst_k) * static_cast<int64_t>(num_tokens_per_rank) + dst_tok;
    const int64_t dst_off = dst_slot * row_bytes;
    const uint32_t bytes = static_cast<uint32_t>(row_bytes);
    pipe_barrier(PIPE_ALL);
    asc_copy_gm2ub_align(ub_buf, local_routed_out + src_off, 1, bytes, 0, 0, 0,
                         static_cast<asc_load_l2_cache_mode>(0), bytes, bytes);
    pipe_barrier(PIPE_ALL);
    asc_copy_ub2gm_align(remote_combine + dst_off, ub_buf, 1, bytes,
                         static_cast<asc_store_l2_cache_mode>(4), bytes, bytes);
    pipe_barrier(PIPE_ALL);
}

// Wait for all peers' combine push completion, then stage all local tokens' K BF16 combine slots
// from P2P symmetric `peer_combine_ptrs[my_rank]` into local `gm_combine_in` (`local_ws_ptrs[4]`).
template <typename UbPtr>
__aicore__ inline void mm_wait_and_stage_combine(
    UbPtr ub_buf_in,
    __gm__ int64_t* peer_flag_ptrs,
    __gm__ int64_t* peer_combine_ptrs,
    __gm__ int64_t* local_ws_ptrs,
    int32_t my_rank,
    int32_t world_size,
    int32_t slot_offset,
    int32_t epoch,
    int32_t vec_idx,
    int32_t total_aivs,
    int32_t num_topk,
    int32_t hidden,
    int32_t num_tokens_per_rank) {
    mm_wait_all_peers(ub_buf_in, peer_flag_ptrs, my_rank, world_size, slot_offset, epoch);
    __gm__ uint8_t* p2p_comb = reinterpret_cast<__gm__ uint8_t*>(
        tl::read_gm_bypass_dcache(peer_combine_ptrs + my_rank));
    __gm__ uint8_t* loc_comb = reinterpret_cast<__gm__ uint8_t*>(
        tl::read_gm_bypass_dcache(local_ws_ptrs + 4));
    __ubuf__ uint8_t* ub_buf = reinterpret_cast<__ubuf__ uint8_t*>(ub_buf_in);
    const int64_t row_bytes = static_cast<int64_t>(hidden) * 2;
    const uint32_t bytes = static_cast<uint32_t>(row_bytes);
    for (int32_t tok = vec_idx; tok < num_tokens_per_rank; tok += total_aivs) {
        for (int32_t k = 0; k < num_topk; ++k) {
            const int64_t off = (static_cast<int64_t>(k) * static_cast<int64_t>(num_tokens_per_rank) + tok) * row_bytes;
            pipe_barrier(PIPE_ALL);
            asc_copy_gm2ub_align(ub_buf, p2p_comb + off, 1, bytes, 0, 0, 0,
                                 static_cast<asc_load_l2_cache_mode>(0), bytes, bytes);
            pipe_barrier(PIPE_ALL);
            asc_copy_ub2gm_align(loc_comb + off, ub_buf, 1, bytes,
                                 static_cast<asc_store_l2_cache_mode>(4), bytes, bytes);
        }
    }
    pipe_barrier(PIPE_ALL);
}

// Publish kDispatched=1 for all routed M-blocks after Phase 0 Dispatch Pull finishes
template <typename UbPtr>
__aicore__ inline void mm_publish_all_dispatched(
    UbPtr ub_anchor,
    __gm__ int32_t* progress_blocks,
    int32_t start_prog_id,
    int32_t num_m_blocks,
    int32_t num_shards) {
    (void)ub_anchor;
    pipe_barrier(PIPE_ALL);
    for (int32_t b = 0; b < num_m_blocks; ++b) {
        const int32_t idx = ((start_prog_id + b) * kNumStages + kDispatched) * num_shards;
        tl::write_gm_bypass_dcache(progress_blocks + idx, 1);
    }
    pipe_barrier(PIPE_ALL);
}

template <typename UbPtr>
__aicore__ inline void mm_aiv_wait_all_blocks_ready(
    UbPtr ub_anchor,
    __gm__ int32_t* progress_blocks,
    int32_t start_prog_id,
    int32_t num_m_blocks,
    int32_t stage,
    int32_t required_per_block,
    int32_t num_shards) {
    (void)ub_anchor;
    mm_wait_all_blocks_ready(progress_blocks, start_prog_id, num_m_blocks, stage, required_per_block, num_shards);
}

}  // namespace tl_mega_comm
