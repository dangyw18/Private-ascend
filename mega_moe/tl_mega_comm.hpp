#pragma once
// Thin AscendC communication & progress header for TileLang Stage 3 MixedKernel.
// Aligned with DeepGEMM-Ascend/deep_gemm/include/deep_gemm/layout/mega_moe.hpp
// and comm/mega_moe.hpp (UB_MEM SymBuffer + 4-shard ProgressStage + multi-stage MTE2/MTE3).

#include <cstdint>

namespace tl_mega {

constexpr uint32_t kMaxBlocks = 32;
constexpr uint32_t kL2SectorBytes = 128;
constexpr uint32_t kNumPullStages = 3;
constexpr uint32_t kNumPushStages = 8;

enum ProgressStage : uint32_t {
    kDispatched = 0,
    kLinear2Ready = 1,
    kCombineSent = 2,
    kNumProgressStages = 3
};

// CANN 9.2 write-through-share cache mode (matching mega_moe.hpp:117)
constexpr auto kWriteThroughShare = static_cast<asc_store_l2_cache_mode>(12);

// Map local symmetric buffer pointer to peer rank's UB_MEM virtual address
template <typename T>
__aicore__ __attribute__((always_inline)) inline __gm__ T* sym_map(__gm__ T* ptr, uint32_t peer_rank, const __ubuf__ int64_t* ub_offsets) {
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr) + static_cast<uint64_t>(ub_offsets[peer_rank]);
    return reinterpret_cast<__gm__ T*>(addr);
}

__aicore__ __attribute__((always_inline)) inline void backoff(uint64_t cycles = 64u) {
    const uint64_t until = static_cast<uint64_t>(asc_get_system_cycle()) + cycles;
    while (static_cast<uint64_t>(asc_get_system_cycle()) < until) {}
}

// Per-block 128B-aligned progress flag: zero atomic contention, works on both AIC and AIV
__aicore__ __attribute__((always_inline)) inline __gm__ uint32_t* stage_flag_ptr(
    __gm__ uint8_t* sym_base, uint64_t progress_off, uint32_t stage, uint32_t block_idx) {
    return reinterpret_cast<__gm__ uint32_t*>(
        sym_base + progress_off + static_cast<uint64_t>(stage * kMaxBlocks + block_idx) * kL2SectorBytes);
}

__aicore__ __attribute__((always_inline)) inline __gm__ uint64_t* ready_prefix_ptr(
    __gm__ uint8_t* sym_base, uint64_t prefix_off, uint32_t peer_rank) {
    return reinterpret_cast<__gm__ uint64_t*>(
        sym_base + prefix_off + static_cast<uint64_t>(peer_rank) * kL2SectorBytes);
}

__aicore__ __attribute__((always_inline)) inline void publish_progress(
    __gm__ uint8_t* sym_base, uint64_t progress_off, uint32_t stage, uint32_t block_idx) {
    asc_sync_notify(PIPE_MTE3, PIPE_S, static_cast<event_t>(3));
    asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(3));
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(stage_flag_ptr(sym_base, progress_off, stage, block_idx), uint32_t{1});
}

__aicore__ __attribute__((always_inline)) inline void wait_progress(
    __gm__ uint8_t* sym_base, uint64_t progress_off, uint32_t stage, uint32_t num_blocks) {
    const uint64_t start = static_cast<uint64_t>(asc_get_system_cycle());
    for (uint32_t b = 0; b < num_blocks; ++b) {
        auto* ptr = stage_flag_ptr(sym_base, progress_off, stage, b);
        while (asc_load_dev(ptr) == 0) {
            if (static_cast<uint64_t>(asc_get_system_cycle()) - start > 3000000000ull) return;
            backoff();
        }
    }
    asc_sync_data_barrier(DSB_DDR);
}

// ============================================================================
// 1. AIV1: Dispatch Pull (FP8 X + INT16 SF from all 8 peers -> local routed buffer)
//    Matches mega_moe.hpp advance_dispatch_pull (3-stage MTE2 -> MTE3 pipeline)
// ============================================================================
__aicore__ inline void aiv1_dispatch_pull_fp8_sf(
    int64_t sym_base_i64,
    __gm__ const int64_t* peer_offsets_gm,
    __ubuf__ uint8_t* ub_scratch,
    int32_t rank_idx,
    int32_t num_ranks,
    int32_t block_idx,
    int32_t num_blocks,
    int32_t rows_per_peer,
    int32_t hidden,
    int64_t in_x_off,
    int64_t in_sf_off,
    int64_t l1_x_off,
    int64_t l1_sf_off,
    int64_t progress_off) {
#if defined(__DAV_C310__) || defined(__CCE__)
    if ASCEND_IS_AIC return;
    if (asc_get_sub_block_id() != 1) return;

    __gm__ uint8_t* sym_base = reinterpret_cast<__gm__ uint8_t*>(static_cast<uint64_t>(sym_base_i64));
    const uint32_t sf_bytes = static_cast<uint32_t>((hidden / 64) * 2);
    const uint32_t sf_bytes_aligned = (sf_bytes + 31u) & ~31u;
    const uint32_t x_bytes = static_cast<uint32_t>(hidden);

    // UB layout inside ub_scratch:
    //   [0..64): peer_offsets (8 * int64)
    //   [64..):  3 stages of (x_bytes + sf_bytes_aligned)
    __ubuf__ int64_t* ub_offsets = reinterpret_cast<__ubuf__ int64_t*>(ub_scratch);
    __ubuf__ uint8_t* ub_x_base = ub_scratch + 64;
    __ubuf__ uint8_t* ub_sf_base = ub_x_base + kNumPullStages * x_bytes;

    // Load peer_offsets to UB
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_offsets),
                         const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(peer_offsets_gm)),
                         1, static_cast<uint32_t>(num_ranks * sizeof(int64_t)), 0, 0, false,
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 64, 64);
    asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(0));

    // Release initial 3-stage pull credits (event IDs 0..2)
    for (uint32_t s = 0; s < kNumPullStages; ++s) {
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(s));
    }

    const uint32_t total_rows = static_cast<uint32_t>(num_ranks * rows_per_peer);
    uint32_t stage = 0;
    for (uint32_t r = static_cast<uint32_t>(block_idx); r < total_rows; r += static_cast<uint32_t>(num_blocks)) {
        const uint32_t src_rank = r / static_cast<uint32_t>(rows_per_peer);
        const uint32_t src_row = r % static_cast<uint32_t>(rows_per_peer);
        __gm__ uint8_t* remote_base = sym_map(sym_base, src_rank, ub_offsets);

        __gm__ uint8_t* src_x = remote_base + in_x_off + static_cast<uint64_t>(src_row) * x_bytes;
        __gm__ uint8_t* src_sf = remote_base + in_sf_off + static_cast<uint64_t>(src_row) * sf_bytes;
        __gm__ uint8_t* dst_x = sym_base + l1_x_off + static_cast<uint64_t>(r) * x_bytes;
        __gm__ uint8_t* dst_sf = sym_base + l1_sf_off + static_cast<uint64_t>(r) * sf_bytes;

        __ubuf__ uint8_t* ub_x = ub_x_base + stage * x_bytes;
        __ubuf__ uint8_t* ub_sf = ub_sf_base + stage * sf_bytes_aligned;

        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage));
        asc_copy_gm2ub_align(ub_x, src_x, 1, x_bytes, 0, 0, false,
                             asc_load_l2_cache_mode::NOTALLOC_KEEP, x_bytes, x_bytes);
        asc_copy_gm2ub_align(ub_sf, src_sf, 1, sf_bytes, 0, 0, false,
                             asc_load_l2_cache_mode::NOTALLOC_KEEP, sf_bytes, sf_bytes_aligned);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(stage));

        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(stage));
        asc_copy_ub2gm_align(dst_x, ub_x, 1, x_bytes, kWriteThroughShare, x_bytes, x_bytes);
        asc_copy_ub2gm_align(dst_sf, ub_sf, 1, sf_bytes, kWriteThroughShare, sf_bytes, sf_bytes_aligned);
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage));

        stage = (stage + 1) % kNumPullStages;
    }

    // Drain credits & publish kDispatched
    for (uint32_t s = 0; s < kNumPullStages; ++s) {
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(s));
    }
    publish_progress(sym_base, static_cast<uint64_t>(progress_off), kDispatched, static_cast<uint32_t>(block_idx));
#endif
}

// ============================================================================
// 2. AIC: Wait for kDispatched / Publish per-block GEMM done (no atomic on Cube!)
// ============================================================================

__aicore__ inline int32_t aic_wait_dispatched(int64_t sym_base_i64, int64_t progress_off, int32_t num_blocks) {
#if defined(__DAV_C310__) || defined(__CCE__)
    if ASCEND_IS_AIV return 1;
    __gm__ uint8_t* sym_base = reinterpret_cast<__gm__ uint8_t*>(static_cast<uint64_t>(sym_base_i64));
    wait_progress(sym_base, static_cast<uint64_t>(progress_off), kDispatched, static_cast<uint32_t>(num_blocks));
    asc_sync_data_barrier(DSB_DDR);
#endif
    return 1;
}

__aicore__ inline void aic_publish_gemm_done(int64_t sym_base_i64, int64_t progress_off, int32_t block_idx) {
#if defined(__DAV_C310__) || defined(__CCE__)
    if ASCEND_IS_AIV return;
    __gm__ uint8_t* sym_base = reinterpret_cast<__gm__ uint8_t*>(static_cast<uint64_t>(sym_base_i64));
    asc_sync_notify(PIPE_FIX, PIPE_S, static_cast<event_t>(3));
    asc_sync_wait(PIPE_FIX, PIPE_S, static_cast<event_t>(3));
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(stage_flag_ptr(sym_base, static_cast<uint64_t>(progress_off), kLinear2Ready, static_cast<uint32_t>(block_idx)), uint32_t{1});
#endif
}

// ============================================================================
// 3. AIV1: Wait for AIC GEMM + Combine Push (BF16 routed_out -> source rank combine_input)
//    Matches mega_moe.hpp advance_combine_push (multi-stage MTE2 -> MTE3 + combine_ready_prefix)
// ============================================================================
__aicore__ inline void aiv1_combine_push_bf16(
    int64_t sym_base_i64,
    __gm__ const int64_t* peer_offsets_gm,
    __ubuf__ uint8_t* ub_scratch,
    int32_t rank_idx,
    int32_t num_ranks,
    int32_t block_idx,
    int32_t num_blocks,
    int32_t rows_per_peer,
    int32_t hidden,
    int64_t routed_out_off,
    int64_t combine_in_off,
    int64_t progress_off,
    int64_t prefix_off,
    int32_t round_idx,
    int32_t wait_gemm) {
#if defined(__DAV_C310__) || defined(__CCE__)
    if ASCEND_IS_AIC return;
    if (asc_get_sub_block_id() != 1) return;

    __gm__ uint8_t* sym_base = reinterpret_cast<__gm__ uint8_t*>(static_cast<uint64_t>(sym_base_i64));
    if (wait_gemm) {
        wait_progress(sym_base, static_cast<uint64_t>(progress_off), kLinear2Ready, static_cast<uint32_t>(num_blocks));
    }

    const uint32_t row_bytes = static_cast<uint32_t>(hidden * 2);  // BF16
    __ubuf__ int64_t* ub_offsets = reinterpret_cast<__ubuf__ int64_t*>(ub_scratch);
    __ubuf__ uint8_t* ub_push_base = ub_scratch + 64;

    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_offsets),
                         const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(peer_offsets_gm)),
                         1, static_cast<uint32_t>(num_ranks * sizeof(int64_t)), 0, 0, false,
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, 64, 64);
    asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(0));

    // Use up to 4 stages within 128 KiB UB scratch (4 * 7168*2 = 56 KiB)
    constexpr uint32_t kStages = 4;
    for (uint32_t s = 0; s < kStages; ++s) {
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(s));
    }

    const uint32_t total_rows = static_cast<uint32_t>(num_ranks * rows_per_peer);
    uint32_t stage = 0;
    for (uint32_t r = static_cast<uint32_t>(block_idx); r < total_rows; r += static_cast<uint32_t>(num_blocks)) {
        const uint32_t dst_rank = r / static_cast<uint32_t>(rows_per_peer);
        const uint32_t dst_row = r % static_cast<uint32_t>(rows_per_peer);
        __gm__ uint8_t* remote_base = sym_map(sym_base, dst_rank, ub_offsets);

        // Write into destination rank's combine_input slot [rank_idx * rows_per_peer + dst_row]
        __gm__ uint8_t* src = sym_base + routed_out_off + static_cast<uint64_t>(r) * row_bytes;
        __gm__ uint8_t* dst = remote_base + combine_in_off +
                              static_cast<uint64_t>(static_cast<uint32_t>(rank_idx) * static_cast<uint32_t>(rows_per_peer) + dst_row) * row_bytes;
        __ubuf__ uint8_t* ub_buf = ub_push_base + stage * row_bytes;

        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage));
        asc_copy_gm2ub_align(ub_buf, src, 1, row_bytes, 0, 0, false,
                             asc_load_l2_cache_mode::NOTALLOC_DROP, row_bytes, row_bytes);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(stage));

        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(stage));
        asc_copy_ub2gm_align(dst, ub_buf, 1, row_bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN, row_bytes, row_bytes);
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage));

        stage = (stage + 1) % kStages;
    }

    for (uint32_t s = 0; s < kStages; ++s) {
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(s));
    }
    publish_progress(sym_base, static_cast<uint64_t>(progress_off), kCombineSent, static_cast<uint32_t>(block_idx));

    // Core 0..num_ranks-1 wait for all local blocks' pushes to retire, then signal peer combine_ready_prefix
    if (block_idx < num_ranks) {
        wait_progress(sym_base, static_cast<uint64_t>(progress_off), kCombineSent, static_cast<uint32_t>(num_blocks));
        asc_sync_data_barrier(DSB_DDR);
        const uint32_t peer = static_cast<uint32_t>(block_idx);
        __gm__ uint8_t* remote_base = sym_map(sym_base, peer, ub_offsets);
        asc_store_dev(ready_prefix_ptr(remote_base, static_cast<uint64_t>(prefix_off), static_cast<uint32_t>(rank_idx)),
                      static_cast<uint64_t>(round_idx));
    }
    // Standalone push bench mode (wait_gemm == 0): also wait for all peers & reset kCombineSent on block 0
    if (!wait_gemm) {
        const uint64_t start = static_cast<uint64_t>(asc_get_system_cycle());
        for (uint32_t peer = 0; peer < static_cast<uint32_t>(num_ranks); ++peer) {
            auto* ptr = ready_prefix_ptr(sym_base, static_cast<uint64_t>(prefix_off), peer);
            while (asc_load_dev(ptr) < static_cast<uint64_t>(round_idx)) {
                if (static_cast<uint64_t>(asc_get_system_cycle()) - start > 3000000000ull) break;
                backoff();
            }
        }
        if (block_idx == 0) {
            for (uint32_t b = 0; b < static_cast<uint32_t>(num_blocks); ++b) {
                asc_store_dev(stage_flag_ptr(sym_base, static_cast<uint64_t>(progress_off), kCombineSent, b), uint32_t{0});
            }
            asc_sync_data_barrier(DSB_DDR);
        }
    }
#endif
}

// ============================================================================
// 4. AIV0: Wait for all peers' combine_ready_prefix >= round_idx & reset local progress
// ============================================================================
__aicore__ inline void aiv0_wait_combine_and_cleanup(
    int64_t sym_base_i64,
    int32_t num_ranks,
    int32_t block_idx,
    int32_t num_blocks,
    int64_t progress_off,
    int64_t prefix_off,
    int32_t round_idx) {
#if defined(__DAV_C310__) || defined(__CCE__)
    if ASCEND_IS_AIC return;
    if (asc_get_sub_block_id() != 0) return;

    __gm__ uint8_t* sym_base = reinterpret_cast<__gm__ uint8_t*>(static_cast<uint64_t>(sym_base_i64));
    // Every AIV0 waits until all peers have finished pushing to this rank for round_idx
    const uint64_t start = static_cast<uint64_t>(asc_get_system_cycle());
    for (uint32_t peer = 0; peer < static_cast<uint32_t>(num_ranks); ++peer) {
        auto* ptr = ready_prefix_ptr(sym_base, static_cast<uint64_t>(prefix_off), peer);
        while (asc_load_dev(ptr) < static_cast<uint64_t>(round_idx)) {
            if (static_cast<uint64_t>(asc_get_system_cycle()) - start > 3000000000ull) break;
            backoff();
        }
    }
    // Wait until local kCombineSent is also retired before resetting progress_blocks
    wait_progress(sym_base, static_cast<uint64_t>(progress_off), kCombineSent, static_cast<uint32_t>(num_blocks));
    asc_sync_data_barrier(DSB_DDR);

    // Block 0 resets local progress flags for next round
    if (block_idx == 0) {
        for (uint32_t st = 0; st < kNumProgressStages; ++st) {
            for (uint32_t b = 0; b < static_cast<uint32_t>(num_blocks); ++b) {
                asc_store_dev(stage_flag_ptr(sym_base, static_cast<uint64_t>(progress_off), st, b), uint32_t{0});
            }
        }
        asc_sync_data_barrier(DSB_DDR);
    }
#endif
}

} // namespace tl_mega
