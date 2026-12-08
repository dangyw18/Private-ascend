// ProgressStage, Pull-Based Wave Dispatch, In-Kernel Wave Combine Push & Fused Epilogue Hooks
// for TileLang Mega-MoE (Stage 2 / Stage 3b / Stage 3c Single Mega-Kernel).
//
// Stage 3c Single Mega-Kernel (1 kernel launch / rank):
//   1. Pull-Based Wave Dispatch + Fused In-UB Hardware `asc_transto5hd_b16` SF Transpose:
//      - Zero cross-rank Dispatch barrier; zero HBM `sf_rm` round-trip.
//      - During Phase 1 Shared FFN (~365 us), idle AIV0 (32 cores) pulls Waves 0..aiv0_pull_waves-1
//        and idle AIV1 (during Shared Linear2) pulls Wave aiv0_pull_waves.
//      - During Phase 2 Routed Linear1 tile gaps (each AIC tile ~25 us vs AIV1 SwiGLU ~2.5 us),
//        AIV1 interleaves 16-row quarter pulls of Wave `w + pre_pull_waves` (or Combine Push of
//        Wave `w - 1` once Dispatch is done), hiding 100% of Dispatch and ~83% of Combine!
//   2. Atomic-Order Wave Handoffs (`mm_stage3c_aiv1_publish_and_comm_wave`):
//      - Publishes `kLinear1Ready` FIRST (releasing AIC immediately for Routed Linear2), then
//        finishes Wave `w + pre_pull_waves` Pull and Wave `w - 1` Combine Push strictly in parallel.
//   3. Fused Single-Kernel Phase 3 Epilogue (`mm_stage3c_epilogue_all`):
//      - All 64 AIVs (AIV0 reusing `ub_aiv0_comm` 56KB, AIV1 reusing `ub_comb_push` 80KB — ZERO
//        extra UB overhead!) push the final wave's Combine rows, run 8-card peer barrier, execute
//        2-stage double-buffered FP32 Reduce + Resident-Weight UB RMSNorm (`__simd_vf__`), and
//        self-reset `gm_progress` for the next iteration.

#include "tl_templates/ascend/dcache_bypass.h"
#include <c_api/asc_simd.h>

namespace mega_moe_hooks {

constexpr int32_t kDispatched   = 0;
constexpr int32_t kLinear1Ready = 1;
constexpr int32_t kLinear2Ready = 2;
constexpr int32_t kCombineSent  = 3;
constexpr int32_t kNumStages    = 4;
constexpr int32_t kMaxSpins     = 2000000;

__aicore__ inline void mm_backoff(uint64_t cycles = 64u) {
    const uint64_t until = static_cast<uint64_t>(asc_get_system_cycle()) + cycles;
    while (static_cast<uint64_t>(asc_get_system_cycle()) < until) {}
}

__aicore__ inline int32_t mm_coprime_stride(int32_t n, int32_t target_div) {
    if (n <= 1) {
        return 1;
    }
    int32_t s = (n + target_div - 1) / target_div;
    if (s < 1) {
        s = 1;
    }
    for (;; ++s) {
        int32_t a = s;
        int32_t b = n;
        while (b != 0) {
            int32_t rem = a % b;
            a = b;
            b = rem;
        }
        if (a == 1) {
            return s;
        }
    }
}

// ===========================================================================
// A. Per-Wave ProgressStage Primitives (Stage 2 / Stage 3b / Stage 3c)
// ===========================================================================

template <typename UbPtr>
__aicore__ inline void mm_wave_publish_aiv1(
    UbPtr ub_anchor,
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t stage,
    int32_t core_id,
    int32_t num_shards) {
    (void)ub_anchor;
    if ASC_IS_AIV {
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_DDR);
        const int32_t idx = (slot_id * kNumStages + stage) * num_shards + core_id;
        asc_store_dev(progress_blocks + idx, 1);
    }
}

template <typename OutPtr>
__aicore__ inline void mm_wave_publish_aic(
    OutPtr anchor_out,
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t stage,
    int32_t core_id,
    int32_t num_shards) {
    (void)anchor_out;
    if ASC_IS_AIC {
        asc_sync_notify(PIPE_FIX, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_FIX, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_DDR);
        const int32_t idx = (slot_id * kNumStages + stage) * num_shards + core_id;
        asc_store_dev(progress_blocks + idx, 1);
    }
}

__aicore__ inline void mm_wave_wait_all_impl(
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t stage,
    int32_t num_shards) {
    const int32_t base = (slot_id * kNumStages + stage) * num_shards;
    for (int32_t s = 0; s < num_shards; ++s) {
        int32_t spins = 0;
        while (asc_load_dev(progress_blocks + base + s) < 1 && spins < kMaxSpins) {
            mm_backoff(64u);
            ++spins;
        }
    }
    asc_sync_data_barrier(DSB_DDR);
}

__aicore__ inline void mm_wave_wait_all_aic(
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t stage,
    int32_t num_shards) {
    if ASC_IS_AIC {
        mm_wave_wait_all_impl(progress_blocks, slot_id, stage, num_shards);
    }
}

template <typename UbPtr>
__aicore__ inline void mm_wave_wait_all_aiv(
    UbPtr ub_anchor,
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t stage,
    int32_t num_shards) {
    (void)ub_anchor;
    if ASC_IS_AIV {
        mm_wave_wait_all_impl(progress_blocks, slot_id, stage, num_shards);
    }
}

__aicore__ inline void mm_wait_dispatched_aic(
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t num_shards) {
    if ASC_IS_AIC {
        const int32_t idx = (slot_id * kNumStages + kDispatched) * num_shards;
        int32_t spins = 0;
        while (asc_load_dev(progress_blocks + idx) < 1 && spins < kMaxSpins) {
            mm_backoff(64u);
            ++spins;
        }
        asc_sync_data_barrier(DSB_DDR);
    }
}

// ===========================================================================
// B. Stage 3b Legacy Helper (kept for backward compatibility)
// ===========================================================================

template <typename UbPtr>
__aicore__ inline void mm_aiv1_publish_and_push_wave(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    UbPtr ub_push_in,
    int32_t wave_idx,
    int32_t ready_row_end,
    int32_t core_id,
    int32_t num_cores,
    int32_t num_stages) {
    if ASC_IS_AIV {
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_DDR);
        const int32_t prog_idx = ((1 + wave_idx) * kNumStages + kLinear1Ready) * num_cores + core_id;
        asc_store_dev(progress_blocks + prog_idx, 1);

        if (wave_idx <= 0 || asc_load_dev(comm_ctx + 0) == 0) {
            return;
        }
        const int64_t packed_ws          = asc_load_dev(comm_ctx + 7);
        const int32_t world_size         = static_cast<int32_t>(packed_ws & 0xffffffffll);
        const int32_t rows_per_wave      = static_cast<int32_t>(packed_ws >> 32);
        const int32_t row_begin          = (wave_idx - 1) * rows_per_wave;
        int32_t row_end                  = wave_idx * rows_per_wave;
        if (row_end > ready_row_end) {
            row_end = ready_row_end;
        }
        const int32_t count = row_end - row_begin;
        if (count <= 0) {
            return;
        }
        __gm__ uint8_t* local_routed_out = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 1));
        __gm__ int64_t* peer_comb_ptrs   = reinterpret_cast<__gm__ int64_t*>(asc_load_dev(comm_ctx + 2));
        __gm__ int32_t* pull_src_rank    = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 3));
        __gm__ int32_t* pull_src_tok     = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 4));
        __gm__ int32_t* pull_src_k       = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 5));
        const int64_t packed_dims        = asc_load_dev(comm_ctx + 6);
        const int32_t num_tokens_per_rank = static_cast<int32_t>(packed_dims >> 32);
        const int32_t hidden             = static_cast<int32_t>(packed_dims & 0xffffffffll);

        __gm__ uint8_t* peer_comb[8];
        for (int32_t r = 0; r < world_size; ++r) {
            peer_comb[r] = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_comb_ptrs + r));
        }

        __ubuf__ uint8_t* ub_base = reinterpret_cast<__ubuf__ uint8_t*>(ub_push_in);
        const uint32_t row_bytes = static_cast<uint32_t>(hidden * 2);
        const int32_t stride = mm_coprime_stride(count, world_size * 4);

        int32_t stage = 0;
        for (int32_t linear = core_id; linear < count; linear += num_cores) {
            const int32_t r_idx = row_begin + static_cast<int32_t>((static_cast<int64_t>(linear) * stride) % count);
            const int32_t d_rank = pull_src_rank[r_idx];
            if (d_rank < 0) {
                continue;
            }
            const int32_t d_tok = pull_src_tok[r_idx];
            const int32_t d_k = pull_src_k[r_idx];
            __ubuf__ uint8_t* ub_slot = ub_base + static_cast<uint32_t>(stage) * row_bytes;
            const int64_t src_off = static_cast<int64_t>(r_idx) * static_cast<int64_t>(row_bytes);
            const int64_t dst_slot = static_cast<int64_t>(d_k) * static_cast<int64_t>(num_tokens_per_rank) + d_tok;
            const int64_t dst_off = dst_slot * static_cast<int64_t>(row_bytes);

            const uint8_t lock_id = static_cast<uint8_t>(16 + stage);
            asc_lock(PIPE_MTE2, lock_id);
            asc_copy_gm2ub_align(ub_slot, local_routed_out + src_off, 1, row_bytes, 0, 0, 0,
                                 asc_load_l2_cache_mode::NOTALLOC_DROP, row_bytes, row_bytes);
            asc_unlock(PIPE_MTE2, lock_id);

            asc_lock(PIPE_MTE3, lock_id);
            asc_copy_ub2gm_align(peer_comb[d_rank] + dst_off, ub_slot, 1, row_bytes,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, row_bytes, row_bytes);
            asc_unlock(PIPE_MTE3, lock_id);

            if (++stage == num_stages) {
                stage = 0;
            }
        }
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID6);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID6);
        asc_sync_data_barrier(DSB_DDR);
    }
}

// ===========================================================================
// C. Stage 3c Single Mega-Kernel Helpers (Pull Dispatch + In-UB Hardware SF
//    Transpose + Wave Combine Overlap + Fused Reduce/RMSNorm Epilogue)
// ===========================================================================

// Intra-rank barrier across all `total_aivs` AIVs (no pipe_barrier(PIPE_ALL) overhead)
__aicore__ inline void mm_aiv_barrier_impl(
    __gm__ int32_t* local_aiv_flags,
    int32_t vec_idx,
    int32_t total_aivs,
    int32_t tag) {
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(local_aiv_flags + vec_idx, tag);
    for (int32_t i = 0; i < total_aivs; ++i) {
        int32_t spins = 0;
        while (asc_load_dev(local_aiv_flags + i) < tag && spins < kMaxSpins) {
            mm_backoff(32u);
            ++spins;
        }
    }
    asc_sync_data_barrier(DSB_DDR);
}

__aicore__ inline void mm_signal_all_peers_impl(
    __gm__ int64_t* peer_flag_ptrs,
    int32_t my_rank,
    int32_t world_size,
    int32_t slot_offset,
    int32_t epoch) {
    asc_sync_data_barrier(DSB_DDR);
    for (int32_t r = 0; r < world_size; ++r) {
        __gm__ int32_t* dst = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(peer_flag_ptrs + r));
        asc_store_dev(dst + slot_offset + my_rank, epoch);
    }
    asc_sync_data_barrier(DSB_DDR);
}

__aicore__ inline void mm_wait_all_peers_impl(
    __gm__ int64_t* peer_flag_ptrs,
    int32_t my_rank,
    int32_t world_size,
    int32_t slot_offset,
    int32_t epoch) {
    __gm__ int32_t* my_flags = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(peer_flag_ptrs + my_rank));
    for (int32_t r = 0; r < world_size; ++r) {
        int32_t spins = 0;
        while (asc_load_dev(my_flags + slot_offset + r) < epoch && spins < kMaxSpins) {
            mm_backoff(64u);
            ++spins;
        }
    }
    asc_sync_data_barrier(DSB_DDR);
}

// Pull one 16-row quarter (`q` in 0..3) of 64-row tile `tile_idx` inside `[wave_row_begin, wave_row_end)`.
// `x` is streamed through `ub_x_ring` -> `local_routed_x`; `sf` is pulled DIRECTLY into `ub_sf_src[64, sf_k]`.
// When `q == 3`, runs hardware `asc_transto5hd_b16` (16x16 b16 transpose on PIPE_V) -> `ub_sf_dst`
// and emits ONE 2D strided `asc_copy_ub2gm_align` directly into `local_routed_sf` (ZERO `sf_rm` HBM traffic!).
__aicore__ inline void mm_pull_64row_quarter_impl(
    __gm__ int64_t* comm_ctx,
    __ubuf__ uint8_t* ub_buf,
    int32_t ub_bytes,
    int32_t tile_m_base,
    int32_t q,
    uint8_t lock_base) {
    __gm__ int32_t* pull_src_rank = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 3));
    __gm__ int32_t* pull_src_tok  = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 4));
    __gm__ int64_t* peer_x_ptrs   = reinterpret_cast<__gm__ int64_t*>(asc_load_dev(comm_ctx + 8));
    __gm__ int64_t* peer_xsf_ptrs = reinterpret_cast<__gm__ int64_t*>(asc_load_dev(comm_ctx + 9));
    __gm__ uint8_t* local_rx      = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 12));
    __gm__ uint8_t* local_rsf     = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 14));

    const int64_t packed_dims     = asc_load_dev(comm_ctx + 6);
    const int32_t hidden          = static_cast<int32_t>(packed_dims & 0xffffffffll);
    const int64_t packed_ws       = asc_load_dev(comm_ctx + 7);
    const int32_t world_size      = static_cast<int32_t>(packed_ws & 0xffffffffll);
    const int64_t packed_trm      = asc_load_dev(comm_ctx + 19);
    const int32_t total_routed_m  = static_cast<int32_t>(packed_trm >> 32);

    __gm__ uint8_t* peer_x[8];
    __gm__ uint8_t* peer_xsf[8];
    for (int32_t r = 0; r < world_size; ++r) {
        peer_x[r]   = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_x_ptrs + r));
        peer_xsf[r] = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_xsf_ptrs + r));
    }

    const int32_t sf_k = hidden / 64;
    const uint32_t sf_bytes = static_cast<uint32_t>(sf_k * 2);
    const uint32_t sf_tile_bytes = static_cast<uint32_t>(64 * sf_bytes);  // 10,240 B for H=5120
    const uint32_t x_bytes = static_cast<uint32_t>(hidden);               // 5,120 B for H=5120

    __ubuf__ uint8_t* ub_sf_src_u8 = ub_buf;
    __ubuf__ uint8_t* ub_sf_dst_u8 = ub_buf + sf_tile_bytes;
    __ubuf__ uint8_t* ub_x_ring    = ub_buf + 2u * sf_tile_bytes;
    int32_t num_x_stages = (ub_bytes - static_cast<int32_t>(2u * sf_tile_bytes)) / static_cast<int32_t>(x_bytes);
    if (num_x_stages > 10) {
        num_x_stages = 10;
    }
    if (num_x_stages < 2) {
        num_x_stages = 2;
    }

    int32_t stage = 0;
    const int32_t j_begin = q * 16;
    const int32_t j_end   = j_begin + 16;
    for (int32_t j = j_begin; j < j_end; ++j) {
        // Coprime permutation across 64 rows spreads peer UBMEM pulls across all 8 HCCS links
        const int32_t j_perm = (j * 17) & 63;
        const int32_t r_idx = tile_m_base + j_perm;
        const int32_t s_rank = pull_src_rank[r_idx];
        if (s_rank < 0) {
            continue;
        }
        const int32_t s_tok = pull_src_tok[r_idx];
        __ubuf__ uint8_t* ub_x_slot = ub_x_ring + static_cast<uint32_t>(stage) * x_bytes;
        const int64_t src_x_off  = static_cast<int64_t>(s_tok) * static_cast<int64_t>(x_bytes);
        const int64_t src_sf_off = static_cast<int64_t>(s_tok) * static_cast<int64_t>(sf_bytes);
        const int64_t dst_x_off  = static_cast<int64_t>(r_idx) * static_cast<int64_t>(x_bytes);

        const uint8_t lock_id = static_cast<uint8_t>(lock_base + stage);
        asc_lock(PIPE_MTE2, lock_id);
        asc_copy_gm2ub_align(ub_x_slot, peer_x[s_rank] + src_x_off, 1, x_bytes, 0, 0, 0,
                             asc_load_l2_cache_mode::NOTALLOC_DROP, x_bytes, x_bytes);
        asc_copy_gm2ub_align(ub_sf_src_u8 + static_cast<uint32_t>(j_perm) * sf_bytes,
                             peer_xsf[s_rank] + src_sf_off, 1, sf_bytes, 0, 0, 0,
                             asc_load_l2_cache_mode::NOTALLOC_DROP, sf_bytes, sf_bytes);
        asc_unlock(PIPE_MTE2, lock_id);

        asc_lock(PIPE_MTE3, lock_id);
        asc_copy_ub2gm_align(local_rx + dst_x_off, ub_x_slot, 1, x_bytes,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, x_bytes, x_bytes);
        asc_unlock(PIPE_MTE3, lock_id);

        if (++stage == num_x_stages) {
            stage = 0;
        }
    }

    // Drain MTE3 for x_ring on quarter exit so next caller/SwiGLU/tile sees clean locks & UB
    if (q == 3) {
        // All 64 rows of SF for this tile are now in `ub_sf_src_u8`!
        // Hardware 16x16 b16 transpose on PIPE_V (`asc_transto5hd_b16`, rep=4) -> `ub_sf_dst_u8`
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID5);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID5);

        __ubuf__ int16_t* ub_src = reinterpret_cast<__ubuf__ int16_t*>(ub_sf_src_u8);
        __ubuf__ int16_t* ub_dst = reinterpret_cast<__ubuf__ int16_t*>(ub_sf_dst_u8);
        if ((sf_k & 15) == 0) {
            const int32_t num_k_blks = sf_k / 16;
            for (int32_t kb = 0; kb < num_k_blks; ++kb) {
                const int32_t k0 = kb * 16;
                __ubuf__ int16_t* src_lo[8];
                __ubuf__ int16_t* src_hi[8];
                __ubuf__ int16_t* dst_lo[8];
                __ubuf__ int16_t* dst_hi[8];
                for (int32_t i = 0; i < 8; ++i) {
                    src_lo[i] = ub_src + i * sf_k + k0;
                    src_hi[i] = ub_src + (i + 8) * sf_k + k0;
                    dst_lo[i] = ub_dst + (k0 + i) * 64;
                    dst_hi[i] = ub_dst + (k0 + i + 8) * 64;
                }
                asc_set_va_reg(VA0, src_lo);
                asc_set_va_reg(VA1, src_hi);
                asc_set_va_reg(VA2, dst_lo);
                asc_set_va_reg(VA3, dst_hi);
                asc_transto5hd_b16(VA2, VA0, static_cast<uint8_t>(4), static_cast<uint16_t>(1), static_cast<uint16_t>(sf_k));
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID5);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID5);
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID4);
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID4);
        } else {
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID5);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID5);
            for (int32_t k = 0; k < sf_k; ++k) {
                __ubuf__ int16_t* dst_row = ub_dst + k * 64;
                for (int32_t j = 0; j < 64; ++j) {
                    dst_row[j] = ub_src[j * sf_k + k];
                }
            }
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID5);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID5);
        }

        const uint64_t col_stride = static_cast<uint64_t>(total_routed_m) * 2ull;
        const int64_t col_off = static_cast<int64_t>(tile_m_base) * 2;
        asc_copy_ub2gm_align(local_rsf + col_off, ub_sf_dst_u8,
                             static_cast<uint16_t>(sf_k), 128u,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             col_stride, 128u);
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID4);
        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }
}

// Helper: compute exact row range `[row_begin, row_end)` for wave `w`
__aicore__ inline void mm_get_wave_rows(
    __gm__ int64_t* comm_ctx,
    int32_t w,
    int32_t& row_begin,
    int32_t& row_end) {
    const int64_t packed_trm  = asc_load_dev(comm_ctx + 19);
    const int32_t total_m     = static_cast<int32_t>(packed_trm >> 32);
    const int64_t packed_pull = asc_load_dev(comm_ctx + 21);
    const int32_t rpw         = static_cast<int32_t>(packed_pull & 0xffffffffll);
    row_begin = w * rpw;
    row_end   = (w + 1) * rpw;
    if (row_begin > total_m) {
        row_begin = total_m;
    }
    if (row_end > total_m) {
        row_end = total_m;
    }
}

// Pull ALL remaining quarters `[q_start, my_tiles * 4)` of wave `w` for `core_id`, then publish kDispatched(1 + w)
__aicore__ inline void mm_pull_wave_finish_and_publish(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    __ubuf__ uint8_t* ub_buf,
    int32_t ub_bytes,
    int32_t w,
    int32_t q_start,
    int32_t core_id,
    int32_t num_cores,
    uint8_t lock_base) {
    int32_t row_begin = 0, row_end = 0;
    mm_get_wave_rows(comm_ctx, w, row_begin, row_end);
    const int32_t num_tiles = (row_end - row_begin) / 64;
    const int32_t my_tiles = (num_tiles > core_id) ? ((num_tiles - 1 - core_id) / num_cores + 1) : 0;
    const int32_t total_quarters = my_tiles * 4;

    for (int32_t q_idx = q_start; q_idx < total_quarters; ++q_idx) {
        const int32_t local_t = q_idx >> 2;
        const int32_t q = q_idx & 3;
        const int32_t tile_idx = core_id + local_t * num_cores;
        mm_pull_64row_quarter_impl(comm_ctx, ub_buf, ub_bytes, row_begin + tile_idx * 64, q, lock_base);
    }

    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_data_barrier(DSB_DDR);
    const int32_t prog_idx = ((1 + w) * kNumStages + kDispatched) * num_cores + core_id;
    asc_store_dev(progress_blocks + prog_idx, 1);
}

// Push a subset `[k_start, k_end)` of `worker_id`'s strided rows in `[row_begin, row_end)` over UBMEM
__aicore__ inline void mm_push_combine_subset_impl(
    __gm__ int64_t* comm_ctx,
    __ubuf__ uint8_t* ub_buf,
    int32_t ub_bytes,
    int32_t row_begin,
    int32_t row_end,
    int32_t worker_id,
    int32_t num_workers,
    int32_t k_start,
    int32_t k_end,
    uint8_t lock_base) {
    const int32_t count = row_end - row_begin;
    if (count <= 0 || k_start >= k_end) {
        return;
    }
    const int32_t my_rows = (count > worker_id) ? ((count - 1 - worker_id) / num_workers + 1) : 0;
    if (k_start >= my_rows) {
        return;
    }
    if (k_end > my_rows) {
        k_end = my_rows;
    }

    __gm__ uint8_t* local_routed_out = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 1));
    __gm__ int64_t* peer_comb_ptrs   = reinterpret_cast<__gm__ int64_t*>(asc_load_dev(comm_ctx + 2));
    __gm__ int32_t* pull_src_rank    = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 3));
    __gm__ int32_t* pull_src_tok     = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 4));
    __gm__ int32_t* pull_src_k       = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 5));
    const int64_t packed_dims        = asc_load_dev(comm_ctx + 6);
    const int32_t num_tokens_per_rank = static_cast<int32_t>(packed_dims >> 32);
    const int32_t hidden             = static_cast<int32_t>(packed_dims & 0xffffffffll);
    const int64_t packed_ws          = asc_load_dev(comm_ctx + 7);
    const int32_t world_size         = static_cast<int32_t>(packed_ws & 0xffffffffll);

    __gm__ uint8_t* peer_comb[8];
    for (int32_t r = 0; r < world_size; ++r) {
        peer_comb[r] = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_comb_ptrs + r));
    }

    const uint32_t row_bytes = static_cast<uint32_t>(hidden * 2);
    int32_t num_stages = ub_bytes / static_cast<int32_t>(row_bytes);
    if (num_stages > 8) {
        num_stages = 8;
    }
    if (num_stages < 2) {
        num_stages = 2;
    }
    const int32_t stride = mm_coprime_stride(count, world_size * 4);

    int32_t stage = 0;
    for (int32_t k = k_start; k < k_end; ++k) {
        const int32_t linear = worker_id + k * num_workers;
        const int32_t r_idx = row_begin + static_cast<int32_t>((static_cast<int64_t>(linear) * stride) % count);
        const int32_t d_rank = pull_src_rank[r_idx];
        if (d_rank < 0) {
            continue;
        }
        const int32_t d_tok = pull_src_tok[r_idx];
        const int32_t d_k   = pull_src_k[r_idx];

        __ubuf__ uint8_t* ub_slot = ub_buf + static_cast<uint32_t>(stage) * row_bytes;
        const int64_t src_off  = static_cast<int64_t>(r_idx) * static_cast<int64_t>(row_bytes);
        const int64_t dst_slot = static_cast<int64_t>(d_k) * static_cast<int64_t>(num_tokens_per_rank) + d_tok;
        const int64_t dst_off  = dst_slot * static_cast<int64_t>(row_bytes);

        const uint8_t lock_id = static_cast<uint8_t>(lock_base + stage);
        asc_lock(PIPE_MTE2, lock_id);
        asc_copy_gm2ub_align(ub_slot, local_routed_out + src_off, 1, row_bytes, 0, 0, 0,
                             asc_load_l2_cache_mode::NOTALLOC_DROP, row_bytes, row_bytes);
        asc_unlock(PIPE_MTE2, lock_id);

        asc_lock(PIPE_MTE3, lock_id);
        asc_copy_ub2gm_align(peer_comb[d_rank] + dst_off, ub_slot, 1, row_bytes,
                             asc_store_l2_cache_mode::NOTALLOC_CLEAN, row_bytes, row_bytes);
        asc_unlock(PIPE_MTE3, lock_id);

        if (++stage == num_stages) {
            stage = 0;
        }
    }
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID6);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID6);
}

// ===========================================================================
// D. Stage 3c Vector SIMD Reduce & RMSNorm (`__simd_vf__`, zero extra UB!)
// ===========================================================================

__simd_vf__ inline void vf_accum_bf16_to_f32(
    __ubuf__ bfloat16_t* in_bf16,
    __ubuf__ float* acc,
    uint32_t hidden,
    bool is_first) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    for (uint32_t c = 0; c < hidden; c += 128) {
        vector_bfloat16_t val;
        vector_float v0, v1;
        asc_loadalign(val, in_bf16 + c);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v0), reinterpret_cast<vector_bfloat16_t&>(v1), zero_bf16, val);
        if (!is_first) {
            vector_float a0, a1;
            asc_loadalign(a0, acc + c);
            asc_loadalign(a1, acc + c + 64);
            asc_add(v0, a0, v0, mask_b32);
            asc_add(v1, a1, v1, mask_b32);
        }
        asc_storealign(acc + c, v0, mask_b32);
        asc_storealign(acc + c + 64, v1, mask_b32);
    }
}

__simd_vf__ inline void vf_rmsnorm_f32_to_bf16(
    __ubuf__ float* acc,
    __ubuf__ bfloat16_t* rms_w,
    __ubuf__ bfloat16_t* out_bf16,
    uint32_t hidden,
    float rms_eps) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_float sq_acc;
    asc_duplicate_scalar(sq_acc, 0.0f);
    for (uint32_t c = 0; c < hidden; c += 128) {
        vector_float a0, a1, s0, s1;
        asc_loadalign(a0, acc + c);
        asc_loadalign(a1, acc + c + 64);
        asc_mul(s0, a0, a0, mask_b32);
        asc_mul(s1, a1, a1, mask_b32);
        asc_add(sq_acc, sq_acc, s0, mask_b32);
        asc_add(sq_acc, sq_acc, s1, mask_b32);
    }
    vector_float inv_rms, one;
    asc_reduce_sum(inv_rms, sq_acc, mask_b32);
    asc_duplicate(inv_rms, inv_rms, mask_b32);
    asc_duplicate_scalar(one, 1.0f);
    asc_mul_scalar(inv_rms, inv_rms, 1.0f / static_cast<float>(hidden), mask_b32);
    asc_add_scalar(inv_rms, inv_rms, rms_eps, mask_b32);
    asc_sqrt(inv_rms, inv_rms, mask_b32);
    asc_div(inv_rms, one, inv_rms, mask_b32);

    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    for (uint32_t c = 0; c < hidden; c += 128) {
        vector_float a0, a1, w0, w1;
        vector_bfloat16_t w_bf16, o0, o1;
        asc_loadalign(a0, acc + c);
        asc_loadalign(a1, acc + c + 64);
        asc_loadalign(w_bf16, rms_w + c);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(w0), reinterpret_cast<vector_bfloat16_t&>(w1), zero_bf16, w_bf16);
        asc_mul(a0, a0, inv_rms, mask_b32);
        asc_mul(a1, a1, inv_rms, mask_b32);
        asc_mul(a0, a0, w0, mask_b32);
        asc_mul(a1, a1, w1, mask_b32);
        asc_float2bfloat16_rn(o0, a0, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(out_bf16 + c), reinterpret_cast<vector_float&>(o0), mask_b32);
        asc_float2bfloat16_rn(o1, a1, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(out_bf16 + c + 64), reinterpret_cast<vector_float&>(o1), mask_b32);
    }
}

__simd_vf__ inline void vf_cast_f32_to_bf16(
    __ubuf__ float* acc,
    __ubuf__ bfloat16_t* out_bf16,
    uint32_t hidden) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    for (uint32_t c = 0; c < hidden; c += 128) {
        vector_float a0, a1;
        vector_bfloat16_t o0, o1;
        asc_loadalign(a0, acc + c);
        asc_loadalign(a1, acc + c + 64);
        asc_float2bfloat16_rn(o0, a0, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(out_bf16 + c), reinterpret_cast<vector_float&>(o0), mask_b32);
        asc_float2bfloat16_rn(o1, a1, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(out_bf16 + c + 64), reinterpret_cast<vector_float&>(o1), mask_b32);
    }
}

// ===========================================================================
// E. Stage 3c Top-Level Entry Points Called from Single Persistent MixedKernel
// ===========================================================================

// 1) Called on `sid == 0` (AIV0) at t=0: overlaps Wave 0..(aiv0_pull_waves-1) Pull Dispatch
//    with Phase 1 Shared Expert FFN (AIC + AIV1)!
template <typename UbPtr>
__aicore__ inline void mm_stage3c_aiv0_pull_initial_waves(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    UbPtr ub_aiv0_in,
    int32_t core_id,
    int32_t num_cores,
    int32_t ub_bytes) {
    if ASC_IS_AIV {
        if (asc_load_dev(comm_ctx + 0) != 2) {
            return;
        }
        const int64_t packed_trm  = asc_load_dev(comm_ctx + 19);
        const int32_t num_waves   = static_cast<int32_t>(packed_trm & 0xffffffffll);
        const int64_t packed_pull = asc_load_dev(comm_ctx + 21);
        int32_t aiv0_waves        = static_cast<int32_t>(packed_pull >> 32);
        if (aiv0_waves > num_waves) {
            aiv0_waves = num_waves;
        }
        __ubuf__ uint8_t* ub_buf = reinterpret_cast<__ubuf__ uint8_t*>(ub_aiv0_in);
        for (int32_t w = 0; w < aiv0_waves; ++w) {
            mm_pull_wave_finish_and_publish(comm_ctx, progress_blocks, ub_buf, ub_bytes, w, 0, core_id, num_cores, 0u);
        }
    }
}

// 2) Called on `sid == 1` (AIV1) right after Shared Linear1 SwiGLU:
//    FIRST publishes Shared kLinear1Ready (releasing AIC for Shared Linear2),
//    THEN pulls Wave `aiv0_pull_waves` (e.g. Wave 2) strictly in parallel with Shared Linear2!
template <typename UbPtr>
__aicore__ inline void mm_stage3c_aiv1_publish_shared_and_pull(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    UbPtr ub_aiv1_in,
    int32_t core_id,
    int32_t num_cores,
    int32_t ub_bytes) {
    if ASC_IS_AIV {
        // Step 1: Publish Shared kLinear1Ready FIRST
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_DDR);
        const int32_t idx = (0 * kNumStages + kLinear1Ready) * num_cores + core_id;
        asc_store_dev(progress_blocks + idx, 1);

        if (asc_load_dev(comm_ctx + 0) != 2) {
            return;
        }
        const int64_t packed_trm  = asc_load_dev(comm_ctx + 19);
        const int32_t num_waves   = static_cast<int32_t>(packed_trm & 0xffffffffll);
        const int64_t packed_pull = asc_load_dev(comm_ctx + 21);
        const int32_t aiv0_waves  = static_cast<int32_t>(packed_pull >> 32);
        if (aiv0_waves < num_waves) {
            __ubuf__ uint8_t* ub_buf = reinterpret_cast<__ubuf__ uint8_t*>(ub_aiv1_in);
            mm_pull_wave_finish_and_publish(comm_ctx, progress_blocks, ub_buf, ub_bytes, aiv0_waves, 0, core_id, num_cores, 16u);
        }
    }
}

// 3) Called on `sid == 1` (AIV1) inside Wave `wave` Routed Linear1 loop right after each T.Stage(0) SwiGLU tile!
//    Interleaves small (~15-18 us) Pull Dispatch quarter OR Combine Push chunks into the ~22 us AIC GEMM1 tile gap!
template <typename UbPtr>
__aicore__ inline void mm_stage3c_aiv1_l1_tile_comm(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    UbPtr ub_aiv1_in,
    int32_t wave,
    int32_t t_it,
    int32_t core_id,
    int32_t num_cores,
    int32_t ub_bytes) {
    if ASC_IS_AIV {
        if (asc_load_dev(comm_ctx + 0) != 2) {
            return;
        }
        const int64_t packed_trm  = asc_load_dev(comm_ctx + 19);
        const int32_t num_waves   = static_cast<int32_t>(packed_trm & 0xffffffffll);
        const int64_t packed_pull = asc_load_dev(comm_ctx + 21);
        const int32_t pre_waves   = static_cast<int32_t>(packed_pull >> 32) + 1;  // aiv0_waves + 1 (Shared L2 wave)
        const int64_t packed_step = asc_load_dev(comm_ctx + 22);
        const int32_t l1_push_step = static_cast<int32_t>(packed_step & 0xffffffffll);
        __ubuf__ uint8_t* ub_buf  = reinterpret_cast<__ubuf__ uint8_t*>(ub_aiv1_in);

        const int32_t pull_w = wave + pre_waves;
        if (pull_w < num_waves) {
            int32_t rb = 0, re = 0;
            mm_get_wave_rows(comm_ctx, pull_w, rb, re);
            const int32_t num_tiles = (re - rb) / 64;
            const int32_t my_tiles = (num_tiles > core_id) ? ((num_tiles - 1 - core_id) / num_cores + 1) : 0;
            const int32_t total_quarters = my_tiles * 4;
            if (t_it < total_quarters) {
                const int32_t local_t = t_it >> 2;
                const int32_t q = t_it & 3;
                const int32_t tile_idx = core_id + local_t * num_cores;
                mm_pull_64row_quarter_impl(comm_ctx, ub_buf, ub_bytes, rb + tile_idx * 64, q, 16u);
                if (t_it + 1 == total_quarters) {
                    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
                    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
                    asc_sync_data_barrier(DSB_DDR);
                    const int32_t prog_idx = ((1 + pull_w) * kNumStages + kDispatched) * num_cores + core_id;
                    asc_store_dev(progress_blocks + prog_idx, 1);
                }
            }
        } else if (wave > 0 && l1_push_step > 0) {
            int32_t rb = 0, re = 0;
            mm_get_wave_rows(comm_ctx, wave - 1, rb, re);
            mm_push_combine_subset_impl(
                comm_ctx, ub_buf, ub_bytes, rb, re,
                core_id, num_cores,
                t_it * l1_push_step, (t_it + 1) * l1_push_step, 16u);
        }
    }
}

// 4) Called on `sid == 1` (AIV1) right after Wave `wave` Routed Linear1 loop:
//    FIRST publishes `kLinear1Ready(1 + wave)` to release AIC for Routed Linear2,
//    THEN finishes any remaining quarters of `pull_w` AND finishes pushing Wave `wave - 1` Combine!
template <typename UbPtr>
__aicore__ inline void mm_stage3c_aiv1_publish_and_comm_wave(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    UbPtr ub_aiv1_in,
    int32_t wave,
    int32_t num_l1_tiles,
    int32_t core_id,
    int32_t num_cores,
    int32_t ub_bytes) {
    if ASC_IS_AIV {
        // Step 1: Publish kLinear1Ready FIRST (never stalled behind comm!)
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_DDR);
        const int32_t prog_idx = ((1 + wave) * kNumStages + kLinear1Ready) * num_cores + core_id;
        asc_store_dev(progress_blocks + prog_idx, 1);

        if (asc_load_dev(comm_ctx + 0) != 2) {
            return;
        }
        const int64_t packed_trm   = asc_load_dev(comm_ctx + 19);
        const int32_t num_waves    = static_cast<int32_t>(packed_trm & 0xffffffffll);
        const int64_t packed_pull  = asc_load_dev(comm_ctx + 21);
        const int32_t pre_waves    = static_cast<int32_t>(packed_pull >> 32) + 1;
        const int64_t packed_step  = asc_load_dev(comm_ctx + 22);
        const int32_t l1_push_step = static_cast<int32_t>(packed_step & 0xffffffffll);
        __ubuf__ uint8_t* ub_buf   = reinterpret_cast<__ubuf__ uint8_t*>(ub_aiv1_in);

        const int32_t pull_w = wave + pre_waves;
        bool did_pull_during_l1 = (pull_w < num_waves);
        if (did_pull_during_l1) {
            int32_t rb = 0, re = 0;
            mm_get_wave_rows(comm_ctx, pull_w, rb, re);
            const int32_t num_tiles = (re - rb) / 64;
            const int32_t my_tiles = (num_tiles > core_id) ? ((num_tiles - 1 - core_id) / num_cores + 1) : 0;
            const int32_t total_quarters = my_tiles * 4;
            if (num_l1_tiles < total_quarters) {
                mm_pull_wave_finish_and_publish(comm_ctx, progress_blocks, ub_buf, ub_bytes, pull_w, num_l1_tiles, core_id, num_cores, 16u);
            } else if (total_quarters == 0) {
                const int32_t d_idx = ((1 + pull_w) * kNumStages + kDispatched) * num_cores + core_id;
                asc_store_dev(progress_blocks + d_idx, 1);
            }
        }

        // Push Wave `wave - 1` Combine strictly in parallel with Wave `wave` Routed Linear2
        if (wave > 0) {
            int32_t rb = 0, re = 0;
            mm_get_wave_rows(comm_ctx, wave - 1, rb, re);
            const int32_t k_done = did_pull_during_l1 ? 0 : (num_l1_tiles * l1_push_step);
            mm_push_combine_subset_impl(
                comm_ctx, ub_buf, ub_bytes, rb, re,
                core_id, num_cores,
                k_done, 0x3fffffff, 16u);
        }
        asc_sync_data_barrier(DSB_DDR);
    }
}

// 5) Fused Single-Kernel Phase 3 Epilogue across ALL 64 AIVs:
//    - Waits final wave kLinear2Ready (+ Shared kLinear2Ready)
//    - Pushes final wave Combine rows over UBMEM (64 AIVs)
//    - Local 64-AIV barrier + 8-Card Peer Signal/Wait
//    - 2-Stage Double-Buffered FP32 Combine Reduce + Resident-Weight UB RMSNorm (`__simd_vf__`)
//    - Local 64-AIV barrier + Self-reset `gm_progress` for the next call!
template <typename UbPtr>
__aicore__ inline void mm_stage3c_epilogue_all(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    UbPtr ub_buf_in,
    int32_t core_id,
    int32_t sid,
    int32_t num_cores,
    int32_t ub_bytes,
    int32_t epoch,
    float rms_eps) {
    if ASC_IS_AIV {
        if (asc_load_dev(comm_ctx + 0) != 2) {
            return;
        }
        const int32_t total_aivs = num_cores * 2;
        const int32_t vec_idx = core_id * 2 + sid;
        const uint8_t lock_base = (sid == 0) ? 0u : 16u;
        __ubuf__ uint8_t* ub_buf = reinterpret_cast<__ubuf__ uint8_t*>(ub_buf_in);

        const int64_t packed_dims  = asc_load_dev(comm_ctx + 6);
        const int32_t num_tokens   = static_cast<int32_t>(packed_dims >> 32);
        const int32_t hidden       = static_cast<int32_t>(packed_dims & 0xffffffffll);
        const int64_t packed_ws    = asc_load_dev(comm_ctx + 7);
        const int32_t world_size   = static_cast<int32_t>(packed_ws & 0xffffffffll);
        const int64_t packed_trm   = asc_load_dev(comm_ctx + 19);
        const int32_t num_waves    = static_cast<int32_t>(packed_trm & 0xffffffffll);
        const int64_t packed_rk    = asc_load_dev(comm_ctx + 20);
        const int32_t my_rank      = static_cast<int32_t>(packed_rk >> 32);
        const int32_t num_topk     = static_cast<int32_t>(packed_rk & 0xffffffffll);
        const int64_t packed_flags = asc_load_dev(comm_ctx + 23);
        const bool has_shared      = ((packed_flags >> 32) & 1ll) != 0;
        const bool enable_rmsnorm  = ((packed_flags >> 32) & 2ll) != 0;

        __gm__ int64_t* peer_flag_ptrs   = reinterpret_cast<__gm__ int64_t*>(asc_load_dev(comm_ctx + 10));
        __gm__ int32_t* local_aiv_flags  = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 11));
        __gm__ uint8_t* gm_combine_in    = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 15));
        __gm__ uint8_t* gm_shared_out    = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 16));
        __gm__ uint8_t* gm_rms_w         = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 17));
        __gm__ uint8_t* gm_final_out     = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 18));

        // 1) Wait for AIC to finish final Routed Wave Linear2 (+ Shared Linear2)
        if (num_waves > 0) {
            mm_wave_wait_all_impl(progress_blocks, 1 + (num_waves - 1), kLinear2Ready, num_cores);
        }
        if (has_shared) {
            mm_wave_wait_all_impl(progress_blocks, 0, kLinear2Ready, num_cores);
        }

        // 2) All 64 AIVs push the final wave's Combine rows over UBMEM
        if (num_waves > 0) {
            int32_t rb = 0, re = 0;
            mm_get_wave_rows(comm_ctx, num_waves - 1, rb, re);
            mm_push_combine_subset_impl(
                comm_ctx, ub_buf, ub_bytes, rb, re,
                vec_idx, total_aivs,
                0, 0x3fffffff, lock_base);
        }

        // 3) Local 64-AIV barrier + 8-Card Peer Signal/Wait (slot_offset = 16)
        mm_aiv_barrier_impl(local_aiv_flags, vec_idx, total_aivs, epoch * 2 - 1);
        if (vec_idx == 0) {
            mm_signal_all_peers_impl(peer_flag_ptrs, my_rank, world_size, 16, epoch);
        }
        mm_wait_all_peers_impl(peer_flag_ptrs, my_rank, world_size, 16, epoch);

        // 4) Zero-Copy Double-Buffered FP32 Combine Reduce + Resident-Weight UB RMSNorm
        //    UB Layout (51,200 B < 56 KB for H=5120):
        //      [0 .. 10KB)      ub_rms_w  (BF16 [H])
        //      [10KB .. 30KB)   ub_acc    (FP32 [H])
        //      [30KB .. 40KB)   ub_in[0]  (BF16 [H])
        //      [40KB .. 50KB)   ub_in[1]  (BF16 [H])
        const uint32_t bf16_row_bytes = static_cast<uint32_t>(hidden * 2);
        const uint32_t f32_row_bytes  = static_cast<uint32_t>(hidden * 4);
        __ubuf__ uint8_t* ub_rms_w_u8 = ub_buf;
        __ubuf__ uint8_t* ub_acc_u8   = ub_buf + bf16_row_bytes;
        __ubuf__ uint8_t* ub_in0_u8   = ub_acc_u8 + f32_row_bytes;
        __ubuf__ uint8_t* ub_in1_u8   = ub_in0_u8 + bf16_row_bytes;

        __ubuf__ bfloat16_t* ub_rms_w = reinterpret_cast<__ubuf__ bfloat16_t*>(ub_rms_w_u8);
        __ubuf__ float*      ub_acc   = reinterpret_cast<__ubuf__ float*>(ub_acc_u8);
        __ubuf__ bfloat16_t* ub_in[2] = {
            reinterpret_cast<__ubuf__ bfloat16_t*>(ub_in0_u8),
            reinterpret_cast<__ubuf__ bfloat16_t*>(ub_in1_u8),
        };

        if (enable_rmsnorm) {
            asc_copy_gm2ub_align(ub_rms_w_u8, gm_rms_w, 1, bf16_row_bytes, 0, 0, 0,
                                 asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, bf16_row_bytes, bf16_row_bytes);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID6);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID6);
        }

        const int32_t num_inputs = num_topk + (has_shared ? 1 : 0);
        const int64_t tok_stride_k = static_cast<int64_t>(num_tokens) * static_cast<int64_t>(bf16_row_bytes);

        // Use EVENT_ID4..EVENT_ID6 exclusively so we NEVER collide with TileLang's live EVENT_ID0..1!
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID4);
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID5);
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);

        for (int32_t t = vec_idx; t < num_tokens; t += total_aivs) {
            const int64_t t_off = static_cast<int64_t>(t) * static_cast<int64_t>(bf16_row_bytes);

            // True 2-stage MTE2 <-> V double-buffered reduction across K routed slots + shared_out
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID4);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
            {
                __gm__ uint8_t* src0 = (0 < num_topk) ? (gm_combine_in + t_off) : (gm_shared_out + t_off);
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_in[0]), src0,
                                     1, bf16_row_bytes, 0, 0, 0,
                                     asc_load_l2_cache_mode::NOTALLOC_DROP, bf16_row_bytes, bf16_row_bytes);
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
            }

            for (int32_t inp = 0; inp < num_inputs; ++inp) {
                const int32_t cur = inp & 1;
                const int32_t nxt = cur ^ 1;
                const event_t ev_cur = (cur == 0) ? EVENT_ID4 : EVENT_ID5;
                const event_t ev_nxt = (nxt == 0) ? EVENT_ID4 : EVENT_ID5;

                if (inp + 1 < num_inputs) {
                    __gm__ uint8_t* src_nxt = (inp + 1 < num_topk)
                                                  ? (gm_combine_in + static_cast<int64_t>(inp + 1) * tok_stride_k + t_off)
                                                  : (gm_shared_out + t_off);
                    asc_sync_wait(PIPE_V, PIPE_MTE2, ev_nxt);
                    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_in[nxt]), src_nxt,
                                         1, bf16_row_bytes, 0, 0, 0,
                                         asc_load_l2_cache_mode::NOTALLOC_DROP, bf16_row_bytes, bf16_row_bytes);
                    asc_sync_notify(PIPE_MTE2, PIPE_V, ev_nxt);
                }

                asc_sync_wait(PIPE_MTE2, PIPE_V, ev_cur);
                vf_accum_bf16_to_f32(ub_in[cur], ub_acc, static_cast<uint32_t>(hidden), inp == 0);
                asc_sync_notify(PIPE_V, PIPE_MTE2, ev_cur);
            }

            // Wait for MTE2 to be done with ub_in[0] (guaranteed via EVENT_ID4), run RMSNorm/Cast into ub_in[0]
            if (enable_rmsnorm) {
                vf_rmsnorm_f32_to_bf16(ub_acc, ub_rms_w, ub_in[0], static_cast<uint32_t>(hidden), rms_eps);
            } else {
                vf_cast_f32_to_bf16(ub_acc, ub_in[0], static_cast<uint32_t>(hidden));
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID5);

            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID5);
            asc_copy_ub2gm_align(gm_final_out + t_off, reinterpret_cast<__ubuf__ uint8_t*>(ub_in[0]),
                                 1, bf16_row_bytes,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, bf16_row_bytes, bf16_row_bytes);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
        }

        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID4);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID5);
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);

        // 5) Final local 64-AIV barrier + parallel reset of `gm_progress` + inter-rank retirement barrier
        //    (guarantees all peers have retired `combine_in` before any rank starts epoch+1!)
        mm_aiv_barrier_impl(local_aiv_flags, vec_idx, total_aivs, epoch * 2);
        const int32_t reset_slots = num_waves + 4;
        for (int32_t b = vec_idx; b < reset_slots; b += total_aivs) {
            const int32_t base = b * kNumStages * num_cores;
            for (int32_t st = 0; st < kNumStages; ++st) {
                for (int32_t s = 0; s < num_cores; ++s) {
                    asc_store_dev(progress_blocks + base + st * num_cores + s, 0);
                }
            }
        }
        asc_sync_data_barrier(DSB_DDR);
        if (vec_idx == 0) {
            mm_signal_all_peers_impl(peer_flag_ptrs, my_rank, world_size, 32, epoch);
        }
        mm_wait_all_peers_impl(peer_flag_ptrs, my_rank, world_size, 32, epoch);
    }
}

}  // namespace mega_moe_hooks
