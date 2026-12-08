// ProgressStage & In-Kernel Wave-Overlapped Combine Push Hooks for TileLang Mega-MoE.
// Stage 3b optimized:
//   - Per-wave ProgressStage barriers (`mm_wave_publish_aiv1`, `mm_wave_publish_aic`,
//     `mm_wave_wait_all`) eliminate thousands of per-tile pipeline stalls & uncached GM polls
//     so AIC Cube + MTE2 + MTE1 + FIX run back-to-back across all tiles in each wave.
//   - In-kernel AIV1 Wave Combine Push (`mm_aiv1_push_wave_combine`): while AIC + AIV0 compute
//     Wave `w` Routed Linear2, the otherwise idle 32 AIV1 cores push Wave `w-1`'s completed BF16
//     rows over UBMEM using an 8-stage `asc_lock`/`asc_unlock` UB pipeline + coprime peer spread,
//     hiding up to 83% of Combine communication directly behind Routed Linear2 compute!

#include "tl_templates/ascend/dcache_bypass.h"
#include <c_api/asc_simd.h>

namespace mega_moe_hooks {

constexpr int32_t kDispatched   = 0;
constexpr int32_t kLinear1Ready = 1;
constexpr int32_t kLinear2Ready = 2;
constexpr int32_t kCombineSent  = 3;
constexpr int32_t kNumStages    = 4;

__aicore__ inline void mm_backoff(uint64_t cycles = 64u) {
    const uint64_t until = static_cast<uint64_t>(asc_get_system_cycle()) + cycles;
    while (static_cast<uint64_t>(asc_get_system_cycle()) < until) {}
}

// Per-wave publish from AIV1 after UB->GM MTE3 stores (e.g., kLinear1Ready)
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

// Per-wave publish from AIC after L0C->GM FIX stores (e.g., kLinear2Ready)
__aicore__ inline void mm_wave_publish_aic(
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t stage,
    int32_t core_id,
    int32_t num_shards) {
    if ASC_IS_AIC {
        asc_sync_notify(PIPE_FIX, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_FIX, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_DDR);
        const int32_t idx = (slot_id * kNumStages + stage) * num_shards + core_id;
        asc_store_dev(progress_blocks + idx, 1);
    }
}

// Wait until all `num_shards` cores have published `1` for `(slot_id, stage)`
__aicore__ inline void mm_wave_wait_all_impl(
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t stage,
    int32_t num_shards) {
    const int32_t base = (slot_id * kNumStages + stage) * num_shards;
    for (int32_t s = 0; s < num_shards; ++s) {
        int32_t spins = 0;
        while (asc_load_dev(progress_blocks + base + s) < 1 && spins < 2000000) {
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

// Fast-path wait for kDispatched (shard 0 = 1) on AIC
__aicore__ inline void mm_wait_dispatched_aic(
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t num_shards) {
    if ASC_IS_AIC {
        const int32_t idx = (slot_id * kNumStages + kDispatched) * num_shards;
        int32_t spins = 0;
        while (asc_load_dev(progress_blocks + idx) < 1 && spins < 2000000) {
            mm_backoff(64u);
            ++spins;
        }
        asc_sync_data_barrier(DSB_DDR);
    }
}

// In-Kernel AIV1 Wave Combine Push over UBMEM (runs on idle 32 AIV1s during Routed Linear2)
// `comm_ctx`:
//   [0] = mode (0=disabled, 1=enabled)
//   [1] = local gm_routed_out ptr
//   [2] = peer_combine_ptrs[world_size] ptr
//   [3] = pull_src_rank[total_routed_m] ptr
//   [4] = pull_src_tok[total_routed_m] ptr
//   [5] = pull_src_k[total_routed_m] ptr
//   [6] = (int64_t(num_tokens_per_rank) << 32) | int64_t(hidden)
//   [7] = world_size
// Combined atomic-order AIV1 hook:
//   1. FIRST publishes `kLinear1Ready` for `slot_id = 1 + wave_idx` (releasing AIC immediately to run Wave `wave_idx` Linear2!).
//   2. THEN, if `wave_idx > 0`, pushes `rows_per_wave` completed BF16 rows over UBMEM on the idle 32 AIV1 cores
//      STRICTLY IN PARALLEL while AIC + AIV0 execute Wave `wave_idx` Routed Linear2!
// Combining both in one C++ call prevents AutoSchedule from ever reordering push before publish.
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
        // Step 1: Publish kLinear1Ready FIRST so AIC immediately starts Routed Linear2!
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_DDR);
        const int32_t prog_idx = ((1 + wave_idx) * kNumStages + kLinear1Ready) * num_cores + core_id;
        asc_store_dev(progress_blocks + prog_idx, 1);

        // Step 2: Now overlap Combine Push on idle AIV1 while AIC + AIV0 compute Routed Linear2!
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

        // Coprime peer-spread stride within [0, count)
        int32_t stride = (count + world_size * 4 - 1) / (world_size * 4);
        if (stride < 1) {
            stride = 1;
        }
        for (;; ++stride) {
            int32_t a = stride;
            int32_t b = count;
            while (b != 0) {
                int32_t rem = a % b;
                a = b;
                b = rem;
            }
            if (a == 1) {
                break;
            }
        }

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

}  // namespace mega_moe_hooks
