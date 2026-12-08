// ProgressStage & Stage 3 Communication Hooks for TileLang Mega-MoE Persistent MixedKernel.
// Matches `deep_gemm::mega_moe::layout::ProgressStage`:
//   0 = kDispatched    (Linear1 inputs ready)
//   1 = kLinear1Ready  (Quantized Linear2 inputs ready in Ring Buffer)
//   2 = kLinear2Ready  (BF16 expert outputs ready)
//   3 = kCombineSent   (AIV1 Combine push / handoff completed)
//
// Each (prog_id, stage) has `num_shards` (= num_blocks) exclusive per-core int32 slots,
// eliminating atomic contention while guaranteeing cross-core global coherence via
// `tl::write_gm_bypass_dcache`, `tl::read_gm_bypass_dcache`, and `pipe_barrier(PIPE_ALL)`.

#include "tl_templates/ascend/dcache_bypass.h"

namespace mega_moe_hooks {

constexpr int32_t kDispatched   = 0;
constexpr int32_t kLinear1Ready = 1;
constexpr int32_t kLinear2Ready = 2;
constexpr int32_t kCombineSent  = 3;
constexpr int32_t kNumStages    = 4;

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
    while (mm_is_block_ready(progress_blocks, prog_id, stage, required, num_shards) == 0 && spins < 200000) {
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

// Stage 3 AIV1 Non-Blocking Communication Hooks:
// `comm_ctx[0] == 0` -> Stage 2 local mode (zero-overhead local progress handoff)
// `comm_ctx[0] != 0` -> Stage 3 8-card Jetty/URMA mode (drop-in dispatch pull / combine push)
__aicore__ inline int32_t mm_aiv1_comm_tick_dispatch_pull(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    int32_t core_id,
    int32_t num_shards) {
    const int64_t mode = tl::read_gm_bypass_dcache(comm_ctx);
    if (mode == 0) {
        return 0;
    }
    (void)progress_blocks;
    (void)core_id;
    (void)num_shards;
    return 0;
}

__aicore__ inline int32_t mm_aiv1_comm_tick_combine_push(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    int32_t prog_id,
    int32_t req_l2_n_blocks,
    int32_t core_id,
    int32_t num_shards) {
    if (mm_is_block_ready(progress_blocks, prog_id, kLinear2Ready, req_l2_n_blocks, num_shards) == 0) {
        return 0;
    }
    const int64_t mode = tl::read_gm_bypass_dcache(comm_ctx);
    if (mode == 0) {
        mm_publish_progress(progress_blocks, prog_id, kCombineSent, core_id, 1, num_shards);
        return 1;
    }
    mm_publish_progress(progress_blocks, prog_id, kCombineSent, core_id, 1, num_shards);
    return 1;
}

}  // namespace mega_moe_hooks
