#pragma once

#include <cstdint>
#include <deep_gemm/common.hpp>

namespace deep_gemm::mega_moe::comm {

// Shared with CPU tests: V0 URMA Combine UB metadata cache, rank-staggered permutation,
// small-BS disjoint QP 9+3 URMA / MEM role split, and sentinel reduce heuristics.
constexpr uint32_t kCombineMetaCacheMaxBlocks = 64;
constexpr uint32_t kSmallBsHybridMaxTokens = 128;
constexpr uint32_t kSmallBsDisjointUrmaCores = 12;
constexpr uint32_t kSmallBsDisjointMemCores = kNumAICores - kSmallBsDisjointUrmaCores;
constexpr uint32_t kSmallBsCrossMemDenom = 19;  // Prime: coprime to both 12 URMA cores and 20 MEM cores

// Disjoint small-BS core assignment (symmetric across both locality domains):
//   12 URMA cores: domain 0 {0,1,2,3,4,5}, domain 1 {16,17,18,19,22,23}
//   20 MEM cores:  domain 0 {6..15},       domain 1 {20,21,24..31}
// Every URMA slot satisfies (slot % 4 == core_idx % 4), with 3 cores per mod-4 residue:
//   - On EP32/EP64, combine_lane(core, rank, num_ranks) assigns exactly 9 cores to the 6-port plane
//     and 3 cores to the 2-port plane (exact 3:1 hardware bandwidth match) for every rank.
//   - Assigning URMA rows via (row % 12 == slot) preserves (row % 4 == core_idx % 4) per-peer balance.
__aicore__ constexpr int32_t combine_small_bs_urma_slot(uint32_t core_idx) {
    if (core_idx < 6u)
        return static_cast<int32_t>(core_idx);
    if (core_idx == 22u or core_idx == 23u)
        return static_cast<int32_t>(6u + (core_idx - 22u));
    if (core_idx >= 16u and core_idx < 20u)
        return static_cast<int32_t>(8u + (core_idx - 16u));
    return -1;
}

__aicore__ constexpr int32_t combine_small_bs_mem_slot(uint32_t core_idx) {
    if (core_idx >= 6u and core_idx < 16u)
        return static_cast<int32_t>(core_idx - 6u);
    if (core_idx == 20u or core_idx == 21u)
        return static_cast<int32_t>(10u + (core_idx - 20u));
    if (core_idx >= 24u and core_idx < kNumAICores)
        return static_cast<int32_t>(12u + (core_idx - 24u));
    return -1;
}

__aicore__ constexpr bool combine_small_bs_is_urma_core(uint32_t core_idx) {
    return combine_small_bs_urma_slot(core_idx) >= 0;
}

// Deterministic bijective URMA/MEM routing for a single row in a ready M-block.
// Same-node/self rows (not has_urma_peer) always use MEM; cross-node rows offload cross_mem_n19 / 19 to MEM.
__aicore__ constexpr bool combine_small_bs_route_to_mem(
    bool has_urma_peer, uint32_t row_in_block, uint32_t pool_block_idx, uint32_t cross_mem_n19) {
    if (not has_urma_peer)
        return true;
    if (cross_mem_n19 == 0u)
        return false;
    if (cross_mem_n19 >= kSmallBsCrossMemDenom)
        return true;
    return ((row_in_block + pool_block_idx * 7u) % kSmallBsCrossMemDenom) < cross_mem_n19;
}

// Default cross-node MEM offload (out of 19) on EP32/EP64 for 10 KiB BF16 Combine:
//   BS <= 32:  10/19 cross-node (~52.6%) + 12.5% intra-node ~= 58.6% total MEM (TileXR BS32 peak: 60%)
//   BS <= 64:   6/19 cross-node (~31.6%) + 12.5% intra-node ~= 40.1% total MEM (TileXR BS64 peak: 40%)
//   BS <= 128:  0/19 cross-node (  0.0%) + 12.5% intra-node  = 12.5% total MEM (TileXR BS128 peak: 10%)
__aicore__ constexpr uint32_t combine_small_bs_default_cross_mem_n19(uint32_t num_tokens, uint32_t num_ranks) {
    if (num_ranks < 32u)
        return 0u;
    if (num_tokens <= 32u)
        return 10u;
    if (num_tokens <= 64u)
        return 6u;
    return 0u;
}

__aicore__ constexpr uint32_t combine_urma_pull_stages(bool low_latency, uint32_t base_stages, uint32_t wide_stages,
                                                       uint32_t base_end_addr, uint32_t stage_bytes, uint32_t ub_limit) {
    if (not low_latency or wide_stages <= base_stages)
        return base_stages;
    const uint32_t extra_bytes = (wide_stages - base_stages) * stage_bytes;
    return (base_end_addr + extra_bytes <= ub_limit) ? wide_stages : base_stages;
}

__aicore__ constexpr uint32_t combine_urma_gcd(uint32_t a, uint32_t b) {
    while (b != 0) {
        const uint32_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// Coprime stride inside a ready M-block to stagger target ranks across senders.
__aicore__ constexpr uint32_t combine_urma_perm_stride(uint32_t count) {
    if (count <= 2)
        return 1;
    for (uint32_t stride = count / 2 + 1; stride < count; ++stride) {
        if (combine_urma_gcd(stride, count) == 1)
            return stride;
    }
    return 1;
}

__aicore__ constexpr uint32_t combine_urma_perm_start(uint32_t rank_idx, uint32_t block_idx, uint32_t count) {
    return count <= 1 ? 0 : (rank_idx + block_idx) % count;
}

__aicore__ constexpr uint32_t combine_urma_owned_rows(uint32_t first_row, uint32_t valid_m, uint32_t row_stride) {
    if (first_row >= valid_m or row_stride == 0)
        return 0;
    return (valid_m - first_row + row_stride - 1) / row_stride;
}

// Bijective rank-staggered source row index for Dispatch Pull so balanced routing
// does not pull from (or subsequently combine back to) the same peer across all ranks in lockstep.
__aicore__ constexpr uint32_t dispatch_staggered_src_m_idx(uint32_t logical_row, uint32_t rank_idx,
                                                           uint32_t src_m_stride, uint32_t src_count) {
    if (src_count <= 1)
        return 0;
    return static_cast<uint32_t>(
        (static_cast<uint64_t>(logical_row) + rank_idx) * src_m_stride % src_count);
}

__aicore__ constexpr uint32_t combine_urma_meta_cache_blocks(bool pod_union_off, uint32_t wqe_end_addr,
                                                             uint32_t push_ub_end, uint32_t max_owned_rows_per_block) {
    const uint32_t cache_bytes = aligned(
        kCombineMetaCacheMaxBlocks * max_owned_rows_per_block * static_cast<uint32_t>(sizeof(uint32_t)),
        kDataBlockBytes);
    return (pod_union_off and wqe_end_addr + cache_bytes <= push_ub_end) ? kCombineMetaCacheMaxBlocks : 0;
}

// Small batches have <= preload_stages tokens per AIV and rarely have data ready upon entering combine_reduce;
// start with lightweight 32B tail probes instead of speculative full-row HBM/L2 loads.
__aicore__ constexpr bool combine_sentinel_start_speculative(uint32_t num_remaining_tokens, uint32_t preload_stages) {
    return preload_stages > 0 and num_remaining_tokens > preload_stages;
}

__aicore__ constexpr uint32_t combine_sentinel_max_idle_backoff(uint32_t num_remaining_tokens, uint32_t preload_stages) {
    return (preload_stages > 0 and num_remaining_tokens <= preload_stages) ? 64u : 256u;
}

} // namespace deep_gemm::mega_moe::comm
