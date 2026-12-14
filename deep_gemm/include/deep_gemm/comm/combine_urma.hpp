#pragma once

#include <cstdint>
#include <deep_gemm/common.hpp>

namespace deep_gemm::mega_moe::comm {

// Shared with CPU tests: V0 URMA Combine UB metadata cache, rank-staggered permutation,
// and small-BS sentinel reduce heuristics.
constexpr uint32_t kCombineMetaCacheMaxBlocks = 64;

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

__aicore__ constexpr uint32_t combine_urma_pull_stages(bool low_latency, uint32_t base_stages, uint32_t wide_stages,
                                                       uint32_t base_end_addr, uint32_t stage_bytes, uint32_t ub_limit) {
    if (not low_latency or wide_stages <= base_stages)
        return base_stages;
    const uint32_t extra_bytes = (wide_stages - base_stages) * stage_bytes;
    return (base_end_addr + extra_bytes <= ub_limit) ? wide_stages : base_stages;
}

__aicore__ constexpr uint32_t combine_sentinel_max_idle_backoff(uint32_t num_remaining_tokens, uint32_t preload_stages) {
    return (preload_stages > 0 and num_remaining_tokens <= preload_stages) ? 64u : 256u;
}

struct SentinelProbeTarget {
    uint32_t probe_offset;
    uint32_t pending_mask;
};

// Scan packed routed rows in UB backwards by chunk_bytes (e.g. 512B URMA packets) to locate the
// highest-offset chunk still holding sentinel_u64. Prevents repeated full-row loads when a row's
// tail arrives before an earlier out-of-order chunk (mid-row tearing).
template <typename U64Ptr>
__aicore__ inline SentinelProbeTarget combine_sentinel_find_probe_target(
    U64Ptr ub_inputs_u64, uint32_t routed_valid, uint32_t row_bytes, uint32_t chunk_bytes,
    uint32_t data_block_bytes, uint64_t sentinel_u64) {
    const uint32_t tail_offset = row_bytes - data_block_bytes;
    if (routed_valid == 0 or chunk_bytes == 0 or row_bytes % chunk_bytes != 0 or chunk_bytes < data_block_bytes)
        return {tail_offset, routed_valid};
    const uint32_t num_chunks = row_bytes / chunk_bytes;
    const uint32_t row_u64s = row_bytes / static_cast<uint32_t>(sizeof(uint64_t));
    const uint32_t chunk_u64s = chunk_bytes / static_cast<uint32_t>(sizeof(uint64_t));
    for (uint32_t c = num_chunks; c-- > 0;) {
        const uint32_t u64_off = (c + 1) * chunk_u64s - 1;
        uint32_t missing_mask = 0;
        uint32_t row_idx = 0;
        for (uint32_t route = 0, m = routed_valid; m != 0; ++route, m >>= 1u) {
            if ((m & 1u) == 0)
                continue;
            if (ub_inputs_u64[static_cast<uint64_t>(row_idx) * row_u64s + u64_off] == sentinel_u64)
                missing_mask |= 1u << route;
            ++row_idx;
        }
        if (missing_mask != 0)
            return {(c + 1) * chunk_bytes - data_block_bytes, missing_mask};
    }
    return {tail_offset, routed_valid};
}

__aicore__ constexpr bool combine_urma_defer_final_cqe(uint32_t max_tokens, bool low_latency, bool sentinel,
                                                       bool pod_union_off, uint32_t num_ranks,
                                                       uint32_t num_tokens, uint32_t num_routed_m_blocks,
                                                       uint32_t num_ring_blocks) {
    return max_tokens > 0 and low_latency and sentinel and pod_union_off and
        num_ranks > 1 and num_tokens <= max_tokens and num_routed_m_blocks <= num_ring_blocks;
}

} // namespace deep_gemm::mega_moe::comm
