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

// BS<=32 owns at most 1 row/core/block; avoid per-block synchronous MTE3 flush doorbells
// and let idle GMM2 waits or final submit coalesce them. Larger batches overlap blocks 0..N-2.
__aicore__ constexpr bool combine_urma_allow_early_submit(uint32_t num_tokens) {
    return num_tokens > 32u;
}

// Cross-wave prefix slice size (per-domain Linear2 N-blocks) for URMA Combine.
// For H=5120 (local_n=10, 16 cores/domain), Wave 3 completes 8/10 N-blocks of Block 4 (4 KiB/domain = 80%).
__aicore__ constexpr uint32_t combine_slice_prefix_local_n(uint32_t local_n) {
    return local_n >= 4u ? (local_n - 2u) : 0u;
}

// True iff a block's prefix N-blocks finish in an earlier AIC wave than its tail N-blocks.
__aicore__ constexpr bool combine_slice_block_is_cross_wave(uint32_t pool_block_idx, uint32_t local_n,
                                                            uint32_t prefix_local_n, uint32_t cores_per_domain) {
    if (prefix_local_n == 0u or prefix_local_n >= local_n or cores_per_domain == 0u)
        return false;
    const uint32_t block_base = pool_block_idx * local_n;
    return (block_base + prefix_local_n - 1u) / cores_per_domain < (block_base + local_n - 1u) / cores_per_domain;
}

__aicore__ constexpr bool combine_urma_slice_enabled(uint32_t max_tokens, bool low_latency, bool sentinel,
                                                     bool native_a4, bool pod_union_off, uint32_t num_ranks,
                                                     uint32_t local_n, uint32_t num_tokens) {
    return max_tokens > 0u and low_latency and sentinel and not native_a4 and pod_union_off and
        num_ranks > 1u and combine_slice_prefix_local_n(local_n) > 0u and num_tokens <= max_tokens;
}

} // namespace deep_gemm::mega_moe::comm
