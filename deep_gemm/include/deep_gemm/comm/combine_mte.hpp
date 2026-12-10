#pragma once

#include <cstdint>
#include <deep_gemm/common.hpp>

namespace deep_gemm::mega_moe::comm {

// Shared with CPU tests: MTE Combine metadata cache sizing, multi-buffer burst, and peer-scatter order.
constexpr uint32_t kCombineMetaCacheMaxBlocks = 64;
constexpr uint32_t kCombineMetaCacheFallbackBlocks = 16;
constexpr uint32_t kCombineMteOverlapMaxTokens = 256;

__aicore__ constexpr uint32_t combine_mte_gcd(uint32_t a, uint32_t b) {
    while (b != 0) {
        const uint32_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// Coprime stride inside a ready M-block burst (inspired by TileXR MoeCombineMemory permStride).
__aicore__ constexpr uint32_t combine_mte_perm_stride(uint32_t count) {
    if (count <= 2)
        return 1;
    for (uint32_t stride = count / 2 + 1; stride < count; ++stride) {
        if (combine_mte_gcd(stride, count) == 1)
            return stride;
    }
    return 1;
}

__aicore__ constexpr uint32_t combine_mte_perm_start(uint32_t rank_idx, uint32_t block_idx, uint32_t count) {
    return count <= 1 ? 0 : (rank_idx + block_idx) % count;
}

// Reserve an aligned UB table for logical-block src_metadata only when enough UB remains for push stages.
__aicore__ constexpr uint32_t combine_mte_meta_cache_blocks(uint32_t avail_ub_bytes, uint32_t row_bytes,
                                                            uint32_t min_push_stages, uint32_t max_owned_rows_per_block) {
    const uint32_t min_push_bytes = min_push_stages * row_bytes;
    const uint32_t max_cache_bytes = aligned(kCombineMetaCacheMaxBlocks * max_owned_rows_per_block * static_cast<uint32_t>(sizeof(uint32_t)),
                                             kDataBlockBytes);
    if (avail_ub_bytes >= min_push_bytes + max_cache_bytes)
        return kCombineMetaCacheMaxBlocks;
    const uint32_t fallback_cache_bytes = aligned(kCombineMetaCacheFallbackBlocks * max_owned_rows_per_block * static_cast<uint32_t>(sizeof(uint32_t)),
                                                  kDataBlockBytes);
    if (avail_ub_bytes >= min_push_bytes + fallback_cache_bytes)
        return kCombineMetaCacheFallbackBlocks;
    return 0;
}

__aicore__ constexpr uint32_t combine_mte_push_stages(uint32_t avail_ub_bytes, uint32_t row_bytes,
                                                      uint32_t meta_cache_bytes, uint32_t max_push_stages) {
    if (avail_ub_bytes <= meta_cache_bytes or row_bytes == 0)
        return 0;
    const uint32_t stages = (avail_ub_bytes - meta_cache_bytes) / row_bytes;
    return stages < max_push_stages ? stages : max_push_stages;
}

__aicore__ constexpr uint32_t combine_mte_burst_rows(uint32_t first_row, uint32_t valid_m,
                                                     uint32_t row_stride, uint32_t max_burst_rows) {
    if (first_row >= valid_m or row_stride == 0 or max_burst_rows == 0)
        return 0;
    const uint32_t owned = (valid_m - first_row + row_stride - 1) / row_stride;
    return owned < max_burst_rows ? owned : max_burst_rows;
}

} // namespace deep_gemm::mega_moe::comm
