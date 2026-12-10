#include <deep_gemm/comm/combine_mte.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

#include <cassert>
#include <cstdint>
#include <vector>

namespace comm = deep_gemm::mega_moe::comm;
namespace layout = deep_gemm::mega_moe::layout;
using deep_gemm::UBSizeBytes;
using deep_gemm::aligned;
using deep_gemm::kDataBlockBytes;
using deep_gemm::kNumAICores;

static void test_perm_bijection_and_dispersion() {
    for (uint32_t count = 1; count <= 32; ++count) {
        const uint32_t stride = comm::combine_mte_perm_stride(count);
        assert(stride >= 1 && (count == 1 || stride < count));
        assert(comm::combine_mte_gcd(stride, count) == 1);
        for (uint32_t rank = 0; rank < 64; ++rank) {
            for (uint32_t block = 0; block < 8; ++block) {
                std::vector<uint32_t> seen(count, 0);
                uint32_t idx = comm::combine_mte_perm_start(rank, block, count);
                for (uint32_t step = 0; step < count; ++step) {
                    assert(idx < count);
                    ++seen[idx];
                    idx += stride;
                    if (idx >= count)
                        idx -= count;
                }
                for (uint32_t c : seen)
                    assert(c == 1);
            }
        }
    }
    // Consecutive ranks start at distinct positions within a multi-row block.
    assert(comm::combine_mte_perm_start(0, 0, 8) != comm::combine_mte_perm_start(1, 0, 8));
    assert(comm::combine_mte_perm_start(0, 0, 4) != comm::combine_mte_perm_start(1, 0, 4));
}

static void test_ub_sizing_and_overlap_budget() {
    constexpr uint32_t kMaxOwned = layout::BLOCK_M / kNumAICores;
    static_assert(kMaxOwned == 8);
    // EP64 H=5120 BF16 AIV1 layout before ub_push_token:
    // accum(128 KiB) + weights(512 B) + output_sf(1024 B) + pull_token(15 KiB) +
    // pull_sf(480 B) + offsets(512 B) + progress_delta(32 B) = 148,992 B.
    constexpr uint32_t kRowBytes5120 = 5120 * 2;
    constexpr uint32_t kProgressDeltaAddr = 148960;
    constexpr uint32_t kPushBaseAddr = 148992;
    constexpr uint32_t kAvail5120 = UBSizeBytes - kPushBaseAddr;
    constexpr uint32_t kBlocks5120 = comm::combine_mte_meta_cache_blocks(kAvail5120, kRowBytes5120, 3, kMaxOwned);
    static_assert(kBlocks5120 == 64);
    constexpr uint32_t kCacheBytes5120 = aligned(kBlocks5120 * kMaxOwned * static_cast<uint32_t>(sizeof(uint32_t)), kDataBlockBytes);
    static_assert(kCacheBytes5120 == 2048);
    constexpr uint32_t kPushStages5120 = comm::combine_mte_push_stages(kAvail5120, kRowBytes5120, kCacheBytes5120, 32);
    static_assert(kPushStages5120 == 10);
    static_assert(kPushBaseAddr + kPushStages5120 * kRowBytes5120 + kCacheBytes5120 <= UBSizeBytes);

    // Sentinel low-UB overlap fits 2 full 70 KiB stages strictly below ub_progress_delta (148,960 B).
    constexpr uint32_t kSentinelBase = 512 + 16 * (32 + 6 * 32);
    static_assert(kSentinelBase == 4096);
    constexpr uint32_t kReduceStageBytes = (6 + 1) * kRowBytes5120;
    static_assert(kSentinelBase + 2 * kReduceStageBytes <= kProgressDeltaAddr);

    // Tight UB fallback: when remaining UB barely fits 3 push stages, metadata cache gracefully drops to 0.
    constexpr uint32_t kRowBytes8192 = 8192 * 2;
    constexpr uint32_t kTightAvail = 3 * kRowBytes8192 + 128;
    static_assert(comm::combine_mte_meta_cache_blocks(kTightAvail, kRowBytes8192, 3, kMaxOwned) == 0);
    static_assert(comm::combine_mte_push_stages(kTightAvail, kRowBytes8192, 0, 32) == 3);
}

static void test_burst_row_coverage() {
    for (uint32_t valid_m : {0u, 1u, 17u, 32u, 64u, 97u, 128u, 255u, 256u}) {
        for (uint32_t max_burst : {3u, 8u, 10u}) {
            for (uint32_t core = 0; core < kNumAICores; ++core) {
                std::vector<uint32_t> visited(valid_m, 0);
                uint32_t row = core;
                while (row < valid_m) {
                    const uint32_t burst = comm::combine_mte_burst_rows(row, valid_m, kNumAICores, max_burst);
                    assert(burst >= 1 && burst <= max_burst);
                    const uint32_t stride = comm::combine_mte_perm_stride(burst);
                    uint32_t perm = comm::combine_mte_perm_start(core, valid_m, burst);
                    for (uint32_t k = 0; k < burst; ++k) {
                        const uint32_t m = row + perm * kNumAICores;
                        assert(m < valid_m && m % kNumAICores == core);
                        ++visited[m];
                        perm += stride;
                        if (perm >= burst)
                            perm -= burst;
                    }
                    row += burst * kNumAICores;
                }
                for (uint32_t m = 0; m < valid_m; ++m)
                    assert(visited[m] == (m % kNumAICores == core ? 1u : 0u));
            }
        }
    }
}

int main() {
    test_perm_bijection_and_dispersion();
    test_ub_sizing_and_overlap_budget();
    test_burst_row_coverage();
}
