#include <deep_gemm/comm/combine_qp_layout.hpp>
#include <deep_gemm/comm/combine_urma.hpp>

#include <array>
#include <cassert>
#include <cstdint>
#include <numeric>
#include <tuple>
#include <vector>

using namespace deep_gemm;
using namespace deep_gemm::mega_moe::comm;
using namespace deep_gemm::urma;

static void test_perm_bijection_and_stagger() {
    for (uint32_t count = 1; count <= 16; ++count) {
        const uint32_t stride = combine_urma_perm_stride(count);
        assert(stride >= 1 && (count == 1 || stride < count));
        assert(combine_urma_gcd(stride, count) == 1);
        for (uint32_t rank = 0; rank < 64; ++rank) {
            for (uint32_t block = 0; block < 16; ++block) {
                std::vector<uint32_t> seen(count, 0);
                uint32_t idx = combine_urma_perm_start(rank, block, count);
                for (uint32_t step = 0; step < count; ++step) {
                    assert(idx < count);
                    ++seen[idx];
                    idx += stride;
                    if (idx >= count)
                        idx -= count;
                }
                for (uint32_t v : seen)
                    assert(v == 1);
            }
        }
        if (count > 1) {
            // Consecutive ranks must start at distinct indices for the same block.
            assert(combine_urma_perm_start(0, 0, count) != combine_urma_perm_start(1, 0, count));
        }
    }
}

static void test_owned_rows_and_local_remote_partition() {
    for (uint32_t valid_m = 0; valid_m <= 256; ++valid_m) {
        std::vector<uint32_t> visited(valid_m, 0);
        for (uint32_t core = 0; core < kNumAICores; ++core) {
            const uint32_t owned = combine_urma_owned_rows(core, valid_m, kNumAICores);
            assert(owned <= 256 / kNumAICores);
            if (owned == 0)
                continue;
            const uint32_t stride = combine_urma_perm_stride(owned);
            uint32_t perm_idx = combine_urma_perm_start(core % 64, valid_m % 7, owned);
            uint32_t local_mask = 0;
            for (uint32_t k = 0; k < owned; ++k) {
                const uint32_t row_ord = perm_idx;
                perm_idx += stride;
                if (perm_idx >= owned)
                    perm_idx -= owned;
                const uint32_t row = core + row_ord * kNumAICores;
                assert(row < valid_m);
                // Simulate some rows being self-rank (local_mask) and others remote URMA.
                if ((row % 13) == 0) {
                    local_mask |= 1u << row_ord;
                } else {
                    ++visited[row];
                }
            }
            for (uint32_t m = local_mask; m != 0; m &= m - 1u) {
                const uint32_t row_ord = static_cast<uint32_t>(__builtin_ctz(m));
                const uint32_t row = core + row_ord * kNumAICores;
                assert(row < valid_m);
                ++visited[row];
            }
        }
        for (uint32_t row = 0; row < valid_m; ++row)
            assert(visited[row] == 1);
    }
}

static void test_dispatch_stagger_bijection_and_step() {
    for (const uint32_t src_count : {1u, 2u, 7u, 32u, 64u, 128u, 256u, 300u, 512u}) {
        uint32_t stride = (src_count + 63) / 64;
        if (stride == 0)
            stride = 1;
        while (std::gcd(stride, src_count) != 1)
            ++stride;
        const uint32_t step = static_cast<uint32_t>((static_cast<uint64_t>(kNumAICores) * stride) % src_count);
        for (uint32_t rank = 0; rank < 64; ++rank) {
            std::vector<uint32_t> seen(src_count, 0);
            for (uint32_t r = 0; r < src_count; ++r) {
                const uint32_t idx = dispatch_staggered_src_m_idx(r, rank, stride, src_count);
                assert(idx < src_count);
                ++seen[idx];
                // Consecutive rows owned by the same core must advance by src_m_step.
                if (r + kNumAICores < src_count) {
                    const uint32_t next_direct = dispatch_staggered_src_m_idx(r + kNumAICores, rank, stride, src_count);
                    const uint32_t next_step = (idx + step < src_count) ? (idx + step) : (idx + step - src_count);
                    assert(next_direct == next_step);
                }
            }
            for (uint32_t v : seen)
                assert(v == 1);
        }
        // On BS32/64/128 balanced (src_count >= 32), ranks 0..31 start on distinct source indices.
        if (src_count >= 32) {
            std::vector<uint32_t> starts(src_count, 0);
            for (uint32_t rank = 0; rank < 32; ++rank)
                ++starts[dispatch_staggered_src_m_idx(0, rank, stride, src_count)];
            uint32_t unique = 0;
            for (uint32_t c : starts)
                unique += (c > 0);
            assert(unique == 32);
        }
    }
}

static void test_dispatch_stagger_preserves_urma_lane_balance() {
    for (const auto [world, tokens] : std::array<std::pair<uint32_t, uint32_t>, 2>{{{32u, 1024u}, {64u, 256u}}}) {
        const uint32_t source_rows = tokens * 6 / 384;
        const uint32_t expert_rows = source_rows * world;
        uint32_t stride = (expert_rows + world - 1) / world;
        while (std::gcd(stride, expert_rows) != 1)
            ++stride;
        for (uint32_t rank = 0; rank < world; ++rank) {
            std::array<std::array<uint32_t, 2>, 64> sent{};
            for (uint32_t begin = 0; begin < expert_rows; begin += 256) {
                for (uint32_t core = 0; core < kNumAICores; ++core) {
                    for (uint32_t row = core; row < 256; row += kNumAICores) {
                        const uint32_t idx = dispatch_staggered_src_m_idx(begin + row, rank, stride, expert_rows);
                        const uint32_t peer = idx / source_rows;
                        if (peer / 8 != rank / 8)
                            ++sent[peer][combine_lane(core, rank, world)];
                    }
                }
            }
            for (uint32_t peer = 0; peer < world; ++peer) {
                if (peer / 8 == rank / 8) {
                    assert(sent[peer][0] == 0 && sent[peer][1] == 0);
                } else {
                    assert(sent[peer][1] == source_rows / 4);
                    assert(sent[peer][0] == source_rows * 3 / 4);
                }
            }
        }
    }
}

static void test_ub_meta_cache_and_reduce_heuristics() {
    // H=5120, EP64 V0: wqe_end_addr ~= 187 KiB, UBSizeBytes = 256 KiB -> 64 blocks fit cleanly.
    assert(combine_urma_meta_cache_blocks(true, 187072u, UBSizeBytes, 8u) == kCombineMetaCacheMaxBlocks);
    // Non-V0 (PodUnion V2/V3/V4/V5): disabled.
    assert(combine_urma_meta_cache_blocks(false, 187072u, UBSizeBytes, 8u) == 0u);
    // Tight UB budget: disabled safely without overflow.
    assert(combine_urma_meta_cache_blocks(true, UBSizeBytes - 1024u, UBSizeBytes, 8u) == 0u);

    // Small BS (BS32/64/128 -> 0..2 tokens per AIV with 3 preload stages): non-speculative + 64-cycle max backoff.
    for (uint32_t rem : {0u, 1u, 2u, 3u}) {
        assert(!combine_sentinel_start_speculative(rem, 3u));
        assert(combine_sentinel_max_idle_backoff(rem, 3u) == 64u);
    }
    // Larger BS (BS256/512/1024 -> 4..16 tokens per AIV): streaming-first + 256-cycle max backoff.
    for (uint32_t rem : {4u, 8u, 16u}) {
        assert(combine_sentinel_start_speculative(rem, 3u));
        assert(combine_sentinel_max_idle_backoff(rem, 3u) == 256u);
    }
    // Zero preload stages fallback (large hidden / chunked reduce).
    assert(!combine_sentinel_start_speculative(8u, 0u));
    assert(combine_sentinel_max_idle_backoff(1u, 0u) == 256u);
}

static void test_small_bs_disjoint_core_split_and_lane_balance() {
    std::array<uint32_t, kSmallBsDisjointUrmaCores> urma_seen{};
    std::array<uint32_t, kSmallBsDisjointMemCores> mem_seen{};
    std::array<uint32_t, 2> urma_by_domain{};
    std::array<uint32_t, 2> mem_by_domain{};
    for (uint32_t core = 0; core < kNumAICores; ++core) {
        const int32_t u = combine_small_bs_urma_slot(core);
        const int32_t m = combine_small_bs_mem_slot(core);
        assert((u >= 0) != (m >= 0));
        assert(combine_small_bs_is_urma_core(core) == (u >= 0));
        const uint32_t domain = core / kNumAICoresPerDomain;
        if (u >= 0) {
            assert(static_cast<uint32_t>(u) < kSmallBsDisjointUrmaCores);
            // Slot mod 4 must match core mod 4 so (row % 12 == slot) preserves (row % 4 == core % 4).
            assert((static_cast<uint32_t>(u) % 4u) == (core % 4u));
            ++urma_seen[static_cast<uint32_t>(u)];
            ++urma_by_domain[domain];
        } else {
            assert(static_cast<uint32_t>(m) < kSmallBsDisjointMemCores);
            ++mem_seen[static_cast<uint32_t>(m)];
            ++mem_by_domain[domain];
        }
    }
    for (uint32_t v : urma_seen)
        assert(v == 1);
    for (uint32_t v : mem_seen)
        assert(v == 1);
    assert(urma_by_domain[0] == 6 && urma_by_domain[1] == 6);
    assert(mem_by_domain[0] == 10 && mem_by_domain[1] == 10);

    // Every rank on EP32/EP64 must get exact QP 9+3 (9 cores on 6-port lane 0, 3 cores on 2-port lane 1).
    for (const uint32_t world : {32u, 64u}) {
        for (uint32_t rank = 0; rank < world; ++rank) {
            uint32_t lane0 = 0, lane1 = 0;
            for (uint32_t core = 0; core < kNumAICores; ++core) {
                if (!combine_small_bs_is_urma_core(core))
                    continue;
                if (combine_lane(core, rank, world) == 0)
                    ++lane0;
                else
                    ++lane1;
            }
            assert(lane0 == 9 && lane1 == 3);
        }
    }
}

static void test_small_bs_hybrid_row_bijection_and_ratios() {
    // Exhaustive bijection across valid_m, block index, and every cross_mem_n19 in [0..19].
    for (const uint32_t cross_n19 : {0u, 1u, 6u, 10u, 15u, 19u}) {
        for (uint32_t blk = 0; blk < 6; ++blk) {
            for (const uint32_t valid_m : {0u, 1u, 11u, 12u, 19u, 20u, 32u, 64u, 128u, 193u, 256u}) {
                std::vector<uint32_t> sent_urma(valid_m, 0);
                std::vector<uint32_t> sent_mem(valid_m, 0);
                for (uint32_t core = 0; core < kNumAICores; ++core) {
                    if (combine_small_bs_is_urma_core(core)) {
                        const uint32_t slot = static_cast<uint32_t>(combine_small_bs_urma_slot(core));
                        const uint32_t owned = combine_urma_owned_rows(slot, valid_m, kSmallBsDisjointUrmaCores);
                        if (owned == 0)
                            continue;
                        const uint32_t stride = combine_urma_perm_stride(owned);
                        uint32_t perm_idx = combine_urma_perm_start(core % 64, blk, owned);
                        for (uint32_t k = 0; k < owned; ++k) {
                            const uint32_t row = slot + perm_idx * kSmallBsDisjointUrmaCores;
                            perm_idx += stride;
                            if (perm_idx >= owned)
                                perm_idx -= owned;
                            assert(row < valid_m);
                            const uint32_t dst_rank = (row * 5u + blk * 11u) % 64u;
                            const bool has_peer = (dst_rank / 8u) != 0u;  // rank 0's host is ranks 0..7
                            if (!combine_small_bs_route_to_mem(has_peer, row, blk, cross_n19))
                                ++sent_urma[row];
                        }
                    } else {
                        const uint32_t slot = static_cast<uint32_t>(combine_small_bs_mem_slot(core));
                        const uint32_t owned = combine_urma_owned_rows(slot, valid_m, kSmallBsDisjointMemCores);
                        if (owned == 0)
                            continue;
                        const uint32_t stride = combine_urma_perm_stride(owned);
                        uint32_t perm_idx = combine_urma_perm_start(core % 64, blk, owned);
                        for (uint32_t k = 0; k < owned; ++k) {
                            const uint32_t row = slot + perm_idx * kSmallBsDisjointMemCores;
                            perm_idx += stride;
                            if (perm_idx >= owned)
                                perm_idx -= owned;
                            assert(row < valid_m);
                            const uint32_t dst_rank = (row * 5u + blk * 11u) % 64u;
                            const bool has_peer = (dst_rank / 8u) != 0u;
                            if (combine_small_bs_route_to_mem(has_peer, row, blk, cross_n19))
                                ++sent_mem[row];
                        }
                    }
                }
                for (uint32_t row = 0; row < valid_m; ++row) {
                    const uint32_t dst_rank = (row * 5u + blk * 11u) % 64u;
                    const bool has_peer = (dst_rank / 8u) != 0u;
                    assert(sent_urma[row] + sent_mem[row] == 1u);
                    if (!has_peer)
                        assert(sent_mem[row] == 1u && sent_urma[row] == 0u);
                    if (cross_n19 == 0u && has_peer)
                        assert(sent_urma[row] == 1u && sent_mem[row] == 0u);
                    if (cross_n19 == kSmallBsCrossMemDenom)
                        assert(sent_mem[row] == 1u && sent_urma[row] == 0u);
                }
            }
        }
    }

    // Verify default EP64 total MEM fractions (~59% at BS32, ~40% at BS64, 12.5% at BS128).
    assert(combine_small_bs_default_cross_mem_n19(32u, 64u) == 10u);
    assert(combine_small_bs_default_cross_mem_n19(64u, 64u) == 6u);
    assert(combine_small_bs_default_cross_mem_n19(128u, 64u) == 0u);
    assert(combine_small_bs_default_cross_mem_n19(32u, 16u) == 0u);

    for (const auto& [bs, lo_pct, hi_pct] : std::array<std::tuple<uint32_t, double, double>, 3>{{
             {32u, 0.55, 0.63},
             {64u, 0.37, 0.44},
             {128u, 0.12, 0.13},
         }}) {
        const uint32_t cross_n19 = combine_small_bs_default_cross_mem_n19(bs, 64u);
        uint32_t total = 0, mem = 0;
        for (uint32_t blk = 0; blk < 6; ++blk) {
            for (uint32_t row = 0; row < bs; ++row) {
                const uint32_t dst_rank = (row + blk * 17u) % 64u;
                const bool has_peer = (dst_rank / 8u) != 0u;
                ++total;
                if (combine_small_bs_route_to_mem(has_peer, row, blk, cross_n19))
                    ++mem;
            }
        }
        const double frac = static_cast<double>(mem) / static_cast<double>(total);
        assert(frac >= lo_pct && frac <= hi_pct);
    }
}

static void test_small_bs_disjoint_preserves_peer_lane_balance() {
    // Under BS128 (cross_n19 = 0), every cross-host peer still receives exact 3:1 traffic across 6-port / 2-port planes.
    constexpr uint32_t world = 64u;
    constexpr uint32_t source_rows = 2u;  // 128 * 6 / 384 = 2 rows per peer per local expert
    constexpr uint32_t expert_rows = source_rows * world;
    uint32_t stride = (expert_rows + world - 1) / world;
    while (std::gcd(stride, expert_rows) != 1)
        ++stride;
    for (uint32_t rank = 0; rank < world; ++rank) {
        std::array<uint32_t, 2> total_by_lane{};
        for (uint32_t core = 0; core < kNumAICores; ++core) {
            if (!combine_small_bs_is_urma_core(core))
                continue;
            const uint32_t slot = static_cast<uint32_t>(combine_small_bs_urma_slot(core));
            const uint32_t lane = combine_lane(core, rank, world);
            for (uint32_t row = slot; row < expert_rows; row += kSmallBsDisjointUrmaCores) {
                const uint32_t idx = dispatch_staggered_src_m_idx(row, rank, stride, expert_rows);
                const uint32_t peer = idx / source_rows;
                if (peer / 8u != rank / 8u)
                    ++total_by_lane[lane];
            }
        }
        // 56 cross-host peers * 2 rows = 112 rows -> 84 on lane 0 (3/4), 28 on lane 1 (1/4).
        assert(total_by_lane[0] == 84u && total_by_lane[1] == 28u);
    }
}

static void test_pull_stages_budget() {
    // H=5120, EP64 URMA: base_end ~= 189 KiB, stage = 5280 B -> 4 pull stages fits cleanly in 256 KiB.
    assert(combine_urma_pull_stages(true, 3u, 4u, 190000u, 5280u, UBSizeBytes) == 4u);
    // Streaming (!kLowLatency) keeps 3 pull stages to preserve early-reduce UB.
    assert(combine_urma_pull_stages(false, 3u, 4u, 190000u, 5280u, UBSizeBytes) == 3u);
    // Tight UB falls back to 3 pull stages.
    assert(combine_urma_pull_stages(true, 3u, 4u, UBSizeBytes - 1024u, 5280u, UBSizeBytes) == 3u);
}

int main() {
    test_perm_bijection_and_stagger();
    test_owned_rows_and_local_remote_partition();
    test_dispatch_stagger_bijection_and_step();
    test_dispatch_stagger_preserves_urma_lane_balance();
    test_ub_meta_cache_and_reduce_heuristics();
    test_small_bs_disjoint_core_split_and_lane_balance();
    test_small_bs_hybrid_row_bijection_and_ratios();
    test_small_bs_disjoint_preserves_peer_lane_balance();
    test_pull_stages_budget();
    return 0;
}
