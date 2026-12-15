#include <deep_gemm/layout/mega_moe.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <random>
#include <vector>

namespace l = deep_gemm::mega_moe::layout;
using Counts = std::array<uint32_t, 6>;
constexpr uint32_t stride = l::dispatch_token_bytes(5120), raw = 5280, packet = 16 * stride;
static_assert(stride == 5632);

// Model the sender's two passes and independently decode each receiver slot.
// All addresses are relative to the source's compact inbox segment.
void check(const Counts& counts, bool so) {
    uint32_t prefix = 0, warm_total = 0;
    for (auto total : counts) {
        const uint32_t warm = l::dispatch_prefix_rows(prefix, total);
        warm_total += warm;
        std::vector<uint32_t> visits(total), offsets(total);
        for (uint32_t i = 0; i < warm; ++i) {
            offsets[i] = i * stride;
            ++visits[i];
        }
        for (uint32_t first = warm; first < total; first = (first / 16 + 1) * 16) {
            const auto rows = l::dispatch_packet_rows(first, total);
            assert(rows > 0 && first + rows <= total);
            const uint32_t width = so ? raw : stride;
            const uint32_t start = (first % 16) * stride;
            assert(start + rows * width <= packet - (so ? 8 : 0));
            for (uint32_t i = 0; i < rows; ++i) {
                offsets[first+i] = start + i * width;
                ++visits[first+i];
            }
        }
        for (uint32_t i = 0; i < total; ++i) {
            assert(visits[i] == 1);
            const bool mte = l::dispatch_warm_slot(prefix, i);
            assert(mte == (i < warm));
            const uint32_t offset = so && !mte ?
                l::dispatch_bulk_offset(prefix + i / 16, i % 16, stride, raw) : (i % 16) * stride;
            assert(offsets[i] == offset);
        }
        prefix += l::dispatch_chunk_count(total);
    }
    auto first = std::find_if(counts.begin(), counts.end(), [](uint32_t n) { return n > 0; });
    assert(warm_total == (first == counts.end() ? 0u : std::min(8u, *first)));
}

int main() {
    for (uint32_t row = 0; row < 1024; ++row) {
        const auto source = l::dispatch_stripe_source(row, 1024, 64);
        assert(l::dispatch_warm_slot(0, source % 16) == (row < 512));
        assert(source % 16 / 4 == row / 256);
    }
    std::mt19937 rng(20261215);
    for (bool so : {false, true}) {
        check({}, so);
        check({16,16,16,16,16,16}, so);
        for (uint32_t n : {0u,1u,7u,8u,9u,15u,16u,17u,31u,32u,33u,1023u,1024u,4096u})
            check({0,0,n,0,17,33}, so);
        for (int t = 0; t < 5000; ++t) {
            Counts counts;
            for (auto& n : counts) n = rng() % 81;
            check(counts, so);
        }
    }
}
