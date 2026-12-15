#include <deep_gemm/dispatch_baseline.hpp>
#include <array>
#include <cassert>
#include <vector>

using namespace deep_gemm::mega_moe::baseline;

int main() {
    for (uint32_t dst = 0; dst < ranks; ++dst) {
        // Build the reference from the complete top-k stream instead of inverting it.
        std::array<std::vector<uint32_t>, per_peer> reference;
        for (uint32_t t = 0; t < tokens; ++t)
            for (uint32_t k = t * topk; k < (t + 1) * topk; ++k)
                if (k % ranks == dst)
                    reference[(k / ranks) % per_peer].push_back(t);
        std::array<bool, rows> seen{};
        std::array<uint32_t, blocks * 32> remote{};
        for (uint32_t row = 0; row < rows; ++row) {
            const auto r = route(row);
            assert(r.src < ranks && r.expert < per_peer && r.slot < chunk);
            assert(token_index(dst, r.expert, r.slot) == reference[r.expert].at(r.slot));
            const uint32_t index = (r.src * per_peer + r.expert) * chunk + r.slot;
            assert(!seen[index]);
            seen[index] = true;
            assert(inbox_base + (index + 1) * encoded <= output_base);
            remote[row / 256 * 32 + row % 32] += r.src / local != dst / local;
        }
        uint32_t total = 0;
        for (auto n : remote) {
            assert(n > 0 && n <= 8);
            total += n;
        }
        assert(total == 5376);
    }
}
