#include <deep_gemm/comm/urma.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <set>
#include <vector>

namespace layout = deep_gemm::mega_moe::layout;
namespace urma = deep_gemm::urma;
using deep_gemm::asc_load_l2_cache_mode;
using deep_gemm::copy_gm_to_ub;
using deep_gemm::kNumAICores;
using deep_gemm::ub_ptr;

static inline uint32_t asc_ffs(uint64_t x) {
    return static_cast<uint32_t>(__builtin_ctzll(x));
}

// Mirror device-side is_combine_row_ready / pack / load helpers against layout::Workspace
template <uint32_t kNumFlagChunks>
static bool check_combine_row_ready(const uint8_t* route_row, uint64_t& ready_mask, uint64_t expected_flag) {
    static_assert(kNumFlagChunks > 0 and kNumFlagChunks <= 64);
    constexpr uint64_t kAllChunksMask = kNumFlagChunks == 64 ? ~uint64_t{0} : ((uint64_t{1} << kNumFlagChunks) - 1ull);
    constexpr uint64_t kTailBit = uint64_t{1} << (kNumFlagChunks - 1);
    constexpr uint32_t kTailFlagOffset = (kNumFlagChunks - 1) * layout::kCombineFlagChunkBytes + layout::kCombineFlagPayloadBytes;
    if ((ready_mask & kTailBit) == 0) {
        auto tail_flag = reinterpret_cast<const uint64_t*>(route_row + kTailFlagOffset);
        if (asc_load_dev(tail_flag + 3) != expected_flag or asc_load_dev(tail_flag) != expected_flag)
            return false;
        ready_mask |= kTailBit;
    }
    uint64_t missing = kAllChunksMask & ~ready_mask;
    while (missing != 0) {
        const uint32_t chunk_idx = asc_ffs(missing);
        auto flag_ptr = reinterpret_cast<const uint64_t*>(route_row + (chunk_idx << 9) + layout::kCombineFlagPayloadBytes);
        if (asc_load_dev(flag_ptr + 3) != expected_flag or asc_load_dev(flag_ptr) != expected_flag)
            return false;
        const uint64_t bit = uint64_t{1} << chunk_idx;
        ready_mask |= bit;
        missing &= ~bit;
    }
    return true;
}

template <const auto& kWorkspace>
static void pack_row_to_ub(uint8_t* dst_ub, const uint16_t* src_gm) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kFullChunks = kConfig.get_num_full_combine_chunks();
    constexpr uint32_t kFullBytes = layout::kCombineFlagPayloadBytes;
    constexpr uint32_t kChunkBytes = layout::kCombineFlagChunkBytes;
    constexpr uint32_t kTailBytes = kConfig.get_combine_tail_payload_bytes();
    auto* src_bytes = const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(src_gm));
    if constexpr (kFullChunks > 0) {
        copy_gm_to_ub(ub_ptr<uint8_t>(kFullChunks, kFullBytes, reinterpret_cast<uintptr_t>(dst_ub)),
                      src_bytes, kFullChunks, kFullBytes, kFullBytes, kChunkBytes);
    }
    if constexpr (kTailBytes > 0) {
        copy_gm_to_ub(ub_ptr<uint8_t>(1, kTailBytes, reinterpret_cast<uintptr_t>(dst_ub + (kFullChunks << 9))),
                      src_bytes + kFullChunks * kFullBytes, 1, kTailBytes, kTailBytes, kTailBytes);
    }
}

template <const auto& kWorkspace>
static void unpack_routed_slice(uint16_t* dst_ub, uint8_t* route_row_gm,
                                uint32_t start_chunk_idx, uint32_t num_channels, uint32_t num_chunk_full_chunks) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kFullBytes = layout::kCombineFlagPayloadBytes;
    constexpr uint32_t kChunkBytes = layout::kCombineFlagChunkBytes;
    constexpr uint32_t kTailBytes = kConfig.get_combine_tail_payload_bytes();
    auto* src_ptr = route_row_gm + (start_chunk_idx << 9);
    auto* dst_bytes = reinterpret_cast<uint8_t*>(dst_ub);
    if (num_channels == kConfig.hidden) {
        constexpr uint32_t kFullChunks = kConfig.get_num_full_combine_chunks();
        if constexpr (kFullChunks > 0) {
            copy_gm_to_ub(ub_ptr<uint8_t>(kFullChunks, kFullBytes, reinterpret_cast<uintptr_t>(dst_bytes)),
                          src_ptr, kFullChunks, kFullBytes, kChunkBytes, kFullBytes);
        }
        if constexpr (kTailBytes > 0) {
            copy_gm_to_ub(ub_ptr<uint8_t>(1, kTailBytes, reinterpret_cast<uintptr_t>(dst_bytes + kFullChunks * kFullBytes)),
                          src_ptr + (kFullChunks << 9), 1, kTailBytes, kTailBytes, kTailBytes);
        }
    } else {
        const bool is_end_slice = start_chunk_idx * layout::kCombineFlagPayloadElems + num_channels == kConfig.hidden;
        const uint32_t full_chunks = is_end_slice
            ? (kConfig.get_num_full_combine_chunks() - start_chunk_idx)
            : num_chunk_full_chunks;
        if (full_chunks > 0) {
            copy_gm_to_ub(ub_ptr<uint8_t>(full_chunks, kFullBytes, reinterpret_cast<uintptr_t>(dst_bytes)),
                          src_ptr, full_chunks, kFullBytes, kChunkBytes, kFullBytes);
        }
        if constexpr (kTailBytes > 0) {
            if (is_end_slice) {
                copy_gm_to_ub(ub_ptr<uint8_t>(1, kTailBytes, reinterpret_cast<uintptr_t>(dst_bytes + full_chunks * kFullBytes)),
                              src_ptr + (full_chunks << 9), 1, kTailBytes, kTailBytes, kTailBytes);
            }
        }
    }
}

static void test_flag_and_workspace_layout() {
    std::set<uint64_t> seen_flags;
    for (uint64_t epoch = 1; epoch <= 4096; ++epoch) {
        const uint64_t flag = layout::make_combine_flag(epoch);
        assert(flag != 0);
        assert(flag == layout::make_combine_flag(epoch));
        assert(flag != layout::make_combine_flag(epoch + 2));
        seen_flags.insert(flag);
    }
    assert(seen_flags.size() == 4096);

    // H = 5120 -> 21 * 480B + 160B = 22 chunks = 11264B
    constexpr layout::Workspace ws_ep64_shared{{64, 384, 1, 128, 8, 5120, 2048}};
    static_assert(ws_ep64_shared.config.get_num_full_combine_chunks() == 21);
    static_assert(ws_ep64_shared.config.get_combine_tail_payload_bytes() == 160);
    static_assert(ws_ep64_shared.config.get_num_combine_chunks() == 22);
    static_assert(ws_ep64_shared.config.get_combine_row_bytes() == 22 * 512);
    static_assert(ws_ep64_shared.combine_input.offset % 512 == 0);
    static_assert(ws_ep64_shared.shared_output.offset % 512 == 0);
    static_assert(ws_ep64_shared.urma_combine_staging.offset % 512 == 0);
    static_assert(ws_ep64_shared.shared_output.offset - ws_ep64_shared.combine_input.offset >=
                  2ull * 8 * 128 * 11264);
    static_assert(ws_ep64_shared.urma_combine_staging.offset - ws_ep64_shared.shared_output.offset >=
                  128ull * 5120 * sizeof(uint16_t));
    static_assert(ws_ep64_shared.shared_l2_acts.data.offset - ws_ep64_shared.urma_combine_staging.offset >=
                  static_cast<uint64_t>(kNumAICores) * layout::kNumUrmaStageRowsPerCore * 11264);

    // H = 7168 -> 29 * 480B + 416B = 30 chunks = 15360B; no shared experts; EP128 (no URMA staging)
    constexpr layout::Workspace ws_ep128_noshared{{128, 256, 0, 128, 8, 7168, 2048}};
    static_assert(ws_ep128_noshared.config.get_num_full_combine_chunks() == 29);
    static_assert(ws_ep128_noshared.config.get_combine_tail_payload_bytes() == 416);
    static_assert(ws_ep128_noshared.config.get_num_combine_chunks() == 30);
    static_assert(ws_ep128_noshared.config.get_combine_row_bytes() == 30 * 512);
    static_assert(ws_ep128_noshared.urma_combine_staging.offset == ws_ep128_noshared.shared_output.offset);
    static_assert(ws_ep128_noshared.shared_l2_acts.data.offset == ws_ep128_noshared.urma_combine_staging.offset);

    // Verify 2-bank expert_recv_count indices are completely disjoint across banks, sources, and local experts
    std::set<uint64_t> recv_indices;
    constexpr uint32_t kLocalExperts = ws_ep64_shared.config.num_experts / ws_ep64_shared.config.num_ranks;
    for (uint32_t bank = 0; bank < layout::kNumCombineBanks; ++bank) {
        for (uint32_t src_rank = 0; src_rank < ws_ep64_shared.config.num_ranks; ++src_rank) {
            for (uint32_t local_expert = 0; local_expert < kLocalExperts; ++local_expert) {
                const uint64_t idx = ws_ep64_shared.config.get_expert_recv_idx(src_rank, local_expert, bank);
                assert(idx < layout::kNumCombineBanks * layout::kNumMaxExperts);
                recv_indices.insert(idx);
            }
        }
    }
    assert(recv_indices.size() == layout::kNumCombineBanks * ws_ep64_shared.config.num_experts);
}

template <const auto& kWorkspace>
static void test_pack_poll_and_unpack() {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kChunks = kConfig.get_num_combine_chunks();
    constexpr uint32_t kRowBytes = kConfig.get_combine_row_bytes();

    const uint64_t stale_flag = layout::make_combine_flag(3);
    const uint64_t expected_flag = layout::make_combine_flag(5);

    std::vector<uint16_t> src_row(kConfig.hidden);
    for (uint32_t i = 0; i < kConfig.hidden; ++i)
        src_row[i] = static_cast<uint16_t>((i * 257u + 0x1357u) & 0xffffu);

    // Prefill UB staging slot with expected_flag, then strided-pack multiple rows without re-filling flags
    alignas(512) std::array<uint8_t, kRowBytes> ub_stage{};
    for (size_t off = 0; off < kRowBytes; off += sizeof(uint64_t))
        std::memcpy(ub_stage.data() + off, &expected_flag, sizeof(uint64_t));

    pack_row_to_ub<kWorkspace>(ub_stage.data(), src_row.data());
    for (uint32_t c = 0; c < kChunks; ++c) {
        const auto* flag_words = reinterpret_cast<const uint64_t*>(
            ub_stage.data() + c * layout::kCombineFlagChunkBytes + layout::kCombineFlagPayloadBytes);
        for (uint32_t w = 0; w < 4; ++w)
            assert(flag_words[w] == expected_flag);
    }

    // Initialize GM destination bank with stale_flag from epoch-2
    alignas(512) std::array<uint8_t, kRowBytes> gm_row{};
    for (size_t off = 0; off < kRowBytes; off += sizeof(uint64_t))
        std::memcpy(gm_row.data() + off, &stale_flag, sizeof(uint64_t));

    uint64_t ready_mask = 0;
    assert(!check_combine_row_ready<kChunks>(gm_row.data(), ready_mask, expected_flag));
    assert(ready_mask == 0);

    // Partial tail beat arrival (first 8B arrived, last 8B still stale) must not mark tail ready
    const size_t tail_off = (kChunks - 1) * layout::kCombineFlagChunkBytes;
    std::memcpy(gm_row.data() + tail_off, ub_stage.data() + tail_off, layout::kCombineFlagPayloadBytes + 8);
    assert(!check_combine_row_ready<kChunks>(gm_row.data(), ready_mask, expected_flag));
    assert(ready_mask == 0);

    // Complete tail 512B chunk first (out-of-order network arrival); row still blocked by earlier chunks
    std::memcpy(gm_row.data() + tail_off, ub_stage.data() + tail_off, layout::kCombineFlagChunkBytes);
    assert(!check_combine_row_ready<kChunks>(gm_row.data(), ready_mask, expected_flag));
    assert(ready_mask == (uint64_t{1} << (kChunks - 1)));

    // Deliver even chunks, then odd chunks except chunk 3, then chunk 3 last
    for (uint32_t c = 0; c + 1 < kChunks; c += 2)
        std::memcpy(gm_row.data() + c * 512, ub_stage.data() + c * 512, 512);
    assert(!check_combine_row_ready<kChunks>(gm_row.data(), ready_mask, expected_flag));

    for (uint32_t c = 1; c + 1 < kChunks; c += 2) {
        if (c != 3)
            std::memcpy(gm_row.data() + c * 512, ub_stage.data() + c * 512, 512);
    }
    assert(!check_combine_row_ready<kChunks>(gm_row.data(), ready_mask, expected_flag));
    assert((ready_mask & (uint64_t{1} << 3)) == 0);

    std::memcpy(gm_row.data() + 3 * 512, ub_stage.data() + 3 * 512, 512);
    assert(check_combine_row_ready<kChunks>(gm_row.data(), ready_mask, expected_flag));

    // Full-row strided unpack (LL preload path)
    std::vector<uint16_t> unpacked_full(kConfig.hidden, 0);
    unpack_routed_slice<kWorkspace>(unpacked_full.data(), gm_row.data(), 0, kConfig.hidden, kChunks);
    assert(unpacked_full == src_row);

    // Multi-slice strided unpack (960-channel = 4-chunk streaming path)
    constexpr uint32_t kSliceChannels = 4 * layout::kCombineFlagPayloadElems;
    std::vector<uint16_t> unpacked_sliced(kConfig.hidden, 0);
    uint32_t start_chunk = 0;
    for (uint32_t ch = 0; ch < kConfig.hidden; ch += kSliceChannels, start_chunk += 4) {
        const uint32_t num_ch = std::min(kConfig.hidden - ch, kSliceChannels);
        unpack_routed_slice<kWorkspace>(unpacked_sliced.data() + ch, gm_row.data(), start_chunk, num_ch, 4);
    }
    assert(unpacked_sliced == src_row);
}

static void test_urma_drain_state() {
    constexpr uint32_t kSqDepth = 64, kCqDepth = 4, kCqeWords = 4;
    std::array<uint32_t, kCqDepth * kCqeWords> cq{};
    // Initialize CQ owner bits so all slots appear empty for tail = 0 (phase 0 expects bit2 == 1, so empty is bit2 == 0)
    cq.fill(0);
    uint32_t cq_tail = 3;      // Start right before CQ wrap boundary (3 -> 4 flips expected phase bit)
    uint32_t cq_doorbell = 0;
    uint32_t sq_tail = 60;     // Start right before SQ wrap boundary (60 -> 66 wraps modulo 64)

    urma::State<8> state{};
    state.cq = reinterpret_cast<uint64_t>(cq.data());
    state.cq_tail = reinterpret_cast<uint64_t>(&cq_tail);
    state.cq_doorbell = reinterpret_cast<uint64_t>(&cq_doorbell);
    state.sq_tail = reinterpret_cast<uint64_t>(&sq_tail);
    state.sq_depth = kSqDepth;
    state.cq_depth = kCqDepth;
    state.cqe_bytes = kCqeWords * sizeof(uint32_t);
    state.completed = 3;
    state.completions = 3;

    auto empty_drain = urma::DrainState::capture(&state);
    assert(empty_drain.poll_one());

    state.completions = 5;
    auto drain = urma::DrainState::capture(&state);
    assert(!drain.poll_one());
    assert(cq_tail == 3 && sq_tail == 60);

    // Publish CQE #3 (slot 3, phase 0 -> owner bit2 = 1), completing SQ slot 1 (wrapped past 63 -> head 66)
    cq[3 * kCqeWords + 1] = 1u;
    cq[3 * kCqeWords + 0] = (1u << 2);
    assert(!drain.poll_one());
    assert(drain.completed == 4);
    assert(cq_tail == 4 && cq_doorbell == 4 && sq_tail == 66);

    // Slot 0 currently has bit2 == 0; for tail = 4 (phase 1), bit2 == 0 means READY!
    // First set bit2 = 1 to simulate not-yet-written CQE from previous wrap.
    cq[0 * kCqeWords + 0] = (1u << 2);
    assert(!drain.poll_one());
    assert(drain.completed == 4);

    // Publish CQE #4 (slot 0, phase 1 -> owner bit2 = 0), completing SQ slot 9 (head 74)
    cq[0 * kCqeWords + 1] = 9u;
    cq[0 * kCqeWords + 0] = 0u;
    assert(drain.poll_one());
    assert(drain.completed == 5);
    assert(cq_tail == 5 && cq_doorbell == 5 && sq_tail == 74);
}

int main() {
    test_flag_and_workspace_layout();

    static constexpr layout::Workspace ws_5120{{64, 384, 1, 128, 8, 5120, 2048}};
    static constexpr layout::Workspace ws_7168{{64, 256, 1, 128, 8, 7168, 2048}};
    static constexpr layout::Workspace ws_7680{{64, 256, 0, 128, 8, 7680, 2048}};
    test_pack_poll_and_unpack<ws_5120>();
    test_pack_poll_and_unpack<ws_7168>();
    test_pack_poll_and_unpack<ws_7680>();

    test_urma_drain_state();
}
