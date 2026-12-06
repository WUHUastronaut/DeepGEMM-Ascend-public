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

// Mirror device-side flag-only fill, 2D MTE2 flag-gather, and SIMD vf_check_combine_flags
template <uint32_t kNumStages, uint32_t kNumChunks, uint32_t kChunkWords, uint32_t kPayloadWords, uint32_t kFlagWords>
static void sim_vf_fill_combine_flag(uint32_t* dst, uint32_t flag_lo, uint32_t flag_hi) {
    static_assert(kFlagWords * sizeof(uint32_t) == 32 and kPayloadWords % kFlagWords == 0 and kChunkWords % kFlagWords == 0);
    for (uint32_t c = 0; c < kNumStages * kNumChunks; ++c) {
        uint32_t* p = dst + c * kChunkWords + kPayloadWords;
        for (uint32_t w = 0; w < kFlagWords; w += 2) {
            p[w] = flag_lo;
            p[w + 1] = flag_hi;
        }
    }
}

template <uint32_t kNumFlagWords, uint32_t kFlagSlotWords>
static void sim_vf_check_combine_flags(const uint32_t* flags, uint32_t* status, uint32_t num_routes,
                                       uint32_t flag_lo, uint32_t flag_hi) {
    constexpr uint32_t kElemsPerVec = 64;
    static_assert(kNumFlagWords > 0 and kFlagSlotWords % kElemsPerVec == 0 and kNumFlagWords <= kFlagSlotWords);
    constexpr uint32_t kFullEnd = (kNumFlagWords / kElemsPerVec) * kElemsPerVec;
    constexpr uint32_t kTailWords = kNumFlagWords - kFullEnd;
    for (uint32_t r = 0; r < num_routes; ++r) {
        const uint32_t* ptr = flags + r * kFlagSlotWords;
        std::array<uint32_t, kElemsPerVec> acc{};
        if constexpr (kFullEnd > 0) {
            for (uint32_t lane = 0; lane < kElemsPerVec; ++lane)
                acc[lane] = ptr[lane] ^ ((lane & 1u) ? flag_hi : flag_lo);
            for (uint32_t w = kElemsPerVec; w < kFullEnd; w += kElemsPerVec)
                for (uint32_t lane = 0; lane < kElemsPerVec; ++lane)
                    acc[lane] |= ptr[w + lane] ^ ((lane & 1u) ? flag_hi : flag_lo);
            if constexpr (kTailWords > 0)
                for (uint32_t lane = 0; lane < kTailWords; ++lane)
                    acc[lane] |= ptr[kFullEnd + lane] ^ ((lane & 1u) ? flag_hi : flag_lo);
            uint32_t m = 0;
            for (uint32_t lane = 0; lane < kElemsPerVec; ++lane)
                m = std::max(m, acc[lane]);
            status[r] = m;
        } else {
            uint32_t m = 0;
            for (uint32_t lane = 0; lane < kTailWords; ++lane)
                m = std::max(m, ptr[lane] ^ ((lane & 1u) ? flag_hi : flag_lo));
            status[r] = m;
        }
    }
}

template <const auto& kWorkspace>
static bool check_combine_row_ready_simd(uint8_t* route_row, uint64_t expected_flag) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kNumFlagChunks = kConfig.get_num_combine_chunks();
    constexpr uint32_t kNumFlagWords = kNumFlagChunks * (layout::kCombineFlagBytes / sizeof(uint32_t));
    constexpr uint32_t kFlagSlotBytes = ((kNumFlagChunks * layout::kCombineFlagBytes + 255u) / 256u) * 256u;
    constexpr uint32_t kFlagSlotWords = kFlagSlotBytes / sizeof(uint32_t);
    constexpr uint32_t kTailLastWordOff =
        (kNumFlagChunks - 1) * layout::kCombineFlagChunkBytes + layout::kCombineFlagPayloadBytes + layout::kCombineFlagBytes - sizeof(uint64_t);
    if (asc_load_dev(reinterpret_cast<const uint64_t*>(route_row + kTailLastWordOff)) != expected_flag)
        return false;
    alignas(256) std::array<uint32_t, kFlagSlotWords> ub_flags{};
    ub_flags.fill(0xdeadbeefu);  // Poison padding lanes to verify tail mask ignores them
    copy_gm_to_ub(ub_ptr<uint8_t>(kNumFlagChunks, layout::kCombineFlagBytes, reinterpret_cast<uintptr_t>(ub_flags.data())),
                  route_row + layout::kCombineFlagPayloadBytes,
                  kNumFlagChunks, layout::kCombineFlagBytes,
                  layout::kCombineFlagChunkBytes, layout::kCombineFlagBytes);
    uint32_t status = 1;
    sim_vf_check_combine_flags<kNumFlagWords, kFlagSlotWords>(
        ub_flags.data(), &status, 1,
        static_cast<uint32_t>(expected_flag), static_cast<uint32_t>(expected_flag >> 32));
    return status == 0;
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

    // Prefill ONLY the 32B flag trailers in UB staging slot, then strided-pack rows without re-filling flags
    alignas(512) std::array<uint8_t, kRowBytes> ub_stage{};
    ub_stage.fill(0xAA);
    sim_vf_fill_combine_flag<1, kChunks, layout::kCombineFlagChunkBytes / 4, layout::kCombineFlagPayloadBytes / 4, layout::kCombineFlagBytes / 4>(
        reinterpret_cast<uint32_t*>(ub_stage.data()),
        static_cast<uint32_t>(expected_flag), static_cast<uint32_t>(expected_flag >> 32));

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

    assert(!check_combine_row_ready_simd<kWorkspace>(gm_row.data(), expected_flag));

    // Partial tail beat arrival (first 8B arrived, last 8B still stale) must not pass tail filter
    const size_t tail_off = (kChunks - 1) * layout::kCombineFlagChunkBytes;
    std::memcpy(gm_row.data() + tail_off, ub_stage.data() + tail_off, layout::kCombineFlagPayloadBytes + 8);
    assert(!check_combine_row_ready_simd<kWorkspace>(gm_row.data(), expected_flag));

    // Complete tail 512B chunk first (out-of-order network arrival); row still blocked by earlier chunks
    std::memcpy(gm_row.data() + tail_off, ub_stage.data() + tail_off, layout::kCombineFlagChunkBytes);
    if constexpr (kChunks > 1)
        assert(!check_combine_row_ready_simd<kWorkspace>(gm_row.data(), expected_flag));

    // Deliver even chunks, then odd chunks except chunk 1 (if exists), then missing chunk last
    for (uint32_t c = 0; c + 1 < kChunks; c += 2)
        std::memcpy(gm_row.data() + c * 512, ub_stage.data() + c * 512, 512);
    if constexpr (kChunks > 2)
        assert(!check_combine_row_ready_simd<kWorkspace>(gm_row.data(), expected_flag));

    for (uint32_t c = 1; c + 1 < kChunks; c += 2) {
        if (c != 1)
            std::memcpy(gm_row.data() + c * 512, ub_stage.data() + c * 512, 512);
    }
    if constexpr (kChunks > 2) {
        assert(!check_combine_row_ready_simd<kWorkspace>(gm_row.data(), expected_flag));
        // Partial beat inside chunk 1 (middle 8B still stale) must be rejected by full-32B SIMD check
        std::memcpy(gm_row.data() + 1 * 512, ub_stage.data() + 1 * 512, layout::kCombineFlagPayloadBytes + 8);
        assert(!check_combine_row_ready_simd<kWorkspace>(gm_row.data(), expected_flag));
        std::memcpy(gm_row.data() + 1 * 512, ub_stage.data() + 1 * 512, 512);
    }
    assert(check_combine_row_ready_simd<kWorkspace>(gm_row.data(), expected_flag));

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

    static constexpr layout::Workspace ws_1024{{64, 384, 1, 128, 6, 1024, 1024}};
    static constexpr layout::Workspace ws_5120{{64, 384, 1, 128, 8, 5120, 2048}};
    static constexpr layout::Workspace ws_7168{{64, 256, 1, 128, 8, 7168, 2048}};
    static constexpr layout::Workspace ws_7680{{64, 256, 0, 128, 8, 7680, 2048}};
    test_pack_poll_and_unpack<ws_1024>();
    test_pack_poll_and_unpack<ws_5120>();
    test_pack_poll_and_unpack<ws_7168>();
    test_pack_poll_and_unpack<ws_7680>();

    test_urma_drain_state();
}
