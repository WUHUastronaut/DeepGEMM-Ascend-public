#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/comm/urma.hpp>

namespace deep_gemm::comm_scenarios {

constexpr PipeEvent<PIPE_MTE3, PIPE_S> kWqeDone{0};
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kCopied{2};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kRetired{7};
constexpr uint32_t kPayloadOffset = 32768;
constexpr uint32_t kMaxBytes = 4 * 10240 * 2;
static_assert(kPayloadOffset + kMaxBytes <= UBSizeBytes);

__aicore__ inline void retire() {
    notify<PIPE_MTE3, PIPE_S>(kRetired);
    wait<PIPE_MTE3, PIPE_S>(kRetired);
    asc_sync_data_barrier(DSB_DDR);
}

// This is a test workload interpreter. Queue construction and completion polling
// belong exclusively to the production Jetty; peer mappings belong to SymmBuffer.
template <uint32_t kRanks, bool kRead>
__global__ __mix__(0, 1) void run(__gm__ uint8_t* buffer, __gm__ int64_t* offsets,
                               __gm__ void* channels, __gm__ int64_t* operations,
                               __gm__ int64_t* bounds, uint32_t rank, uint64_t pause_cycles) {
    asc_init();
    const uint32_t core = asc_get_block_idx();
    const uint32_t first = asc_load_dev(bounds + core);
    const uint32_t end = asc_load_dev(bounds + core + 1);
    bool use_urma = false;
    for (uint32_t i = first; i < end; ++i) {
        const auto op = operations + i * 6;
        if (asc_load_dev(op) == 0 and asc_load_dev(op + 1) / 8 != rank / 8)
            use_urma = true;
    }
    // Even owners with no CTP traffic must retire their primed stage credits.
    constexpr ub_ptr<uint8_t> state_storage(1, sizeof(urma::State<kRanks>), 0);
    constexpr uint32_t wqe_offset = (sizeof(urma::State<kRanks>) + 31) / 32 * 32;
    constexpr ub_ptr<uint64_t> wqes(1, 32, wqe_offset);
    static_assert(wqe_offset + 256 <= kPayloadOffset);
    auto* state = reinterpret_cast<__ubuf__ urma::State<kRanks>*>(state_storage.ptr());
    urma::Jetty<kRanks, 2, 2, kWqeDone> jetty(state, wqes.ptr(), rank);
    if (use_urma) {
        assert(!kRead);
        jetty.init(channels, core);
    }
    constexpr ub_ptr<bfloat16_t> payload(1, kMaxBytes / 2, kPayloadOffset);
    const uint64_t start = asc_get_system_cycle();
    for (uint32_t i = first; i < end; ++i) {
        const auto op = operations + i * 6;
        const auto kind = asc_load_dev(op);
        if (kind == 3) {
            const uint64_t deadline = start + asc_load_dev(op + 5) * pause_cycles;
            while (static_cast<uint64_t>(asc_get_system_cycle()) < deadline) {}
        } else if (kind == 0) {
            const uint32_t peer = asc_load_dev(op + 1);
            const uint64_t local = asc_load_dev(op + 2), remote = asc_load_dev(op + 3);
            const uint32_t bytes = asc_load_dev(op + 4);
            assert(bytes <= kMaxBytes);
            if (peer / 8 != rank / 8) {
                jetty.begin_stage(state->head);
                state->head = jetty.write_at(state->head, peer, remote, buffer + local, bytes);
                jetty.flush_stage();
            } else {
                auto* remote_ptr = reinterpret_cast<__gm__ uint8_t*>(
                    reinterpret_cast<uint64_t>(buffer) + asc_load_dev(offsets + peer) + remote);
                auto* src = kRead ? remote_ptr : buffer + local;
                auto* dst = kRead ? buffer + local : remote_ptr;
                copy_gm_to_ub(payload, reinterpret_cast<__gm__ bfloat16_t*>(src),
                              1, bytes, bytes, bytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
                notify<PIPE_MTE2, PIPE_MTE3>(kCopied);
                wait<PIPE_MTE2, PIPE_MTE3>(kCopied);
                copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(dst), payload, 1, bytes / 2, bytes,
                              asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                // The next MTE2 must not overwrite the same payload before MTE3.
                retire();
            }
        } else if (kind == 1) {
            retire();
            if (use_urma)
                jetty.commit();
        } else if (kind == 2) {
            if (use_urma) {
                jetty.begin_stage(state->head);
                jetty.append_checkpoint(state->head);
                jetty.advance_checkpoint();
                jetty.flush_stage();
                retire();
                jetty.commit();
                const uint64_t poll_start = asc_get_system_cycle();
                while (jetty.poll() != state->completions)
                    assert(static_cast<uint64_t>(asc_get_system_cycle()) - poll_start < 10000000000ULL);
                state->start_head = state->head;
            }
            retire();
        }
    }
    wait<PIPE_MTE3, PIPE_S>(kWqeDone, 0);
    wait<PIPE_MTE3, PIPE_S>(kWqeDone, 1);
}

} // namespace deep_gemm::comm_scenarios
