#pragma once

#include <deep_gemm/common.hpp>
#if DG_DEVICE_CODE
#include <deep_gemm/ascend.hpp>
#include <deep_gemm/comm/urma.hpp>
#include <deep_gemm/dispatch_data_as_flag.hpp>
#endif
#include <deep_gemm/layout/mega_moe.hpp>

namespace deep_gemm::mega_moe::baseline {

// Fixed EP64 balanced fixture. Each source supplies one full packet per expert.
constexpr uint32_t ranks = 64, local = 8, experts = 384, topk = 6, tokens = 1024, hidden = 5120;
constexpr uint32_t rows = tokens * topk, per_peer = experts / ranks;
constexpr uint32_t chunk = rows / experts, per_expert = chunk * ranks;
constexpr uint32_t pairs = hidden / MX_SF_DIVISOR, sf_bytes = pairs * sizeof(int16_t);
constexpr uint32_t encoded = layout::dispatch_token_bytes(hidden), packet = chunk * encoded;
constexpr uint32_t blocks = rows / layout::BLOCK_M;
constexpr uint32_t send_base = tokens * (hidden + sf_bytes);
constexpr uint32_t inbox_base = send_base + experts * packet;
constexpr uint32_t output_base = inbox_base + experts * packet;
constexpr uint32_t buffer_bytes = output_base + rows * (hidden + sf_bytes);
constexpr uint32_t trace_width = 4 + 2 * blocks;  // entry, first issue, last issue, packet count, [arrival, ready]...
static_assert(chunk == 16 && per_expert == 1024 && layout::BLOCK_M == 256 && kNumAICores == 32);
static_assert(send_base % 512 == 0 && packet % 512 == 0 && buffer_bytes % 512 == 0);

// Canonical slot order for tests/test_mega_moe.py balanced_route_ids.
__aicore__ constexpr uint32_t token_index(uint32_t dst, uint32_t expert, uint32_t slot) {
    return (slot * experts + expert * ranks + dst) / topk;
}

struct Route {
    uint32_t src, expert, slot;
};

__aicore__ constexpr Route route(uint32_t row) {
    // V0, unpacked BS1024. The first coprime stride >= 1024 / 64 is 17.
    const uint32_t permuted = row * 17 % per_expert;
    return {permuted / chunk, row / per_expert, permuted % chunk};
}

#if DG_DEVICE_CODE
constexpr PipeEvent<PIPE_MTE2, PIPE_S> loaded{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> stored{0}, wqe_done{7};
constexpr auto write_through = static_cast<asc_store_l2_cache_mode>(12);
constexpr uint64_t timeout_cycles = 10'000'000'000ull;

__aicore__ inline void finish_load() {
    notify<PIPE_MTE2, PIPE_S>(loaded);
    wait<PIPE_MTE2, PIPE_S>(loaded);
}

__aicore__ inline void finish_store() {
    notify<PIPE_MTE3, PIPE_S>(stored);
    wait<PIPE_MTE3, PIPE_S>(stored);
}

__aicore__ inline void send(__gm__ uint8_t* base, __gm__ void* channels, uint32_t rank,
                            uint32_t core, uint64_t epoch, __gm__ int64_t* trace) {
    constexpr ub_ptr<uint8_t> token(1, encoded, 0);
    constexpr uint32_t state_addr = aligned(encoded, 64u);
    using State = urma::State<ranks>;
    constexpr uint32_t wqe_addr = aligned(state_addr + uint32_t(sizeof(State)), 64u);
    static_assert(wqe_addr + 2 * urma::kNumWQEBBBytes <= UBSizeBytes);
    auto state = reinterpret_cast<__ubuf__ State*>(uint64_t{state_addr});
    urma::Jetty<ranks, 1, 2, wqe_done> jetty(state, ub_ptr<uint64_t>(1, 1, wqe_addr).ptr(),
                                             channels, rank, core);
    const auto drain = [&]() __aicore__ {
        const uint64_t start = asc_get_system_cycle();
        while (jetty.poll() != state->completions) {
            if (uint64_t(asc_get_system_cycle()) - start > timeout_cycles)
                return false;
        }
        state->start_head = state->head;
        return true;
    };
    uint32_t sent = 0;
    int64_t first = 0, last = 0;
    for (uint32_t i = core; i < experts; i += kNumAICores) {
        const uint32_t dst = i % ranks, expert = i / ranks;
        if (dst / local == rank / local)
            continue;
        auto staging = base + send_base + (dst * per_peer + expert) * packet;
        for (uint32_t slot = 0; slot < chunk; ++slot) {
            const uint32_t t = token_index(dst, expert, slot);
            load_dispatch_token<hidden>(token, reinterpret_cast<__gm__ float8_e4m3_t*>(base + t * hidden),
                reinterpret_cast<__gm__ int16_t*>(base + tokens * hidden + t * sf_bytes));
            finish_load();
            fill_dispatch_flags<hidden>(token, epoch);
            copy_ub_to_gm(staging + slot * encoded, token.ptr(), 1, encoded, encoded, write_through);
            finish_store();
        }
        if ((state->head - state->start_head + 5 >= state->sq_depth ||
             state->completions - state->completed + 1 >= state->cq_depth) && !drain())
            return;
        jetty.begin_stage(state->head);
        state->head = jetty.write_at(state->head, dst, inbox_base + (rank * per_peer + expert) * packet,
                                     staging, packet);
        jetty.checkpoint_last_write();  // CQE for reuse, no separate ready or SO WRITE.
        jetty.flush_stage();
        finish_store();
        if (!sent)
            first = asc_get_system_cycle();
        jetty.commit();
        last = asc_get_system_cycle();
        ++sent;
    }
    wait<PIPE_MTE3, PIPE_S>(wqe_done);
    if (!drain())
        return;
    asc_store_dev(trace + 1, first);
    asc_store_dev(trace + 2, last);
    asc_store_dev(trace + 3, int64_t{sent});
}

__aicore__ inline void receive(__gm__ uint8_t* base, __gm__ int64_t* offsets, uint32_t rank,
                               uint32_t core, uint64_t epoch, __gm__ int64_t* trace) {
    constexpr ub_ptr<float8_e4m3_t> x(1, hidden, 0);
    constexpr ub_ptr<int16_t> sf(1, pairs, hidden);
    constexpr uint32_t units = layout::dispatch_token_units(hidden);
    constexpr ub_ptr<uint8_t> flags(1, units * layout::kDispatchFlagBytes, hidden + sf_bytes);
    const uint64_t start = asc_get_system_cycle();
    for (uint32_t block = 0; block < blocks; ++block) {
        int64_t detected = 0;
        for (uint32_t i = core; i < layout::BLOCK_M; i += kNumAICores) {
            const uint32_t row = block * layout::BLOCK_M + i;
            const auto r = route(row);
            if (r.src / local == rank / local) {
                const auto addr = __builtin_bit_cast(uint64_t, base) + asc_load_dev(offsets + r.src);
                const auto peer = __builtin_bit_cast(__gm__ uint8_t*, addr);
                const uint32_t t = token_index(rank, r.expert, r.slot);
                copy_gm_to_ub(x, reinterpret_cast<__gm__ float8_e4m3_t*>(peer + t * hidden),
                              hidden, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                copy_gm_to_ub(sf.ptr(), reinterpret_cast<__gm__ int16_t*>(peer + tokens * hidden + t * sf_bytes),
                              1, pairs, sf_bytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
            } else {
                auto data = base + inbox_base + (r.src * per_peer + r.expert) * packet + r.slot * encoded;
                while (true) {
                    copy_gm_to_ub(flags.ptr(), data + layout::kDispatchPayloadBytes, units,
                                  layout::kDispatchFlagBytes, layout::kDispatchUnitBytes,
                                  asc_load_l2_cache_mode::NOTALLOC_DROP);
                    finish_load();
                    asc_sync_data_barrier(DSB_UB);
                    if (layout::dispatch_flags_ready(flags.ptr<uint64_t>(), units, epoch))
                        break;
                    if (uint64_t(asc_get_system_cycle()) - start > timeout_cycles)
                        return;  // Missing ready timestamp invalidates the entire sample.
                }
                detected = asc_get_system_cycle();
                asc_sync_data_barrier(DSB_DDR);
                decode_dispatch_token<hidden>(x, sf, data);
            }
            finish_load();
            auto out = base + output_base;
            copy_ub_to_gm(reinterpret_cast<__gm__ float8_e4m3_t*>(out + row * hidden),
                          x.ptr(), 1, hidden, hidden, write_through);
            copy_ub_to_gm(reinterpret_cast<__gm__ int16_t*>(out + rows * hidden + row * sf_bytes),
                          sf.ptr(), 1, pairs, sf_bytes, write_through);
            finish_store();
        }
        const int64_t ready = asc_get_system_cycle();
        asc_store_dev(trace + 4 + block * 2, detected);
        asc_store_dev(trace + 5 + block * 2, ready);
    }
}

// Separate subblocks let polling proceed even when a sender is busy packing.
template <int = 0>
__global__ __mix__(1, 2) void dispatch_baseline_impl(__gm__ uint8_t* base, __gm__ int64_t* offsets,
                                                     __gm__ void* channels, uint32_t rank,
                                                     uint64_t epoch, __gm__ int64_t* trace) {
    asc_init();
    if DG_IS_AIV {
        const uint32_t core = static_cast<uint32_t>(block_idx);
        auto lane = trace + core * trace_width;
        if (asc_get_sub_block_id() == 1) {
            asc_store_dev(lane, static_cast<int64_t>(asc_get_system_cycle()));
            send(base, channels, rank, core, epoch, lane);
        } else {
            receive(base, offsets, rank, core, epoch, lane);
        }
        asc_sync_data_barrier(DSB_DDR);
    }
}
#endif

} // namespace deep_gemm::mega_moe::baseline
