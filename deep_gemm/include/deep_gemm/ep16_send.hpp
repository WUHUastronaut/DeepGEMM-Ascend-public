#pragma once
#include <deep_gemm/common.hpp>
#if DG_DEVICE_CODE
#include <deep_gemm/comm/urma.hpp>
#include <deep_gemm/layout/sym_buffer.hpp>
#include <deep_gemm/mega_moe_timer_device.hpp>
#endif

namespace deep_gemm::ep16_send {
constexpr uint32_t kWorkers = 16, kRows = 12, kBytes = 5120, kWords = 64;
constexpr uint32_t kBufferBytes = (64 + kWorkers * kRows) * kBytes;

// Two workers per peer, rotated across senders. The receive slab is indexed by
// source slot, then by the route's ordinal within this destination.
struct Route {
    uint32_t peer, first, dst;
    __aicore__ constexpr Route(uint32_t rank, uint32_t worker):
        peer((8 ^ (rank & 8)) + ((rank + worker) & 7)), first((worker / 8) * kRows),
        dst((64 + (rank % 8) * 24 + first) * kBytes) {}

    // Invert destination = (token * 6 + choice) % 16, reusing the original token.
    __aicore__ constexpr uint32_t src(uint32_t i) const {
        return ((peer + (first + i) * 16) / 6) * kBytes;
    }
};

#if DG_DEVICE_CODE
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kStage{0}, kRetire{2};
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kReady{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kFree{0};

template <bool Profile>
struct Trace {
    __gm__ int64_t* ticks;
    uint32_t pos = 2;
    __aicore__ void next() {
        if constexpr (Profile)
            mega_moe::PipelineTimer<true>::mark(ticks + pos++);
    }
};

template <bool Profile, uint32_t NumRanks = 16, typename RouteType>
__aicore__ inline bool send_urma(__gm__ uint8_t* buf, __gm__ void* channels, uint32_t rank,
                                uint32_t worker, RouteType route, Trace<Profile>& trace) {
    // Use raw UB storage as in the native communication kernel. State's
    // implicit C++ constructor has no UB address-space specialization.
    __ubuf__ uint64_t state_words[sizeof(urma::State<NumRanks>) / sizeof(uint64_t)];
    auto* state = reinterpret_cast<__ubuf__ urma::State<NumRanks>*>(state_words);
    __ubuf__ uint64_t wqes[2 * 9 * 8];
    urma::Jetty<NumRanks, 2, 9, kStage> jetty(state, wqes, channels, rank, worker);
    if (!jetty.has_peer(route.peer) || state->sq_depth < kRows + 4 ||
        state->cq_depth < 2 || state->completed != state->completions)
        return false;
    trace.next();
    for (uint32_t begin = 0; begin < kRows; begin += 8) {
        jetty.begin_stage(state->head);
        trace.next();
        for (uint32_t i = begin; i < begin + 8 && i < kRows; ++i)
            state->head = jetty.write_at(state->head, route.peer, route.dst + i * kBytes,
                                        buf + route.src(i), kBytes);
        jetty.checkpoint_last_write();
        trace.next();
        jetty.flush_stage();
        trace.next();
        notify<PIPE_MTE3, PIPE_S>(kRetire);
        wait<PIPE_MTE3, PIPE_S>(kRetire);
        trace.next();
        jetty.commit();
        trace.next();
    }
    const auto start = asc_get_system_cycle();
    while (jetty.poll() != state->completions)
        if (asc_get_system_cycle() - start > 5'000'000'000ULL)
            return false;
    return true;
}

template <bool Profile, typename RouteType>
__aicore__ inline void send_mem(__gm__ uint8_t* buf, __gm__ int64_t* offsets, RouteType route,
                                Trace<Profile>& trace) {
    __ubuf__ uint8_t data[2 * kBytes];
    auto* dst = layout::SymBuffer::map(buf + route.dst, route.peer, offsets);
    notify<PIPE_MTE3, PIPE_MTE2, 2>(kFree);
    trace.next();
    for (uint32_t i = 0; i < kRows; ++i) {
        const auto slot = i % 2;
        auto* ub = data + slot * kBytes;
        wait<PIPE_MTE3, PIPE_MTE2>(kFree, slot);
        trace.next();
        copy_gm_to_ub(ub, buf + route.src(i), 1, kBytes, kBytes);
        notify<PIPE_MTE2, PIPE_MTE3>(kReady, slot);
        trace.next();
        wait<PIPE_MTE2, PIPE_MTE3>(kReady, slot);
        trace.next();
        copy_ub_to_gm(dst + i * kBytes, ub, 1, kBytes, kBytes);
        notify<PIPE_MTE3, PIPE_MTE2>(kFree, slot);
        trace.next();
    }
    notify<PIPE_MTE3, PIPE_S>(kRetire);
    wait<PIPE_MTE3, PIPE_S>(kRetire);
}

template <bool Profile>
__global__ __mix__(0, 1) void run(__gm__ uint8_t* buf, __gm__ int64_t* offsets, __gm__ void* channels,
                                 uint32_t rank, uint32_t urma_workers, __gm__ int64_t* ticks) {
    asc_init();
    const uint32_t worker = asc_get_block_idx();
    auto* lane = ticks + worker * kWords;
    mega_moe::PipelineTimer<true>::mark(lane);
    Trace<Profile> trace{lane};
    const Route route(rank, worker);
    if (worker < urma_workers) {
        if (!send_urma(buf, channels, rank, worker, route, trace))
            return; // Missing end marker rejects the round on every rank.
    } else {
        send_mem(buf, offsets, route, trace);
    }
    mega_moe::PipelineTimer<true>::mark(lane + 1);
}
#endif
} // namespace deep_gemm::ep16_send
