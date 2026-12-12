#pragma once
#include <cstdint>
#include <c_api/asc_simd.h>
#include <deep_gemm/mega_moe_timer.hpp>

namespace deep_gemm::mega_moe {
using namespace AscendTimer;

// Compact BS128 diagnostic plane: unused v11 tag family, no new fences.
// 0..75 retain the original token/row observations; 78 backend, 79 schema.
namespace diagnostic {
constexpr uint32_t poll_epilogue_enter = 76, poll_epilogue_complete = 77;
constexpr uint32_t kernel_anchor = 80;
constexpr uint32_t metadata_complete = 81;
constexpr uint32_t weight_enter = 82;
constexpr uint32_t weight_exit = 83;
constexpr uint32_t aiv1_enter = 84;
constexpr uint32_t offsets_issue = 85;
constexpr uint32_t offsets_complete = 86;
constexpr uint32_t jetty_enter = 87;
constexpr uint32_t jetty_complete = 88;
constexpr uint32_t scheduler_enter = 89;
constexpr uint32_t pull_done = 90;
constexpr uint32_t mem_send_eligible = 91;
constexpr uint32_t aiv0_send_enter = 92;
constexpr uint32_t weight_drain_enter = 93;
constexpr uint32_t weight_drain_complete = 94;
constexpr uint32_t send_offsets_complete = 95;
constexpr uint32_t ready_wait_enter = 96;
constexpr uint32_t ready_observed = 97;
constexpr uint32_t send_metadata_issue = 98;
constexpr uint32_t send_metadata_complete = 99;
constexpr uint32_t send_loop_exit = 100;
constexpr uint32_t precombine_wait_enter = 101;
constexpr uint32_t precombine_wait_complete = 102;
constexpr uint32_t reduce_enter = 103;
constexpr uint32_t metadata_prefetch_issue = 104;
constexpr uint32_t reset_issue_enter = 105;
constexpr uint32_t reset_issue_end = 106;
constexpr uint32_t initial_reduce_credit_issue = 107;
constexpr uint32_t reduce_poll_enter = 108;
constexpr uint32_t shared_gate_enter = 109;
constexpr uint32_t shared_gate_ready = 110;
constexpr uint32_t metadata_wait_enter = 111;
constexpr uint32_t metadata_wait_complete = 112;
constexpr uint32_t tail_probe_issue = 113;
constexpr uint32_t tail_probe_complete = 114;
constexpr uint32_t first_payload_attempt = 115;
constexpr uint32_t vf_retire_wait_enter = 116;
constexpr uint32_t vf_retire_complete = 117;
constexpr uint32_t first_output_store_issue = 118;
constexpr uint32_t reduce_exit = 119;
constexpr uint32_t output_drain_enter = 120;
constexpr uint32_t output_drain_complete = 121;
constexpr uint32_t combine_visit_enter = 122;
constexpr uint32_t routed_fix_wait_enter = 123;
constexpr uint32_t scheduler_exit = 124;
constexpr uint32_t shared_fix_wait_enter = 125;
constexpr uint32_t shared_ready_publish_issue = 126;
constexpr uint32_t shared_gate_first_miss = 127;
// Blocks 0..5 routed, 6 shared: first FIX wait, last FIX completion,
// last credit issue, last ready publication, first send-ready, last send issue.
constexpr uint32_t block_base = 128, block_stride = 6, block_count = 8;
// Per sampled route: MTE2 issue / WQE constructed, flush, WQE DMA done,
// MTE3 lock issue / doorbell entry. These are scalar timestamps.
constexpr uint32_t row_base = 176, row_stride = 4;
// Per local token (two at BS128): matching successful attempt details,
// plus first-ever attempt timestamps. Output completion is only lane drain.
constexpr uint32_t token_base = 224, token_stride = 16;
static_assert(token_base + 2 * token_stride == MAX_TAGGED_ITER);
}

template <bool Enabled>
class PipelineTimer {
    __gm__ int64_t* data_;
    uint32_t lane_;
    uint32_t counts_[DYNAMIC_TYPE_COUNT_ENUM]{};
#if DG_ARRIVAL_PROBE
    uint64_t diagnostic_seen_[4]{};
    int64_t fix_credit_cycle_[2]{};
    uint32_t fix_credit_sequence_[2]{};
    bool shared_credit_recorded_ = false;
#endif

    __aicore__ void write(uint32_t slot, bool end) {
        asc_store_dev(data_ + lane_ * COUNTERS_PER_CORE + 2 * slot + end,
                      static_cast<int64_t>(asc_get_system_cycle()));
    }

public:
    __aicore__ PipelineTimer(__gm__ int64_t* data, uint32_t lane) : data_(data), lane_(lane) {}
    // The v11 lane-zero padding word precedes its version field. The host fills it before launch.
#if DG_RELEASE_COMBINE
    __aicore__ int64_t release_cycle() const {
        static_assert(VERSION_OFFSET - 1 >= (FIXED_TIMING_COUNT + DYNAMIC_TYPE_COUNT_ENUM * MAX_DYNAMIC_ITER) * 2);
        return asc_load_dev(data_ + VERSION_OFFSET - 1);
    }
#endif
    // BS128 diagnostic uses an otherwise unused tag family on each lane.
    __aicore__ void arrival_store(uint32_t field, int64_t cycle) {
        if (data_ == nullptr || lane_ >= N_CORE_COUNT || field >= MAX_TAGGED_ITER) return;
        const uint32_t family = lane_ % 3 == 0 ? 0 : 2;
        asc_store_dev(data_ + N_TIMING_COUNT_END + lane_ * TAGS_PER_CORE + family * MAX_TAGGED_ITER + field,
                      cycle);
    }
    __aicore__ void arrival_mark(uint32_t field) { arrival_store(field, asc_get_system_cycle()); }
    __aicore__ void diagnostic_mark(uint32_t field) {
#if DG_ARRIVAL_PROBE
        arrival_mark(field);
#endif
    }
    __aicore__ void diagnostic_once(uint32_t field) {
#if DG_ARRIVAL_PROBE
        if (data_ == nullptr || lane_ >= N_CORE_COUNT || field >= MAX_TAGGED_ITER) return;
        const uint64_t bit = uint64_t{1} << (field % 64);
        if (!(diagnostic_seen_[field / 64] & bit)) {
            diagnostic_seen_[field / 64] |= bit;
            arrival_mark(field);
        }
#endif
    }
    __aicore__ void diagnostic_block(uint32_t block, uint32_t field, bool first = false) {
        if (block < diagnostic::block_count && field < diagnostic::block_stride) {
            const auto slot = diagnostic::block_base + block * diagnostic::block_stride + field;
            if (first) diagnostic_once(slot); else diagnostic_mark(slot);
        }
    }
    // Record the exact generation of a reusable FIX credit without adding a fence.
    // Block-7 tag words are unused in the bounded BS32/64/128 diagnostic.
    __aicore__ void fix_credit_return(uint32_t stage, uint32_t sequence) {
#if DG_ARRIVAL_PROBE
        if (data_ == nullptr || lane_ >= N_CORE_COUNT || stage >= 2) return;
        fix_credit_cycle_[stage] = asc_get_system_cycle();
        fix_credit_sequence_[stage] = sequence;
#endif
    }
    __aicore__ void shared_credit_snapshot(uint32_t stage, uint32_t sequence) {
#if DG_ARRIVAL_PROBE
        if (data_ == nullptr || lane_ >= N_CORE_COUNT || stage >= 2 || shared_credit_recorded_) return;
        shared_credit_recorded_ = true;
        arrival_store(170, fix_credit_cycle_[stage]);
        arrival_store(171, fix_credit_sequence_[stage]); // 0 means initial credit; otherwise task sequence + 1.
        arrival_store(172, sequence + 1);
        arrival_store(173, stage + 1);
        arrival_mark(174);
        arrival_store(175, 1); // credit diagnostic schema
#endif
    }
    __aicore__ void start(FixedTiming type) {
        if (data_ != nullptr and lane_ < N_CORE_COUNT and static_cast<uint32_t>(type) < FIXED_TIMING_COUNT)
            write(type, false);
    }
    __aicore__ void end(FixedTiming type) {
        if (data_ != nullptr and lane_ < N_CORE_COUNT and static_cast<uint32_t>(type) < FIXED_TIMING_COUNT)
            write(type, true);
    }
    __aicore__ uint32_t begin(DynamicTimingType type) {
        if (data_ == nullptr or lane_ >= N_CORE_COUNT or static_cast<uint32_t>(type) >= DYNAMIC_TYPE_COUNT_ENUM)
            return MAX_DYNAMIC_ITER;
        const uint32_t index = counts_[type]++;
        if (index < MAX_DYNAMIC_ITER)
            write(FIXED_TIMING_COUNT + type * MAX_DYNAMIC_ITER + index, false);
        return index;
    }
    __aicore__ void finish(DynamicTimingType type, uint32_t index) {
        if (data_ != nullptr and lane_ < N_CORE_COUNT and static_cast<uint32_t>(type) < DYNAMIC_TYPE_COUNT_ENUM and index < MAX_DYNAMIC_ITER)
            write(FIXED_TIMING_COUNT + type * MAX_DYNAMIC_ITER + index, true);
    }
    __aicore__ void annotate(DynamicTimingType type, uint32_t index, uint32_t routed_tile) {
        const int family = type == AIV_DISPATCH_WAIT ? 0 : type == AIV_DISPATCH_SYNC ? 1 : type == AIC_GMM1_ISSUE ? 2 : -1;
        if (data_ != nullptr and lane_ < N_CORE_COUNT and index < MAX_TAGGED_ITER and family >= 0)
            asc_store_dev(data_ + N_TIMING_COUNT_END + lane_ * TAGS_PER_CORE + family * MAX_TAGGED_ITER + index,
                          (static_cast<int64_t>(routed_tile) + 1) * 2);
    }
    __aicore__ void observe_tag(DynamicTimingType type, uint32_t index, uint32_t block, bool shared = false) {
        if (data_ == nullptr or lane_ >= N_CORE_COUNT or index >= MAX_DYNAMIC_ITER)
            return;
        const uint32_t family = type == AIC_GMM1_WAIT ? 0 : type == AIC_GMM2_WAIT ? 1 : 2;
        asc_store_dev(data_ + OBS_TAG_BASE + ((lane_ / 3) * 3 + family) * MAX_DYNAMIC_ITER + index,
                      ((static_cast<int64_t>(block) + 1) << 1) | static_cast<int64_t>(shared));
    }
    // One record per nonempty visit. A mixed M-block may be visited twice.
    __aicore__ void complete(DynamicTimingType type, int64_t start, uint32_t block, uint32_t rows,
                             uint32_t n = 0, uint32_t pass = 0, uint32_t pairs = 0) {
        const int64_t end = static_cast<int64_t>(asc_get_system_cycle());
        if (data_ == nullptr or lane_ >= N_CORE_COUNT or (lane_ % 3 != 2 and !(lane_ % 3 == 1 and (type == AIV_SWIGLU_TILE or type == AIV_SHARED_SWIGLU_TILE))) or rows == 0)
            return;
        const uint32_t index = counts_[type]++;
        if (index >= MAX_DYNAMIC_ITER)
            return;
        const uint32_t slot = FIXED_TIMING_COUNT + type * MAX_DYNAMIC_ITER + index;
        auto pair = data_ + lane_ * COUNTERS_PER_CORE + 2 * slot;
        asc_store_dev(pair, start);
        asc_store_dev(pair + 1, end);
        // Keep field widths and family order in sync with timer.py.
        const uint32_t family = type == AIV_DISPATCH_BLOCK ? 0 : type == AIV_SWIGLU_TILE ? 1 :
                                type == AIV_SHARED_SWIGLU_TILE ? 2 : 3;
        const int64_t tag = block | (int64_t{n} << 24) | (int64_t{rows} << 40) |
                            (int64_t{pass} << 50) | (int64_t{pairs} << 52);
        const uint32_t tag_base = lane_ % 3 == 1 ? AIV0_WORK_TAG_BASE + ((lane_ / 3) * 2 + family - 1) * MAX_DYNAMIC_ITER
                                                : WORK_TAG_BASE + (lane_ / 3) * WORK_TAGS_PER_CORE + family * MAX_DYNAMIC_ITER;
        asc_store_dev(data_ + tag_base + index, tag);
    }
    __aicore__ void flush() {
        if (data_ == nullptr or lane_ >= N_CORE_COUNT)
            return;
        for (uint32_t i = 0; i < DYNAMIC_TYPE_COUNT_ENUM; ++i)
            asc_store_dev(data_ + N_TIMING_COUNTER + lane_ * DYNAMIC_ITER_PER_CORE + i,
                          static_cast<int64_t>(counts_[i]));
        // 主机在 kernel/stream 完成后读取；不为 timer 额外 drain。
        asc_store_dev(data_ + lane_ * COUNTERS_PER_CORE + VERSION_OFFSET, int64_t{TIMER_PROTOCOL_VERSION});
    }
};

template <>
class PipelineTimer<false> {
public:
    __aicore__ PipelineTimer(__gm__ int64_t*, uint32_t) {}
    __aicore__ void arrival_store(uint32_t, int64_t) {}
    __aicore__ void arrival_mark(uint32_t) {}
    __aicore__ void diagnostic_mark(uint32_t) {}
    __aicore__ void diagnostic_once(uint32_t) {}
    __aicore__ void diagnostic_block(uint32_t, uint32_t, bool = false) {}
    __aicore__ void fix_credit_return(uint32_t, uint32_t) {}
    __aicore__ void shared_credit_snapshot(uint32_t, uint32_t) {}
    __aicore__ void start(FixedTiming) {}
    __aicore__ void end(FixedTiming) {}
    __aicore__ uint32_t begin(DynamicTimingType) { return 0; }
    __aicore__ void finish(DynamicTimingType, uint32_t) {}
    __aicore__ void annotate(DynamicTimingType, uint32_t, uint32_t) {}
    __aicore__ void observe_tag(DynamicTimingType, uint32_t, uint32_t, bool = false) {}
    __aicore__ void flush() {}
};

template <bool Enabled>
struct TimerScope {
    PipelineTimer<Enabled>& timer;
    DynamicTimingType type;
    uint32_t index;
    __aicore__ TimerScope(PipelineTimer<Enabled>& timer, DynamicTimingType type)
        : timer(timer), type(type), index(timer.begin(type)) {}
    __aicore__ ~TimerScope() { timer.finish(type, index); }
};
}
