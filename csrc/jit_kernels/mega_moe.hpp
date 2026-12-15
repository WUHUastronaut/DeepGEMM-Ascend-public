#pragma once

#include <torch/types.h>
#include <functional>
#include <cstdlib>
#include <string_view>

#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/mega_moe_timer.hpp>

#include "../jit/jit.hpp"

namespace deep_gemm {

struct MegaMoEArgs {
    const mega_moe::layout::Workspace& workspace;

    mega_moe::layout::SymBuffer sym_buffer;
    const torch::Tensor& y;
    int32_t* cumulative_local_expert_recv_stats;
    mega_moe::layout::Weights weights;
    uint32_t num_tokens;
    float activation_clamp;
    void* rms_weight;
    float rms_eps;
    std::optional<bool> low_latency;
    int64_t* timer;
    void* urma_channels = nullptr;
    int32_t* urma_rows = nullptr;
    std::function<void()> before_launch;
};

static void launch_mega_moe(const MegaMoEArgs& args) {
    const auto& workspace = args.workspace;
    const auto& config = workspace.config;
    const auto num_local_experts = config.num_experts / config.num_ranks;
    bool is_low_latency = false;
    if (args.low_latency.has_value()) {
        is_low_latency = args.low_latency.value();
        if (is_low_latency)
            DJ_HOST_ASSERT(args.num_tokens <= mega_moe::layout::kNumFastSrcSlotsPerExpert);
    } else {
        // Derive a cross-rank-consistent default from registered capacity.
        const auto num_expected_m_blocks = num_local_experts *
            ceil_div(uint64_t{config.num_max_tokens_per_rank} * config.num_topk,
                     uint64_t{num_local_experts} * mega_moe::layout::BLOCK_M);
        is_low_latency = num_local_experts <= mega_moe::layout::kNumCompletionMBlocks and
                         num_expected_m_blocks <= mega_moe::layout::kNumCompletionMBlocks;
    }
    const bool interleave_nz = is_low_latency and args.num_tokens <= 32;
    // A single process must keep the same protocol across buffer leases/views.
    static const int dispatch_variant = [] {
        const char* value = std::getenv("DG_DISPATCH_VARIANT");
        const std::string_view mode = value ? value : "baseline";
        DJ_HOST_ASSERT(mode == "baseline" || mode == "inline" || mode == "so",
                       "DG_DISPATCH_VARIANT must be baseline, inline or so");
        return mode == "so" ? 2 : mode == "inline" ? 1 : 0;
    }();
    if (dispatch_variant != 0) {
        DJ_HOST_ASSERT(workspace.dispatch_urma_write && args.urma_channels && is_low_latency &&
                       config.pod_union_sync == mega_moe::layout::PodUnionSync::kOff &&
                       config.num_ranks == 64 && config.num_experts == 384 && config.num_topk == 6 &&
                       config.hidden == 5120 && config.intermediate_hidden == 2304 &&
                       workspace.dispatch_storage.hidden == config.hidden &&
                       mega_moe::layout::return_batch_width(args.num_tokens) == 1,
                       "Two-phase Dispatch requires EP64 E384 K6 H5120 I2304, URMA LL V0, unpacked Combine");
    }
    const auto code = std::format(R"(
#define DEEP_GEMM_DISPATCH_VARIANT {}
#define DEEP_GEMM_COMBINE_URMA {}
#define DEEP_GEMM_PACKED_COMBINE {}
#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}

)",
        dispatch_variant,
        args.urma_channels != nullptr ? 1 : 0,
        args.urma_channels && mega_moe::layout::return_batch_width(args.num_tokens) > 1 ? 1 : 0,
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr, args.timer != nullptr, static_cast<uint32_t>(config.pod_union_sync),
        interleave_nz, workspace.dispatch_urma_write,
        workspace.dispatch_storage.base, workspace.dispatch_storage.capacity,
        workspace.dispatch_storage.experts, workspace.dispatch_storage.hidden);
    deep_jit::ascend::CompilerOptions options;
    // CANN 9.3 的 Hcomm 设备头在 Bisheng C++20 下与系统 libstdc++ 冲突。
    if (args.urma_channels != nullptr)
        options.extra_bisheng_flags.emplace_back("-std=c++17");
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe", code, options);
        return;
    }
    const auto kernel = jit->compile("mega_moe", code, options);

    // 编译完成后排队时钟对齐，紧接融合 kernel。
    if (args.before_launch)
        args.before_launch();
    const auto stream = get_current_npu_stream();
    if (args.urma_channels != nullptr) {
        jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                    args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                    args.sym_buffer, args.rms_weight, args.rms_eps, args.timer, args.urma_channels, args.urma_rows);
        return;
    }
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens, args.activation_clamp,
                args.sym_buffer, args.rms_weight, args.rms_eps, args.timer);
}

} // namespace deep_gemm
