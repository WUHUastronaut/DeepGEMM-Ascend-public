#pragma once

#include "../jit/jit.hpp"
#include <deep_gemm/testing/comm_scenarios_layout.hpp>

namespace deep_gemm::comm_scenarios {

static void launch(void* buffer, int64_t* offsets, void* channels, int64_t* operations,
                   int64_t* bounds, uint32_t rank, uint32_t world, bool read, uint64_t pause_cycles, uint32_t row_bytes, int32_t six,
                   uint32_t num_owners, uint32_t builder, bool force_urma, int64_t* trace) {
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags.emplace_back("-std=c++17");
    const auto kernel = jit->compile("comm_scenarios", std::format(R"(
#include <deep_gemm/testing/comm_scenarios.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::comm_scenarios::run<{}, {}, {}>);
}}
)", world, read ? "true" : "false", builder), options);
    // SIMT UB pointers need an explicit window covering the test kernel's scratch regions.
    jit->launch(kernel, {.stream = get_current_npu_stream(), .num_blocks = num_owners, .num_ubuf_bytes = kUBBytes},
                buffer, offsets, channels, operations, bounds, rank, pause_cycles, row_bytes, six, num_owners, trace, force_urma);
}

} // namespace deep_gemm::comm_scenarios
