#pragma once

#include <cstdint>

namespace deep_gemm::comm_scenarios {

inline constexpr uint32_t kPayloadOffset = 32768;
inline constexpr uint32_t kMaxBytes = 4 * 10240 * 2;
inline constexpr uint32_t kUBBytes = kPayloadOffset + kMaxBytes;
inline constexpr uint32_t kTraceWords = 10;

} // namespace deep_gemm::comm_scenarios
