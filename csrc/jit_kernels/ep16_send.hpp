#pragma once
#include "../jit/jit.hpp"

namespace deep_gemm::ep16_send {
template <bool Profile>
static auto compile() {
    return jit->compile("ep16_send", std::string(R"(
#include <deep_gemm/ep16_send.hpp>
static void __instantiate() {
    auto p = reinterpret_cast<void*>(&deep_gemm::ep16_send::run<)") +
        (Profile ? "true" : "false") + R"(>);
}
)");
}
} // namespace deep_gemm::ep16_send
