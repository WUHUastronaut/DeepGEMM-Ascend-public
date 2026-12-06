#pragma once

#include <algorithm>
#include <cstring>
#include <c_api/asc_simd.h>
#include <deep_gemm/common.hpp>

namespace deep_gemm {
using std::min;
using std::max;

template <typename T, typename U>
constexpr auto ceil_div(T value, U divisor) {
    return (value + divisor - 1) / divisor;
}

enum pipe_t { PIPE_S, PIPE_V, PIPE_M, PIPE_MTE1, PIPE_MTE2, PIPE_MTE3, PIPE_FIX };
using event_t = uint32_t;

template <pipe_t kSrc, pipe_t kDst>
struct PipeEvent {
    uint32_t base;
};

template <pipe_t kSrc, pipe_t kDst, uint32_t kNumStages = 1>
inline void notify(PipeEvent<kSrc, kDst>, uint32_t = 0) {}

template <pipe_t kSrc, pipe_t kDst, uint32_t kNumStages = 1>
inline void wait(PipeEvent<kSrc, kDst>, uint32_t = 0) {}

template <typename elem_t>
struct ub_ptr {
    uintptr_t addr;
    const uint64_t shape_m, shape_n;
    using dtype_t = elem_t;

    constexpr ub_ptr(uint64_t shape_m, uint64_t shape_n, uintptr_t addr = 0) :
        addr(addr), shape_m(shape_m), shape_n(shape_n) {}

    template <typename dst_dtype_t = dtype_t>
    dst_dtype_t* ptr() const {
        return reinterpret_cast<dst_dtype_t*>(addr);
    }

    constexpr uint64_t size_per_stage() const { return shape_m * shape_n * sizeof(dtype_t); }
    constexpr uintptr_t offset(uint32_t n) const { return addr + n * size_per_stage(); }
    constexpr ub_ptr operator[](uint32_t i) const { return ub_ptr(shape_m, shape_n, offset(i)); }
};

template <uint32_t kNumBatch = 1, typename T>
inline void copy_gm_to_ub(
    ub_ptr<T> dst, T* src,
    uint32_t n_rows, uint32_t n_cols_bytes,
    uint64_t src_stride_bytes, uint32_t dst_stride_bytes,
    asc_load_l2_cache_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
    uint8_t right_padding = 0,
    bool enable_constant_pad = false
) {
    auto* d = reinterpret_cast<uint8_t*>(dst.ptr());
    const auto* s = reinterpret_cast<const uint8_t*>(src);
    for (uint32_t r = 0; r < n_rows; ++r) {
        std::memcpy(d + r * dst_stride_bytes, s + r * src_stride_bytes, n_cols_bytes);
        if (enable_constant_pad && right_padding > 0)
            std::memset(d + r * dst_stride_bytes + n_cols_bytes, 0, right_padding * sizeof(T));
    }
}
} // namespace deep_gemm

constexpr int DSB_DDR = 0;
constexpr int DSB_UB = 1;
inline void asc_sync_data_barrier(int) {}

template <typename T>
T asc_load_dev(const T* ptr) {
    return *ptr;
}

template <typename Dst, typename Src>
inline void asc_copy_ub2gm_align(Dst* dst, Src* src, uint64_t n_burst, uint64_t len_burst,
                                 deep_gemm::asc_store_l2_cache_mode, uint64_t dst_stride, uint64_t src_stride) {
    auto* d = reinterpret_cast<uint8_t*>(dst);
    const auto* s = reinterpret_cast<const uint8_t*>(src);
    for (uint64_t i = 0; i < n_burst; ++i)
        std::memcpy(d + i * dst_stride, s + i * src_stride, len_burst);
}
