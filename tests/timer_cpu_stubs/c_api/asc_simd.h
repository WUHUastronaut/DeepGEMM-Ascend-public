#pragma once
#include <cstdint>

#ifndef __aicore__
#define __aicore__
#endif
#ifndef __gm__
#define __gm__
#endif
#ifndef __ubuf__
#define __ubuf__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif

inline uint64_t cycle = 0;
inline auto asc_get_system_cycle() { return ++cycle; }

template <typename T, typename V>
inline void asc_store_dev(T* ptr, V value) {
    *ptr = static_cast<T>(value);
}
