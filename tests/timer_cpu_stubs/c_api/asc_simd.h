#pragma once
#include <cstdint>

#define __aicore__
#define __gm__

inline uint64_t cycle = 0;
inline auto asc_get_system_cycle() { return ++cycle; }
inline void asc_store_dev(int64_t* ptr, int64_t value) { *ptr = value; }
