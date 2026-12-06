#pragma once

#include <algorithm>
#include <deep_gemm/common.hpp>

namespace deep_gemm {
using std::min;

template <typename T, typename U>
constexpr auto ceil_div(T value, U divisor) {
    return (value + divisor - 1) / divisor;
}
} // namespace deep_gemm

constexpr int DSB_DDR = 0;
inline void asc_sync_data_barrier(int) {}

template <typename T>
T asc_load_dev(const T* ptr) {
    return *ptr;
}
