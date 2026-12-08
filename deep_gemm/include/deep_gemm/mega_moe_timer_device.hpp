#pragma once
#include <cstdint>
#include <c_api/asc_simd.h>
#include <deep_gemm/mega_moe_timer.hpp>

namespace deep_gemm::mega_moe {
using namespace AscendTimer;

template <bool Enabled>
class PipelineTimer {
    __gm__ int64_t* data_;
    uint32_t lane_;
    // Sentinel counts occupy three unused words of the existing per-lane count stride.
    enum { kSpecTry = DYNAMIC_TYPE_COUNT_ENUM, kSpecHit, kCoarseHitFullMiss, kCountEnd };
    static_assert(kCountEnd <= DYNAMIC_ITER_PER_CORE);
    uint32_t counts_[kCountEnd]{};

    __aicore__ void write(uint32_t slot, bool end) {
        asc_store_dev(data_ + lane_ * COUNTERS_PER_CORE + 2 * slot + end,
                      static_cast<int64_t>(asc_get_system_cycle()));
    }

public:
    __aicore__ PipelineTimer(__gm__ int64_t* data, uint32_t lane) : data_(data), lane_(lane) {}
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
    __aicore__ void annotate(DynamicTimingType type, uint32_t index, uint32_t routed_tile, uint32_t rows = 1) {
        // Keep these four offsets in the same order as TAG_FAMILIES in timer.py.
        const int family = type == AIV_DISPATCH_WAIT ? 0 : type == AIV_DISPATCH_ISSUE ? 1 :
            type == AIV_DISPATCH_SYNC ? 2 : type == AIC_GMM1_ISSUE ? 3 : -1;
        if (data_ != nullptr and lane_ < N_CORE_COUNT and index < MAX_TAGGED_ITER and family >= 0)
            asc_store_dev(data_ + N_TIMING_COUNT_END + lane_ * TAGS_PER_CORE + family * MAX_TAGGED_ITER + index,
                          (static_cast<int64_t>(routed_tile) + 1) * 2 + (rows - 1));
    }
    __aicore__ void count_sentinel(bool direct, bool hit) {
        counts_[kSpecTry] += direct;
        counts_[kSpecHit] += direct and hit;
        counts_[kCoarseHitFullMiss] += not direct and not hit;
    }
    __aicore__ void flush() {
        if (data_ == nullptr or lane_ >= N_CORE_COUNT)
            return;
        for (uint32_t i = 0; i < kCountEnd; ++i)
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
    __aicore__ void start(FixedTiming) {}
    __aicore__ void end(FixedTiming) {}
    __aicore__ uint32_t begin(DynamicTimingType) { return 0; }
    __aicore__ void finish(DynamicTimingType, uint32_t) {}
    __aicore__ void annotate(DynamicTimingType, uint32_t, uint32_t, uint32_t = 1) {}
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
