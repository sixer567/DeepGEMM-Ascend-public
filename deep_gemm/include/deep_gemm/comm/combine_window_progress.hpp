#pragma once

#include <cstdint>

#if defined(__CCE__)
#define DG_COMBINE_AICORE __aicore__
#else
#define DG_COMBINE_AICORE
#endif

namespace deep_gemm::comm {

enum class CombineObservation : uint8_t { kSubmitted, kSourceSafe, kDestinationVisible };

enum class CombineProgressResult : uint8_t {
    kAccepted,
    kDuplicate,
    kStale,
    kFuture,
    kWrongBoundary,
    kInvalidOwner,
    kInvalidObservation,
    kNotSubmitted,
    kPending,
};

// 非低时延路径的完成合同；状态由单个聚合者维护，并不替代跨核同步或设备 fence。
// 区间统一用 routed blocks 的排他上界。空 owner 也须对本窗口明确作出三项贡献。
// caller 只在真实读取完成后记 SourceSafe，只在接收端可读得到证明后记 DestinationVisible。
template <uint32_t kNumOwners, uint32_t kWindowBlocks>
class CombineWindowProgress {
    static_assert(kNumOwners > 0 && kNumOwners <= 64);
    static_assert(kWindowBlocks > 0);
    static constexpr uint64_t kAllOwners = ~uint64_t{0} >> (64 - kNumOwners);

    uint32_t total_blocks_;
    uint32_t published_ = 0;
    uint64_t submitted_ = 0;
    uint64_t source_safe_ = 0;
    uint64_t destination_visible_ = 0;

    DG_COMBINE_AICORE constexpr CombineProgressResult check_window(uint32_t end) const {
        if (end <= published_)
            return CombineProgressResult::kStale;
        if (end > active_end())
            return CombineProgressResult::kFuture;
        if (end != active_end())
            return CombineProgressResult::kWrongBoundary;
        return CombineProgressResult::kAccepted;
    }

public:
    DG_COMBINE_AICORE constexpr explicit CombineWindowProgress(uint32_t total_blocks)
        : total_blocks_(total_blocks) {}

    DG_COMBINE_AICORE constexpr uint32_t active_end() const {
        const uint32_t remaining = total_blocks_ - published_;
        return published_ + (remaining < kWindowBlocks ? remaining : kWindowBlocks);
    }

    DG_COMBINE_AICORE constexpr uint32_t published_prefix() const { return published_; }
    DG_COMBINE_AICORE constexpr bool complete() const { return published_ == total_blocks_; }

    DG_COMBINE_AICORE constexpr uint32_t source_safe_prefix() const {
        return source_safe_ == kAllOwners ? active_end() : published_;
    }

    DG_COMBINE_AICORE constexpr uint32_t destination_visible_prefix() const {
        return destination_visible_ == kAllOwners ? active_end() : published_;
    }

    DG_COMBINE_AICORE constexpr bool can_reuse_ring_slot(uint32_t block_idx, uint32_t ring_blocks) const {
        return ring_blocks != 0 && block_idx < total_blocks_ &&
               (block_idx < ring_blocks || block_idx - ring_blocks < source_safe_prefix());
    }

    DG_COMBINE_AICORE constexpr CombineProgressResult observe(uint32_t end, uint32_t owner,
                                                               CombineObservation observation) {
        if (owner >= kNumOwners)
            return CombineProgressResult::kInvalidOwner;
        const auto window = check_window(end);
        if (window != CombineProgressResult::kAccepted)
            return window;

        const uint64_t bit = uint64_t{1} << owner;
        if (observation != CombineObservation::kSubmitted && (submitted_ & bit) == 0)
            return CombineProgressResult::kNotSubmitted;
        uint64_t* mask = nullptr;
        switch (observation) {
        case CombineObservation::kSubmitted: mask = &submitted_; break;
        case CombineObservation::kSourceSafe: mask = &source_safe_; break;
        case CombineObservation::kDestinationVisible: mask = &destination_visible_; break;
        default: return CombineProgressResult::kInvalidObservation;
        }
        if ((*mask & bit) != 0)
            return CombineProgressResult::kDuplicate;
        *mask |= bit;
        return CombineProgressResult::kAccepted;
    }

    DG_COMBINE_AICORE constexpr CombineProgressResult try_publish(uint32_t end) {
        const auto window = check_window(end);
        if (window != CombineProgressResult::kAccepted)
            return window;
        if (source_safe_ != kAllOwners || destination_visible_ != kAllOwners)
            return CombineProgressResult::kPending;
        published_ = end;
        submitted_ = source_safe_ = destination_visible_ = 0;
        return CombineProgressResult::kAccepted;
    }
};

} // namespace deep_gemm::comm

#undef DG_COMBINE_AICORE
