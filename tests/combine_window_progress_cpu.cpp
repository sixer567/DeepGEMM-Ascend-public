#include <deep_gemm/comm/combine_window_progress.hpp>

#include <cassert>
#include <cstdint>
#include <initializer_list>

using deep_gemm::comm::CombineObservation;
using deep_gemm::comm::CombineProgressResult;
using deep_gemm::comm::CombineWindowProgress;
using Obs = CombineObservation;
using Res = CombineProgressResult;

static void test_distinct_source_and_destination() {
    CombineWindowProgress<3, 4> progress{9};
    constexpr uint32_t ring = 4;
    assert(progress.can_reuse_ring_slot(3, ring));
    assert(!progress.can_reuse_ring_slot(4, ring));
    assert(!progress.can_reuse_ring_slot(0, 0));
    assert(progress.observe(4, 0, Obs::kSourceSafe) == Res::kNotSubmitted);
    assert(progress.observe(4, 0, Obs::kDestinationVisible) == Res::kNotSubmitted);

    for (uint32_t owner = 0; owner < 3; ++owner)
        assert(progress.observe(4, owner, Obs::kSubmitted) == Res::kAccepted);
    assert(progress.source_safe_prefix() == 0);
    assert(progress.destination_visible_prefix() == 0);
    assert(!progress.can_reuse_ring_slot(4, ring));
    assert(progress.try_publish(4) == Res::kPending);

    for (uint32_t owner = 0; owner < 2; ++owner) {
        assert(progress.observe(4, owner, Obs::kSourceSafe) == Res::kAccepted);
        assert(progress.observe(4, owner, Obs::kDestinationVisible) == Res::kAccepted);
    }
    // Empty owner 2 cannot be skipped or replaced by an owner reporting twice.
    assert(progress.observe(4, 1, Obs::kSourceSafe) == Res::kDuplicate);
    assert(progress.observe(4, 1, Obs::kDestinationVisible) == Res::kDuplicate);
    assert(!progress.can_reuse_ring_slot(4, ring));
    assert(progress.try_publish(4) == Res::kPending);

    assert(progress.observe(4, 2, Obs::kSourceSafe) == Res::kAccepted);
    assert(progress.source_safe_prefix() == 4);
    assert(progress.destination_visible_prefix() == 0);
    assert(progress.can_reuse_ring_slot(4, ring));
    assert(progress.can_reuse_ring_slot(7, ring));
    assert(!progress.can_reuse_ring_slot(8, ring));
    assert(progress.try_publish(4) == Res::kPending);
    assert(progress.observe(8, 0, Obs::kSubmitted) == Res::kFuture);
    assert(progress.observe(4, 2, Obs::kDestinationVisible) == Res::kAccepted);
    assert(progress.published_prefix() == 0);
    assert(progress.try_publish(4) == Res::kAccepted);
    assert(progress.published_prefix() == 4);
    assert(progress.try_publish(4) == Res::kStale);
    assert(progress.observe(4, 0, Obs::kSourceSafe) == Res::kStale);
}

static void test_visible_before_source_with_wrapping_and_tail() {
    CombineWindowProgress<1, 4> progress{10};
    assert(progress.observe(2, 0, Obs::kSubmitted) == Res::kWrongBoundary);
    assert(progress.observe(4, 1, Obs::kSubmitted) == Res::kInvalidOwner);
    for (uint32_t end : {4u, 8u, 10u}) {
        const uint32_t previous = progress.published_prefix();
        assert(progress.active_end() == end);
        assert(progress.observe(end, 0, Obs::kSubmitted) == Res::kAccepted);
        assert(progress.observe(end, 0, Obs::kSubmitted) == Res::kDuplicate);
        assert(progress.observe(end, 0, Obs::kDestinationVisible) == Res::kAccepted);
        assert(progress.destination_visible_prefix() == end);
        assert(progress.source_safe_prefix() == previous);
        assert(progress.try_publish(end) == Res::kPending);
        if (previous + 4 < 10)
            assert(!progress.can_reuse_ring_slot(previous + 4, 4));
        assert(progress.observe(end, 0, Obs::kSourceSafe) == Res::kAccepted);
        if (previous + 4 < 10)
            assert(progress.can_reuse_ring_slot(previous + 4, 4));
        assert(progress.try_publish(end) == Res::kAccepted);
    }
    assert(progress.complete());
    assert(progress.try_publish(11) == Res::kFuture);
    assert(!progress.can_reuse_ring_slot(10, 4));
}

static void test_empty_and_owner_mask_boundaries() {
    constexpr CombineWindowProgress<1, 16> empty{0};
    static_assert(empty.complete() && empty.active_end() == 0);
    static_assert(!empty.can_reuse_ring_slot(0, 16));

    CombineWindowProgress<64, UINT32_MAX - 1> progress{UINT32_MAX};
    for (const uint32_t end : {UINT32_MAX - 1, UINT32_MAX}) {
        assert(progress.active_end() == end);
        for (uint32_t owner = 0; owner < 64; ++owner) {
            assert(progress.observe(end, owner, Obs::kSubmitted) == Res::kAccepted);
            assert(progress.observe(end, owner, Obs::kSourceSafe) == Res::kAccepted);
            assert(progress.observe(end, owner, Obs::kDestinationVisible) == Res::kAccepted);
        }
        assert(progress.try_publish(end) == Res::kAccepted);
    }
    assert(progress.complete());
}

int main() {
    test_distinct_source_and_destination();
    test_visible_before_source_with_wrapping_and_tail();
    test_empty_and_owner_mask_boundaries();
}
