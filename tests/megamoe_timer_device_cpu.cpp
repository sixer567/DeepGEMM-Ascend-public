#include <cassert>
#include <cstdio>
#include <vector>
#include <deep_gemm/dispatch_pair.hpp>
#include <deep_gemm/mega_moe_timer_device.hpp>

using namespace deep_gemm::mega_moe;

int main() {
    // Allocate through the first core group's observation tags.
    std::vector<int64_t> data(OBS_TAG_BASE + 3 * MAX_DYNAMIC_ITER);
    PipelineTimer<false> disabled(data.data(), 0);
    disabled.start(KERNEL_TIMING_IDX);
    disabled.finish(AIC_GMM1_ISSUE, disabled.begin(AIC_GMM1_ISSUE));
    disabled.annotate(AIV_DISPATCH_SYNC, 0, 3);
    disabled.end(KERNEL_TIMING_IDX);
    disabled.flush();
    PipelineTimer<true> null_timer(nullptr, 0);
    null_timer.start(KERNEL_TIMING_IDX);
    null_timer.finish(AIC_GMM1_ISSUE, null_timer.begin(AIC_GMM1_ISSUE));
    null_timer.annotate(AIV_DISPATCH_SYNC, 0, 3);
    null_timer.flush();
    assert(cycle == 0 && data[0] == 0 && data[VERSION_OFFSET] == 0 && data[N_TIMING_COUNT_END + MAX_TAGGED_ITER] == 0);

    PipelineTimer<true> timer(data.data(), 0);
    timer.start(KERNEL_TIMING_IDX);
    [] (auto& t) {
        TimerScope<true> scope(t, AIC_GMM1_ISSUE);
        return;  // Scope closes despite the early return.
    }(timer);
    timer.annotate(AIC_GMM1_ISSUE, 0, 3);
    timer.annotate(AIC_GMM1_ISSUE, MAX_TAGGED_ITER, 4);
    timer.observe_tag(AIC_GMM2_WAIT, 2, 7, true);
    assert(data[OBS_TAG_BASE + MAX_DYNAMIC_ITER + 2] == 17);
    timer.end(KERNEL_TIMING_IDX);
    timer.flush();
    const auto gmm = 2 * (FIXED_TIMING_COUNT + AIC_GMM1_ISSUE * MAX_DYNAMIC_ITER);
    assert(data[0] < data[gmm] && data[gmm] < data[gmm + 1] && data[gmm + 1] < data[1]);
    assert(data[N_TIMING_COUNTER + AIC_GMM1_ISSUE] == 1);
    assert(data[N_TIMING_COUNT_END + 2 * MAX_TAGGED_ITER] == 8);
    assert(data[N_TIMING_COUNT_END + TAGS_PER_CORE] == 0);
    assert(data[VERSION_OFFSET] == TIMER_PROTOCOL_VERSION);

    PipelineTimer<true> sender(data.data(), 2);
    sender.complete(AIV_DISPATCH_BLOCK, cycle, 3, 0);
    sender.complete(AIV_DISPATCH_BLOCK, cycle, 3, 8, 0, 1, 2);
    sender.complete(AIV_SWIGLU_TILE, cycle, 5, 256, 17);
    sender.complete(AIV_COMBINE_BLOCK, cycle, 3, 4, 0, 1);
    sender.complete(AIV_COMBINE_BLOCK, cycle, 3, 4, 0, 2);
    sender.observe_tag(AIV_COMBINE_MTE_PREFIX, 1, 16);
    assert(data[OBS_TAG_BASE + 2 * MAX_DYNAMIC_ITER + 1] == 34);
    sender.record_interval(AIV_COMBINE_MTE2_ISSUE, 100, 130);
    sender.record_interval(AIV_COMBINE_MTE3_ISSUE, 150, 300);
    sender.flush();
    const auto counts = N_TIMING_COUNTER + 2 * DYNAMIC_ITER_PER_CORE;
    for (auto type : {AIV_COMBINE_MTE2_ISSUE, AIV_COMBINE_MTE3_ISSUE}) {
        const auto pos = 2 * COUNTERS_PER_CORE + 2 * (FIXED_TIMING_COUNT + type * MAX_DYNAMIC_ITER);
        assert(data[counts + type] == 1);
        assert(data[pos] == (type == AIV_COMBINE_MTE2_ISSUE ? 100 : 150));
        assert(data[pos + 1] == (type == AIV_COMBINE_MTE2_ISSUE ? 130 : 300));
    }
    assert(data[counts + AIV_DISPATCH_BLOCK] == 1 && data[counts + AIV_COMBINE_BLOCK] == 2);
    assert(data[WORK_TAG_BASE] == (3LL | (8LL << 40) | (1LL << 50) | (2LL << 52)));
    assert(data[WORK_TAG_BASE + MAX_DYNAMIC_ITER] == (5LL | (17LL << 24) | (256LL << 40)));
    const auto combine = WORK_TAG_BASE + 3 * MAX_DYNAMIC_ITER;
    assert(data[combine] == (3LL | (4LL << 40) | (1LL << 50)));
    assert(data[combine + 1] == (3LL | (4LL << 40) | (2LL << 50)));

    PipelineTimer<true> second(data.data(), 0);
    for (int i = 0; i <= MAX_DYNAMIC_ITER; ++i)
        second.finish(AIC_GMM1_ISSUE, second.begin(AIC_GMM1_ISSUE));
    const auto next_family = gmm + MAX_DYNAMIC_ITER * 2;
    second.flush();
    assert(data[next_family] == 0);
    assert(data[N_TIMING_COUNTER + AIC_GMM1_ISSUE] == MAX_DYNAMIC_ITER + 1);

    PipelineTimer<true> empty(data.data(), 0);
    empty.flush();
    assert(data[N_TIMING_COUNTER + AIC_GMM1_ISSUE] == 0);

    // Tail row, adjacent UB slots, same-peer bounds and directional DMA stride.
    assert(dispatch_pair_room(0, 33, 32, 0, 3));
    assert(dispatch_pair_room(1, 34, 32, 1, 3));
    assert(!dispatch_pair_room(0, 32, 32, 0, 3));
    assert(!dispatch_pair_room(0, 33, 32, 2, 3));
    assert(!dispatch_pair_room(1, 0, 32, 0, 3));
    assert(dispatch_pair_same_peer(7, 7, 10) && !dispatch_pair_same_peer(10, 7, 10));
    assert(!dispatch_pair_same_peer(0, 7, 10));
    assert(dispatch_pair_stride(10, 42, 32) == 32);
    assert(!dispatch_pair_stride(10, 43, 32) && !dispatch_pair_stride(10, 9, 32));
    assert(!dispatch_pair_stride(10, 10, 32));
    std::printf("%d %d\n", TIMER_PROTOCOL_VERSION, TOTAL_BUFFER_SIZE);
}
