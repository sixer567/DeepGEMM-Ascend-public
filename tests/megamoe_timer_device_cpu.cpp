#include <cassert>
#include <cstdio>
#include <vector>
#include <deep_gemm/dispatch_pair.hpp>
#include <deep_gemm/mega_moe_timer_device.hpp>

using namespace deep_gemm::mega_moe;

int main() {
    // Allocate through lane 0's tags only. Stray sidecar stores to other lanes would be out of bounds.
    std::vector<int64_t> data(N_TIMING_COUNT_END + TAGS_PER_CORE);
    PipelineTimer<false> disabled(data.data(), 0);
    disabled.start(KERNEL_TIMING_IDX);
    disabled.finish(AIC_GMM1_ISSUE, disabled.begin(AIC_GMM1_ISSUE));
    disabled.annotate(AIV_DISPATCH_ISSUE, 0, 3, 2);
    disabled.end(KERNEL_TIMING_IDX);
    disabled.flush();
    PipelineTimer<true> null_timer(nullptr, 0);
    null_timer.start(KERNEL_TIMING_IDX);
    null_timer.finish(AIC_GMM1_ISSUE, null_timer.begin(AIC_GMM1_ISSUE));
    null_timer.annotate(AIV_DISPATCH_ISSUE, 0, 3, 2);
    null_timer.flush();
    assert(cycle == 0 && data[0] == 0 && data[VERSION_OFFSET] == 0 && data[N_TIMING_COUNT_END + MAX_TAGGED_ITER] == 0);

    PipelineTimer<true> timer(data.data(), 0);
    timer.start(KERNEL_TIMING_IDX);
    [] (auto& t) {
        TimerScope<true> scope(t, AIC_GMM1_ISSUE);
        return;  // Scope closes despite the early return.
    }(timer);
    const auto pair = timer.begin(AIV_DISPATCH_ISSUE);
    timer.finish(AIV_DISPATCH_ISSUE, pair);
    timer.annotate(AIV_DISPATCH_ISSUE, pair, 3, 2);
    timer.annotate(AIV_DISPATCH_ISSUE, MAX_TAGGED_ITER, 4, 2);
    timer.end(KERNEL_TIMING_IDX);
    timer.count_sentinel(true, true);
    timer.count_sentinel(true, false);
    timer.count_sentinel(false, false);
    timer.flush();
    assert(data[N_TIMING_COUNTER + DYNAMIC_TYPE_COUNT_ENUM] == 2);
    assert(data[N_TIMING_COUNTER + DYNAMIC_TYPE_COUNT_ENUM + 1] == 1);
    assert(data[N_TIMING_COUNTER + DYNAMIC_TYPE_COUNT_ENUM + 2] == 1);
    const auto gmm = 2 * (FIXED_TIMING_COUNT + AIC_GMM1_ISSUE * MAX_DYNAMIC_ITER);
    assert(data[0] < data[gmm] && data[gmm] < data[gmm + 1] && data[gmm + 1] < data[1]);
    assert(data[N_TIMING_COUNTER + AIC_GMM1_ISSUE] == 1);
    assert(data[N_TIMING_COUNT_END + MAX_TAGGED_ITER] == 9);
    assert(data[N_TIMING_COUNT_END + 2 * MAX_TAGGED_ITER] == 0);
    assert(data[VERSION_OFFSET] == TIMER_PROTOCOL_VERSION);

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
