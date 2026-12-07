#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/comm/mega_moe.hpp>
#include <deep_gemm/dispatch_pair.hpp>
#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/mega_moe_timer_device.hpp>
#include <deep_gemm/scheduler/mega_moe.hpp>
#include <deep_gemm/simd/mega_moe.hpp>

#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>

#if DEEP_GEMM_COMBINE_URMA
#include <deep_gemm/comm/urma.hpp>
#endif

namespace deep_gemm::mega_moe {

using layout::BLOCK_M;
using layout::BLOCK_N;
using layout::kNumCompletionMBlocks;

// Fixed L1 blocks; choose the MAD shape from each task's actual rows.
constexpr uint32_t kNumL0Stages = 2;
constexpr uint32_t BLOCK_K = L0ASizeBytes / BLOCK_M;

template <uint32_t kMadM>
struct MMAConfig {
    static constexpr uint32_t MAD_M = kMadM;
    static constexpr uint32_t MAD_K = L0ASizeBytes / kNumL0Stages / MAD_M;
    static constexpr uint32_t MAD_N = (L0BSizeBytes / kNumL0Stages / MAD_K) < 128u ? (L0BSizeBytes / kNumL0Stages / MAD_K) : 128u;
    static_assert(MAD_M == 128 or MAD_M == BLOCK_M);
    static_assert(BLOCK_K % MAD_K == 0 and BLOCK_N % MAD_N == 0);
    static_assert(MAD_M * BLOCK_N * sizeof(float) <= L0CSizeBytes);
};

// Both shapes use two 32-KiB slots per operand, so their reuse credits remain valid.
constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0Full{0};
constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0Empty{0};

// AIC layout (KiB); shared and routed B occupy the same L1 region
// Memory  Region       Offset  Stages x size
// L1      A                 0      3 x 64
//         routed B        192      3 x 64
//         shared B        192      3 x 64
//         A SF            384      4 x 16
//         B SF            448      4 x 16
// L0A     A                 0      2 x 32
// L0B     B                 0      2 x 32
// L0C     FP32 accum        0      2 x 64 (M128), 1 x 256 (M256)

// Shared B uses A's ready/free credits on the same pipes.
constexpr uint32_t kNumL1AStages = 3, kNumL1BStages = kNumL1AStages, kNumSFStages = 4;
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1AFull{0}, kSFFull{kNumL1AStages};
constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1AEmpty{0}, kSFEmpty{kNumL1AStages};
static_assert(kNumL1AStages + kNumSFStages <= 8);
// AIC/AIV0 L1B: MTE3 -> MTE1 full, MTE1 -> MTE3 empty, flags 0–2
constexpr IntraBlockEvent<0> kL1BFull{0}, kL1BEmpty{0};

// AIV0: FP4 0–3, full-tile NZ 0–1
constexpr uint32_t kNumFP4Stages = 4;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kFP4Full{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kFP4Empty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kNZFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kNZEmpty{0};

// AIV0 metadata: V -> S completion, then S -> AIC S flag 2 (reused by routed L1B)
constexpr uint32_t kCombinePushRetiredID = 13, kPayloadRetiredID = 14;
constexpr PipeEvent<PIPE_V, PIPE_S> kMetadataDone{0};
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kOffsetsFull{0};
constexpr IntraBlockEvent<0> kMetadataFull{2};

// AIV1: two 128-row epilogue buffers per Linear1 M-block
constexpr uint32_t kNumEpilogueStages = 2;
constexpr uint32_t STORE_BLOCK_M = BLOCK_M / kNumEpilogueStages;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kTopkFull{1};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kTopkEmpty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kQuantFull{0};
// AIC/AIV1 Linear1: FIX -> V full, MTE3 -> FIX empty
constexpr IntraBlockEvent<1> kLinear1Full{0}, kLinear1Empty{0};
// AIC/AIV1 Linear2: FIX -> MTE3 full, MTE3 -> FIX empty
constexpr IntraBlockEvent<1> kLinear2Full{kNumEpilogueStages}, kLinear2Empty{kNumEpilogueStages};

// AIV1: pull events 0–2; push is limited by UB capacity and 32 BufferIDs, or 3 with early reduction
constexpr uint32_t kNumPullStages = 3;
constexpr uint32_t kNumCommRowsPerStep = 2;
constexpr uint32_t kNumPushStages = 32, kNumPushStagesWithEarlyReduce = 3;
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kPullFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kPullEmpty{0};
// Peer-offset loads consumed by Scalar
constexpr PipeEvent<PIPE_MTE2, PIPE_S> kPeerOffsetsFull{0};

// AIV0/AIV1: reduce events 5–7, UB reuse, and output completion
constexpr uint32_t kNumReduceStages = 2, kMaxReduceStages = 3;
static_assert(kNumPullStages + kMaxReduceStages <= kNumPipeEvents);
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kReduceFull{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kReduceOutputFull{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kReduceEmpty{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kReduceInputsEmpty{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kOutputRowEmpty{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kEarlyReduceReadsDone{4};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kCommDone{3};
constexpr PipeEvent<PIPE_V, PIPE_S> kSentinelCheckDone{1};
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kSentinelProbeFull{4};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kSentinelTileReady{4};
// Both AIVs notify AIC when their local workspace reads have retired
constexpr uint32_t kCleanupReadyID = 4;

// Sentinel polling UB scratch (per-512B trailing 32B marks) and two-phase backoff bounds
constexpr uint32_t kSentinelStrideBytes = static_cast<uint32_t>(layout::kNumBufferAlignmentBytes);
constexpr uint32_t kSentinelMarkBytes = kDataBlockBytes;
constexpr uint32_t kSentinelMarkOffsetBytes = kSentinelStrideBytes - kSentinelMarkBytes;
constexpr uint32_t kSentinelTileBytes = static_cast<uint32_t>(sizeof(vector_uint32_t));
constexpr uint32_t kSentinelResultBytes = static_cast<uint32_t>(sizeof(vector_uint32_t));
constexpr uint32_t kSentinelPendingWindow = 16u;
constexpr uint32_t kSentinelMaxProbeBatch = 8u;
constexpr uint64_t kSentinelQuietBackoffCycles = 512u;
constexpr uint64_t kSentinelBackoffMinCycles = 32u;
constexpr uint64_t kSentinelBackoffInitCycles = 32u;
constexpr uint64_t kSentinelBackoffMaxCycles = 64u;
constexpr uint32_t kCtrlFloatOverflowModeBit = 60u;

template <const auto& kWorkspace>
__aicore__ constexpr uint32_t sentinel_scratch_bytes() {
    if constexpr (not kWorkspace.config.combine_sentinel)
        return 0;
    return kSentinelTileBytes + kSentinelResultBytes;
}

// CANN 9.2 forwards mode 12 but does not name write-through-share in its C API enum
constexpr auto kWriteThroughShare = static_cast<asc_store_l2_cache_mode>(12);

template <const auto& kWorkspace>
struct CombineReduceState {
    static constexpr uint32_t kNumBitsPerWord = sizeof(uint32_t) * 8;

    // Resume at a channel boundary
    uint32_t token_idx, channel_idx = 0, stage_idx = 0;
    uint32_t num_remaining_tokens;

    bool shared_output_ready = false;
    uint32_t blocking_rank_idx = 0;
    uint32_t last_sentinel_hits = 0;
    uint64_t combine_ready_prefix[kWorkspace.config.num_ranks]{};

    // One bit per owned token, strided by the AIV count
    uint32_t reduced_token_mask[ceil_div(kWorkspace.config.num_max_tokens_per_rank, kNumAIVs * kNumBitsPerWord)]{};
};

// Use the remaining UB for reduce stages, rounded down to whole vectors
template <const auto& kWorkspace, bool kRMSNorm, typename rmsnorm_type, bool kFinalCombine = false>
__aicore__ constexpr auto make_reduce_buffer(uint32_t addr = 0, uint32_t end_addr = UBSizeBytes) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kNumInputs = kConfig.num_topk + (kConfig.num_shared_experts > 0);
    // Extra FP32 OFF output storage in BF16 row units
    constexpr uint32_t kNumOutputBF16Rows = not kRMSNorm and std::is_same_v<rmsnorm_type, float> ? sizeof(rmsnorm_type) / sizeof(bfloat16_t) : 0;
    constexpr uint32_t kNumBF16Rows = kNumInputs + kNumOutputBF16Rows;
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    constexpr uint32_t kReservedBytes = kRMSNorm ? (1 + kFinalCombine) * kConfig.hidden * sizeof(rmsnorm_type) + sizeof(vector_float) : 0;
    const uint32_t num_available_bytes = addr + kReservedBytes <= end_addr ? end_addr - addr - kReservedBytes : 0;
    const uint32_t num_channels = num_available_bytes / (kNumReduceStages * kNumBF16Rows * sizeof(bfloat16_t)) /
        kNumChannelsPerVector * kNumChannelsPerVector;
    return ub_ptr<bfloat16_t>(kNumBF16Rows, kConfig.hidden < num_channels ? kConfig.hidden : num_channels, addr);
}

template <const auto& kWorkspace, typename rmsnorm_type>
__aicore__ constexpr uint32_t sentinel_probe_batch_tokens() {
    if constexpr (not kWorkspace.config.combine_sentinel)
        return 0;
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
    constexpr uint32_t kNumBlocks = kRowBytes / kSentinelStrideBytes;
    constexpr uint32_t kTokenMarksBytes = aligned(kConfig.num_topk * kNumBlocks * kSentinelMarkBytes,
                                                  static_cast<uint32_t>(sizeof(vector_uint32_t)));
    constexpr uint32_t kMaxResultTokens = kConfig.num_topk > 0 ?
        static_cast<uint32_t>(kSentinelResultBytes / sizeof(uint32_t)) / kConfig.num_topk : 0u;
    constexpr uint32_t kScratchBytes = sentinel_scratch_bytes<kWorkspace>();
    constexpr uint32_t kStageBytes = make_reduce_buffer<kWorkspace, false, rmsnorm_type, true>(kScratchBytes, UBSizeBytes).size_per_stage();
    constexpr uint32_t kBaseStages = (UBSizeBytes - kScratchBytes) / kStageBytes;
    constexpr uint32_t kTargetStages = kBaseStages < kMaxReduceStages ? kBaseStages : kMaxReduceStages;
    constexpr uint32_t kProbeBudget = UBSizeBytes > kScratchBytes + kTargetStages * kStageBytes ?
        UBSizeBytes - kScratchBytes - kTargetStages * kStageBytes : 0u;
    constexpr uint32_t kRawBatch = kTokenMarksBytes > 0 ? kProbeBudget / kTokenMarksBytes : 0u;
    constexpr uint32_t kCappedResult = kRawBatch < kMaxResultTokens ? kRawBatch : kMaxResultTokens;
    return kCappedResult < kSentinelMaxProbeBatch ? kCappedResult : kSentinelMaxProbeBatch;
}

template <const auto& kWorkspace, typename rmsnorm_type>
__aicore__ constexpr uint32_t sentinel_reduce_start_addr() {
    if constexpr (not kWorkspace.config.combine_sentinel)
        return 0;
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
    constexpr uint32_t kNumBlocks = kRowBytes / kSentinelStrideBytes;
    constexpr uint32_t kTokenMarksBytes = aligned(kConfig.num_topk * kNumBlocks * kSentinelMarkBytes,
                                                  static_cast<uint32_t>(sizeof(vector_uint32_t)));
    constexpr uint32_t kProbeBatch = sentinel_probe_batch_tokens<kWorkspace, rmsnorm_type>();
    return aligned(sentinel_scratch_bytes<kWorkspace>() + kProbeBatch * kTokenMarksBytes,
                   static_cast<uint32_t>(sizeof(vector_uint32_t)));
}

template <const auto& kWorkspace, typename rmsnorm_type>
__aicore__ constexpr uint32_t final_reduce_stages() {
    constexpr uint32_t kStart = sentinel_reduce_start_addr<kWorkspace, rmsnorm_type>();
    constexpr uint32_t kEnd = UBSizeBytes - (kWorkspace.config.combine_sentinel ? 0u : kDataBlockBytes);
    constexpr uint32_t kFit = (kEnd - kStart) / make_reduce_buffer<kWorkspace, false, rmsnorm_type, true>(kStart, kEnd).size_per_stage();
    return kFit < kMaxReduceStages ? kFit : kMaxReduceStages;
}

// True once all output chunks are issued; when kPreloadStages > 0, preloads ready routes across UB stages
template <const auto& kWorkspace, bool kRMSNorm, bool kFinalCombine = false, uint32_t kPreloadStages = 0,
          uint32_t kProbeBatchTokens = 0, typename rmsnorm_type = bfloat16_t, typename slot_t = void,
          bool kTimer = false>
__aicore__ inline bool advance_combine_reduce(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                              uint32_t num_tokens, CombineReduceState<kWorkspace>& state,
                                              const ub_ptr<bfloat16_t>& ub_reduce_inputs, float rms_eps, PipelineTimer<kTimer>& timer,
                                              __gm__ rmsnorm_type* rms_weight = nullptr, uint32_t num_steps = ~0u,
                                              slot_t* slots = nullptr, __ubuf__ uint32_t* ub_check_results = nullptr,
                                              __ubuf__ uint8_t* ub_probe_marks = nullptr,
                                              uint8_t* sentinel_mode = nullptr,
                                              uint64_t combine_bank_row_offset = 0) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr bool kHasSharedExperts = kConfig.num_shared_experts > 0;
    constexpr uint32_t kNumInputs = kConfig.num_topk + kHasSharedExperts;

    constexpr ub_ptr<rmsnorm_type> ub_output_row(1, kConfig.hidden, UBSizeBytes - kConfig.hidden * sizeof(rmsnorm_type));
    // One FP32 square-sum partial per vector lane (64 lanes)
    constexpr ub_ptr<float> ub_square_sum(1, sizeof(vector_float) / sizeof(float), ub_output_row.addr - sizeof(vector_float));
    const uint32_t num_chunk_channels = ub_reduce_inputs.shape_n;
    const auto combine_input = kWorkspace.combine_input.get_ptr(buffer);
    const auto combine_routed_input = combine_input + combine_bank_row_offset * kConfig.hidden;
    auto& stage_idx = state.stage_idx;
    const auto emit_chunk = [&](uint32_t reduce_stage_idx, uint32_t token_idx, uint32_t channel_base,
                                uint32_t num_inputs, uint32_t num_channels, bool sync_mte2 = true) __aicore__ {
        TimerScope<kTimer> trace(timer, AIV_REDUCE_ISSUE);
        if (sync_mte2)
            notify<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
        // Accumulate in FP32; keep widening stores separate from unread inputs
        const auto ub_inputs = ub_reduce_inputs[reduce_stage_idx].ptr();
        __ubuf__ rmsnorm_type* ub_output;
        if constexpr (kRMSNorm)
            ub_output = ub_output_row.ptr() + channel_base;
        else if constexpr (std::is_same_v<rmsnorm_type, float>)
            ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs + kNumInputs * num_chunk_channels);
        else
            ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs);
        if (sync_mte2)
            wait<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
        if constexpr (kRMSNorm) {
            if (channel_base == 0)
                wait<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
        }
        vf_combine_reduce<kRMSNorm>(ub_inputs, ub_output, num_inputs, num_channels, ub_square_sum.ptr(), channel_base == 0);
        const auto output_row = output + static_cast<uint64_t>(token_idx) * kConfig.hidden;
        if constexpr (kRMSNorm) {
            notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, reduce_stage_idx);
            if (channel_base + num_channels != kConfig.hidden)
                return;
            const uint32_t weight_addr = kFinalCombine ? ub_square_sum.addr - kConfig.hidden * sizeof(rmsnorm_type) : ub_reduce_inputs.addr;
            const ub_ptr<rmsnorm_type> ub_weight(1, kConfig.hidden, weight_addr);
            if constexpr (not kFinalCombine) {
                // Retire both input readers before their storage becomes the weight row.
                wait<PIPE_V, PIPE_MTE2, kNumReduceStages>(kReduceInputsEmpty);
                copy_gm_to_ub(ub_weight, rms_weight, kConfig.hidden * sizeof(rmsnorm_type));
                notify<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
                wait<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
            }
            vf_rms_norm<kConfig.hidden>(ub_output_row.ptr(), ub_weight.ptr(), rms_eps, ub_square_sum.ptr());
            if constexpr (not kFinalCombine)
                notify<PIPE_V, PIPE_MTE2, kNumReduceStages>(kReduceInputsEmpty);
        }
        notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, reduce_stage_idx);
        wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, reduce_stage_idx);
        copy_ub_to_gm(output_row + (kRMSNorm ? 0 : channel_base),
                      kRMSNorm ? ub_output_row.ptr() : ub_output, 1,
                      kRMSNorm ? kConfig.hidden : num_channels,
                      (kRMSNorm ? kConfig.hidden : num_channels) * sizeof(rmsnorm_type), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
        if constexpr (kRMSNorm)
            notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
        else
            notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, reduce_stage_idx);
    };
    const auto is_route_ready = [&](uint32_t dst_metadata) __aicore__ {
        const uint32_t dst_rank_idx = dst_metadata >> 24, dst_m_block_idx = dst_metadata & 0x00ffffffu;
        auto& ready_prefix = state.combine_ready_prefix[dst_rank_idx];
        if (dst_m_block_idx >= ready_prefix)
            ready_prefix = asc_load_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, dst_rank_idx));
        if (dst_m_block_idx < ready_prefix)
            return true;
        state.blocking_rank_idx = dst_rank_idx;
        return false;
    };

    // Check shared Linear2 completion before reducing tokens
    if (kHasSharedExperts and state.num_remaining_tokens > 0 and not state.shared_output_ready)
        state.shared_output_ready = comm::is_block_ready<kWorkspace>(buffer, layout::kLinear2Ready, 0,
            min(ceil_div(num_tokens, BLOCK_M) * kConfig.get_num_linear2_n_blocks(), kNumAICores));

    if constexpr (kPreloadStages > 0) {
        static_assert(kNumInputs < 32, "Preload bitmask requires fewer than 32 inputs");
        if constexpr (kConfig.combine_sentinel and kProbeBatchTokens > 0) {
            constexpr uint32_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
            constexpr uint32_t kNumSentinelBlocks = kRowBytes / kSentinelStrideBytes;
            constexpr uint32_t kTokenSentinelBlocks = kConfig.num_topk * kNumSentinelBlocks;
            constexpr uint32_t kMarkU32s = kSentinelMarkBytes / sizeof(uint32_t);
            constexpr uint32_t kTokenMarksU32 = kTokenSentinelBlocks * kMarkU32s;
            constexpr uint32_t kRouteMarksU32 = kNumSentinelBlocks * kMarkU32s;
            constexpr uint32_t kTokenMarksBytes = aligned(kTokenSentinelBlocks * kSentinelMarkBytes,
                                                          static_cast<uint32_t>(sizeof(vector_uint32_t)));
            constexpr uint32_t kTokenStrideU32s = kTokenMarksBytes / sizeof(uint32_t);
            constexpr uint32_t kRouteMarksBytes = aligned(kNumSentinelBlocks * kSentinelMarkBytes,
                                                          static_cast<uint32_t>(sizeof(vector_uint32_t)));
            constexpr uint32_t kRouteStrideU32s = kRouteMarksBytes / sizeof(uint32_t);
            constexpr uint32_t kMaxMaskedRoutes = (kProbeBatchTokens * kTokenMarksBytes) / kRouteMarksBytes;
            constexpr uint32_t kRoutedMask = (1u << kConfig.num_topk) - 1u;
            static_assert(kRowBytes % kSentinelStrideBytes == 0 and kSentinelMarkBytes <= kSentinelTileBytes);
            static_assert(kProbeBatchTokens * kConfig.num_topk <= kSentinelResultBytes / sizeof(uint32_t));
            static_assert(kMaxMaskedRoutes > 0);
            const auto res_ptr = reinterpret_cast<__ubuf__ volatile uint32_t*>(ub_check_results);
            auto* poll = slots;
            // 0 = batched 1D strided MTE2 flag-only probe (out-of-order pending), 2 = steady fused reduce+sentinel
            uint8_t& mode = *sentinel_mode;

            while (state.num_remaining_tokens > 0) {
                while (poll->pending_count < kSentinelPendingWindow and state.token_idx < num_tokens) {
                    auto& p = poll->pending[poll->pending_count];
                    uint32_t valid = uint32_t{kHasSharedExperts} << kConfig.num_topk;
                    if constexpr (kConfig.num_topk % 2 == 0) {
                        const auto meta_u64 = kWorkspace.token_dst_metadata.template get_ptr<uint64_t>(buffer, state.token_idx * kConfig.num_topk);
                        #pragma unroll
                        for (uint32_t i = 0; i < kConfig.num_topk; i += 2) {
                            const uint64_t pair = asc_load_dev(meta_u64 + i / 2);
                            const uint32_t m0 = static_cast<uint32_t>(pair);
                            const uint32_t m1 = static_cast<uint32_t>(pair >> 32);
                            p.route_rank[i] = static_cast<uint8_t>(m0 >> 24);
                            p.route_rank[i + 1] = static_cast<uint8_t>(m1 >> 24);
                            if (m0 != ~uint32_t{0}) valid |= 1u << i;
                            if (m1 != ~uint32_t{0}) valid |= 1u << (i + 1);
                        }
                    } else {
                        for (uint32_t i = 0; i < kConfig.num_topk; ++ i) {
                            const uint32_t m = asc_load_dev(kWorkspace.token_dst_metadata.get_ptr(buffer, state.token_idx * kConfig.num_topk + i));
                            p.route_rank[i] = static_cast<uint8_t>(m >> 24);
                            if (m != ~uint32_t{0}) valid |= 1u << i;
                        }
                    }
                    p.tok = state.token_idx;
                    p.valid = valid;
                    ++ poll->pending_count;
                    state.token_idx += kNumAIVs;
                }

                // Steady-state fast path: single contiguous burst load + fused reduce and sentinel check
                if (mode == 2 and poll->pending_count > 0 and (poll->pending[0].valid & kRoutedMask) == kRoutedMask) {
                    const uint32_t tok = poll->pending[0].tok;
                    const uint32_t s = stage_idx;
                    wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                    copy_gm_to_ub(ub_reduce_inputs[s].ptr(),
                                  combine_routed_input + kConfig.get_combine_m_idx(0, tok) * kConfig.hidden,
                                  1, kConfig.num_topk * kConfig.hidden,
                                  kConfig.num_topk * kRowBytes,
                                  asc_load_l2_cache_mode::NOTALLOC_DROP);
                    if constexpr (kHasSharedExperts) {
                        copy_gm_to_ub(ub_reduce_inputs[s].ptr() + kConfig.num_topk * kConfig.hidden,
                                      combine_input + kConfig.get_combine_m_idx(kConfig.num_topk, tok) * kConfig.hidden,
                                      1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
                    }
                    notify<PIPE_MTE2, PIPE_V>(kReduceFull, s);
                    wait<PIPE_MTE2, PIPE_V>(kReduceFull, s);
                    {
                        TimerScope<kTimer> trace(timer, AIV_REDUCE_ISSUE);
                        const auto ub_inputs = ub_reduce_inputs[s].ptr();
                        __ubuf__ rmsnorm_type* ub_output;
                        if constexpr (std::is_same_v<rmsnorm_type, float>)
                            ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs + kNumInputs * num_chunk_channels);
                        else
                            ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs);
                        vf_combine_reduce_sentinel<kConfig.hidden, kSentinelStrideBytes, kSentinelMarkBytes, kHasSharedExperts>(
                            ub_inputs, ub_output, kConfig.num_topk, ub_check_results, layout::kCombineSentinelU32);
                        notify<PIPE_V, PIPE_S>(kSentinelCheckDone);
                        wait<PIPE_V, PIPE_S>(kSentinelCheckDone);
                        const uint32_t hits = res_ptr[0];
                        if (hits == 0) {
                            notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, s);
                            wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, s);
                            copy_ub_to_gm(output + static_cast<uint64_t>(tok) * kConfig.hidden, ub_output, 1,
                                          kConfig.hidden, kConfig.hidden * sizeof(rmsnorm_type),
                                          asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
                            notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                            poll->pending[0] = poll->pending[-- poll->pending_count];
                            -- state.num_remaining_tokens;
                            stage_idx = (s + 1) % kPreloadStages;
                            continue;
                        }
                        state.blocking_rank_idx = poll->pending[0].route_rank[0];
                        state.last_sentinel_hits = hits;
                    }
                    // Miss: V has finished reading slot s (V->S done); return credit and switch to flag-only probe
                    notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                    mode = 0;
                    poll->probe_cursor = 0;
                }

                // Batched 1D strided MTE2 flag-only probe across pending tokens (1 MTE2 + 1 vector reduce per token)
                if (poll->probe_cursor >= poll->pending_count)
                    poll->probe_cursor = 0;
                const uint32_t start = poll->probe_cursor;
                uint32_t batch = min(poll->pending_count - start, kProbeBatchTokens);
                bool batch_all_valid = true;
                for (uint32_t b = 0; b < batch; ++ b) {
                    if ((poll->pending[start + b].valid & kRoutedMask) != kRoutedMask) {
                        batch_all_valid = false;
                        break;
                    }
                }
                uint32_t ready_mask = 0;
                if (batch_all_valid) {
                    for (uint32_t b = 0; b < batch; ++ b) {
                        const uint32_t tok = poll->pending[start + b].tok;
                        const auto gm_tok0 = reinterpret_cast<__gm__ uint8_t*>(
                            combine_routed_input + kConfig.get_combine_m_idx(0, tok) * kConfig.hidden);
                        asc_copy_gm2ub_align(ub_probe_marks + b * kTokenMarksBytes,
                                             gm_tok0 + kSentinelMarkOffsetBytes,
                                             kTokenSentinelBlocks, kSentinelMarkBytes, 0, 0, false,
                                             asc_load_l2_cache_mode::NOTALLOC_DROP,
                                             kSentinelStrideBytes, kSentinelMarkBytes);
                    }
                    notify<PIPE_MTE2, PIPE_V>(kSentinelProbeFull);
                    wait<PIPE_MTE2, PIPE_V>(kSentinelProbeFull);
                    vf_check_packed_sentinel_marks<kTokenMarksU32, kTokenStrideU32s>(
                        reinterpret_cast<__ubuf__ uint32_t*>(ub_probe_marks),
                        batch, ub_check_results, layout::kCombineSentinelU32);
                    notify<PIPE_V, PIPE_S>(kSentinelCheckDone);
                    wait<PIPE_V, PIPE_S>(kSentinelCheckDone);
                    for (uint32_t b = 0; b < batch; ++ b) {
                        const uint32_t hits = res_ptr[b];
                        if (hits == 0) {
                            ready_mask |= 1u << b;
                        } else {
                            state.blocking_rank_idx = poll->pending[start + b].route_rank[0];
                            state.last_sentinel_hits = hits;
                        }
                    }
                } else {
                    // Rare masked-route fallback: probe valid routes of one token at a time
                    batch = 1;
                    const auto& p = poll->pending[start];
                    uint32_t routed_valid = p.valid & kRoutedMask;
                    bool all_ready = true;
                    while (routed_valid != 0 and all_ready) {
                        uint8_t cand_route[kConfig.num_topk];
                        uint32_t num_cands = 0;
                        while (routed_valid != 0 and num_cands < kMaxMaskedRoutes) {
                            const uint32_t i = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(routed_valid)));
                            routed_valid &= routed_valid - 1u;
                            const auto gm_row = reinterpret_cast<__gm__ uint8_t*>(
                                combine_routed_input + kConfig.get_combine_m_idx(i, p.tok) * kConfig.hidden);
                            asc_copy_gm2ub_align(ub_probe_marks + num_cands * kRouteMarksBytes,
                                                 gm_row + kSentinelMarkOffsetBytes,
                                                 kNumSentinelBlocks, kSentinelMarkBytes, 0, 0, false,
                                                 asc_load_l2_cache_mode::NOTALLOC_DROP,
                                                 kSentinelStrideBytes, kSentinelMarkBytes);
                            cand_route[num_cands++] = static_cast<uint8_t>(i);
                        }
                        notify<PIPE_MTE2, PIPE_V>(kSentinelProbeFull);
                        wait<PIPE_MTE2, PIPE_V>(kSentinelProbeFull);
                        vf_check_packed_sentinel_marks<kRouteMarksU32, kRouteStrideU32s>(
                            reinterpret_cast<__ubuf__ uint32_t*>(ub_probe_marks),
                            num_cands, ub_check_results, layout::kCombineSentinelU32);
                        notify<PIPE_V, PIPE_S>(kSentinelCheckDone);
                        wait<PIPE_V, PIPE_S>(kSentinelCheckDone);
                        for (uint32_t c = 0; c < num_cands; ++ c) {
                            const uint32_t hits = res_ptr[c];
                            if (hits != 0) {
                                state.blocking_rank_idx = p.route_rank[cand_route[c]];
                                state.last_sentinel_hits = hits;
                                all_ready = false;
                                break;
                            }
                        }
                    }
                    if (all_ready)
                        ready_mask = 1u;
                }

                if (ready_mask == 0) {
                    poll->probe_cursor = (start + batch < poll->pending_count) ? (start + batch) : 0;
                    if (poll->probe_cursor == 0)
                        break;
                    continue;
                }

                // Dispatch all ready tokens in descending index order so swap-with-last keeps lower indices valid
                uint32_t num_ready = 0;
                for (uint32_t b = batch; b -- > 0;) {
                    if ((ready_mask & (1u << b)) == 0)
                        continue;
                    ++ num_ready;
                    const uint32_t idx = start + b;
                    const uint32_t tok = poll->pending[idx].tok;
                    const uint32_t valid = poll->pending[idx].valid;
                    const uint32_t routed_valid = valid & kRoutedMask;
                    const uint32_t s = stage_idx;
                    stage_idx = (s + 1) % kPreloadStages;
                    wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                    if (routed_valid == kRoutedMask) {
                        copy_gm_to_ub(ub_reduce_inputs[s].ptr(),
                                      combine_routed_input + kConfig.get_combine_m_idx(0, tok) * kConfig.hidden,
                                      1, kConfig.num_topk * kConfig.hidden,
                                      kConfig.num_topk * kRowBytes,
                                      asc_load_l2_cache_mode::NOTALLOC_DROP);
                    } else {
                        uint32_t mask = routed_valid;
                        uint32_t dst_row = 0;
                        while (mask != 0) {
                            const uint32_t i = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(mask)));
                            mask &= mask - 1u;
                            copy_gm_to_ub(ub_reduce_inputs[s].ptr() + dst_row * kConfig.hidden,
                                          combine_routed_input + kConfig.get_combine_m_idx(i, tok) * kConfig.hidden,
                                          1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
                            ++ dst_row;
                        }
                    }
                    if constexpr (kHasSharedExperts) {
                        copy_gm_to_ub(ub_reduce_inputs[s].ptr() + static_cast<uint32_t>(asc_popc(routed_valid)) * kConfig.hidden,
                                      combine_input + kConfig.get_combine_m_idx(kConfig.num_topk, tok) * kConfig.hidden,
                                      1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
                    }
                    emit_chunk(s, tok, 0, static_cast<uint32_t>(asc_popc(valid)), kConfig.hidden, true);
                    poll->pending[idx] = poll->pending[-- poll->pending_count];
                    -- state.num_remaining_tokens;
                }
                poll->probe_cursor = 0;
                if (num_ready == batch and state.num_remaining_tokens > 0)
                    mode = 2;
            }
            return state.num_remaining_tokens == 0;
        } else if constexpr (kConfig.combine_sentinel) {
            constexpr uint32_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
            constexpr uint32_t kRowU32s = kRowBytes / sizeof(uint32_t);
            constexpr uint32_t kRowU64s = kRowBytes / sizeof(uint64_t);
            constexpr uint32_t kStrideU32s = kSentinelStrideBytes / sizeof(uint32_t);
            constexpr uint32_t kMarkU32s = kSentinelMarkBytes / sizeof(uint32_t);
            constexpr uint32_t kFirstMarkU64Offset = kSentinelMarkOffsetBytes / sizeof(uint64_t);
            constexpr uint32_t kRoutedMask = (1u << kConfig.num_topk) - 1u;
            static_assert(kRowBytes % kSentinelStrideBytes == 0 and kSentinelMarkBytes <= kSentinelTileBytes);
            static_assert(kConfig.num_topk + 1 <= kSentinelResultBytes / sizeof(uint32_t));
            const auto combine_routed_u64 = reinterpret_cast<__gm__ uint64_t*>(combine_routed_input);
            // 0 = probe, 1 = streaming (non-destructive check), 2 = steady fused reduce+check
            uint8_t& mode = *sentinel_mode;

            for (bool active = true; active and state.num_remaining_tokens > 0;) {
                active = false;

                // Stage 1: refill empty slots and issue per-slot MTE2 loads (skip scalar probes while streaming)
                #pragma unroll
                for (uint32_t off = 0; off < kPreloadStages; ++ off) {
                    const uint32_t s = (stage_idx + off) % kPreloadStages;
                    auto& slot = slots[s];
                    if (slot.tok == ~0u and state.token_idx < num_tokens) {
                        wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                        uint32_t valid = uint32_t{kHasSharedExperts} << kConfig.num_topk;
                        if constexpr (kConfig.num_topk % 2 == 0) {
                            const auto meta_u64 = kWorkspace.token_dst_metadata.template get_ptr<uint64_t>(buffer, state.token_idx * kConfig.num_topk);
                            #pragma unroll
                            for (uint32_t i = 0; i < kConfig.num_topk; i += 2) {
                                const uint64_t pair = asc_load_dev(meta_u64 + i / 2);
                                const uint32_t m0 = static_cast<uint32_t>(pair);
                                const uint32_t m1 = static_cast<uint32_t>(pair >> 32);
                                slot.meta[i] = m0;
                                slot.meta[i + 1] = m1;
                                if (m0 != ~uint32_t{0}) valid |= 1u << i;
                                if (m1 != ~uint32_t{0}) valid |= 1u << (i + 1);
                            }
                        } else {
                            for (uint32_t i = 0; i < kConfig.num_topk; ++ i)
                                if ((slot.meta[i] = asc_load_dev(kWorkspace.token_dst_metadata.get_ptr(buffer, state.token_idx * kConfig.num_topk + i))) != ~uint32_t{0})
                                    valid |= 1u << i;
                        }
                        slot.tok = state.token_idx, slot.valid = valid, slot.pending = valid, slot.loaded = 0;
                        state.token_idx += kNumAIVs;
                    }
                    if (slot.tok == ~0u or slot.loaded != 0)
                        continue;
                    if constexpr (kHasSharedExperts) {
                        constexpr uint32_t kSharedBit = 1u << kConfig.num_topk;
                        if ((slot.pending & kSharedBit) and state.shared_output_ready) {
                            copy_gm_to_ub(ub_reduce_inputs[s].ptr() + static_cast<uint32_t>(asc_popc(slot.valid & (kSharedBit - 1u))) * kConfig.hidden,
                                          combine_input + kConfig.get_combine_m_idx(kConfig.num_topk, slot.tok) * kConfig.hidden,
                                          1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
                            slot.pending &= ~kSharedBit;
                        }
                    }
                    uint32_t routed_pending = slot.pending & kRoutedMask;
                    uint32_t loaded_mask = 0;
                    if (mode != 0 and routed_pending == kRoutedMask) {
                        copy_gm_to_ub(ub_reduce_inputs[s].ptr(),
                                      combine_routed_input + kConfig.get_combine_m_idx(0, slot.tok) * kConfig.hidden,
                                      1, kConfig.num_topk * kConfig.hidden,
                                      kConfig.num_topk * kRowBytes,
                                      asc_load_l2_cache_mode::NOTALLOC_DROP);
                        loaded_mask = kRoutedMask;
                    } else {
                        while (routed_pending != 0) {
                            const uint32_t i = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(routed_pending)));
                            routed_pending &= routed_pending - 1u;
                            const uint64_t row_idx = kConfig.get_combine_m_idx(i, slot.tok);
                            if (mode == 0) {
                                const auto row_u64 = combine_routed_u64 + row_idx * kRowU64s;
                                if (asc_load_dev(row_u64 + kRowU64s - 1) == layout::kCombineSentinelU64 or
                                    asc_load_dev(row_u64 + kFirstMarkU64Offset) == layout::kCombineSentinelU64) {
                                    state.blocking_rank_idx = slot.meta[i] >> 24;
                                    continue;
                                }
                            }
                            const auto dst_ub = ub_reduce_inputs[s].ptr() + static_cast<uint32_t>(asc_popc(slot.valid & ((1u << i) - 1u))) * kConfig.hidden;
                            copy_gm_to_ub(dst_ub, combine_routed_input + row_idx * kConfig.hidden,
                                          1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
                            loaded_mask |= 1u << i;
                        }
                    }
                    if (loaded_mask != 0) {
                        slot.loaded = loaded_mask;
                        notify<PIPE_MTE2, PIPE_V>(kReduceFull, s);
                    }
                }

                // Stage 2: verify and retire one slot while other slots' MTE2 loads remain in flight
                uint32_t check_s = kPreloadStages;
                #pragma unroll
                for (uint32_t off = 0; off < kPreloadStages; ++ off) {
                    const uint32_t s = (stage_idx + off) % kPreloadStages;
                    if (slots[s].tok != ~0u and (slots[s].loaded != 0 or slots[s].pending == 0)) {
                        check_s = s;
                        break;
                    }
                }
                if (check_s < kPreloadStages) {
                    auto& slot = slots[check_s];
                    const uint32_t tok = slot.tok;
                    const bool had_loaded = slot.loaded != 0;
                    bool fused_emitted = false;
                    if (had_loaded) {
                        wait<PIPE_MTE2, PIPE_V>(kReduceFull, check_s);
                        const uint32_t routed_valid = slot.valid & kRoutedMask;
                        const auto res_ptr = reinterpret_cast<__ubuf__ volatile uint32_t*>(ub_check_results);
                        if (mode == 2 and slot.loaded == routed_valid and (slot.pending & ~routed_valid) == 0) {
                            // Steady-state fast path: fuse sentinel verification into combine reduce
                            TimerScope<kTimer> trace(timer, AIV_REDUCE_ISSUE);
                            const uint32_t num_routed = static_cast<uint32_t>(asc_popc(routed_valid));
                            const auto ub_inputs = ub_reduce_inputs[check_s].ptr();
                            __ubuf__ rmsnorm_type* ub_output;
                            if constexpr (std::is_same_v<rmsnorm_type, float>)
                                ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs + kNumInputs * num_chunk_channels);
                            else
                                ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs);
                            vf_combine_reduce_sentinel<kConfig.hidden, kSentinelStrideBytes, kSentinelMarkBytes, kHasSharedExperts>(
                                ub_inputs, ub_output, num_routed, ub_check_results, layout::kCombineSentinelU32);
                            notify<PIPE_V, PIPE_S>(kSentinelCheckDone);
                            wait<PIPE_V, PIPE_S>(kSentinelCheckDone);
                            slot.loaded = 0;
                            if (res_ptr[0] == 0) {
                                notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, check_s);
                                wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, check_s);
                                copy_ub_to_gm(output + static_cast<uint64_t>(tok) * kConfig.hidden, ub_output, 1,
                                              kConfig.hidden, kConfig.hidden * sizeof(rmsnorm_type),
                                              asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
                                notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, check_s);
                                slot.pending = 0;
                                slot.tok = ~0u, -- state.num_remaining_tokens;
                                fused_emitted = true;
                            } else {
                                state.last_sentinel_hits = res_ptr[0];
                                // Rare partial-arrival miss: preserve intact UB rows and retire any already-arrived rows
                                constexpr uint32_t kIntactStart = std::is_same_v<rmsnorm_type, bfloat16_t> ? 1u : 0u;
                                if (num_routed > kIntactStart) {
                                    vf_check_sentinel_rows<kRowU32s, kStrideU32s, kMarkU32s, false>(
                                        reinterpret_cast<__ubuf__ uint32_t*>(ub_inputs + kIntactStart * kConfig.hidden),
                                        num_routed - kIntactStart, ub_check_results, layout::kCombineSentinelU32);
                                    notify<PIPE_V, PIPE_S>(kSentinelCheckDone);
                                    wait<PIPE_V, PIPE_S>(kSentinelCheckDone);
                                    uint32_t mask = routed_valid;
                                    for (uint32_t r = 0; r < num_routed; ++ r) {
                                        const uint32_t i = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(mask)));
                                        mask &= mask - 1u;
                                        if (r < kIntactStart) {
                                            state.blocking_rank_idx = slot.meta[i] >> 24;
                                            continue;
                                        }
                                        if (res_ptr[r - kIntactStart] == 0) {
                                            slot.pending &= ~(1u << i);
                                        } else {
                                            state.blocking_rank_idx = slot.meta[i] >> 24;
                                        }
                                    }
                                }
                                mode = 0;
                            }
                        } else if (slot.loaded == routed_valid) {
                            const uint32_t num_routed = static_cast<uint32_t>(asc_popc(routed_valid));
                            vf_check_sentinel_rows<kRowU32s, kStrideU32s, kMarkU32s, true>(
                                reinterpret_cast<__ubuf__ uint32_t*>(ub_reduce_inputs[check_s].ptr()),
                                num_routed, ub_check_results, layout::kCombineSentinelU32);
                            notify<PIPE_V, PIPE_S>(kSentinelCheckDone);
                            wait<PIPE_V, PIPE_S>(kSentinelCheckDone);
                            slot.loaded = 0;
                            if (res_ptr[num_routed] == 0) {
                                slot.pending &= ~routed_valid;
                                mode = 2;
                            } else {
                                state.last_sentinel_hits = res_ptr[num_routed];
                                uint32_t mask = routed_valid;
                                for (uint32_t r = 0; r < num_routed; ++ r) {
                                    const uint32_t i = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(mask)));
                                    mask &= mask - 1u;
                                    if (res_ptr[r] == 0) {
                                        slot.pending &= ~(1u << i);
                                    } else {
                                        state.blocking_rank_idx = slot.meta[i] >> 24;
                                    }
                                }
                                mode = 0;
                            }
                        } else {
                            uint8_t cand_input[kConfig.num_topk];
                            uint32_t num_cands = 0;
                            uint32_t mask = slot.loaded;
                            while (mask != 0) {
                                const uint32_t i = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(mask)));
                                mask &= mask - 1u;
                                const auto dst_ub = reinterpret_cast<__ubuf__ uint32_t*>(
                                    ub_reduce_inputs[check_s].ptr() + static_cast<uint32_t>(asc_popc(slot.valid & ((1u << i) - 1u))) * kConfig.hidden);
                                vf_check_sentinel_rows<kRowU32s, kStrideU32s, kMarkU32s, false>(dst_ub, 1u, ub_check_results + num_cands, layout::kCombineSentinelU32);
                                cand_input[num_cands++] = static_cast<uint8_t>(i);
                            }
                            notify<PIPE_V, PIPE_S>(kSentinelCheckDone);
                            wait<PIPE_V, PIPE_S>(kSentinelCheckDone);
                            slot.loaded = 0;
                            for (uint32_t c = 0; c < num_cands; ++ c) {
                                const uint32_t i = cand_input[c];
                                if (res_ptr[c] == 0) {
                                    slot.pending &= ~(1u << i);
                                } else {
                                    state.blocking_rank_idx = slot.meta[i] >> 24;
                                    state.last_sentinel_hits = res_ptr[c];
                                }
                            }
                            if ((slot.pending & kRoutedMask) == 0 and mode == 0)
                                mode = 1;
                        }
                    }
                    if (not fused_emitted and slot.pending == 0) {
                        emit_chunk(check_s, tok, 0, static_cast<uint32_t>(asc_popc(slot.valid)), kConfig.hidden, not had_loaded);
                        slot.tok = ~0u, -- state.num_remaining_tokens;
                    }
                    stage_idx = (check_s + 1) % kPreloadStages;
                    active = true;
                }
            }
            return state.num_remaining_tokens == 0;
        } else {
            constexpr uint32_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
            constexpr uint32_t kRoutedMask = (1u << kConfig.num_topk) - 1u;
            for (bool emitted = true; emitted and state.num_remaining_tokens > 0;) {
                emitted = false;
                #pragma unroll
                for (uint32_t s = 0; s < kPreloadStages; ++ s) {
                    auto& slot = slots[s];
                    if (slot.tok == ~0u and state.token_idx < num_tokens) {
                        wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                        uint32_t valid = uint32_t{kHasSharedExperts} << kConfig.num_topk;
                        for (uint32_t i = 0; i < kConfig.num_topk; ++ i)
                            if ((slot.meta[i] = asc_load_dev(kWorkspace.token_dst_metadata.get_ptr(buffer, state.token_idx * kConfig.num_topk + i))) != ~uint32_t{0})
                                valid |= 1u << i;
                        slot.tok = state.token_idx, slot.valid = valid, slot.pending = valid;
                        state.token_idx += kNumAIVs;
                    }
                    if ((slot.pending & kRoutedMask) == kRoutedMask) {
                        bool all_routed_ready = true;
                        for (uint32_t i = 0; i < kConfig.num_topk; ++ i) {
                            if (not is_route_ready(slot.meta[i])) {
                                all_routed_ready = false;
                                break;
                            }
                        }
                        if (all_routed_ready) {
                            copy_gm_to_ub(ub_reduce_inputs[s].ptr(),
                                          combine_routed_input + kConfig.get_combine_m_idx(0, slot.tok) * kConfig.hidden,
                                          1, kConfig.num_topk * kConfig.hidden,
                                          kConfig.num_topk * kRowBytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
                            slot.pending &= ~kRoutedMask;
                        }
                    }
                    for (uint32_t i = kNumInputs; slot.pending and i -- > 0;) {
                        if ((slot.pending & (1u << i)) and (i == kConfig.num_topk ? state.shared_output_ready : is_route_ready(slot.meta[i]))) {
                            copy_gm_to_ub(ub_reduce_inputs[s].ptr() + static_cast<uint32_t>(asc_popc(slot.valid & ((1u << i) - 1u))) * kConfig.hidden,
                                          (i < kConfig.num_topk ? combine_routed_input : combine_input) + kConfig.get_combine_m_idx(i, slot.tok) * kConfig.hidden,
                                          1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
                            slot.pending &= ~(1u << i);
                        }
                    }
                    if (slot.tok != ~0u and slot.pending == 0) {
                        emit_chunk(s, slot.tok, 0, static_cast<uint32_t>(asc_popc(slot.valid)), kConfig.hidden);
                        slot.tok = ~0u, -- state.num_remaining_tokens, emitted = true;
                    }
                }
            }
            return state.num_remaining_tokens == 0;
        }
    }

    if (kHasSharedExperts and state.num_remaining_tokens > 0 and not state.shared_output_ready)
        return false;

    while (state.num_remaining_tokens > 0) {
        const uint32_t token_idx = state.token_idx;
        const uint32_t next_token_idx = token_idx + kNumAIVs < num_tokens ? token_idx + kNumAIVs : token_idx % kNumAIVs;
        const uint32_t word_idx = token_idx / (kNumAIVs * state.kNumBitsPerWord);
        const uint32_t token_bit = 1u << (token_idx / kNumAIVs % state.kNumBitsPerWord);

        // Skip completed bits; a full uint32_t word has its first zero at bit 32
        const uint32_t completed_mask = state.reduced_token_mask[word_idx];
        if (completed_mask & token_bit) {
            const uint32_t next_bit_idx = asc_ffz(static_cast<uint64_t>(completed_mask | (token_bit - 1u)));
            const uint32_t next_pending_token_idx = (word_idx * state.kNumBitsPerWord + next_bit_idx) * kNumAIVs + token_idx % kNumAIVs;
            state.token_idx = next_pending_token_idx < num_tokens ? next_pending_token_idx : token_idx % kNumAIVs;
            continue;
        }

        // Reuse first-chunk validity checks when loading the inputs.
        bool all_routes_valid = state.channel_idx == 0;
        if (state.channel_idx == 0) {
            uint64_t metadata = 0;
            for (uint32_t topk_slot_idx = 0; topk_slot_idx < kConfig.num_topk; ++ topk_slot_idx) {
                const uint32_t token_topk_idx = token_idx * kConfig.num_topk + topk_slot_idx;
                if (topk_slot_idx == 0 or token_topk_idx % 2 == 0)
                    metadata = asc_load_dev(kWorkspace.token_dst_metadata.template get_ptr<uint64_t>(buffer, token_topk_idx & ~1u));
                const uint32_t dst_metadata = static_cast<uint32_t>(metadata >> (32 * (token_topk_idx % 2)));
                if (dst_metadata == ~uint32_t{0}) {
                    all_routes_valid = false;
                } else if (not is_route_ready(dst_metadata)) {
                    state.token_idx = next_token_idx;
                    return false;
                }
            }
        }

        for (uint32_t channel_base = state.channel_idx; channel_base < kConfig.hidden; channel_base += num_chunk_channels) {
            const uint32_t num_channels = min(kConfig.hidden - channel_base, num_chunk_channels);
            if constexpr (kRMSNorm)
                wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, stage_idx);
            else
                wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx);

            // Pack valid routed inputs, then shared output, preserving accumulation order.
            uint32_t num_inputs = 0;
            if (all_routes_valid) {
                copy_gm_to_ub(ub_reduce_inputs[stage_idx].ptr(),
                              combine_routed_input + kConfig.get_combine_m_idx(0, token_idx) * kConfig.hidden + channel_base,
                              kConfig.num_topk, num_channels, kConfig.hidden * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
                num_inputs = kConfig.num_topk;
                if constexpr (kHasSharedExperts) {
                    const auto src = combine_input + kConfig.get_combine_m_idx(kConfig.num_topk, token_idx) * kConfig.hidden + channel_base;
                    copy_gm_to_ub(ub_reduce_inputs[stage_idx].ptr() + num_inputs * num_channels,
                                  src, 1, num_channels, num_channels * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    ++ num_inputs;
                }
            } else {
                for (uint32_t topk_slot_idx = 0; topk_slot_idx < kNumInputs; ++ topk_slot_idx) {
                    if (topk_slot_idx < kConfig.num_topk and asc_load_dev(kWorkspace.token_dst_metadata.get_ptr(
                            buffer, token_idx * kConfig.num_topk + topk_slot_idx)) == ~uint32_t{0})
                        continue;
                    const auto src = (topk_slot_idx < kConfig.num_topk ? combine_routed_input : combine_input) +
                        kConfig.get_combine_m_idx(topk_slot_idx, token_idx) * kConfig.hidden + channel_base;
                    copy_gm_to_ub(ub_reduce_inputs[stage_idx].ptr() + num_inputs * num_channels,
                                  src, 1, num_channels, num_channels * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    ++ num_inputs;
                }
            }
            emit_chunk(stage_idx, token_idx, channel_base, num_inputs, num_channels);
            stage_idx = (stage_idx + 1) % kNumReduceStages;

            // Save the resume position
            state.channel_idx = channel_base + num_channels;
            if (state.channel_idx == kConfig.hidden) {
                state.channel_idx = 0;
                state.token_idx = next_token_idx;
                state.reduced_token_mask[word_idx] |= token_bit;
                -- state.num_remaining_tokens;
            }

            if (-- num_steps == 0)
                return state.num_remaining_tokens == 0;
        }
    }
    return true;
}

struct NoPendingEpilogue {
    __aicore__ __forceinline__ bool operator()() const { return true; }
};

template <const auto& kWorkspace, bool kLowLatency, bool kRMSNorm, typename rmsnorm_type, bool kTimer,
          typename epilogue_fn_t = NoPendingEpilogue>
__aicore__ __forceinline__ void combine_reduce(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                               uint32_t num_tokens, uint32_t rank_idx, uint32_t aiv_idx,
                                               CombineReduceState<kWorkspace>& reduce, __gm__ rmsnorm_type* rms_weight,
                                               float rms_eps, PipelineTimer<kTimer>& timer, const epilogue_fn_t& poll_epilogue = {},
                                               uint32_t prev_num_tokens = 0) {
    constexpr auto& kConfig = kWorkspace.config;
    if constexpr (not kLowLatency or kRMSNorm) {
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
    }
    if constexpr (kRMSNorm) {
        notify<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
        wait<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
    }

    // AIV0's final FP4 conversion can still be reading low UB when the probe starts.
    if constexpr (kConfig.combine_sentinel) {
        if ((aiv_idx & 1u) == 0) {
            notify<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
            wait<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
        }
    }

    // Place sentinel scratch and probe marks at low UB (idle ub_fp4 / ub_accum region).
    constexpr uint32_t kProbeBatchTokens = sentinel_probe_batch_tokens<kWorkspace, rmsnorm_type>();
    constexpr uint32_t kReduceStart = sentinel_reduce_start_addr<kWorkspace, rmsnorm_type>();
    constexpr uint32_t kEnd = UBSizeBytes - (kConfig.combine_sentinel ? 0u : (kLowLatency and not kRMSNorm ? kDataBlockBytes : 0u));
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kWorkspace, kRMSNorm, rmsnorm_type, true>(kReduceStart, kEnd);
    static_assert(ub_reduce_inputs.shape_n > 0, "Combine UB overflow");
    const uint64_t sentinel_epoch = kConfig.combine_sentinel ? asc_load_dev(kWorkspace.dispatch_epoch.get_ptr(buffer)) : 0u;
    const uint64_t combine_bank_row_offset = kConfig.get_combine_bank_row_offset(sentinel_epoch);
    const uint32_t core_idx = aiv_idx >> 1;
    const uint32_t clamped_prev_tokens = prev_num_tokens < kConfig.num_max_tokens_per_rank ? prev_num_tokens : kConfig.num_max_tokens_per_rank;
    bool prev_bank_reset_pending = kConfig.combine_sentinel and (aiv_idx & 1u) == 0 and sentinel_epoch > 1 and core_idx < clamped_prev_tokens;
    __ubuf__ bfloat16_t* ub_sentinel_tile = nullptr;
    __ubuf__ uint32_t* ub_check_results = nullptr;
    __ubuf__ uint8_t* ub_probe_marks = nullptr;
    if constexpr (kConfig.combine_sentinel) {
        constexpr uint32_t kSentinelTileAddr = 0;
        constexpr uint32_t kSentinelResultAddr = kSentinelTileBytes;
        constexpr uint32_t kProbeMarksAddr = sentinel_scratch_bytes<kWorkspace>();
        constexpr uint32_t kSentinelTileU32s = kSentinelTileBytes / sizeof(uint32_t);
        ub_sentinel_tile = ub_ptr<bfloat16_t>(1, 1, kSentinelTileAddr).ptr();
        ub_check_results = ub_ptr<uint32_t>(1, 1, kSentinelResultAddr).ptr();
        ub_probe_marks = kProbeBatchTokens > 0 ? ub_ptr<uint8_t>(1, 1, kProbeMarksAddr).ptr() : nullptr;
        if (prev_bank_reset_pending) {
            vf_fill_u32<kSentinelTileU32s>(reinterpret_cast<__ubuf__ uint32_t*>(ub_sentinel_tile), layout::kCombineSentinelU32);
            notify<PIPE_V, PIPE_MTE3>(kSentinelTileReady);
            wait<PIPE_V, PIPE_MTE3>(kSentinelTileReady);
        }
    }
    if constexpr (kRMSNorm) {
        constexpr uint32_t kWeightBytes = kConfig.hidden * sizeof(rmsnorm_type);
        constexpr ub_ptr<rmsnorm_type> ub_weight(1, kConfig.hidden, UBSizeBytes - 2 * kWeightBytes - sizeof(vector_float));
        copy_gm_to_ub(ub_weight, rms_weight, kWeightBytes);
        notify<PIPE_MTE2, PIPE_V>(kReduceFull);
        wait<PIPE_MTE2, PIPE_V>(kReduceFull);
    }
    constexpr uint32_t kPreloadStages = not kLowLatency or kRMSNorm or
        kConfig.num_topk + (kConfig.num_shared_experts > 0) >= 32 or ub_reduce_inputs.shape_n < kConfig.hidden ?
        0 : final_reduce_stages<kWorkspace, rmsnorm_type>();
    static_assert(not kConfig.combine_sentinel or kPreloadStages > 0, "Combine sentinel polling requires full-row UB preload");

    struct PreloadSlot { uint32_t tok = ~0u, valid = 0, pending = 0, loaded = 0, meta[kConfig.num_topk]{}; };
    struct SentinelPendingToken { uint32_t tok = ~0u, valid = 0; uint8_t route_rank[kConfig.num_topk]{}; };
    struct SentinelPollState {
        SentinelPendingToken pending[kSentinelPendingWindow]{};
        uint32_t pending_count = 0, probe_cursor = 0;
    };
    PreloadSlot slots[kPreloadStages ? kPreloadStages : 1]{};
    SentinelPollState sentinel_poll{};
    bool aiv1_push_done = (aiv_idx & 1u) != 0;
    uint64_t sentinel_backoff = kSentinelBackoffInitCycles;
    // Both AIV0 and AIV1 enter active polling only after AIV1 finishes pushes: use fused mode immediately when <= 0.5 tok/AIV
    uint8_t sentinel_mode = kProbeBatchTokens > 0 ?
        (num_tokens <= kNumAICores ? uint8_t{2} : uint8_t{0}) :
        ((aiv_idx & 1u) != 0 ? (num_tokens <= kNumAICores ? uint8_t{2} : uint8_t{1}) : uint8_t{0});
    const auto issue_prev_bank_reset = [&]() __aicore__ {
        if constexpr (kConfig.combine_sentinel) {
            if (not prev_bank_reset_pending)
                return;
            prev_bank_reset_pending = false;
            constexpr uint32_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
            constexpr uint32_t kTokenSentinelBlocks = kConfig.num_topk * (kRowBytes / kSentinelStrideBytes);
            const auto prev_bank_input = kWorkspace.combine_input.get_ptr(
                buffer, kConfig.get_combine_bank_row_offset(sentinel_epoch ^ 1u) * kConfig.hidden);
            const auto ub_sentinel_u8 = reinterpret_cast<__ubuf__ uint8_t*>(ub_sentinel_tile);
            for (uint32_t rtok = core_idx; rtok < clamped_prev_tokens; rtok += kNumAICores) {
                const auto gm_tok0 = reinterpret_cast<__gm__ uint8_t*>(
                    prev_bank_input + kConfig.get_combine_m_idx(0, rtok) * kConfig.hidden);
                asc_copy_ub2gm_align(gm_tok0 + kSentinelMarkOffsetBytes, ub_sentinel_u8,
                                     kTokenSentinelBlocks, kSentinelMarkBytes,
                                     asc_store_l2_cache_mode::NOTALLOC_CLEAN, kSentinelStrideBytes, 0);
            }
        }
    };
    // 这段包含轮询、预取和归约发射，不是纯等待。
    timer.start(AIV_FINAL_REDUCE_POLL);
    comm::wait_until([&]() __aicore__ {
        if constexpr (kConfig.combine_sentinel) {
            const bool epilogue_done = poll_epilogue();
            if (reduce.num_remaining_tokens == 0) {
                issue_prev_bank_reset();
                return epilogue_done;
            }
            // Quiet-phase gate A: do not hammer combine_input while shared Linear2 is still running
            if constexpr (kConfig.num_shared_experts > 0) {
                if (not reduce.shared_output_ready) {
                    issue_prev_bank_reset();
                    reduce.shared_output_ready = comm::is_block_ready<kWorkspace>(buffer, layout::kLinear2Ready, 0,
                        min(ceil_div(num_tokens, BLOCK_M) * kConfig.get_num_linear2_n_blocks(), kNumAICores));
                    if (not reduce.shared_output_ready) {
                        comm::backoff(kSentinelQuietBackoffCycles);
                        return false;
                    }
                }
            }
            // Quiet-phase gate B: keep AIV0 quiet while same-core AIV1 is still pushing/retiring URMA;
            // overlap previous-bank sentinel reset in this idle window.
            if (not aiv1_push_done) {
                issue_prev_bank_reset();
                aiv1_push_done = asc_load_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, core_idx)) >= sentinel_epoch;
                if (not aiv1_push_done) {
                    comm::backoff(kSentinelQuietBackoffCycles);
                    return false;
                }
            }
            issue_prev_bank_reset();
            const uint32_t prev_rem = reduce.num_remaining_tokens;
            if constexpr (kProbeBatchTokens > 0) {
                const bool reduce_done = advance_combine_reduce<kWorkspace, kRMSNorm, true, kPreloadStages, kProbeBatchTokens>(
                    buffer, output, num_tokens, reduce, ub_reduce_inputs, rms_eps, timer, rms_weight, ~0u, &sentinel_poll,
                    ub_check_results, ub_probe_marks, &sentinel_mode, combine_bank_row_offset);
                if (epilogue_done and reduce_done)
                    return true;
                if (reduce.num_remaining_tokens != prev_rem) {
                    sentinel_backoff = kSentinelBackoffMinCycles;
                } else {
                    comm::backoff(sentinel_backoff);
                    if (sentinel_backoff < kSentinelBackoffMaxCycles)
                        sentinel_backoff <<= 1;
                }
                return false;
            } else {
                const uint32_t prev_tok = reduce.token_idx;
                uint32_t prev_pending = 0;
                #pragma unroll
                for (uint32_t s = 0; s < kPreloadStages; ++ s)
                    prev_pending += slots[s].pending;
                const bool reduce_done = advance_combine_reduce<kWorkspace, kRMSNorm, true, kPreloadStages, 0>(
                    buffer, output, num_tokens, reduce, ub_reduce_inputs, rms_eps, timer, rms_weight, ~0u, slots,
                    ub_check_results, nullptr, &sentinel_mode, combine_bank_row_offset);
                if (epilogue_done and reduce_done)
                    return true;
                uint32_t cur_pending = 0;
                #pragma unroll
                for (uint32_t s = 0; s < kPreloadStages; ++ s)
                    cur_pending += slots[s].pending;
                if (reduce.num_remaining_tokens != prev_rem or reduce.token_idx != prev_tok or cur_pending != prev_pending) {
                    sentinel_backoff = kSentinelBackoffMinCycles;
                } else {
                    comm::backoff(sentinel_backoff);
                    if (sentinel_backoff < kSentinelBackoffMaxCycles)
                        sentinel_backoff <<= 1;
                }
                return false;
            }
        } else {
            const uint32_t prev_rem = reduce.num_remaining_tokens;
            const bool reduce_done = advance_combine_reduce<kWorkspace, kRMSNorm, true, kPreloadStages, 0>(
                buffer, output, num_tokens, reduce, ub_reduce_inputs, rms_eps, timer, rms_weight, ~0u, slots,
                ub_check_results, nullptr, &sentinel_mode, combine_bank_row_offset);
            if (poll_epilogue() and reduce_done)
                return true;
            if constexpr (kLowLatency) {
                if (reduce.num_remaining_tokens == prev_rem)
                    comm::backoff();
            }
            return false;
        }
    }, [&]() __aicore__ {
        if ((kConfig.num_shared_experts > 0 and not reduce.shared_output_ready) or (kConfig.combine_sentinel and not aiv1_push_done)) {
            comm::print_local_timeout(rank_idx);
            return;
        }
        // This is the last observed blocker; token_idx already points to the next probe
        const uint32_t peer_idx = reduce.blocking_rank_idx;
        if constexpr (kConfig.combine_sentinel) {
            const uint32_t stuck_tok = kProbeBatchTokens > 0 ?
                (sentinel_poll.pending_count > 0 ? sentinel_poll.pending[0].tok : reduce.token_idx) :
                reduce.token_idx;
            __asc_aicore::printf("MegaMoE sentinel wait timeout: rank=%u aiv=%u tok=%u blocking_rank=%u sentinel_hits=%u remaining=%u\n",
                                 rank_idx, aiv_idx, stuck_tok, peer_idx, reduce.last_sentinel_hits, reduce.num_remaining_tokens);
        } else {
            comm::print_peer_timeout(rank_idx, aiv_idx, peer_idx,
                asc_load_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx)), false);
        }
    });

    timer.end(AIV_FINAL_REDUCE_POLL);
    // Empty ranks also wait for peer writes before the next invocation reuses scratch.
    // Under combine_sentinel, cross-rank retirement is deferred to the next build_metadata's retired->epoch check.
    if constexpr (not kConfig.combine_sentinel) {
        timer.start(AIV_FINAL_CROSS_RANK_WAIT);
        for (uint32_t peer_idx = aiv_idx; peer_idx < kConfig.num_ranks; peer_idx += kNumAIVs) {
            const auto ready_prefix_ptr = kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx);
            comm::wait_until([&]() __aicore__ {
                if (asc_load_dev(ready_prefix_ptr) == ~uint64_t{0})
                    return true;
                comm::backoff();
                return false;
            }, [&]() __aicore__ {
                comm::print_peer_timeout(rank_idx, aiv_idx, peer_idx, asc_load_dev(ready_prefix_ptr), true);
            });
        }
        timer.end(AIV_FINAL_CROSS_RANK_WAIT);
    }
}

// AIV0: FP4 weights -> FP8 NZ -> L1B
template <const auto& kWorkspace, bool kLowLatency, bool kRMSNorm, typename rmsnorm_type, bool kTimer>
__aicore__ inline void aiv0_weight_pipeline(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                            uint32_t num_tokens, uint32_t rank_idx, CombineReduceState<kWorkspace>& reduce,
                                            uint32_t num_routed_m_blocks, uint32_t phase0_blocks,
                                            const layout::Weights& weights, uint32_t core_idx, __gm__ rmsnorm_type* rms_weight,
                                            float rms_eps, PipelineTimer<kTimer>& timer) {
    constexpr auto& kConfig = kWorkspace.config;

    constexpr uint32_t FRAC_K = get_frac_k<uint8_t>();
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);

    // Weight staging; final reduction reuses UB after MTE3 drains
    constexpr ub_ptr<uint8_t> ub_fp4(1, L0BSizeBytes / 2);
    constexpr ub_ptr<uint8_t> ub_nz(1, L0BSizeBytes, ub_fp4.offset(kNumFP4Stages));
    // Large-batch streaming mode (!kLowLatency) keeps 1 NZ slot to reserve UB for early combine reduction
    constexpr uint32_t kNumNZStages = kLowLatency ? 2 : 1;
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kWorkspace, kRMSNorm, rmsnorm_type>(ub_nz.offset(1));
    static_assert(ub_nz.offset(kNumNZStages) <= UBSizeBytes and ub_reduce_inputs.shape_n > 0, "AIV0 UB overflow");

    if constexpr (not kLowLatency and kRMSNorm)
        static_assert(ub_reduce_inputs.addr + kConfig.hidden * (2 * sizeof(rmsnorm_type)) + sizeof(vector_float) <= UBSizeBytes);

    // Initialize UB reuse credits; AIC releases the initial L1B credits
    notify<PIPE_V, PIPE_MTE2, kNumFP4Stages>(kFP4Empty);
    notify<PIPE_MTE3, PIPE_V, kNumNZStages>(kNZEmpty);

    sched::LinearTaskState schedule{{0, 0, ~0u, ~0u}};
    sched::ExpertCursor<kWorkspace, kLowLatency> expert_cursors[2]{{.rank_idx = rank_idx}, {.rank_idx = rank_idx}};
    uint32_t fp4_stage_idx = 0, nz_stage_idx = 0;
    uint32_t l1b_stage_idx = 0;

    while (true) {
        sched::BlockPhase block_phase;
        const auto task_idx = sched::take_linear_task<kWorkspace, kLowLatency>(num_tokens, num_routed_m_blocks, schedule, core_idx, block_phase, true, phase0_blocks, buffer);
        if (block_phase == sched::BlockPhase::kDone)
            break;

        // Select task weights
        const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1;
        const uint32_t num_n_blocks = is_linear1 ? kConfig.get_num_linear1_n_blocks() : kConfig.get_num_linear2_n_blocks();
        const uint32_t num_k = is_linear1 ? kConfig.hidden : kConfig.intermediate_hidden;
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        expert_cursors[layer_idx].advance_to(buffer, pool_block_idx);
        const auto weight_l2_hint = pool_block_idx + 1 < expert_cursors[layer_idx].pool_block_end ?
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : (expert_cursors[layer_idx].num_expert_m_blocks > 1 ?
                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP);
        const uint64_t weight_block_idx =
            static_cast<uint64_t>(expert_cursors[layer_idx].local_expert_idx) * num_n_blocks + n_block_idx;
        const auto weight_data = (is_linear1 ? weights.l1.data : weights.l2.data) +
                                 weight_block_idx * BLOCK_N * (num_k / 2);

        const auto prologue_event = is_linear1 ? AIV_GMM1_PROLOGUE_ISSUE : AIV_GMM2_PROLOGUE_ISSUE;
        // Large-batch mode can yield to reduction between K blocks. Record the
        // individual work units there, not one envelope across the yields.
        uint32_t prologue_trace = 0;
        if constexpr (kLowLatency)
            prologue_trace = timer.begin(prologue_event);
        for (uint32_t k_idx = 0; k_idx < num_k; k_idx += BLOCK_K) {
            if constexpr (not kLowLatency)
                prologue_trace = timer.begin(prologue_event);
            // valid_k remains a multiple of MAD_K, including the final K block
            const uint32_t valid_k = min(BLOCK_K, num_k - k_idx);

            // Load packed FP4
            wait<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
            copy_gm_to_ub(ub_fp4[fp4_stage_idx],
                          const_cast<__gm__ uint8_t*>(weight_data + static_cast<uint64_t>(k_idx) * BLOCK_N / 2),
                          valid_k * BLOCK_N / 2, weight_l2_hint);
            notify<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);

            // Expand FP4 to FP8 NZ at 1/64 scale; weight SFs compensate
            wait<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);
            wait<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
            vf_cast_fp4_to_fp8_scaled<BLOCK_N * BLOCK_K>(ub_fp4[fp4_stage_idx].ptr(), ub_nz[nz_stage_idx].ptr());
            notify<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
            notify<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);

            // Publish L1B to AIC
            wait<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);
            wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, l1b_stage_idx);
            asc_copy_ub2l1(l1b[l1b_stage_idx].template ptr<uint8_t>(), ub_nz[nz_stage_idx].ptr(), BLOCK_K / FRAC_K, BLOCK_N, 0, 0);
            notify_intra_block<PIPE_MTE3, 0>(kL1BFull, l1b_stage_idx);
            notify<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
            fp4_stage_idx = (fp4_stage_idx + 1) % kNumFP4Stages;
            nz_stage_idx = (nz_stage_idx + 1) % kNumNZStages;
            l1b_stage_idx = (l1b_stage_idx + 1) % kNumL1BStages;
            if constexpr (not kLowLatency) {
                timer.finish(prologue_event, prologue_trace);
                advance_combine_reduce<kWorkspace, kRMSNorm>(buffer, output, num_tokens, reduce, ub_reduce_inputs, rms_eps, timer, rms_weight, 1);
            }
        }
        if constexpr (kLowLatency)
            timer.finish(prologue_event, prologue_trace);
    }
}

// AIC: shared and routed GEMMs
template <const auto& kWorkspace, bool kLowLatency, bool kTimer>
__aicore__ inline void aic_gemm_pipeline(__gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t rank_idx,
                                         const layout::Weights& weights, uint32_t core_idx, PipelineTimer<kTimer>& timer) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr bool kHasSharedExperts = kConfig.num_shared_experts > 0;
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BLOCK_M, BLOCK_K, 0);
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, l1a.offset(kNumL1AStages));
    constexpr uint32_t kNumSFPairsPerChunk = (L1SizeBytes - l1b.offset(kNumL1BStages)) / (kNumSFStages * (BLOCK_M + BLOCK_N) * sizeof(int16_t));
    constexpr l1_ptr<int16_t> l1_sfa(BLOCK_M, kNumSFPairsPerChunk, l1b.offset(kNumL1BStages));
    constexpr l1_ptr<int16_t> l1_sfb(BLOCK_N, kNumSFPairsPerChunk, l1_sfa.offset(kNumSFStages));
    // FIX destination in AIV1 UB, matching aiv1_epilogue_comm
    constexpr ub_ptr<bfloat16_t> ub_accum(STORE_BLOCK_M, BLOCK_N);
    static_assert(kNumSFPairsPerChunk > 0 and kNumSFPairsPerChunk % (BLOCK_K / MX_SF_DIVISOR) == 0);
    static_assert(l1_sfb.offset(kNumSFStages) <= L1SizeBytes, "L1 overflow");

    const auto num_issued_gemms_ptr = kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx);
    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0;
    const bool reuse_shared_weights = num_shared_m_blocks > 1;
    const auto routed_output = kWorkspace.routed.output.get_ptr(buffer);
    const auto combine_input = kWorkspace.combine_input.get_ptr(buffer);

    // Initialize reuse credits
    asc_set_mmad_direction_n();
    notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
    notify<PIPE_MTE1, PIPE_MTE2, kNumL1AStages>(kL1AEmpty);
    notify<PIPE_MTE1, PIPE_MTE2, kNumSFStages>(kSFEmpty);

    sched::LinearTaskState schedule;
    sched::ExpertCursor<kWorkspace, kLowLatency> expert_cursors[2]{{.rank_idx = rank_idx}, {.rank_idx = rank_idx}};
    uint32_t l1_stage_idx = 0;
    uint32_t sf_stage_idx = 0;
    uint32_t num_issued_gemms = 0;
    bool routed_l1b_initialized = false;
    uint32_t l0a_stage_idx = 0, l0b_stage_idx = 0;
    bool wait_before_l0a_load = true;
    uint32_t num_routed_m_blocks = 0;  // Routed pool only; shared blocks are separate
    uint32_t phase0_blocks = 0;
    bool metadata_ready = false;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

    while (true) {
        sched::BlockPhase block_phase;
        const auto task_idx = sched::take_linear_task<kWorkspace, kLowLatency>(
            num_tokens, num_routed_m_blocks, schedule, core_idx, block_phase, metadata_ready, phase0_blocks, buffer);
        if (block_phase == sched::BlockPhase::kDone)
            break;
        if (block_phase == sched::BlockPhase::kNone) {
            // Consume metadata before routed L1B reuses the same intra-block event
            timer.start(AIC_METADATA_WAIT);
            wait_intra_block<PIPE_S, 0>(kMetadataFull);
            timer.end(AIC_METADATA_WAIT);
            num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;
            if constexpr (kConfig.pod_union_phases)
                phase0_blocks = asc_load_dev(kWorkspace.pod_phase0_blocks.get_ptr(buffer));
            metadata_ready = true;
            continue;
        }

        // Decode the GEMM task
        const bool is_shared = block_phase == sched::BlockPhase::kSharedLinear1 or block_phase == sched::BlockPhase::kSharedLinear2;
        const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1 or block_phase == sched::BlockPhase::kSharedLinear1;

        // Shared experts widen Linear1 N and Linear2 K
        const uint32_t intermediate_hidden = is_shared ? kConfig.shared_intermediate_hidden : kConfig.intermediate_hidden;
        const uint32_t num_linear1_n_blocks = intermediate_hidden / (BLOCK_N / 2);
        const uint32_t num_n_blocks = is_linear1 ? num_linear1_n_blocks : kConfig.hidden / BLOCK_N;
        const uint32_t num_k = is_linear1 ? kConfig.hidden : intermediate_hidden;
        const uint32_t num_sf_pairs = num_k / MX_SF_DIVISOR;
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        const uint32_t valid_m = is_shared ? min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M) :
            expert_cursors[layer_idx].advance_to(buffer, pool_block_idx);
        const auto weight_sf_l2_hint = (is_shared ? reuse_shared_weights : pool_block_idx + 1 < expert_cursors[layer_idx].pool_block_end) ?
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP;
        const uint32_t aligned_valid_m = aligned(valid_m, FRAC_MN);
        const uint64_t weight_block_idx = is_shared ? n_block_idx :
            static_cast<uint64_t>(expert_cursors[layer_idx].local_expert_idx) * num_n_blocks + n_block_idx;
        const uint64_t sf_offset = weight_block_idx * num_sf_pairs * BLOCK_N;
        const auto task_weights = is_linear1 ? (is_shared ? weights.shared_l1 : weights.l1) : (is_shared ? weights.shared_l2 : weights.l2);

        // Hand L1B over to AIV0 after shared tasks
        if (not is_shared and not routed_l1b_initialized) {
            l1_stage_idx = 0;
            notify_intra_block<PIPE_MTE1, 0, kNumL1BStages>(kL1BEmpty);
            routed_l1b_initialized = true;
        }

        // Select input data and scales
        const uint32_t input_block_idx = is_shared ? pool_block_idx : kConfig.get_ring_block_idx(pool_block_idx);
        const auto input_layout = is_linear1 ?
            (is_shared ? kWorkspace.input.acts : kWorkspace.routed.l1_acts) :
            (is_shared ? kWorkspace.shared_l2_acts : kWorkspace.routed.l2_acts);
        const uint64_t input_m_idx = static_cast<uint64_t>(input_block_idx) * BLOCK_M;
        const auto input = input_layout.data.get_ptr(buffer, input_m_idx * num_k);
        const auto input_sf = input_layout.sf.get_ptr(buffer, input_m_idx * num_sf_pairs);

        const auto gemm_event = is_shared ? (is_linear1 ? AIC_SHARED_GMM1_ISSUE : AIC_SHARED_GMM2_ISSUE)
                                          : (is_linear1 ? AIC_GMM1_ISSUE : AIC_GMM2_ISSUE);
        uint32_t gemm_trace = 0;
        const auto compute = [&]<uint32_t MAD_M>() __aicore__ {
            constexpr uint32_t MAD_N = MMAConfig<MAD_M>::MAD_N, MAD_K = MMAConfig<MAD_M>::MAD_K;
            constexpr l0a_ptr<float8_e4m3_t> l0a(MAD_M, MAD_K);
            constexpr l0b_ptr<float8_e4m3_t> l0b(MAD_N, MAD_K);
            constexpr l0c_ptr<float> l0c(MAD_M, MAD_N);
            for (uint32_t k_idx = 0; k_idx < num_k; k_idx += BLOCK_K) {
                // valid_k remains a multiple of MAD_K, including the final K block
                const uint32_t valid_k = min(BLOCK_K, num_k - k_idx);
                const uint32_t sf_pair_idx = k_idx / MX_SF_DIVISOR;
                const uint32_t num_chunk_pairs = min(kNumSFPairsPerChunk, num_sf_pairs - sf_pair_idx);

                // Load shared FP8 weights
                if (is_shared) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);
                    const uint64_t weight_offset = weight_block_idx * BLOCK_N * num_k;
                    asc_set_gm2l1_loop_size(1, 1);
                    asc_copy_gm2l1_align(l1b[l1_stage_idx].template ptr<uint8_t>(),
                                         const_cast<__gm__ uint8_t*>(task_weights.data + weight_offset + k_idx * BLOCK_N),
                                         1, BLOCK_N * valid_k, 0, 0, false,
                                         reuse_shared_weights ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                         BLOCK_N * BLOCK_K, BLOCK_N * BLOCK_K);
                }

                // Load weight scales once per SF chunk
                if (sf_pair_idx % kNumSFPairsPerChunk == 0) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                    copy_gm_to_l1_mx(l1_sfb[sf_stage_idx],
                                     gm_ptr<int16_t, Major::MN>(BLOCK_N, reinterpret_cast<uintptr_t>(task_weights.sf + sf_offset + sf_pair_idx * BLOCK_N)),
                                     BLOCK_N, num_chunk_pairs, weight_sf_l2_hint);
                }

                // Prefetch independent weights before waiting for activations
                if (k_idx == 0 and (not is_shared or not is_linear1)) {
                    TimerScope<kTimer> trace(timer, is_linear1 ? AIC_GMM1_WAIT : AIC_GMM2_WAIT);
                    comm::wait_for_block<kWorkspace>(buffer, rank_idx,
                                                     is_linear1 ? layout::kDispatched : layout::kLinear1Ready,
                                                     (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx,
                                                     is_linear1 ? kNumAICores : num_linear1_n_blocks);
                }
                if (k_idx == 0)
                    gemm_trace = timer.begin(gemm_event);

                // Load activations and scales
                if (not is_shared)
                    wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);
                copy_gm_to_l1(l1a[l1_stage_idx],
                              gm_ptr<float8_e4m3_t, Major::K>(num_k, reinterpret_cast<uintptr_t>(input + k_idx)),
                              valid_m, valid_k, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx);

                if (sf_pair_idx % kNumSFPairsPerChunk == 0) {
                    if (is_linear1) {
                        copy_gm_to_l1_mx(l1_sfa[sf_stage_idx],
                                         gm_ptr<int16_t, Major::K>(num_sf_pairs, reinterpret_cast<uintptr_t>(input_sf + sf_pair_idx)),
                                         valid_m, num_chunk_pairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    } else {
                        copy_gm_to_l1_mx(l1_sfa[sf_stage_idx],
                                         gm_ptr<int16_t, Major::MN>(BLOCK_M, reinterpret_cast<uintptr_t>(input_sf + sf_pair_idx * BLOCK_M)),
                                         valid_m, num_chunk_pairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    }

                    // One completion covers both scale loads on the same MTE2 queue
                    notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                }

                // Wait for L1 inputs
                wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx);
                if (not is_shared)
                    wait_intra_block<PIPE_MTE1, 0>(kL1BFull, l1_stage_idx);

                // Double-buffer A and B across K
                for (uint32_t k_mad_idx = 0; k_mad_idx < valid_k; k_mad_idx += MAD_K) {
                    const uint32_t sf_pair_idx_in_chunk = (sf_pair_idx + k_mad_idx / MX_SF_DIVISOR) % kNumSFPairsPerChunk;
                    const auto l0a_mad = l0a[l0a_stage_idx].as_mad_aligned(aligned_valid_m, MAD_K);
                    // A reuse is covered by the preceding split-N B wait, or this B wait.
                    if (wait_before_l0a_load)
                        wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                    copy_l1_to_l0a(l0a_mad, l1a[l1_stage_idx], 0, k_mad_idx);
                    if (sf_pair_idx % kNumSFPairsPerChunk == 0 and k_mad_idx == 0)
                        wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                    copy_l1_to_l0a_mx(l0a_mad, l1_sfa[sf_stage_idx], 0, sf_pair_idx_in_chunk, MAD_K);
                    const bool is_last_k = k_idx + k_mad_idx + MAD_K == num_k;

                    for (uint32_t n_idx = 0; n_idx < BLOCK_N; n_idx += MAD_N) {
                        const auto l0c_mad = l0c[n_idx / MAD_N].as_mad_aligned(aligned_valid_m, MAD_N);
                        if (n_idx != 0 or not wait_before_l0a_load)
                            wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                        const auto l0b_stage = l0b_ptr<float8_e4m3_t>(MAD_N, MAD_K, l0b_stage_idx * (L0BSizeBytes / kNumL0Stages));
                        copy_l1_to_l0b(l0b_stage, l1b[l1_stage_idx], n_idx, k_mad_idx);
                        copy_l1_to_l0b_mx(l0b_stage, l1_sfb[sf_stage_idx], n_idx, sf_pair_idx_in_chunk, MAD_K);
                        // B readiness also covers the earlier A/scales loads on the same MTE1 queue
                        notify<PIPE_MTE1, PIPE_M>(kL0Full, l0b_stage_idx);
                        wait<PIPE_MTE1, PIPE_M>(kL0Full, l0b_stage_idx);
                        mad(l0c_mad, l0a_mad, l0b_stage, aligned_valid_m, MAD_N, MAD_K,
                            is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                            k_idx + k_mad_idx == 0);
                        notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                        l0b_stage_idx = (l0b_stage_idx + 1) % kNumL0Stages;
                        if (not is_last_k)
                            continue;

                        if (n_idx == 0 and block_phase == sched::BlockPhase::kLinear2 and pool_block_idx >= kConfig.get_num_ring_blocks()) {
                            const uint32_t old_block = pool_block_idx - kConfig.get_num_ring_blocks();
                            const uint32_t block_end = sched::combine_window_end<kWorkspace, kLowLatency>(buffer, old_block, num_routed_m_blocks, phase0_blocks);
                            comm::wait_for_block<kWorkspace>(buffer, rank_idx, layout::kCombineSent,
                                                             num_shared_m_blocks + block_end - 1, kNumAICores);
                        }
                        // One epilogue credit covers BLOCK_N columns
                        const uint32_t fix_step_m = is_linear1 ? STORE_BLOCK_M : valid_m;
                        for (uint32_t m_idx_in_block = 0; m_idx_in_block < valid_m; m_idx_in_block += fix_step_m) {
                            const uint32_t fix_stage_idx = is_linear1 ? m_idx_in_block / STORE_BLOCK_M : num_issued_gemms % kNumEpilogueStages;
                            if (n_idx == 0)
                                wait_intra_block<PIPE_FIX, 1>(is_linear1 ? kLinear1Empty : kLinear2Empty, fix_stage_idx);
                            if (is_linear1) {
                                copy_l0c_to_ub(ub_ptr<bfloat16_t>(STORE_BLOCK_M, BLOCK_N, ub_accum[fix_stage_idx].addr + n_idx * sizeof(bfloat16_t)), l0c_mad.offset_nz_m(m_idx_in_block),
                                               min(STORE_BLOCK_M, valid_m - m_idx_in_block), MAD_N, asc_dual_dst_mode::DUAL_DST_DISABLE, 1);
                            } else {
                                // Store shared output to combine; routed output to the ring
                                const auto output_base = is_shared ? combine_input : routed_output;
                                const uint64_t output_m_idx = is_shared ?
                                    kConfig.get_combine_m_idx(kConfig.num_topk, static_cast<uint64_t>(pool_block_idx) * BLOCK_M) :
                                    kConfig.get_ring_m_idx(pool_block_idx);
                                copy_l0c_to_gm(output_base + output_m_idx * kConfig.hidden + n_block_idx * BLOCK_N + n_idx, l0c_mad, valid_m, MAD_N, kConfig.hidden, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
                            }
                            if (n_idx + MAD_N == BLOCK_N)
                                notify_intra_block<PIPE_FIX, 1>(is_linear1 ? kLinear1Full : kLinear2Full, fix_stage_idx);
                        }
                    }
                    wait_before_l0a_load = BLOCK_N == MAD_N;
                    l0a_stage_idx = (l0a_stage_idx + 1) % kNumL0Stages;
                }

                // Release L1 after the last L0 load
                if (not is_shared)
                    notify_intra_block<PIPE_MTE1, 0>(kL1BEmpty, l1_stage_idx);
                notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);
                l1_stage_idx = (l1_stage_idx + 1) % kNumL1AStages;
                if ((sf_pair_idx + BLOCK_K / MX_SF_DIVISOR) % kNumSFPairsPerChunk == 0 or k_idx + valid_k == num_k) {
                    notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                    sf_stage_idx = (sf_stage_idx + 1) % kNumSFStages;
                }
            }
        };
        if (valid_m <= 128)
            compute.template operator()<128>();
        else
            compute.template operator()<BLOCK_M>();

        asc_store_dev(num_issued_gemms_ptr, ++ num_issued_gemms);
        // Issued is a scheduling credit, not FIX retirement.
        timer.finish(gemm_event, gemm_trace);
        if constexpr (kTimer) {
            if (not is_shared and is_linear1)
                timer.annotate(AIC_GMM1_ISSUE, gemm_trace, pool_block_idx);
        }
    }
    timer.start(AIC_END_SYNC);
    if constexpr (kHasSharedExperts)
        asc_sync_data_barrier(DSB_DDR);
    asc_sync_block_wait(PIPE_S, kCleanupReadyID);
    // Each AIC has observed both local readers; join before clearing shared controls.
    asc_sync_inter_arrive(PIPE_MTE2, kPayloadRetiredID);
    asc_sync_inter_wait(PIPE_S, kPayloadRetiredID);
    timer.end(AIC_END_SYNC);
    for (uint32_t stage_idx = 0; stage_idx < layout::kNumProgressStages; ++ stage_idx)
        for (uint32_t counter_idx = core_idx; counter_idx < (num_shared_m_blocks + num_routed_m_blocks) * layout::kNumProgressShards; counter_idx += kNumAICores)
            asc_store_dev(kWorkspace.progress.blocks.get_ptr(buffer, stage_idx * kWorkspace.num_max_progress_blocks * layout::kNumProgressShards + counter_idx), uint32_t{0});
    asc_store_dev(kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx), uint32_t{0});
    asc_store_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx), uint8_t{0});
    if constexpr (not kConfig.combine_sentinel) {
        for (uint32_t peer_idx = core_idx; peer_idx < kConfig.num_ranks; peer_idx += kNumAICores)
            asc_store_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx), uint64_t{0});
    }
    if (core_idx == 0) {
        asc_store_dev(routed_m_block_count_ptr, uint32_t{0});
        if constexpr (kConfig.pod_union_phases)
            asc_store_dev(kWorkspace.pod_phase0_blocks.get_ptr(buffer), uint32_t{0});
        if constexpr (kConfig.pod_union_sync == layout::PodUnionSync::kV3)
            asc_store_dev(kWorkspace.pod_phase0_drained.get_ptr(buffer), uint32_t{0});
        if constexpr (kConfig.pod_union_fixed_m)
            asc_store_dev(kWorkspace.pod_v4_schedule_ready.get_ptr(buffer), uint32_t{0});
        const uint64_t epoch = asc_load_dev(kWorkspace.dispatch_epoch.get_ptr(buffer));
        const auto retired = kWorkspace.retired.get_ptr(buffer);
        // Publish the epoch after recording the preceding metadata extent and active token count.
        asc_store_dev(&retired->num_experts, uint64_t{kConfig.num_experts});
        asc_store_dev(&retired->metadata_end, kWorkspace.src_token_metadata.offset + kConfig.num_src_indices * sizeof(uint64_t));
        asc_store_dev(&retired->reserved, uint64_t{num_tokens});
        asc_store_dev(&retired->epoch, epoch);
    }
    asc_sync_data_barrier(DSB_DDR);
}

#if DEEP_GEMM_COMBINE_URMA
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kCombineWqeDone{7};
constexpr uint32_t kCombineWqeRows = 64;
#endif

// AIV1: epilogue, dispatch, and combine
template <const auto& kWorkspace, bool kLowLatency, bool kRMSNorm, bool kNoDispatch, typename rmsnorm_type, bool kTimer>
__aicore__ inline void aiv1_epilogue_comm(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                          uint32_t num_tokens, uint32_t rank_idx,
                                          CombineReduceState<kWorkspace>& reduce,
                                          float activation_clamp, uint32_t core_idx, const layout::SymBuffer& sym_buffer,
                                          __gm__ rmsnorm_type* rms_weight, float rms_eps, PipelineTimer<kTimer>& timer
#if DEEP_GEMM_COMBINE_URMA
                                          , __gm__ void* urma_channels, __gm__ int32_t* urma_rows
#endif
                                          ) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr bool kHasSharedExperts = kConfig.num_shared_experts > 0;
    constexpr uint32_t num_first_wave_blocks = ceil_div(kNumAICores, kConfig.get_num_linear1_n_blocks());

    constexpr uint32_t kNumOutputSFPairs = 2;
    constexpr uint32_t kNumUBAlignmentBytes = 32;

    // AIV1 UB with early reduction (bytes); H=hidden
    // Region        Buffers  Bytes/buffer
    // FIX accum           2  STORE_BLOCK_M * BLOCK_N * 2
    // Route weights       1  STORE_BLOCK_M * 4
    // Output SF           2  STORE_BLOCK_M * 4
    // Pull tokens         3  H
    // Pull SF             3  align(H/32, 32)
    // Peer offsets        1  num_ranks * 8
    // Progress delta      1  32: [1, 0, ..., 0] for atomic publication
    // Push tokens         3  H * 2
    // Early reduce        2  Remaining UB, rounded down to whole vectors
    // Without early reduction, push expands into available UB up to kNumPushStages
    // Peer offsets and push tokens start at 32-byte boundaries
    // Final reduce reuses UB from offset 0 after MTE3 stores complete
    constexpr ub_ptr<bfloat16_t> ub_accum(STORE_BLOCK_M, BLOCK_N);
    constexpr ub_ptr<float> ub_route_weights(1, STORE_BLOCK_M, ub_accum.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> ub_output_sf(kNumOutputSFPairs, STORE_BLOCK_M, ub_route_weights.offset(1));

    constexpr ub_ptr<float8_e4m3_t> ub_pull_token(1, kConfig.hidden, ub_output_sf.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> ub_pull_sf(1, aligned(kConfig.num_input_sf_pairs * sizeof(int16_t), kNumUBAlignmentBytes) / sizeof(int16_t),
                                         ub_pull_token.offset(kNumPullStages));

    constexpr ub_ptr<int64_t> ub_offsets(1, kConfig.num_ranks, aligned(ub_pull_sf.offset(kNumPullStages), kNumUBAlignmentBytes));

    // Progress stays separate; push and early reduction share only the optional stages
    constexpr ub_ptr<uint32_t> ub_progress_delta(1, kNumUBAlignmentBytes / sizeof(uint32_t), aligned(ub_offsets.offset(1), kNumUBAlignmentBytes));
    constexpr ub_ptr<bfloat16_t> ub_push_token(1, kConfig.hidden, ub_progress_delta.offset(1));
    constexpr ub_ptr<uint64_t> ub_ready_sentinel(1, kDataBlockBytes / sizeof(uint64_t), UBSizeBytes - (kLowLatency ? kDataBlockBytes : 0));
    static_assert(ub_push_token.offset(kNumPushStagesWithEarlyReduce) <= ub_ready_sentinel.addr, "AIV1 push UB overflow");
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kWorkspace, kRMSNorm, rmsnorm_type>(ub_push_token.offset(kNumPushStagesWithEarlyReduce));
    if constexpr (not kLowLatency and kRMSNorm)
        static_assert(ub_reduce_inputs.addr + kConfig.hidden * (2 * sizeof(rmsnorm_type)) + sizeof(vector_float) <= UBSizeBytes);
    constexpr uint32_t num_push_stages_in_ub = (ub_ready_sentinel.addr - ub_push_token.addr) / ub_push_token.size_per_stage();
    constexpr uint32_t num_push_stages =
#if DEEP_GEMM_COMBINE_URMA
        3;
#else
        kLowLatency ? (num_push_stages_in_ub < kNumPushStages ? num_push_stages_in_ub : kNumPushStages) : kNumPushStagesWithEarlyReduce;
#endif

    static_assert(kLowLatency or (ub_reduce_inputs.offset(kNumReduceStages) <= UBSizeBytes and ub_reduce_inputs.shape_n > 0), "AIV1 UB overflow");

    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0;

    notify_intra_block<PIPE_MTE3, 1, kNumEpilogueStages>(kLinear1Empty);
    notify_intra_block<PIPE_S, 1, kNumEpilogueStages>(kLinear2Empty);
    notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
    notify<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);

    const auto routed_output = kWorkspace.routed.output.get_ptr(buffer);
    bool lag_enabled = false;
#if DEEP_GEMM_COMBINE_URMA
    static_assert(kLowLatency and layout::supports_combine_urma(kConfig.num_ranks));
    using JettyState = urma::State<kConfig.num_ranks>;
    constexpr uint32_t jetty_state_addr = aligned(ub_push_token.offset(num_push_stages), uint32_t{32});
    constexpr uint32_t wqe_addr = aligned(jetty_state_addr + static_cast<uint32_t>(sizeof(JettyState)), uint32_t{64});
    static_assert(wqe_addr + (kCombineWqeRows + 1) * urma::kNumWQEBBBytes <= ub_ready_sentinel.addr);
    auto jetty_state = reinterpret_cast<__ubuf__ JettyState*>(static_cast<uint64_t>(jetty_state_addr));
    urma::Jetty<kConfig.num_ranks, 1, kCombineWqeRows + 1, kCombineWqeDone> jetty(
        jetty_state, ub_ptr<uint64_t>(1, 1, wqe_addr).ptr(), urma_channels, rank_idx, core_idx);
    const uint32_t batch_rows = num_tokens > 256 ? 32u : kCombineWqeRows;
    const uint32_t overlap_rows = num_tokens <= 128 ? 1u : (num_tokens <= 256 ? 4u : 16u);
    const uint32_t initial_urma_head = jetty_state->head;
    const uint32_t initial_urma_completions = jetty_state->completions;
    const auto retire_urma = [&]() __aicore__ {
        comm::wait_until([&]() __aicore__ { return jetty.poll() == jetty_state->completions; },
                         [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
        jetty_state->start_head = jetty_state->head;
    };
    const auto submit_urma = [&]() __aicore__ {
        if (jetty.num_written_wqes == 0)
            return;
        // 验证 V5 Lag 的多目标写回是否需要独立的 SQ completion 边界。
        if (lag_enabled) {
            jetty.append_checkpoint(jetty_state->head);
            jetty.advance_checkpoint();
        } else {
            jetty.checkpoint_last_write();
        }
        jetty.flush_stage();
        // 等 WQE DMA 完成，再敲 doorbell。单独的槽信用留给下一批 begin_stage。
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
        jetty.commit();
    };
#endif

    uint32_t num_routed_m_blocks = 0;  // Routed pool only; shared blocks are separate
    uint32_t phase0_blocks = 0;
    bool phase0_released = !kConfig.pod_union_phases;
    // 混合段三遍：组内只拉；跨组拉和写；最后补组内写。
    uint32_t v4_begin = 0, v4_end = 0, v4_group = 0, v4_pass = 0;
    bool v4_mixed = false;
    uint32_t lag_split = 0;
    auto lag_phase = layout::PodLagPhase::kD1;
    bool metadata_ready = false;
    uint64_t combine_bank_row_offset = 0;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

    for (uint32_t i = 0; i < ub_progress_delta.shape_n; ++ i)
        ub_progress_delta.ptr()[i] = i == 0;
    if constexpr (kLowLatency and not kConfig.combine_sentinel)
        ub_ready_sentinel.ptr()[0] = ~uint64_t{0};
    asc_sync_data_barrier(DSB_UB);
    copy_gm_to_ub(ub_offsets.template ptr<uint8_t>(), reinterpret_cast<__gm__ uint8_t*>(sym_buffer.offsets), 1, kConfig.num_ranks * sizeof(int64_t), kConfig.num_ranks * sizeof(int64_t));
    notify<PIPE_MTE2, PIPE_S>(kPeerOffsetsFull);
    wait<PIPE_MTE2, PIPE_S>(kPeerOffsetsFull);
    const auto publish_block_progress = [&](layout::ProgressStage stage, uint32_t slot_idx) __aicore__ {
        const auto progress = kWorkspace.progress.blocks.get_ptr(buffer, kConfig.get_progress_idx(stage, slot_idx, core_idx % layout::kNumProgressShards, kWorkspace.num_max_progress_blocks));
        // FIX has retired; only the other stages need to follow MTE3 stores.
        if (stage == layout::kLinear2Ready) {
            asc_atomic_add(progress, uint32_t{1});
            return;
        }
        asc_sync_data_barrier(DSB_DDR);
        // MTE3 orders payload stores before the progress atomic
        asc_sync_pipe(PIPE_MTE3);
        asc_set_atomic_add_int32();
        copy_ub_to_gm(progress, ub_progress_delta.ptr(), 1, ub_progress_delta.shape_n, kNumUBAlignmentBytes, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM);
        asc_set_atomic_none();
    };

    const auto num_issued_gemms_ptr = kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx);

    struct DispatchPullState {
        __gm__ uint32_t* src_m_end = nullptr;
        uint32_t pool_block_idx = 0;
        uint32_t stage_idx = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m;
        sched::ExpertCursor<kWorkspace, kLowLatency> expert;

        // Permute the concatenated source rows without changing their counts
        uint32_t src_m_stride = 1;
        uint32_t src_m_step = 0;
        uint32_t src_m_idx = 0;
        uint32_t src_rank_idx = 0;
        uint32_t src_first_rank = 0, src_prefix = 0, src_count = 0;
    };
    DispatchPullState pull{.m_idx_in_block = core_idx, .expert = {.rank_idx = rank_idx}};
    const auto next_src_row = [&](uint32_t current) __aicore__ {
        const uint32_t next = current + pull.src_m_step;
        return next < pull.src_count ? next : next - pull.src_count;
    };
    const auto consume_src_row = [&]() __aicore__ {
        const uint32_t next = next_src_row(pull.src_m_idx);
        if (next < pull.src_m_idx)
            pull.src_rank_idx = pull.src_first_rank;
        pull.src_m_idx = next;
    };

    // Burst the initial routed pull in low-latency mode
    const auto advance_dispatch_pull = [&]() __aicore__ {
        if (pull.m_idx_in_block == core_idx) {
            // Reuse input rows after all Linear1 N-blocks finish
            if (pull.pool_block_idx >= kConfig.get_num_ring_blocks() and
                    not comm::is_block_ready<kWorkspace>(buffer, layout::kLinear1Ready,
                                                        num_shared_m_blocks + pull.pool_block_idx - kConfig.get_num_ring_blocks(),
                                                        kConfig.get_num_linear1_n_blocks()))
                return;

            uint32_t expert_m_begin;
            pull.valid_m = pull.expert.advance_to(buffer, pull.pool_block_idx, &expert_m_begin, not metadata_ready);
            if (pull.valid_m == 0)
                return;
            if (expert_m_begin == 0 or (kConfig.pod_union_fixed_m and not lag_enabled)) {
                pull.src_m_end = kWorkspace.expert_src_m_end.get_ptr(buffer, pull.expert.local_expert_idx * kConfig.src_m_end_gm_stride);
                for (uint32_t src_rank_idx = 0; src_rank_idx < kConfig.num_ranks; src_rank_idx += kDCacheLineBytes / sizeof(uint32_t))
                    __asc_aicore::asc_dcci_single(pull.src_m_end + src_rank_idx);
            }
            if (kConfig.pod_union_fixed_m and not lag_enabled) {
                const auto rows = sched::get_pod_v4_rows(buffer, pull.expert, expert_m_begin, pull.valid_m, v4_group);
                pull.valid_m = rows.end;
                pull.m_idx_in_block = sched::get_owner_first_row(rows.begin, core_idx);
                if (pull.m_idx_in_block < pull.valid_m) {
                    constexpr uint32_t kLocalExperts = kConfig.num_experts / kConfig.num_ranks;
                    pull.src_count = rows.group_tokens;
                    pull.src_prefix = rows.src_prefix;
                    pull.src_first_rank = pull.src_rank_idx = rows.first_src_rank;
                    pull.src_m_stride = asc_load_dev(kWorkspace.expert_src_m_stride.get_ptr(
                        buffer, v4_group * kLocalExperts + pull.expert.local_expert_idx));
                    const uint32_t row = expert_m_begin + pull.m_idx_in_block - rows.expert_group_begin;
                    pull.src_m_idx = static_cast<uint64_t>(row) * pull.src_m_stride % pull.src_count;
                    pull.src_m_step = kNumAICores * pull.src_m_stride % pull.src_count;
                }
            } else {
                pull.src_count = pull.expert.num_expert_tokens;
                pull.src_prefix = pull.expert.src_m_begin;
                pull.src_first_rank = pull.expert.first_src_rank;
                if (expert_m_begin == 0) {
                    const uint32_t stride_idx = pull.expert.phase_major ? pull.expert.expert_visit : pull.expert.local_expert_idx;
                    pull.src_m_stride = asc_load_dev(kWorkspace.expert_src_m_stride.get_ptr(buffer, stride_idx));
                    if (pull.expert.phase_major)
                        pull.src_rank_idx = pull.src_first_rank;
                    pull.src_m_step = kNumAICores * pull.src_m_stride % pull.src_count;
                }
                pull.src_m_idx = static_cast<uint64_t>(expert_m_begin + core_idx) * pull.src_m_stride % pull.src_count;
                if (pull.src_rank_idx != pull.src_first_rank and
                    pull.src_m_idx + pull.src_prefix < pull.src_m_end[pull.src_rank_idx - 1])
                    pull.src_rank_idx = pull.src_first_rank;
            }
        }

        for (uint32_t step_idx = 0; step_idx < (kLowLatency ? ceil_div(BLOCK_M, kNumAICores) : kNumCommRowsPerStep) and pull.m_idx_in_block < pull.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = pull.m_idx_in_block;
            pull.m_idx_in_block += kNumAICores;
            const uint32_t stage_idx = pull.stage_idx;
            const uint64_t pool_m_idx = static_cast<uint64_t>(pull.pool_block_idx) * BLOCK_M + m_idx_in_block;
            const uint64_t ring_m_idx = kConfig.get_ring_m_idx(pull.pool_block_idx, m_idx_in_block);
            while (pull.src_m_idx + pull.src_prefix >= pull.src_m_end[pull.src_rank_idx])
                ++ pull.src_rank_idx;
            const uint32_t src_rank_idx = pull.src_rank_idx;
            const uint32_t peer_begin = src_rank_idx == 0 ? 0 : pull.src_m_end[src_rank_idx - 1] - pull.src_prefix;
            const uint32_t src_slot_idx = pull.src_m_idx - peer_begin;

            consume_src_row();
            const auto remote_base = layout::SymBuffer::map(buffer, src_rank_idx, ub_offsets.ptr());

            // Resolve the source token
            wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
            uint64_t token_metadata = 0;
            uint64_t second_metadata = 0;
            uint32_t src_token_stride = 0;
            if constexpr (kLowLatency) {
                const auto metadata_ptr = kWorkspace.fast_src_metadata.get_ptr(buffer,
                    kConfig.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx, src_slot_idx, layout::kNumFastSrcSlotsPerExpert));
                const auto trace = timer.begin(AIV_DISPATCH_WAIT);
                comm::wait_until([&]() __aicore__ {
                    if (((token_metadata = asc_load_dev(metadata_ptr)) & layout::kRecordArrivalBit) != 0)
                        return true;
                    comm::backoff();
                    return false;
                }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
                timer.finish(AIV_DISPATCH_WAIT, trace);
                timer.annotate(AIV_DISPATCH_WAIT, trace, pull.pool_block_idx);
                asc_store_dev(metadata_ptr, uint64_t{0});
                token_metadata &= ~uint64_t{layout::kRecordArrivalBit};

                // 首波只探一次下一行，不轮询；两行分别占用已有的相邻 UB 槽。
                // scale 行有 padding 的形状不能用下面的紧排 DMA。
                if constexpr (kConfig.num_input_sf_pairs * sizeof(int16_t) % kNumUBAlignmentBytes == 0) {
                    if (pull.pool_block_idx < num_first_wave_blocks and
                        dispatch_pair_room(m_idx_in_block, pull.valid_m, kNumAICores, stage_idx, kNumPullStages) and
                        pull.src_m_step != 0 and
                        dispatch_pair_same_peer(pull.src_m_idx, peer_begin, pull.src_m_end[src_rank_idx] - pull.src_prefix)) {
                        const auto second_ptr = kWorkspace.fast_src_metadata.get_ptr(buffer,
                            kConfig.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx,
                                pull.src_m_idx - peer_begin, layout::kNumFastSrcSlotsPerExpert));
                        const uint64_t candidate = asc_load_dev(second_ptr);
                        if ((candidate & layout::kRecordArrivalBit) != 0) {
                            second_metadata = candidate & ~uint64_t{layout::kRecordArrivalBit};
                            src_token_stride = dispatch_pair_stride(static_cast<uint32_t>(token_metadata) / kConfig.num_topk,
                                static_cast<uint32_t>(second_metadata) / kConfig.num_topk, kNumAICores);
                            if (src_token_stride != 0) {
                                wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx + 1);
                                asc_store_dev(second_ptr, uint64_t{0});
                                pull.src_rank_idx = src_rank_idx;
                                consume_src_row();
                                pull.m_idx_in_block += kNumAICores;
                                ++step_idx;
                            }
                        }
                    }
                }
            } else {
                token_metadata = asc_load_dev(kWorkspace.src_token_metadata.get_ptr(buffer,
                    kConfig.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx, src_slot_idx)));
            }
            const uint32_t token_topk_idx = static_cast<uint32_t>(token_metadata);
            const uint32_t src_token_idx = token_topk_idx / kConfig.num_topk;

            const uint32_t rows = src_token_stride != 0 ? 2 : 1;
            const uint32_t src_stride = rows == 2 ? src_token_stride : 1;
            const uint32_t dst_stride = rows == 2 ? kNumAICores : 1;
            pull.stage_idx = (stage_idx + rows) % kNumPullStages;
            constexpr uint32_t sf_bytes = kConfig.num_input_sf_pairs * sizeof(int16_t);
            const auto trace = timer.begin(AIV_DISPATCH_ISSUE);
            copy_gm_to_ub(ub_pull_token[stage_idx],
                          kWorkspace.input.acts.data.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.hidden),
                          rows, kConfig.hidden, src_stride * kConfig.hidden, kConfig.hidden,
                          kLowLatency ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            copy_gm_to_ub(ub_pull_sf[stage_idx].ptr(),
                          kWorkspace.input.acts.sf.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.num_input_sf_pairs),
                          rows, kConfig.num_input_sf_pairs, src_stride * sf_bytes,
                          kLowLatency ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            // 一个 Full 覆盖整个 MTE2 批次，MTE3 最后归还两份 Empty。
            notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);

            // Stage routed inputs
            wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
            copy_ub_to_gm(kWorkspace.routed.l1_acts.data.get_ptr(buffer, ring_m_idx * kConfig.hidden),
                          ub_pull_token[stage_idx].ptr(), rows, kConfig.hidden,
                          dst_stride * kConfig.hidden, kWriteThroughShare);
            copy_ub_to_gm(kWorkspace.routed.l1_acts.sf.get_ptr(buffer, ring_m_idx * kConfig.num_input_sf_pairs),
                          ub_pull_sf[stage_idx].ptr(), rows, kConfig.num_input_sf_pairs,
                          dst_stride * sf_bytes, kWriteThroughShare);
            notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
            if (rows == 2)
                notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx + 1);

            const auto store_route = [&](uint64_t dst, uint64_t metadata) __aicore__ {
                const uint32_t topk_idx = static_cast<uint32_t>(metadata);
                const uint64_t combine_m_idx = kConfig.get_combine_m_idx(topk_idx % kConfig.num_topk, topk_idx / kConfig.num_topk);
                asc_store_dev(kWorkspace.routed.topk_weights.template get_ptr<uint32_t>(buffer, dst), static_cast<uint32_t>(metadata >> 32));
                asc_store_dev(kWorkspace.routed.src_metadata.get_ptr(buffer, dst), static_cast<uint32_t>(combine_m_idx) | (src_rank_idx << 24));
            };
            store_route(pool_m_idx, token_metadata);
            if (rows == 2)
                store_route(pool_m_idx + kNumAICores, second_metadata);
            timer.finish(AIV_DISPATCH_ISSUE, trace);
            timer.annotate(AIV_DISPATCH_ISSUE, trace, pull.pool_block_idx, rows);
        }

        if (pull.m_idx_in_block >= pull.valid_m) {
            if (not kConfig.pod_union_fixed_m or not v4_mixed or v4_pass == 1) {
                const auto trace = timer.begin(AIV_DISPATCH_SYNC);
                publish_block_progress(layout::kDispatched, num_shared_m_blocks + pull.pool_block_idx);
                timer.finish(AIV_DISPATCH_SYNC, trace);
                timer.annotate(AIV_DISPATCH_SYNC, trace, pull.pool_block_idx);
            }
            ++ pull.pool_block_idx;
            pull.m_idx_in_block = core_idx;
        }
    };

    struct EpilogueState {
        sched::LinearTaskState schedule;
        sched::ExpertCursor<kWorkspace, kLowLatency> expert;
        uint32_t task_idx;
        uint32_t valid_m;
        sched::BlockPhase phase = sched::BlockPhase::kNone;
        uint32_t m_idx_in_block = 0;
        uint32_t num_completed_gemms = 0;  // Advanced by epilogue, paired with num_issued_gemms
    };
    EpilogueState epi{.expert = {.rank_idx = rank_idx}};

    // Process Linear1 rows or wait for Linear2 stores
    const auto advance_epilogue = [&](bool routed_push_submitted) __aicore__ -> void {
        if (epi.phase == sched::BlockPhase::kNone)
            epi.task_idx = sched::take_linear_task<kWorkspace, kLowLatency>(
                num_tokens, num_routed_m_blocks, epi.schedule, core_idx, epi.phase, metadata_ready, phase0_blocks, buffer);

        // A longer shared phase finishes before consuming routed metadata.
        if (not metadata_ready and (kLowLatency or epi.phase != sched::BlockPhase::kSharedLinear1) and
            asc_load_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx)) == layout::kMetadataComplete) {
            asc_sync_data_barrier(DSB_DDR);
            num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;
            if constexpr (kConfig.pod_union_phases)
                phase0_blocks = asc_load_dev(kWorkspace.pod_phase0_blocks.get_ptr(buffer));
            if constexpr (kConfig.pod_union_sync == layout::PodUnionSync::kV5) {
                lag_enabled = asc_load_dev(kWorkspace.pod_v4_schedule_ready.get_ptr(buffer)) == layout::kPodLagSchedule;
                if (lag_enabled)
                    lag_split = asc_load_dev(kWorkspace.pod_v4_segments.get_ptr(buffer, 0)) & layout::kCountValueMask;
            }
            if constexpr (kConfig.combine_sentinel)
                combine_bank_row_offset = kConfig.get_combine_bank_row_offset(asc_load_dev(kWorkspace.dispatch_epoch.get_ptr(buffer)));
            metadata_ready = true;
        }
        if (epi.phase == sched::BlockPhase::kNone or epi.phase == sched::BlockPhase::kDone)
            return;
        // Prioritize initial pull and routed pushes over shared epilogue in low-latency mode.
        const uint32_t active_routed_blocks = lag_enabled ? lag_split :
            (kConfig.pod_union_fixed_m ? v4_end : (phase0_released ? num_routed_m_blocks : phase0_blocks));
        const uint32_t first_pull_end = metadata_ready ? min(num_first_wave_blocks, active_routed_blocks) : num_first_wave_blocks;
        if (kLowLatency and ((not kNoDispatch and epi.phase == sched::BlockPhase::kSharedLinear1 and pull.pool_block_idx < first_pull_end) or
                           (epi.phase == sched::BlockPhase::kSharedLinear2 and not routed_push_submitted)))
            return;

        // Issued tasks still need their FIX completion event
        if (epi.m_idx_in_block == 0 and asc_load_dev(num_issued_gemms_ptr) == epi.num_completed_gemms)
            return;

        const bool is_shared = epi.phase == sched::BlockPhase::kSharedLinear1 or epi.phase == sched::BlockPhase::kSharedLinear2;
        const bool is_linear1 = epi.phase == sched::BlockPhase::kLinear1 or epi.phase == sched::BlockPhase::kSharedLinear1;
        const uint32_t num_n_blocks = is_linear1 ? (is_shared ? kConfig.get_num_shared_linear1_n_blocks() : kConfig.get_num_linear1_n_blocks()) : kConfig.get_num_linear2_n_blocks();
        const uint32_t pool_block_idx = epi.task_idx / num_n_blocks;

        if (not is_linear1) {
            // Wait for Linear2 stores and return FIX credit
            TimerScope<kTimer> trace(timer, is_shared ? AIV_SHARED_GMM2_WAIT : AIV_COMBINE_WAIT);
            wait_intra_block<PIPE_S, 1>(kLinear2Full, epi.num_completed_gemms % kNumEpilogueStages);
            notify_intra_block<PIPE_S, 1>(kLinear2Empty, epi.num_completed_gemms % kNumEpilogueStages);
        } else {
            // Reuse Linear2 inputs after all output N-blocks finish
            if (not is_shared and epi.m_idx_in_block == 0 and pool_block_idx >= kConfig.get_num_ring_blocks() and
                    not comm::is_block_ready<kWorkspace>(buffer, layout::kLinear2Ready,
                                                        num_shared_m_blocks + pool_block_idx - kConfig.get_num_ring_blocks(),
                                                        kConfig.get_num_linear2_n_blocks()))
                return;

            if (epi.m_idx_in_block == 0)
                epi.valid_m = is_shared ? min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M) :
                    epi.expert.advance_to(buffer, pool_block_idx);
            const uint32_t stage_idx = epi.m_idx_in_block / STORE_BLOCK_M;
            const uint32_t stage_m_begin = stage_idx * STORE_BLOCK_M;
            const uint32_t stage_valid_m = min(STORE_BLOCK_M, epi.valid_m - stage_m_begin);
            // Load route weights and wait for FIX
            // The Linear1 wait runs on V; this interval records Scalar issue only.
            TimerScope<kTimer> trace(timer, is_shared ? AIV_SHARED_SWIGLU_ISSUE : AIV_SWIGLU_ISSUE);
            if (not is_shared) {
                const auto route_weights = kWorkspace.routed.topk_weights.get_ptr(
                    buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M + stage_m_begin);
                wait<PIPE_V, PIPE_MTE2>(kTopkEmpty);
                copy_gm_to_ub(ub_route_weights.ptr(), route_weights, 1, stage_valid_m,
                              stage_valid_m * sizeof(float), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                notify<PIPE_MTE2, PIPE_V>(kTopkFull);
            }
            wait_intra_block<PIPE_V, 1>(kLinear1Full, stage_idx);
            if (not is_shared)
                wait<PIPE_MTE2, PIPE_V>(kTopkFull);

            // Apply SwiGLU and quantize one epilogue stage in place
            const auto ub_input = ub_accum[stage_idx].ptr();
            const auto ub_output = reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_input);
            const auto ub_output_sf_ptr = ub_output_sf[stage_idx].ptr();
            if (is_shared) {
                vf_swiglu_quant<false, STORE_BLOCK_M>(ub_input, ub_output, ub_output_sf_ptr, nullptr, stage_valid_m, activation_clamp);
            } else {
                vf_swiglu_quant<true, STORE_BLOCK_M>(ub_input, ub_output, ub_output_sf_ptr, ub_route_weights.ptr(), stage_valid_m, activation_clamp);
            }
            epi.m_idx_in_block += stage_valid_m;

            // Finish GM stores before FIX reuses this UB stage
            if (not is_shared)
                notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
            notify<PIPE_V, PIPE_MTE3>(kQuantFull);
            wait<PIPE_V, PIPE_MTE3>(kQuantFull);

            const uint32_t n_block_idx = epi.task_idx % num_n_blocks;
            const uint64_t output_m_idx = static_cast<uint64_t>(
                is_shared ? pool_block_idx : kConfig.get_ring_block_idx(pool_block_idx)) * BLOCK_M;
            const auto dst_layout = is_shared ? kWorkspace.shared_l2_acts : kWorkspace.routed.l2_acts;
            const uint32_t num_cols = num_n_blocks * (BLOCK_N / 2);
            const uint32_t num_sf_pairs = num_cols / MX_SF_DIVISOR;
            const auto dst = dst_layout.data.get_ptr(buffer,
                (output_m_idx + stage_m_begin) * num_cols + n_block_idx * (BLOCK_N / 2));
            const auto dst_sf = dst_layout.sf.get_ptr(buffer,
                output_m_idx * num_sf_pairs + n_block_idx * kNumOutputSFPairs * BLOCK_M + stage_m_begin);

            copy_ub_to_gm(dst, ub_ptr<float8_e4m3_t>(STORE_BLOCK_M, BLOCK_N / 2, ub_accum[stage_idx].addr),
                          stage_valid_m, BLOCK_N / 2, num_cols, kWriteThroughShare);
            copy_ub_to_gm(dst_sf, ub_output_sf[stage_idx],
                          kNumOutputSFPairs, stage_valid_m, BLOCK_M * sizeof(int16_t), kWriteThroughShare);
            notify_intra_block<PIPE_MTE3, 1>(kLinear1Empty, stage_idx);

            if (epi.m_idx_in_block != epi.valid_m)
                return;
            epi.m_idx_in_block = 0;
        }

        ++ epi.num_completed_gemms;

        // Shared Linear2 counts each active core once in slot 0
        if (is_linear1) {
            publish_block_progress(layout::kLinear1Ready, (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx);
        } else if (not is_shared) {
            publish_block_progress(layout::kLinear2Ready, num_shared_m_blocks + pool_block_idx);
        } else {
            const uint32_t local_n = num_n_blocks / kNumLocalityDomains;
            const uint32_t local_task_idx = pool_block_idx * local_n + (epi.task_idx % num_n_blocks) % local_n;
            if (local_task_idx + kNumAICoresPerDomain >= num_shared_m_blocks * local_n)
                publish_block_progress(layout::kLinear2Ready, 0);
        }
        epi.phase = sched::BlockPhase::kNone;
    };

    struct CombinePushState {
        sched::ExpertCursor<kWorkspace, kLowLatency> expert;
        uint32_t stage_idx = 0;
        uint32_t pool_block_idx = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m;
    };
    CombinePushState push{.expert = {.rank_idx = rank_idx}, .m_idx_in_block = core_idx};

    // Send BF16 rows
    const auto advance_combine_push = [&]() __aicore__ {
        if (push.pool_block_idx == num_routed_m_blocks)
            return;
        if (push.m_idx_in_block == core_idx and not comm::is_block_ready<kWorkspace>(
                buffer, layout::kLinear2Ready, num_shared_m_blocks + push.pool_block_idx,
                kConfig.get_num_linear2_n_blocks())) {
#if DEEP_GEMM_COMBINE_URMA
            // 等下一块 GMM2 时先发已有行，避免把链路工作堆到 sentinel 前。
            if (jetty.num_written_wqes >= overlap_rows)
                submit_urma();
#endif
            return;
        }

        const uint32_t pool_block_idx = push.pool_block_idx;
        if (push.m_idx_in_block == core_idx) {
            uint32_t expert_m_begin;
            push.valid_m = push.expert.advance_to(buffer, pool_block_idx, &expert_m_begin);
            if (kConfig.pod_union_fixed_m and not lag_enabled) {
                const auto rows = sched::get_pod_v4_rows(buffer, push.expert, expert_m_begin, push.valid_m, v4_group);
                push.valid_m = rows.end;
                push.m_idx_in_block = sched::get_owner_first_row(rows.begin, core_idx);
            }
        }
        const auto src_metadata_base = kWorkspace.routed.src_metadata.get_ptr(buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M);
        const auto src_block = routed_output + kConfig.get_ring_m_idx(pool_block_idx) * kConfig.hidden;

        for (uint32_t step_idx = 0; step_idx < (kLowLatency ? 1u : kNumCommRowsPerStep) and push.m_idx_in_block < push.valid_m; ++ step_idx) {
            TimerScope<kTimer> trace(timer, AIV_COMBINE_ISSUE);
            const uint32_t m_idx_in_block = push.m_idx_in_block;
            push.m_idx_in_block += kNumAICores;
            const uint32_t stage_idx = push.stage_idx;
            if (++ push.stage_idx == num_push_stages)
                push.stage_idx = 0;
            const uint32_t combine_metadata = asc_load_dev(src_metadata_base + m_idx_in_block);
            const uint32_t combine_m_idx = combine_metadata & 0x00ffffffu;
            const auto src = src_block + m_idx_in_block * kConfig.hidden;
            const uint32_t dst_rank_idx = combine_metadata >> 24;
#if DEEP_GEMM_COMBINE_URMA
            if (jetty.has_peer(dst_rank_idx)) {
                if (jetty.num_written_wqes == 0) {
                    if (jetty_state->head - jetty_state->start_head + batch_rows + 4 >= jetty_state->sq_depth or
                        jetty_state->completions - jetty_state->completed + 1 >= jetty_state->cq_depth)
                        retire_urma();
                    jetty.begin_stage(jetty_state->head);
                }
                const uint64_t dst_offset = kWorkspace.combine_input.offset +
                    (combine_bank_row_offset + combine_m_idx) * kConfig.hidden * sizeof(bfloat16_t);
                jetty_state->head = jetty.write_at(jetty_state->head, dst_rank_idx, dst_offset, src,
                                                  kConfig.hidden * sizeof(bfloat16_t));
                if (jetty.num_written_wqes == min(batch_rows, jetty_state->sq_depth - 4))
                    submit_urma();
                continue;
            }
#endif

            // Load a BF16 output row
            asc_lock(PIPE_MTE2, stage_idx);
            copy_gm_to_ub(ub_push_token[stage_idx], src,
                          kConfig.hidden * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_DROP);
            asc_unlock(PIPE_MTE2, stage_idx);

            const auto dst = layout::SymBuffer::map(
                kWorkspace.combine_input.get_ptr(buffer, (combine_bank_row_offset + combine_m_idx) * kConfig.hidden),
                dst_rank_idx, ub_offsets.ptr());

            // Push the BF16 row to its source rank through the mapped UBMEM address
            asc_lock(PIPE_MTE3, stage_idx);
            copy_ub_to_gm(dst, ub_push_token[stage_idx].ptr(), 1, kConfig.hidden,
                          kConfig.hidden * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            asc_unlock(PIPE_MTE3, stage_idx);
        }

        if (push.m_idx_in_block >= push.valid_m) {
            push.m_idx_in_block = core_idx;
            ++ push.pool_block_idx;

            // Enqueue completion publication after this batch's stores, including empty row owners
            if ((not kConfig.pod_union_fixed_m or not v4_mixed or v4_pass == 2) and
                (not kLowLatency or num_routed_m_blocks > kConfig.get_num_ring_blocks()) and
                push.pool_block_idx == sched::combine_window_end<kWorkspace, kLowLatency>(
                    buffer, pool_block_idx, num_routed_m_blocks, phase0_blocks)) {
#if DEEP_GEMM_COMBINE_URMA
                submit_urma();
                retire_urma();
#endif
                publish_block_progress(layout::kCombineSent, num_shared_m_blocks + push.pool_block_idx - 1);
            }
        }
    };

    // All ones marks final routed combine completion; cores without peers start finished
    uint64_t published_prefix = core_idx >= kConfig.num_ranks ? ~uint64_t{0} : 0;
    const auto advance_combine_completion = [&]() __aicore__ {
        if (published_prefix == ~uint64_t{0})
            return;
        const uint32_t pool_block_end = min(static_cast<uint32_t>(published_prefix) + kNumCompletionMBlocks, num_routed_m_blocks);
        if (push.pool_block_idx < pool_block_end)
            return;
        if (pool_block_end != 0 and not comm::is_block_ready<kWorkspace>(
                buffer, layout::kCombineSent, num_shared_m_blocks + pool_block_end - 1, kNumAICores))
            return;

        published_prefix = pool_block_end == num_routed_m_blocks ? ~uint64_t{0} : pool_block_end;
        asc_sync_data_barrier(DSB_DDR);
        for (uint32_t step_idx = core_idx; step_idx < kConfig.num_ranks; step_idx += kNumAICores)
            asc_store_dev(layout::SymBuffer::map(kWorkspace.combine_ready_prefix.get_ptr(buffer, rank_idx), (rank_idx + step_idx) % kConfig.num_ranks, ub_offsets.ptr()), published_prefix);
    };

    uint32_t sched_poll = MAX_DYNAMIC_ITER;
    bool sched_polling = false;
    const auto close_sched_poll = [&]() __aicore__ {
        if constexpr (kTimer) {
            if (sched_polling) {
                timer.finish(AIV1_SCHED_POLL, sched_poll);
                sched_polling = false;
            }
        }
    };
    const auto drain_group = [&]() __aicore__ {
#if DEEP_GEMM_COMBINE_URMA
        submit_urma();
        retire_urma();
#endif
        // Dispatch 的 MTE2 读通过 MTE3 写入 ring。这里收完该核的 MTE3 和 URMA CQ。
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
        asc_sync_data_barrier(DSB_DDR);
        if constexpr (kConfig.pod_union_sync == layout::PodUnionSync::kV3) {
            // 每个 AIV1 到达一次，零行 owner 也参与。AIC 在所有本地读者退出后清零。
            const auto arrived = kWorkspace.pod_phase0_drained.get_ptr(buffer);
            asc_atomic_add(arrived, uint32_t{1});
            comm::wait_until([&]() __aicore__ {
                if (asc_load_dev(arrived) == kNumAICores)
                    return true;
                comm::backoff();
                return false;
            }, [&]() __aicore__ {
                __asc_aicore::printf("POD Union v3 phase0 wait timeout: rank=%u core=%u arrived=%u expected=%u\n",
                                     rank_idx, core_idx, asc_load_dev(arrived), kNumAICores);
            });
            asc_sync_data_barrier(DSB_DDR);
        }
    };
    const auto advance_lag_phase = [&]() __aicore__ {
        using layout::PodLagPhase;
        if (lag_phase == PodLagPhase::kC2)
            return;
        const auto limits = layout::get_pod_lag_limits(lag_phase, lag_split, num_routed_m_blocks);
        const bool finished = lag_phase == PodLagPhase::kC1 ?
            push.pool_block_idx >= limits.push : pull.pool_block_idx >= limits.pull;
        if (not finished)
            return;

        // 沿用 V2 的单 AIV1 排空。其他 AIV1 的阶段独立推进。
        close_sched_poll();
        TimerScope<kTimer> trace(timer, AIV1_SCHED_POLL);
        drain_group();
        lag_phase = static_cast<PodLagPhase>(static_cast<uint32_t>(lag_phase) + 1);
    };

    sched::ExpertCursor<kWorkspace, kLowLatency> v4_pull_begin, v4_push_begin;
    const auto advance_v4_segment = [&]() __aicore__ {
        if (v4_begin == v4_end) {
            const uint32_t segment = asc_load_dev(kWorkspace.pod_v4_segments.get_ptr(buffer, v4_begin));
            v4_end = segment & layout::kCountValueMask;
            const uint32_t traffic = segment >> 24;
            v4_mixed = traffic == layout::kPodUnionMixed;
            v4_pass = 0;
            v4_group = v4_mixed ? 0 : traffic;
            if (v4_mixed) {
                v4_pull_begin = pull.expert;
                v4_push_begin = push.expert;
            }
        }
        if (pull.pool_block_idx != v4_end or ((not v4_mixed or v4_pass != 0) and push.pool_block_idx != v4_end))
            return;
        close_sched_poll();
        TimerScope<kTimer> trace(timer, AIV1_SCHED_POLL);
        drain_group();
        if (v4_mixed and v4_pass == 0) {
            pull.expert = v4_pull_begin;
            pull.pool_block_idx = v4_begin;
            v4_group = 1;
            v4_pass = 1;
        } else if (v4_mixed and v4_pass == 1) {
            push.expert = v4_push_begin;
            push.pool_block_idx = v4_begin;
            v4_group = 0;
            v4_pass = 2;
        } else {
            v4_begin = v4_end;
        }
    };
    comm::wait_until([&]() __aicore__ {
        const uint32_t prev_pull_blk = pull.pool_block_idx, prev_pull_m = pull.m_idx_in_block;
        const uint32_t prev_epi_done = epi.num_completed_gemms, prev_epi_m = epi.m_idx_in_block;
        const uint32_t prev_push_blk = push.pool_block_idx, prev_push_m = push.m_idx_in_block;
        if (not kLowLatency and metadata_ready)
            advance_combine_completion();

        advance_epilogue(not kLowLatency);

        if constexpr (kConfig.pod_union_phases) {
            if (metadata_ready and not phase0_released and pull.pool_block_idx == phase0_blocks and push.pool_block_idx == phase0_blocks) {
                close_sched_poll();
                TimerScope<kTimer> trace(timer, AIV1_SCHED_POLL);
                drain_group();
                phase0_released = true;
            }
        }
        if constexpr (kConfig.pod_union_sync == layout::PodUnionSync::kV5) {
            if (lag_enabled)
                advance_lag_phase();
        }
        if constexpr (kConfig.pod_union_fixed_m) {
            if (metadata_ready and not lag_enabled and v4_begin < num_routed_m_blocks)
                advance_v4_segment();
        }
        const uint32_t phase_limit = phase0_released ? num_routed_m_blocks : phase0_blocks;
        const auto lag_limits = layout::get_pod_lag_limits(lag_phase, lag_split, num_routed_m_blocks);
        const uint32_t pull_limit = lag_enabled ? lag_limits.pull :
            (kConfig.pod_union_fixed_m ? v4_end : phase_limit);
        const uint32_t push_limit = lag_enabled ? lag_limits.push :
            (kConfig.pod_union_fixed_m ? (v4_mixed and v4_pass == 0 ? v4_begin : v4_end) : phase_limit);
        const bool pull_finished = phase0_released and metadata_ready and (kNoDispatch or pull.pool_block_idx == num_routed_m_blocks);
        if (pull_finished and (epi.phase == sched::BlockPhase::kDone or (kLowLatency and epi.phase == sched::BlockPhase::kSharedLinear2)) and
            (kLowLatency or published_prefix == ~uint64_t{0}) and push.pool_block_idx == num_routed_m_blocks) {
            close_sched_poll();
            return true;
        }

        // Advance pull and push independently of epilogue readiness
        // Prefix-ready experts can fill the first compute wave before metadata fully retires.
        if constexpr (not kNoDispatch) {
        if ((metadata_ready and pull.pool_block_idx < pull_limit) or
            (not kConfig.pod_union_phases and not kConfig.pod_union_fixed_m and not metadata_ready and kLowLatency and pull.pool_block_idx < num_first_wave_blocks))
            advance_dispatch_pull();
        }
        // D1 的最后一笔 pull 提交后立刻冻结 C1，先排空再进入 D2。
        if (metadata_ready and push.pool_block_idx < push_limit and
            (not lag_enabled or lag_phase != layout::PodLagPhase::kD1 or pull.pool_block_idx < lag_split))
            advance_combine_push();
        // Return epilogue credits and submit sends before spending the remaining turn on reduction
        if (not kLowLatency and pull_finished and epi.m_idx_in_block == 0)
            advance_combine_reduce<kWorkspace, kRMSNorm>(buffer, output, num_tokens, reduce, ub_reduce_inputs, rms_eps, timer, rms_weight, 2);
        if constexpr (kLowLatency) {
            const bool progressed = (pull.pool_block_idx != prev_pull_blk) or (pull.m_idx_in_block != prev_pull_m) or
                (epi.num_completed_gemms != prev_epi_done) or (epi.m_idx_in_block != prev_epi_m) or
                (push.pool_block_idx != prev_push_blk) or (push.m_idx_in_block != prev_push_m);
            if (not progressed) {
                if constexpr (kTimer) {
                    if (not sched_polling) {
                        sched_poll = timer.begin(AIV1_SCHED_POLL);
                        sched_polling = true;
                    }
                }
                comm::backoff();
            } else
                close_sched_poll();
        }
        return false;
    }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
#if DEEP_GEMM_COMBINE_URMA
    urma::CompletionPoller deferred_urma_poller{};
#endif
    if constexpr (kLowLatency) {
#if DEEP_GEMM_COMBINE_URMA
        submit_urma();
        if constexpr (kConfig.combine_sentinel)
            deferred_urma_poller = jetty.snapshot_poller();
        else
            retire_urma();
        wait<PIPE_MTE3, PIPE_S>(kCombineWqeDone);
        uint32_t num_urma_rows = jetty_state->committed_head - initial_urma_head;
        if (lag_enabled)
            num_urma_rows -= jetty_state->completions - initial_urma_completions;
        asc_store_dev(urma_rows + core_idx, num_urma_rows);
        asc_sync_data_barrier(DSB_DDR);
#endif
        if constexpr (not kRMSNorm)
            notify<PIPE_MTE3, PIPE_MTE2, final_reduce_stages<kWorkspace, rmsnorm_type>()>(kReduceEmpty);
        if constexpr (not kConfig.combine_sentinel) {
            asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);
            asc_sync_inter_wait(PIPE_MTE3, kCombinePushRetiredID);
            for (uint32_t step_idx = core_idx; step_idx < kConfig.num_ranks; step_idx += kNumAICores)
                copy_ub_to_gm(layout::SymBuffer::map(kWorkspace.combine_ready_prefix.template get_ptr<uint32_t>(buffer, rank_idx),
                                                     (rank_idx + step_idx) % kConfig.num_ranks, ub_offsets.ptr()),
                              ub_ready_sentinel.template ptr<uint32_t>(), 1, 8, kDataBlockBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        } else {
            // Drain this core's MTE3 combine pushes before waking same-core AIV0
            notify<PIPE_MTE3, PIPE_S>(kCommDone);
            wait<PIPE_MTE3, PIPE_S>(kCommDone);
            // Notify same-core AIV0 that this core's combine pushes and URMA submissions have finished
            asc_store_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, core_idx),
                          asc_load_dev(kWorkspace.dispatch_epoch.get_ptr(buffer)));
        }
        if constexpr (kConfig.combine_sentinel and kConfig.num_shared_experts == 0)
            asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);
    }
    combine_reduce<kWorkspace, kLowLatency, kRMSNorm>(buffer, output, num_tokens, rank_idx, 2 * core_idx + 1, reduce, rms_weight, rms_eps, timer, [&]() __aicore__ {
#if DEEP_GEMM_COMBINE_URMA
        if constexpr (kConfig.combine_sentinel)
            deferred_urma_poller.poll();
#endif
        if (epi.phase != sched::BlockPhase::kDone)
            advance_epilogue(true);
        return epi.phase == sched::BlockPhase::kDone;
    });
#if DEEP_GEMM_COMBINE_URMA
    if constexpr (kLowLatency and kConfig.combine_sentinel) {
        if (not deferred_urma_poller.done()) {
            comm::wait_until([&]() __aicore__ {
                deferred_urma_poller.poll();
                return deferred_urma_poller.done();
            }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
        }
        asc_sync_data_barrier(DSB_DDR);
    }
#endif
}

// kLowLatency trades early combine reduction for faster small-batch dispatch, scheduling, and tail preload
template <uint32_t kNumRanks, uint32_t kNumExperts, uint32_t kNumSharedExperts,
          uint32_t kNumMaxTokensPerRank, uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden,
          bool kLowLatency, uint32_t kNumMaxProgressBlocks = 0, typename rmsnorm_type = bfloat16_t,
          bool kRMSNorm = false, bool kTimer = false, uint32_t kPodUnionSync = 0, bool kNoDispatch = false,
          bool kCombineSentinel = false>
__global__ __mix__(1, 2) void mega_moe_impl(__gm__ rmsnorm_type* output, __gm__ int32_t* cumulative_local_expert_recv_stats,
                                            const layout::Weights weights, uint32_t num_tokens, float activation_clamp,
                                            layout::SymBuffer sym_buffer,
                                            __gm__ rmsnorm_type* rms_weight, float rms_eps, __gm__ int64_t* timer_data
#if DEEP_GEMM_COMBINE_URMA
                                            , __gm__ void* urma_channels, __gm__ int32_t* urma_rows
#endif
                                            ) {
    static constexpr layout::Workspace kWorkspace{
        {kNumRanks, kNumExperts, kNumSharedExperts, kNumMaxTokensPerRank, kNumTopk, kHidden, kIntermediateHidden,
         static_cast<layout::PodUnionSync>(kPodUnionSync), kCombineSentinel},
        kNumMaxProgressBlocks};
    constexpr auto& kConfig = kWorkspace.config;
    static_assert(kWorkspace.num_max_progress_blocks >= kConfig.get_num_max_progress_blocks());
    static_assert(kPodUnionSync == 0 or (kPodUnionSync >= 2 and kPodUnionSync <= 5));
    static_assert(!(kConfig.pod_union_phases or kConfig.pod_union_fixed_m) or (kLowLatency and layout::supports_pod_union(kNumRanks)));
    static_assert(not kConfig.combine_sentinel or (kLowLatency and not kRMSNorm));

    static_assert(kConfig.get_num_max_m_blocks() < 0x00ffffffu);
    static_assert(kConfig.get_num_ring_blocks() >= kNumCompletionMBlocks or
                  kConfig.get_num_ring_blocks() == kConfig.get_num_max_m_blocks());

    // Block readiness reads the low byte of each completion counter
    static_assert(kConfig.hidden / BLOCK_N <= UINT8_MAX and
                  kConfig.intermediate_hidden / (BLOCK_N / 2) <= UINT8_MAX and
                  kConfig.shared_intermediate_hidden / (BLOCK_N / 2) <= UINT8_MAX);
    static_assert((kConfig.hidden / BLOCK_N) % kNumLocalityDomains == 0 and
                  (kConfig.intermediate_hidden / (BLOCK_N / 2)) % kNumLocalityDomains == 0);

    static_assert(kNumExperts <= layout::kNumMaxExperts and kNumExperts / kNumRanks <= layout::kNumMaxLocalExperts);
    asc_init();
    const uint32_t core_idx = static_cast<uint32_t>(block_idx);
    static_assert(N_CORE_COUNT == kNumAICores + kNumAIVs and kNumAIVs == 2 * kNumAICores);

    const auto buffer = __builtin_bit_cast(__gm__ uint8_t*, static_cast<uint64_t>(sym_buffer.base));
    const uint32_t rank_idx = sym_buffer.rank_idx;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

    // AIC clears controls while AIV finishes vector computation and output stores.
    if ASCEND_IS_AIC {
        PipelineTimer<kTimer> timer(timer_data, 3 * core_idx);
        timer.start(KERNEL_TIMING_IDX);
        aic_gemm_pipeline<kWorkspace, kLowLatency>(buffer, num_tokens, rank_idx, weights, core_idx, timer);
        timer.end(KERNEL_TIMING_IDX);
        timer.flush();
        return;
    }

    // Partition tokens across AIVs
    if constexpr (kConfig.combine_sentinel)
        set_ctrl(get_ctrl() & ~(uint64_t{1} << kCtrlFloatOverflowModeBit));
    const uint32_t subblock_idx = static_cast<uint32_t>(asc_get_sub_block_id());
    const uint32_t aiv_idx = 2 * core_idx + subblock_idx;
    PipelineTimer<kTimer> timer(timer_data, 3 * core_idx + 1 + subblock_idx);
    timer.start(KERNEL_TIMING_IDX);

    // Launch metadata before initializing the later reduction state.
    alignas(32) __ubuf__ int64_t ub_offsets[kNumRanks];
    if (subblock_idx == 0) {
      if constexpr (not kNoDispatch) {
        timer.start(AIV_METADATA);
        copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_offsets), reinterpret_cast<__gm__ uint8_t*>(sym_buffer.offsets), 1, sizeof(ub_offsets), sizeof(ub_offsets));
        notify<PIPE_MTE2, PIPE_V>(kOffsetsFull);
        wait<PIPE_MTE2, PIPE_V>(kOffsetsFull);
        asc_vf_call<comm::build_metadata<kWorkspace, kLowLatency>>(
            dim3(layout::kNumDispatchThreads, 1, 1), buffer, num_tokens, rank_idx,
            core_idx, ub_offsets, cumulative_local_expert_recv_stats);
      } else if (cumulative_local_expert_recv_stats != nullptr) {
        for (uint32_t expert = core_idx; expert < kNumExperts / kNumRanks; expert += kNumAICores) {
            const auto count = asc_load_dev(kWorkspace.expert_src_m_end.get_ptr(buffer,
                expert * kConfig.src_m_end_gm_stride + kNumRanks - 1));
            asc_atomic_add(cumulative_local_expert_recv_stats + expert, static_cast<int32_t>(count));
        }
      }
    }

    // Both AIVs own round-robin tokens and reduce as their producers finish
    const uint32_t num_reduce_tokens = num_tokens > aiv_idx ? ceil_div(num_tokens - aiv_idx, kNumAIVs) : 0;
    CombineReduceState<kWorkspace> reduce{.token_idx = aiv_idx, .num_remaining_tokens = num_reduce_tokens};
    if constexpr (kRMSNorm) {
        notify<PIPE_V, PIPE_MTE2, kNumReduceStages>(kReduceInputsEmpty);
        notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
    } else if constexpr (not kLowLatency) {
        notify<PIPE_MTE3, PIPE_MTE2, kNumReduceStages>(kReduceEmpty);
    }

    // AIV0: metadata and routed weights
    if (subblock_idx == 0) {
      if constexpr (not kNoDispatch) {
        notify<PIPE_V, PIPE_S>(kMetadataDone);
        wait<PIPE_V, PIPE_S>(kMetadataDone);
        if constexpr (kConfig.pod_union_fixed_m) {
            const auto ready = kWorkspace.pod_v4_schedule_ready.get_ptr(buffer);
            if (core_idx == 0) {
                asc_sync_data_barrier(DSB_DDR);
                const uint32_t blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;
                const uint32_t schedule = comm::build_pod_v4_schedule<kWorkspace, kLowLatency>(buffer, rank_idx, blocks);
                asc_sync_data_barrier(DSB_DDR);
                asc_store_dev(ready, schedule);
            } else {
                comm::wait_until([&]() __aicore__ {
                    if (asc_load_dev(ready) != 0)
                        return true;
                    comm::backoff();
                    return false;
                }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
            }
            // 核 0 也要等调度标志可见，再唤醒自己的 AIV1 和 AIC。
            asc_sync_data_barrier(DSB_DDR);
        }
        timer.end(AIV_METADATA);
      }
        const uint32_t prev_num_tokens = kConfig.combine_sentinel ?
            static_cast<uint32_t>(asc_load_dev(&kWorkspace.retired.get_ptr(buffer)->reserved)) : 0u;
        const uint32_t num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;

        // Publish this core's metadata completion to AIV1 via GM and AIC via event
        asc_store_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx), layout::kMetadataComplete);
        notify_intra_block<PIPE_S, 0>(kMetadataFull);

        uint32_t phase0_blocks = 0;
        if constexpr (kConfig.pod_union_phases)
            phase0_blocks = asc_load_dev(kWorkspace.pod_phase0_blocks.get_ptr(buffer));
        aiv0_weight_pipeline<kWorkspace, kLowLatency, kRMSNorm>(
            buffer, output, num_tokens, rank_idx, reduce, num_routed_m_blocks, phase0_blocks, weights, core_idx, rms_weight, rms_eps, timer);
        if constexpr (kLowLatency) {
            if constexpr (not kRMSNorm)
                notify<PIPE_MTE3, PIPE_MTE2, final_reduce_stages<kWorkspace, rmsnorm_type>()>(kReduceEmpty);
            if constexpr (not kConfig.combine_sentinel)
                asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);
        }
        if constexpr (kConfig.combine_sentinel and kConfig.num_shared_experts == 0)
            asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);
        combine_reduce<kWorkspace, kLowLatency, kRMSNorm>(buffer, output, num_tokens, rank_idx, aiv_idx, reduce, rms_weight, rms_eps, timer, {}, prev_num_tokens);
        if constexpr (kLowLatency and not kConfig.combine_sentinel)
            asc_sync_inter_wait(PIPE_V, kCombinePushRetiredID);
    } else {
        // AIV1: epilogue, communication, and early reduction
        aiv1_epilogue_comm<kWorkspace, kLowLatency, kRMSNorm, kNoDispatch>(buffer, output, num_tokens, rank_idx, reduce, activation_clamp, core_idx, sym_buffer, rms_weight, rms_eps, timer
#if DEEP_GEMM_COMBINE_URMA
                                                           , urma_channels, urma_rows
#endif
                                                           );
    }
    // Handoff read retirement without waiting for the final output stores.
    if constexpr (not (kConfig.combine_sentinel and kConfig.num_shared_experts == 0))
        asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);

    // Drain this AIV's output stores (and AIV0's async previous-bank sentinel resets) independently of AIC cleanup.
    timer.start(AIV_OUTPUT_SYNC);
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
    timer.end(AIV_OUTPUT_SYNC);
    timer.end(KERNEL_TIMING_IDX);
    timer.flush();
}

} // namespace deep_gemm::mega_moe
