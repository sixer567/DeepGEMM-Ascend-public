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

constexpr bool kUseSentinelCombine = true;
#if DEEP_GEMM_PACKED_COMBINE
constexpr bool kPackedCombine = true;
#else
constexpr bool kPackedCombine = false;
#endif

using layout::BLOCK_M;
using layout::BLOCK_N;
using layout::kNumCompletionMBlocks;

// M128/N512 tasks keep K256; routed weights fill L1B in two K128 transfers.
constexpr uint32_t kNumL0Stages = 2;
using layout::BLOCK_K;

template <uint32_t kMadM>
struct MMAConfig {
    static constexpr uint32_t MAD_M = kMadM;
    static constexpr uint32_t MAD_K = L0ASizeBytes / kNumL0Stages / MAD_M;
    static constexpr uint32_t MAD_N = (L0BSizeBytes / kNumL0Stages / MAD_K) < 128u ? (L0BSizeBytes / kNumL0Stages / MAD_K) : 128u;
    static_assert(MAD_M == BLOCK_M);
    static_assert(BLOCK_K % MAD_K == 0 and BLOCK_N % MAD_N == 0);
    static_assert(MAD_M * BLOCK_N * sizeof(float) <= L0CSizeBytes);
};

// M128 uses two 32-KiB slots per operand with the existing reuse credits.
constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0Full{0};
constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0Empty{0};

// AIC layout (KiB); shared and routed B occupy the same L1 region
// Memory  Region       Offset  Stages x size
// L1      A                 0      3 x 32
//         routed B         96      3 x 128
//         shared B         96      3 x 128
//         A SF            480      4 x 1
//         B SF            484      4 x 4
// L0A     A                 0      2 x 32
// L0B     B                 0      2 x 32
// L0C     FP32 accum        0      4 x 64 (M128/N128)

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

// AIV1: two 64-row epilogue buffers per 128-row Linear1 M-block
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

// AIV0/AIV1: reduce events 5–7, sentinel polling events 3–4, UB reuse, and output completion
constexpr uint32_t kNumReduceStages = 2, kMaxReduceStages = 3;
static_assert(kNumPullStages + kMaxReduceStages <= kNumPipeEvents);
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kSentinelUBReady{3};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kSentinelFillDone{3};
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kSentinelLoaded{4};
constexpr PipeEvent<PIPE_V, PIPE_S> kSentinelChecked{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kTokenMetaUBEmpty{3};
constexpr PipeEvent<PIPE_MTE2, PIPE_S> kTokenMetaFull{1};
constexpr PipeEvent<PIPE_MTE2, PIPE_S> kTailProbeFull{3};
constexpr uint32_t kSentinelStatusBytes = 256;
constexpr uint32_t kSentinelHeaderBytes = 2 * kSentinelStatusBytes;
constexpr uint32_t kCombinePendingWindow = 16;
constexpr uint32_t kMaxInactiveResetSlabRows = 32;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kReduceFull{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kReduceOutputFull{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kReduceEmpty{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kReduceInputsEmpty{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kOutputRowEmpty{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kEarlyReduceReadsDone{4};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kCommDone{3};
// Both AIVs notify AIC when their local workspace reads have retired
constexpr uint32_t kCleanupReadyID = 4;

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
    uint64_t active_routed_mask = 0;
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

template <const auto& kWorkspace>
__aicore__ constexpr uint32_t combine_meta_row_bytes() {
    return aligned(static_cast<uint32_t>(kWorkspace.config.num_topk * sizeof(uint32_t)), kDataBlockBytes);
}

template <const auto& kWorkspace>
__aicore__ constexpr uint32_t combine_tail_probe_row_bytes() {
    return kWorkspace.config.num_topk * kDataBlockBytes;
}

template <const auto& kWorkspace>
__aicore__ constexpr uint32_t combine_sentinel_base_addr() {
    return kSentinelHeaderBytes +
           kCombinePendingWindow * (combine_meta_row_bytes<kWorkspace>() + combine_tail_probe_row_bytes<kWorkspace>());
}

template <const auto& kWorkspace, bool kSentinel, typename rmsnorm_type>
__aicore__ constexpr uint32_t final_reduce_stages() {
    if constexpr (kSentinel) {
        constexpr uint32_t kBase = combine_sentinel_base_addr<kWorkspace>();
        constexpr uint32_t kEnd = UBSizeBytes;
        constexpr uint32_t kStageBytes = make_reduce_buffer<kWorkspace, false, rmsnorm_type, true>(kBase, kEnd).size_per_stage();
        constexpr uint32_t kFit = (kStageBytes and kBase < kEnd) ? (kEnd - kBase) / kStageBytes : 0;
        return kFit < kMaxReduceStages ? kFit : kMaxReduceStages;
    } else {
        constexpr uint32_t kEnd = UBSizeBytes - kDataBlockBytes;
        constexpr uint32_t kStageBytes = make_reduce_buffer<kWorkspace, false, rmsnorm_type, true>(0, kEnd).size_per_stage();
        constexpr uint32_t kFit = kStageBytes ? kEnd / kStageBytes : 0;
        return kFit < kMaxReduceStages ? kFit : kMaxReduceStages;
    }
}

// True once all output chunks are issued; in kSentinel mode polls 0xFFFF sentinels in the active bank
template <const auto& kWorkspace, bool kLowLatency, bool kRMSNorm, bool kFinalCombine = false, uint32_t kPreloadStages = 0,
          typename rmsnorm_type = bfloat16_t, typename slot_t = void, bool kTimer = false>
__aicore__ inline bool advance_combine_reduce(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                              uint32_t num_tokens, uint64_t active_bank, CombineReduceState<kWorkspace>& state,
                                              const ub_ptr<bfloat16_t>& ub_reduce_inputs, float rms_eps, PipelineTimer<kTimer>& timer,
                                              __gm__ rmsnorm_type* rms_weight = nullptr, uint32_t num_steps = ~0u,
                                              slot_t* slots = nullptr, __ubuf__ uint16_t* ub_sentinel_status = nullptr,
                                              __ubuf__ uint32_t* ub_token_meta = nullptr, __ubuf__ uint8_t* ub_tail_probe = nullptr) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr bool kSentinel = kLowLatency and kUseSentinelCombine;
    constexpr bool kHasSharedExperts = kConfig.num_shared_experts > 0;
    constexpr uint32_t kNumInputs = kConfig.num_topk + kHasSharedExperts;

    constexpr ub_ptr<rmsnorm_type> ub_output_row(1, kConfig.hidden, UBSizeBytes - kConfig.hidden * sizeof(rmsnorm_type));
    // One FP32 square-sum partial per vector lane (64 lanes)
    constexpr ub_ptr<float> ub_square_sum(1, sizeof(vector_float) / sizeof(float), ub_output_row.addr - sizeof(vector_float));
    const uint32_t num_chunk_channels = ub_reduce_inputs.shape_n;
    const auto combine_input = kWorkspace.combine_input.get_ptr(buffer, active_bank * kWorkspace.combine_bank_elems);
    const auto shared_output = kWorkspace.shared_output.get_ptr(buffer);
    auto& stage_idx = state.stage_idx;
    const auto emit_chunk = [&](uint32_t reduce_stage_idx, uint32_t token_idx, uint32_t channel_base,
                                uint32_t num_inputs, uint32_t num_channels) __aicore__ {
        TimerScope<kTimer> trace(timer, AIV_REDUCE_ISSUE);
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
        static_assert(kLowLatency and not kRMSNorm, "Preload stages are only used in low-latency non-RMSNorm combine");
        static_assert(kNumInputs < 32, "Preload bitmask requires fewer than 32 inputs");
        if constexpr (kSentinel) {
            static_assert(kPreloadStages <= kSentinelStatusBytes / sizeof(uint16_t));
            constexpr uint32_t kRoutedMask = (1u << kConfig.num_topk) - 1u;
            constexpr uint64_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
            constexpr uint64_t kRouteStrideBytes = static_cast<uint64_t>(kConfig.num_max_tokens_per_rank) * kRowBytes;

            if constexpr (kHasSharedExperts) {
                if (state.num_remaining_tokens > 0 and not state.shared_output_ready)
                    return false;
            }
            if (state.num_remaining_tokens == 0)
                return true;

            auto& pending = *slots;
            constexpr uint32_t kMetaRowBytes = combine_meta_row_bytes<kWorkspace>();
            constexpr uint32_t kMetaRowU32s = kMetaRowBytes / sizeof(uint32_t);
            constexpr uint32_t kTailProbeRowBytes = combine_tail_probe_row_bytes<kWorkspace>();
            const auto refill_one = [&]() __aicore__ {
                if (pending.meta_waiting) {
                    wait<PIPE_MTE2, PIPE_S>(kTokenMetaFull);
                    pending.meta_waiting = false;
                }
                if (pending.meta_pos == pending.meta_loaded) {
                    const uint32_t rem_to_load = ceil_div(num_tokens - state.token_idx, kNumAIVs);
                    const uint32_t batch = min(rem_to_load, kCombinePendingWindow);
                    asc_copy_gm2ub_align(ub_token_meta,
                                         kWorkspace.token_dst_metadata.get_ptr(buffer, state.token_idx * kConfig.num_topk),
                                         batch, kConfig.num_topk * sizeof(uint32_t), 0, 0, false,
                                         asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                         static_cast<uint64_t>(kNumAIVs) * kConfig.num_topk * sizeof(uint32_t), kMetaRowBytes);
                    notify<PIPE_MTE2, PIPE_S>(kTokenMetaFull);
                    wait<PIPE_MTE2, PIPE_S>(kTokenMetaFull);
                    pending.meta_loaded = batch;
                    pending.meta_pos = 0;
                }
                const auto meta_row = reinterpret_cast<__ubuf__ volatile uint32_t*>(ub_token_meta + pending.meta_pos * kMetaRowU32s);
                ++ pending.meta_pos;
                auto& item = pending.items[pending.count ++];
                uint32_t valid = uint32_t{kHasSharedExperts} << kConfig.num_topk;
                #pragma unroll
                for (uint32_t i = 0; i < kConfig.num_topk; ++ i) {
                    const uint32_t route = meta_row[i];
#if DEEP_GEMM_PACKED_COMBINE
                    // Pending items can outlive the UB metadata batch and move on compaction.
                    item.rows[i] = route & layout::kReturnRowMask;
#endif
                    if (route != ~uint32_t{0})
                        valid |= 1u << i;
                }
                const uint32_t routed_valid = valid & kRoutedMask;
                // Streaming-First skips tail probes when tokens are arriving/ready; any miss auto-downgrades to batched 2D MTE2 flag probe.
                item.tok = state.token_idx;
                item.valid = valid;
                item.tail_pending = pending.speculative ? 0u : routed_valid;
                state.token_idx += kNumAIVs;
            };
            // Refill only up to kPreloadStages upfront so MTE2 starts immediately; grow out-of-order window lazily on stalls.
            while (pending.count < kPreloadStages and state.token_idx < num_tokens)
                refill_one();

            // Continuous 3-stage ring pipeline (MTE2 || V || MTE3) with per-stage V->S checks and zero batch-drain bubbles.
#if DEEP_GEMM_COMBINE_URMA
            constexpr bool kCheck512BOnly = (kRowBytes % 512 == 0);
#else
            constexpr bool kCheck512BOnly = false;
#endif
            uint32_t ring_item[kPreloadStages];
            uint32_t ring_stage[kPreloadStages];
            uint32_t ring_head = 0, ring_tail = 0, ring_count = 0;
            uint32_t in_ring_mask = 0;

            // Probe outstanding tails and share one MTE2 wait across the pending window.
            const auto probe_pending_tails = [&](uint32_t begin_idx) __aicore__ {
                uint32_t probe_mask = 0;
                for (uint32_t idx = begin_idx; idx < pending.count; ++ idx) {
                    const auto& item = pending.items[idx];
                    if (item.tok == ~0u or ((in_ring_mask >> idx) & 1u) != 0 or item.tail_pending == 0)
                        continue;
#if DEEP_GEMM_PACKED_COMBINE
                    for (uint32_t m = item.tail_pending; m != 0; m &= m - 1u) {
                        const uint32_t i = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(m)));
                        const auto tail_src = reinterpret_cast<__gm__ uint8_t*>(
                            combine_input + (static_cast<uint64_t>(item.rows[i]) + 1) * kConfig.hidden) - kDataBlockBytes;
                        asc_copy_gm2ub_align(ub_tail_probe + idx * kTailProbeRowBytes + i * kDataBlockBytes, tail_src,
                                             1, kDataBlockBytes, 0, 0, false,
                                             asc_load_l2_cache_mode::NOTALLOC_KEEP, kDataBlockBytes, kDataBlockBytes);
                    }
#else
                    const auto tail_src = reinterpret_cast<__gm__ uint8_t*>(
                        combine_input + kConfig.get_combine_m_idx(0, item.tok) * kConfig.hidden + kConfig.hidden) - kDataBlockBytes;
                    asc_copy_gm2ub_align(ub_tail_probe + idx * kTailProbeRowBytes, tail_src,
                                         kConfig.num_topk, kDataBlockBytes, 0, 0, false,
                                         asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                         kRouteStrideBytes, kDataBlockBytes);
#endif
                    probe_mask |= 1u << idx;
                }
                if (probe_mask == 0)
                    return;
                notify<PIPE_MTE2, PIPE_S>(kTailProbeFull);
                wait<PIPE_MTE2, PIPE_S>(kTailProbeFull);
                for (uint32_t m_idx = probe_mask; m_idx != 0; m_idx &= m_idx - 1u) {
                    const uint32_t idx = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(m_idx)));
                    auto& item = pending.items[idx];
                    const auto probe_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(ub_tail_probe + idx * kTailProbeRowBytes);
                    constexpr uint32_t kU64PerBlock = kDataBlockBytes / sizeof(uint64_t);
                    for (uint32_t m = item.tail_pending; m != 0; m &= m - 1u) {
                        const uint32_t i = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(m)));
                        if (probe_u64[i * kU64PerBlock + (kU64PerBlock - 1)] != layout::kCombineSentinelU64)
                            item.tail_pending &= ~(1u << i);
                    }
                }
            };
            probe_pending_tails(0);

            const auto launch_item = [&](uint32_t idx) __aicore__ -> bool {
                auto& item = pending.items[idx];
                if (item.tok == ~0u or ((in_ring_mask >> idx) & 1u) != 0 or item.tail_pending != 0)
                    return false;

                const uint32_t s = state.stage_idx;
                state.stage_idx = (s + 1 == kPreloadStages) ? 0u : s + 1u;
                ring_item[ring_tail] = idx;
                ring_stage[ring_tail] = s;
                ring_tail = (ring_tail + 1 == kPreloadStages) ? 0u : ring_tail + 1u;
                ++ ring_count;
                in_ring_mask |= 1u << idx;

                wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                const auto ub_inputs = ub_reduce_inputs[s].ptr();
                const uint32_t routed_valid = item.valid & kRoutedMask;
                const uint32_t num_routed = static_cast<uint32_t>(asc_popc(routed_valid));
#if !DEEP_GEMM_PACKED_COMBINE
                if (routed_valid == kRoutedMask) {
                    copy_gm_to_ub(ub_inputs, combine_input + kConfig.get_combine_m_idx(0, item.tok) * kConfig.hidden,
                                  kConfig.num_topk, kConfig.hidden, kRouteStrideBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                } else
#endif
                {
                    uint32_t dst_row = 0;
                    for (uint32_t m = routed_valid; m != 0; m &= m - 1u) {
                        const uint32_t i = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(m)));
                        copy_gm_to_ub(ub_inputs + dst_row * kConfig.hidden,
#if DEEP_GEMM_PACKED_COMBINE
                                      combine_input + static_cast<uint64_t>(item.rows[i]) * kConfig.hidden,
#else
                                      combine_input + kConfig.get_combine_m_idx(i, item.tok) * kConfig.hidden,
#endif
                                      1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        ++ dst_row;
                    }
                }
                if constexpr (kHasSharedExperts) {
                    copy_gm_to_ub(ub_inputs + num_routed * kConfig.hidden,
                                  shared_output + static_cast<uint64_t>(item.tok) * kConfig.hidden,
                                  1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                }
                __ubuf__ rmsnorm_type* ub_output;
                if constexpr (std::is_same_v<rmsnorm_type, float>)
                    ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs + kNumInputs * num_chunk_channels);
                else
                    ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs);
                {
                    TimerScope<kTimer> trace(timer, AIV_REDUCE_ISSUE);
                    notify<PIPE_MTE2, PIPE_V>(kReduceFull, s);
                    wait<PIPE_MTE2, PIPE_V>(kReduceFull, s);
                    vf_combine_reduce_sentinel<kHasSharedExperts, kCheck512BOnly>(
                        ub_inputs, ub_output, num_routed, kConfig.hidden, ub_sentinel_status, s);
                    notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, s);
                    notify<PIPE_V, PIPE_S>(kSentinelChecked, s);
                }
                return true;
            };

            const auto issue_one = [&]() __aicore__ -> bool {
                const uint32_t count = pending.count;
                if (count > 0) {
                    uint32_t cursor = pending.cursor < count ? pending.cursor : 0u;
                    for (uint32_t step = 0; step < count; ++ step) {
                        const uint32_t idx = cursor;
                        cursor = (cursor + 1 == count) ? 0u : cursor + 1u;
                        if (launch_item(idx)) {
                            pending.cursor = cursor;
                            return true;
                        }
                    }
                    pending.cursor = cursor;
                }
                if (pending.count < kCombinePendingWindow and state.token_idx < num_tokens) {
                    if (pending.speculative) {
                        const uint32_t idx = pending.count;
                        refill_one();
                        if (launch_item(idx))
                            return true;
                    } else {
                        const uint32_t old_count = pending.count;
                        while (pending.count < kCombinePendingWindow and state.token_idx < num_tokens)
                            refill_one();
                        probe_pending_tails(old_count);
                        for (uint32_t idx = old_count; idx < pending.count; ++ idx) {
                            if (launch_item(idx)) {
                                pending.cursor = (idx + 1 == pending.count) ? 0u : idx + 1u;
                                return true;
                            }
                        }
                    }
                }
                return false;
            };

            // Prime up to kPreloadStages tokens in flight, then stream continuously until no more tokens are ready.
            while (ring_count < kPreloadStages and issue_one()) {}
            const auto sentinel_status = reinterpret_cast<__ubuf__ volatile uint16_t*>(ub_sentinel_status);
            uint32_t retired_this_call = 0;
            while (ring_count > 0) {
                const uint32_t idx = ring_item[ring_head];
                const uint32_t s = ring_stage[ring_head];
                ring_head = (ring_head + 1 == kPreloadStages) ? 0u : ring_head + 1u;
                -- ring_count;
                in_ring_mask &= ~(1u << idx);

                wait<PIPE_V, PIPE_S>(kSentinelChecked, s);
                wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, s);
                auto& item = pending.items[idx];
                if (sentinel_status[s] != layout::kCombineSentinelBF16) {
                    const auto ub_inputs = ub_reduce_inputs[s].ptr();
                    __ubuf__ rmsnorm_type* ub_output;
                    if constexpr (std::is_same_v<rmsnorm_type, float>)
                        ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs + kNumInputs * num_chunk_channels);
                    else
                        ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs);
                    copy_ub_to_gm(output + static_cast<uint64_t>(item.tok) * kConfig.hidden,
                                  ub_output, 1, kConfig.hidden, kConfig.hidden * sizeof(rmsnorm_type),
                                  asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
                    notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                    item.tok = ~0u;
                    -- state.num_remaining_tokens;
                    if (++ pending.streak >= kPreloadStages)
                        pending.speculative = true;
                } else {
                    // Mid-row tearing or not-yet-arrived speculative slot: return credit and fall back to tail probe.
                    notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                    item.tail_pending = item.valid & kRoutedMask;
                    pending.speculative = false;
                    pending.streak = 0;
                }
                ++ retired_this_call;
                if (retired_this_call < kCombinePendingWindow) {
                    while (ring_count < kPreloadStages and issue_one()) {}
                }
            }
            if (retired_this_call > 0) {
                for (uint32_t j = pending.count; j -- > 0;) {
                    if (pending.items[j].tok == ~0u)
                        pending.items[j] = pending.items[-- pending.count];
                }
                if (pending.cursor >= pending.count)
                    pending.cursor = 0;
            }
            return state.num_remaining_tokens == 0;
        } else {
            // Exact baseline MTE low-latency preload path (zero sentinel overhead on BS <= 128).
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
                    for (uint32_t i = kNumInputs; slot.pending and i -- > 0;) {
                        if ((slot.pending & (1u << i)) and (i == kConfig.num_topk ? state.shared_output_ready : is_route_ready(slot.meta[i]))) {
                            const auto src = i < kConfig.num_topk ?
                                combine_input + kConfig.get_combine_m_idx(i, slot.tok) * kConfig.hidden :
                                shared_output + static_cast<uint64_t>(slot.tok) * kConfig.hidden;
                            copy_gm_to_ub(ub_reduce_inputs[s].ptr() + static_cast<uint32_t>(asc_popc(slot.valid & ((1u << i) - 1u))) * kConfig.hidden,
                                          src, 1, kConfig.hidden, kConfig.hidden * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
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
            uint64_t valid_routed = 0;
            uint64_t metadata = 0;
            for (uint32_t topk_slot_idx = 0; topk_slot_idx < kConfig.num_topk; ++ topk_slot_idx) {
                const uint32_t token_topk_idx = token_idx * kConfig.num_topk + topk_slot_idx;
                if (topk_slot_idx == 0 or token_topk_idx % 2 == 0)
                    metadata = asc_load_dev(kWorkspace.token_dst_metadata.template get_ptr<uint64_t>(buffer, token_topk_idx & ~1u));
                const uint32_t dst_metadata = static_cast<uint32_t>(metadata >> (32 * (token_topk_idx % 2)));
                if (dst_metadata == ~uint32_t{0}) {
                    all_routes_valid = false;
                } else if constexpr (kSentinel) {
#if DEEP_GEMM_PACKED_COMBINE
                    const uint64_t row_idx = dst_metadata & layout::kReturnRowMask;
#else
                    const uint64_t row_idx = kConfig.get_combine_m_idx(topk_slot_idx, token_idx);
#endif
                    const auto row_ptr = combine_input + row_idx * kConfig.hidden;
                    const auto tail_ptr = reinterpret_cast<__gm__ uint64_t*>(row_ptr + kConfig.hidden) - 1;
                    if (asc_load_dev(tail_ptr) == layout::kCombineSentinelU64) {
                        state.blocking_rank_idx = dst_metadata >> 24;
                        state.token_idx = next_token_idx;
                        return false;
                    }
                    valid_routed |= 1ull << topk_slot_idx;
                } else if (not is_route_ready(dst_metadata)) {
                    state.token_idx = next_token_idx;
                    return false;
                }
            }
            if constexpr (kSentinel)
                state.active_routed_mask = valid_routed;
        }

        for (uint32_t channel_base = state.channel_idx; channel_base < kConfig.hidden; channel_base += num_chunk_channels) {
            const uint32_t num_channels = min(kConfig.hidden - channel_base, num_chunk_channels);
            if constexpr (kRMSNorm)
                wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, stage_idx);
            else
                wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx);

            // Pack valid routed inputs, then shared output, preserving accumulation order.
            uint32_t num_inputs = 0;
            if constexpr (kSentinel) {
                for (uint64_t m = state.active_routed_mask; m != 0; m &= m - 1ull) {
                    const uint32_t topk_slot_idx = static_cast<uint32_t>(asc_ffz(~m));
#if DEEP_GEMM_PACKED_COMBINE
                    const uint64_t row_idx = asc_load_dev(kWorkspace.token_dst_metadata.get_ptr(
                        buffer, token_idx * kConfig.num_topk + topk_slot_idx)) & layout::kReturnRowMask;
#else
                    const uint64_t row_idx = kConfig.get_combine_m_idx(topk_slot_idx, token_idx);
#endif
                    const auto src = combine_input + row_idx * kConfig.hidden + channel_base;
                    copy_gm_to_ub(ub_reduce_inputs[stage_idx].ptr() + num_inputs * num_channels,
                                  src, 1, num_channels, num_channels * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    ++ num_inputs;
                }
                if (num_inputs > 0) {
                    notify<PIPE_MTE2, PIPE_V>(kSentinelLoaded);
                    wait<PIPE_MTE2, PIPE_V>(kSentinelLoaded);
                    for (uint32_t r = 0; r < num_inputs; ++ r)
                        vf_check_sentinel(ub_reduce_inputs[stage_idx].ptr() + r * num_channels, num_channels, ub_sentinel_status, r);
                    notify<PIPE_V, PIPE_S>(kSentinelChecked);
                    wait<PIPE_V, PIPE_S>(kSentinelChecked);
                    const auto sentinel_status = reinterpret_cast<__ubuf__ volatile uint16_t*>(ub_sentinel_status);
                    bool ready = true;
                    for (uint32_t r = 0; r < num_inputs; ++ r)
                        ready &= sentinel_status[r] != layout::kCombineSentinelBF16;
                    if (not ready) {
                        if constexpr (kRMSNorm)
                            notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, stage_idx);
                        else
                            notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx);
                        return false;
                    }
                }
                if constexpr (kHasSharedExperts) {
                    copy_gm_to_ub(ub_reduce_inputs[stage_idx].ptr() + num_inputs * num_channels,
                                  shared_output + static_cast<uint64_t>(token_idx) * kConfig.hidden + channel_base,
                                  1, num_channels, num_channels * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    ++ num_inputs;
                }
            } else {
                for (uint32_t topk_slot_idx = 0; topk_slot_idx < kNumInputs; ++ topk_slot_idx) {
                    if (not all_routes_valid and topk_slot_idx < kConfig.num_topk and asc_load_dev(kWorkspace.token_dst_metadata.get_ptr(
                            buffer, token_idx * kConfig.num_topk + topk_slot_idx)) == ~uint32_t{0})
                        continue;
                    const auto src = topk_slot_idx < kConfig.num_topk ?
                        combine_input + kConfig.get_combine_m_idx(topk_slot_idx, token_idx) * kConfig.hidden + channel_base :
                        shared_output + static_cast<uint64_t>(token_idx) * kConfig.hidden + channel_base;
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
                                               uint64_t active_bank, uint32_t prev_tokens,
                                               CombineReduceState<kWorkspace>& reduce,
                                               __gm__ rmsnorm_type* rms_weight, float rms_eps,
                                               PipelineTimer<kTimer>& timer, const epilogue_fn_t& poll_epilogue = {}) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr bool kSentinel = kLowLatency and kUseSentinelCombine;
    if constexpr (not kLowLatency or kRMSNorm) {
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
    }
    if constexpr (kRMSNorm) {
        notify<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
        wait<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
    }

    constexpr uint32_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
    static_assert(kRowBytes <= UBSizeBytes and kRowBytes % sizeof(vector_uint32_t) == 0);
    constexpr ub_ptr<uint16_t> ub_sentinel_status(1, kSentinelStatusBytes / sizeof(uint16_t), 0);
    constexpr uint32_t kMetaRowBytes = combine_meta_row_bytes<kWorkspace>();
    constexpr uint32_t kTailProbeRowBytes = combine_tail_probe_row_bytes<kWorkspace>();
    constexpr ub_ptr<uint32_t> ub_token_meta(kCombinePendingWindow, kMetaRowBytes / sizeof(uint32_t), kSentinelHeaderBytes);
    constexpr ub_ptr<uint8_t> ub_tail_probe(kCombinePendingWindow, kTailProbeRowBytes, ub_token_meta.offset(1));
    constexpr uint32_t kReduceBaseAddr = kSentinel ? (kRMSNorm ? kSentinelHeaderBytes : combine_sentinel_base_addr<kWorkspace>()) : 0;
    constexpr uint32_t kReduceEndAddr = kSentinel ? UBSizeBytes
                                                  : (kLowLatency and not kRMSNorm ? UBSizeBytes - kDataBlockBytes : UBSizeBytes);
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kWorkspace, kRMSNorm, rmsnorm_type, true>(kReduceBaseAddr, kReduceEndAddr);
    static_assert(ub_reduce_inputs.shape_n > 0, "Combine UB overflow");
    constexpr uint32_t kPreloadStages = not kLowLatency or kRMSNorm or
        kConfig.num_topk + (kConfig.num_shared_experts > 0) >= 32 or ub_reduce_inputs.shape_n < kConfig.hidden ?
        0 : final_reduce_stages<kWorkspace, kSentinel, rmsnorm_type>();

    if constexpr (kRMSNorm) {
        constexpr uint32_t kWeightBytes = kConfig.hidden * sizeof(rmsnorm_type);
        constexpr ub_ptr<rmsnorm_type> ub_weight(1, kConfig.hidden, UBSizeBytes - 2 * kWeightBytes - sizeof(vector_float));
        copy_gm_to_ub(ub_weight, rms_weight, kWeightBytes);
        notify<PIPE_MTE2, PIPE_V>(kReduceFull);
        wait<PIPE_MTE2, PIPE_V>(kReduceFull);
    }

    if constexpr (kSentinel) {
#if DEEP_GEMM_PACKED_COMBINE
        // A token can have routes from multiple metadata owners, even on ranks
        // with no local expert work. Wait before prefetching the inverse map.
        for (uint32_t owner = 0; owner < kNumAICores; ++owner)
            comm::wait_until([&]() __aicore__ {
                return asc_load_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, owner)) == layout::kMetadataComplete;
            }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
        asc_sync_data_barrier(DSB_DDR);
#endif
        struct {
            struct {
                uint32_t tok = ~0u, valid = 0, tail_pending = 0;
#if DEEP_GEMM_PACKED_COMBINE
                uint32_t rows[kConfig.num_topk]{};
#endif
            } items[kPreloadStages ? kCombinePendingWindow : 1]{};
            uint32_t count = 0, cursor = 0;
            uint32_t meta_loaded = 0, meta_pos = 0;
            bool meta_waiting = false;
            bool speculative = false;
            uint32_t streak = 0;
        } pending{};
        pending.speculative = true;
        if constexpr (kPreloadStages > 0) {
            if (reduce.num_remaining_tokens > 0) {
                const uint32_t batch = min(reduce.num_remaining_tokens, kCombinePendingWindow);
                notify<PIPE_MTE3, PIPE_MTE2>(kTokenMetaUBEmpty);
                wait<PIPE_MTE3, PIPE_MTE2>(kTokenMetaUBEmpty);
                asc_copy_gm2ub_align(ub_token_meta.ptr(),
                                     kWorkspace.token_dst_metadata.get_ptr(buffer, reduce.token_idx * kConfig.num_topk),
                                     batch, kConfig.num_topk * sizeof(uint32_t), 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                     static_cast<uint64_t>(kNumAIVs) * kConfig.num_topk * sizeof(uint32_t), kMetaRowBytes);
                notify<PIPE_MTE2, PIPE_S>(kTokenMetaFull);
                pending.meta_loaded = batch;
                pending.meta_waiting = true;
            }
        }

        // All 36 AIV0 cores asynchronously reset the inactive bank (active_bank ^ 1) in 6 burst MTE3 commands/core,
        // hidden completely inside AIV0's 38-59 us wait for Shared GMM2 so combine_reduce has zero reset MTE3 traffic.
        if ((aiv_idx & 1u) == 0 and prev_tokens > 0) {
            const uint32_t core_idx = aiv_idx >> 1;
            const uint32_t reset_tokens = min(prev_tokens & ~layout::kPackedReturnBank, kConfig.num_max_tokens_per_rank);
            const uint32_t reset_chunk = ceil_div(reset_tokens, kNumAICores);
            const uint32_t reset_tok_begin = min(core_idx * reset_chunk, reset_tokens);
            const uint32_t reset_tok_end = min(reset_tok_begin + reset_chunk, reset_tokens);
            if (reset_tok_begin < reset_tok_end) {
                static_assert(kSentinelStatusBytes >= sizeof(vector_uint32_t) and
                              kSentinelStatusBytes % kDataBlockBytes == 0 and
                              kSentinelHeaderBytes >= kSentinelStatusBytes + sizeof(vector_uint32_t));
                constexpr ub_ptr<uint8_t> ub_sentinel_block(1, sizeof(vector_uint32_t), kSentinelStatusBytes);
                notify<PIPE_MTE3, PIPE_V>(kSentinelUBReady);
                wait<PIPE_MTE3, PIPE_V>(kSentinelUBReady);
                vf_fill_sentinel<sizeof(vector_uint32_t)>(ub_sentinel_block.template ptr<uint32_t>());
                notify<PIPE_V, PIPE_MTE3>(kSentinelFillDone);
                wait<PIPE_V, PIPE_MTE3>(kSentinelFillDone);
                const auto inactive_combine_input = kWorkspace.combine_input.get_ptr(buffer, (active_bank ^ 1ull) * kWorkspace.combine_bank_elems);
#if DEEP_GEMM_COMBINE_URMA
                constexpr uint32_t kSentinelChunkBytes = (not kRMSNorm and kRowBytes % 512 == 0) ? 512u : static_cast<uint32_t>(sizeof(vector_uint32_t));
                constexpr uint32_t kSentinelWriteBytes = (not kRMSNorm and kRowBytes % 512 == 0) ? kDataBlockBytes : static_cast<uint32_t>(sizeof(vector_uint32_t));
#else
                constexpr uint32_t kSentinelChunkBytes = (not kRMSNorm and kRowBytes % kL2SectorBytes == 0) ? kL2SectorBytes : static_cast<uint32_t>(sizeof(vector_uint32_t));
                constexpr uint32_t kSentinelWriteBytes = (not kRMSNorm and kRowBytes % kL2SectorBytes == 0) ? kDataBlockBytes : static_cast<uint32_t>(sizeof(vector_uint32_t));
#endif
                constexpr uint32_t kChunksPerRow = kRowBytes / kSentinelChunkBytes;
                constexpr uint32_t kMaxBurstRows = 65535u / kChunksPerRow;
                for (uint32_t reset_slot = 0; reset_slot < kConfig.num_topk; ++ reset_slot) {
                    for (uint32_t tok = reset_tok_begin; tok < reset_tok_end; tok += kMaxBurstRows) {
                        const uint32_t rows = min(reset_tok_end - tok, kMaxBurstRows);
                        const uint64_t m_idx = layout::reset_row(prev_tokens, kConfig.num_max_tokens_per_rank, reset_slot, tok);
                        const auto dst = reinterpret_cast<__gm__ uint8_t*>(inactive_combine_input + m_idx * kConfig.hidden) +
                                         (kSentinelChunkBytes - kSentinelWriteBytes);
                        asc_copy_ub2gm_align(dst, ub_sentinel_block.ptr(),
                                             static_cast<uint16_t>(rows * kChunksPerRow), kSentinelWriteBytes,
                                             asc_store_l2_cache_mode::NOTALLOC_CLEAN, kSentinelChunkBytes, 0);
                    }
                }
            }
        }
        if constexpr (not kRMSNorm)
            notify<PIPE_MTE3, PIPE_MTE2, kPreloadStages ? kPreloadStages : kNumReduceStages>(kReduceEmpty);

        const uint32_t num_shared_ready_cores = min(ceil_div(num_tokens, BLOCK_M) * kConfig.get_num_linear2_n_blocks(), kNumAICores);
        uint32_t idle_backoff = 32u;
        // 这段包含轮询、预取和归约发射，不是纯等待。
        timer.start(AIV_FINAL_REDUCE_POLL);
        comm::wait_until([&]() __aicore__ {
            const bool epilogue_done = poll_epilogue();
            if (reduce.num_remaining_tokens == 0) {
                if (epilogue_done)
                    return true;
                comm::backoff(idle_backoff);
                idle_backoff = min(idle_backoff * 2u, 256u);
                return false;
            }
            if constexpr (kConfig.num_shared_experts > 0) {
                if (not reduce.shared_output_ready) {
                    reduce.shared_output_ready = comm::is_block_ready<kWorkspace>(buffer, layout::kLinear2Ready, 0, num_shared_ready_cores);
                    if (not reduce.shared_output_ready) {
                        comm::backoff(idle_backoff);
                        idle_backoff = min(idle_backoff * 2u, 128u);
                        return false;
                    }
                    idle_backoff = 32u;
                }
            }
            const uint32_t prev_rem = reduce.num_remaining_tokens;
            const bool reduce_done = advance_combine_reduce<kWorkspace, kLowLatency, kRMSNorm, true, kPreloadStages>(
                buffer, output, num_tokens, active_bank, reduce, ub_reduce_inputs, rms_eps, timer, rms_weight, ~0u, &pending,
                ub_sentinel_status.ptr(), ub_token_meta.ptr(), ub_tail_probe.ptr());
            if (epilogue_done and reduce_done)
                return true;
            if (reduce.num_remaining_tokens == prev_rem) {
                comm::backoff(idle_backoff);
                idle_backoff = min(idle_backoff * 2u, 256u);
            } else {
                idle_backoff = 32u;
            }
            return false;
        }, [&]() __aicore__ {
            if (kConfig.num_shared_experts > 0 and not reduce.shared_output_ready) {
                comm::print_local_timeout(rank_idx);
                return;
            }
            uint32_t peer_idx = reduce.blocking_rank_idx;
            if constexpr (kPreloadStages > 0) {
                constexpr uint32_t kRoutedMask = (1u << kConfig.num_topk) - 1u;
                if (pending.count > 0) {
                    const auto& item = pending.items[0];
                    const uint32_t mask = item.tail_pending ? item.tail_pending : (item.valid & kRoutedMask);
                    if (mask != 0) {
                        const uint32_t route = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(mask)));
                        peer_idx = asc_load_dev(kWorkspace.token_dst_metadata.get_ptr(buffer, item.tok * kConfig.num_topk + route)) >> 24;
                    }
                }
            }
            comm::print_peer_timeout(rank_idx, aiv_idx, peer_idx,
                asc_load_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx)), false);
        });
        timer.end(AIV_FINAL_REDUCE_POLL);
    } else {
        struct { uint32_t tok = ~0u, valid = 0, pending = 0, meta[kConfig.num_topk]{}; } slots[kPreloadStages ? kPreloadStages : 1]{};
        // 这段包含轮询、预取和归约发射，不是纯等待。
        timer.start(AIV_FINAL_REDUCE_POLL);
        comm::wait_until([&]() __aicore__ {
            const uint32_t prev_rem = reduce.num_remaining_tokens;
            const bool reduce_done = advance_combine_reduce<kWorkspace, kLowLatency, kRMSNorm, true, kPreloadStages>(
                buffer, output, num_tokens, active_bank, reduce, ub_reduce_inputs, rms_eps, timer, rms_weight, ~0u, slots);
            if (poll_epilogue() and reduce_done)
                return true;
            if constexpr (kLowLatency) {
                if (reduce.num_remaining_tokens == prev_rem)
                    comm::backoff();
            }
            return false;
        }, [&]() __aicore__ {
            if (kConfig.num_shared_experts > 0 and not reduce.shared_output_ready) {
                comm::print_local_timeout(rank_idx);
                return;
            }
            const uint32_t peer_idx = reduce.blocking_rank_idx;
            comm::print_peer_timeout(rank_idx, aiv_idx, peer_idx,
                asc_load_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx)), false);
        });
        timer.end(AIV_FINAL_REDUCE_POLL);

        // Empty ranks also wait for peer writes before the next invocation reuses scratch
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
template <const auto& kWorkspace, bool kLowLatency, bool kRMSNorm, bool kInterleaveNZ, typename rmsnorm_type, bool kTimer>
__aicore__ inline void aiv0_weight_pipeline(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                            uint32_t num_tokens, uint32_t rank_idx, uint64_t active_bank,
                                            CombineReduceState<kWorkspace>& reduce,
                                            uint32_t num_routed_m_blocks, uint32_t phase0_blocks,
                                            const layout::Weights& weights, uint32_t core_idx, __gm__ rmsnorm_type* rms_weight,
                                            float rms_eps, PipelineTimer<kTimer>& timer) {
    constexpr auto& kConfig = kWorkspace.config;

    constexpr uint32_t FRAC_K = get_frac_k<uint8_t>();
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kNumL1AStages * BLOCK_M * BLOCK_K);

    // Weight staging; final reduction reuses UB after MTE3 drains
    constexpr ub_ptr<uint8_t> ub_fp4(1, L0BSizeBytes / 2);
    constexpr ub_ptr<uint8_t> ub_nz(1, L0BSizeBytes, ub_fp4.offset(kNumFP4Stages));
    // Large-batch streaming mode (!kLowLatency) keeps 1 NZ slot to reserve UB for early combine reduction
    constexpr uint32_t kNumNZStages = kLowLatency ? 2 : 1;
    static_assert(not kInterleaveNZ or kNumNZStages == 2);
    constexpr uint32_t kNZStripeBytes = 256;
    constexpr uint32_t kNZSlotStride = kInterleaveNZ ? kNZStripeBytes : L0BSizeBytes;
    constexpr uint32_t kNZVectorStride = kInterleaveNZ ? kNumNZStages : 1;
    static_assert(sizeof(vector_uint8_t) == kNZStripeBytes and L0BSizeBytes % kNZStripeBytes == 0);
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

            // One L1B credit covers both K128 pieces of this N512/K256 block.
            wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, l1b_stage_idx);
            constexpr uint32_t kWeightSubK = L0BSizeBytes / BLOCK_N;
            for (uint32_t sub_k = 0; sub_k < valid_k; sub_k += kWeightSubK) {
                wait<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
                copy_gm_to_ub(ub_fp4[fp4_stage_idx],
                              const_cast<__gm__ uint8_t*>(weight_data + static_cast<uint64_t>(k_idx + sub_k) * BLOCK_N / 2),
                              kWeightSubK * BLOCK_N / 2, weight_l2_hint);
                notify<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);

                // Expand one 32-KiB FP4 slot into one 64-KiB FP8 NZ slot.
                wait<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);
                wait<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
                const auto nz_ptr = ub_nz.ptr() + nz_stage_idx * kNZSlotStride;
                vf_cast_fp4_to_fp8_scaled<BLOCK_N * kWeightSubK, kNZVectorStride>(ub_fp4[fp4_stage_idx].ptr(), nz_ptr);
                notify<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
                notify<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);

                wait<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);
                const auto l1b_ptr = l1b[l1b_stage_idx].template ptr<uint8_t>() + sub_k * BLOCK_N;
                if constexpr (not kInterleaveNZ) {
                    asc_copy_ub2l1(l1b_ptr, nz_ptr, kWeightSubK / FRAC_K, BLOCK_N, 0, 0);
                } else {
                    constexpr uint32_t kStripeBlocks = kNZStripeBytes / kDataBlockBytes;
                    asc_copy_ub2l1(l1b_ptr, nz_ptr, L0BSizeBytes / kNZStripeBytes, kStripeBlocks,
                                   (kNumNZStages - 1) * kStripeBlocks, 0);
                }
                notify<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
                fp4_stage_idx = (fp4_stage_idx + 1) % kNumFP4Stages;
                nz_stage_idx = (nz_stage_idx + 1) % kNumNZStages;
            }
            // Both NZ ranges are complete before Cube sees this Full.
            notify_intra_block<PIPE_MTE3, 0>(kL1BFull, l1b_stage_idx);
            l1b_stage_idx = (l1b_stage_idx + 1) % kNumL1BStages;
            if constexpr (not kLowLatency) {
                timer.finish(prologue_event, prologue_trace);
                advance_combine_reduce<kWorkspace, false, kRMSNorm>(buffer, output, num_tokens, active_bank, reduce, ub_reduce_inputs, rms_eps, timer, rms_weight, 1);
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
    constexpr bool kSentinel = kLowLatency and kUseSentinelCombine;
    constexpr bool kHasSharedExperts = kConfig.num_shared_experts > 0;
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(BLOCK_M, BLOCK_K, 0);
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, l1a.offset(kNumL1AStages));
    constexpr uint32_t kSFPairsPerKBlock = BLOCK_K / MX_SF_DIVISOR;
    constexpr uint32_t kNumSFPairsPerChunk = (L1SizeBytes - l1b.offset(kNumL1BStages)) /
        (kNumSFStages * (BLOCK_M + BLOCK_N) * sizeof(int16_t)) / kSFPairsPerKBlock * kSFPairsPerKBlock;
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
    const auto shared_output = kWorkspace.shared_output.get_ptr(buffer);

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
                                // Store shared output separately; routed output to the ring
                                const auto output_base = is_shared ? shared_output : routed_output;
                                const uint64_t output_m_idx = is_shared ?
                                    static_cast<uint64_t>(pool_block_idx) * BLOCK_M :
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
    for (uint32_t peer_idx = core_idx; peer_idx < kConfig.num_ranks; peer_idx += kNumAICores)
        asc_store_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx), uint64_t{0});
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
#if DEEP_GEMM_PACKED_COMBINE
        asc_store_dev(&retired->prev_tokens, uint64_t{num_tokens | layout::kPackedReturnBank});
#else
        asc_store_dev(&retired->prev_tokens, uint64_t{kSentinel ? num_tokens : 0u});
#endif
        asc_store_dev(&retired->epoch, epoch);
    }
    asc_sync_data_barrier(DSB_DDR);
}

#if DEEP_GEMM_COMBINE_URMA
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kCombineWqeDone{7};
constexpr uint32_t kCombineWqeRows = 64;
#endif

// AIV1: epilogue, dispatch, and combine
template <const auto& kWorkspace, bool kLowLatency, bool kRMSNorm, typename rmsnorm_type, bool kTimer>
__aicore__ inline void aiv1_epilogue_comm(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                          uint32_t num_tokens, uint32_t rank_idx,
                                          uint64_t current_epoch, uint32_t prev_tokens,
                                          CombineReduceState<kWorkspace>& reduce,
                                          float activation_clamp, uint32_t core_idx, const layout::SymBuffer& sym_buffer,
                                          __gm__ rmsnorm_type* rms_weight, float rms_eps, PipelineTimer<kTimer>& timer
#if DEEP_GEMM_COMBINE_URMA
                                          , __gm__ void* urma_channels, __gm__ int32_t* urma_rows
#endif
                                          ) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr bool kSentinel = kLowLatency and kUseSentinelCombine;
    const uint64_t active_bank = kSentinel ? (current_epoch & 1ull) : 0ull;
    constexpr bool kHasSharedExperts = kConfig.num_shared_experts > 0;
    constexpr uint32_t num_first_wave_blocks = ceil_div(kNumAICores, kConfig.get_num_linear1_n_blocks());

    constexpr uint32_t kNumOutputSFPairs = (BLOCK_N / 2) / MX_SF_DIVISOR;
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
    constexpr ub_ptr<bfloat16_t> ub_push_token(1, kConfig.hidden, aligned(ub_progress_delta.offset(1), static_cast<uint32_t>(layout::kNumBufferAlignmentBytes)));
    constexpr ub_ptr<uint64_t> ub_ready_sentinel(1, kDataBlockBytes / sizeof(uint64_t), UBSizeBytes - kDataBlockBytes);
    constexpr uint32_t kPushUBEnd = (kLowLatency and not kSentinel) ? ub_ready_sentinel.addr : UBSizeBytes;
    static_assert(ub_push_token.offset(kNumPushStagesWithEarlyReduce) <= kPushUBEnd, "AIV1 push UB overflow");
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kWorkspace, kRMSNorm, rmsnorm_type>(ub_push_token.offset(kNumPushStagesWithEarlyReduce));
    if constexpr (not kLowLatency and kRMSNorm)
        static_assert(ub_reduce_inputs.addr + kConfig.hidden * (2 * sizeof(rmsnorm_type)) + sizeof(vector_float) <= UBSizeBytes);
    constexpr uint32_t num_push_stages_in_ub = (kPushUBEnd - ub_push_token.addr) / ub_push_token.size_per_stage();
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
    const uint64_t active_bank_elems = active_bank * kWorkspace.combine_bank_elems;
    bool lag_enabled = false;
    for (uint32_t i = 0; i < ub_progress_delta.shape_n; ++ i)
        ub_progress_delta.ptr()[i] = i == 0;
    if constexpr (kLowLatency and not kSentinel)
        ub_ready_sentinel.ptr()[0] = ~uint64_t{0};
    asc_sync_data_barrier(DSB_UB);
    copy_gm_to_ub(ub_offsets.template ptr<uint8_t>(), reinterpret_cast<__gm__ uint8_t*>(sym_buffer.offsets), 1, kConfig.num_ranks * sizeof(int64_t), kConfig.num_ranks * sizeof(int64_t));
    notify<PIPE_MTE2, PIPE_S>(kPeerOffsetsFull);
#if DEEP_GEMM_COMBINE_URMA
    static_assert(kLowLatency and layout::supports_combine_urma(kConfig.num_ranks));
    using JettyState = urma::State<kConfig.num_ranks>;
    constexpr uint32_t jetty_state_addr = aligned(ub_push_token.offset(num_push_stages), uint32_t{32});
    constexpr uint32_t wqe_addr = aligned(jetty_state_addr + static_cast<uint32_t>(sizeof(JettyState)), uint32_t{64});
    static_assert(aligned(static_cast<uint32_t>(sizeof(JettyState)), kDataBlockBytes) <= layout::kJettyCacheBytesPerCore);
    static_assert(wqe_addr + (kCombineWqeRows + 1) * urma::kNumWQEBBBytes <= UBSizeBytes);
    auto jetty_state = reinterpret_cast<__ubuf__ JettyState*>(static_cast<uint64_t>(jetty_state_addr));
    const auto jetty_cache_gm = kWorkspace.urma_jetty_cache.get_ptr(buffer, static_cast<uint64_t>(core_idx) * layout::kJettyCacheBytesPerCore);
    urma::Jetty<kConfig.num_ranks, 1, kCombineWqeRows + 1, kCombineWqeDone> jetty(
        jetty_state, ub_ptr<uint64_t>(1, 1, wqe_addr).ptr(), urma_channels, rank_idx, core_idx, jetty_cache_gm);
    const uint32_t wqes_per_doorbell = kPackedCombine ? (num_tokens <= 256 ? 1u : 2u)
                                                      : (num_tokens > 256 ? 32u : kCombineWqeRows);
    const uint32_t overlap_rows = num_tokens <= 128 ? 1u : (num_tokens <= 256 ? 4u : 16u);
    uint32_t sent_rows = 0;
    bool has_unsignaled = false;
    assert(jetty_state->completed == jetty_state->completions);
    const auto retire_urma = [&]() __aicore__ {
        comm::wait_until([&]() __aicore__ { return jetty.poll() == jetty_state->completions; },
                         [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
        jetty_state->start_head = jetty_state->head;
    };
    const auto submit_urma = [&](bool signal = false, bool ready_write = false) __aicore__ {
        if (jetty.num_written_wqes == 0 and (not signal or not has_unsignaled))
            return;
        // ready_write is timed by advance_dispatch_send, including WQE construction.
        const auto trace = ready_write ? MAX_DYNAMIC_ITER : timer.begin(AIV_COMBINE_BLOCK);
        if (signal) {
            // Single-batch V0 reuses last WRITE for CQE; V5 Lag or multi-batch unsignaled windows append one fencing NOP.
            if (jetty.num_written_wqes > 0 and (ready_write or (not lag_enabled and not has_unsignaled))) {
                jetty.checkpoint_last_write(ready_write);
            } else {
                if (jetty.num_written_wqes == 0)
                    jetty.begin_stage(jetty_state->head);
                jetty.append_checkpoint(jetty_state->head);
                jetty.advance_checkpoint();
            }
            has_unsignaled = false;
        } else {
            has_unsignaled = true;
        }
        jetty.flush_stage();
        // 等 WQE DMA 完成，再敲 doorbell。单独的槽信用留给下一批 begin_stage。
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
        jetty.commit();
        timer.finish(AIV_COMBINE_BLOCK, trace);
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
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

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

        DispatchDestination dst;

        // Permute the concatenated source rows without changing their counts
        uint32_t src_m_stride = 1;
        uint32_t src_m_step = 0;
        uint32_t src_m_idx = 0;
        uint32_t src_rank_idx = 0;
        uint32_t src_first_rank = 0, src_prefix = 0, src_count = 0;
    };
    DispatchPullState pull{.m_idx_in_block = core_idx, .expert = {.rank_idx = rank_idx}};
    // MTE pull and SwiGLU issue envelopes never add a completion fence.
    int64_t dispatch_start = 0, swiglu_start = 0;
    uint32_t dispatch_rows = 0;
    const auto wait_for_stores = []() __aicore__ {
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
    };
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
                const uint32_t dst_begin = kPackedCombine ? rows.dst_begin(pull.valid_m) : rows.begin;
                pull.valid_m = rows.end;
                pull.m_idx_in_block = sched::get_owner_first_row(rows.begin, core_idx);
                if (pull.m_idx_in_block < pull.valid_m) {
                    constexpr uint32_t kLocalExperts = kConfig.num_experts / kConfig.num_ranks;
                    pull.src_count = rows.group_tokens;
                    pull.src_prefix = rows.src_prefix;
                    pull.src_first_rank = pull.src_rank_idx = rows.first_src_rank;
                    pull.src_m_stride = asc_load_dev(kWorkspace.expert_src_m_stride.get_ptr(
                        buffer, v4_group * kLocalExperts + pull.expert.local_expert_idx));
                    if constexpr (kPackedCombine)
                        pull.dst.init(dst_begin, rows.end - rows.begin, expert_m_begin + rows.begin - rows.expert_group_begin,
                                      pull.src_count, pull.src_m_stride);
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
                if constexpr (kPackedCombine)
                    pull.dst.init(0, pull.valid_m, expert_m_begin, pull.src_count, pull.src_m_stride);
                pull.src_m_idx = static_cast<uint64_t>(expert_m_begin + core_idx) * pull.src_m_stride % pull.src_count;
                if (pull.src_rank_idx != pull.src_first_rank and
                    pull.src_m_idx + pull.src_prefix < pull.src_m_end[pull.src_rank_idx - 1])
                    pull.src_rank_idx = pull.src_first_rank;
            }
        }

        for (uint32_t step_idx = 0; step_idx < (kLowLatency ? ceil_div(BLOCK_M, kNumAICores) : kNumCommRowsPerStep) and pull.m_idx_in_block < pull.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = pull.m_idx_in_block;
            const uint32_t stage_idx = pull.stage_idx;
            const uint32_t first_src = pull.src_m_idx;
            uint32_t dst2 = 0;
            while (pull.src_m_idx + pull.src_prefix >= pull.src_m_end[pull.src_rank_idx])
                ++ pull.src_rank_idx;
            const uint32_t src_rank_idx = pull.src_rank_idx;
            const uint32_t peer_begin = src_rank_idx == 0 ? 0 : pull.src_m_end[src_rank_idx - 1] - pull.src_prefix;
            const uint32_t peer_end = pull.src_m_end[src_rank_idx] - pull.src_prefix;
            const uint32_t dst = kPackedCombine ? pull.dst.row(first_src, pull.src_count, pull.src_m_stride) : m_idx_in_block;
            uint32_t peer_dst = 0;
            const uint32_t src_slot_idx = kPackedCombine
                ? pull.dst.slot(dst, peer_begin, peer_end, pull.src_count, pull.src_m_stride, &peer_dst)
                : first_src - peer_begin;
            bool inbox_input = false;
            __gm__ uint8_t* inbox_packet = nullptr;
            uint32_t inbox_rows = 0;
#if DEEP_GEMM_COMBINE_URMA
            if constexpr (kWorkspace.dispatch_urma_write) {
                inbox_input = jetty.has_peer(src_rank_idx);
                if (inbox_input) {
                    const uint64_t packet_idx = (static_cast<uint64_t>(src_rank_idx) *
                        (kConfig.num_experts / kConfig.num_ranks) + pull.expert.local_expert_idx) *
                        kWorkspace.dispatch_chunks_per_expert + src_slot_idx / layout::kDispatchChunkRows;
                    if (asc_load_dev(kWorkspace.dispatch_ready.get_ptr(buffer, packet_idx)) != current_epoch)
                        return;
                    asc_sync_data_barrier(DSB_DDR);
                    inbox_packet = kWorkspace.dispatch_inbox.get_ptr(buffer, packet_idx * kWorkspace.dispatch_packet_bytes);
                    const uint32_t source_begin = src_rank_idx == 0 ? 0 : pull.src_m_end[src_rank_idx - 1];
                    inbox_rows = min(layout::kDispatchChunkRows, pull.src_m_end[src_rank_idx] - source_begin -
                        src_slot_idx / layout::kDispatchChunkRows * layout::kDispatchChunkRows);
                }
            }
#endif
            pull.m_idx_in_block += kNumAICores;
            const auto source_token = [&](uint64_t metadata) __aicore__ {
#if DEEP_GEMM_COMBINE_URMA
                if (static_cast<uint32_t>(metadata) & layout::kCompactRoute)
                    return layout::return_token(static_cast<uint32_t>(metadata));
#endif
                return static_cast<uint32_t>(metadata) / kConfig.num_topk;
            };

            consume_src_row();
            const auto remote_base = layout::SymBuffer::map(buffer, src_rank_idx, ub_offsets.ptr());

            // Resolve the source token
            wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
            uint64_t token_metadata = 0;
            uint64_t second_metadata = 0;
            uint32_t src_token_stride = 0;
            if constexpr (kLowLatency) {
                const uint64_t meta_bank_offset = active_bank * layout::kFastSrcMetadataBankElems;
                const auto metadata_ptr = kWorkspace.fast_src_metadata.get_ptr(buffer,
                    meta_bank_offset + kConfig.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx, src_slot_idx, layout::kNumFastSrcSlotsPerExpert));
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
                    if (not inbox_input and pull.pool_block_idx < num_first_wave_blocks and
                        dispatch_pair_room(m_idx_in_block, pull.valid_m, kNumAICores, stage_idx, kNumPullStages) and
                        pull.src_m_step != 0 and
                        dispatch_pair_same_peer(pull.src_m_idx, peer_begin, peer_end)) {
                        dst2 = kPackedCombine ? pull.dst.row(pull.src_m_idx, pull.src_count, pull.src_m_stride)
                                              : m_idx_in_block + kNumAICores;
                        // Same peer and block, so the slot and GM row deltas are identical.
                        const uint32_t second_slot = kPackedCombine ? src_slot_idx + dst2 - dst : pull.src_m_idx - peer_begin;
                        const auto second_ptr = kWorkspace.fast_src_metadata.get_ptr(buffer,
                            meta_bank_offset + kConfig.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx,
                                second_slot, layout::kNumFastSrcSlotsPerExpert));
                        const uint64_t candidate = asc_load_dev(second_ptr);
                        if ((candidate & layout::kRecordArrivalBit) != 0) {
                            second_metadata = candidate & ~uint64_t{layout::kRecordArrivalBit};
                            src_token_stride = dispatch_pair_stride(source_token(token_metadata),
                                source_token(second_metadata), kNumAICores);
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
            const uint32_t src_token_idx = source_token(token_metadata);

            const uint32_t rows = src_token_stride != 0 ? 2 : 1;
            const uint32_t src_stride = rows == 2 ? src_token_stride : 1;
            pull.stage_idx = (stage_idx + rows) % kNumPullStages;
            constexpr uint32_t sf_bytes = kConfig.num_input_sf_pairs * sizeof(int16_t);
            if constexpr (kTimer and not kWorkspace.dispatch_urma_write) {
                if (dispatch_rows == 0)
                    dispatch_start = asc_get_system_cycle();
                dispatch_rows += rows;
            }
            auto token_input = kWorkspace.input.acts.data.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.hidden);
            auto scale_input = kWorkspace.input.acts.sf.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.num_input_sf_pairs);
            if constexpr (kWorkspace.dispatch_urma_write) {
                if (inbox_input) {
                    const uint32_t row = src_slot_idx % layout::kDispatchChunkRows;
                    token_input = reinterpret_cast<__gm__ float8_e4m3_t*>(inbox_packet + 32) + uint64_t{row} * kConfig.hidden;
                    scale_input = reinterpret_cast<__gm__ int16_t*>(inbox_packet + 32 + uint64_t{inbox_rows} * kConfig.hidden) +
                        uint64_t{row} * kConfig.num_input_sf_pairs;
                }
            }
            copy_gm_to_ub(ub_pull_token[stage_idx],
                          token_input,
                          rows, kConfig.hidden, src_stride * kConfig.hidden, kConfig.hidden,
                          inbox_input ? asc_load_l2_cache_mode::NOTALLOC_DROP :
                              (kLowLatency ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM));
            copy_gm_to_ub(ub_pull_sf[stage_idx].ptr(),
                          scale_input,
                          rows, kConfig.num_input_sf_pairs, src_stride * sf_bytes,
                          inbox_input ? asc_load_l2_cache_mode::NOTALLOC_DROP :
                              (kLowLatency ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM));
            // 一个 Full 覆盖整个 MTE2 批次，MTE3 最后归还两份 Empty。
            notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);

            const uint64_t pool_base = static_cast<uint64_t>(pull.pool_block_idx) * BLOCK_M;
            const uint64_t ring_base = kConfig.get_ring_m_idx(pull.pool_block_idx);
            const auto store_inputs = [&](uint32_t row, uint32_t stage, uint32_t n, uint32_t stride) __aicore__ {
                copy_ub_to_gm(kWorkspace.routed.l1_acts.data.get_ptr(buffer, (ring_base + row) * kConfig.hidden),
                              ub_pull_token[stage].ptr(), n, kConfig.hidden, stride * kConfig.hidden, kWriteThroughShare);
                copy_ub_to_gm(kWorkspace.routed.l1_acts.sf.get_ptr(buffer, (ring_base + row) * kConfig.num_input_sf_pairs),
                              ub_pull_sf[stage].ptr(), n, kConfig.num_input_sf_pairs, stride * sf_bytes, kWriteThroughShare);
            };
            wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
            // MTE3 has no negative stride. A reversed pair still uses one MTE2 pull.
            if (kPackedCombine && rows == 2 && dst2 < dst) {
                store_inputs(dst, stage_idx, 1, 1);
                store_inputs(dst2, stage_idx + 1, 1, 1);
            } else {
                store_inputs(dst, stage_idx, rows, rows == 2 ? dst2 - dst : 1);
            }
            notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
            if (rows == 2)
                notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx + 1);

            const auto store_route = [&](uint64_t dst, uint64_t metadata) __aicore__ {
                const uint32_t route = static_cast<uint32_t>(metadata);
                uint32_t combine_m_idx;
#if DEEP_GEMM_COMBINE_URMA
                if (route & layout::kCompactRoute) {
                    combine_m_idx = (route >> layout::kReturnTokenBits) & layout::kReturnRowMask;
                    if constexpr (kPackedCombine) {
                        const uint32_t row = dst - pool_base;
                        const uint32_t offset = row - peer_dst;
                        uint32_t send_rows = 0;
                        if (offset % layout::kReturnBatch == 0) {
                            const uint32_t end = pull.dst.row(peer_end, pull.src_count, pull.src_m_stride);
                            send_rows = layout::return_batch_rows<layout::kReturnBatch>(offset, end - row);
                        }
                        combine_m_idx |= layout::kGroupedRows | (send_rows << layout::kReturnRowBits);
                    }
                } else
#endif
                {
                    combine_m_idx = kConfig.get_combine_m_idx(route % kConfig.num_topk, route / kConfig.num_topk);
                }
                asc_store_dev(kWorkspace.routed.topk_weights.template get_ptr<uint32_t>(buffer, dst), static_cast<uint32_t>(metadata >> 32));
                asc_store_dev(kWorkspace.routed.src_metadata.get_ptr(buffer, dst), static_cast<uint32_t>(combine_m_idx) | (src_rank_idx << 24));
            };
            store_route(pool_base + dst, token_metadata);
            if (rows == 2)
                store_route(pool_base + dst2, second_metadata);
        }

        if (pull.m_idx_in_block >= pull.valid_m) {
            if (not kConfig.pod_union_fixed_m or not v4_mixed or v4_pass == 1) {
                const auto trace = timer.begin(AIV_DISPATCH_SYNC);
                publish_block_progress(layout::kDispatched, num_shared_m_blocks + pull.pool_block_idx);
                timer.finish(AIV_DISPATCH_SYNC, trace);
                timer.annotate(AIV_DISPATCH_SYNC, trace, pull.pool_block_idx);
            }
            if constexpr (kTimer and not kWorkspace.dispatch_urma_write) {
                if (dispatch_rows != 0) {
                    timer.record_issue(AIV_DISPATCH_BLOCK, dispatch_start);
                    dispatch_rows = 0;
                }
            }
            ++ pull.pool_block_idx;
            pull.m_idx_in_block = core_idx;
        }
    };

    uint32_t dispatch_expert = kWorkspace.dispatch_urma_write ? core_idx : kConfig.num_experts;
    uint32_t dispatch_row = 0;
    const auto advance_dispatch_send = [&]() __aicore__ {
#if DEEP_GEMM_COMBINE_URMA
        if constexpr (kWorkspace.dispatch_urma_write) {
            constexpr uint32_t experts_per_rank = kConfig.num_experts / kConfig.num_ranks;
            while (dispatch_expert < kConfig.num_experts) {
                const uint32_t peer = dispatch_expert / experts_per_rank;
                if (not jetty.has_peer(peer)) {
                    dispatch_expert += kNumAICores;
                    continue;
                }
                if (asc_load_dev(kWorkspace.dispatch_source_epoch.get_ptr(buffer, dispatch_expert)) != current_epoch)
                    return false;
                asc_sync_data_barrier(DSB_DDR);
                const uint32_t total = asc_load_dev(kWorkspace.dispatch_source_rows.get_ptr(buffer, dispatch_expert));
                if (dispatch_row == total) {
                    dispatch_expert += kNumAICores;
                    dispatch_row = 0;
                    continue;
                }
                const auto peer_base = layout::SymBuffer::map(buffer, peer, ub_offsets.ptr());
                if (asc_load_dev(&kWorkspace.retired.get_ptr(peer_base)->epoch) < current_epoch - 1)
                    return false;

                const uint32_t count = min(layout::kDispatchChunkRows, total - dispatch_row);
                const uint64_t packet_idx = uint64_t{dispatch_expert} * kWorkspace.dispatch_chunks_per_expert +
                    dispatch_row / layout::kDispatchChunkRows;
                const auto packet = kWorkspace.dispatch_send.get_ptr(buffer, packet_idx * kWorkspace.dispatch_packet_bytes);
                const auto x = reinterpret_cast<__gm__ float8_e4m3_t*>(packet + 32);
                const auto sf = reinterpret_cast<__gm__ int16_t*>(packet + 32 + uint64_t{count} * kConfig.hidden);
                const auto routes = kWorkspace.expert_token_topk_idx.get_ptr(buffer,
                    uint64_t{dispatch_expert} * kConfig.num_src_slots_per_expert + dispatch_row);

                // Borrow the receive scratch only after all its outstanding stores finish.
                wait<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);
                for (uint32_t row = 0; row < count; ++row) {
                    const uint32_t token = asc_load_dev(routes + row) / kConfig.num_topk;
                    copy_gm_to_ub(ub_pull_token[0], kWorkspace.input.acts.data.get_ptr(buffer, uint64_t{token} * kConfig.hidden),
                                  kConfig.hidden, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    copy_gm_to_ub(ub_pull_sf[0].ptr(), kWorkspace.input.acts.sf.get_ptr(buffer, uint64_t{token} * kConfig.num_input_sf_pairs),
                                  1, kConfig.num_input_sf_pairs, kConfig.num_input_sf_pairs * sizeof(int16_t),
                                  asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, 0);
                    wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, 0);
                    copy_ub_to_gm(x + uint64_t{row} * kConfig.hidden, ub_pull_token[0].ptr(),
                                  1, kConfig.hidden, kConfig.hidden, kWriteThroughShare);
                    copy_ub_to_gm(sf + uint64_t{row} * kConfig.num_input_sf_pairs, ub_pull_sf[0].ptr(),
                                  1, kConfig.num_input_sf_pairs, kConfig.num_input_sf_pairs * sizeof(int16_t), kWriteThroughShare);
                    notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, 0);
                    wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, 0);
                }
                notify<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);
                wait_for_stores();
                asc_store_dev(reinterpret_cast<__gm__ uint64_t*>(packet), current_epoch);
                asc_sync_data_barrier(DSB_DDR);

                // Leave the older Combine prefix on the same SQ; ready will checkpoint it.
                submit_urma(false);
                {
                    TimerScope<kTimer> trace(timer, AIV_DISPATCH_BLOCK);
                    jetty.begin_stage(jetty_state->head);
                    const uint64_t remote_packet = (uint64_t{rank_idx} * experts_per_rank + dispatch_expert % experts_per_rank) *
                        kWorkspace.dispatch_chunks_per_expert + dispatch_row / layout::kDispatchChunkRows;
                    const uint64_t payload_bytes = uint64_t{count} * (kConfig.hidden + kConfig.num_input_sf_pairs * sizeof(int16_t));
                    jetty_state->head = jetty.write_at(jetty_state->head, peer,
                        kWorkspace.dispatch_inbox.offset + remote_packet * kWorkspace.dispatch_packet_bytes + 32,
                        packet + 32, payload_bytes);
                    jetty_state->head = jetty.write_at(jetty_state->head, peer,
                        kWorkspace.dispatch_ready.offset + remote_packet * kL2SectorBytes, packet, sizeof(uint64_t));
                    // This real ready WRITE fences both kinds of preceding work on the shared SQ.
                    submit_urma(true, true);
                }  // Request submitted; the original credit wait is outside the issue span.
                if (jetty_state->head - jetty_state->start_head + 6 >= jetty_state->sq_depth or
                    jetty_state->completions - jetty_state->completed + 1 >= jetty_state->cq_depth)
                    retire_urma();
                dispatch_row += count;
                return true;
            }
        }
#endif
        return false;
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
            metadata_ready = true;
        }
        if (epi.phase == sched::BlockPhase::kNone or epi.phase == sched::BlockPhase::kDone)
            return;
        // Prioritize initial pull and routed pushes over shared epilogue in low-latency mode,
        // without starving multi-wave shared Linear1 credits or spinning idle while V5 waits for metadata.
        const uint32_t active_routed_blocks = lag_enabled ? lag_split :
            (kConfig.pod_union_fixed_m ? v4_end : (phase0_released ? num_routed_m_blocks : phase0_blocks));
        const uint32_t first_pull_end = metadata_ready ? min(num_first_wave_blocks, active_routed_blocks) : num_first_wave_blocks;
        const bool can_pull_now = metadata_ready or (not kConfig.pod_union_phases and not kConfig.pod_union_fixed_m);
        // Alternating odd-N blocks differ by at most one task between domains,
        // so global tasks > 32 is equivalent to a domain needing more than 16 credits.
        const bool shared_l1_needs_credit = num_shared_m_blocks * kConfig.get_num_shared_linear1_n_blocks() > kNumAICores and
            asc_load_dev(num_issued_gemms_ptr) > epi.num_completed_gemms;
        if (kLowLatency and ((epi.phase == sched::BlockPhase::kSharedLinear1 and can_pull_now and not shared_l1_needs_credit and pull.pool_block_idx < first_pull_end) or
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
            // One tile can span multiple STORE_BLOCK_M stages. Start at its first payload issue.
            if (not is_shared) {
                const auto route_weights = kWorkspace.routed.topk_weights.get_ptr(
                    buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M + stage_m_begin);
                wait<PIPE_V, PIPE_MTE2>(kTopkEmpty);
                if constexpr (kTimer) {
                    if (stage_idx == 0)
                        swiglu_start = asc_get_system_cycle();
                }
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
                if constexpr (kTimer) {
                    if (stage_idx == 0)
                        swiglu_start = asc_get_system_cycle();
                }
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
            if constexpr (kTimer) {
                timer.record_issue(is_shared ? AIV_SHARED_SWIGLU_TILE : AIV_SWIGLU_TILE,
                                   swiglu_start);
            }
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
            if (!kPackedCombine && jetty.num_written_wqes >= overlap_rows)
                submit_urma();
#endif
            return;
        }

        const uint32_t pool_block_idx = push.pool_block_idx;
        if (push.m_idx_in_block == core_idx) {
            uint32_t expert_m_begin;
            push.valid_m = push.expert.advance_to(buffer, pool_block_idx, &expert_m_begin);
#if DEEP_GEMM_PACKED_COMBINE
            push.m_idx_in_block = urma::first_push_row<layout::kReturnBatch>(0, core_idx);
#endif
            if (kConfig.pod_union_fixed_m and not lag_enabled) {
                const auto rows = sched::get_pod_v4_rows(buffer, push.expert, expert_m_begin, push.valid_m, v4_group);
#if DEEP_GEMM_PACKED_COMBINE
                const uint32_t begin = rows.dst_begin(push.valid_m);
                push.valid_m = begin + rows.end - rows.begin;
                push.m_idx_in_block = urma::first_push_row<layout::kReturnBatch>(begin, core_idx);
#else
                push.valid_m = rows.end;
                push.m_idx_in_block = sched::get_owner_first_row(rows.begin, core_idx);
#endif
            }
        }
        const auto src_metadata_base = kWorkspace.routed.src_metadata.get_ptr(buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M);
        const auto src_block = routed_output + kConfig.get_ring_m_idx(pool_block_idx) * kConfig.hidden;

        for (uint32_t step_idx = 0; step_idx < (kLowLatency ? 1u : kNumCommRowsPerStep) and push.m_idx_in_block < push.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = push.m_idx_in_block;
            const uint32_t metadata = asc_load_dev(src_metadata_base + m_idx_in_block);
            const bool grouped = kPackedCombine && (metadata & layout::kGroupedRows);
            const uint32_t dst_rank_idx = (kPackedCombine ? metadata & ~layout::kGroupedRows : metadata) >> 24;
            const uint32_t combine_m_idx = metadata & (grouped ? layout::kReturnRowMask : layout::kCountValueMask);
            uint32_t send_rows = 1;
#if DEEP_GEMM_PACKED_COMBINE
            if (grouped && jetty.has_peer(dst_rank_idx))
                send_rows = (metadata & layout::kCountValueMask) >> layout::kReturnRowBits;
            push.m_idx_in_block = urma::next_push_row<layout::kReturnBatch>(m_idx_in_block, send_rows ? send_rows : 1u);
            if (send_rows == 0)
                continue;
#else
            push.m_idx_in_block += kNumAICores;
#endif
            const auto src = src_block + m_idx_in_block * kConfig.hidden;
#if DEEP_GEMM_COMBINE_URMA
            if (jetty.has_peer(dst_rank_idx)) {
                if (jetty.num_written_wqes == 0) {
                    if (jetty_state->head - jetty_state->start_head + wqes_per_doorbell + 4 +
                            (kWorkspace.dispatch_urma_write ? 1u : 0u) >= jetty_state->sq_depth or
                        jetty_state->completions - jetty_state->completed + 1 >= jetty_state->cq_depth) {
                        submit_urma(true);
                        retire_urma();
                    }
                    jetty.begin_stage(jetty_state->head);
                }
                const uint64_t dst_offset = kWorkspace.combine_input.offset +
                    (active_bank_elems + static_cast<uint64_t>(combine_m_idx) * kConfig.hidden) * sizeof(bfloat16_t);
                jetty_state->head = jetty.write_at(jetty_state->head, dst_rank_idx, dst_offset, src,
                                                  send_rows * kConfig.hidden * sizeof(bfloat16_t));
                sent_rows += send_rows;
                if (jetty.num_written_wqes == min(wqes_per_doorbell, jetty_state->sq_depth - 4))
                    submit_urma(false);
                continue;
            }
#endif

            {
                TimerScope<kTimer> trace(timer, AIV_COMBINE_BLOCK);
                const uint32_t stage_idx = push.stage_idx;
                if (++ push.stage_idx == num_push_stages)
                    push.stage_idx = 0;
                // Load a BF16 output row
                asc_lock(PIPE_MTE2, stage_idx);
                copy_gm_to_ub(ub_push_token[stage_idx], src,
                              kConfig.hidden * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_DROP);
                asc_unlock(PIPE_MTE2, stage_idx);

                const auto dst = layout::SymBuffer::map(
                    kWorkspace.combine_input.get_ptr(buffer, active_bank_elems + static_cast<uint64_t>(combine_m_idx) * kConfig.hidden),
                    dst_rank_idx, ub_offsets.ptr());

                // Push the BF16 row to its source rank through the mapped UBMEM address
                asc_lock(PIPE_MTE3, stage_idx);
                copy_ub_to_gm(dst, ub_push_token[stage_idx].ptr(), 1, kConfig.hidden,
                              kConfig.hidden * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                asc_unlock(PIPE_MTE3, stage_idx);
            }  // MTE commands issued; do not wait for their completion.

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
                submit_urma(true);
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
        submit_urma(true);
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
        const bool dispatch_progressed = advance_dispatch_send();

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
        const bool pull_finished = phase0_released and metadata_ready and pull.pool_block_idx == num_routed_m_blocks;
        if (pull_finished and (epi.phase == sched::BlockPhase::kDone or (kLowLatency and epi.phase == sched::BlockPhase::kSharedLinear2)) and
            (kLowLatency or published_prefix == ~uint64_t{0}) and push.pool_block_idx == num_routed_m_blocks and
            dispatch_expert >= kConfig.num_experts) {
            close_sched_poll();
            return true;
        }

        // Advance pull and push independently of epilogue readiness
        // Prefix-ready experts can fill the first compute wave before metadata fully retires.
        if ((metadata_ready and pull.pool_block_idx < pull_limit) or
            (not kConfig.pod_union_phases and not kConfig.pod_union_fixed_m and not metadata_ready and kLowLatency and pull.pool_block_idx < num_first_wave_blocks))
            advance_dispatch_pull();
        // D1 的最后一笔 pull 提交后立刻冻结 C1，先排空再进入 D2。
        if (metadata_ready and push.pool_block_idx < push_limit and
            (not lag_enabled or lag_phase != layout::PodLagPhase::kD1 or pull.pool_block_idx < lag_split))
            advance_combine_push();
        // Return epilogue credits and submit sends before spending the remaining turn on reduction
        if (not kLowLatency and pull_finished and epi.m_idx_in_block == 0)
            advance_combine_reduce<kWorkspace, false, kRMSNorm>(buffer, output, num_tokens, active_bank, reduce, ub_reduce_inputs, rms_eps, timer, rms_weight, 2);
        if constexpr (kLowLatency) {
            const bool progressed = dispatch_progressed or (pull.pool_block_idx != prev_pull_blk) or (pull.m_idx_in_block != prev_pull_m) or
                (epi.num_completed_gemms != prev_epi_done) or (epi.m_idx_in_block != prev_epi_m) or
                (push.pool_block_idx != prev_push_blk) or (push.m_idx_in_block != prev_push_m);
            if (not progressed) {
                if (kSentinel and epi.phase == sched::BlockPhase::kSharedLinear2 and
                    asc_load_dev(num_issued_gemms_ptr) > epi.num_completed_gemms) {
                    close_sched_poll();
                    advance_epilogue(true);
                } else {
                    if constexpr (kTimer) {
                        if (not sched_polling) {
                            sched_poll = timer.begin(AIV1_SCHED_POLL);
                            sched_polling = true;
                        }
                    }
                    const bool waiting_v5_meta = not metadata_ready and (kConfig.pod_union_phases or kConfig.pod_union_fixed_m);
                    comm::backoff(waiting_v5_meta ? 256u : 64u);
                }
            } else
                close_sched_poll();
        }
        return false;
    }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
#if DEEP_GEMM_COMBINE_URMA
    submit_urma(true);
    wait<PIPE_MTE3, PIPE_S>(kCombineWqeDone);
    asc_store_dev(urma_rows + core_idx, sent_rows);
    // Drain issued shared Linear2 tasks before MTE3 drain so AIV0 leaves the quiet-phase gate immediately.
    while (epi.phase != sched::BlockPhase::kDone and
           asc_load_dev(num_issued_gemms_ptr) > epi.num_completed_gemms)
        advance_epilogue(true);
    if (epi.phase == sched::BlockPhase::kNone)
        advance_epilogue(true);
    // Drain this AIV1's own MTE3 stores (pulls, SwiGLU, local pushes, WQEs) before combine_reduce reuses UB.
    // Final URMA CQE retirement overlaps with combine_reduce via register-resident DrainState and completes before exit.
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
    auto urma_drain = urma::DrainState::capture(jetty_state);
    combine_reduce<kWorkspace, kLowLatency, kRMSNorm>(buffer, output, num_tokens, rank_idx, 2 * core_idx + 1, active_bank, prev_tokens, reduce, rms_weight, rms_eps, timer, [&]() __aicore__ {
        while (epi.phase != sched::BlockPhase::kDone and
               (epi.phase == sched::BlockPhase::kNone or asc_load_dev(num_issued_gemms_ptr) > epi.num_completed_gemms))
            advance_epilogue(true);
        return epi.phase == sched::BlockPhase::kDone and urma_drain.poll_ready();
    });
    asc_sync_data_barrier(DSB_DDR);
#else
    if constexpr (kSentinel) {
        // Drain issued shared Linear2 tasks before MTE3 drain so AIV0 leaves the quiet-phase gate immediately.
        while (epi.phase != sched::BlockPhase::kDone and
               asc_load_dev(num_issued_gemms_ptr) > epi.num_completed_gemms)
            advance_epilogue(true);
        if (epi.phase == sched::BlockPhase::kNone)
            advance_epilogue(true);
        // Drain this AIV1's own MTE3 stores (pulls, SwiGLU, combine pushes) before combine_reduce reuses UB.
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
    } else if constexpr (kLowLatency) {
        if constexpr (not kRMSNorm)
            notify<PIPE_MTE3, PIPE_MTE2, final_reduce_stages<kWorkspace, false, rmsnorm_type>()>(kReduceEmpty);
        asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);
        asc_sync_inter_wait(PIPE_MTE3, kCombinePushRetiredID);
        for (uint32_t step_idx = core_idx; step_idx < kConfig.num_ranks; step_idx += kNumAICores)
            copy_ub_to_gm(layout::SymBuffer::map(kWorkspace.combine_ready_prefix.template get_ptr<uint32_t>(buffer, rank_idx),
                                                 (rank_idx + step_idx) % kConfig.num_ranks, ub_offsets.ptr()),
                          ub_ready_sentinel.template ptr<uint32_t>(), 1, 8, kDataBlockBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    }
    combine_reduce<kWorkspace, kLowLatency, kRMSNorm>(buffer, output, num_tokens, rank_idx, 2 * core_idx + 1, active_bank, prev_tokens, reduce, rms_weight, rms_eps, timer, [&]() __aicore__ {
        if constexpr (kSentinel) {
            while (epi.phase != sched::BlockPhase::kDone and
                   (epi.phase == sched::BlockPhase::kNone or asc_load_dev(num_issued_gemms_ptr) > epi.num_completed_gemms))
                advance_epilogue(true);
        } else if (epi.phase != sched::BlockPhase::kDone) {
            advance_epilogue(true);
        }
        return epi.phase == sched::BlockPhase::kDone;
    });
    if constexpr (kSentinel)
        asc_sync_data_barrier(DSB_DDR);
#endif
}

#if DEEP_GEMM_COMBINE_URMA
// Dispatch-only microbenchmark. All trace times come from the scalar system counter.
// Stripe X across all lanes even for a single token. One warp packs each SF record.
template <const auto& W, uint32_t Threads>
__simt_callee__ __aicore__ inline void pack_rows(__gm__ uint8_t* buffer, __gm__ uint8_t* packet,
                   __gm__ uint32_t* routes, uint32_t count, uint64_t epoch, uint32_t tid) {
    constexpr auto& c = W.config;
    using Packet = layout::DispatchPacket<c.hidden>;
    constexpr uint32_t warp = comm::kNumThreadsPerWarp;
    constexpr uint32_t vec = sizeof(uint4);
    static_assert(Packet::sf % vec == 0);
    const uint32_t lane = tid % warp;
    constexpr uint32_t vectors = c.hidden / vec;
    for (uint32_t i = tid; i < count * vectors; i += Threads) {
        const uint32_t token = asc_ldcg(routes + i / vectors) / c.num_topk;
        const auto x = W.input.acts.data.template get_ptr<uint4>(buffer, uint64_t{token} * c.hidden);
        asc_stcg(reinterpret_cast<__gm__ uint4*>(packet) + i, asc_ldcg(x + i % vectors));
    }
    for (uint32_t row = tid / warp; row < count; row += Threads / warp) {
        const uint32_t route = asc_ldcg(routes + row);
        const uint32_t token = route / c.num_topk;
        const auto sf = W.input.acts.sf.template get_ptr<uint4>(buffer, uint64_t{token} * c.num_input_sf_pairs);
        const auto group = packet + count * c.hidden + row / Packet::rows * Packet::unit;
        const uint32_t slot = row % Packet::rows;
        if (lane < Packet::sf / vec)
            asc_stcg(reinterpret_cast<__gm__ uint4*>(group + slot * Packet::sf) + lane, asc_ldcg(sf + lane));
        if (lane == 0) {
            const uint64_t weight = asc_ldcg(W.input.topk_weights.template get_ptr<uint32_t>(buffer, route));
            asc_stcg(reinterpret_cast<__gm__ uint64_t*>(group + Packet::rows * Packet::sf) + slot,
                     (weight << 32) | route);
            if (slot == 0)
                asc_stcg(reinterpret_cast<__gm__ uint64_t*>(group + Packet::unit) - 1, epoch);
        }
    }
}

template <const auto& W>
__simt_vf__ __aicore__ __launch_bounds__(layout::kNumDispatchThreads)
void pack_dispatch(__gm__ uint8_t* buffer, __gm__ uint8_t* packet, __gm__ uint32_t* routes,
                   uint32_t count, uint64_t epoch) {
    pack_rows<W, layout::kNumDispatchThreads>(buffer, packet, routes, count, epoch, threadIdx.x);
    asc_threadfence();
}

struct PacketObservation {
    int64_t rows, core, first, tail, complete, last_miss, polls, begin;
};
static_assert(sizeof(PacketObservation) == layout::kPacketTraceFields * sizeof(int64_t));

template <const auto& W>
__simt_callee__ __aicore__ inline bool packet_ready(__gm__ uint8_t* buffer, uint32_t slot, uint32_t count,
                                                   uint64_t epoch, bool& arrived, uint32_t src = 0) {
    using Packet = layout::DispatchPacket<W.config.hidden>;
    constexpr uint32_t warp = comm::kNumThreadsPerWarp;
    const uint32_t lane = threadIdx.x % warp;
    const auto packet = W.dispatch_inbox.get_ptr(buffer, uint64_t{slot} * W.dispatch_packet_bytes);
    const uint32_t x_units = count * (W.config.hidden / Packet::unit);
    const uint32_t units = x_units + simt::ceil_div(count, Packet::rows);
    const auto tail = reinterpret_cast<__gm__ uint64_t*>(packet + units * Packet::unit) - 1;
    if constexpr (W.dispatch_storage.arrival == layout::kProbeSo) {
        if constexpr (W.dispatch_storage.plan == layout::kProbeLegacy) {
            const uint64_t t = asc_shfl(lane == 0 ? asc_ldcg(tail) : 0ull, 0);
            const bool ready = asc_shfl(uint32_t(lane == 0 and asc_ldcg(W.dispatch_ready.get_ptr(buffer, slot)) == epoch), 0) != 0;
            arrived = (t == epoch) or ready;
            return ready;
        } else {
            const uint64_t stamp = asc_shfl(lane == 0 ? asc_ldcg(tail) : 0ull, 0);
            arrived = (stamp >> 32) == epoch;
            if (!arrived)
                return false;
            const uint64_t committed = asc_shfl(
                lane == 0 ? asc_ldcg(W.probe_so_commit.get_ptr(buffer, src)) : 0ull, 0);
            return committed >= stamp;
        }
    }
    arrived = asc_shfl(uint32_t(lane == 0 and asc_ldcg(tail) == epoch), 0) != 0;
    if (!arrived)
        return false;
    uint32_t missing = 0;
    for (uint32_t u = lane; u + 1 < units; u += warp) {
        const auto word = asc_ldcg(reinterpret_cast<__gm__ uint64_t*>(packet + (u + 1) * Packet::unit) - 1);
        missing |= u < x_units ? word == layout::kCombineSentinelU64 : word != epoch;
    }
    return asc_reduce_add(missing) == 0;
}

// A pending warp visits every chunk, including later chunks when the first is late.
// Negative markers are resolved with the end of this VF on the next pass.
template <const auto& W, uint32_t Local, bool Trace>
__simt_vf__ __aicore__ __launch_bounds__(layout::kNumDispatchThreads)
void probe_dispatch(__gm__ uint8_t* buffer, uint32_t core, uint32_t rank, uint64_t epoch,
                    __ubuf__ uint32_t* counts, __ubuf__ PacketObservation* records,
                    __ubuf__ uint32_t* pending, int64_t prev_end, int64_t begin, bool finish,
                    __gm__ PacketObservation* out) {
    constexpr auto& c = W.config;
    using Packet = layout::DispatchPacket<c.hidden>;
    constexpr uint32_t warp = comm::kNumThreadsPerWarp;
    constexpr uint32_t experts = c.num_experts / c.num_ranks;
    const uint32_t lane = threadIdx.x % warp;
    for (uint32_t i = threadIdx.x / warp; i * kNumAICores + core < c.num_experts;
         i += layout::kNumDispatchThreads / warp) {
        const uint32_t task = i * kNumAICores + core;
        const uint32_t src = task % c.num_ranks, expert = task / c.num_ranks;
        const uint32_t idx = src * experts + expert;
        uint32_t n = prev_end ? counts[i] : 0;
        const bool fresh = !n;
        if (fresh) {
            const auto ptr = W.expert_recv_count.get_ptr(buffer, (epoch & 1) * layout::kNumMaxExperts +
                                                       c.get_expert_recv_idx(src, expert));
            n = asc_shfl(lane == 0 ? asc_ldcg(ptr) : 0u, 0);
            if (lane == 0) {
                counts[i] = n;
                if (n)
                    asc_stcg(ptr, 0u);
                else
                    asc_atomic_add(pending, 1u);
            }
        }
        if (!n or src / Local == rank / Local)
            continue;
        const uint32_t rows = n & layout::kCountValueMask;
        for (uint32_t chunk = 0; chunk * layout::kDispatchChunkRows < rows; ++chunk) {
            const uint32_t slot = idx * W.dispatch_chunks_per_expert + chunk;
            const uint32_t left = rows - chunk * layout::kDispatchChunkRows;
            const uint32_t count = left < layout::kDispatchChunkRows ? left : layout::kDispatchChunkRows;
            auto& r = records[i * W.dispatch_chunks_per_expert + chunk];
            const bool done = !fresh and r.complete != 0;
            if (lane == 0 and !fresh) {
                if constexpr (Trace) {
                    if (r.tail < 0) r.tail = prev_end;
                    if (r.complete < 0) r.complete = prev_end;
                    if (finish) {
                        const auto src_ptr = reinterpret_cast<__ubuf__ uint4*>(&r);
                        const auto dst_ptr = reinterpret_cast<__gm__ uint4*>(out + slot);
                        #pragma unroll
                        for (uint32_t j = 0; j < sizeof(r) / sizeof(uint4); ++j)
                            asc_stcg(dst_ptr + j, src_ptr[j]);
                    }
                }
            }
            if (done or finish)
                continue;
            bool arrived;
            const bool ready = packet_ready<W>(buffer, slot, count, epoch, arrived, src);
            if (lane == 0) {
                if constexpr (Trace) {
                    if (fresh) {
                        r.rows = count;
                        r.core = core;
                        r.first = begin;
                        r.tail = r.polls = r.last_miss = 0;
                    }
                    if (arrived and !r.tail) r.tail = -1;
                    if (!ready) r.last_miss = begin;
                    r.begin = begin;
                    ++r.polls;
                }
                r.complete = ready ? -1 : 0;
                if (!ready)
                    asc_atomic_add(pending, 1u);
            }
        }
    }
}

struct PacketIssue {
    int64_t start, issued, packed, doorbell;
    uint32_t slot, rows, bytes, batch;
};

// Keep scalar writes in UB. Scatter once while outstanding CQEs retire.
__simt_vf__ __aicore__ __launch_bounds__(layout::kNumDispatchThreads)
inline void export_issues(__ubuf__ PacketIssue* issues, uint32_t size, uint32_t core, __gm__ int64_t* out) {
    for (uint32_t i = threadIdx.x; i < size; i += layout::kNumDispatchThreads) {
        const auto& t = issues[i];
        const auto dst = out + t.slot * layout::kPacketTraceFields;
        dst[0] = t.rows;
        dst[1] = core;
        dst[2] = t.start;
        dst[3] = issues[t.batch].packed;
        dst[4] = issues[t.batch].doorbell;
        dst[5] = t.bytes;
        dst[6] = t.batch;
        dst[7] = t.issued;
    }
}

template <const auto& W, uint32_t Local, bool Trace, uint32_t DbBytes>
__aicore__ inline void dispatch_probe(__gm__ uint8_t* buffer, uint32_t rank, uint32_t core, uint32_t tokens,
                                      layout::SymBuffer sym, __gm__ void* channels, __gm__ int64_t* timer) {
    constexpr auto& c = W.config;
    using Packet = layout::DispatchPacket<c.hidden>;
    constexpr uint32_t experts = c.num_experts / c.num_ranks;
    constexpr uint32_t tasks = ceil_div(c.num_experts, kNumAICores);
    constexpr auto threads = layout::kNumDispatchThreads;
    static_assert(Packet::stride <= W.dispatch_packet_bytes and W.dispatch_packet_bytes % Packet::unit == 0);
    static_assert(W.dispatch_send.offset % Packet::unit == 0 and W.dispatch_inbox.offset % Packet::unit == 0);
    const auto epoch = asc_load_dev(&W.retired.get_ptr(buffer)->epoch) + 1ull;
    const auto stamps = reinterpret_cast<__gm__ PacketObservation*>(timer);
    if (asc_get_sub_block_id() == 0) {
        alignas(32) __ubuf__ int64_t offsets[c.num_ranks];
        copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(offsets), reinterpret_cast<__gm__ uint8_t*>(sym.offsets),
                      1, sizeof(offsets), sizeof(offsets));
        notify<PIPE_MTE2, PIPE_V>(kOffsetsFull);
        wait<PIPE_MTE2, PIPE_V>(kOffsetsFull);
        asc_vf_call<comm::build_metadata<W, true, false, true>>(dim3(threads, 1, 1), buffer, tokens, rank,
                                                               core, offsets, nullptr, nullptr, int64_t{0});
        alignas(32) __ubuf__ uint32_t counts[tasks];
        alignas(32) __ubuf__ uint32_t pending[1];
        alignas(32) __ubuf__ int64_t records[tasks * W.dispatch_chunks_per_expert * layout::kPacketTraceFields];
        static_assert(sizeof(records) + sizeof(offsets) + sizeof(counts) + c.num_experts * sizeof(uint32_t) < UBSizeBytes);
        int64_t end = 0;
        const auto poll = [&](bool finish) __aicore__ {
            pending[0] = 0;
            asc_sync_data_barrier(DSB_UB);
            const int64_t begin = Trace ? asc_get_system_cycle() : 0;
            asc_vf_call<probe_dispatch<W, Local, Trace>>(dim3(threads, 1, 1), buffer, core, rank, epoch, counts,
                                                        reinterpret_cast<__ubuf__ PacketObservation*>(records), pending, end, begin, finish, stamps);
            notify<PIPE_V, PIPE_S>(kMetadataDone);
            wait<PIPE_V, PIPE_S>(kMetadataDone);
            end = Trace ? asc_get_system_cycle() : 1;
            return pending[0] == 0;
        };
        comm::wait_until([&]() __aicore__ { return poll(false); },
                         [&]() __aicore__ { comm::print_local_timeout(rank); });
        if constexpr (Trace)
            poll(true);
        return;
    }

    using State = urma::State<c.num_ranks>;
    alignas(64) __ubuf__ uint8_t raw_state[aligned(sizeof(State), kDataBlockBytes)];
    auto& state = *reinterpret_cast<__ubuf__ State*>(raw_state);
    alignas(64) __ubuf__ uint64_t wqes[(kCombineWqeRows + 1) * urma::kNumWQEBBBytes / sizeof(uint64_t)];
    const auto cache = W.urma_jetty_cache.get_ptr(buffer, uint64_t{core} * layout::kJettyCacheBytesPerCore);
    urma::Jetty<c.num_ranks, 1, kCombineWqeRows + 1, kCombineWqeDone> jetty(&state, wqes, channels, rank, core, cache);
    constexpr uint32_t half = c.num_ranks / 2;
    constexpr uint32_t remote = c.num_ranks - Local;
    constexpr uint32_t max_packets = ceil_div(remote * experts, kNumAICores) * W.dispatch_chunks_per_expert;
    alignas(32) __ubuf__ uint8_t storage[Trace ? sizeof(PacketIssue) * max_packets : 1];
    auto issues = reinterpret_cast<__ubuf__ PacketIssue*>(storage);
    static_assert(sizeof(storage) + sizeof(raw_state) + sizeof(wqes) <= UBSizeBytes);
    uint32_t issued = 0, batch = 0, batch_bytes = 0;
    const auto submit = [&]() __aicore__ {
        if (!jetty.num_written_wqes)
            return;
        // The SQ prefix copied by flush_stage and the doorbell must end at the same head.
        const uint32_t final_head = jetty.stage_head + jetty.num_written_wqes;
        // Both producers must finish before ringing. Do not serialize the individual VFs.
        notify<PIPE_V, PIPE_S>(kMetadataDone);
        jetty.checkpoint_last_write(W.dispatch_storage.arrival == layout::kProbeSo);
        jetty.flush_stage();
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_V, PIPE_S>(kMetadataDone);
        if constexpr (Trace)
            issues[batch].packed = asc_get_system_cycle();
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
        state.head = final_head;
        jetty.commit();
        if constexpr (Trace) {
            issues[batch].doorbell = asc_get_system_cycle();
            batch = issued;
        }
        batch_bytes = 0;
    };
    for (uint32_t task = core; task < remote * experts; task += kNumAICores) {
        const uint32_t expert = task / remote, step = task % remote;
        // Cross-half first. Rotate hosts and lanes, skipping only this host.
        const uint32_t peer = step < half
            ? (rank / half ^ 1u) * half + (rank + step) % half
            : rank / half * half + (rank / Local * Local + Local + step - half) % half;
        const uint32_t idx = peer * experts + expert;
        const auto published = W.dispatch_source_epoch.get_ptr(buffer, idx);
        if (asc_load_dev(published) != epoch) {
            if constexpr (DbBytes != 1)
                submit();
            comm::wait_until([&]() __aicore__ { return asc_load_dev(published) == epoch; },
                             [&]() __aicore__ { comm::print_local_timeout(rank); });
        }
        asc_sync_data_barrier(DSB_DDR);
        const uint32_t total = asc_load_dev(W.dispatch_source_rows.get_ptr(buffer, idx));
        for (uint32_t row = 0; row < total; row += layout::kDispatchChunkRows) {
            const uint32_t count = min(total - row, layout::kDispatchChunkRows);
            const uint32_t chunk = row / layout::kDispatchChunkRows;
            const uint32_t slot = idx * W.dispatch_chunks_per_expert + chunk;
            const uint32_t dst = (rank * experts + expert) * W.dispatch_chunks_per_expert + chunk;
            const uint32_t bytes = count * c.hidden + ceil_div(count, Packet::rows) * Packet::unit;
            const auto packet = W.dispatch_send.get_ptr(buffer, slot * W.dispatch_packet_bytes);
            const auto routes = W.expert_token_topk_idx.get_ptr(buffer, uint64_t{idx} * c.num_src_slots_per_expert + row);
            const int64_t start = Trace ? asc_get_system_cycle() : 0;
            asc_vf_call<pack_dispatch<W>>(dim3(threads, 1, 1), buffer, packet, routes, count, epoch);
            const int64_t issue = Trace ? asc_get_system_cycle() : 0;
            if (!jetty.num_written_wqes)
                jetty.begin_stage(state.head);
            // TileXR dispatch uses flag 0 for the body and one fenced completion at the tail.
            uint32_t next_head = jetty.write_at(jetty.stage_head + jetty.num_written_wqes, peer,
                W.dispatch_inbox.offset + dst * W.dispatch_packet_bytes, packet, bytes, urma::WriteOrder::Normal);
            if constexpr (W.dispatch_storage.arrival == layout::kProbeSo) {
                next_head = jetty.write_at(jetty.stage_head + jetty.num_written_wqes, peer,
                    W.dispatch_ready.offset + uint64_t{dst} * kL2SectorBytes,
                    packet + bytes - sizeof(uint64_t), sizeof(uint64_t), urma::WriteOrder::Normal);
                jetty.mark_last_write_strong();
            }
            batch_bytes += bytes;
            if constexpr (Trace) {
                auto& t = issues[issued++];
                t.slot = slot;
                t.start = start;
                t.issued = issue;
                t.bytes = bytes;
                t.rows = count;
                t.batch = batch;
            }
            // Leave the same SQ reserve as the shared Dispatch/Combine path.
            constexpr uint32_t sq_reserve = 6;
            constexpr uint32_t wqes_per_pkt = W.dispatch_storage.arrival == layout::kProbeSo ? 2u : 1u;
            const bool credit = next_head - state.start_head + sq_reserve + wqes_per_pkt >= state.sq_depth or
                                state.completions - state.completed + 1 >= state.cq_depth;
            if (DbBytes == 1 or (DbBytes and (expert == 0 or batch_bytes >= DbBytes)) or
                jetty.num_written_wqes + wqes_per_pkt > kCombineWqeRows or credit)
                submit();
            if (credit) {
                comm::wait_until([&]() __aicore__ { return jetty.poll() == state.completions; },
                                 [&]() __aicore__ { comm::print_local_timeout(rank); });
                state.start_head = state.head;
            }
        }
        if constexpr (DbBytes == 0)
            if (step + kNumAICores >= remote)
                submit();
    }
    submit();
    if constexpr (Trace) {
        asc_sync_data_barrier(DSB_UB);
        asc_vf_call<export_issues>(dim3(threads, 1, 1), issues, issued, core,
                                   timer + W.dispatch_packet_count * layout::kPacketTraceFields);
        notify<PIPE_V, PIPE_S>(kMetadataDone);
    }
    wait<PIPE_MTE3, PIPE_S>(kCombineWqeDone);
    auto drain = urma::DrainState::capture(&state);
    comm::wait_until([&]() __aicore__ { return drain.poll_ready(); },
                     [&]() __aicore__ { comm::print_local_timeout(rank); });
    if constexpr (Trace)
        wait<PIPE_V, PIPE_S>(kMetadataDone);
}

namespace packet_probe {
constexpr uint32_t kThreads = layout::kNumDispatchThreads;
constexpr uint32_t kWarp = comm::kNumThreadsPerWarp;
constexpr uint32_t kBatch = kThreads / kWarp;
constexpr uint32_t kFields = layout::kPacketTraceFields;
constexpr uint32_t kWords = urma::kNumWQEBBBytes / sizeof(uint64_t);
constexpr uint32_t kStages = 2, kReserve = 6;
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kStageDone{kCombineWqeDone.base + 1 - kStages};

template <const auto& W>
__simt_callee__ __aicore__ inline uint32_t peer_for(uint32_t rank, uint32_t step) {
    constexpr uint32_t half = W.config.num_ranks / 2, local = W.dispatch_storage.probe_local_ranks;
    if (step < half)
        return (rank / half ^ 1u) * half + (rank + step) % half;
    return rank / half * half + ((rank / local + 1 + (step - half) / local) % (half / local)) * local +
           (rank + step) % local;
}

struct Job {
    uint32_t peer, slot, destination, row, count, bytes;
    uint32_t wqe_pos, emit_so;
};

struct Batch {
    Job jobs[kBatch];
    uint32_t count, more, wqe_count;
};

// Each lane selects a different (expert, peer). Compact ready work by WQE
// count and byte prefix in UB. Unpublished slots are retried on the next pass.
template <const auto& W, bool Trace, uint32_t DbBytes>
__simt_vf__ __aicore__ __launch_bounds__(kThreads)
void pack_batch(__gm__ uint8_t* buffer, __ubuf__ Batch* work, __ubuf__ uint32_t* next,
                bool fresh, uint32_t phase, uint32_t expected, uint32_t rank, uint64_t epoch,
                __ubuf__ urma::State<W.config.num_ranks>* state, __ubuf__ uint64_t* wqes,
                uint32_t head, uint32_t core, uint32_t batch, uint32_t capacity, __gm__ int64_t* tx) {
    constexpr auto& c = W.config;
    constexpr auto& opt = W.dispatch_storage;
    constexpr uint32_t experts = c.num_experts / c.num_ranks;
    constexpr uint32_t remote = c.num_ranks - opt.probe_local_ranks;
    constexpr uint32_t peers = (remote + opt.senders - 1) / opt.senders;
    constexpr uint32_t chunks = W.dispatch_chunks_per_expert;
    constexpr uint32_t wave = (kNumAICores + c.get_num_linear1_n_blocks() - 1) / c.get_num_linear1_n_blocks();
    using Packet = layout::DispatchPacket<c.hidden>;
    const uint32_t i = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    auto jobs = work->jobs;
    if (i == 0) {
        uint32_t used = 0, bytes = 0, pending = 0;
        constexpr uint32_t tasks = opt.plan == layout::kProbeExpert ? peers : experts * peers;
        for (uint32_t b = 0; b < tasks; b += kWarp) {
            const uint32_t task = b + lane;
            const uint32_t e = opt.plan == layout::kProbeExpert ? phase : task / peers;
            const uint32_t step = core + task % peers * opt.senders;
            const uint32_t cursor = task;
            const uint32_t chunk = (!fresh && task < tasks) ? next[cursor] : 0;
            const uint32_t row = chunk ? opt.first_rows + (chunk - 1) * layout::kDispatchChunkRows : 0;
            bool active = task < tasks and step < remote and chunk < chunks;
            if constexpr (opt.plan == layout::kProbeGroup)
                active &= uint32_t(step >= c.num_ranks / 2) == phase;
            if constexpr (opt.plan == layout::kProbeBlock) {
                const uint32_t m = (step + opt.probe_local_ranks) * expected / c.num_ranks + row;
                const uint32_t block = e * simt::ceil_div(expected, BLOCK_M) + m / BLOCK_M;
                active &= (block == 0 ? 0u : (block < wave ? 1u : 2u)) == phase;
            }
            const uint32_t peer = peer_for<W>(rank, step);
            const uint32_t idx = peer * experts + e;
            const uint32_t slot = idx * chunks + chunk;
            const uint32_t limit = chunk ? layout::kDispatchChunkRows : opt.first_rows;
            uint32_t count = 0;
            bool last = false;
            if (active) {
                if (asc_ldcg(W.dispatch_source_epoch.get_ptr(buffer, idx)) == epoch) {
                    const uint32_t left = asc_ldcg(W.dispatch_source_rows.get_ptr(buffer, idx)) - row;
                    count = left < limit ? left : limit;
                    last = left <= limit;
                } else if (asc_ldcg(W.dispatch_ready.get_ptr(buffer, slot)) == epoch) {
                    count = limit;
                }
            }
            const uint32_t len = count * c.hidden + simt::ceil_div(count, Packet::rows) * Packet::unit;
            uint32_t n = count != 0, sum = len;
            #pragma unroll
            for (uint32_t delta = 1; delta < kWarp; delta *= 2) {
                const auto dn = asc_shfl_up(n, delta), ds = asc_shfl_up(sum, delta);
                if (lane >= delta) {
                    n += dn;
                    sum += ds;
                }
            }
            const bool take = count && used + n <= capacity && (!DbBytes || bytes + sum - len < DbBytes);
            if (take) {
                auto& job = jobs[used + n - 1];
                job.peer = peer;
                job.slot = slot;
                job.destination = (rank * experts + e) * chunks + chunk;
                job.row = row;
                job.count = count;
                job.bytes = len;
            }
            const uint32_t after = last && (!count || take) ? chunks : chunk + uint32_t(take);
            if (task < tasks)
                next[cursor] = after;
            pending += asc_reduce_add(uint32_t(active && after < chunks));
            used += asc_reduce_add(uint32_t(take));
            bytes += asc_reduce_add(take ? len : 0u);
        }
        if (!lane) {
            work->count = used;
            work->more = pending;
        }
    }
    asc_syncthreads();
    const uint32_t size = work->count;
    if constexpr (opt.arrival == layout::kProbeSo) {
        if (i == 0) {
            bool emit_so = false;
            if (lane < size) {
                const uint32_t p = jobs[lane].peer;
                emit_so = true;
                for (uint32_t k = lane + 1; k < size; ++k)
                    if (jobs[k].peer == p)
                        emit_so = false;
            }
            uint32_t wqes_for_lane = lane < size ? 1u + uint32_t(emit_so) : 0u;
            uint32_t prefix = wqes_for_lane;
            #pragma unroll
            for (uint32_t delta = 1; delta < kWarp; delta *= 2) {
                const uint32_t dp = asc_shfl_up(prefix, delta);
                if (lane >= delta)
                    prefix += dp;
            }
            if (lane < size) {
                jobs[lane].wqe_pos = prefix - wqes_for_lane;
                jobs[lane].emit_so = uint32_t(emit_so);
            }
            if (!lane)
                work->wqe_count = asc_shfl(prefix, kWarp - 1);
        }
        asc_syncthreads();
    }
    const uint32_t total_wqes = opt.arrival == layout::kProbeSo ? work->wqe_count : size;
    if (i < size) {
        const auto& j = jobs[i];
        const auto& peer = state->peers[j.peer];
        const auto packet = W.dispatch_send.get_ptr(buffer, uint64_t{j.slot} * W.dispatch_packet_bytes);
        const auto routes = W.expert_token_topk_idx.get_ptr(buffer,
            uint64_t{j.slot / chunks} * W.config.num_src_slots_per_expert + j.row);
        const uint32_t depth = state->sq_depth;
        const uint32_t wqe_idx = opt.arrival == layout::kProbeSo ? j.wqe_pos : i;
        const uint32_t h = head + wqe_idx;
        const uint64_t flag = (opt.arrival == layout::kProbeDataAsFlag and i + 1 == size) ? urma::kFencedCompletion : 0ULL;
        auto w = wqes + wqe_idx * kWords;
        if (lane == 0)
            w[0] = urma::kWriteHeader | (flag << 16) | (uint64_t{(h & depth) == 0} << 31) | (h & (depth - 1));
        if (lane == 1) w[1] = peer.tp_token;
        if (lane == 2 or lane == 3) w[lane] = peer.eid[lane - 2];
        if (lane == 4) w[4] = peer.token_value;
        if (lane == 5) w[5] = peer.base + W.dispatch_inbox.offset + uint64_t{j.destination} * W.dispatch_packet_bytes;
        if (lane == 6) w[6] = j.bytes;
        if (lane == 7) w[7] = reinterpret_cast<uint64_t>(packet);
        if constexpr (opt.arrival == layout::kProbeSo) {
            if (j.emit_so) {
                const uint32_t so_idx = wqe_idx + 1;
                const uint32_t sh = head + so_idx;
                const uint64_t so_flag = so_idx + 1 == total_wqes ? urma::kStrongFencedCompletion : urma::kStrongFenced;
                auto sw = wqes + so_idx * kWords;
                if (lane == 0)
                    sw[0] = urma::kWriteHeader | (so_flag << 16) | (uint64_t{(sh & depth) == 0} << 31) | (sh & (depth - 1));
                if (lane == 1) sw[1] = peer.tp_token;
                if (lane == 2 or lane == 3) sw[lane] = peer.eid[lane - 2];
                if (lane == 4) sw[4] = peer.token_value;
                if (lane == 5) sw[5] = peer.base + W.probe_so_commit.offset + uint64_t{rank} * kL2SectorBytes;
                if (lane == 6) sw[6] = sizeof(uint64_t);
                if (lane == 7) sw[7] = reinterpret_cast<uint64_t>(packet + j.bytes - sizeof(uint64_t));
            }
        }
        if constexpr (Trace) {
            if (!lane) {
                auto t = tx + j.slot * kFields;
                t[0] = j.count;
                t[1] = core;
                t[2] = jobs[0].slot;  // join to the batch timestamps on the host
                t[5] = j.bytes;
                t[6] = batch;
            }
        }
        const uint64_t stamp = opt.arrival == layout::kProbeSo
            ? ((epoch << 32) | static_cast<uint64_t>(batch + 1)) : epoch;
        pack_rows<W, kWarp>(buffer, packet, routes, j.count, stamp, lane);
    }
    asc_threadfence();
}

template <const auto& W, bool Trace, uint32_t DbBytes>
__aicore__ inline void send(__gm__ uint8_t* buffer, uint32_t rank, uint32_t core, uint32_t tokens,
                            uint64_t epoch, __gm__ void* channels, __gm__ int64_t* timer) {
    constexpr auto& c = W.config;
    constexpr auto& opt = W.dispatch_storage;
    constexpr uint32_t experts = c.num_experts / c.num_ranks;
    constexpr uint32_t chunks = W.dispatch_chunks_per_expert;
    constexpr uint32_t peers = ceil_div(c.num_ranks - opt.probe_local_ranks, opt.senders);
    using Packet = layout::DispatchPacket<c.hidden>;
    using State = urma::State<c.num_ranks>;
    alignas(64) __ubuf__ uint8_t raw[aligned(sizeof(State), kDataBlockBytes)];
    auto& state = *reinterpret_cast<__ubuf__ State*>(raw);
    constexpr uint32_t kStageWqes = (opt.arrival == layout::kProbeSo ? 2 * kBatch : kBatch) + 1;
    alignas(64) __ubuf__ uint64_t descriptors[kStages * kStageWqes * kWords];
    alignas(32) __ubuf__ Batch work[1];
    alignas(32) __ubuf__ uint32_t next[(opt.plan == layout::kProbeExpert ? 1 : experts) * peers];
    const auto cache = W.urma_jetty_cache.get_ptr(buffer, uint64_t{core} * layout::kJettyCacheBytesPerCore);
    urma::Jetty<c.num_ranks, kStages, kStageWqes, kStageDone> jetty(&state, descriptors, channels, rank, core, cache);
    asc_sync_data_barrier(DSB_UB);  // publish scalar-initialized peer templates to SIMT
    const int64_t initialized = Trace ? asc_get_system_cycle() : 0;
    uint32_t batch = 0;
    bool pending = false;
    uint32_t key = 0;
    int64_t start = 0, issue = 0, packed = 0, sq_issue = 0;
    const auto ring = [&]() __aicore__ {
        if (!pending)
            return;
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
        const int64_t sq_done = Trace ? asc_get_system_cycle() : 0;
        jetty.commit();
        if constexpr (Trace) {
            const int64_t db = asc_get_system_cycle();
            auto t = timer + (3 * W.dispatch_packet_count + key) * kFields;
            asc_store_dev(t, start);
            asc_store_dev(t + 1, issue);
            asc_store_dev(t + 2, packed);
            asc_store_dev(t + 3, db);
            asc_store_dev(t + 4, sq_issue);
            asc_store_dev(t + 5, sq_done);
            asc_store_dev(t + 6, initialized);
        }
        pending = false;
    };

    constexpr uint32_t phases = opt.plan == layout::kProbeExpert ? experts : (opt.plan == layout::kProbeGroup ? 2 : 3);
    const uint32_t expected = ceil_div(tokens * c.num_topk, experts);
    bool fresh = true;
    for (uint32_t phase = 0; phase < phases; ++phase) {
        if constexpr (opt.plan == layout::kProbeExpert)
            fresh = true;
        comm::wait_until([&]() __aicore__ {
            const uint32_t head = state.head;
            const uint32_t avail = state.sq_depth - (head - state.start_head) - kReserve;
            const uint32_t capacity = min(kBatch, opt.arrival == layout::kProbeSo ? avail / 2u : avail);
            jetty.begin_stage(head);
            const int64_t begin = Trace ? asc_get_system_cycle() : 0;
            asc_vf_call<pack_batch<W, Trace, DbBytes>>(dim3(kThreads, 1, 1), buffer, work, next,
                fresh, phase, expected, rank, epoch, &state, descriptors + jetty.stage_idx * kStageWqes * kWords,
                head, core, batch, capacity, Trace ? timer + W.dispatch_packet_count * kFields : nullptr);
            const int64_t issued = Trace ? asc_get_system_cycle() : 0;
            notify<PIPE_V, PIPE_S>(kMetadataDone);
            ring();  // retire the previous MTE3 while this batch packs
            wait<PIPE_V, PIPE_S>(kMetadataDone);
            fresh = false;
            const uint32_t size = work->count;
            const uint32_t wqe_count = opt.arrival == layout::kProbeSo ? work->wqe_count : size;
            jetty.num_written_wqes = wqe_count;
            if constexpr (Trace) {
                start = begin;
                issue = issued;
                packed = asc_get_system_cycle();
            }
            jetty.flush_stage();
            if (!size)
                return !work->more;
            notify<PIPE_MTE3, PIPE_S>(kCommDone);
            if constexpr (Trace) {
                key = work->jobs[0].slot;
                sq_issue = asc_get_system_cycle();
            }
            state.head = head + wqe_count;
            ++state.completions;
            pending = true;
            ++batch;
            constexpr uint32_t min_headroom = kReserve + (opt.arrival == layout::kProbeSo ? 2u : 0u);
            if (state.head - state.start_head + min_headroom >= state.sq_depth or
                state.completions - state.completed + 1 >= state.cq_depth) {
                ring();
                comm::wait_until([&]() __aicore__ { return jetty.poll() == state.completions; },
                                 [&]() __aicore__ { comm::print_local_timeout(rank); });
                state.start_head = state.head;
            }
            return !work->more;
        }, [&]() __aicore__ { comm::print_local_timeout(rank); });
        ring();
    }
    wait<PIPE_MTE3, PIPE_S, kStages>(kStageDone);
    auto drain = urma::DrainState::capture(&state);
    comm::wait_until([&]() __aicore__ { return drain.poll_ready(); },
                     [&]() __aicore__ { comm::print_local_timeout(rank); });
}

struct Cursor {
    uint32_t chunk, slot, rows, dst, src, row, ready;
    uint32_t offset, total, base, fracs;
    int64_t first, tail, miss, polls;
};

template <const auto& W, bool Trace, uint32_t Receivers>
__simt_vf__ __aicore__ __launch_bounds__(kThreads)
void scan(__gm__ uint8_t* buffer, uint32_t rank, uint32_t rx, uint64_t epoch,
          uint32_t phase, __ubuf__ Cursor* cursors, __ubuf__ uint32_t* counters,
          int64_t begin, int64_t scan_end, int64_t copy_end, __gm__ int64_t* copies, bool fresh, bool finish) {
    constexpr auto& c = W.config;
    constexpr auto& opt = W.dispatch_storage;
    constexpr uint32_t experts = c.num_experts / c.num_ranks;
    constexpr uint32_t stripes = (c.num_ranks + Receivers - 1) / Receivers;
    constexpr uint32_t wave = (kNumAICores + c.get_num_linear1_n_blocks() - 1) / c.get_num_linear1_n_blocks();
    using Packet = layout::DispatchPacket<c.hidden>;
    const uint32_t lane = threadIdx.x % kWarp;
    for (uint32_t task = threadIdx.x / kWarp; task < stripes * experts; task += kBatch) {
        const uint32_t e = task / stripes, pos = task % stripes * Receivers + rx;
        auto& r = cursors[task];
        if (fresh and !lane) {
            r.chunk = r.ready = r.total = 0;
            if constexpr (Trace)
                r.tail = r.polls = r.miss = 0;
        }
        if (pos >= c.num_ranks)
            continue;
        if constexpr (Trace) {
            if (lane == 0 and r.ready)
                asc_stcg(copies + r.slot * kFields + 3, copy_end);
            if (lane == 0 and r.tail < 0)
                r.tail = scan_end;
        }
        if (lane == 0)
            r.ready = 0;
        if (finish or (opt.plan == layout::kProbeExpert and e != phase) or
            (opt.plan == layout::kProbeGroup and uint32_t(pos >= c.num_ranks / 2 + opt.probe_local_ranks) != phase))
            continue;
        // Load each prefix once. Lanes of this warp reduce the preceding
        // expert block counts in parallel and retain the result in UB.
        if (!asc_shfl(lane ? 0u : r.total, 0)) {
            uint32_t missing = 0, prior = 0, fracs = 0;
            if (lane == e or (opt.plan == layout::kProbeBlock and lane < e)) {
                missing = asc_ldcg(W.probe_prefix_epoch.get_ptr(buffer, lane)) != epoch;
                if (!missing and opt.plan == layout::kProbeBlock) {
                    const uint32_t n = asc_ldcg(W.expert_src_m_end.get_ptr(buffer,
                        lane * c.src_m_end_gm_stride + c.num_ranks - 1));
                    if (lane < e) prior = simt::ceil_div(n, BLOCK_M);
                    else fracs = simt::ceil_div(n, FRAC_MN);
                }
            }
            if (asc_reduce_add(missing)) {
                if (!lane) asc_atomic_add(counters, 1u);
                continue;
            }
            const uint32_t base = asc_reduce_add(prior);
            const uint32_t extent = asc_shfl(fracs, e);
            if (!lane) {
                const auto ends = W.expert_src_m_end.get_ptr(buffer, e * c.src_m_end_gm_stride);
                r.offset = pos ? asc_ldcg(ends + pos - 1) : 0;
                r.total = layout::kCountArrivalBit | (asc_ldcg(ends + pos) - r.offset);
                r.base = base;
                r.fracs = extent;
            }
        }
        const uint32_t total = asc_shfl(lane ? 0u : r.total, 0) & layout::kCountValueMask;
        const uint32_t offset = asc_shfl(lane ? 0u : r.offset, 0);
        const uint32_t chunk = asc_shfl(lane ? 0u : r.chunk, 0);
        const uint32_t row = chunk ? opt.first_rows + (chunk - 1) * layout::kDispatchChunkRows : 0;
        if (row >= total)
            continue;
        if constexpr (opt.plan == layout::kProbeBlock) {
            const uint32_t base = asc_shfl(lane ? 0u : r.base, 0);
            const uint32_t fracs = asc_shfl(lane ? 0u : r.fracs, 0);
            const uint32_t blocks = simt::ceil_div(fracs, BLOCK_M / FRAC_MN);
            const uint32_t small = fracs / blocks, larger = fracs % blocks;
            const uint32_t f = (offset + row) / FRAC_MN;
            const uint32_t split = (small + 1) * larger;
            const uint32_t block = base + (f < split ? f / (small + 1) : larger + (f - split) / small);
            if ((block == 0 ? 0u : (block < wave ? 1u : 2u)) != phase)
                continue;
        }
        const uint32_t src = comm::probe_source<W>(rank, pos);
        const uint32_t slot = (src * experts + e) * W.dispatch_chunks_per_expert + chunk;
        const uint32_t limit = chunk ? layout::kDispatchChunkRows : opt.first_rows;
        const uint32_t count = total - row < limit ? total - row : limit;
        const bool local = src / opt.probe_local_ranks == rank / opt.probe_local_ranks;
        bool arrived = local;
        const bool ready = local or packet_ready<W>(buffer, slot, count, epoch, arrived, src);
        if (!lane) {
            if constexpr (Trace) {
                if (!r.polls) r.first = begin;
                ++r.polls;
                if (arrived and !r.tail) r.tail = -1;
                if (!ready) r.miss = begin;
            }
            if (ready) {
                r.slot = slot;
                r.rows = count;
                r.dst = e * c.num_ranks * opt.capacity + offset + row;
                r.src = src;
                r.row = row;
                r.ready = 1;
                asc_atomic_add(counters + 1, 1u);
            }
            if (!ready or row + count < total)
                asc_atomic_add(counters, 1u);
        }
    }
}

// Copy immediately on a successful scan. Disjoint prefix ranges allow any
// arrival order, including local pulls and packets spanning two M-blocks.
template <const auto& W, bool Trace, uint32_t Receivers>
__simt_vf__ __aicore__ __launch_bounds__(kThreads)
void move_rows(__gm__ uint8_t* buffer, uint32_t rank, uint32_t core, __ubuf__ int64_t* offsets,
               __ubuf__ Cursor* cursors, __gm__ int64_t* timer, int64_t begin, int64_t end,
               int64_t copy_begin, uint32_t round) {
    constexpr auto& c = W.config;
    constexpr uint32_t experts = c.num_experts / c.num_ranks;
    constexpr uint32_t stripes = (c.num_ranks + Receivers - 1) / Receivers;
    using Packet = layout::DispatchPacket<c.hidden>;
    const uint32_t lane = threadIdx.x % kWarp;
    for (uint32_t task = threadIdx.x / kWarp; task < stripes * experts; task += kBatch) {
        auto& r = cursors[task];
        if (!r.ready)
            continue;
        const bool local = r.src / W.dispatch_storage.probe_local_ranks == rank / W.dispatch_storage.probe_local_ranks;
        const auto remote = local ? layout::SymBuffer::map(buffer, r.src, offsets) : buffer;
        const auto packet = W.dispatch_inbox.get_ptr(buffer, uint64_t{r.slot} * W.dispatch_packet_bytes);
        const auto routes = W.expert_token_topk_idx.get_ptr(remote,
            uint64_t{rank * experts + task / stripes} * c.num_src_slots_per_expert + r.row);
        for (uint32_t i = 0; i < r.rows; ++i) {
            const uint64_t dst = r.dst + i;
            const auto group = packet + r.rows * c.hidden + i / Packet::rows * Packet::unit;
            const uint32_t index = i % Packet::rows;
            uint64_t meta;
            if (local) {
                const uint32_t route = asc_ldcg(routes + i);
                const uint64_t weight = asc_ldcg(W.input.topk_weights.template get_ptr<uint32_t>(remote, route));
                meta = (weight << 32) | route;
            } else {
                meta = asc_ldcg(reinterpret_cast<__gm__ uint64_t*>(group + Packet::rows * Packet::sf) + index);
            }
            const uint64_t token = uint32_t(meta) / c.num_topk;
            const auto x = local ? W.input.acts.data.template get_ptr<uint4>(remote, token * c.hidden) :
                reinterpret_cast<__gm__ uint4*>(packet + i * c.hidden);
            const auto sf = local ? W.input.acts.sf.template get_ptr<uint4>(remote, token * c.num_input_sf_pairs) :
                reinterpret_cast<__gm__ uint4*>(group + index * Packet::sf);
            const auto out = W.probe_x.template get_ptr<uint4>(buffer, dst * c.hidden);
            for (uint32_t j = lane; j < c.hidden / sizeof(uint4); j += kWarp)
                asc_stcg(out + j, asc_ldcg(x + j));
            if (lane < Packet::sf / sizeof(uint4))
                asc_stcg(W.probe_sf.template get_ptr<uint4>(buffer, dst * Packet::sf) + lane, asc_ldcg(sf + lane));
            if (!lane)
                asc_stcg(W.probe_meta.get_ptr(buffer, dst), meta);
        }
        if (!lane) {
            if constexpr (Trace) {
                auto t = timer + r.slot * kFields;
                t[0] = r.rows;
                t[1] = core;
                t[2] = r.first;
                t[3] = r.tail < 0 ? end : r.tail;
                t[4] = end;
                t[5] = r.miss;
                t[6] = r.polls;
                t[7] = begin;
                auto copy = t + 2 * W.dispatch_packet_count * kFields;
                copy[0] = r.rows;
                copy[1] = r.dst;
                copy[2] = copy_begin;
                copy[4] = round;
                r.tail = r.polls = r.miss = 0;
            }
            ++r.chunk;
        }
    }
    asc_threadfence();
}

template <const auto& W, bool Trace, uint32_t Receivers>
__aicore__ inline void receive(__gm__ uint8_t* buffer, uint32_t rank, uint32_t core, uint32_t rx,
                               uint64_t epoch, __ubuf__ int64_t* offsets, __gm__ int64_t* timer) {
    constexpr uint32_t experts = W.config.num_experts / W.config.num_ranks;
    constexpr uint32_t tasks = ceil_div(W.config.num_ranks, Receivers) * experts;
    constexpr uint32_t plan = W.dispatch_storage.plan;
    constexpr uint32_t phases = plan == layout::kProbeExpert ? experts : (plan == layout::kProbeGroup ? 2 : 3);
    alignas(32) __ubuf__ Cursor cursors[tasks];
    alignas(32) __ubuf__ uint32_t counters[2];
    int64_t scan_end = 0, copy_end = 0, scan_cycles = 0, move_cycles = 0;
    uint32_t round = 0, idle = 0;
    constexpr uint64_t plane = W.dispatch_packet_count * kFields;
    for (uint32_t phase = 0; phase < phases; ++phase) {
        comm::wait_until([&]() __aicore__ {
            counters[0] = counters[1] = 0;
            asc_sync_data_barrier(DSB_UB);
            const int64_t begin = Trace ? asc_get_system_cycle() : 0;
            asc_vf_call<scan<W, Trace, Receivers>>(dim3(kThreads, 1, 1), buffer, rank, rx, epoch, phase, cursors,
                counters, begin, scan_end, copy_end, Trace ? timer + 2 * plane : nullptr, round == 0, false);
            notify<PIPE_V, PIPE_S>(kMetadataDone);
            wait<PIPE_V, PIPE_S>(kMetadataDone);
            scan_end = Trace ? asc_get_system_cycle() : 0;
            ++round;
            if constexpr (Trace)
                scan_cycles += scan_end - begin;
            if (counters[1]) {
                const int64_t copy_begin = Trace ? asc_get_system_cycle() : 0;
                asc_vf_call<move_rows<W, Trace, Receivers>>(dim3(kThreads, 1, 1), buffer, rank, core, offsets,
                    cursors, timer, begin, scan_end, copy_begin, round);
                notify<PIPE_V, PIPE_S>(kMetadataDone);
                wait<PIPE_V, PIPE_S>(kMetadataDone);
                if constexpr (Trace) {
                    copy_end = asc_get_system_cycle();
                    move_cycles += copy_end - copy_begin;
                }
            } else if constexpr (Trace) {
                ++idle;
            }
            return counters[0] == 0;
        }, [&]() __aicore__ { comm::print_local_timeout(rank); });
    }
    if constexpr (Trace) {
        // Resolve the final copy marker only after the last stores have retired.
        asc_vf_call<scan<W, Trace, Receivers>>(dim3(kThreads, 1, 1), buffer, rank, rx, epoch, 0u, cursors,
            counters, int64_t{0}, scan_end, copy_end, timer + 2 * plane, false, true);
        notify<PIPE_V, PIPE_S>(kMetadataDone);
        // Unused TX timestamps are filled from batch records by the host.
        auto summary = timer + plane + core * kFields;
        asc_store_dev(summary + 3, scan_cycles);
        asc_store_dev(summary + 4, move_cycles);
        asc_store_dev(summary + 7, int64_t{round});
        asc_store_dev(summary + 2 * plane + 7, int64_t{idle});
        wait<PIPE_V, PIPE_S>(kMetadataDone);
    }
}
} // namespace packet_probe

template <const auto& W, bool Trace, uint32_t DbBytes>
__aicore__ inline void dispatch_pipeline(__gm__ uint8_t* buffer, uint32_t rank, uint32_t core,
                                        uint32_t tokens, layout::SymBuffer sym, __gm__ void* channels,
                                        __gm__ int64_t* timer) {
    constexpr auto& opt = W.dispatch_storage;
    constexpr uint32_t experts = W.config.num_experts / W.config.num_ranks;
    static_assert(experts <= comm::kNumThreadsPerWarp);
    static_assert(layout::DispatchPacket<W.config.hidden>::sf % sizeof(uint4) == 0);
    const uint64_t epoch = asc_load_dev(&W.retired.get_ptr(buffer)->epoch) + 1ull;
    const bool metadata = asc_get_sub_block_id() == 0;
    constexpr uint32_t receivers = opt.senders == kNumAICores ? kNumAICores : kNumAICores - opt.senders;
    const bool rx = opt.senders == kNumAICores or core >= opt.senders;
    alignas(32) __ubuf__ int64_t offsets[W.config.num_ranks];
    if (metadata or rx) {
        copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(offsets), reinterpret_cast<__gm__ uint8_t*>(sym.offsets),
                      1, sizeof(offsets), sizeof(offsets));
        notify<PIPE_MTE2, PIPE_V>(kOffsetsFull);
        wait<PIPE_MTE2, PIPE_V>(kOffsetsFull);
    }
    if (metadata) {
        asc_vf_call<comm::build_metadata<W, true, false, true>>(dim3(layout::kNumDispatchThreads, 1, 1),
            buffer, tokens, rank, core, offsets, nullptr, nullptr, int64_t{0});
        notify<PIPE_V, PIPE_S>(kMetadataDone);
        wait<PIPE_V, PIPE_S>(kMetadataDone);
        return;
    }
    if (core < opt.senders)
        packet_probe::send<W, Trace, DbBytes>(buffer, rank, core, tokens, epoch, channels, timer);
    if (rx)
        packet_probe::receive<W, Trace, receivers>(buffer, rank, core, core % receivers, epoch, offsets, timer);
}
#endif

// kLowLatency trades early combine reduction for faster small-batch dispatch, scheduling, and tail preload
template <uint32_t kNumRanks, uint32_t kNumExperts, uint32_t kNumSharedExperts,
          uint32_t kNumMaxTokensPerRank, uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden,
          bool kLowLatency, uint32_t kNumMaxProgressBlocks = 0, typename rmsnorm_type = bfloat16_t,
          bool kRMSNorm = false, bool kTimer = false, uint32_t kPodUnionSync = 0, bool kInterleaveNZ = false,
          bool kDispatchUrmaWrite = false, uint64_t kDispatchBase = 0,
          uint32_t kDispatchCapacity = 0, uint32_t kDispatchExperts = 0, uint32_t kDispatchHidden = 0,
          uint32_t kProbeLocalRanks = 0, uint32_t kProbeDbBytes = 0, uint32_t kProbePlan = 0,
          uint32_t kProbeSenders = 8, uint32_t kProbeFirstRows = layout::kDispatchChunkRows,
          uint32_t kProbeArrival = layout::kProbeDataAsFlag>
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
         static_cast<layout::PodUnionSync>(kPodUnionSync)},
        kNumMaxProgressBlocks, kDispatchUrmaWrite,
        {kDispatchBase, kDispatchCapacity, kDispatchExperts, kDispatchHidden, kProbeLocalRanks,
         kProbePlan, kProbeSenders, kProbeFirstRows, kProbeArrival}};
    constexpr auto& kConfig = kWorkspace.config;
    static_assert(kWorkspace.num_max_progress_blocks >= kConfig.get_num_max_progress_blocks());
    static_assert(kPodUnionSync == 0 or (kPodUnionSync >= 2 and kPodUnionSync <= 5));
    static_assert(!(kConfig.pod_union_phases or kConfig.pod_union_fixed_m) or (kLowLatency and layout::supports_pod_union(kNumRanks)));

    static_assert(kConfig.get_num_max_m_blocks() < 0x00ffffffu);
    static_assert(kConfig.get_num_ring_blocks() >= kNumCompletionMBlocks or
                  kConfig.get_num_ring_blocks() == kConfig.get_num_max_m_blocks());

    // Block readiness reads the low byte of each completion counter
    static_assert(kConfig.hidden / BLOCK_N <= UINT8_MAX and
                  kConfig.intermediate_hidden / (BLOCK_N / 2) <= UINT8_MAX and
                  kConfig.shared_intermediate_hidden / (BLOCK_N / 2) <= UINT8_MAX);
    static_assert((kConfig.hidden / BLOCK_N) % kNumLocalityDomains == 0);

    static_assert(kNumExperts <= layout::kNumMaxExperts and kNumExperts / kNumRanks <= layout::kNumMaxLocalExperts);
    asc_init();
    const uint32_t core_idx = static_cast<uint32_t>(block_idx);
    static_assert(N_CORE_COUNT == kNumAICores + kNumAIVs and kNumAIVs == 2 * kNumAICores);

    const auto buffer = __builtin_bit_cast(__gm__ uint8_t*, static_cast<uint64_t>(sym_buffer.base));
    const uint32_t rank_idx = sym_buffer.rank_idx;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

#if DEEP_GEMM_COMBINE_URMA
    if constexpr (kProbeLocalRanks) {
        if ASCEND_IS_AIC {
            asc_sync_block_wait(PIPE_S, kCleanupReadyID);
            asc_sync_inter_arrive(PIPE_MTE2, kPayloadRetiredID);
            asc_sync_inter_wait(PIPE_S, kPayloadRetiredID);
            if (core_idx == 0)
                asc_store_dev(&kWorkspace.retired.get_ptr(buffer)->epoch, asc_load_dev(kWorkspace.dispatch_epoch.get_ptr(buffer)));
        } else {
            if constexpr (kProbePlan)
                dispatch_pipeline<kWorkspace, kTimer, kProbeDbBytes>(buffer, rank_idx, core_idx, num_tokens,
                                                                    sym_buffer, urma_channels, timer_data);
            else
                dispatch_probe<kWorkspace, kProbeLocalRanks, kTimer, kProbeDbBytes>(buffer, rank_idx, core_idx, num_tokens,
                                                                                   sym_buffer, urma_channels, timer_data);
            asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);
        }
        return;
    }
#endif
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
    const uint32_t subblock_idx = static_cast<uint32_t>(asc_get_sub_block_id());
    const uint32_t aiv_idx = 2 * core_idx + subblock_idx;
    PipelineTimer<kTimer> timer(timer_data, 3 * core_idx + 1 + subblock_idx);
    timer.start(KERNEL_TIMING_IDX);

    // Launch metadata before initializing the later reduction state.
    alignas(32) __ubuf__ int64_t ub_offsets[kNumRanks];
    int64_t metadata_epoch = 0;
    if (subblock_idx == 0) {
        if constexpr (kTimer)
            metadata_epoch = static_cast<int64_t>(asc_get_system_cycle());
        timer.start(AIV_METADATA);
        copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_offsets), reinterpret_cast<__gm__ uint8_t*>(sym_buffer.offsets), 1, sizeof(ub_offsets), sizeof(ub_offsets));
        notify<PIPE_MTE2, PIPE_V>(kOffsetsFull);
        wait<PIPE_MTE2, PIPE_V>(kOffsetsFull);
        asc_vf_call<comm::build_metadata<kWorkspace, kLowLatency, kTimer>>(
            dim3(layout::kNumDispatchThreads, 1, 1), buffer, num_tokens, rank_idx,
            core_idx, ub_offsets, cumulative_local_expert_recv_stats, timer_data, metadata_epoch);
    }

    // Both AIVs own round-robin tokens and reduce as their producers finish
    constexpr bool kSentinel = kLowLatency and kUseSentinelCombine;
    const uint64_t current_epoch = kSentinel ? (asc_load_dev(&kWorkspace.retired.get_ptr(buffer)->epoch) + 1ull) : 0ull;
    const uint64_t active_bank = kSentinel ? (current_epoch & 1ull) : 0ull;
    const uint32_t prev_tokens = kSentinel ? static_cast<uint32_t>(asc_load_dev(&kWorkspace.retired.get_ptr(buffer)->prev_tokens)) : 0u;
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
        if constexpr (kTimer) {
            // Observe SIMT progress using the same system clock as AIV_METADATA.
            // No SIMT barrier or data-pipe drain is added; timestamps include observation latency.
            const auto boundaries = timer_data + WORK_TAG_BASE + core_idx * WORK_TAGS_PER_CORE;
            const auto flags = boundaries + METADATA_FLAGS_OFFSET;
            for (uint32_t boundary = 0; boundary < METADATA_BOUNDARIES_PER_CORE; ++boundary) {
                const uint32_t begin = boundary == 0 ? 0 : 1;
                const uint32_t end = boundary == 0 ? 1 : 1 + METADATA_SEND_WARPS;
                comm::wait_until([&]() __aicore__ {
                    for (uint32_t flag = begin; flag < end; ++flag) {
                        if (asc_load_dev(flags + flag) != metadata_epoch) {
                            comm::backoff();
                            return false;
                        }
                    }
                    return true;
                }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
                asc_store_dev(boundaries + boundary, static_cast<int64_t>(asc_get_system_cycle()));
            }
        }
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
        const uint32_t num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;

        // Publish this core's metadata completion to AIV1 via GM and AIC via event
        asc_store_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx), layout::kMetadataComplete);
        notify_intra_block<PIPE_S, 0>(kMetadataFull);

        uint32_t phase0_blocks = 0;
        if constexpr (kConfig.pod_union_phases)
            phase0_blocks = asc_load_dev(kWorkspace.pod_phase0_blocks.get_ptr(buffer));
        aiv0_weight_pipeline<kWorkspace, kLowLatency, kRMSNorm, kInterleaveNZ>(
            buffer, output, num_tokens, rank_idx, active_bank, reduce, num_routed_m_blocks, phase0_blocks, weights, core_idx, rms_weight, rms_eps, timer);
        if constexpr (kLowLatency and not kSentinel) {
            if constexpr (not kRMSNorm)
                notify<PIPE_MTE3, PIPE_MTE2, final_reduce_stages<kWorkspace, false, rmsnorm_type>()>(kReduceEmpty);
            asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);
        }
        combine_reduce<kWorkspace, kLowLatency, kRMSNorm>(buffer, output, num_tokens, rank_idx, aiv_idx, active_bank, prev_tokens, reduce, rms_weight, rms_eps, timer);
        if constexpr (kLowLatency and not kSentinel)
            asc_sync_inter_wait(PIPE_V, kCombinePushRetiredID);
    } else {
        // AIV1: epilogue, communication, and early reduction
        aiv1_epilogue_comm<kWorkspace, kLowLatency, kRMSNorm>(buffer, output, num_tokens, rank_idx, current_epoch, prev_tokens, reduce, activation_clamp, core_idx, sym_buffer, rms_weight, rms_eps, timer
#if DEEP_GEMM_COMBINE_URMA
                                                           , urma_channels, urma_rows
#endif
                                                           );
    }
    // Handoff read retirement without waiting for the final output stores.
    asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);

    // Drain this AIV's output and Consume-then-Reset stores independently of AIC cleanup.
    timer.start(AIV_OUTPUT_SYNC);
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
    if constexpr (kSentinel)
        asc_sync_data_barrier(DSB_DDR);
    timer.end(AIV_OUTPUT_SYNC);
    timer.end(KERNEL_TIMING_IDX);
    timer.flush();
}

} // namespace deep_gemm::mega_moe
