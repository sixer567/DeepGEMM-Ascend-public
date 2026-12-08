#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/ep64_dispatch/comm.hpp>
#include <deep_gemm/ep64_dispatch/token_writer.hpp>
#include <deep_gemm/ep64_dispatch/layout.hpp>
#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/ep64_dispatch/phase_trace.hpp>
#include <deep_gemm/ep64_dispatch/scheduler.hpp>
#if DEEP_GEMM_COMBINE_TILEXR
#include <deep_gemm/ep64_dispatch/combine_tilexr.hpp>
#endif
#include <deep_gemm/simd/mega_moe.hpp>

#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>

namespace deep_gemm::ep64_dispatch {

#ifndef DEEP_GEMM_TILEXR_OP_MODE
#define DEEP_GEMM_TILEXR_OP_MODE 0
#endif
// full=0, dispatch=1, combine=2, no-combine=3, no-dispatch=4, dispatch-combine=5。
inline constexpr bool kRunDispatch = DEEP_GEMM_TILEXR_OP_MODE != 2 && DEEP_GEMM_TILEXR_OP_MODE != 4;
inline constexpr bool kRunGmm = DEEP_GEMM_TILEXR_OP_MODE == 0 || DEEP_GEMM_TILEXR_OP_MODE == 3 || DEEP_GEMM_TILEXR_OP_MODE == 4;
inline constexpr bool kRunCombine = DEEP_GEMM_TILEXR_OP_MODE != 1 && DEEP_GEMM_TILEXR_OP_MODE != 3;

// The SIMD math is shared with the base MegaMoE kernel.
using deep_gemm::mega_moe::vf_cast_fp4_to_fp8_scaled;
using deep_gemm::mega_moe::vf_combine_reduce;
using deep_gemm::mega_moe::vf_rms_norm;
using deep_gemm::mega_moe::vf_swiglu_quant;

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
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kPackFull{kNumPullStages};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kPackEmpty{kNumPullStages};
constexpr uint32_t kDispatchPackRowsPerSlot = 2, kDispatchPackSlots = 2;
// Peer-offset loads consumed by Scalar
constexpr PipeEvent<PIPE_MTE2, PIPE_S> kPeerOffsetsFull{0};

// AIV0/AIV1: reduce events 5–7, UB reuse, and output completion
constexpr uint32_t kNumReduceStages = 2, kMaxReduceStages = 3;
static_assert(kNumPullStages + kMaxReduceStages <= kNumPipeEvents);
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kReduceFull{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kReduceOutputFull{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kReduceEmpty{5};
static_assert(kPackEmpty.base + kDispatchPackSlots <= kReduceEmpty.base);
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kReduceInputsEmpty{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kOutputRowEmpty{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kEarlyReduceReadsDone{4};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kCommDone{3};
// Both AIVs notify AIC when their local workspace reads have retired
constexpr uint32_t kCleanupReadyID = 4;

// CANN 9.2 forwards mode 12 but does not name write-through-share in its C API enum
constexpr auto kWriteThroughShare = static_cast<asc_store_l2_cache_mode>(12);

#if DEEP_GEMM_TILEXR_SENTINEL
using namespace AscendTimer;
using deep_gemm::mega_moe::vf_fill_u32;
using deep_gemm::mega_moe::vf_check_packed_sentinel_marks;
using deep_gemm::mega_moe::vf_check_sentinel_rows;
using deep_gemm::mega_moe::vf_combine_reduce_sentinel;

template <bool kTrace>
struct CombineReductionTimer {
    PhaseTrace<kTrace>& trace;
    uint64_t begin = 0;

    __aicore__ void start(FixedTiming) { begin = trace.now(); }
    __aicore__ void end(FixedTiming type) { trace.timer.fixed(type, begin, trace.now()); }
};

template <bool kTrace>
struct CombineReductionScope {
    CombineReductionTimer<kTrace>& timer;
    uint64_t begin;
    __aicore__ CombineReductionScope(CombineReductionTimer<kTrace>& timer, DynamicTimingType)
        : timer(timer), begin(timer.trace.now()) {}
    __aicore__ ~CombineReductionScope() { timer.trace.end(PhaseEvent::ReduceTail, begin); }
};

#include <deep_gemm/combine_reduce_impl.hpp>

#else
template <const auto& kWorkspace>
struct CombineReduceState {
    static constexpr uint32_t kNumBitsPerWord = sizeof(uint32_t) * 8;

    // Resume at a channel boundary
    uint32_t token_idx, channel_idx = 0, stage_idx = 0;
    uint32_t num_remaining_tokens;

    bool shared_output_ready = false;
    uint32_t blocking_rank_idx = 0;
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
__aicore__ constexpr uint32_t final_reduce_stages() {
    constexpr uint32_t kEnd = UBSizeBytes - kDataBlockBytes;
    constexpr uint32_t kFit = kEnd / make_reduce_buffer<kWorkspace, false, rmsnorm_type, true>(0, kEnd).size_per_stage();
    return kFit < kMaxReduceStages ? kFit : kMaxReduceStages;
}

// True once all output chunks are issued; when kPreloadStages > 0, preloads ready routes across UB stages
template <const auto& kWorkspace, bool kRMSNorm, bool kTrace, bool kFinalCombine = false, uint32_t kPreloadStages = 0,
          typename rmsnorm_type = bfloat16_t, typename slot_t = void>
__aicore__ inline bool advance_combine_reduce(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                              uint32_t num_tokens, CombineReduceState<kWorkspace>& state,
                                              const ub_ptr<bfloat16_t>& ub_reduce_inputs, float rms_eps,
                                              PhaseTrace<kTrace>& trace,
                                              __gm__ rmsnorm_type* rms_weight = nullptr, uint32_t num_steps = ~0u,
                                              slot_t* slots = nullptr) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr bool kHasSharedExperts = kConfig.num_shared_experts > 0;
    constexpr uint32_t kNumInputs = kConfig.num_topk + kHasSharedExperts;

    constexpr ub_ptr<rmsnorm_type> ub_output_row(1, kConfig.hidden, UBSizeBytes - kConfig.hidden * sizeof(rmsnorm_type));
    // One FP32 square-sum partial per vector lane (64 lanes)
    constexpr ub_ptr<float> ub_square_sum(1, sizeof(vector_float) / sizeof(float), ub_output_row.addr - sizeof(vector_float));
    const uint32_t num_chunk_channels = ub_reduce_inputs.shape_n;
    const auto combine_input = kWorkspace.combine_input.get_ptr(buffer);
    auto& stage_idx = state.stage_idx;
    const auto emit_chunk = [&](uint32_t reduce_stage_idx, uint32_t token_idx, uint32_t channel_base,
                                uint32_t num_inputs, uint32_t num_channels) __aicore__ {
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
        const uint64_t reduce_begin = trace.now();
        constexpr auto kReduceEvent = kFinalCombine ? PhaseEvent::ReduceTail : PhaseEvent::ReduceOverlap;
        vf_combine_reduce<kRMSNorm>(ub_inputs, ub_output, num_inputs, num_channels, ub_square_sum.ptr(), channel_base == 0);
        const auto output_row = output + static_cast<uint64_t>(token_idx) * kConfig.hidden;
        if constexpr (kRMSNorm) {
            notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, reduce_stage_idx);
            if (channel_base + num_channels != kConfig.hidden) {
                trace.end(kReduceEvent, reduce_begin, token_idx, channel_base, num_channels);
                return;
            }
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
        trace.end(kReduceEvent, reduce_begin, token_idx, channel_base, num_channels);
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
                        copy_gm_to_ub(ub_reduce_inputs[s].ptr() + static_cast<uint32_t>(asc_popc(slot.valid & ((1u << i) - 1u))) * kConfig.hidden,
                                      combine_input + kConfig.get_combine_m_idx(i, slot.tok) * kConfig.hidden,
                                      1, kConfig.hidden, kConfig.hidden * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_DROP);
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
            for (uint32_t topk_slot_idx = 0; topk_slot_idx < kNumInputs; ++ topk_slot_idx) {
                if (not all_routes_valid and topk_slot_idx < kConfig.num_topk and asc_load_dev(kWorkspace.token_dst_metadata.get_ptr(
                        buffer, token_idx * kConfig.num_topk + topk_slot_idx)) == ~uint32_t{0})
                    continue;
                const auto src = combine_input + kConfig.get_combine_m_idx(topk_slot_idx, token_idx) * kConfig.hidden + channel_base;
                copy_gm_to_ub(ub_reduce_inputs[stage_idx].ptr() + num_inputs * num_channels,
                              src, 1, num_channels, num_channels * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
                ++ num_inputs;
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

struct EpilogueAlreadyComplete {
    __aicore__ bool operator()() const { return true; }
};

template <const auto& kWorkspace, bool kLowLatency, bool kRMSNorm, bool kTrace, typename rmsnorm_type,
          typename epilogue_fn_t = EpilogueAlreadyComplete>
__aicore__ __forceinline__ void combine_reduce(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                               uint32_t num_tokens, uint32_t rank_idx, uint32_t aiv_idx,
                                               CombineReduceState<kWorkspace>& reduce, __gm__ rmsnorm_type* rms_weight,
                                               float rms_eps, PhaseTrace<kTrace>& trace,
                                               const epilogue_fn_t& poll_epilogue = {}) {
    constexpr auto& kConfig = kWorkspace.config;
    if constexpr (not kLowLatency or kRMSNorm) {
        const uint64_t drain_begin = trace.now();
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
        trace.end(PhaseEvent::CommDrain, drain_begin);
    }
    if constexpr (kRMSNorm) {
        notify<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
        wait<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
    }

    constexpr uint32_t kEnd = UBSizeBytes - (kLowLatency and not kRMSNorm ? kDataBlockBytes : 0);
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kWorkspace, kRMSNorm, rmsnorm_type, true>(0, kEnd);
    static_assert(ub_reduce_inputs.shape_n > 0, "Combine UB overflow");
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
    struct { uint32_t tok = ~0u, valid = 0, pending = 0, meta[kConfig.num_topk]{}; } slots[kPreloadStages ? kPreloadStages : 1]{};
    comm::wait_until([&]() __aicore__ {
        const uint32_t prev_rem = reduce.num_remaining_tokens;
        const bool reduce_done = advance_combine_reduce<kWorkspace, kRMSNorm, kTrace, true, kPreloadStages>(
            buffer, output, num_tokens, reduce, ub_reduce_inputs, rms_eps, trace, rms_weight, ~0u, slots);
        if (poll_epilogue() and reduce_done)
            return true;
        if constexpr (kLowLatency) {
            if (reduce.num_remaining_tokens == prev_rem) {
                comm::backoff();
            }
        }
        return false;
    }, [&]() __aicore__ {
        if (kConfig.num_shared_experts > 0 and not reduce.shared_output_ready) {
            comm::print_local_timeout(rank_idx);
            return;
        }
        // This is the last observed blocker; token_idx already points to the next probe
        const uint32_t peer_idx = reduce.blocking_rank_idx;
        comm::print_peer_timeout(rank_idx, aiv_idx, peer_idx,
            asc_load_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx)), false);
    });

    // Empty ranks also wait for peer writes before the next invocation reuses scratch
    for (uint32_t peer_idx = aiv_idx; peer_idx < kConfig.num_ranks; peer_idx += kNumAIVs) {
        const uint64_t peer_wait_begin = trace.now();
        const auto ready_prefix_ptr = kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx);
        comm::wait_until([&]() __aicore__ {
            if (asc_load_dev(ready_prefix_ptr) == ~uint64_t{0})
                return true;
            comm::backoff();
            return false;
        }, [&]() __aicore__ {
            comm::print_peer_timeout(rank_idx, aiv_idx, peer_idx, asc_load_dev(ready_prefix_ptr), true);
        });
        trace.end(PhaseEvent::PeerPrefixWait, peer_wait_begin, peer_idx);
    }
}

#endif

// AIV0: FP4 weights -> FP8 NZ -> L1B
template <const auto& kWorkspace, bool kLowLatency, bool kRMSNorm, bool kTrace, typename rmsnorm_type>
__aicore__ inline void aiv0_weight_pipeline(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                            uint32_t num_tokens, CombineReduceState<kWorkspace>& reduce, uint32_t num_routed_m_blocks,
                                            const layout::Weights& weights, uint32_t core_idx, __gm__ rmsnorm_type* rms_weight,
                                            float rms_eps, PhaseTrace<kTrace>& trace) {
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
    sched::ExpertCursor<kWorkspace, kLowLatency> expert_cursors[2]{};
    uint32_t fp4_stage_idx = 0, nz_stage_idx = 0;
    uint32_t l1b_stage_idx = 0;

    while (true) {
        sched::BlockPhase block_phase;
        const auto task_idx = sched::take_linear_task<kWorkspace, kLowLatency>(num_tokens, num_routed_m_blocks, schedule, core_idx, block_phase);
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

        const uint64_t weight_begin = trace.now();
        for (uint32_t k_idx = 0; k_idx < num_k; k_idx += BLOCK_K) {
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
#if !DEEP_GEMM_TILEXR_SENTINEL
            if constexpr (not kLowLatency)
                advance_combine_reduce<kWorkspace, kRMSNorm, kTrace>(buffer, output, num_tokens, reduce, ub_reduce_inputs, rms_eps, trace, rms_weight, 1);
#endif
        }
        trace.end(PhaseEvent::RoutedWeightIssue, weight_begin, task_idx, pool_block_idx,
                  phase_task_detail(expert_cursors[layer_idx].local_expert_idx, n_block_idx), layer_idx);
    }
}

// AIC: shared and routed GEMMs
template <const auto& kWorkspace, bool kLowLatency, bool kTrace>
__aicore__ inline void aic_gemm_pipeline(__gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t rank_idx,
                                         const layout::Weights& weights, uint32_t core_idx, PhaseTrace<kTrace>& trace) {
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
    sched::ExpertCursor<kWorkspace, kLowLatency> expert_cursors[2]{};
    uint32_t l1_stage_idx = 0;
    uint32_t sf_stage_idx = 0;
    uint32_t num_issued_gemms = 0;
    bool routed_l1b_initialized = false;
    uint32_t l0a_stage_idx = 0, l0b_stage_idx = 0;
    bool wait_before_l0a_load = true;
    uint32_t num_routed_m_blocks = 0;  // Routed pool only; shared blocks are separate
    bool metadata_ready = false;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

    struct FirstXSegment {
        uint64_t address;
        uint32_t rows;
    };
    FirstXSegment first_x_segments[kWorkspace.dispatch_urma_direct_first_x ? BLOCK_M : 1];
    uint32_t num_first_x_segments = 0;

    while (kRunGmm) {
        sched::BlockPhase block_phase;
        const auto task_idx = sched::take_linear_task<kWorkspace, kLowLatency>(
            num_tokens, num_routed_m_blocks, schedule, core_idx, block_phase, metadata_ready);
        if (block_phase == sched::BlockPhase::kDone)
            break;
        if (block_phase == sched::BlockPhase::kNone) {
            // Consume metadata before routed L1B reuses the same intra-block event
            const uint64_t metadata_wait_begin = trace.now();
            wait_intra_block<PIPE_S, 0>(kMetadataFull);
            num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;
            trace.end(PhaseEvent::MetadataWait, metadata_wait_begin, num_routed_m_blocks);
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
        const bool first_routed_gmm1 = not is_shared and is_linear1 and pool_block_idx == 0;
        const bool direct_first_x = kWorkspace.dispatch_urma_direct_first_x and first_routed_gmm1;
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

        const uint64_t task_detail = phase_task_detail(is_shared ? UINT32_MAX : expert_cursors[layer_idx].local_expert_idx, n_block_idx);
        uint64_t gemm_begin = trace.now();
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
                    const uint64_t weight_begin = trace.now();
                    wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);
                    const uint64_t weight_offset = weight_block_idx * BLOCK_N * num_k;
                    asc_set_gm2l1_loop_size(1, 1);
                    asc_copy_gm2l1_align(l1b[l1_stage_idx].template ptr<uint8_t>(),
                                         const_cast<__gm__ uint8_t*>(task_weights.data + weight_offset + k_idx * BLOCK_N),
                                         1, BLOCK_N * valid_k, 0, 0, false,
                                         reuse_shared_weights ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                         BLOCK_N * BLOCK_K, BLOCK_N * BLOCK_K);
                    trace.end(PhaseEvent::SharedWeightIssue, weight_begin, task_idx, pool_block_idx, task_detail, true);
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
                    const uint64_t wait_begin = trace.now();
                    const auto input_stage = is_linear1 ? layout::kDispatched : layout::kLinear1Ready;
                    const uint32_t input_slot = (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx;
                    const uint32_t expected = is_linear1 ? kNumAICores : num_linear1_n_blocks;
                    bool wait_for_inputs = true;
                    if constexpr (kLowLatency and kWorkspace.dispatch_urma_prioritize_epilogue) {
                        if (is_linear1) {
                            wait_for_inputs = not comm::is_block_ready<kWorkspace>(buffer, input_stage, input_slot, expected);
                            if (wait_for_inputs) {
                                // Only a failed routed GMM1 readiness check publishes demand.
                                const auto requested = kWorkspace.routed_input_requested.get_ptr(buffer, pool_block_idx);
                                if (asc_load_dev(requested) == 0) {
                                    asc_store_dev(requested, uint32_t{1});
                                    asc_sync_data_barrier(DSB_DDR);
                                }
                            }
                        }
                    }
                    if (wait_for_inputs) {
                        comm::wait_for_block<kWorkspace>(buffer, rank_idx, input_stage, input_slot, expected);
                        if constexpr (kTrace and kLowLatency and kWorkspace.dispatch_urma_prioritize_epilogue) {
                            if (is_linear1)
                                trace.end(PhaseEvent::DispatchInputWait, wait_begin, task_idx, pool_block_idx, task_detail);
                        }
                    }
                    trace.end(is_linear1 ? PhaseEvent::DispatchWait : PhaseEvent::SwigluWait, wait_begin,
                              task_idx, pool_block_idx, task_detail, is_shared);
                    gemm_begin = trace.now();
                    if constexpr (kWorkspace.dispatch_urma_direct_first_x) {
                        if (direct_first_x and num_first_x_segments == 0) {
                            const uint64_t plan_begin = trace.now();
                            // The same gate covers the AIV's row addresses and
                            // scale stores. All addresses point into this rank's GM.
                            asc_sync_data_barrier(DSB_DDR);
                            const auto source_rows = kWorkspace.first_gmm1_x_rows.get_ptr(buffer);
                            for (uint32_t row = 0; row < valid_m; ++row) {
                                const uint64_t address = asc_load_dev(source_rows + row);
                                if (num_first_x_segments != 0) {
                                    auto& previous = first_x_segments[num_first_x_segments - 1];
                                    if (address == previous.address + uint64_t{previous.rows} * kConfig.hidden) {
                                        ++previous.rows;
                                        continue;
                                    }
                                }
                                first_x_segments[num_first_x_segments++] = {address, 1};
                            }
                            trace.end(PhaseEvent::FirstGmm1XPlan, plan_begin, task_idx, num_first_x_segments, valid_m);
                        }
                    }
                }

                // Load activations and scales
                if (not is_shared)
                    wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);
                const uint64_t x_issue_begin = first_routed_gmm1 ? trace.now() : 0;
                const auto l1_input = l1a[l1_stage_idx];
                if (direct_first_x) {
                    // ND-to-NZ writes logical row m at m * 32 while the
                    // stride between C0 blocks remains the full L1 tile M.
                    set_mte2_nz(1, 1, BLOCK_M);
                    uint32_t first_row = 0;
                    for (uint32_t segment = 0; segment < num_first_x_segments; ++segment) {
                        const auto& source = first_x_segments[segment];
                        const auto dst = l1_input.offset_bytes(uint64_t{first_row} * kDataBlockBytes);
                        const auto src = gm_ptr<float8_e4m3_t, Major::K>(num_k, source.address + k_idx);
                        // Match the old receiver's no-allocation policy for
                        // inbox data that a later Dispatch epoch will replace.
                        asc_copy_gm2l1_nd2nz(dst.ptr(), src.ptr(), num_k, asc_load_l2_cache_mode::NOTALLOC_DROP,
                                             source.rows, valid_k, 0, false);
                        first_row += source.rows;
                    }
                } else {
                    copy_gm_to_l1(l1_input,
                                  gm_ptr<float8_e4m3_t, Major::K>(num_k, reinterpret_cast<uintptr_t>(input + k_idx)),
                                  valid_m, valid_k, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                }
                if (first_routed_gmm1)
                    trace.end(PhaseEvent::FirstGmm1XIssue, x_issue_begin, task_idx, k_idx,
                              direct_first_x ? num_first_x_segments : 1, direct_first_x);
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
                const uint64_t x_wait_begin = first_routed_gmm1 ? trace.now() : 0;
                wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx);
                if (first_routed_gmm1)
                    trace.end(PhaseEvent::FirstGmm1XWait, x_wait_begin, task_idx, k_idx,
                              direct_first_x ? num_first_x_segments : 1, direct_first_x);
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
                        const bool first_mmad = kTrace and not is_shared and is_linear1 and
                            k_idx == 0 and k_mad_idx == 0 and n_idx == 0;
                        const uint64_t first_mmad_begin = first_mmad ? trace.now() : 0;
                        mad(l0c_mad, l0a_mad, l0b_stage, aligned_valid_m, MAD_N, MAD_K,
                            is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                            k_idx + k_mad_idx == 0);
                        if (first_mmad)
                            trace.end(PhaseEvent::FirstGmm1Mmad, first_mmad_begin, task_idx, pool_block_idx, task_detail,
                                      direct_first_x);
                        notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                        l0b_stage_idx = (l0b_stage_idx + 1) % kNumL0Stages;
                        if (not is_last_k)
                            continue;

                        if (n_idx == 0 and block_phase == sched::BlockPhase::kLinear2 and pool_block_idx >= kConfig.get_num_ring_blocks()) {
                            const uint32_t block_end = ceil_div(pool_block_idx - kConfig.get_num_ring_blocks() + 1, kNumCompletionMBlocks) * kNumCompletionMBlocks;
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

        const auto issue_event = is_shared ?
            (is_linear1 ? PhaseEvent::SharedGmm1Issue : PhaseEvent::SharedGmm2Issue) :
            (is_linear1 ? PhaseEvent::Gmm1Issue : PhaseEvent::Gmm2Issue);
        trace.end(issue_event, gemm_begin, task_idx, pool_block_idx, task_detail, is_shared);
        asc_store_dev(num_issued_gemms_ptr, ++ num_issued_gemms);
    }
    if constexpr (kHasSharedExperts)
        asc_sync_data_barrier(DSB_DDR);
    const uint64_t exit_wait_begin = trace.now();
    asc_sync_block_wait(PIPE_S, kCleanupReadyID);
    // Each AIC has observed both local readers; join before clearing shared controls.
    asc_sync_inter_arrive(PIPE_MTE2, kPayloadRetiredID);
    asc_sync_inter_wait(PIPE_S, kPayloadRetiredID);
    if constexpr (not kRunGmm)
        num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;
    trace.end(PhaseEvent::CombineExitWait, exit_wait_begin);
    for (uint32_t stage_idx = 0; stage_idx < layout::kNumProgressStages; ++ stage_idx)
        for (uint32_t counter_idx = core_idx; counter_idx < (num_shared_m_blocks + num_routed_m_blocks) * layout::kNumProgressShards; counter_idx += kNumAICores)
            asc_store_dev(kWorkspace.progress.blocks.get_ptr(buffer, stage_idx * kWorkspace.num_max_progress_blocks * layout::kNumProgressShards + counter_idx), uint32_t{0});
    if constexpr (kLowLatency and kWorkspace.dispatch_urma_prioritize_epilogue)
        for (uint32_t block = core_idx; block < num_routed_m_blocks; block += kNumAICores)
            asc_store_dev(kWorkspace.routed_input_requested.get_ptr(buffer, block), uint32_t{0});
    asc_store_dev(kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx), uint32_t{0});
    asc_store_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx), uint8_t{0});
    if constexpr (not kConfig.combine_sentinel) {
        for (uint32_t peer_idx = core_idx; peer_idx < kConfig.num_ranks; peer_idx += kNumAICores)
            asc_store_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx), uint64_t{0});
    }
    if (core_idx == 0) {
        asc_store_dev(routed_m_block_count_ptr, uint32_t{0});
        const uint64_t epoch = asc_load_dev(kWorkspace.dispatch_epoch.get_ptr(buffer));
        const auto retired = kWorkspace.retired.get_ptr(buffer);
        // Publish the epoch after recording the preceding metadata extent.
        asc_store_dev(&retired->num_experts, uint64_t{kConfig.num_experts});
        asc_store_dev(&retired->metadata_end, kWorkspace.src_token_metadata.offset + kConfig.num_src_indices * sizeof(uint64_t));
        asc_store_dev(&retired->reserved, uint64_t{num_tokens});
        asc_store_dev(&retired->epoch, epoch);
    }
    asc_sync_data_barrier(DSB_DDR);
}

template <const auto& kWorkspace>
__aicore__ inline void write_dispatch_batch(
        urma::TokenWriter& writer, uint64_t channel, __gm__ uint8_t* peer_base,
        uint32_t rank_idx, uint32_t core_idx, uint32_t peer, uint32_t worker, uint64_t epoch,
        __gm__ const uint8_t* x, __gm__ const int16_t* sf, __gm__ const uint32_t* map,
        uint32_t rows, uint32_t map_rows, __gm__ const uint64_t* ready_src = nullptr, bool first_block = false) {
    constexpr auto& config = kWorkspace.config;
    const uint64_t token_bytes = static_cast<uint64_t>(rows) * config.hidden;
    const uint64_t scale_count = static_cast<uint64_t>(rows) * config.num_input_sf_pairs;
    if constexpr (kWorkspace.dispatch_urma_window == 0) {
        constexpr uint64_t max_write_bytes = 256ULL * 1024 * 1024;
        if (token_bytes >= max_write_bytes or scale_count * sizeof(int16_t) >= max_write_bytes or
            static_cast<uint64_t>(map_rows) * sizeof(uint32_t) >= max_write_bytes) {
            __asc_aicore::printf("MegaMoE batched Dispatch URMA request too large: rank=%u core=%u peer=%u rows=%u\n",
                                 rank_idx, core_idx, peer, rows);
            trap();
        }
    }
    const uint64_t inbox_row = static_cast<uint64_t>(rank_idx) * kWorkspace.dispatch_inbox_rows_per_source +
        worker * kWorkspace.dispatch_batch_stride;
    // The priority rows grow down from the end of each worker's inbox slice.
    // Bulk rows start at the beginning, and the two sets are disjoint.
    const uint64_t payload_row = inbox_row + (first_block ? kWorkspace.dispatch_batch_stride - rows : 0);
    const uint64_t token_dst = kWorkspace.dispatch_inbox_x.offset + payload_row * config.hidden;
    const uint64_t scale_dst = kWorkspace.dispatch_inbox_sf.offset + payload_row * config.num_input_sf_pairs * sizeof(int16_t);
    const uint64_t map_base = first_block ? kWorkspace.dispatch_first_inbox_map.offset : kWorkspace.dispatch_inbox_map.offset;
    const uint64_t map_dst = map_base + inbox_row * sizeof(uint32_t);
    const uint64_t ready_idx = static_cast<uint64_t>(rank_idx) * kNumAICores + worker;
    int32_t status;
    if constexpr (kWorkspace.dispatch_urma_merge_payload) {
        const uint64_t ready_dst = kWorkspace.dispatch_inbox_ready.offset + ready_idx * kL2SectorBytes;
        status = writer.post_merged_batch(channel, kWorkspace.dispatch_merged_offset(rank_idx, worker), ready_dst,
            map - layout::kDispatchMapHeaderWords, layout::merged_dispatch_map_bytes(map_rows),
            x, token_bytes, sf, scale_count, ready_src);
    } else if constexpr (kWorkspace.dispatch_urma_window > 0) {
        const uint64_t ready_base = first_block ? kWorkspace.dispatch_first_inbox_ready.offset : kWorkspace.dispatch_inbox_ready.offset;
        const uint64_t ready_dst = ready_base + ready_idx * kL2SectorBytes;
        status = writer.post_window_batch(channel, token_dst, scale_dst, map_dst, ready_dst,
                                          x, token_bytes, sf, scale_count, map, map_rows, ready_src);
    } else {
        status = writer.write_batch(channel, token_dst, scale_dst, map_dst, x,
            static_cast<uint32_t>(token_bytes), sf, static_cast<uint32_t>(scale_count), map, map_rows);
    }
    if (status != 0) {
        __asc_aicore::printf("MegaMoE batched Dispatch URMA WRITE failed: rank=%u core=%u peer=%u rows=%u status=%d\n",
                             rank_idx, core_idx, peer, rows, status);
        trap();
    }
    if constexpr (kWorkspace.dispatch_urma_window == 0) {
        asc_sync_data_barrier(DSB_DDR);
        asc_store_dev(kWorkspace.dispatch_inbox_ready.get_ptr(peer_base, ready_idx), epoch);
    }
}

template <const auto& kWorkspace, bool kTrace, typename Pull>
__aicore__ inline void pack_batched_dispatch(
        __gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t rank_idx, uint32_t core_idx, uint32_t worker,
        const layout::SymBuffer& sym_buffer, const ub_ptr<int64_t>& ub_offsets,
        const ub_ptr<float8_e4m3_t>& ub_token, const ub_ptr<int16_t>& ub_scale,
        uint32_t writer_workspace, uint64_t epoch, uint64_t& packed_row_start,
        bool first_block, const Pull& pull_first, PhaseTrace<kTrace>& trace) {
    constexpr auto& config = kWorkspace.config;
    constexpr uint32_t workers = layout::kDispatchBatchWorkers;
    static_assert(kNumAICores % workers == 0);

    urma::TokenWriter writer;
    if constexpr (not kWorkspace.dispatch_urma_write_peer_owner) {
        const auto init_status = writer.init(
            reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(writer_workspace)),
            urma::kDispatchWriteWorkspaceBytes);
        if (init_status != 0) {
            __asc_aicore::printf("MegaMoE batched Dispatch writer init failed: rank=%u core=%u status=%d\n",
                                 rank_idx, core_idx, init_status);
            trap();
        }
    }

    struct Destination {
        uint64_t fingerprint;
        uint32_t rows;
        bool sent;
    };
    Destination destinations[config.num_ranks]{};
    constexpr uint32_t mask_words = kWorkspace.dispatch_reuse_mask_words;
    constexpr uint32_t experts_per_rank = config.num_experts / config.num_ranks;
    const uint64_t worker_row = worker * kWorkspace.dispatch_batch_stride;
    const uint32_t row_count = worker < num_tokens ? ceil_div(num_tokens - worker, workers) : 0;
    auto* masks = kWorkspace.dispatch_reuse_masks.get_ptr(buffer, worker_row * mask_words);
    auto* first_masks = kWorkspace.dispatch_first_masks.get_ptr(buffer, worker_row);
    const uint64_t route_begin = trace.now();

    if constexpr (kWorkspace.dispatch_urma_first_block) {
        if (first_block) {
            for (uint32_t row = 0; row < row_count; ++row)
                asc_store_dev(first_masks + row, uint32_t{0});
            for (uint32_t target = 0; target < config.num_ranks; ++target) {
                if (target == rank_idx)
                    continue;
                const auto ready = kWorkspace.dispatch_first_request_ready.get_ptr(buffer, target);
                comm::wait_until([&]() __aicore__ {
                    if (asc_load_dev(ready) == epoch)
                        return true;
                    comm::backoff();
                    return false;
                }, [&]() __aicore__ {
                    __asc_aicore::printf("MegaMoE first-block request timeout: rank=%u peer=%u\n", rank_idx, target);
                });
                asc_sync_data_barrier(DSB_DDR);
                const auto request = kWorkspace.dispatch_first_requests.get_ptr(buffer, target * (BLOCK_M + 1));
                const uint32_t count = asc_load_dev(request);
                if (count > BLOCK_M)
                    trap();
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t token = asc_load_dev(request + 1 + i);
                    if (token >= num_tokens)
                        trap();
                    if (token % workers != worker)
                        continue;
                    auto* mask = first_masks + token / workers;
                    const uint32_t previous = asc_load_dev(mask);
                    const uint32_t bit = 1U << target;
                    if ((previous & bit) == 0) {
                        asc_store_dev(mask, previous | bit);
                        ++destinations[target].rows;
                    }
                }
            }
        }
    }

    if (not first_block) {
        if constexpr (kWorkspace.dispatch_urma_route_cache) {
            const auto ready = kWorkspace.dispatch_route_cache_ready.get_ptr(buffer, worker);
            comm::wait_until([&]() __aicore__ {
                if (asc_load_dev(ready) == epoch)
                    return true;
                comm::backoff();
                return false;
            }, [&]() __aicore__ {
                __asc_aicore::printf("MegaMoE Dispatch route cache timeout: rank=%u core=%u worker=%u epoch=%llu\n",
                                     rank_idx, core_idx, worker, static_cast<unsigned long long>(epoch));
            });
            asc_sync_data_barrier(DSB_DDR);
            for (uint32_t target = 0; target < config.num_ranks; ++target) {
                const auto summary = kWorkspace.dispatch_route_summaries.get_ptr(buffer, worker * config.num_ranks + target);
                destinations[target].fingerprint = asc_load_dev(&summary->fingerprint);
                destinations[target].rows = asc_load_dev(&summary->rows);
            }
        } else {
            for (uint32_t local_idx = 0; local_idx < row_count; ++local_idx) {
                const uint32_t token_idx = worker + workers * local_idx;
                uint32_t targets[mask_words]{};
                for (uint32_t route = 0; route < config.num_topk; ++route) {
                    const uint64_t route_idx = static_cast<uint64_t>(token_idx) * config.num_topk + route;
                    const uint32_t expert = asc_load_dev(kWorkspace.input.topk_idx.template get_ptr<uint32_t>(buffer, route_idx));
                    if (expert >= config.num_experts)
                        continue;
                    const uint32_t target = expert / experts_per_rank;
                    if (target == rank_idx)
                        continue;
                    const uint32_t bit = 1U << (target % 32);
                    auto& word = targets[target / 32];
                    if ((word & bit) == 0) {
                        auto& destination = destinations[target];
                        ++destination.rows;
                        destination.fingerprint = destination.fingerprint * 65599U + local_idx + 1;
                        word |= bit;
                    }
                }
                for (uint32_t word = 0; word < mask_words; ++word)
                    asc_store_dev(masks + static_cast<uint64_t>(local_idx) * mask_words + word, targets[word]);
            }
            asc_sync_data_barrier(DSB_DDR);
        }
        if constexpr (kWorkspace.dispatch_urma_first_block) {
            for (uint32_t target = 0; target < config.num_ranks; ++target) {
                if (target != rank_idx) {
                    const auto first = kWorkspace.dispatch_first_descriptors.get_ptr(buffer, worker * config.num_ranks + target);
                    destinations[target].rows -= asc_load_dev(&first->rows);
                }
            }
        }
    }
    const uint32_t route_mode = first_block ? 2 : static_cast<uint32_t>(kWorkspace.dispatch_urma_route_cache);
    trace.end(PhaseEvent::DispatchWriteRouteScan, route_begin, worker, route_mode, row_count);

    const auto has_target = [&](uint32_t local_idx, uint32_t peer) __aicore__ {
        if constexpr (kWorkspace.dispatch_urma_first_block) {
            const bool is_first = (asc_load_dev(first_masks + local_idx) & (1U << peer)) != 0;
            if (first_block or is_first)
                return first_block and is_first;
        }
        return (asc_load_dev(masks + static_cast<uint64_t>(local_idx) * mask_words + peer / 32) &
                (1U << (peer % 32))) != 0;
    };
    const auto same_rows = [&](uint32_t peer, uint32_t target) __aicore__ {
        const auto& source = destinations[peer];
        const auto& candidate = destinations[target];
        // Fingerprints filter candidates. Equality of the actual ordered rows
        // is what permits sharing the payload and its compact row map.
        if (candidate.sent or candidate.rows != source.rows or candidate.fingerprint != source.fingerprint)
            return false;
        if (source.rows != row_count) {
            for (uint32_t local_idx = 0; local_idx < row_count; ++local_idx) {
                if (has_target(local_idx, peer) != has_target(local_idx, target))
                    return false;
            }
        }
        return true;
    };

    // In owner mode each class gets a disjoint source range. Multiple target
    // owners may read it concurrently, and it remains live through all drains.
    const auto publish = [&](uint32_t target, uint32_t rows, uint32_t map_peer) __aicore__ {
        const uint64_t publish_begin = rows != 0 ? trace.now() : 0;
        const auto& descriptors = first_block ? kWorkspace.dispatch_first_descriptors : kWorkspace.dispatch_pack_descriptors;
        auto* descriptor = descriptors.get_ptr(buffer, worker * config.num_ranks + target);
        asc_store_dev(&descriptor->packed_row_start, packed_row_start);
        asc_store_dev(&descriptor->rows, rows);
        asc_store_dev(&descriptor->map_peer, map_peer);
        asc_sync_data_barrier(DSB_DDR);
        asc_store_dev(&descriptor->epoch, epoch);
        if (rows != 0)
            trace.end(PhaseEvent::DispatchWritePackReady, publish_begin, worker, target, rows, first_block);
    };
    for (uint32_t peer = 0; peer < config.num_ranks; ++peer) {
        const auto& destination = destinations[peer];
        if (peer == rank_idx or destination.sent)
            continue;
        if (destination.rows == 0) {
            if constexpr (kWorkspace.dispatch_urma_write_peer_owner)
                publish(peer, 0, peer);
            continue;
        }
        const uint64_t pack_begin = trace.now();
        auto* send_x = kWorkspace.dispatch_send_x.get_ptr(buffer, packed_row_start * config.hidden);
        auto* send_sf = kWorkspace.dispatch_send_sf.get_ptr(buffer, packed_row_start * config.num_input_sf_pairs);
        const uint64_t map_row = kWorkspace.dispatch_urma_write_peer_owner
            ? (static_cast<uint64_t>(worker) * config.num_ranks + peer) * kWorkspace.dispatch_send_map_stride
            : worker_row;
        const auto& maps = first_block ? kWorkspace.dispatch_first_send_map : kWorkspace.dispatch_send_map;
        auto* map_base = maps.get_ptr(buffer, map_row);
        auto* send_map = map_base + (kWorkspace.dispatch_urma_merge_payload ? layout::kDispatchMapHeaderWords : 0);
        const uint32_t index_base = first_block ? kWorkspace.dispatch_batch_stride - destination.rows : 0;
        constexpr auto pack_full = kWorkspace.dispatch_urma_first_block ? kPackFull : kPullFull;
        constexpr auto pack_empty = kWorkspace.dispatch_urma_first_block ? kPackEmpty : kPullEmpty;
        uint32_t packed_rows = 0;
        uint64_t pull_cycles = 0;
        for (uint32_t local_idx = 0; local_idx < row_count; ++local_idx) {
            if (!has_target(local_idx, peer)) {
                asc_store_dev(send_map + local_idx, UINT32_MAX);
                continue;
            }
            asc_store_dev(send_map + local_idx, index_base + packed_rows);
            const uint64_t token_idx = worker + workers * local_idx;
            copy_gm_to_ub(ub_token, kWorkspace.input.acts.data.get_ptr(buffer, token_idx * config.hidden),
                          config.hidden, asc_load_l2_cache_mode::NOTALLOC_KEEP);
            copy_gm_to_ub(ub_scale.ptr(), kWorkspace.input.acts.sf.get_ptr(buffer, token_idx * config.num_input_sf_pairs),
                          1, config.num_input_sf_pairs, config.num_input_sf_pairs * sizeof(int16_t),
                          asc_load_l2_cache_mode::NOTALLOC_KEEP);
            notify<PIPE_MTE2, PIPE_MTE3>(pack_full);
            wait<PIPE_MTE2, PIPE_MTE3>(pack_full);
            copy_ub_to_gm(send_x + static_cast<uint64_t>(packed_rows) * config.hidden, ub_token.ptr(),
                          1, config.hidden, config.hidden, kWriteThroughShare);
            copy_ub_to_gm(send_sf + static_cast<uint64_t>(packed_rows) * config.num_input_sf_pairs, ub_scale.ptr(),
                          1, config.num_input_sf_pairs, config.num_input_sf_pairs * sizeof(int16_t), kWriteThroughShare);
            notify<PIPE_MTE3, PIPE_MTE2>(pack_empty);
            wait<PIPE_MTE3, PIPE_MTE2>(pack_empty);
            ++packed_rows;
            if constexpr (kWorkspace.dispatch_urma_first_block) {
                if (not first_block and packed_rows % 16 == 1) {
                    const uint64_t pull_begin = trace.now();
                    pull_first();
                    pull_cycles += trace.now() - pull_begin;
                }
            }
        }
        if constexpr (kWorkspace.dispatch_urma_merge_payload) {
            asc_store_dev(map_base, packed_rows);
            asc_store_dev(map_base + 1, row_count);
            const uint32_t map_words = layout::merged_dispatch_map_bytes(row_count) / sizeof(uint32_t);
            for (uint32_t idx = layout::kDispatchMapHeaderWords + row_count; idx < map_words; ++idx)
                asc_store_dev(map_base + idx, uint32_t{0});
        }
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
        asc_sync_data_barrier(DSB_DDR);
        trace.end(PhaseEvent::DispatchWritePack, pack_begin, worker, peer, packed_rows,
                  (pull_cycles << 1) | uint64_t{first_block});

        const auto dispatch = [&](uint32_t target) __aicore__ {
            if constexpr (kWorkspace.dispatch_urma_write_peer_owner) {
                publish(target, packed_rows, peer);
            } else {
                const auto peer_base = layout::SymBuffer::map(buffer, target, ub_offsets.ptr());
                const auto peer_retired = &kWorkspace.retired.get_ptr(peer_base)->epoch;
                comm::wait_until([&]() __aicore__ {
                    if (asc_load_dev(peer_retired) >= epoch - 1)
                        return true;
                    comm::backoff();
                    return false;
                }, [&]() __aicore__ {
                    __asc_aicore::printf("MegaMoE batched Dispatch retirement timeout: rank=%u peer=%u epoch=%llu\n",
                                         rank_idx, target, static_cast<unsigned long long>(epoch));
                });
                const uint32_t peer_slot = target < rank_idx ? target : target - 1;
                const uint64_t channel = asc_load_dev(sym_buffer.dispatch_batched_write_channels +
                                                      worker * (config.num_ranks - 1) + peer_slot);
                const uint64_t post_begin = trace.now();
                write_dispatch_batch<kWorkspace>(writer, channel, peer_base, rank_idx, core_idx, target,
                    worker, epoch, reinterpret_cast<__gm__ uint8_t*>(send_x), send_sf, send_map, packed_rows, row_count);
                if constexpr (kTrace) {
                    const uint64_t row_bytes = config.hidden + uint64_t{config.num_input_sf_pairs} * sizeof(int16_t);
                    const uint64_t bytes = packed_rows * row_bytes + uint64_t{row_count} * sizeof(uint32_t);
                    trace.end(PhaseEvent::DispatchWriteBatchPostDrain, post_begin, core_idx, target, bytes, worker);
                }
            }
        };
        dispatch(peer);
        for (uint32_t target = peer + 1; target < config.num_ranks; ++target) {
            if (same_rows(peer, target)) {
                dispatch(target);
                destinations[target].sent = true;
            }
        }
        if constexpr (kWorkspace.dispatch_urma_write_peer_owner)
            packed_row_start += packed_rows;
        if constexpr (kWorkspace.dispatch_urma_first_block) {
            if (not first_block)
                pull_first();
        }
    }
}

struct DispatchSendSlot {
    urma::TokenWriter::BatchTicket ticket;
    uint64_t bytes, trace_flags;
};

struct PriorityDispatchPeer {
    uint64_t channel = 0;
    uint64_t pack_offset = 0;
    uint64_t submitted_bytes = 0;
    uint64_t pending_offset = 0;
    uint64_t pending_bytes = 0;
    uint64_t pending_ready_offset = 0;
    uint32_t rank = 0;
    uint32_t pack_expert = 0;
    uint32_t pack_row = 0;
    uint32_t submitted_batches = 0;
    uint32_t pending_first = 0;
    uint32_t pending_last = 0;
    uint32_t pending_chunks = 0;
};

template <const auto& kWorkspace>
constexpr __aicore__ uint32_t get_expert_packer_count() {
    constexpr uint32_t available = kNumAICores - (kWorkspace.config.num_ranks - 1);
    return available < layout::kDispatchBatchWorkers ? available : layout::kDispatchBatchWorkers;
}

template <const auto& kWorkspace, bool kTwoRowPack = false, bool kTrace>
__aicore__ inline void pack_dispatch_expert_rows(
        __gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t peer, uint32_t expert, uint32_t route_start,
        uint32_t rows, uint64_t offset, uint64_t ready_stamp,
        const ub_ptr<float8_e4m3_t>& ub_token, const ub_ptr<int16_t>& ub_scale, PhaseTrace<kTrace>& trace) {
    constexpr auto& config = kWorkspace.config;
    constexpr uint32_t experts_per_rank = config.num_experts / config.num_ranks;
    constexpr auto pack_full = kWorkspace.dispatch_urma_interleave_pull ? kPackFull : kPullFull;
    constexpr auto pack_empty = kWorkspace.dispatch_urma_interleave_pull ? kPackEmpty : kPullEmpty;
    const uint32_t global_expert = peer * experts_per_rank + expert;
    const uint64_t pack_begin = trace.now();
    const auto packet = kWorkspace.dispatch_expert_send.get_ptr(buffer, uint64_t{peer} * kWorkspace.dispatch_expert_peer_bytes + offset);
    const auto map = reinterpret_cast<__gm__ uint32_t*>(packet);
    const uint64_t map_bytes = layout::merged_dispatch_map_bytes(rows);
    const auto x = reinterpret_cast<__gm__ float8_e4m3_t*>(packet + map_bytes);
    const auto sf = reinterpret_cast<__gm__ int16_t*>(x + uint64_t{rows} * config.hidden);
    const auto routes = kWorkspace.expert_token_topk_idx.get_ptr(
        buffer, uint64_t{global_expert} * config.num_src_slots_per_expert + route_start);
    if constexpr (kWorkspace.dispatch_urma_prioritize_epilogue) {
        // The header doubles as immutable GM storage for the SO stamp.
        asc_store_dev(reinterpret_cast<__gm__ uint64_t*>(packet), ready_stamp);
    } else {
        asc_store_dev(map, rows);
        asc_store_dev(map + 1, rows);
    }
    constexpr uint32_t kPackRows = kTwoRowPack ? kDispatchPackRowsPerSlot : 1;
    if constexpr (kTwoRowPack) {
        static_assert(kWorkspace.dispatch_urma_interleave_pull);
        // Borrow the receive rows and the adjacent dedicated pack row.
        // Their combined footprint leaves the Combine scratch unchanged.
        wait<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);
    }
    for (uint32_t row = 0; row < rows; row += kPackRows) {
        const uint32_t group_rows = min(kPackRows, rows - row);
        uint32_t slot = 0;
        if constexpr (kTwoRowPack) {
            slot = (row / kPackRows) % kDispatchPackSlots;
            if (row >= kDispatchPackSlots * kPackRows)
                wait<PIPE_MTE3, PIPE_MTE2>(pack_empty, slot);
        }
        const uint32_t ub_row = slot * kPackRows;
        for (uint32_t i = 0; i < group_rows; ++i) {
            const uint32_t route = asc_load_dev(routes + row + i);
            const uint32_t token = route / config.num_topk;
            if (token >= num_tokens)
                trap();
            asc_store_dev(map + layout::kDispatchMapHeaderWords + row + i, route);
            copy_gm_to_ub(ub_token[ub_row + i], kWorkspace.input.acts.data.get_ptr(buffer, uint64_t{token} * config.hidden),
                          config.hidden, asc_load_l2_cache_mode::NOTALLOC_KEEP);
            copy_gm_to_ub(ub_scale[ub_row + i].ptr(), kWorkspace.input.acts.sf.get_ptr(buffer, uint64_t{token} * config.num_input_sf_pairs),
                          1, config.num_input_sf_pairs, config.num_input_sf_pairs * sizeof(int16_t),
                          asc_load_l2_cache_mode::NOTALLOC_KEEP);
        }
        notify<PIPE_MTE2, PIPE_MTE3>(pack_full, slot);
        wait<PIPE_MTE2, PIPE_MTE3>(pack_full, slot);
        if constexpr (kTwoRowPack) {
            copy_ub_to_gm(x + uint64_t{row} * config.hidden, ub_token[ub_row],
                          group_rows, config.hidden, config.hidden, kWriteThroughShare);
            copy_ub_to_gm(sf + uint64_t{row} * config.num_input_sf_pairs, ub_scale[ub_row],
                          group_rows, config.num_input_sf_pairs, config.num_input_sf_pairs * sizeof(int16_t), kWriteThroughShare);
            // The next group can load into the other slot. Only publish
            // a slot-empty event if this loop will reuse that slot.
            if (row + kDispatchPackSlots * kPackRows < rows)
                notify<PIPE_MTE3, PIPE_MTE2>(pack_empty, slot);
        } else {
            copy_ub_to_gm(x + uint64_t{row} * config.hidden, ub_token.ptr(),
                          1, config.hidden, config.hidden, kWriteThroughShare);
            copy_ub_to_gm(sf + uint64_t{row} * config.num_input_sf_pairs, ub_scale.ptr(),
                          1, config.num_input_sf_pairs, config.num_input_sf_pairs * sizeof(int16_t), kWriteThroughShare);
            notify<PIPE_MTE3, PIPE_MTE2>(pack_empty);
            wait<PIPE_MTE3, PIPE_MTE2>(pack_empty);
        }
    }
    for (uint32_t idx = layout::kDispatchMapHeaderWords + rows; idx < map_bytes / sizeof(uint32_t); ++idx)
        asc_store_dev(map + idx, uint32_t{0});
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
    asc_sync_data_barrier(DSB_DDR);
    if constexpr (kTwoRowPack)
        notify<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);
    trace.end(PhaseEvent::DispatchWritePack, pack_begin, expert, peer, rows);
}

template <const auto& kWorkspace, bool kTrace>
__aicore__ inline uint32_t pack_dispatch_expert_segment(
        __gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t peer, uint32_t expert, uint64_t epoch, uint64_t& offset,
        const ub_ptr<float8_e4m3_t>& ub_token, const ub_ptr<int16_t>& ub_scale, PhaseTrace<kTrace>& trace) {
    constexpr auto& config = kWorkspace.config;
    constexpr uint32_t experts_per_rank = config.num_experts / config.num_ranks;
    const uint32_t global_expert = peer * experts_per_rank + expert;
    const auto info = kWorkspace.dispatch_expert_source.get_ptr(buffer, global_expert);
    asc_sync_data_barrier(DSB_DDR);
    const uint32_t rows = asc_load_dev(&info->rows);
    const uint64_t span = layout::dispatch_expert_segment_bytes(config.hidden, config.num_input_sf_pairs, rows);
    if (offset + span > kWorkspace.dispatch_expert_peer_bytes)
        trap();
    if (rows != 0)
        pack_dispatch_expert_rows<kWorkspace>(buffer, num_tokens, peer, expert, 0, rows, offset, 0, ub_token, ub_scale, trace);

    const uint64_t ready_begin = trace.now();
    const auto descriptor = kWorkspace.dispatch_expert_descriptors.get_ptr(buffer, global_expert);
    asc_store_dev(&descriptor->offset, offset);
    asc_store_dev(&descriptor->rows, rows);
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(&descriptor->ready_stamp, layout::dispatch_expert_stamp(epoch, expert + 1));
    if (rows != 0) {
        trace.end(PhaseEvent::DispatchWritePackReady, ready_begin, expert, peer, rows, 2);
    }
    offset += span;
    return rows;
}

template <const auto& kWorkspace, bool kTrace>
__aicore__ inline void post_priority_dispatch_chunks(urma::TokenWriter& writer, __gm__ uint8_t* buffer,
        uint32_t rank_idx, PriorityDispatchPeer& state, PhaseTrace<kTrace>& trace) {
    if (state.pending_chunks == 0)
        return;
    const uint64_t peer_offset = uint64_t{state.rank} * kWorkspace.dispatch_expert_peer_bytes;
    const uint64_t dst = kWorkspace.dispatch_expert_inbox.offset +
        uint64_t{rank_idx} * kWorkspace.dispatch_expert_peer_bytes + state.pending_offset;
    const uint64_t ready_dst = kWorkspace.dispatch_expert_inbox_ready.offset + uint64_t{rank_idx} * kL2SectorBytes;
    const auto payload = kWorkspace.dispatch_expert_send.get_ptr(buffer, peer_offset + state.pending_offset);
    const auto ready = reinterpret_cast<__gm__ const uint64_t*>(
        kWorkspace.dispatch_expert_send.get_ptr(buffer, peer_offset + state.pending_ready_offset));
    const uint64_t post_begin = trace.now();
    const int32_t status = writer.post_contiguous_batch(state.channel, dst, ready_dst, payload, state.pending_bytes, ready);
    if (status != 0) {
        __asc_aicore::printf("MegaMoE Dispatch chunk WRITE failed: rank=%u peer=%u first=%u last=%u status=%d\n",
                              rank_idx, state.rank, state.pending_first, state.pending_last, status);
        trap();
    }
    ++state.submitted_batches;
    if constexpr (kTrace) {
        const uint64_t bytes = state.pending_bytes + sizeof(uint64_t);
        state.submitted_bytes += bytes;
        trace.end(PhaseEvent::DispatchExpertChunkPost, post_begin, state.pending_first, state.rank,
                  bytes, (uint64_t{state.pending_chunks} << 32) | state.pending_last);
    }
    state.pending_chunks = 0;
    state.pending_bytes = 0;
}

template <const auto& kWorkspace, bool kTrace, typename Pull>
__aicore__ inline void pack_dispatch_expert_segments(
        __gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t rank_idx, uint32_t packer, uint64_t epoch,
        const ub_ptr<float8_e4m3_t>& ub_token, const ub_ptr<int16_t>& ub_scale,
        const Pull& submit_and_pull, PhaseTrace<kTrace>& trace) {
    constexpr auto& config = kWorkspace.config;
    constexpr uint32_t peers = config.num_ranks - 1;
    constexpr uint32_t packers = kWorkspace.dispatch_urma_interleave_pull ? peers : get_expert_packer_count<kWorkspace>();
    constexpr uint32_t experts_per_rank = config.num_experts / config.num_ranks;

    // Collect the routes for one destination at a time in the native expert
    // slot order. Each expert occupies one variable-length segment.
    for (uint32_t peer_slot = packer; peer_slot < peers; peer_slot += packers) {
        const uint32_t peer = peer_slot < rank_idx ? peer_slot : peer_slot + 1;
        uint64_t offset = 0;
        for (uint32_t expert = 0; expert < experts_per_rank; ++expert) {
            const uint32_t global_expert = peer * experts_per_rank + expert;
            const auto info = kWorkspace.dispatch_expert_source.get_ptr(buffer, global_expert);
            comm::wait_until([&]() __aicore__ {
                if (asc_load_dev(&info->epoch) == epoch)
                    return true;
                comm::backoff();
                return false;
            }, [&]() __aicore__ {
                __asc_aicore::printf("MegaMoE Dispatch segment metadata timeout: rank=%u expert=%u\n", rank_idx, global_expert);
            });
            if (pack_dispatch_expert_segment<kWorkspace>(buffer, num_tokens, peer, expert, epoch, offset, ub_token, ub_scale, trace) != 0) {
                if constexpr (kWorkspace.dispatch_urma_interleave_pull)
                    submit_and_pull(peer);
            }
        }
    }
}

template <const auto& kWorkspace, bool kTrace>
__aicore__ inline bool advance_peer_expert_segments(
        urma::TokenWriter& writer, __gm__ uint8_t* buffer, uint32_t rank_idx, uint32_t core_idx, uint32_t peer,
        const ub_ptr<int64_t>& ub_offsets, uint64_t epoch, uint64_t channel, uint32_t& next_expert,
        uint32_t& in_flight, uint64_t& in_flight_bytes, DispatchSendSlot* slot, uint32_t slot_idx, PhaseTrace<kTrace>& trace) {
    constexpr auto& config = kWorkspace.config;
    constexpr uint32_t experts_per_rank = config.num_experts / config.num_ranks;
    bool progressed = false;
    for (; next_expert < experts_per_rank; ++next_expert) {
        const auto descriptor = kWorkspace.dispatch_expert_descriptors.get_ptr(buffer, peer * experts_per_rank + next_expert);
        const uint64_t required = layout::dispatch_expert_stamp(epoch, next_expert + 1);
        if (asc_load_dev(&descriptor->ready_stamp) != required)
            return progressed;
        asc_sync_data_barrier(DSB_DDR);
        const uint32_t rows = asc_load_dev(&descriptor->rows);
        if (rows == 0) {
            progressed = true;
            continue;
        }
        const auto peer_base = layout::SymBuffer::map(buffer, peer, ub_offsets.ptr());
        if (asc_load_dev(&kWorkspace.retired.get_ptr(peer_base)->epoch) < epoch - 1)
            return progressed;
        const uint64_t offset = asc_load_dev(&descriptor->offset);
        const uint64_t map_bytes = layout::merged_dispatch_map_bytes(rows);
        const uint64_t x_bytes = uint64_t{rows} * config.hidden;
        const uint64_t scale_count = uint64_t{rows} * config.num_input_sf_pairs;
        const auto packet = kWorkspace.dispatch_expert_send.get_ptr(buffer, uint64_t{peer} * kWorkspace.dispatch_expert_peer_bytes + offset);
        const uint64_t dst = kWorkspace.dispatch_expert_inbox.offset + uint64_t{rank_idx} * kWorkspace.dispatch_expert_peer_bytes + offset;
        const uint64_t ready_dst = kWorkspace.dispatch_expert_inbox_ready.offset + uint64_t{rank_idx} * kL2SectorBytes;
        const uint64_t post_begin = trace.now();
        const int32_t status = writer.post_merged_batch(channel, dst, ready_dst, reinterpret_cast<__gm__ uint32_t*>(packet),
            map_bytes, packet + map_bytes, x_bytes, reinterpret_cast<__gm__ int16_t*>(packet + map_bytes + x_bytes),
            scale_count, &descriptor->ready_stamp);
        if (status != 0) {
            __asc_aicore::printf("MegaMoE expert Dispatch WRITE failed: rank=%u peer=%u expert=%u rows=%u status=%d\n",
                                  rank_idx, peer, next_expert, rows, status);
            trap();
        }
        ++in_flight;
        if constexpr (kWorkspace.dispatch_urma_reclaim_batches)
            slot->ticket = writer.batch_ticket(channel);
        if constexpr (kTrace) {
            const uint64_t bytes = x_bytes + scale_count * sizeof(int16_t) + map_bytes + sizeof(uint64_t);
            const uint64_t flags = uint64_t{next_expert} | (1ULL << 33) | (1ULL << 34) | (uint64_t{slot_idx} << 40);
            if constexpr (kWorkspace.dispatch_urma_reclaim_batches) {
                slot->bytes = bytes;
                slot->trace_flags = flags;
            } else {
                in_flight_bytes += bytes;
            }
            trace.end(PhaseEvent::DispatchWriteWindowPost, post_begin, core_idx, peer, bytes, flags);
        }
        ++next_expert;
        return true;
    }
    return progressed;
}

template <const auto& kWorkspace, bool kTrace>
__aicore__ inline bool advance_peer_dispatch(
        urma::TokenWriter& writer, __gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t rank_idx,
        uint32_t core_idx, const layout::SymBuffer& sym_buffer, const ub_ptr<int64_t>& ub_offsets,
        uint64_t epoch, bool first_block, uint32_t& pending_workers, uint64_t window_channel,
        __gm__ const uint64_t* ready_src, uint32_t& in_flight, uint64_t& in_flight_bytes,
        DispatchSendSlot* slot, uint32_t slot_idx,
        PhaseTrace<kTrace>& trace) {
    constexpr auto& config = kWorkspace.config;
    constexpr uint32_t workers = layout::kDispatchBatchWorkers;
    const uint32_t peer = core_idx < rank_idx ? core_idx : core_idx + 1;
    bool progressed = false;
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const uint32_t bit = 1U << worker;
        if ((pending_workers & bit) == 0)
            continue;
        const auto& descriptors = first_block ? kWorkspace.dispatch_first_descriptors : kWorkspace.dispatch_pack_descriptors;
        const auto descriptor = descriptors.get_ptr(buffer, worker * config.num_ranks + peer);
        if (asc_load_dev(&descriptor->epoch) != epoch)
            continue;
        asc_sync_data_barrier(DSB_DDR);
        const uint32_t rows = asc_load_dev(&descriptor->rows);
        if (rows == 0) {
            pending_workers &= ~bit;
            progressed = true;
            continue;
        }
        const auto peer_base = layout::SymBuffer::map(buffer, peer, ub_offsets.ptr());
        if (asc_load_dev(&kWorkspace.retired.get_ptr(peer_base)->epoch) < epoch - 1)
            return progressed;
        const uint64_t source_row = asc_load_dev(&descriptor->packed_row_start);
        const uint32_t map_peer = asc_load_dev(&descriptor->map_peer);
        const uint64_t map_row = (static_cast<uint64_t>(worker) * config.num_ranks + map_peer) *
            kWorkspace.dispatch_send_map_stride;
        const auto* x = kWorkspace.dispatch_send_x.get_ptr(buffer, source_row * config.hidden);
        const auto* sf = kWorkspace.dispatch_send_sf.get_ptr(buffer, source_row * config.num_input_sf_pairs);
        const auto& maps = first_block ? kWorkspace.dispatch_first_send_map : kWorkspace.dispatch_send_map;
        const auto* map = maps.get_ptr(buffer, map_row + (kWorkspace.dispatch_urma_merge_payload ? layout::kDispatchMapHeaderWords : 0));
        const uint64_t channel = kWorkspace.dispatch_urma_window > 0
            ? window_channel : asc_load_dev(sym_buffer.dispatch_batched_write_channels + core_idx);
        const uint32_t map_rows = ceil_div(num_tokens - worker, workers);
        const uint64_t post_begin = trace.now();
        write_dispatch_batch<kWorkspace>(writer, channel, peer_base, rank_idx, core_idx, peer, worker,
            epoch, reinterpret_cast<__gm__ const uint8_t*>(x), sf, map, rows, map_rows, ready_src, first_block);
        if constexpr (kWorkspace.dispatch_urma_window > 0) {
            if constexpr (kWorkspace.dispatch_urma_reclaim_batches)
                slot->ticket = writer.batch_ticket(channel);
            ++in_flight;
            if constexpr (kTrace) {
                const uint64_t row_bytes = uint64_t{config.hidden} + uint64_t{config.num_input_sf_pairs} * sizeof(int16_t);
                const uint64_t map_bytes = kWorkspace.dispatch_urma_merge_payload ? layout::merged_dispatch_map_bytes(map_rows)
                    : uint64_t{map_rows} * sizeof(uint32_t);
                const uint64_t bytes = rows * row_bytes + map_bytes + sizeof(uint64_t);
                const uint64_t flags = uint64_t{worker} | (uint64_t{first_block} << 32) |
                    (uint64_t{kWorkspace.dispatch_urma_merge_payload} << 33) | (uint64_t{slot_idx} << 40);
                if constexpr (kWorkspace.dispatch_urma_reclaim_batches) {
                    slot->bytes = bytes;
                    slot->trace_flags = flags;
                } else {
                    in_flight_bytes += bytes;
                }
                trace.end(PhaseEvent::DispatchWriteWindowPost, post_begin, core_idx, peer, bytes, flags);
            }
        } else if constexpr (kTrace) {
            const uint64_t row_bytes = config.hidden + uint64_t{config.num_input_sf_pairs} * sizeof(int16_t);
            const uint64_t bytes = rows * row_bytes + uint64_t{map_rows} * sizeof(uint32_t);
            trace.end(PhaseEvent::DispatchWriteBatchPostDrain, post_begin, core_idx, peer, bytes, worker);
        }
        pending_workers &= ~bit;
        return true;
    }
    return progressed;
}

// AIV1: epilogue, dispatch, and combine
template <const auto& kWorkspace, bool kLowLatency, bool kRMSNorm, bool kTrace, typename rmsnorm_type>
__aicore__ inline void aiv1_epilogue_comm(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                          uint32_t num_tokens, uint32_t rank_idx,
                                          CombineReduceState<kWorkspace>& reduce,
                                          float activation_clamp, uint32_t core_idx, const layout::SymBuffer& sym_buffer,
                                          __gm__ rmsnorm_type* rms_weight, float rms_eps, PhaseTrace<kTrace>& trace) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr bool kHasSharedExperts = kConfig.num_shared_experts > 0;
    constexpr uint32_t num_first_wave_blocks = ceil_div(kNumAICores, kConfig.get_num_linear1_n_blocks());
    constexpr uint32_t experts_per_rank = kConfig.num_experts / kConfig.num_ranks;
    const bool priority_owner = kWorkspace.dispatch_urma_prioritize_epilogue and core_idx < kConfig.num_ranks - 1;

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
    // URMA scratch        1  optional batched Dispatch workspace
    // Push tokens         3  H * 2
    // Early reduce        2  Remaining UB, rounded down to whole vectors
    // Without early reduction, push expands into available UB up to kNumPushStages
    // Peer offsets and push tokens start at 32-byte boundaries
    // Final reduce reuses UB from offset 0 after MTE3 stores complete
    constexpr ub_ptr<bfloat16_t> ub_accum(STORE_BLOCK_M, BLOCK_N);
    constexpr ub_ptr<float> ub_route_weights(1, STORE_BLOCK_M, ub_accum.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> ub_output_sf(kNumOutputSFPairs, STORE_BLOCK_M, ub_route_weights.offset(1));

    constexpr bool kCanPackTwoRows = kWorkspace.dispatch_urma_prioritize_epilogue and
        kConfig.num_ranks == 2 * kNumAICores and
        (kConfig.num_input_sf_pairs * sizeof(int16_t)) % kNumUBAlignmentBytes == 0;
    constexpr uint32_t kPullUbRows = kNumPullStages + (kCanPackTwoRows ? 1 : 0);
    static_assert(not kCanPackTwoRows or kPullUbRows == kDispatchPackRowsPerSlot * kDispatchPackSlots);
    constexpr ub_ptr<float8_e4m3_t> ub_pull_token(1, kConfig.hidden, ub_output_sf.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> ub_pull_sf(1, aligned(kConfig.num_input_sf_pairs * sizeof(int16_t), kNumUBAlignmentBytes) / sizeof(int16_t),
                                         ub_pull_token.offset(kPullUbRows));

    constexpr ub_ptr<int64_t> ub_offsets(1, kConfig.num_ranks, aligned(ub_pull_sf.offset(kPullUbRows), kNumUBAlignmentBytes));

    // Progress stays separate; push and early reduction share only the optional stages
    constexpr ub_ptr<uint32_t> ub_progress_delta(1, kNumUBAlignmentBytes / sizeof(uint32_t), aligned(ub_offsets.offset(1), kNumUBAlignmentBytes));
    constexpr uint32_t writer_workspace = ub_progress_delta.offset(1);
    constexpr uint32_t comm_workspace_end = writer_workspace +
        (kWorkspace.dispatch_urma_write_batched ? urma::kDispatchWriteWorkspaceBytes : 0);
    constexpr auto priority_pack_token = kCanPackTwoRows ? ub_pull_token[kNumPullStages] :
        ub_ptr<float8_e4m3_t>(1, kConfig.hidden, comm_workspace_end);
    constexpr auto priority_pack_sf = kCanPackTwoRows ? ub_pull_sf[kNumPullStages] :
        ub_ptr<int16_t>(1, ub_pull_sf.shape_n, priority_pack_token.offset(1));
    constexpr uint32_t push_workspace = kWorkspace.dispatch_urma_prioritize_epilogue and not kCanPackTwoRows
        ? priority_pack_sf.offset(1) : comm_workspace_end;
    constexpr ub_ptr<bfloat16_t> ub_push_token(1, kConfig.hidden, push_workspace);
    constexpr ub_ptr<uint64_t> ub_ready_sentinel(1, kDataBlockBytes / sizeof(uint64_t), UBSizeBytes - (kLowLatency ? kDataBlockBytes : 0));
    static_assert(ub_push_token.offset(kNumPushStagesWithEarlyReduce) <= ub_ready_sentinel.addr, "AIV1 push UB overflow");
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kWorkspace, kRMSNorm, rmsnorm_type>(ub_push_token.offset(kNumPushStagesWithEarlyReduce));
    if constexpr (not kLowLatency and kRMSNorm)
        static_assert(ub_reduce_inputs.addr + kConfig.hidden * (2 * sizeof(rmsnorm_type)) + sizeof(vector_float) <= UBSizeBytes);
    constexpr uint32_t num_push_stages_in_ub = (ub_ready_sentinel.addr - ub_push_token.addr) / ub_push_token.size_per_stage();
    constexpr uint32_t num_push_stages =
#if DEEP_GEMM_COMBINE_TILEXR
        3;
#else
        kLowLatency ? (num_push_stages_in_ub < kNumPushStages ? num_push_stages_in_ub : kNumPushStages) : kNumPushStagesWithEarlyReduce;
#endif

    static_assert(kLowLatency or (ub_reduce_inputs.offset(kNumReduceStages) <= UBSizeBytes and ub_reduce_inputs.shape_n > 0), "AIV1 UB overflow");

    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0;

    notify_intra_block<PIPE_MTE3, 1, kNumEpilogueStages>(kLinear1Empty);
    notify_intra_block<PIPE_S, 1, kNumEpilogueStages>(kLinear2Empty);
    notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
    if constexpr (not kWorkspace.dispatch_urma_write_batched)
        notify<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);

    const auto routed_output = kWorkspace.routed.output.get_ptr(buffer);

#if DEEP_GEMM_COMBINE_TILEXR
    // 沿用PR2 URMA v0的batch/overlap和发送窗口，底层队列由TileXR持有。
    static_assert(kLowLatency);
    constexpr uint32_t state_addr = aligned(ub_push_token.offset(num_push_stages), uint32_t{32});
    constexpr uint32_t wqe_addr = aligned(state_addr + uint32_t{sizeof(tilexr_combine::State)}, uint32_t{64});
    static_assert(wqe_addr + tilexr_combine::kBatchRows * tilexr_combine::kWqeBytes <= ub_ready_sentinel.addr);
    auto jetty_state = reinterpret_cast<__ubuf__ tilexr_combine::State*>(uint64_t{state_addr});
    tilexr_combine::Jetty jetty(jetty_state, reinterpret_cast<__ubuf__ uint8_t*>(uint64_t{wqe_addr}),
        reinterpret_cast<__gm__ TileXRChannel*>(sym_buffer.combine_urma_channels), rank_idx, core_idx);
    const uint32_t batch_rows = num_tokens > 256 ? 32u : tilexr_combine::kBatchRows;
    const uint32_t overlap_rows = num_tokens <= 128 ? 1u : (num_tokens <= 256 ? 4u : 16u);
    const uint32_t initial_urma_head = jetty_state->head;
    const auto retire_urma = [&]() __aicore__ {
        comm::wait_until([&]() __aicore__ { return jetty.poll() == jetty_state->completions; },
                         [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
        jetty_state->start_head = jetty_state->head;
    };
    const auto submit_urma = [&]() __aicore__ {
        if (jetty.num_written_wqes == 0) return;
        jetty.checkpoint_last_write();
        jetty.flush_stage();
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
        jetty.commit();
    };
#endif

    uint32_t num_routed_m_blocks = 0;  // Routed pool only; shared blocks are separate
    bool metadata_ready = false;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

    for (uint32_t i = 0; i < ub_progress_delta.shape_n; ++ i)
        ub_progress_delta.ptr()[i] = i == 0;
    if constexpr (kLowLatency)
        ub_ready_sentinel.ptr()[0] = ~uint64_t{0};
    asc_sync_data_barrier(DSB_UB);
    copy_gm_to_ub(ub_offsets.template ptr<uint8_t>(), reinterpret_cast<__gm__ uint8_t*>(sym_buffer.offsets), 1, kConfig.num_ranks * sizeof(int64_t), kConfig.num_ranks * sizeof(int64_t));
    notify<PIPE_MTE2, PIPE_S>(kPeerOffsetsFull);
    wait<PIPE_MTE2, PIPE_S>(kPeerOffsetsFull);

    uint64_t dispatch_epoch = 0;
    if constexpr (kWorkspace.dispatch_urma_write_batched)
        dispatch_epoch = asc_load_dev(&kWorkspace.retired.get_ptr(buffer)->epoch) + 1;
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
    constexpr bool kBalancedSourceRows = kLowLatency and kWorkspace.dispatch_urma_prioritize_epilogue;
    constexpr uint32_t expert_stamp_bits = kWorkspace.dispatch_urma_prioritize_epilogue
        ? layout::kDispatchExpertChunkStampBits : layout::kDispatchExpertStampBits;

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
        uint32_t expert_m_begin = 0;
        uint32_t max_src_count = 0;
        bool uniform_src_counts = false;
        uint32_t src_counts[kBalancedSourceRows ? kConfig.num_ranks : 1];
        uint32_t segment_prefix_experts = 0;
        uint64_t segment_offsets[kWorkspace.dispatch_urma_expert_segments ? kConfig.num_ranks : 1]{};
        uint64_t inbox_wait_begin = 0;
    };
    DispatchPullState pull{.m_idx_in_block = core_idx};

    struct DispatchPullRound {
        uint32_t rows = 0;
        bool complete = false;
    };

    // Burst the initial routed pull in low-latency mode
    const auto advance_dispatch_pull = [&]() __aicore__ -> DispatchPullRound {
        constexpr bool kPeerOwner = kWorkspace.dispatch_urma_write_peer_owner;
        DispatchPullRound round;
        if constexpr (not kRunDispatch) {
            if (metadata_ready) pull.pool_block_idx = num_routed_m_blocks;
            return round;
        }
        // Keep the current block's prefix across retries before its first row arrives.
        if (pull.m_idx_in_block == core_idx and (not kPeerOwner or pull.valid_m == 0)) {
            // Reuse input rows after all Linear1 N-blocks finish
            if (pull.pool_block_idx >= kConfig.get_num_ring_blocks() and
                    not comm::is_block_ready<kWorkspace>(buffer, layout::kLinear1Ready,
                                                        num_shared_m_blocks + pull.pool_block_idx - kConfig.get_num_ring_blocks(),
                                                        kConfig.get_num_linear1_n_blocks()))
                return round;

            uint32_t expert_m_begin;
            pull.valid_m = pull.expert.advance_to(buffer, pull.pool_block_idx, &expert_m_begin, not metadata_ready);
            if (pull.valid_m == 0)
                return round;
            pull.expert_m_begin = expert_m_begin;
            if (expert_m_begin == 0) {
                pull.src_m_end = kWorkspace.expert_src_m_end.get_ptr(buffer, pull.expert.local_expert_idx * kConfig.src_m_end_gm_stride);
                // Invalidate only this ready prefix row.
                for (uint32_t src_rank_idx = 0; src_rank_idx < kConfig.num_ranks; src_rank_idx += kDCacheLineBytes / sizeof(uint32_t))
                    __asc_aicore::asc_dcci_single(pull.src_m_end + src_rank_idx);
                if constexpr (kBalancedSourceRows) {
                    // Confirm the uniform hint against the published prefix before
                    // assuming that every source has a row in every round.
                    const uint32_t rows_per_source = pull.expert.num_expert_tokens / kConfig.num_ranks;
                    pull.uniform_src_counts = pull.expert.num_expert_tokens == rows_per_source * kConfig.num_ranks and
                        asc_load_dev(kWorkspace.expert_uniform_src_counts.get_ptr(buffer, pull.expert.local_expert_idx)) != 0;
                    uint32_t previous = 0;
                    pull.max_src_count = 0;
                    for (uint32_t source = 0; source < kConfig.num_ranks; ++source) {
                        const uint32_t end = pull.src_m_end[source];
                        const uint32_t rows = end - previous;
                        pull.src_counts[source] = rows;
                        pull.max_src_count = max(pull.max_src_count, rows);
                        pull.uniform_src_counts &= rows == rows_per_source;
                        previous = end;
                    }
                } else {
                    pull.src_m_stride = asc_load_dev(kWorkspace.expert_src_m_stride.get_ptr(buffer, pull.expert.local_expert_idx));
                    pull.src_m_step = kNumAICores * pull.src_m_stride % pull.expert.num_expert_tokens;
                }
                if constexpr (kWorkspace.dispatch_urma_expert_segments) {
                    constexpr uint32_t local_experts = kConfig.num_experts / kConfig.num_ranks;
                    // The cursor has gated the counts for all preceding experts, including empty ones.
                    while (pull.segment_prefix_experts < pull.expert.local_expert_idx) {
                        for (uint32_t source = 0; source < kConfig.num_ranks; ++source) {
                            const uint32_t rows = asc_load_dev(kWorkspace.expert_recv_stats.get_ptr(
                                buffer, source * local_experts + pull.segment_prefix_experts));
                            if constexpr (kWorkspace.dispatch_urma_prioritize_epilogue)
                                pull.segment_offsets[source] += layout::dispatch_expert_chunks_bytes(
                                    kConfig.hidden, kConfig.num_input_sf_pairs, rows);
                            else
                                pull.segment_offsets[source] += layout::dispatch_expert_segment_bytes(
                                    kConfig.hidden, kConfig.num_input_sf_pairs, rows);
                        }
                        ++pull.segment_prefix_experts;
                    }
                }
            }
            if constexpr (not kBalancedSourceRows) {
                pull.src_m_idx = static_cast<uint64_t>(expert_m_begin + core_idx) * pull.src_m_stride % pull.expert.num_expert_tokens;
                if (pull.src_rank_idx != 0 and pull.src_m_idx < pull.src_m_end[pull.src_rank_idx - 1])
                    pull.src_rank_idx = 0;
            }
        }

        for (uint32_t step_idx = 0; step_idx < (kLowLatency ? ceil_div(BLOCK_M, kNumAICores) : kNumCommRowsPerStep) and pull.m_idx_in_block < pull.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = pull.m_idx_in_block;
            const uint32_t stage_idx = pull.stage_idx;
            const uint64_t pool_m_idx = static_cast<uint64_t>(pull.pool_block_idx) * BLOCK_M + m_idx_in_block;
            const uint64_t ring_m_idx = kConfig.get_ring_m_idx(pull.pool_block_idx, m_idx_in_block);
            uint32_t src_rank_idx, src_slot_idx;
            if constexpr (kBalancedSourceRows) {
                const uint32_t row = pull.expert_m_begin + m_idx_in_block;
                const auto source = pull.uniform_src_counts
                    ? layout::DispatchSourceRow{row % kConfig.num_ranks, row / kConfig.num_ranks}
                    : layout::dispatch_source_round_row(pull.src_counts, kConfig.num_ranks, pull.max_src_count, row);
                if (source.rank >= kConfig.num_ranks)
                    trap();
                src_rank_idx = source.rank;
                src_slot_idx = source.slot;
            } else {
                src_rank_idx = pull.src_rank_idx;
                while (pull.src_m_idx >= pull.src_m_end[src_rank_idx])
                    ++src_rank_idx;
                src_slot_idx = pull.src_m_idx - (src_rank_idx == 0 ? 0 : pull.src_m_end[src_rank_idx - 1]);
            }

            const auto advance_row = [&]() __aicore__ {
                pull.m_idx_in_block += kNumAICores;
                pull.stage_idx = (stage_idx + 1) % kNumPullStages;
                if constexpr (not kBalancedSourceRows) {
                    pull.src_rank_idx = src_rank_idx;
                    pull.src_m_idx += pull.src_m_step;
                    if (pull.src_m_idx >= pull.expert.num_expert_tokens) {
                        pull.src_m_idx -= pull.expert.num_expert_tokens;
                        pull.src_rank_idx = 0;
                    }
                }
            };
            const auto remote_base = layout::SymBuffer::map(buffer, src_rank_idx, ub_offsets.ptr());

            // Resolve the source token
            if constexpr (not kPeerOwner) {
                advance_row();
                wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
            }
            __gm__ uint64_t* metadata_ptr = nullptr;
            uint64_t token_metadata = 0;
            uint64_t record_begin = 0, record_end = 0;
            const bool trace_first_wave = (kTrace or PhaseTrace<kTrace>::kTimer) and kLowLatency and pull.pool_block_idx < num_first_wave_blocks;
            if constexpr (kLowLatency) {
                metadata_ptr = kWorkspace.fast_src_metadata.get_ptr(buffer,
                    kConfig.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx, src_slot_idx, layout::kNumFastSrcSlotsPerExpert));
                if (trace_first_wave)
                    record_begin = trace.now();
                if constexpr (kPeerOwner) {
                    token_metadata = asc_load_dev(metadata_ptr);
                    if ((token_metadata & layout::kRecordArrivalBit) == 0)
                        return round;
                    if (trace_first_wave)
                        record_end = trace.now();
                } else {
                    comm::wait_until([&]() __aicore__ {
                        if (((token_metadata = asc_load_dev(metadata_ptr)) & layout::kRecordArrivalBit) != 0)
                            return true;
                        comm::backoff();
                        return false;
                    }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
                    if (trace_first_wave)
                        trace.end(PhaseEvent::DispatchRecordWait, record_begin, pull.pool_block_idx,
                                  pull.expert.local_expert_idx, src_rank_idx);
                    asc_store_dev(metadata_ptr, uint64_t{0});
                }
                token_metadata &= ~uint64_t{layout::kRecordArrivalBit};
            } else {
                token_metadata = asc_load_dev(kWorkspace.src_token_metadata.get_ptr(buffer,
                    kConfig.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx, src_slot_idx)));
            }
            const uint32_t token_topk_idx = static_cast<uint32_t>(token_metadata);
            const uint32_t src_token_idx = token_topk_idx / kConfig.num_topk;

            // Pull token data and scales
            const uint64_t pull_begin = trace.now();
            auto* token_src = kWorkspace.input.acts.data.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.hidden);
            auto* scale_src = kWorkspace.input.acts.sf.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.num_input_sf_pairs);
            auto token_cache = kLowLatency ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
            auto scale_cache = kLowLatency ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
            const bool remote_input = src_rank_idx != rank_idx;
            // Block zero can use the same original input as pure MTE after
            // its route record arrives. The sender still fills the URMA inbox.
            const bool first_block_mte = kWorkspace.dispatch_urma_first_block_mte and pull.pool_block_idx == 0;
            if constexpr (kWorkspace.dispatch_urma_expert_segments) {
                if (remote_input and not first_block_mte) {
                    const uint32_t expert = pull.expert.local_expert_idx;
                    uint32_t required_prefix = expert + 1;
                    uint32_t packet_row = src_slot_idx;
                    const uint32_t src_begin = src_rank_idx == 0 ? 0 : pull.src_m_end[src_rank_idx - 1];
                    uint32_t rows = pull.src_m_end[src_rank_idx] - src_begin;
                    uint64_t offset = uint64_t{src_rank_idx} * kWorkspace.dispatch_expert_peer_bytes + pull.segment_offsets[src_rank_idx];
                    if constexpr (kWorkspace.dispatch_urma_prioritize_epilogue) {
                        constexpr uint32_t chunk_rows = layout::kDispatchExpertChunkRows;
                        constexpr uint64_t full_chunk_bytes = layout::dispatch_expert_segment_bytes(
                            kConfig.hidden, kConfig.num_input_sf_pairs, chunk_rows);
                        required_prefix = layout::dispatch_expert_chunk_ordinal(expert, src_slot_idx);
                        offset += src_slot_idx / chunk_rows * full_chunk_bytes;
                        packet_row = src_slot_idx % chunk_rows;
                        rows = min(rows - (src_slot_idx - packet_row), chunk_rows);
                    }
                    const uint64_t required = (dispatch_epoch << expert_stamp_bits) | required_prefix;
                    const uint64_t ready = asc_load_dev(kWorkspace.dispatch_expert_inbox_ready.get_ptr(buffer, src_rank_idx));
                    if (ready >> expert_stamp_bits != dispatch_epoch or ready < required) {
                        if constexpr (kTrace) {
                            if (pull.inbox_wait_begin == 0)
                                pull.inbox_wait_begin = pull_begin;
                        }
                        return round;
                    }
                    asc_sync_data_barrier(DSB_DDR);
                    if constexpr (kTrace) {
                        if (pull.inbox_wait_begin != 0) {
                            trace.end(PhaseEvent::DispatchWriteInboxWait, pull.inbox_wait_begin,
                                      pull.pool_block_idx, src_rank_idx, expert, required_prefix);
                            pull.inbox_wait_begin = 0;
                        }
                    }
                    const auto packet = kWorkspace.dispatch_expert_inbox.get_ptr(buffer, offset);
                    const auto map = reinterpret_cast<__gm__ uint32_t*>(packet);
                    if (asc_load_dev(map + layout::kDispatchMapHeaderWords + packet_row) != token_topk_idx) {
                        __asc_aicore::printf("MegaMoE expert Dispatch index mismatch: rank=%u source=%u expert=%u slot=%u\n",
                                              rank_idx, src_rank_idx, expert, src_slot_idx);
                        trap();
                    }
                    const auto acts = packet + layout::merged_dispatch_map_bytes(rows);
                    token_src = reinterpret_cast<__gm__ float8_e4m3_t*>(acts) + uint64_t{packet_row} * kConfig.hidden;
                    scale_src = reinterpret_cast<__gm__ int16_t*>(acts + uint64_t{rows} * kConfig.hidden) +
                        uint64_t{packet_row} * kConfig.num_input_sf_pairs;
                    token_cache = scale_cache = asc_load_l2_cache_mode::NOTALLOC_DROP;
                }
            } else if constexpr (kWorkspace.dispatch_urma_write_batched) {
                if (remote_input and not first_block_mte) {
                    constexpr uint32_t workers = layout::kDispatchBatchWorkers;
                    const uint32_t worker = src_token_idx % workers;
                    const uint64_t ready_idx = static_cast<uint64_t>(src_rank_idx) * kNumAICores + worker;
                    const uint64_t worker_row = static_cast<uint64_t>(src_rank_idx) * kWorkspace.dispatch_inbox_rows_per_source +
                        worker * kWorkspace.dispatch_batch_stride;
                    const uint64_t map_idx = worker_row + src_token_idx / workers;
                    const auto begin_inbox_wait = [&]() __aicore__ {
                        if constexpr (kTrace) {
                            if (pull.inbox_wait_begin == 0)
                                pull.inbox_wait_begin = pull_begin;
                        }
                    };
                    uint32_t packed_idx = UINT32_MAX;
                    if constexpr (kWorkspace.dispatch_urma_first_block) {
                        if (pull.pool_block_idx != 0 and
                            asc_load_dev(kWorkspace.dispatch_inbox_ready.get_ptr(buffer, ready_idx)) == dispatch_epoch) {
                            asc_sync_data_barrier(DSB_DDR);
                            packed_idx = asc_load_dev(kWorkspace.dispatch_inbox_map.get_ptr(buffer, map_idx));
                        }
                        if (packed_idx == UINT32_MAX) {
                            if (asc_load_dev(kWorkspace.dispatch_first_inbox_ready.get_ptr(buffer, ready_idx)) != dispatch_epoch) {
                                begin_inbox_wait();
                                return round;
                            }
                            asc_sync_data_barrier(DSB_DDR);
                            packed_idx = asc_load_dev(kWorkspace.dispatch_first_inbox_map.get_ptr(buffer, map_idx));
                            if (packed_idx == UINT32_MAX) {
                                begin_inbox_wait();
                                return round;
                            }
                        }
                    } else {
                        const auto ready = kWorkspace.dispatch_inbox_ready.get_ptr(buffer, ready_idx);
                        if constexpr (kPeerOwner) {
                            if (asc_load_dev(ready) != dispatch_epoch) {
                                begin_inbox_wait();
                                return round;
                            }
                        } else {
                            begin_inbox_wait();
                            comm::wait_until([&]() __aicore__ {
                                if (asc_load_dev(ready) == dispatch_epoch)
                                    return true;
                                comm::backoff();
                                return false;
                            }, [&]() __aicore__ {
                                __asc_aicore::printf("MegaMoE batched Dispatch inbox timeout: rank=%u source=%u token=%u epoch=%llu\n",
                                                     rank_idx, src_rank_idx, src_token_idx,
                                                     static_cast<unsigned long long>(dispatch_epoch));
                            });
                        }
                        asc_sync_data_barrier(DSB_DDR);
                        if constexpr (not kWorkspace.dispatch_urma_merge_payload)
                            packed_idx = asc_load_dev(kWorkspace.dispatch_inbox_map.get_ptr(buffer, map_idx));
                    }
                    if constexpr (kTrace) {
                        if (pull.inbox_wait_begin != 0) {
                            trace.end(PhaseEvent::DispatchWriteInboxWait, pull.inbox_wait_begin,
                                      pull.pool_block_idx, src_rank_idx, worker);
                            pull.inbox_wait_begin = 0;
                        }
                    }
                    if constexpr (kWorkspace.dispatch_urma_merge_payload) {
                        const auto packet = buffer + kWorkspace.dispatch_merged_offset(src_rank_idx, worker);
                        const auto header = reinterpret_cast<__gm__ uint32_t*>(packet);
                        const uint32_t packed_rows = asc_load_dev(header);
                        const uint32_t map_rows = asc_load_dev(header + 1);
                        const uint32_t map_index = src_token_idx / workers;
                        if (map_rows > kWorkspace.dispatch_batch_stride or packed_rows > map_rows or map_index >= map_rows) {
                            __asc_aicore::printf("MegaMoE merged Dispatch invalid header: rank=%u source=%u rows=%u map=%u token=%u\n",
                                                rank_idx, src_rank_idx, packed_rows, map_rows, src_token_idx);
                            trap();
                        }
                        packed_idx = asc_load_dev(header + layout::kDispatchMapHeaderWords + map_index);
                        if (packed_idx >= packed_rows) {
                            __asc_aicore::printf("MegaMoE merged Dispatch invalid packed row: rank=%u source=%u token=%u row=%u\n",
                                                rank_idx, src_rank_idx, src_token_idx, packed_idx);
                            trap();
                        }
                        const auto acts = packet + layout::merged_dispatch_map_bytes(map_rows);
                        token_src = reinterpret_cast<__gm__ float8_e4m3_t*>(acts) + uint64_t{packed_idx} * kConfig.hidden;
                        scale_src = reinterpret_cast<__gm__ int16_t*>(acts + uint64_t{packed_rows} * kConfig.hidden) +
                            uint64_t{packed_idx} * kConfig.num_input_sf_pairs;
                    } else {
                        if (packed_idx >= kWorkspace.dispatch_batch_stride) {
                            __asc_aicore::printf("MegaMoE batched Dispatch invalid row: rank=%u source=%u token=%u row=%u\n",
                                                 rank_idx, src_rank_idx, src_token_idx, packed_idx);
                            trap();
                        }
                        const uint64_t row = worker_row + packed_idx;
                        token_src = kWorkspace.dispatch_inbox_x.get_ptr(buffer, row * kConfig.hidden);
                        scale_src = kWorkspace.dispatch_inbox_sf.get_ptr(buffer, row * kConfig.num_input_sf_pairs);
                    }
                    token_cache = scale_cache = asc_load_l2_cache_mode::NOTALLOC_DROP;
                }
            }
            if constexpr (kPeerOwner) {
                advance_row();
                wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
                if (trace_first_wave)
                    trace.record(PhaseEvent::DispatchRecordWait, record_begin, record_end, pull.pool_block_idx,
                                 pull.expert.local_expert_idx, src_rank_idx);
                if constexpr (kLowLatency)
                    asc_store_dev(metadata_ptr, uint64_t{0});
            }
            const bool direct_first_x = kWorkspace.dispatch_urma_direct_first_x and pull.pool_block_idx == 0;
            const bool trace_remote_mte = kTrace and first_block_mte and remote_input;
            const uint64_t mte_begin = trace_remote_mte ? trace.now() : 0;
            if (direct_first_x) {
                // For block zero the AIC reads this local input or inbox
                // address directly. Its lifetime is covered by rank retirement.
                asc_store_dev(kWorkspace.first_gmm1_x_rows.get_ptr(buffer, m_idx_in_block),
                              static_cast<uint64_t>(reinterpret_cast<uintptr_t>(token_src)));
            } else {
                copy_gm_to_ub(ub_pull_token[stage_idx], token_src, kConfig.hidden, token_cache);
            }
            copy_gm_to_ub(ub_pull_sf[stage_idx].ptr(), scale_src, 1, kConfig.num_input_sf_pairs,
                          kConfig.num_input_sf_pairs * sizeof(int16_t), scale_cache);
            notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);

            // Stage routed inputs
            wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
            if (not direct_first_x)
                copy_ub_to_gm(kWorkspace.routed.l1_acts.data.get_ptr(buffer, ring_m_idx * kConfig.hidden),
                              ub_pull_token[stage_idx].ptr(), 1, kConfig.hidden,
                              kConfig.hidden, kWriteThroughShare);
            copy_ub_to_gm(kWorkspace.routed.l1_acts.sf.get_ptr(buffer, ring_m_idx * kConfig.num_input_sf_pairs),
                          ub_pull_sf[stage_idx].ptr(), 1, kConfig.num_input_sf_pairs,
                          kConfig.num_input_sf_pairs * sizeof(int16_t), kWriteThroughShare);
            notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);

            const uint64_t combine_m_idx = kConfig.get_combine_m_idx(token_topk_idx % kConfig.num_topk, src_token_idx);

            // Copy route weights as FP32 bits while DMA runs
            asc_store_dev(kWorkspace.routed.topk_weights.template get_ptr<uint32_t>(buffer, pool_m_idx), static_cast<uint32_t>(token_metadata >> 32));
            // Source metadata: rank [31:24], combine M [23:0]
            asc_store_dev(kWorkspace.routed.src_metadata.get_ptr(buffer, pool_m_idx), static_cast<uint32_t>(combine_m_idx) | (src_rank_idx << 24));
            if constexpr (kWorkspace.dispatch_urma_prioritize_epilogue)
                ++round.rows;
            const uint64_t issue_end = trace.now();
            uint64_t row_trace = 0;
            if constexpr (kTrace and kBalancedSourceRows) {
                // Keep the physical input order verifiable across independent AIV clocks.
                row_trace = (3ULL << 62) | (uint64_t{src_rank_idx} << 32) | (uint64_t{src_slot_idx} << 16) | m_idx_in_block;
            }
            trace.record(PhaseEvent::DispatchIssue, pull_begin, issue_end,
                         pull.pool_block_idx, pull.expert.local_expert_idx, 1, row_trace);
            if (trace_remote_mte) {
                constexpr uint64_t row_bytes = kConfig.hidden + uint64_t{kConfig.num_input_sf_pairs} * sizeof(int16_t);
                trace.record(PhaseEvent::DispatchFirstBlockMteRead, mte_begin, issue_end,
                             pull.pool_block_idx, src_rank_idx, row_bytes, src_token_idx);
            }
        }

        if (pull.m_idx_in_block >= pull.valid_m) {
            const uint64_t sync_begin = trace.now();
            publish_block_progress(layout::kDispatched, num_shared_m_blocks + pull.pool_block_idx);
            if constexpr (not kRunGmm) {
                if (core_idx < kConfig.get_num_linear1_n_blocks())
                    publish_block_progress(layout::kLinear1Ready, num_shared_m_blocks + pull.pool_block_idx);
                if (core_idx < kConfig.get_num_linear2_n_blocks())
                    publish_block_progress(layout::kLinear2Ready, num_shared_m_blocks + pull.pool_block_idx);
            }
            trace.end(PhaseEvent::DispatchSync, sync_begin, pull.pool_block_idx, pull.expert.local_expert_idx, 1);
            ++ pull.pool_block_idx;
            pull.m_idx_in_block = core_idx;
            if constexpr (kPeerOwner)
                pull.valid_m = 0;
        }
        round.complete = true;
        return round;
    };

    if constexpr (kRunDispatch and kWorkspace.dispatch_urma_write_batched) {
        constexpr uint32_t workers = layout::kDispatchBatchWorkers;
        const auto pull_first = [&]() __aicore__ {
            if constexpr (kWorkspace.dispatch_urma_first_block) {
                if (pull.pool_block_idx == 0)
                    advance_dispatch_pull();
            }
        };
        if constexpr (kWorkspace.dispatch_urma_first_block or kWorkspace.dispatch_urma_interleave_pull)
            notify<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);
        if constexpr (kWorkspace.dispatch_urma_expert_segments) {
            constexpr uint32_t owners = kConfig.num_ranks - 1;
            if (dispatch_epoch > (UINT64_MAX >> expert_stamp_bits))
                trap();
            if constexpr (not kWorkspace.dispatch_urma_interleave_pull) {
                if (core_idx >= owners and core_idx - owners < get_expert_packer_count<kWorkspace>()) {
                    const auto no_submit = [](uint32_t) __aicore__ {};
                    pack_dispatch_expert_segments<kWorkspace>(buffer, num_tokens, rank_idx, core_idx - owners, dispatch_epoch,
                        ub_pull_token, ub_pull_sf, no_submit, trace);
                }
            }
        } else if constexpr (kWorkspace.dispatch_urma_write_peer_owner) {
            constexpr uint32_t owners = kConfig.num_ranks - 1;
            constexpr uint32_t packers = kNumAICores - owners;
            static_assert(packers > 0);
            if (core_idx >= owners) {
                uint64_t packed_row_starts[workers]{};
                if constexpr (kWorkspace.dispatch_urma_first_block) {
                    // The push scratch is idle until epilogue. Keep the first
                    // block's receive scratch live while compaction runs.
                    constexpr ub_ptr<float8_e4m3_t> pack_token(1, kConfig.hidden, ub_push_token.addr);
                    constexpr ub_ptr<int16_t> pack_sf(1, ub_pull_sf.shape_n, pack_token.offset(1));
                    static_assert(pack_sf.offset(1) <= ub_push_token.offset(kNumPushStagesWithEarlyReduce));
                    for (uint32_t worker = core_idx - owners; worker < workers; worker += packers) {
                        packed_row_starts[worker] = worker * kWorkspace.dispatch_owner_rows_per_worker;
                        pack_batched_dispatch<kWorkspace>(buffer, num_tokens, rank_idx, core_idx, worker, sym_buffer,
                            ub_offsets, pack_token, pack_sf, writer_workspace, dispatch_epoch,
                            packed_row_starts[worker], true, pull_first, trace);
                    }
                    pull_first();
                    for (uint32_t worker = core_idx - owners; worker < workers; worker += packers) {
                        pack_batched_dispatch<kWorkspace>(buffer, num_tokens, rank_idx, core_idx, worker, sym_buffer,
                            ub_offsets, pack_token, pack_sf, writer_workspace, dispatch_epoch,
                            packed_row_starts[worker], false, pull_first, trace);
                    }
                } else {
                    for (uint32_t worker = core_idx - owners; worker < workers; worker += packers) {
                        uint64_t row = worker * kWorkspace.dispatch_owner_rows_per_worker;
                        pack_batched_dispatch<kWorkspace>(buffer, num_tokens, rank_idx, core_idx, worker, sym_buffer,
                            ub_offsets, ub_pull_token, ub_pull_sf, writer_workspace, dispatch_epoch, row, false, pull_first, trace);
                    }
                }
            }
        } else {
            constexpr uint32_t core_stride = kNumAICores / workers;
            const uint32_t worker = core_idx / core_stride;
            if (core_idx % core_stride == 0 and worker < num_tokens) {
                uint64_t row = worker * kWorkspace.dispatch_batch_stride;
                pack_batched_dispatch<kWorkspace>(buffer, num_tokens, rank_idx, core_idx, worker, sym_buffer,
                    ub_offsets, ub_pull_token, ub_pull_sf, writer_workspace, dispatch_epoch, row, false, pull_first, trace);
            }
        }
        asc_sync_data_barrier(DSB_DDR);
        if constexpr (not kWorkspace.dispatch_urma_first_block and not kWorkspace.dispatch_urma_interleave_pull) {
            // Retire the packer's last MTE2 wait before rearming the pull credits.
            notify<PIPE_MTE2, PIPE_S>(kPeerOffsetsFull);
            wait<PIPE_MTE2, PIPE_S>(kPeerOffsetsFull);
            notify<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);
        }
    }

    urma::TokenWriter peer_writer;
    uint64_t deferred_channel = 0;
    uint32_t deferred_batches = 0;
    uint64_t deferred_bytes = 0;
    constexpr uint32_t priority_peer_slots = kConfig.num_ranks - 1 > kNumAICores ? 2 : 1;
    PriorityDispatchPeer priority_peers[priority_peer_slots]{};
    uint32_t pending_priority_peers = 0, next_priority_peer = 0;
    bool recv_counts_ready = not kWorkspace.dispatch_urma_pack_after_recv_counts;
    uint64_t recv_counts_gate_begin = 0;
    if constexpr (kRunDispatch and kWorkspace.dispatch_urma_write_peer_owner) {
        if (core_idx < kConfig.num_ranks - 1) {
            const uint32_t peer = core_idx < rank_idx ? core_idx : core_idx + 1;
            const auto init_status = peer_writer.init(
                reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(writer_workspace)),
                urma::kDispatchWriteWorkspaceBytes);
            if (init_status != 0) {
                __asc_aicore::printf("MegaMoE peer Dispatch writer init failed: rank=%u core=%u status=%d\n",
                                     rank_idx, core_idx, init_status);
                trap();
            }
            uint64_t window_channel = 0;
            __gm__ const uint64_t* ready_src = nullptr;
            if constexpr (kWorkspace.dispatch_urma_window > 0) {
                window_channel = asc_load_dev(sym_buffer.dispatch_batched_write_channels + core_idx);
                if constexpr (kWorkspace.dispatch_urma_reclaim_batches or kWorkspace.dispatch_urma_post_only) {
                    // Chunk producers keep their GM bytes until the tail.
                    // The transport can reclaim CQ entries under SQ pressure.
                    constexpr uint32_t max_pending = kWorkspace.dispatch_urma_post_only and not kWorkspace.dispatch_urma_prioritize_epilogue
                        ? (kWorkspace.dispatch_urma_expert_segments ? experts_per_rank :
                            layout::kDispatchBatchWorkers * (kWorkspace.dispatch_urma_first_block ? 2 : 1))
                        : (kWorkspace.dispatch_urma_prioritize_epilogue ? 1 : 2);
                    if (not peer_writer.can_track_pending_batches(window_channel, max_pending)) {
                        __asc_aicore::printf("MegaMoE Dispatch cannot track batches: rank=%u peer=%u\n", rank_idx, peer);
                        trap();
                    }
                }
                if constexpr (not kWorkspace.dispatch_urma_expert_segments) {
                    auto* owner_epoch = kWorkspace.dispatch_window_epoch.get_ptr(buffer, core_idx);
                    asc_store_dev(owner_epoch, dispatch_epoch);
                    asc_sync_data_barrier(DSB_DDR);
                    ready_src = owner_epoch;
                }
            }
            uint32_t in_flight = 0;
            uint64_t in_flight_bytes = 0;
            constexpr uint32_t all_workers = (1U << layout::kDispatchBatchWorkers) - 1;
            uint32_t pending_workers = all_workers;
            uint32_t next_expert = 0;
            bool first_block = kWorkspace.dispatch_urma_first_block;
            DispatchSendSlot send_slots[2]{};
            uint32_t oldest_slot = 0;
            if constexpr (kWorkspace.dispatch_urma_prioritize_epilogue) {
                for (uint32_t i = 0; i < priority_peer_slots; ++i) {
                    const uint32_t peer_slot = core_idx + i * kNumAICores;
                    if (peer_slot >= kConfig.num_ranks - 1)
                        break;
                    auto& state = priority_peers[i];
                    state.rank = peer_slot < rank_idx ? peer_slot : peer_slot + 1;
                    state.channel = i == 0 ? window_channel :
                        asc_load_dev(sym_buffer.dispatch_batched_write_channels + peer_slot);
                    if (i != 0 and not peer_writer.can_track_pending_batches(state.channel, 1)) {
                        __asc_aicore::printf("MegaMoE Dispatch cannot track batches: rank=%u peer=%u\n",
                                             rank_idx, state.rank);
                        trap();
                    }
                    pending_priority_peers |= 1U << i;
                }
            } else if constexpr (kWorkspace.dispatch_urma_interleave_pull) {
                // Confirm inbox reuse before packing so that a fresh payload
                // can be submitted immediately when this core publishes it.
                const auto peer_base = layout::SymBuffer::map(buffer, peer, ub_offsets.ptr());
                const auto retired = &kWorkspace.retired.get_ptr(peer_base)->epoch;
                comm::wait_until([&]() __aicore__ {
                    if (asc_load_dev(retired) >= dispatch_epoch - 1)
                        return true;
                    comm::backoff();
                    return false;
                }, [&]() __aicore__ {
                    __asc_aicore::printf("MegaMoE Dispatch inbox reuse timeout: rank=%u peer=%u\n", rank_idx, peer);
                });

                const auto submit_and_pull = [&](uint32_t target) __aicore__ {
                    // The owner has populated a distinct segment and the SQ
                    // can hold all of this peer's requests without a drain.
                    asc_sync_data_barrier(DSB_DDR);
                    const uint32_t previous_count = in_flight;
                    advance_peer_expert_segments<kWorkspace>(peer_writer, buffer, rank_idx, core_idx, target, ub_offsets,
                        dispatch_epoch, window_channel, next_expert, in_flight, in_flight_bytes, nullptr, 0, trace);
                    if (in_flight == previous_count)
                        trap();

                    const uint64_t probe_begin = trace.now();
                    const uint32_t start_block = pull.pool_block_idx;
                    const uint32_t start_row = pull.m_idx_in_block;
                    uint32_t block;
                    do {
                        block = pull.pool_block_idx;
                        // Resume packing at the first unavailable row or ring slot.
                        advance_dispatch_pull();
                    } while (pull.pool_block_idx != block);
                    trace.end(PhaseEvent::DispatchPostPullProbe, probe_begin, start_block, target, pull.pool_block_idx,
                              (uint64_t{start_row} << 32) | pull.m_idx_in_block);
                };
                // Combine push scratch is idle until epilogue. Keep the
                // three receive buffers and their pipeline credits separate.
                constexpr ub_ptr<float8_e4m3_t> pack_token(1, kConfig.hidden, ub_push_token.addr);
                constexpr ub_ptr<int16_t> pack_sf(1, ub_pull_sf.shape_n, pack_token.offset(1));
                static_assert(pack_sf.offset(1) <= ub_push_token.offset(kNumPushStagesWithEarlyReduce));
                pack_dispatch_expert_segments<kWorkspace>(buffer, num_tokens, rank_idx, core_idx, dispatch_epoch,
                    pack_token, pack_sf, submit_and_pull, trace);
            } else {
                comm::wait_until([&]() __aicore__ {
                    bool progressed = false;
                    const uint32_t previous_count = in_flight;
                    uint32_t slot_idx = 0;
                    DispatchSendSlot* slot = nullptr;
                    if constexpr (kWorkspace.dispatch_urma_reclaim_batches) {
                        if (in_flight < 2) {
                            slot_idx = (oldest_slot + in_flight) % 2;
                            slot = send_slots + slot_idx;
                        }
                    }
                    if (not kWorkspace.dispatch_urma_reclaim_batches or slot != nullptr) {
                        if constexpr (kWorkspace.dispatch_urma_expert_segments) {
                            progressed = advance_peer_expert_segments<kWorkspace>(
                                peer_writer, buffer, rank_idx, core_idx, peer, ub_offsets, dispatch_epoch,
                                window_channel, next_expert, in_flight, in_flight_bytes, slot, slot_idx, trace);
                        } else {
                            progressed = advance_peer_dispatch<kWorkspace>(
                                peer_writer, buffer, num_tokens, rank_idx, core_idx, sym_buffer, ub_offsets, dispatch_epoch,
                                first_block, pending_workers, window_channel, ready_src, in_flight, in_flight_bytes, slot, slot_idx, trace);
                        }
                    }
                    if constexpr (kWorkspace.dispatch_urma_first_block) {
                        if (first_block and pending_workers == 0) {
                            first_block = false;
                            pending_workers = all_workers;
                        }
                    }
                    const bool posts_done = kWorkspace.dispatch_urma_expert_segments ? next_expert == experts_per_rank : pending_workers == 0;
                    if constexpr (kWorkspace.dispatch_urma_reclaim_batches) {
                        // Refill any available slot first. When full, retire at
                        // most the oldest batch, then return to the post path.
                        if (in_flight != 0 and in_flight == previous_count) {
                            const auto& oldest = send_slots[oldest_slot];
                            const auto poll_begin = trace.now();
                            const int32_t status = peer_writer.template poll_batch<kWorkspace.dispatch_urma_merge_payload>(
                                window_channel, oldest.ticket);
                            if (status < 0) {
                                __asc_aicore::printf("MegaMoE Dispatch batch completion failed: rank=%u peer=%u slot=%u status=%d\n",
                                                     rank_idx, peer, oldest_slot, status);
                                trap();
                            }
                            if (status == 1) {
                                trace.end(PhaseEvent::DispatchWriteBatchReclaim, poll_begin, core_idx, peer,
                                          oldest.bytes, oldest.trace_flags);
                                oldest_slot = 1 - oldest_slot;
                                --in_flight;
                                progressed = true;
                                if (not posts_done)
                                    return false;  // Check for a ready replacement before pulling more rows.
                            }
                        }
                    } else if constexpr (kWorkspace.dispatch_urma_window > 0 and not kWorkspace.dispatch_urma_post_only) {
                        if (in_flight == kWorkspace.dispatch_urma_window or (in_flight != 0 and posts_done)) {
                            const uint64_t drain_begin = trace.now();
                            const int32_t status = peer_writer.drain_window(window_channel);
                            if (status != 0) {
                                __asc_aicore::printf("MegaMoE peer Dispatch window drain failed: rank=%u core=%u peer=%u batches=%u status=%d\n",
                                                     rank_idx, core_idx, peer, in_flight, status);
                                trap();
                            }
                            trace.end(PhaseEvent::DispatchWriteWindowDrain, drain_begin, core_idx, peer, in_flight, in_flight_bytes);
                            in_flight = 0;
                            if constexpr (kTrace)
                                in_flight_bytes = 0;
                        }
                    }
                    if (posts_done and (kWorkspace.dispatch_urma_post_only or in_flight == 0))
                        return true;
                    if constexpr (kWorkspace.dispatch_urma_post_only) {
                        // Headroom was checked for all batches. After a real post,
                        // try the next ready descriptor before spending a turn on pull.
                        if (in_flight != previous_count)
                            return false;
                    }
                    // Receive only ready rows here, so an unsent peer batch cannot
                    // leave all the send owners blocked in current-epoch receives.
                    if constexpr (kLowLatency) {
                        if (pull.pool_block_idx < num_first_wave_blocks)
                            advance_dispatch_pull();
                    }
                    if (not progressed)
                        comm::backoff();
                    return false;
                }, [&]() __aicore__ {
                    __asc_aicore::printf("MegaMoE peer Dispatch send timeout: rank=%u core=%u pending=%u\n",
                                         rank_idx, core_idx, kWorkspace.dispatch_urma_expert_segments ?
                                             experts_per_rank - next_expert : pending_workers);
                });
            }
            if constexpr (kWorkspace.dispatch_urma_post_only and not kWorkspace.dispatch_urma_prioritize_epilogue) {
                // Source packs are immutable until this rank retires. The peer
                // consumes each inbox slice using its own ready marker.
                deferred_channel = window_channel;
                deferred_batches = in_flight;
                deferred_bytes = in_flight_bytes;
            }
        }
    }

    struct EpilogueState {
        sched::LinearTaskState schedule;
        sched::ExpertCursor<kWorkspace, kLowLatency> expert;
        uint32_t task_idx;
        uint32_t valid_m;
        sched::BlockPhase phase = sched::BlockPhase::kNone;
        uint32_t m_idx_in_block = 0;
        uint32_t num_completed_gemms = 0;  // Advanced by epilogue, paired with num_issued_gemms
    };
    EpilogueState epi{};

    // Process Linear1 rows or wait for Linear2 stores
    const auto advance_epilogue = [&](bool routed_push_submitted) __aicore__ -> void {
        if (epi.phase == sched::BlockPhase::kNone)
            epi.task_idx = sched::take_linear_task<kWorkspace, kLowLatency>(
                num_tokens, num_routed_m_blocks, epi.schedule, core_idx, epi.phase, metadata_ready);

        // A longer shared phase finishes before consuming routed metadata.
        if (not metadata_ready and (kLowLatency or epi.phase != sched::BlockPhase::kSharedLinear1) and
            asc_load_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx)) == layout::kMetadataComplete) {
            asc_sync_data_barrier(DSB_DDR);
            num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;
            metadata_ready = true;
        }
        if constexpr (not kRunGmm) {
            epi.phase = sched::BlockPhase::kDone;
            return;
        }
        if (epi.phase == sched::BlockPhase::kNone or epi.phase == sched::BlockPhase::kDone)
            return;
        // Prioritize initial pull and routed pushes over shared epilogue in low-latency mode.
        if (kLowLatency and ((not priority_owner and epi.phase == sched::BlockPhase::kSharedLinear1 and
                              pull.pool_block_idx < (metadata_ready ? min(num_first_wave_blocks, num_routed_m_blocks) : num_first_wave_blocks)) or
                             (epi.phase == sched::BlockPhase::kSharedLinear2 and not routed_push_submitted)))
            return;

        // Issued tasks still need their FIX completion event
        if (epi.m_idx_in_block == 0 and asc_load_dev(num_issued_gemms_ptr) == epi.num_completed_gemms)
            return;

        const bool is_shared = epi.phase == sched::BlockPhase::kSharedLinear1 or epi.phase == sched::BlockPhase::kSharedLinear2;
        const bool is_linear1 = epi.phase == sched::BlockPhase::kLinear1 or epi.phase == sched::BlockPhase::kSharedLinear1;
        const uint32_t num_n_blocks = is_linear1 ? (is_shared ? kConfig.get_num_shared_linear1_n_blocks() : kConfig.get_num_linear1_n_blocks()) : kConfig.get_num_linear2_n_blocks();
        const uint32_t pool_block_idx = epi.task_idx / num_n_blocks;
        const uint64_t fix_begin = trace.now();

        if (not is_linear1) {
            // Wait for Linear2 stores and return FIX credit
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
            const uint64_t swiglu_begin = trace.now();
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
            trace.end(PhaseEvent::SwigluIssue, swiglu_begin, epi.task_idx, pool_block_idx,
                      phase_task_detail(is_shared ? UINT32_MAX : epi.expert.local_expert_idx, n_block_idx), is_shared);

            if (epi.m_idx_in_block != epi.valid_m)
                return;
            epi.m_idx_in_block = 0;
        }

        ++ epi.num_completed_gemms;

        // Shared Linear2 counts each active core once in slot 0
        if (is_linear1) {
            const uint64_t sync_begin = trace.now();
            publish_block_progress(layout::kLinear1Ready, (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx);
            trace.end(PhaseEvent::SwigluSync, sync_begin, epi.task_idx, pool_block_idx,
                      phase_task_detail(is_shared ? UINT32_MAX : epi.expert.local_expert_idx, epi.task_idx % num_n_blocks), is_shared);
        } else if (not is_shared) {
            publish_block_progress(layout::kLinear2Ready, num_shared_m_blocks + pool_block_idx);
        } else {
            const uint32_t local_n = num_n_blocks / kNumLocalityDomains;
            const uint32_t local_task_idx = pool_block_idx * local_n + (epi.task_idx % num_n_blocks) % local_n;
            if (local_task_idx + kNumAICoresPerDomain >= num_shared_m_blocks * local_n)
                publish_block_progress(layout::kLinear2Ready, 0);
        }
        if (not is_linear1)
            trace.end(PhaseEvent::Gmm2FixSync, fix_begin, epi.task_idx, pool_block_idx,
                      phase_task_detail(UINT32_MAX, epi.task_idx % num_n_blocks), is_shared);
        epi.phase = sched::BlockPhase::kNone;
    };

    struct CombinePushState {
        sched::ExpertCursor<kWorkspace, kLowLatency> expert;
        uint32_t stage_idx = 0;
        uint32_t pool_block_idx = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m;
    };
    CombinePushState push{.m_idx_in_block = core_idx};

    // Send BF16 rows
    const auto advance_combine_push = [&]() __aicore__ {
        if constexpr (not kRunCombine) {
            if (push.pool_block_idx < num_routed_m_blocks and comm::is_block_ready<kWorkspace>(
                    buffer, kRunGmm ? layout::kLinear2Ready : layout::kDispatched, num_shared_m_blocks + push.pool_block_idx,
                    kRunGmm ? kConfig.get_num_linear2_n_blocks() : kNumAICores)) {
                ++push.pool_block_idx;
                publish_block_progress(layout::kCombineSent, num_shared_m_blocks + push.pool_block_idx - 1);
            }
            return;
        }
        if (push.pool_block_idx == num_routed_m_blocks)
            return;
        if (push.m_idx_in_block == core_idx and not comm::is_block_ready<kWorkspace>(
                buffer, kRunGmm ? layout::kLinear2Ready : layout::kDispatched, num_shared_m_blocks + push.pool_block_idx,
                kRunGmm ? kConfig.get_num_linear2_n_blocks() : kNumAICores)) {
#if DEEP_GEMM_COMBINE_TILEXR
            if (jetty.num_written_wqes >= overlap_rows) submit_urma();
#endif
            return;
        }

        const uint32_t pool_block_idx = push.pool_block_idx;
        if (push.m_idx_in_block == core_idx)
            push.valid_m = push.expert.advance_to(buffer, pool_block_idx);
        const auto src_metadata_base = kWorkspace.routed.src_metadata.get_ptr(buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M);
        const auto src_block = routed_output + kConfig.get_ring_m_idx(pool_block_idx) * kConfig.hidden;

        const uint64_t push_begin = trace.now();
        const uint32_t push_m_begin = push.m_idx_in_block;
        for (uint32_t step_idx = 0; step_idx < (kLowLatency ? 1u : kNumCommRowsPerStep) and push.m_idx_in_block < push.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = push.m_idx_in_block;
            push.m_idx_in_block += kNumAICores;
            const uint32_t stage_idx = push.stage_idx;
            if (++ push.stage_idx == num_push_stages)
                push.stage_idx = 0;
            const uint32_t combine_metadata = asc_load_dev(src_metadata_base + m_idx_in_block);
            const uint64_t combine_m_idx = (combine_metadata & 0x00ffffffu) +
                kConfig.get_combine_bank_row_offset(dispatch_epoch);
            const auto src = src_block + m_idx_in_block * kConfig.hidden;

            const uint32_t dst_rank_idx = combine_metadata >> 24;
#if DEEP_GEMM_COMBINE_TILEXR
            if (jetty.has_peer(dst_rank_idx)) {
                if (jetty.num_written_wqes == 0) {
                    if (jetty_state->head - jetty_state->start_head + batch_rows + 4 >= jetty_state->sq_depth or
                        jetty_state->completions - jetty_state->completed + batch_rows >= jetty_state->cq_depth)
                        retire_urma();
                    jetty.begin_stage(jetty_state->head);
                }
                const uint64_t dst_offset = kWorkspace.combine_input.offset +
                    uint64_t{combine_m_idx} * kConfig.hidden * sizeof(bfloat16_t);
                jetty_state->head = jetty.write_at(jetty_state->head, dst_rank_idx, dst_offset, src,
                                                  kConfig.hidden * sizeof(bfloat16_t));
                if (jetty.num_written_wqes == min(batch_rows, jetty_state->sq_depth - 4)) submit_urma();
                continue;
            }
#endif
            // Load a BF16 output row
            asc_lock(PIPE_MTE2, stage_idx);
            copy_gm_to_ub(ub_push_token[stage_idx], src,
                          kConfig.hidden * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_DROP);
            asc_unlock(PIPE_MTE2, stage_idx);

            const auto dst = layout::SymBuffer::map(
                kWorkspace.combine_input.get_ptr(buffer, static_cast<uint64_t>(combine_m_idx) * kConfig.hidden),
                dst_rank_idx, ub_offsets.ptr());

            // Push the BF16 row to its source rank through the mapped UBMEM address
            asc_lock(PIPE_MTE3, stage_idx);
            copy_ub_to_gm(dst, ub_push_token[stage_idx].ptr(), 1, kConfig.hidden,
                          kConfig.hidden * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            asc_unlock(PIPE_MTE3, stage_idx);
        }
        if ((kTrace or PhaseTrace<kTrace>::kTimer) and push.m_idx_in_block != push_m_begin)
            trace.end(PhaseEvent::CombineIssue, push_begin, pool_block_idx, push.expert.local_expert_idx,
                      (push.m_idx_in_block - push_m_begin) / kNumAICores);

        if (push.m_idx_in_block >= push.valid_m) {
            push.m_idx_in_block = core_idx;
            ++ push.pool_block_idx;

            // Enqueue completion publication after this batch's stores, including empty row owners
            if ((not kLowLatency or num_routed_m_blocks > kConfig.get_num_ring_blocks()) and
                (push.pool_block_idx % kNumCompletionMBlocks == 0 or (not kLowLatency and push.pool_block_idx == num_routed_m_blocks))) {
                const uint64_t sync_begin = trace.now();
#if DEEP_GEMM_COMBINE_TILEXR
                submit_urma();
                retire_urma();
#endif
                publish_block_progress(layout::kCombineSent, num_shared_m_blocks + push.pool_block_idx - 1);
                trace.end(PhaseEvent::CombineSync, sync_begin, pool_block_idx, UINT32_MAX, push.pool_block_idx);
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

    comm::wait_until([&]() __aicore__ {
        const uint32_t prev_pull_blk = pull.pool_block_idx, prev_pull_m = pull.m_idx_in_block;
        const uint32_t prev_epi_done = epi.num_completed_gemms, prev_epi_m = epi.m_idx_in_block;
        const uint32_t prev_push_blk = push.pool_block_idx, prev_push_m = push.m_idx_in_block;
        if (not kLowLatency and metadata_ready)
            advance_combine_completion();

        advance_epilogue(not kLowLatency);

        const bool pull_finished = metadata_ready and pull.pool_block_idx == num_routed_m_blocks;
        const bool packing_finished = pending_priority_peers == 0;
        if (pull_finished and (epi.phase == sched::BlockPhase::kDone or (kLowLatency and epi.phase == sched::BlockPhase::kSharedLinear2)) and
            (kLowLatency or published_prefix == ~uint64_t{0}) and push.pool_block_idx == num_routed_m_blocks and packing_finished)
            return true;

        // Advance pull and push independently of epilogue readiness
        // Prefix-ready experts can fill the first compute wave before metadata fully retires.
        bool epilogue_progressed = epi.num_completed_gemms != prev_epi_done or epi.m_idx_in_block != prev_epi_m;
        DispatchPullRound pull_round;
        if ((not priority_owner or not epilogue_progressed) and not pull_finished and
            (metadata_ready or priority_owner or (kLowLatency and pull.pool_block_idx < num_first_wave_blocks)))
            pull_round = advance_dispatch_pull();
        const bool pull_progressed = pull.pool_block_idx != prev_pull_blk or pull.m_idx_in_block != prev_pull_m;

        const bool prefetch_round = kWorkspace.dispatch_urma_prioritize_epilogue and pull_round.complete and pull_round.rows != 0;
        const bool pack_eligible = not packing_finished and not epilogue_progressed and
            (not pull_progressed or prefetch_round);
        bool packing_progressed = false;
        if constexpr (kWorkspace.dispatch_urma_pack_after_recv_counts) {
            if (pack_eligible and not recv_counts_ready) {
                constexpr uint32_t prefix_publishers = experts_per_rank < kNumAICores ? experts_per_rank : kNumAICores;
                if constexpr (kTrace) {
                    if (recv_counts_gate_begin == 0)
                        recv_counts_gate_begin = trace.now();
                }
                // Each local metadata group contributes after building its
                // source-count prefixes. This gate never waits on peer packs.
                const uint32_t count = asc_load_dev(routed_m_block_count_ptr);
                if ((count & ~layout::kCountValueMask) == prefix_publishers * layout::kCountArrivalBit) {
                    recv_counts_ready = true;
                    trace.end(PhaseEvent::DispatchRecvCountsGate, recv_counts_gate_begin, core_idx,
                              prefix_publishers, count & layout::kCountValueMask);
                }
            }
        }
        if constexpr (kWorkspace.dispatch_urma_prioritize_epilogue) {
            bool try_pack = pack_eligible and recv_counts_ready;
            if (try_pack and prefetch_round) {
                // SwiGLU may have become ready while this core was receiving.
                advance_epilogue(not kLowLatency);
                epilogue_progressed = epi.num_completed_gemms != prev_epi_done or epi.m_idx_in_block != prev_epi_m;
                try_pack = not epilogue_progressed;
            }
            if (epilogue_progressed or pull_progressed) {
                // Do not keep ready packets waiting while this core favors
                // SwiGLU or the current receive block.
                for (uint32_t i = 0; i < priority_peer_slots; ++i)
                    post_priority_dispatch_chunks<kWorkspace>(peer_writer, buffer, rank_idx, priority_peers[i], trace);
            }
            if (try_pack) {
                for (uint32_t i = 0; i < priority_peer_slots; ++i) {
                    const uint32_t peer_index = (next_priority_peer + i) % priority_peer_slots;
                    const uint32_t peer_bit = 1U << peer_index;
                    if ((pending_priority_peers & peer_bit) == 0)
                        continue;
                    auto& state = priority_peers[peer_index];
                    const uint32_t peer = state.rank;
                    const uint32_t expert = state.pack_expert;
                    const auto source = kWorkspace.dispatch_expert_source.get_ptr(buffer, peer * experts_per_rank + expert);
                    const auto peer_base = layout::SymBuffer::map(buffer, peer, ub_offsets.ptr());
                    // A peer without current routes or a retired inbox gives
                    // the other peer an opportunity to send this turn.
                    if (asc_load_dev(&source->epoch) != dispatch_epoch or
                        asc_load_dev(&kWorkspace.retired.get_ptr(peer_base)->epoch) < dispatch_epoch - 1) {
                        if (state.pending_chunks != 0) {
                            post_priority_dispatch_chunks<kWorkspace>(peer_writer, buffer, rank_idx, state, trace);
                            packing_progressed = true;
                        }
                        continue;
                    }

                    asc_sync_data_barrier(DSB_DDR);
                    const uint32_t total_rows = asc_load_dev(&source->rows);
                    const uint32_t rows = min(total_rows - state.pack_row, layout::kDispatchExpertChunkRows);
                    if (rows != 0) {
                        if (prefetch_round) {
                            const uint64_t check_begin = trace.now();
                            // Demand is sticky until retirement, but only blocks
                            // whose dispatch input is still missing hold up AIC.
                            if (asc_load_dev(kWorkspace.routed_input_requested.get_ptr(buffer, prev_pull_blk)) != 0 and
                                not comm::is_block_ready<kWorkspace>(buffer, layout::kDispatched,
                                                                    num_shared_m_blocks + prev_pull_blk, kNumAICores)) {
                                trace.end(PhaseEvent::DispatchPackWaitVeto, check_begin, prev_pull_blk, pull_round.rows);
                                break;
                            }
                        }
                        const uint64_t offset = state.pack_offset;
                        const uint64_t bytes = layout::dispatch_expert_segment_bytes(kConfig.hidden, kConfig.num_input_sf_pairs, rows);
                        if (offset + bytes > kWorkspace.dispatch_expert_peer_bytes)
                            trap();
                        const uint32_t ordinal = layout::dispatch_expert_chunk_ordinal(expert, state.pack_row);
                        const uint64_t stamp = (dispatch_epoch << expert_stamp_bits) | ordinal;
                        // Both the source and destination use the same offset
                        // within their peer regions, so both must be adjacent.
                        if (state.pending_chunks != 0 and state.pending_offset + state.pending_bytes != offset)
                            post_priority_dispatch_chunks<kWorkspace>(peer_writer, buffer, rank_idx, state, trace);
                        const uint64_t pack_begin = kTrace and prefetch_round ? trace.now() : 0;
                        if constexpr (kCanPackTwoRows) {
                            if (rows > 1)
                                pack_dispatch_expert_rows<kWorkspace, true>(buffer, num_tokens, peer, expert, state.pack_row,
                                    rows, offset, stamp, ub_pull_token, ub_pull_sf, trace);
                            else
                                pack_dispatch_expert_rows<kWorkspace>(buffer, num_tokens, peer, expert, state.pack_row,
                                    rows, offset, stamp, priority_pack_token, priority_pack_sf, trace);
                        } else {
                            pack_dispatch_expert_rows<kWorkspace>(buffer, num_tokens, peer, expert, state.pack_row,
                                rows, offset, stamp, priority_pack_token, priority_pack_sf, trace);
                        }
                        const uint64_t ready_begin = trace.now();
                        if (state.pending_chunks == 0) {
                            state.pending_offset = offset;
                            state.pending_first = ordinal;
                        }
                        state.pending_ready_offset = offset;
                        state.pending_bytes += bytes;
                        state.pending_last = ordinal;
                        ++state.pending_chunks;
                        state.pack_offset += bytes;
                        state.pack_row += rows;
                        trace.end(PhaseEvent::DispatchExpertChunkReady, ready_begin, ordinal, peer, rows, offset);
                        if constexpr (kTrace) {
                            if (prefetch_round)
                                trace.end(PhaseEvent::DispatchPackAfterPull, pack_begin, prev_pull_blk, peer,
                                          pull_round.rows, (uint64_t{ordinal} << 8) | 4);
                        }
                    }
                    if (state.pack_row == total_rows) {
                        ++state.pack_expert;
                        state.pack_row = 0;
                    }
                    const bool peer_finished = state.pack_expert == experts_per_rank;
                    // First packet goes out immediately. Later, give one
                    // successive packing turn a chance to extend the range.
                    // Missing routes never hold back a packed prefix.
                    bool can_pack_next = state.pack_row != 0;
                    if (not can_pack_next and not peer_finished and state.submitted_batches != 0 and state.pending_chunks == 1) {
                        const auto next = kWorkspace.dispatch_expert_source.get_ptr(buffer, peer * experts_per_rank + state.pack_expert);
                        can_pack_next = asc_load_dev(&next->epoch) == dispatch_epoch and asc_load_dev(&next->rows) != 0;
                    }
                    if (state.submitted_batches == 0 or state.pending_chunks == 2 or not can_pack_next)
                        post_priority_dispatch_chunks<kWorkspace>(peer_writer, buffer, rank_idx, state, trace);
                    if (peer_finished)
                        pending_priority_peers &= ~peer_bit;
                    next_priority_peer = (peer_index + 1) % priority_peer_slots;
                    packing_progressed = true;
                    break;
                }
            }
        }
        if (metadata_ready)
            advance_combine_push();
        // Return epilogue credits and submit sends before spending the remaining turn on reduction
#if !DEEP_GEMM_TILEXR_SENTINEL
        if (not kLowLatency and pull_finished and epi.m_idx_in_block == 0)
            advance_combine_reduce<kWorkspace, kRMSNorm, kTrace>(buffer, output, num_tokens, reduce, ub_reduce_inputs, rms_eps, trace, rms_weight, 2);
#endif
        if constexpr (kLowLatency) {
            const bool progressed = pull_progressed or epilogue_progressed or packing_progressed or
                (push.pool_block_idx != prev_push_blk) or (push.m_idx_in_block != prev_push_m);
            if (not progressed) {
                comm::backoff();
            }
        }
        return false;
    }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
    const auto drain_dispatch_peer = [&](uint32_t peer, uint64_t channel, uint32_t batches, uint64_t bytes) __aicore__ {
        if (batches == 0)
            return;
        const uint64_t drain_begin = trace.now();
        const int32_t status = peer_writer.drain_window(channel);
        if (status != 0) {
            __asc_aicore::printf("MegaMoE deferred Dispatch drain failed: rank=%u peer=%u batches=%u status=%d\n",
                                  rank_idx, peer, batches, status);
            trap();
        }
        trace.end(PhaseEvent::DispatchWriteDeferredDrain, drain_begin, core_idx, peer, batches, bytes);
    };
    const auto drain_deferred_dispatch = [&]() __aicore__ {
        if constexpr (kWorkspace.dispatch_urma_prioritize_epilogue) {
            for (uint32_t i = 0; i < priority_peer_slots; ++i) {
                const auto& state = priority_peers[i];
                drain_dispatch_peer(state.rank, state.channel, state.submitted_batches, state.submitted_bytes);
            }
        } else {
            const uint32_t peer = core_idx < rank_idx ? core_idx : core_idx + 1;
            drain_dispatch_peer(peer, deferred_channel, deferred_batches, deferred_bytes);
        }
    };
    if constexpr (kWorkspace.dispatch_urma_post_only and kWorkspace.dispatch_urma_first_block_mte) {
        // Block zero may bypass an inbox write. Retire all outbound writes
        // before the local barrier lets any lane advertise final completion.
        drain_deferred_dispatch();
    }
#if DEEP_GEMM_COMBINE_TILEXR
    submit_urma();
    if constexpr (not kConfig.combine_sentinel)
        retire_urma();
    const auto pending_completion = jetty.snapshot_completion();
    jetty.close();
    asc_store_dev(sym_buffer.combine_urma_rows + core_idx, jetty_state->committed_head - initial_urma_head);
#endif
    if constexpr (not kRunCombine) {
        comm::wait_until([&]() __aicore__ {
            advance_epilogue(true);
            return epi.phase == sched::BlockPhase::kDone;
        }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
        return;
    }
    if constexpr (kLowLatency) {
        const uint64_t publish_begin = trace.now();
        if constexpr (not kRMSNorm)
            notify<PIPE_MTE3, PIPE_MTE2, final_reduce_stages<kWorkspace, rmsnorm_type>()>(kReduceEmpty);
        if constexpr (kConfig.combine_sentinel) {
            notify<PIPE_MTE3, PIPE_S>(kCommDone);
            wait<PIPE_MTE3, PIPE_S>(kCommDone);
            asc_store_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, core_idx),
                          asc_load_dev(kWorkspace.dispatch_epoch.get_ptr(buffer)));
        } else {
            asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);
            asc_sync_inter_wait(PIPE_MTE3, kCombinePushRetiredID);
            for (uint32_t step_idx = core_idx; step_idx < kConfig.num_ranks; step_idx += kNumAICores)
                copy_ub_to_gm(layout::SymBuffer::map(kWorkspace.combine_ready_prefix.template get_ptr<uint32_t>(buffer, rank_idx),
                                                     (rank_idx + step_idx) % kConfig.num_ranks, ub_offsets.ptr()),
                              ub_ready_sentinel.template ptr<uint32_t>(), 1, 8, kDataBlockBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        }
        if (kConfig.combine_sentinel or core_idx < kConfig.num_ranks)
            trace.end(PhaseEvent::CombineFinalPublish, publish_begin, rank_idx);
        else
            trace.end(PhaseEvent::CommDrain, publish_begin);
    }
    if constexpr (kWorkspace.dispatch_urma_post_only and not kWorkspace.dispatch_urma_first_block_mte)
        drain_deferred_dispatch();
#if DEEP_GEMM_TILEXR_SENTINEL
    CombineReductionTimer<kTrace> reduce_timer{trace};
    combine_reduce<kWorkspace, kLowLatency, kRMSNorm>(buffer, output, num_tokens, rank_idx, 2 * core_idx + 1, reduce, rms_weight, rms_eps, reduce_timer, [&]() __aicore__ {
        if (epi.phase != sched::BlockPhase::kDone)
            advance_epilogue(true);
        return epi.phase == sched::BlockPhase::kDone;
    });
#if DEEP_GEMM_COMBINE_TILEXR
    // The hardware completes the submitted WRs while sentinel reduction runs.
    // Drain the saved CQ target before AIC can release routed output storage.
    if constexpr (kConfig.combine_sentinel) {
        const uint64_t cq_begin = trace.now();
        pending_completion.drain();
        trace.end(PhaseEvent::CombineSync, cq_begin);
    }
#endif
#else
    combine_reduce<kWorkspace, kLowLatency, kRMSNorm, kTrace>(buffer, output, num_tokens, rank_idx, 2 * core_idx + 1, reduce, rms_weight, rms_eps, trace, [&]() __aicore__ {
        if (epi.phase != sched::BlockPhase::kDone)
            advance_epilogue(true);
        return epi.phase == sched::BlockPhase::kDone;
    });
#endif
}

// kLowLatency trades early combine reduction for faster small-batch dispatch, scheduling, and tail preload
template <uint32_t kNumRanks, uint32_t kNumExperts, uint32_t kNumSharedExperts,
          uint32_t kNumMaxTokensPerRank, uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden,
          bool kLowLatency, uint32_t kNumMaxProgressBlocks, typename rmsnorm_type, bool kRMSNorm, bool kTrace,
          bool kDispatchUrmaWriteBatched, bool kDispatchUrmaWritePeerOwner,
          uint32_t kDispatchUrmaWindow, bool kDispatchUrmaRouteCache, bool kDispatchUrmaFirstBlock,
          bool kDispatchUrmaReclaimBatches, bool kDispatchUrmaDirectFirstX,
          bool kDispatchUrmaPostOnly, bool kDispatchUrmaFirstBlockMte, bool kDispatchUrmaMergePayload,
          bool kDispatchUrmaExpertSegments, bool kDispatchUrmaInterleavePull, bool kDispatchUrmaPrioritizeEpilogue,
          bool kDispatchUrmaPackAfterRecvCounts>
__aicore__ __forceinline__ void mega_moe_body(__gm__ rmsnorm_type* output, __gm__ int32_t* cumulative_local_expert_recv_stats,
                                              const layout::Weights weights, uint32_t num_tokens, float activation_clamp,
                                              layout::SymBuffer sym_buffer, __gm__ rmsnorm_type* rms_weight, float rms_eps,
                                              __gm__ uint64_t* phase_trace, uint32_t phase_trace_capacity, __gm__ int64_t* native_timer) {
    static_assert(not kDispatchUrmaWritePeerOwner or
        (kDispatchUrmaWriteBatched and kNumRanks <= kNumAICores * (kDispatchUrmaPrioritizeEpilogue ? 2 : 1)));
    static_assert(kDispatchUrmaWindow <= 3);
    static_assert(kDispatchUrmaWritePeerOwner or (kDispatchUrmaWindow == 0 and not kDispatchUrmaRouteCache));
    static_assert(not kDispatchUrmaFirstBlock or (kLowLatency and kDispatchUrmaWritePeerOwner and kDispatchUrmaWindow > 0));
    static_assert(not kDispatchUrmaReclaimBatches or (kDispatchUrmaWritePeerOwner and kDispatchUrmaWindow == 2));
    static_assert(not kDispatchUrmaDirectFirstX or (kLowLatency and kDispatchUrmaWritePeerOwner));
    static_assert(not kDispatchUrmaPostOnly or (kDispatchUrmaWritePeerOwner and kDispatchUrmaWindow > 0 and not kDispatchUrmaReclaimBatches));
    static_assert(not kDispatchUrmaFirstBlockMte or (kDispatchUrmaWritePeerOwner and kLowLatency and
                  not kDispatchUrmaFirstBlock and not kDispatchUrmaDirectFirstX));
    static_assert(not kDispatchUrmaMergePayload or
                  (kDispatchUrmaWritePeerOwner and kDispatchUrmaWindow > 0 and not kDispatchUrmaFirstBlock));
    static_assert(not kDispatchUrmaExpertSegments or (kDispatchUrmaMergePayload and kLowLatency));
    static_assert(not kDispatchUrmaInterleavePull or (kDispatchUrmaExpertSegments and kDispatchUrmaPostOnly));
    static_assert(not kDispatchUrmaPrioritizeEpilogue or kDispatchUrmaInterleavePull);
    static_assert(not kDispatchUrmaPackAfterRecvCounts or kDispatchUrmaPrioritizeEpilogue);
    static constexpr layout::Workspace kWorkspace{
        {kNumRanks, kNumExperts, kNumSharedExperts, kNumMaxTokensPerRank, kNumTopk, kHidden, kIntermediateHidden,
#if DEEP_GEMM_TILEXR_SENTINEL
         true
#else
         false
#endif
        },
        kNumMaxProgressBlocks, kDispatchUrmaWriteBatched and kNumRanks > 1,
        kDispatchUrmaWritePeerOwner and kNumRanks > 1,
        kNumRanks > 1 ? kDispatchUrmaWindow : 0, kDispatchUrmaRouteCache and kNumRanks > 1,
        kDispatchUrmaFirstBlock and kNumRanks > 1, kDispatchUrmaReclaimBatches and kNumRanks > 1,
        kDispatchUrmaDirectFirstX and kNumRanks > 1, kDispatchUrmaPostOnly and kNumRanks > 1,
        kDispatchUrmaFirstBlockMte and kNumRanks > 1, kDispatchUrmaMergePayload and kNumRanks > 1,
        kDispatchUrmaExpertSegments and kNumRanks > 1, kDispatchUrmaInterleavePull and kNumRanks > 1,
        kDispatchUrmaPrioritizeEpilogue and kNumRanks > 1, kDispatchUrmaPackAfterRecvCounts and kNumRanks > 1};
    constexpr auto& kConfig = kWorkspace.config;
    static_assert(kWorkspace.num_max_progress_blocks >= kConfig.get_num_max_progress_blocks());
    static_assert(not kConfig.combine_sentinel or (kLowLatency and not kRMSNorm and DEEP_GEMM_TILEXR_OP_MODE == 0));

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

    const auto buffer = __builtin_bit_cast(__gm__ uint8_t*, static_cast<uint64_t>(sym_buffer.base));
    const uint32_t rank_idx = sym_buffer.rank_idx;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);
    PhaseTrace<kTrace> trace;

    // AIC clears controls while AIV finishes vector computation and output stores.
    if ASCEND_IS_AIC {
        trace.open(phase_trace, 3 * core_idx, phase_trace_capacity);
        trace.open_timer(native_timer, 3 * core_idx);
        aic_gemm_pipeline<kWorkspace, kLowLatency, kTrace>(buffer, num_tokens, rank_idx, weights, core_idx, trace);
        trace.template close<kLowLatency>();
        return;
    }

    // Partition tokens across AIVs
    const uint32_t subblock_idx = static_cast<uint32_t>(asc_get_sub_block_id());
    const uint32_t aiv_idx = 2 * core_idx + subblock_idx;
#if DEEP_GEMM_TILEXR_SENTINEL
    set_ctrl(get_ctrl() & ~(uint64_t{1} << kCtrlFloatOverflowModeBit));
#endif
    trace.open(phase_trace, 3 * core_idx + subblock_idx + 1, phase_trace_capacity);
    trace.open_timer(native_timer, 3 * core_idx + subblock_idx + 1);

    // Launch metadata before initializing the later reduction state.
    uint64_t metadata_begin = 0;
    __gm__ uint64_t* metadata_scratch = nullptr;
    alignas(32) __ubuf__ int64_t ub_offsets[kNumRanks];
    if (subblock_idx == 0 and kRunDispatch) {
        copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_offsets), reinterpret_cast<__gm__ uint8_t*>(sym_buffer.offsets), 1, sizeof(ub_offsets), sizeof(ub_offsets));
        notify<PIPE_MTE2, PIPE_V>(kOffsetsFull);
        wait<PIPE_MTE2, PIPE_V>(kOffsetsFull);
        metadata_scratch = trace.reserve_metadata_vf();
        metadata_begin = trace.now();
        asc_vf_call<comm::build_metadata<kWorkspace, kLowLatency, kTrace>>(
            dim3(layout::kNumDispatchThreads, 1, 1), buffer, num_tokens, rank_idx,
            core_idx, ub_offsets, cumulative_local_expert_recv_stats, metadata_scratch, metadata_begin);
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
        if constexpr (kRunDispatch) {
            notify<PIPE_V, PIPE_S>(kMetadataDone);
            wait<PIPE_V, PIPE_S>(kMetadataDone);
        }
        const uint64_t metadata_end = trace.now();
        if constexpr (kRunDispatch)
            trace.record(PhaseEvent::MetadataBuild, metadata_begin, metadata_end, core_idx);
        const uint64_t metadata_ready_begin = trace.now();
        const uint32_t num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;

        // Publish this core's metadata completion to AIV1 via GM and AIC via event
        asc_store_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx), layout::kMetadataComplete);
        notify_intra_block<PIPE_S, 0>(kMetadataFull);
        if constexpr (kRunDispatch)
            trace.end(PhaseEvent::MetadataReady, metadata_ready_begin, num_routed_m_blocks);

        if constexpr (kRunGmm)
            aiv0_weight_pipeline<kWorkspace, kLowLatency, kRMSNorm, kTrace>(
                buffer, output, num_tokens, reduce, num_routed_m_blocks, weights, core_idx, rms_weight, rms_eps, trace);
        if constexpr (kLowLatency and kRunCombine) {
            if constexpr (not kRMSNorm)
                notify<PIPE_MTE3, PIPE_MTE2, final_reduce_stages<kWorkspace, rmsnorm_type>()>(kReduceEmpty);
            if constexpr (not kConfig.combine_sentinel)
                asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);
        }
        if constexpr (kRunCombine) {
#if DEEP_GEMM_TILEXR_SENTINEL
            CombineReductionTimer<kTrace> reduce_timer{trace};
            combine_reduce<kWorkspace, kLowLatency, kRMSNorm>(buffer, output, num_tokens, rank_idx, aiv_idx, reduce, rms_weight, rms_eps, reduce_timer, {}, static_cast<uint32_t>(asc_load_dev(&kWorkspace.retired.get_ptr(buffer)->reserved)));
#else
            combine_reduce<kWorkspace, kLowLatency, kRMSNorm, kTrace>(buffer, output, num_tokens, rank_idx, aiv_idx, reduce, rms_weight, rms_eps, trace);
#endif
        }
        if constexpr (kLowLatency and kRunCombine and not kConfig.combine_sentinel)
            asc_sync_inter_wait(PIPE_V, kCombinePushRetiredID);
        // Export the sampled details after the AIV0 pipeline and the AIC
        // metadata notification, keeping trace reads off the ready path.
        trace.collect_metadata_vf(metadata_scratch, metadata_begin, metadata_end);
    } else {
        // AIV1: epilogue, communication, and early reduction
        aiv1_epilogue_comm<kWorkspace, kLowLatency, kRMSNorm, kTrace>(
            buffer, output, num_tokens, rank_idx, reduce, activation_clamp, core_idx, sym_buffer, rms_weight, rms_eps, trace);
    }
    // The next rank can reuse the destination once its retirement epoch is published.
    if constexpr (kConfig.combine_sentinel) {
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
        asc_sync_data_barrier(DSB_DDR);
    }
    // Handoff read retirement to AIC.
    asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);

    // Drain this AIV's output stores independently of AIC cleanup.
    const uint64_t drain_begin = trace.now();
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
    trace.end(PhaseEvent::CommDrain, drain_begin);
    trace.template close<kLowLatency>();
}

template <uint32_t kNumRanks, uint32_t kNumExperts, uint32_t kNumSharedExperts,
          uint32_t kNumMaxTokensPerRank, uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden,
          bool kLowLatency, uint32_t kNumMaxProgressBlocks = 0, typename rmsnorm_type = bfloat16_t, bool kRMSNorm = false,
          bool kDispatchUrmaWriteBatched = false, bool kDispatchUrmaWritePeerOwner = false,
          uint32_t kDispatchUrmaWindow = 0, bool kDispatchUrmaRouteCache = false, bool kDispatchUrmaFirstBlock = false,
          bool kDispatchUrmaReclaimBatches = false, bool kDispatchUrmaDirectFirstX = false,
          bool kDispatchUrmaPostOnly = false, bool kDispatchUrmaFirstBlockMte = false,
          bool kDispatchUrmaMergePayload = false, bool kDispatchUrmaExpertSegments = false,
          bool kDispatchUrmaInterleavePull = false, bool kDispatchUrmaPrioritizeEpilogue = false,
          bool kDispatchUrmaPackAfterRecvCounts = false>
__global__ __mix__(1, 2) void mega_moe_impl(__gm__ rmsnorm_type* output, __gm__ int32_t* cumulative_local_expert_recv_stats,
                                            const layout::Weights weights, uint32_t num_tokens, float activation_clamp,
                                            layout::SymBuffer sym_buffer, __gm__ rmsnorm_type* rms_weight, float rms_eps, __gm__ int64_t* native_timer) {
    mega_moe_body<kNumRanks, kNumExperts, kNumSharedExperts, kNumMaxTokensPerRank, kNumTopk, kHidden, kIntermediateHidden,
                  kLowLatency, kNumMaxProgressBlocks, rmsnorm_type, kRMSNorm, false, kDispatchUrmaWriteBatched,
                  kDispatchUrmaWritePeerOwner, kDispatchUrmaWindow, kDispatchUrmaRouteCache, kDispatchUrmaFirstBlock,
                  kDispatchUrmaReclaimBatches, kDispatchUrmaDirectFirstX, kDispatchUrmaPostOnly,
                  kDispatchUrmaFirstBlockMte, kDispatchUrmaMergePayload, kDispatchUrmaExpertSegments,
                  kDispatchUrmaInterleavePull, kDispatchUrmaPrioritizeEpilogue, kDispatchUrmaPackAfterRecvCounts>(
        output, cumulative_local_expert_recv_stats, weights, num_tokens, activation_clamp, sym_buffer, rms_weight, rms_eps, nullptr, 0, native_timer);
}

template <uint32_t kNumRanks, uint32_t kNumExperts, uint32_t kNumSharedExperts,
          uint32_t kNumMaxTokensPerRank, uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden,
          bool kLowLatency, uint32_t kNumMaxProgressBlocks = 0, typename rmsnorm_type = bfloat16_t, bool kRMSNorm = false,
          bool kDispatchUrmaWriteBatched = false, bool kDispatchUrmaWritePeerOwner = false,
          uint32_t kDispatchUrmaWindow = 0, bool kDispatchUrmaRouteCache = false, bool kDispatchUrmaFirstBlock = false,
          bool kDispatchUrmaReclaimBatches = false, bool kDispatchUrmaDirectFirstX = false,
          bool kDispatchUrmaPostOnly = false, bool kDispatchUrmaFirstBlockMte = false,
          bool kDispatchUrmaMergePayload = false, bool kDispatchUrmaExpertSegments = false,
          bool kDispatchUrmaInterleavePull = false, bool kDispatchUrmaPrioritizeEpilogue = false,
          bool kDispatchUrmaPackAfterRecvCounts = false>
__global__ __mix__(1, 2) void mega_moe_impl_trace(__gm__ rmsnorm_type* output, __gm__ int32_t* cumulative_local_expert_recv_stats,
                                                  const layout::Weights weights, uint32_t num_tokens, float activation_clamp,
                                                  layout::SymBuffer sym_buffer, __gm__ rmsnorm_type* rms_weight, float rms_eps,
                                                  __gm__ uint64_t* phase_trace, uint32_t phase_trace_capacity, __gm__ int64_t* native_timer) {
    mega_moe_body<kNumRanks, kNumExperts, kNumSharedExperts, kNumMaxTokensPerRank, kNumTopk, kHidden, kIntermediateHidden,
                  kLowLatency, kNumMaxProgressBlocks, rmsnorm_type, kRMSNorm, true, kDispatchUrmaWriteBatched,
                  kDispatchUrmaWritePeerOwner, kDispatchUrmaWindow, kDispatchUrmaRouteCache, kDispatchUrmaFirstBlock,
                  kDispatchUrmaReclaimBatches, kDispatchUrmaDirectFirstX, kDispatchUrmaPostOnly,
                  kDispatchUrmaFirstBlockMte, kDispatchUrmaMergePayload, kDispatchUrmaExpertSegments,
                  kDispatchUrmaInterleavePull, kDispatchUrmaPrioritizeEpilogue, kDispatchUrmaPackAfterRecvCounts>(
        output, cumulative_local_expert_recv_stats, weights, num_tokens, activation_clamp, sym_buffer, rms_weight, rms_eps,
        phase_trace, phase_trace_capacity, native_timer);
}

} // namespace deep_gemm::ep64_dispatch
