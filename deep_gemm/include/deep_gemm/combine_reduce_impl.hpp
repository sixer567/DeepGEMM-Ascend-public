// Included inside the native or TileXR kernel namespace after its pipe events and timer adapter.
constexpr PipeEvent<PIPE_V, PIPE_S> kSentinelCheckDone{1};
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kSentinelProbeFull{4};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kSentinelTileReady{4};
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
                                              const ub_ptr<bfloat16_t>& ub_reduce_inputs, float rms_eps, CombineReductionTimer<kTimer>& timer,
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
        CombineReductionScope<kTimer> trace(timer, AIV_REDUCE_ISSUE);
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
                        CombineReductionScope<kTimer> trace(timer, AIV_REDUCE_ISSUE);
                        const auto ub_inputs = ub_reduce_inputs[s].ptr();
                        __ubuf__ rmsnorm_type* ub_output;
                        if constexpr (std::is_same_v<rmsnorm_type, float>)
                            ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs + kNumInputs * num_chunk_channels);
                        else
                            ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs);
                        CombineReductionScope<kTimer> fused_trace(timer, AIV_REDUCE_ISSUE);
                        vf_combine_reduce_sentinel<kConfig.hidden, kSentinelStrideBytes, kSentinelMarkBytes, kHasSharedExperts>(
                            ub_inputs, ub_output, kConfig.num_topk, ub_check_results, deep_gemm::mega_moe::layout::kCombineSentinelU32);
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
                        batch, ub_check_results, deep_gemm::mega_moe::layout::kCombineSentinelU32);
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
                            num_cands, ub_check_results, deep_gemm::mega_moe::layout::kCombineSentinelU32);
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
                                if (asc_load_dev(row_u64 + kRowU64s - 1) == deep_gemm::mega_moe::layout::kCombineSentinelU64 or
                                    asc_load_dev(row_u64 + kFirstMarkU64Offset) == deep_gemm::mega_moe::layout::kCombineSentinelU64) {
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
                            CombineReductionScope<kTimer> trace(timer, AIV_REDUCE_ISSUE);
                            const uint32_t num_routed = static_cast<uint32_t>(asc_popc(routed_valid));
                            const auto ub_inputs = ub_reduce_inputs[check_s].ptr();
                            __ubuf__ rmsnorm_type* ub_output;
                            if constexpr (std::is_same_v<rmsnorm_type, float>)
                                ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs + kNumInputs * num_chunk_channels);
                            else
                                ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs);
                            CombineReductionScope<kTimer> fused_trace(timer, AIV_REDUCE_ISSUE);
                            vf_combine_reduce_sentinel<kConfig.hidden, kSentinelStrideBytes, kSentinelMarkBytes, kHasSharedExperts>(
                                ub_inputs, ub_output, num_routed, ub_check_results, deep_gemm::mega_moe::layout::kCombineSentinelU32);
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
                                        num_routed - kIntactStart, ub_check_results, deep_gemm::mega_moe::layout::kCombineSentinelU32);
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
                                num_routed, ub_check_results, deep_gemm::mega_moe::layout::kCombineSentinelU32);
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
                                vf_check_sentinel_rows<kRowU32s, kStrideU32s, kMarkU32s, false>(dst_ub, 1u, ub_check_results + num_cands, deep_gemm::mega_moe::layout::kCombineSentinelU32);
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
                                               float rms_eps, CombineReductionTimer<kTimer>& timer, const epilogue_fn_t& poll_epilogue = {},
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
            vf_fill_u32<kSentinelTileU32s>(reinterpret_cast<__ubuf__ uint32_t*>(ub_sentinel_tile), deep_gemm::mega_moe::layout::kCombineSentinelU32);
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
