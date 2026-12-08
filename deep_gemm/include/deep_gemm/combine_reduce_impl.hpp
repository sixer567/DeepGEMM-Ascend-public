// Included inside the native or TileXR kernel namespace after its pipe events and timer adapter.
constexpr PipeEvent<PIPE_V, PIPE_S> kSentinelCheckDone{1};
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kSentinelProbeFull{4};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kSentinelTileReady{4};
// Sentinel polling constants (2B BF16 qNaN at +480 of every 512B block, packed tightly into UB)
constexpr uint32_t kSentinelStrideBytes = static_cast<uint32_t>(layout::kNumBufferAlignmentBytes);
constexpr uint32_t kSentinelMarkBytes = static_cast<uint32_t>(sizeof(uint16_t));
constexpr uint32_t kSentinelMarkOffsetBytes = kSentinelStrideBytes - kDataBlockBytes;
constexpr uint32_t kSentinelTileBytes = static_cast<uint32_t>(sizeof(vector_uint16_t));
constexpr uint32_t kSentinelResultBytes = static_cast<uint32_t>(sizeof(vector_uint32_t));
constexpr uint32_t kSentinelPendingWindow = 16u;
constexpr uint64_t kSentinelQuietBackoffCycles = 512u;
constexpr uint64_t kSentinelBackoffMinCycles = 32u;
constexpr uint64_t kSentinelBackoffMaxCycles = 64u;

template <const auto& kWorkspace>
__aicore__ constexpr uint32_t sentinel_token_marks_bytes() {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kTokenBlocks = kConfig.num_topk * (kConfig.hidden * sizeof(bfloat16_t) / kSentinelStrideBytes);
    return aligned(kTokenBlocks * kSentinelMarkBytes, static_cast<uint32_t>(sizeof(vector_uint16_t)));
}

template <const auto& kWorkspace>
__aicore__ constexpr uint32_t sentinel_scratch_bytes() {
    if constexpr (not kWorkspace.config.combine_sentinel)
        return 0;
    return kSentinelTileBytes + kSentinelResultBytes + sentinel_token_marks_bytes<kWorkspace>();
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
__aicore__ constexpr uint32_t final_reduce_stages() {
    constexpr uint32_t kEnd = UBSizeBytes - (kWorkspace.config.combine_sentinel ? sentinel_scratch_bytes<kWorkspace>() : kDataBlockBytes);
    constexpr uint32_t kFit = kEnd / make_reduce_buffer<kWorkspace, false, rmsnorm_type, true>(0, kEnd).size_per_stage();
    return kFit < kMaxReduceStages ? kFit : kMaxReduceStages;
}

// True once all output chunks are issued; when kPreloadStages > 0, preloads ready routes across UB stages
template <const auto& kWorkspace, bool kRMSNorm, bool kFinalCombine = false, uint32_t kPreloadStages = 0,
          typename rmsnorm_type = bfloat16_t, typename slot_t = void, bool kTimer = false>
__aicore__ inline bool advance_combine_reduce(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                              uint32_t num_tokens, CombineReduceState<kWorkspace>& state,
                                              const ub_ptr<bfloat16_t>& ub_reduce_inputs, float rms_eps, CombineReductionTimer<kTimer>& timer,
                                              __gm__ rmsnorm_type* rms_weight = nullptr, uint32_t num_steps = ~0u,
                                              slot_t* slots = nullptr, __ubuf__ uint32_t* ub_check_results = nullptr,
                                              __ubuf__ uint8_t* ub_probe_marks = nullptr,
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
                                uint32_t num_inputs, uint32_t num_channels) __aicore__ {
        CombineReductionScope<kTimer> trace(timer, AIV_REDUCE_ISSUE);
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
        static_assert(kNumInputs < 32, "Preload bitmask requires fewer than 32 inputs");
        if constexpr (kConfig.combine_sentinel) {
            constexpr uint32_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
            constexpr uint32_t kNumSentinelBlocks = kRowBytes / kSentinelStrideBytes;
            constexpr uint32_t kTokenSentinelBlocks = kConfig.num_topk * kNumSentinelBlocks;
            constexpr uint32_t kTokenMarksBytes = sentinel_token_marks_bytes<kWorkspace>();
            constexpr uint32_t kTokenStrideU16s = kTokenMarksBytes / sizeof(uint16_t);
            constexpr uint32_t kRoutedMask = (1u << kConfig.num_topk) - 1u;
            static_assert(kRowBytes % kSentinelStrideBytes == 0);
            const auto res_ptr = reinterpret_cast<__ubuf__ volatile uint32_t*>(ub_check_results);
            auto* poll = slots;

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

                // Single-token batched 1D strided MTE2 probe with 2B compact gather (dst_stride = 2B)
                if (poll->probe_cursor >= poll->pending_count)
                    poll->probe_cursor = 0;
                const uint32_t idx = poll->probe_cursor;
                const auto& p = poll->pending[idx];
                const uint32_t routed_valid = p.valid & kRoutedMask;
                bool ready = true;
                if (routed_valid == kRoutedMask) {
                    const auto gm_tok0 = reinterpret_cast<__gm__ uint8_t*>(
                        combine_routed_input + kConfig.get_combine_m_idx(0, p.tok) * kConfig.hidden);
                    asc_copy_gm2ub_align(ub_probe_marks,
                                         gm_tok0 + kSentinelMarkOffsetBytes,
                                         kTokenSentinelBlocks, kSentinelMarkBytes, 0, 0, false,
                                         asc_load_l2_cache_mode::NOTALLOC_DROP,
                                         kSentinelStrideBytes, kSentinelMarkBytes);
                    notify<PIPE_MTE2, PIPE_V>(kSentinelProbeFull);
                    wait<PIPE_MTE2, PIPE_V>(kSentinelProbeFull);
                    vf_check_packed_sentinel_u16<kTokenSentinelBlocks>(
                        reinterpret_cast<__ubuf__ uint16_t*>(ub_probe_marks),
                        ub_check_results, deep_gemm::mega_moe::layout::kCombineSentinelU16);
                    notify<PIPE_V, PIPE_S>(kSentinelCheckDone);
                    wait<PIPE_V, PIPE_S>(kSentinelCheckDone);
                    const uint32_t hits = res_ptr[0];
                    if (hits != 0) {
                        state.blocking_rank_idx = p.route_rank[0];
                        state.last_sentinel_hits = hits;
                        ready = false;
                    }
                } else if (routed_valid != 0) {
                    // Rare masked-route token: zero ub_probe_marks via SIMD, then compact-gather valid routes and check once
                    vf_fill_u16<kTokenStrideU16s>(reinterpret_cast<__ubuf__ uint16_t*>(ub_probe_marks), uint16_t{0});
                    notify<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
                    wait<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
                    uint32_t mask = routed_valid;
                    uint32_t num_valid = 0;
                    uint8_t first_rank = 0;
                    while (mask != 0) {
                        const uint32_t i = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(mask)));
                        mask &= mask - 1u;
                        if (num_valid == 0)
                            first_rank = p.route_rank[i];
                        const auto gm_row = reinterpret_cast<__gm__ uint8_t*>(
                            combine_routed_input + kConfig.get_combine_m_idx(i, p.tok) * kConfig.hidden);
                        asc_copy_gm2ub_align(ub_probe_marks + num_valid * kNumSentinelBlocks * kSentinelMarkBytes,
                                             gm_row + kSentinelMarkOffsetBytes,
                                             kNumSentinelBlocks, kSentinelMarkBytes, 0, 0, false,
                                             asc_load_l2_cache_mode::NOTALLOC_DROP,
                                             kSentinelStrideBytes, kSentinelMarkBytes);
                        ++ num_valid;
                    }
                    notify<PIPE_MTE2, PIPE_V>(kSentinelProbeFull);
                    wait<PIPE_MTE2, PIPE_V>(kSentinelProbeFull);
                    vf_check_packed_sentinel_u16<kTokenSentinelBlocks>(
                        reinterpret_cast<__ubuf__ uint16_t*>(ub_probe_marks),
                        ub_check_results, deep_gemm::mega_moe::layout::kCombineSentinelU16);
                    notify<PIPE_V, PIPE_S>(kSentinelCheckDone);
                    wait<PIPE_V, PIPE_S>(kSentinelCheckDone);
                    const uint32_t hits = res_ptr[0];
                    if (hits != 0) {
                        state.blocking_rank_idx = first_rank;
                        state.last_sentinel_hits = hits;
                        ready = false;
                    }
                }

                if (not ready) {
                    poll->probe_cursor = (idx + 1u < poll->pending_count) ? (idx + 1u) : 0u;
                    if (poll->probe_cursor == 0u)
                        break;
                    continue;
                }

                const uint32_t tok = p.tok;
                const uint32_t valid = p.valid;
                const uint32_t s = stage_idx;
                stage_idx = (s + 1u) % kPreloadStages;
                wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                if (routed_valid == kRoutedMask) {
                    copy_gm_to_ub(ub_reduce_inputs[s].ptr(),
                                  combine_routed_input + kConfig.get_combine_m_idx(0, tok) * kConfig.hidden,
                                  1, kConfig.num_topk * kConfig.hidden,
                                  kConfig.num_topk * kRowBytes,
                                  asc_load_l2_cache_mode::NOTALLOC_DROP);
                } else {
                    uint32_t rv = routed_valid;
                    uint32_t dst_slot = 0;
                    while (rv != 0) {
                        const uint32_t i = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(rv)));
                        rv &= rv - 1u;
                        copy_gm_to_ub(ub_reduce_inputs[s].ptr() + dst_slot * kConfig.hidden,
                                      combine_routed_input + kConfig.get_combine_m_idx(i, tok) * kConfig.hidden,
                                      1, kConfig.hidden, kRowBytes,
                                      asc_load_l2_cache_mode::NOTALLOC_DROP);
                        ++ dst_slot;
                    }
                }
                if constexpr (kHasSharedExperts) {
                    copy_gm_to_ub(ub_reduce_inputs[s].ptr() + static_cast<uint32_t>(asc_popc(routed_valid)) * kConfig.hidden,
                                  combine_input + kConfig.get_combine_m_idx(kConfig.num_topk, tok) * kConfig.hidden,
                                  1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_DROP);
                }
                emit_chunk(s, tok, 0, static_cast<uint32_t>(asc_popc(valid)), kConfig.hidden);
                poll->pending[idx] = poll->pending[-- poll->pending_count];
                -- state.num_remaining_tokens;
                if (poll->probe_cursor >= poll->pending_count)
                    poll->probe_cursor = 0u;
            }
            return state.num_remaining_tokens == 0;
        } else {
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

struct NoPendingEpilogue {
    __aicore__ __forceinline__ bool operator()() const { return true; }
};

template <const auto& kWorkspace, bool kLowLatency, bool kRMSNorm, typename rmsnorm_type, bool kTimer,
          typename epilogue_fn_t = NoPendingEpilogue>
__aicore__ __forceinline__ void combine_reduce(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                               uint32_t num_tokens, uint32_t rank_idx, uint32_t aiv_idx,
                                               CombineReduceState<kWorkspace>& reduce, __gm__ rmsnorm_type* rms_weight,
                                               float rms_eps, CombineReductionTimer<kTimer>& timer, const epilogue_fn_t& poll_epilogue = {}) {
    constexpr auto& kConfig = kWorkspace.config;
    if constexpr (not kLowLatency or kRMSNorm) {
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
    }
    if constexpr (kRMSNorm) {
        notify<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
        wait<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
    }

    constexpr uint32_t kEnd = UBSizeBytes - (kLowLatency and not kRMSNorm ?
        (kConfig.combine_sentinel ? sentinel_scratch_bytes<kWorkspace>() : kDataBlockBytes) : 0);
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
    static_assert(not kConfig.combine_sentinel or kPreloadStages > 0, "Combine sentinel requires full-row preload stages");

    __ubuf__ uint16_t* ub_sentinel_tile = nullptr;
    __ubuf__ uint32_t* ub_check_results = nullptr;
    __ubuf__ uint8_t* ub_probe_marks = nullptr;
    const uint32_t core_idx = aiv_idx >> 1;
    uint64_t sentinel_epoch = 0;
    uint64_t combine_bank_row_offset = 0;
    bool aiv1_push_done = true;
    bool prev_bank_reset_pending = false;
    uint32_t prev_reset_tokens = 0;
    if constexpr (kConfig.combine_sentinel) {
        constexpr uint32_t kTileAddr = UBSizeBytes - kSentinelTileBytes;
        constexpr uint32_t kResultAddr = kTileAddr - kSentinelResultBytes;
        constexpr uint32_t kMarksAddr = kResultAddr - sentinel_token_marks_bytes<kWorkspace>();
        ub_sentinel_tile = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uint64_t>(kTileAddr));
        ub_check_results = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(kResultAddr));
        ub_probe_marks = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uint64_t>(kMarksAddr));
        sentinel_epoch = asc_load_dev(kWorkspace.dispatch_epoch.get_ptr(buffer));
        combine_bank_row_offset = kConfig.get_combine_bank_row_offset(sentinel_epoch);
        aiv1_push_done = (aiv_idx & 1u) != 0;
        if ((aiv_idx & 1u) == 0 and sentinel_epoch > 1u) {
            const uint32_t prev_tokens = static_cast<uint32_t>(asc_load_dev(&kWorkspace.retired.get_ptr(buffer)->reserved));
            prev_reset_tokens = min(prev_tokens, kConfig.num_max_tokens_per_rank);
            if (prev_reset_tokens > core_idx) {
                vf_fill_u16<kSentinelTileBytes / sizeof(uint16_t)>(ub_sentinel_tile, deep_gemm::mega_moe::layout::kCombineSentinelU16);
                notify<PIPE_V, PIPE_MTE3>(kSentinelTileReady);
                wait<PIPE_V, PIPE_MTE3>(kSentinelTileReady);
                prev_bank_reset_pending = true;
            }
        }
    }
    struct PreloadSlot { uint32_t tok = ~0u, valid = 0, pending = 0, meta[kConfig.num_topk]{}; };
    struct SentinelPendingEntry { uint32_t tok = ~0u, valid = 0; uint8_t route_rank[kConfig.num_topk]{}; };
    struct SentinelPollState {
        SentinelPendingEntry pending[kSentinelPendingWindow]{};
        uint32_t pending_count = 0, probe_cursor = 0;
    };
    PreloadSlot slots[kConfig.combine_sentinel ? 1 : (kPreloadStages ? kPreloadStages : 1)]{};
    SentinelPollState sentinel_poll{};
    uint64_t sentinel_backoff = kSentinelBackoffMinCycles;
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
            for (uint32_t rtok = core_idx; rtok < prev_reset_tokens; rtok += kNumAICores) {
                const auto gm_tok0 = reinterpret_cast<__gm__ uint8_t*>(
                    prev_bank_input + kConfig.get_combine_m_idx(0, rtok) * kConfig.hidden);
                constexpr uint32_t kMarksPerTile = kSentinelTileBytes / kSentinelMarkBytes;
                for (uint32_t mark_idx = 0; mark_idx < kTokenSentinelBlocks; mark_idx += kMarksPerTile) {
                    asc_copy_ub2gm_align(gm_tok0 + kSentinelMarkOffsetBytes + mark_idx * kSentinelStrideBytes,
                                         ub_sentinel_u8, min(kMarksPerTile, kTokenSentinelBlocks - mark_idx), kSentinelMarkBytes,
                                         asc_store_l2_cache_mode::NOTALLOC_CLEAN, kSentinelStrideBytes, kSentinelMarkBytes);
                }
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
            const bool reduce_done = advance_combine_reduce<kWorkspace, kRMSNorm, true, kPreloadStages>(
                buffer, output, num_tokens, reduce, ub_reduce_inputs, rms_eps, timer, rms_weight, ~0u, &sentinel_poll,
                ub_check_results, ub_probe_marks, combine_bank_row_offset);
            if (epilogue_done and reduce_done)
                return true;
            if (reduce.num_remaining_tokens != prev_rem) {
                sentinel_backoff = kSentinelBackoffMinCycles;
            } else {
                comm::backoff(sentinel_backoff);
                sentinel_backoff = min(sentinel_backoff << 1, kSentinelBackoffMaxCycles);
            }
            return false;
        } else {
            const uint32_t prev_rem = reduce.num_remaining_tokens;
            const bool reduce_done = advance_combine_reduce<kWorkspace, kRMSNorm, true, kPreloadStages>(
                buffer, output, num_tokens, reduce, ub_reduce_inputs, rms_eps, timer, rms_weight, ~0u, slots);
            if (poll_epilogue() and reduce_done)
                return true;
            if constexpr (kLowLatency) {
                if (reduce.num_remaining_tokens == prev_rem) {
                    comm::backoff();
                }
            }
            return false;
        }
    }, [&]() __aicore__ {
        if (kConfig.num_shared_experts > 0 and not reduce.shared_output_ready) {
            comm::print_local_timeout(rank_idx);
            return;
        }
        // This is the last observed blocker; token_idx already points to the next probe
        const uint32_t peer_idx = reduce.blocking_rank_idx;
        if constexpr (kConfig.combine_sentinel) {
            comm::print_peer_timeout(rank_idx, aiv_idx, peer_idx, reduce.last_sentinel_hits, false);
        } else {
            comm::print_peer_timeout(rank_idx, aiv_idx, peer_idx,
                asc_load_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx)), false);
        }
    });

    timer.end(AIV_FINAL_REDUCE_POLL);
    if constexpr (not kConfig.combine_sentinel) {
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
