#pragma once

#include <cstdint>
#include <type_traits>

#include <deep_gemm/common.hpp>

namespace deep_gemm::ep64_dispatch::layout {

// Logical blocks keep the GM stride and task count independent of the MAD shape
constexpr uint32_t BLOCK_M = 256, BLOCK_N = 256;
constexpr uint32_t kNumCompletionMBlocks = 16;
constexpr uint32_t kNumProgressShards = 4;
constexpr uint8_t kMetadataPrefixesReady = 1, kMetadataComplete = 2;
constexpr uint32_t kNumMaxRanks = 256, kNumMaxExperts = 1024, kNumMaxLocalExperts = 512;

struct SymBuffer {
    int64_t base;
    uint32_t rank_idx;
    __gm__ int64_t* offsets;
    __gm__ uint64_t* dispatch_batched_write_channels = nullptr;
    __gm__ void* combine_urma_channels = nullptr;
    __gm__ int32_t* combine_urma_rows = nullptr;

#if defined(__CCE__) || defined(__CLION_IDE__)
    // Map through the caller's UB copy of the peer offsets
    template <typename ptr_t, typename offset_ptr_t>
    static constexpr __aicore__ __attribute__((always_inline)) ptr_t map(ptr_t ptr, uint32_t dst_rank_idx, offset_ptr_t offsets) {
        const uint64_t address = __builtin_bit_cast(uint64_t, ptr) + offsets[dst_rank_idx];
        return __builtin_bit_cast(ptr_t, address);
    }
#endif
};

// Align major GM buffer regions to 512 bytes; L2 sectors are 128 bytes
constexpr uint64_t kNumBufferAlignmentBytes = 512;

// SIMT threads per metadata VF
constexpr uint32_t kNumDispatchThreads = 512;
constexpr uint32_t kDispatchBatchWorkers = 8;
constexpr uint32_t kDispatchMapHeaderWords = 2;
constexpr uint32_t kDispatchExpertStampBits = 16;

constexpr __aicore__ uint64_t dispatch_expert_stamp(uint64_t epoch, uint32_t expert_limit) {
    return (epoch << kDispatchExpertStampBits) | expert_limit;
}

constexpr __aicore__ uint64_t merged_dispatch_map_bytes(uint64_t map_rows) {
    return aligned((map_rows + kDispatchMapHeaderWords) * sizeof(uint32_t), kDataBlockBytes);
}

constexpr __aicore__ uint64_t dispatch_expert_segment_bytes(uint32_t hidden, uint32_t sf_pairs, uint64_t rows) {
    const uint64_t row_bytes = hidden + static_cast<uint64_t>(sf_pairs) * sizeof(int16_t);
    return rows == 0 ? 0 : aligned(merged_dispatch_map_bytes(rows) + rows * row_bytes, kDataBlockBytes);
}

// Packed count: arrivals [31:24], value [23:0]
constexpr uint32_t kCountArrivalBit = 1u << 24;
constexpr uint32_t kCountValueMask = kCountArrivalBit - 1;
// Fast-metadata slots assume unique experts per token and num_tokens <= kNumFastSrcSlotsPerExpert
constexpr uint32_t kRecordArrivalBit = 1u << 31, kNumFastSrcSlotsPerExpert = kNumCompletionMBlocks * BLOCK_M;

constexpr uint32_t kDispatchExpertChunkRows = 16;
constexpr uint32_t kDispatchExpertChunkStampBits = 18;
constexpr uint32_t kDispatchExpertChunksPerExpert = kNumFastSrcSlotsPerExpert / kDispatchExpertChunkRows;
static_assert(kNumFastSrcSlotsPerExpert % kDispatchExpertChunkRows == 0);
static_assert(kNumMaxLocalExperts * kDispatchExpertChunksPerExpert < (1U << kDispatchExpertChunkStampBits));

constexpr __aicore__ uint32_t dispatch_expert_chunk_ordinal(uint32_t expert, uint32_t source_row) {
    return expert * kDispatchExpertChunksPerExpert + source_row / kDispatchExpertChunkRows + 1;
}

constexpr __aicore__ uint64_t dispatch_expert_chunks_bytes(uint32_t hidden, uint32_t sf_pairs, uint32_t rows) {
    const auto full_chunk = dispatch_expert_segment_bytes(hidden, sf_pairs, kDispatchExpertChunkRows);
    return rows / kDispatchExpertChunkRows * full_chunk +
        dispatch_expert_segment_bytes(hidden, sf_pairs, rows % kDispatchExpertChunkRows);
}

struct DispatchSourceRow {
    uint32_t rank;
    uint32_t slot;
};

// One round takes the next slot from each source that still has rows.
// Find the round containing this logical row without scanning past empty slots.
constexpr __aicore__ DispatchSourceRow dispatch_source_round_row(
        const uint32_t* counts, uint32_t num_ranks, uint32_t max_count, uint32_t row) {
    uint32_t first = 0, last = max_count, rows_before = 0;
    while (first + 1 < last) {
        const uint32_t mid = first + (last - first) / 2;
        uint32_t prefix = 0;
        for (uint32_t source = 0; source < num_ranks; ++source)
            prefix += counts[source] < mid ? counts[source] : mid;
        if (prefix <= row) {
            first = mid;
            rows_before = prefix;
        } else {
            last = mid;
        }
    }
    uint32_t offset = row - rows_before;
    for (uint32_t source = 0; source < num_ranks; ++source) {
        if (counts[source] > first) {
            if (offset == 0)
                return {source, first};
            --offset;
        }
    }
    return {num_ranks, 0};
}

// Routed progress counts cores or GEMM N blocks
enum ProgressStage : uint32_t {
    kDispatched,    // Linear1 inputs ready
    kLinear1Ready,  // Quantized Linear2 inputs ready
    kLinear2Ready,  // BF16 expert outputs ready
    kCombineSent,   // AIV1 MTE3 stores have completed a producer prefix
    kNumProgressStages
};

// Keep capacity calculations independent of include order
template <typename lhs_t, typename rhs_t>
static constexpr __aicore__ auto ceil_div(lhs_t value, rhs_t divisor) -> decltype(value + divisor) {
    return (value + divisor - 1) / divisor;
}

// Fixed shape and registered token capacity
struct Config {
    uint32_t num_ranks;
    uint32_t num_experts;
    uint32_t num_shared_experts;
    uint32_t num_max_tokens_per_rank;
    uint32_t num_topk;
    uint32_t hidden;
    uint32_t intermediate_hidden;
    bool combine_sentinel = false;

    const uint32_t num_combine_banks = combine_sentinel ? 2u : 1u;
    const uint64_t num_routed_combine_rows = static_cast<uint64_t>(num_max_tokens_per_rank) * num_topk;
    const uint32_t shared_intermediate_hidden = num_shared_experts * intermediate_hidden;
    const uint32_t num_input_sf_pairs = hidden / MX_SF_DIVISOR;

    // Reserve complete sectors of packed index/weight entries
    const uint32_t num_src_slots_per_expert = aligned(num_max_tokens_per_rank * num_topk, uint32_t{kL2SectorBytes / sizeof(uint64_t)});
    const uint64_t num_src_indices = static_cast<uint64_t>(num_experts) * num_src_slots_per_expert;
    const uint32_t num_padded_shared_rows = aligned(num_max_tokens_per_rank, BLOCK_M);

    const uint32_t num_max_shared_m_blocks = num_shared_experts > 0 ? ceil_div(num_max_tokens_per_rank, BLOCK_M) : 0;
    const uint64_t num_full_pool_rows = get_num_max_m_blocks() * BLOCK_M;

    // Size from the registered limit, not active T
    const uint64_t num_ring_rows = static_cast<uint64_t>(get_num_ring_blocks()) * BLOCK_M;

    // Source-prefix row strides in uint32_t elements, for UB and GM respectively
    const uint64_t src_m_end_ub_stride = aligned(num_ranks, 32 / sizeof(uint32_t));
    const uint64_t src_m_end_gm_stride = aligned(src_m_end_ub_stride, kL2SectorBytes / sizeof(uint32_t));

    // N-block counts used by all three pipelines
    constexpr __aicore__ uint32_t get_num_linear1_n_blocks() const { return intermediate_hidden / (BLOCK_N / 2); }
    constexpr __aicore__ uint32_t get_num_linear2_n_blocks() const { return hidden / BLOCK_N; }
    constexpr __aicore__ uint32_t get_num_shared_linear1_n_blocks() const { return shared_intermediate_hidden / (BLOCK_N / 2); }

    // Reserve for the larger of normal (BLOCK_M) and low-latency (BLOCK_M / 2, T <= kNumFastSrcSlotsPerExpert)
    constexpr __aicore__ uint64_t get_num_max_m_blocks() const {
        const uint64_t normal_blocks = ceil_div(static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank * num_topk, BLOCK_M);
        const uint32_t ll_tokens = num_max_tokens_per_rank < kNumFastSrcSlotsPerExpert ? num_max_tokens_per_rank : kNumFastSrcSlotsPerExpert;
        const uint64_t ll_blocks = ceil_div(static_cast<uint64_t>(num_ranks) * ll_tokens * num_topk, BLOCK_M / 2);
        return (normal_blocks > ll_blocks ? normal_blocks : ll_blocks) + num_experts / num_ranks;
    }

    template <bool kLowLatency>
    constexpr __aicore__ __attribute__((always_inline)) uint32_t get_routed_m_blocks(uint32_t num_tokens) const {
        return ceil_div(num_tokens, BLOCK_M);
    }

    constexpr __aicore__ uint32_t get_num_max_progress_blocks() const {
        return num_max_shared_m_blocks + get_num_max_m_blocks();
    }

    constexpr __aicore__ uint32_t get_num_ring_blocks() const {
        // Linear2 head, block-boundary rounding and one extra Linear1 wave of lookahead
        const uint32_t num_compute_blocks = 1 + ceil_div(kNumAICores, hidden / BLOCK_N) + ceil_div(3 * kNumAICores, intermediate_hidden / (BLOCK_N / 2));
        // Keep a filling batch and a completion-pending batch beyond the compute window
        const uint32_t num_ring_blocks = aligned(num_compute_blocks + 2 * kNumCompletionMBlocks, kNumCompletionMBlocks);
        return get_num_max_m_blocks() < num_ring_blocks ? static_cast<uint32_t>(get_num_max_m_blocks()) : num_ring_blocks;
    }

    // Coordinates within the registered GM layout
    constexpr __aicore__ __attribute__((always_inline)) uint32_t get_progress_idx(ProgressStage stage, uint32_t progress_slot_idx, uint32_t shard_idx, uint32_t num_max_progress_blocks) const {
        return (stage * num_max_progress_blocks + progress_slot_idx) * kNumProgressShards + shard_idx;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_src_metadata_idx(
        uint32_t local_expert_idx, uint32_t src_rank_idx, uint32_t src_slot_idx, uint32_t num_slots = 0) const {
        // Interleave half-sector groups across all experts for each source.
        const uint64_t src_idx = static_cast<uint64_t>(src_rank_idx) * (num_slots ? num_slots : num_src_slots_per_expert) + src_slot_idx;
        return (src_idx / 8 * (num_experts / num_ranks) + local_expert_idx) * 8 + src_idx % 8;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_expert_recv_idx(uint32_t src_rank_idx, uint32_t local_expert_idx) const {
        // Use fixed source slices within the existing count allocation.
        return static_cast<uint64_t>(src_rank_idx) * (kNumMaxExperts / num_ranks) + local_expert_idx;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_combine_bank_row_offset(uint64_t epoch) const {
        return combine_sentinel ? (epoch & 1u) * num_routed_combine_rows : 0u;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_combine_m_idx(uint64_t slot_idx, uint64_t token_idx) const {
        if (combine_sentinel)
            return slot_idx < num_topk ? token_idx * num_topk + slot_idx : num_combine_banks * num_routed_combine_rows + token_idx;
        return slot_idx * num_max_tokens_per_rank + token_idx;
    }

    constexpr __aicore__ uint32_t get_ring_block_idx(uint32_t pool_block_idx) const {
        const uint32_t num_ring_blocks = get_num_ring_blocks();
        return num_ring_blocks == get_num_max_m_blocks() ? pool_block_idx : pool_block_idx % num_ring_blocks;
    }

    constexpr __aicore__ uint64_t get_ring_m_idx(uint32_t pool_block_idx, uint32_t m_idx_in_block = 0) const {
        return static_cast<uint64_t>(get_ring_block_idx(pool_block_idx)) * BLOCK_M + m_idx_in_block;
    }
};

// Typed GM range with a fixed byte stride
template <typename dtype_t, uint64_t kStrideBytes = sizeof(dtype_t)>
struct Buffer {
    static_assert(kStrideBytes >= sizeof(dtype_t) and kStrideBytes % alignof(dtype_t) == 0);
    uint64_t offset;

    constexpr __aicore__ Buffer(uint64_t& next_offset, uint64_t num_elements, uint64_t alignment = kStrideBytes):
        offset(aligned(next_offset, alignment)) { next_offset = offset + num_elements * kStrideBytes; }

    // entry_idx uses kStrideBytes even when view_t changes
    // Buffer<uint32_t>::get_ptr<uint64_t>(base, i) advances by i * 4 bytes
    template <typename view_t = dtype_t, typename base_t>
    constexpr __aicore__ __attribute__((always_inline)) __gm__ view_t* get_ptr(base_t base, uint64_t entry_idx = 0) const {
        static_assert(std::is_pointer_v<base_t> or std::is_same_v<base_t, uint64_t>,
                      "Buffer base must be a pointer or a uint64_t address");

        // Preserve the base type through CANN lowering
        const auto address = __builtin_bit_cast(uintptr_t, base) + offset + entry_idx * kStrideBytes;
        return __builtin_bit_cast(__gm__ view_t*, address);
    }
};

struct LinearWeights {
    __gm__ const uint8_t* data;
    __gm__ const int16_t* sf;
};

struct Weights {
    LinearWeights l1;
    LinearWeights l2;
    LinearWeights shared_l1;
    LinearWeights shared_l2;
};

struct RetiredState {
    uint64_t epoch, num_experts, metadata_end, reserved;
};

struct DispatchPackDescriptor {
    uint64_t epoch;
    uint64_t packed_row_start;
    uint32_t rows;
    uint32_t map_peer;
};

struct DispatchRouteSummary {
    uint64_t fingerprint;
    uint32_t rows;
};

struct DispatchExpertSource {
    uint64_t epoch;
    uint32_t rows;
};

struct DispatchExpertDescriptor {
    uint64_t ready_stamp;
    uint64_t offset;
    uint32_t rows;
};

// GM workspace layout; all offsets are relative to the allocation base
struct Workspace {
private:
    // Host and device use the same storage layout
#ifdef __CCE__
    using fp8_t = float8_e4m3_t;
    using bf16_t = bfloat16_t;
#else
    using fp8_t = uint8_t;
    using bf16_t = uint16_t;
#endif

public:
    struct FP8Buffer {
        Buffer<fp8_t> data;
        Buffer<int16_t> sf;

        constexpr __aicore__ FP8Buffer(uint64_t& offset, uint64_t num_rows, uint32_t num_cols):
            data{offset, num_rows * num_cols, kNumBufferAlignmentBytes},
            sf{offset, num_rows * ceil_div(num_cols, MX_SF_DIVISOR), kNumBufferAlignmentBytes} {}
    };

    Config config;
    uint32_t num_max_progress_blocks;
    bool dispatch_urma_write_batched;
    bool dispatch_urma_write_peer_owner;
    uint32_t dispatch_urma_window;
    bool dispatch_urma_route_cache;
    bool dispatch_urma_first_block;
    bool dispatch_urma_reclaim_batches;
    bool dispatch_urma_direct_first_x;
    bool dispatch_urma_post_only;
    bool dispatch_urma_first_block_mte;
    bool dispatch_urma_merge_payload;
    bool dispatch_urma_expert_segments;
    bool dispatch_urma_interleave_pull;
    bool dispatch_urma_prioritize_epilogue;
    bool dispatch_urma_pack_after_recv_counts;

    // Control and count snapshots have fixed positions across payload layouts
    uint64_t next_offset = 0;
    Buffer<uint64_t, kL2SectorBytes> dispatch_epoch{next_offset, 1};
    Buffer<RetiredState, kL2SectorBytes> retired{next_offset, 1};
    Buffer<uint64_t, kL2SectorBytes> combine_ready_prefix{next_offset, kNumMaxRanks};
    // Zero means absent; kCountArrivalBit | count publishes a record set, including count zero
    Buffer<uint32_t> expert_recv_count{next_offset, kNumMaxExperts};
    Buffer<uint32_t> expert_recv_stats{next_offset, kNumMaxExperts};
    Buffer<uint64_t> fast_src_metadata{next_offset, static_cast<uint64_t>(kNumMaxExperts) * kNumFastSrcSlotsPerExpert, kNumBufferAlignmentBytes};
    Buffer<uint32_t> routed_m_block_count{next_offset, 1, kL2SectorBytes};

    // Keep each source AIV1's ready epoch at a fixed offset across payload views.
    Buffer<uint64_t, kL2SectorBytes> dispatch_inbox_ready{
        next_offset, dispatch_urma_write_batched and not dispatch_urma_expert_segments
            ? static_cast<uint64_t>(config.num_ranks) * kNumAICores : 0,
        dispatch_urma_write_batched and not dispatch_urma_expert_segments ? kL2SectorBytes : 1};

    // Index by packing worker and destination rank. Descriptor offsets are shared across payload views.
    Buffer<DispatchPackDescriptor, kL2SectorBytes> dispatch_pack_descriptors{
        next_offset, dispatch_urma_write_peer_owner and not dispatch_urma_expert_segments
            ? static_cast<uint64_t>(kDispatchBatchWorkers) * config.num_ranks : 0,
        dispatch_urma_write_peer_owner and not dispatch_urma_expert_segments ? kL2SectorBytes : 1};

    Buffer<uint64_t, kL2SectorBytes> dispatch_window_epoch{
        next_offset, dispatch_urma_window != 0 ? config.num_ranks : 0, dispatch_urma_window != 0 ? kL2SectorBytes : 1};
    Buffer<uint64_t, kL2SectorBytes> dispatch_route_cache_ready{
        next_offset, dispatch_urma_route_cache and not dispatch_urma_expert_segments ? kDispatchBatchWorkers : 0,
        dispatch_urma_route_cache and not dispatch_urma_expert_segments ? kL2SectorBytes : 1};

    // Fixed offsets keep the epoch words distinct from payload across base views.
    Buffer<DispatchExpertSource, kL2SectorBytes> dispatch_expert_source{
        next_offset, dispatch_urma_expert_segments ? kNumMaxExperts : 0,
        dispatch_urma_expert_segments ? kL2SectorBytes : 1};
    Buffer<DispatchExpertDescriptor, kL2SectorBytes> dispatch_expert_descriptors{
        next_offset, dispatch_urma_expert_segments ? kNumMaxExperts : 0,
        dispatch_urma_expert_segments ? kL2SectorBytes : 1};
    Buffer<uint64_t, kL2SectorBytes> dispatch_expert_inbox_ready{
        next_offset, dispatch_urma_expert_segments ? config.num_ranks : 0,
        dispatch_urma_expert_segments ? kL2SectorBytes : 1};

    // Fixed control offsets let consecutive views publish requests safely.
    Buffer<uint64_t, kL2SectorBytes> dispatch_first_request_ready{
        next_offset, dispatch_urma_first_block ? config.num_ranks : 0, dispatch_urma_first_block ? kL2SectorBytes : 1};
    Buffer<uint32_t> dispatch_first_requests{
        next_offset, dispatch_urma_first_block ? uint64_t{config.num_ranks} * (BLOCK_M + 1) : 0,
        dispatch_urma_first_block ? kNumBufferAlignmentBytes : 1};
    Buffer<DispatchPackDescriptor, kL2SectorBytes> dispatch_first_descriptors{
        next_offset, dispatch_urma_first_block ? kDispatchBatchWorkers * config.num_ranks : 0,
        dispatch_urma_first_block ? kL2SectorBytes : 1};
    Buffer<uint64_t, kL2SectorBytes> dispatch_first_inbox_ready{
        next_offset, dispatch_urma_first_block ? uint64_t{config.num_ranks} * kNumAICores : 0,
        dispatch_urma_first_block ? kL2SectorBytes : 1};

    // Reserved by the base; only active counters are reset by the kernel.
    struct {
        Buffer<uint32_t, kL2SectorBytes> blocks;
        Buffer<uint32_t, kL2SectorBytes> num_issued_gemms;
        Buffer<uint8_t, kL2SectorBytes> metadata_ready;
    } progress{
        .blocks = {next_offset, static_cast<uint64_t>(kNumProgressStages) * num_max_progress_blocks * kNumProgressShards},
        .num_issued_gemms = {next_offset, kNumAICores},
        .metadata_ready = {next_offset, kNumAICores},
    };

    Buffer<uint32_t> expert_src_m_end{next_offset, (config.num_experts / config.num_ranks) * config.src_m_end_gm_stride, kNumBufferAlignmentBytes};
    // Indexed by routed logical block, independent of the input ring slot.
    Buffer<uint32_t, kL2SectorBytes> routed_input_requested{
        next_offset, dispatch_urma_prioritize_epilogue ? num_max_progress_blocks : 0,
        dispatch_urma_prioritize_epilogue ? kL2SectorBytes : 1};
    Buffer<uint32_t> expert_src_m_stride{next_offset, config.num_experts / config.num_ranks, kL2SectorBytes};
    Buffer<uint32_t> expert_uniform_src_counts{next_offset, dispatch_urma_prioritize_epilogue ? config.num_experts / config.num_ranks : 0,
        dispatch_urma_prioritize_epilogue ? kL2SectorBytes : 1};
    // Per expert/source/slot: weight bits [63:32], source token-topk index [31:0]
    Buffer<uint64_t> src_token_metadata{next_offset, config.num_src_indices, kNumBufferAlignmentBytes};
    Buffer<uint32_t> expert_token_topk_idx{next_offset, config.num_src_indices, kNumBufferAlignmentBytes};

    struct {
        FP8Buffer acts;
        Buffer<int64_t> topk_idx;
        Buffer<float> topk_weights;
    } input{
        .acts = {next_offset, config.num_max_tokens_per_rank, config.hidden},
        .topk_idx = {next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk, kNumBufferAlignmentBytes},
        .topk_weights = {next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk, kNumBufferAlignmentBytes},
    };

    struct {
        FP8Buffer l1_acts;

        // Metadata uses logical rows and never wraps
        Buffer<float> topk_weights;
        Buffer<uint32_t> src_metadata;

        // Input SF is token-major; quantized Linear2 SF is K-major within each M-block
        FP8Buffer l2_acts;
        Buffer<bf16_t> output;
    } routed{
        .l1_acts = {next_offset, config.num_ring_rows, config.hidden},
        .topk_weights = {next_offset, config.num_full_pool_rows, kNumBufferAlignmentBytes},
        .src_metadata = {next_offset, config.num_full_pool_rows, kNumBufferAlignmentBytes},
        .l2_acts = {next_offset, config.num_ring_rows, config.intermediate_hidden},
        .output = {next_offset, config.num_ring_rows * config.hidden, kNumBufferAlignmentBytes},
    };

    // One BF16 slot per route, plus one combined shared slot
    Buffer<bf16_t> combine_input{
        next_offset, (config.num_combine_banks * config.num_routed_combine_rows +
                      (config.num_shared_experts > 0 ? config.num_max_tokens_per_rank : 0u)) * config.hidden,
        kNumBufferAlignmentBytes};

    // Shared Linear2 inputs; Linear1 reads original tokens
    FP8Buffer shared_l2_acts{next_offset, config.num_shared_experts > 0 ? config.num_padded_shared_rows : 0, config.shared_intermediate_hidden};

    // Per token/topk: rank [31:24], block [23:0]; block 0xffffff waits for the rank, UINT32_MAX masks the route
    Buffer<uint32_t> token_dst_metadata{
        next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk, kNumBufferAlignmentBytes};

    // Each worker compacts its strided share of tokens into a separate slice.
    // Pad each slice to keep its token map in separate 32-byte blocks.
    const uint64_t dispatch_batch_stride = dispatch_urma_write_batched and not dispatch_urma_expert_segments
        ? aligned(ceil_div(config.num_max_tokens_per_rank, kDispatchBatchWorkers), 8U) : 0;
    const uint64_t dispatch_send_rows = dispatch_batch_stride * kDispatchBatchWorkers;
    const uint64_t dispatch_inbox_rows_per_source = dispatch_send_rows;
    const uint64_t dispatch_inbox_rows = config.num_ranks * dispatch_inbox_rows_per_source;
    const uint64_t dispatch_batch_alignment = dispatch_urma_write_batched and not dispatch_urma_expert_segments
        ? kNumBufferAlignmentBytes : 1;
    const uint64_t separate_inbox_rows = dispatch_urma_merge_payload ? 0 : dispatch_inbox_rows;
    const uint64_t separate_inbox_alignment = dispatch_urma_merge_payload ? 1 : dispatch_batch_alignment;
    Buffer<fp8_t> dispatch_inbox_x{next_offset, separate_inbox_rows * config.hidden, separate_inbox_alignment};
    Buffer<int16_t> dispatch_inbox_sf{next_offset, separate_inbox_rows * config.num_input_sf_pairs, separate_inbox_alignment};
    Buffer<uint32_t> dispatch_inbox_map{next_offset, separate_inbox_rows, separate_inbox_alignment};

    // A merged slice stores its header and map, then compact X and SF, inside
    // one reserved span per source rank and packing worker.
    const uint64_t dispatch_merged_slot_bytes = dispatch_urma_merge_payload and not dispatch_urma_expert_segments
        ? aligned(merged_dispatch_map_bytes(dispatch_batch_stride) +
                  dispatch_batch_stride * (config.hidden + uint64_t{config.num_input_sf_pairs} * sizeof(int16_t)), kDataBlockBytes) : 0;
    Buffer<uint8_t> dispatch_merged_inbox{
        next_offset, uint64_t{config.num_ranks} * kDispatchBatchWorkers * dispatch_merged_slot_bytes,
        dispatch_urma_merge_payload and not dispatch_urma_expert_segments ? kNumBufferAlignmentBytes : 1};

    constexpr __aicore__ uint64_t dispatch_merged_offset(uint32_t source_rank, uint32_t worker) const {
        return dispatch_merged_inbox.offset +
            (uint64_t{source_rank} * kDispatchBatchWorkers + worker) * dispatch_merged_slot_bytes;
    }

    // Each token can have at most one packed copy per remote destination, bounded by top-k.
    const uint64_t dispatch_owner_rows_per_worker = dispatch_urma_write_peer_owner
        ? dispatch_batch_stride * (config.num_topk < config.num_ranks - 1 ? config.num_topk : config.num_ranks - 1) : 0;
    const uint64_t dispatch_send_payload_rows = dispatch_urma_write_peer_owner
        ? dispatch_owner_rows_per_worker * kDispatchBatchWorkers : dispatch_send_rows;
    const uint64_t dispatch_send_map_stride = dispatch_urma_merge_payload and not dispatch_urma_expert_segments
        ? merged_dispatch_map_bytes(dispatch_batch_stride) / sizeof(uint32_t) : dispatch_batch_stride;
    const uint64_t dispatch_send_map_rows = dispatch_send_map_stride * kDispatchBatchWorkers *
        (dispatch_urma_write_peer_owner ? config.num_ranks : 1);
    Buffer<fp8_t> dispatch_send_x{next_offset, dispatch_send_payload_rows * config.hidden, dispatch_batch_alignment};
    Buffer<int16_t> dispatch_send_sf{next_offset, dispatch_send_payload_rows * config.num_input_sf_pairs, dispatch_batch_alignment};
    Buffer<uint32_t> dispatch_send_map{next_offset, dispatch_send_map_rows, dispatch_batch_alignment};

    // Each original token row owns one 32-bit mask word per 32 destination ranks.
    const uint32_t dispatch_reuse_mask_words = dispatch_urma_write_batched and not dispatch_urma_expert_segments
        ? ceil_div(config.num_ranks, 32U) : 0;
    Buffer<uint32_t> dispatch_reuse_masks{next_offset, dispatch_send_rows * dispatch_reuse_mask_words, dispatch_batch_alignment};
    Buffer<DispatchRouteSummary> dispatch_route_summaries{
        next_offset, dispatch_urma_route_cache and not dispatch_urma_expert_segments
            ? static_cast<uint64_t>(kDispatchBatchWorkers) * config.num_ranks : 0,
        dispatch_urma_route_cache and not dispatch_urma_expert_segments ? kNumBufferAlignmentBytes : 1};
    // Both packet regions share the activation/scale storage. Their maps are independent.
    Buffer<uint32_t> dispatch_first_inbox_map{
        next_offset, dispatch_urma_first_block ? dispatch_inbox_rows : 0, dispatch_urma_first_block ? kNumBufferAlignmentBytes : 1};
    Buffer<uint32_t> dispatch_first_send_map{
        next_offset, dispatch_urma_first_block ? dispatch_send_map_rows : 0, dispatch_urma_first_block ? kNumBufferAlignmentBytes : 1};
    Buffer<uint32_t> dispatch_first_masks{
        next_offset, dispatch_urma_first_block ? dispatch_send_rows : 0, dispatch_urma_first_block ? kNumBufferAlignmentBytes : 1};

    // One peer can receive up to min(topk, experts per rank) routes per input
    // token. Reserve each expert's header and both rounds of alignment.
    const uint32_t dispatch_experts_per_rank = config.num_experts / config.num_ranks;
    const uint32_t dispatch_expert_max_routes_per_token =
        config.num_topk < dispatch_experts_per_rank ? config.num_topk : dispatch_experts_per_rank;
    const uint64_t dispatch_expert_row_bytes = config.hidden + static_cast<uint64_t>(config.num_input_sf_pairs) * sizeof(int16_t);
    const uint64_t dispatch_expert_max_rows = static_cast<uint64_t>(config.num_max_tokens_per_rank) * dispatch_expert_max_routes_per_token;
    // Each nonempty expert contributes at most one short chunk.
    const uint64_t dispatch_expert_max_segments = dispatch_urma_prioritize_epilogue
        ? (dispatch_expert_max_rows + (kDispatchExpertChunkRows - 1) * dispatch_experts_per_rank) / kDispatchExpertChunkRows
        : dispatch_experts_per_rank;
    const uint64_t dispatch_expert_peer_bytes = dispatch_urma_expert_segments
        ? aligned(dispatch_expert_max_rows * (dispatch_expert_row_bytes + sizeof(uint32_t)) +
                dispatch_expert_max_segments *
                    (2 * kDataBlockBytes + kDispatchMapHeaderWords * sizeof(uint32_t)), kDataBlockBytes) : 0;
    Buffer<uint8_t> dispatch_expert_send{
        next_offset, config.num_ranks * dispatch_expert_peer_bytes, dispatch_urma_expert_segments ? kNumBufferAlignmentBytes : 1};
    Buffer<uint8_t> dispatch_expert_inbox{
        next_offset, config.num_ranks * dispatch_expert_peer_bytes, dispatch_urma_expert_segments ? kNumBufferAlignmentBytes : 1};

    // One address per logical row in routed block zero. The producer publishes
    // this table with the existing block-ready counter after staging the scales.
    Buffer<uint64_t> first_gmm1_x_rows{
        next_offset, dispatch_urma_direct_first_x ? BLOCK_M : 0,
        dispatch_urma_direct_first_x ? kL2SectorBytes : 1};

    const uint64_t num_aligned_bytes = aligned(next_offset, 2 * 1024 * 1024);

    constexpr __aicore__ Workspace(Config config, uint32_t num_max_progress_blocks = 0, bool dispatch_urma_write_batched = false,
                                   bool dispatch_urma_write_peer_owner = false, uint32_t dispatch_urma_window = 0,
                                   bool dispatch_urma_route_cache = false, bool dispatch_urma_first_block = false,
                                   bool dispatch_urma_reclaim_batches = false, bool dispatch_urma_direct_first_x = false,
                                   bool dispatch_urma_post_only = false, bool dispatch_urma_first_block_mte = false,
                                   bool dispatch_urma_merge_payload = false, bool dispatch_urma_expert_segments = false,
                                   bool dispatch_urma_interleave_pull = false, bool dispatch_urma_prioritize_epilogue = false,
                                   bool dispatch_urma_pack_after_recv_counts = false):
        config(config), num_max_progress_blocks(num_max_progress_blocks ? num_max_progress_blocks : config.get_num_max_progress_blocks()),
        dispatch_urma_write_batched(dispatch_urma_write_batched or dispatch_urma_write_peer_owner),
        dispatch_urma_write_peer_owner(dispatch_urma_write_peer_owner),
        dispatch_urma_window(dispatch_urma_window), dispatch_urma_route_cache(dispatch_urma_route_cache),
        dispatch_urma_first_block(dispatch_urma_first_block), dispatch_urma_reclaim_batches(dispatch_urma_reclaim_batches),
        dispatch_urma_direct_first_x(dispatch_urma_direct_first_x), dispatch_urma_post_only(dispatch_urma_post_only),
        dispatch_urma_first_block_mte(dispatch_urma_first_block_mte), dispatch_urma_merge_payload(dispatch_urma_merge_payload),
        dispatch_urma_expert_segments(dispatch_urma_expert_segments), dispatch_urma_interleave_pull(dispatch_urma_interleave_pull),
        dispatch_urma_prioritize_epilogue(dispatch_urma_prioritize_epilogue),
        dispatch_urma_pack_after_recv_counts(dispatch_urma_pack_after_recv_counts) {}
};

} // namespace deep_gemm::ep64_dispatch::layout
