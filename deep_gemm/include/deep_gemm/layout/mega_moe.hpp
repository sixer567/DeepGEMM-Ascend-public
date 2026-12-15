#pragma once

#include <cstdint>
#include <type_traits>

#include <deep_gemm/common.hpp>
#include <deep_gemm/layout/sym_buffer.hpp>

namespace deep_gemm::mega_moe::layout {

// Logical blocks keep the GM stride and task count independent of the MAD shape
constexpr uint32_t BLOCK_M = 256, BLOCK_N = 256;
constexpr uint32_t kNumCompletionMBlocks = 16;
constexpr uint32_t kNumProgressShards = 4;
constexpr uint8_t kMetadataPrefixesReady = 1, kMetadataComplete = 2;
constexpr uint32_t kNumMaxRanks = 256, kNumMaxExperts = 1024, kNumMaxLocalExperts = 512;

constexpr __aicore__ bool supports_combine_urma(uint32_t num_ranks) {
    return num_ranks == 8 or num_ranks == 16 or num_ranks == 32 or num_ranks == 64;
}

using deep_gemm::layout::SymBuffer;

// Align major GM buffer regions to 512 bytes; L2 sectors are 128 bytes
constexpr uint64_t kNumBufferAlignmentBytes = 512;
// Fixed per-core URMA Jetty state cache slot (aligned to 128B L2 sectors; covers up to 64 ranks)
constexpr uint32_t kJettyCacheBytesPerCore = 3200;

// SIMT threads per metadata VF
constexpr uint32_t kNumDispatchThreads = 512;
constexpr uint32_t kDispatchSimtThreads = 256;
constexpr uint32_t kDispatchSqReserve = 6;
constexpr uint32_t kDispatchChunkRows = 16;
constexpr uint32_t kDispatchRowsMask = (1u << 24) - 1;

// Compile-time A/B switches for Dispatch transport and arrival protocol:
// - FAST_WQE=1: Zero-Copy X + packed SF + SIMT batch WQE + two-phase pre-issue
// - FIRST_MTE=1: First warm chunk via MTE3 (NOTALLOC_CLEAN + DSB_DDR + same 8B ready slot)
// - ARRIVAL_SO=1: Per-chunk 8B SO WRITE arrival (receiver is transport-agnostic)
#ifndef DEEP_GEMM_DISPATCH_FAST_WQE
#define DEEP_GEMM_DISPATCH_FAST_WQE 1
#endif
#ifndef DEEP_GEMM_DISPATCH_FIRST_MTE
#define DEEP_GEMM_DISPATCH_FIRST_MTE 0
#endif
#ifndef DEEP_GEMM_DISPATCH_ARRIVAL_SO
#define DEEP_GEMM_DISPATCH_ARRIVAL_SO 1
#endif
constexpr bool kDispatchFastWqe = DEEP_GEMM_DISPATCH_FAST_WQE != 0;
constexpr bool kDispatchFirstMte = DEEP_GEMM_DISPATCH_FIRST_MTE != 0;
constexpr bool kDispatchArrivalSo = DEEP_GEMM_DISPATCH_ARRIVAL_SO != 0;
constexpr bool kDispatchBatch = kDispatchFastWqe and kDispatchArrivalSo and not kDispatchFirstMte;
__aicore__ constexpr uint32_t dispatch_send_lanes(uint32_t ranks, bool consumer_order) {
    return consumer_order and ranks < kNumAICores ? kNumAICores / ranks : 1;
}
__aicore__ constexpr uint32_t dispatch_warm_chunks(uint32_t prefix, uint32_t chunks) {
    return prefix >= 2 ? 0 : (chunks < 2 - prefix ? chunks : 2 - prefix);
}
// A zero stride selects round-major source rows when every source count is equal.
__aicore__ constexpr uint32_t dispatch_stripe_source(uint32_t row, uint32_t total, uint32_t ranks) {
    const uint32_t quota = BLOCK_M / ranks, per_source = total / ranks;
    const uint32_t round = row / BLOCK_M, offset = row % BLOCK_M;
    const uint32_t remaining = per_source - round * quota;
    const uint32_t width = remaining < quota ? remaining : quota;
    return offset / width * per_source + round * quota + offset % width;
}
__aicore__ constexpr uint32_t dispatch_stripe_row(uint32_t source_index, uint32_t total, uint32_t ranks) {
    const uint32_t quota = BLOCK_M / ranks, per_source = total / ranks;
    const uint32_t source = source_index / per_source, slot = source_index % per_source;
    const uint32_t round = slot / quota, remaining = per_source - round * quota;
    const uint32_t width = remaining < quota ? remaining : quota;
    return round * BLOCK_M + source * width + slot % quota;
}
// All sources prioritize the same experts so their first GMM1 blocks can fill.
__aicore__ constexpr bool dispatch_mte_prefix(uint32_t local_expert, uint32_t chunk) {
    return local_expert < 2 and chunk == 0;
}
// Distribute warm packets by (peer, expert), independently of bulk URMA ownership.
__aicore__ constexpr uint32_t dispatch_mte_expert(uint32_t prefix_index, uint32_t experts_per_rank) {
    const uint32_t warm = experts_per_rank < 2 ? experts_per_rank : 2;
    return prefix_index / warm * experts_per_rank + prefix_index % warm;
}
// Feed the same next expert on every peer before moving to later experts.
__aicore__ constexpr uint32_t dispatch_urma_expert(uint32_t index, uint32_t num_ranks, uint32_t experts_per_rank) {
    return index % num_ranks * experts_per_rank + index / num_ranks;
}

// Each transport unit orders its 480B payload before its trailing 32B flag.
// Both token slots and transport units start at a 512B-aligned address.
constexpr uint32_t kDispatchUnitBytes = 512, kDispatchFlagBytes = 32;
constexpr uint32_t kDispatchPayloadBytes = kDispatchUnitBytes - kDispatchFlagBytes;
__aicore__ constexpr uint32_t dispatch_token_units(uint32_t hidden) {
    const uint32_t bytes = hidden + hidden / MX_SF_DIVISOR * sizeof(int16_t);
    return (bytes + kDispatchPayloadBytes - 1) / kDispatchPayloadBytes;
}
__aicore__ constexpr uint32_t dispatch_token_bytes(uint32_t hidden) {
    return dispatch_token_units(hidden) * kDispatchUnitBytes;
}
// Zero-Copy X + contiguous SF chunk layout (fits within the same 512B-aligned packet span).
__aicore__ constexpr uint32_t dispatch_zc_sf_stride(uint32_t hidden) {
    const uint32_t raw = hidden / MX_SF_DIVISOR * sizeof(int16_t);
    return (raw + kDataBlockBytes - 1) / kDataBlockBytes * kDataBlockBytes;
}
__aicore__ constexpr uint32_t dispatch_zc_sf_offset(uint32_t hidden) {
    const uint32_t x_bytes = kDispatchChunkRows * hidden;
    const uint32_t align = static_cast<uint32_t>(kNumBufferAlignmentBytes);
    return (x_bytes + align - 1) / align * align;
}
// One contiguous WRITE carries valid SF rows followed by one route/weight per row.
__aicore__ constexpr uint32_t dispatch_sf_meta_bytes(uint32_t hidden, uint32_t rows) {
    return rows * (dispatch_zc_sf_stride(hidden) + sizeof(uint64_t));
}
__aicore__ constexpr uint32_t dispatch_zc_packet_bytes(uint32_t hidden) {
    return dispatch_zc_sf_offset(hidden) + dispatch_sf_meta_bytes(hidden, kDispatchChunkRows);
}
__aicore__ constexpr uint32_t dispatch_chunk_wqe_count(uint32_t rows) {
    return rows + 2u;  // rows Zero-Copy X WRITEs + 1 packed SF WRITE + 1 8B SO ready WRITE
}
__aicore__ constexpr uint32_t dispatch_payload_offset(uint32_t raw_offset) {
    return raw_offset / kDispatchPayloadBytes * kDispatchUnitBytes + raw_offset % kDispatchPayloadBytes;
}
// Flags are loaded into contiguous UB rows before this check. Compare every
// 64-bit word so a partially arrived flag cannot release the token.
template <typename Ptr>
__aicore__ inline bool dispatch_flags_ready(Ptr flags, uint32_t units, uint64_t epoch) {
    for (uint32_t i = 0; i < units * kDispatchFlagBytes / sizeof(uint64_t); ++i)
        if (flags[i] != epoch)
            return false;
    return true;
}
__aicore__ constexpr uint32_t dispatch_chunk_count(uint32_t rows) {
    return (rows + kDispatchChunkRows - 1) / kDispatchChunkRows;
}
__aicore__ constexpr uint32_t dispatch_count_begin(uint32_t expert, uint32_t local_experts) {
    return expert / local_experts * local_experts;
}
__aicore__ constexpr uint32_t dispatch_count_end(uint32_t end, uint32_t local_experts) {
    return (end + local_experts - 1) / local_experts * local_experts;
}

// Packed count: arrivals [31:24], value [23:0]
constexpr uint32_t kCountArrivalBit = 1u << 24;
constexpr uint32_t kCountValueMask = kCountArrivalBit - 1;
// Fast-metadata slots assume unique experts per token and num_tokens <= kNumFastSrcSlotsPerExpert
constexpr uint32_t kRecordArrivalBit = 1u << 31, kNumFastSrcSlotsPerExpert = kNumCompletionMBlocks * BLOCK_M;
constexpr uint64_t kFastSrcMetadataBankElems = static_cast<uint64_t>(kNumMaxExperts) * kNumFastSrcSlotsPerExpert;
// Unwritten routed combine slots hold BF16 -NaN (0xFFFF), never produced by valid GEMM outputs
constexpr uint16_t kCombineSentinelBF16 = 0xffffu;
constexpr uint32_t kCombineSentinelU32 = 0xffffffffu;
constexpr uint64_t kCombineSentinelU64 = 0xffffffffffffffffull;

// URMA LL uses at most 4096 tokens and 32 routes/token. Keep the arrival
// bit free in fast metadata. Routed metadata also carries a 0..4 row count.
constexpr uint32_t kReturnTokenBits = 12, kReturnRowBits = 17, kReturnBatch = 4;
// Source ranks independently select their return layout from the local batch size.
constexpr uint32_t kCompactRoute = 1u << (kReturnTokenBits + kReturnRowBits);
// In producer-local metadata the high bit marks a row carrying a packet length.
// URMA supports up to 64 ranks, leaving this bit free in the rank byte.
constexpr uint32_t kGroupedRows = 1u << 31;
constexpr uint32_t kReturnRowMask = (1u << kReturnRowBits) - 1;
static_assert(kNumFastSrcSlotsPerExpert == (1u << kReturnTokenBits));
static_assert(kNumFastSrcSlotsPerExpert * 32 <= (1u << kReturnRowBits));
static_assert(kReturnTokenBits + kReturnRowBits < 31 && kReturnRowBits + 3 <= 24);

__aicore__ constexpr __attribute__((always_inline)) uint32_t pack_return_route(uint32_t token, uint32_t row) {
    return kCompactRoute | token | (row << kReturnTokenBits);
}
__aicore__ constexpr uint32_t return_token(uint32_t route) {
    return route & (kNumFastSrcSlotsPerExpert - 1);
}
constexpr uint32_t return_batch_width(uint32_t num_tokens) {
    return num_tokens >= 128 && num_tokens <= 512 ? kReturnBatch : 1u;
}

template <uint32_t Width>
__aicore__ constexpr uint32_t return_batch_rows(uint32_t offset, uint32_t remaining) {
    return offset % Width ? 0 : (remaining < Width ? remaining : Width);
}

// Retire the layout with the length: the next launch can change backend or BS.
constexpr uint32_t kPackedReturnBank = 1u << 31;
__aicore__ constexpr uint64_t reset_row(uint32_t previous, uint32_t capacity, uint32_t slot, uint32_t token) {
    const uint32_t stride = previous & kPackedReturnBank ? (previous & ~kPackedReturnBank) : capacity;
    return static_cast<uint64_t>(slot) * stride + token;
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

constexpr __aicore__ bool supports_pod_union(uint32_t num_ranks) { return num_ranks == 32 or num_ranks == 64; }

enum class PodUnionSync : uint32_t {kOff = 0, kV2 = 2, kV3 = 3, kV4 = 4, kV5 = 5};
constexpr uint32_t kPodFixedMSchedule = 1, kPodLagSchedule = 2;

// V4 按原来的 FRAC_MN 均分方式计算 M 行区间，通信分组只在区间上取交集。
struct ExpertBlockRows { uint32_t begin, end; };
static constexpr __aicore__ __attribute__((always_inline)) ExpertBlockRows get_expert_block_rows(
    uint32_t tokens, uint32_t blocks, uint32_t block) {
    const uint32_t fracs = (tokens + FRAC_MN - 1) / FRAC_MN;
    const uint32_t per_block = fracs / blocks;
    const uint32_t larger = fracs % blocks;
    const uint32_t begin = (block * per_block + (block < larger ? block : larger)) * FRAC_MN;
    const uint32_t end = begin + (per_block + (block < larger)) * FRAC_MN;
    return {begin, end < tokens ? end : tokens};
}

constexpr uint32_t kPodUnionMixed = 2;
enum class PodLagPhase : uint32_t { kD1, kD2, kC1, kC2 };
struct PodLagLimits { uint32_t pull, push; };
static constexpr __aicore__ __attribute__((always_inline)) PodLagLimits get_pod_lag_limits(PodLagPhase phase, uint32_t split, uint32_t blocks) {
    if (phase == PodLagPhase::kD1)
        return {split, split};
    if (phase == PodLagPhase::kD2)
        return {blocks, 0};
    return {blocks, phase == PodLagPhase::kC1 ? split : blocks};
}
static constexpr __aicore__ __attribute__((always_inline)) uint32_t get_pod_union_traffic(
    ExpertBlockRows rows, uint32_t split, uint32_t first_group) {
    return rows.end <= split ? first_group : (rows.begin >= split ? first_group ^ 1u : kPodUnionMixed);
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
    PodUnionSync pod_union_sync = PodUnionSync::kOff;

    const bool pod_union_phases = pod_union_sync == PodUnionSync::kV2 or pod_union_sync == PodUnionSync::kV3;
    const bool pod_union_fixed_m = pod_union_sync == PodUnionSync::kV4 or pod_union_sync == PodUnionSync::kV5;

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

    constexpr __aicore__ uint32_t get_pod_union_group_ranks() const { return num_ranks / 2; }

    // N-block counts used by all three pipelines
    constexpr __aicore__ uint32_t get_num_linear1_n_blocks() const { return intermediate_hidden / (BLOCK_N / 2); }
    constexpr __aicore__ uint32_t get_num_linear2_n_blocks() const { return hidden / BLOCK_N; }
    constexpr __aicore__ uint32_t get_num_shared_linear1_n_blocks() const { return shared_intermediate_hidden / (BLOCK_N / 2); }

    // Reserve for the larger of normal (BLOCK_M) and low-latency (BLOCK_M / 2, T <= kNumFastSrcSlotsPerExpert)
    constexpr __aicore__ uint64_t get_num_max_m_blocks() const {
        const uint64_t normal_blocks = ceil_div(static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank * num_topk, BLOCK_M);
        const uint32_t ll_tokens = num_max_tokens_per_rank < kNumFastSrcSlotsPerExpert ? num_max_tokens_per_rank : kNumFastSrcSlotsPerExpert;
        const uint64_t ll_blocks = ceil_div(static_cast<uint64_t>(num_ranks) * ll_tokens * num_topk, BLOCK_M / 2);
        return (normal_blocks > ll_blocks ? normal_blocks : ll_blocks) + (pod_union_phases ? 2 : 1) * (num_experts / num_ranks);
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

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_combine_m_idx(uint64_t slot_idx, uint64_t token_idx) const {
        return slot_idx * num_max_tokens_per_rank + token_idx;
    }

    template <bool kLowLatency>
    constexpr __aicore__ uint32_t get_combine_window_end(uint32_t block, uint32_t total_blocks, uint32_t phase0_blocks) const {
        const uint32_t end = aligned(block + 1, kNumCompletionMBlocks);
        // AIC 回绕和 AIV1 归还源槽共用结束点。相位内的尾窗可以提前收口。
        if (pod_union_phases or not kLowLatency) {
            const uint32_t limit = pod_union_phases and block < phase0_blocks ? phase0_blocks : total_blocks;
            return end < limit ? end : limit;
        }
        return end;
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
    uint64_t epoch, num_experts, metadata_end, prev_tokens;
};

struct DispatchStorage {
    uint64_t base = 0;
    uint32_t capacity = 0, experts = 0, hidden = 0;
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
    bool dispatch_urma_write;

    // Control and count snapshots have fixed positions across payload layouts
    uint64_t next_offset = 0;
    Buffer<uint64_t, kL2SectorBytes> dispatch_epoch{next_offset, 1};
    Buffer<RetiredState, kL2SectorBytes> retired{next_offset, 1};
    Buffer<uint64_t, kL2SectorBytes> combine_ready_prefix{next_offset, kNumMaxRanks};
    // Zero means absent; kCountArrivalBit | count publishes a record set, including count zero.
    // Double-buffered by (epoch & 1) in URMA sentinel mode so metadata_reusable=true stays race-free without end alignment.
    Buffer<uint32_t> expert_recv_count{next_offset, 2 * kNumMaxExperts};
    Buffer<uint32_t> expert_recv_stats{next_offset, kNumMaxExperts};
    Buffer<uint64_t> fast_src_metadata{next_offset, 2 * kFastSrcMetadataBankElems, kNumBufferAlignmentBytes};
    Buffer<uint32_t> routed_m_block_count{next_offset, 1, kL2SectorBytes};
    Buffer<uint8_t> urma_jetty_cache{next_offset, static_cast<uint64_t>(kNumAICores) * kJettyCacheBytesPerCore, kNumBufferAlignmentBytes};
    // v3 的本 rank 到达计数每轮由 AIC 清零，与当前视图的 shape 无关。
    Buffer<uint32_t, kL2SectorBytes> pod_phase0_blocks{next_offset, config.pod_union_phases ? 1u : 0u};
    Buffer<uint32_t, kL2SectorBytes> pod_phase0_drained{next_offset, config.pod_union_sync == PodUnionSync::kV3 ? 1u : 0u};
    Buffer<uint32_t, kL2SectorBytes> pod_v4_schedule_ready{next_offset, config.pod_union_fixed_m ? 1u : 0u};
    // 高位为流量组，低 24 位为当前连续段的结束 block。
    Buffer<uint32_t> pod_v4_segments{next_offset, config.pod_union_fixed_m ? num_max_progress_blocks : 0u, kL2SectorBytes};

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
    Buffer<uint32_t> expert_src_m_stride{next_offset, ((config.pod_union_phases or config.pod_union_fixed_m) ? 2 : 1) * (config.num_experts / config.num_ranks), kL2SectorBytes};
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

    // URMA packs valid rows by expert and slot. MTE uses TopK-major rows.
    // Two alternating BF16 banks per route (epoch & 1 active, inactive bank reset in idle AIV1 polls); shared output stays separate
    const uint64_t combine_bank_elems = static_cast<uint64_t>(config.num_topk) * config.num_max_tokens_per_rank * config.hidden;
    Buffer<bf16_t> combine_input{next_offset, 2 * combine_bank_elems, kNumBufferAlignmentBytes};
    Buffer<bf16_t> shared_output{
        next_offset, config.num_shared_experts > 0 ? static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.hidden : 0,
        kNumBufferAlignmentBytes};

    // Shared Linear2 inputs; Linear1 reads original tokens
    FP8Buffer shared_l2_acts{next_offset, config.num_shared_experts > 0 ? config.num_padded_shared_rows : 0, config.shared_intermediate_hidden};

    // Per token/topk: rank [31:24], URMA return row or producer block [23:0].
    // LL probes the returned row in the active bank. UINT32_MAX masks the route.
    Buffer<uint32_t> token_dst_metadata{
        next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk, kNumBufferAlignmentBytes};

    // Keep Dispatch packet addresses fixed across views of the registered root.
    DispatchStorage dispatch_storage;
    uint64_t dispatch_next_offset = dispatch_urma_write ? dispatch_storage.base : next_offset;
    const uint32_t dispatch_chunks_per_expert = dispatch_chunk_count(dispatch_storage.capacity);
    const uint64_t dispatch_packets_per_source = uint64_t{dispatch_storage.experts / config.num_ranks} * dispatch_chunks_per_expert;
    // A logical chunk holds 16 independently readable encoded tokens. The root
    // token stride stays fixed across views, including a smaller active hidden.
    const uint32_t dispatch_token_stride = dispatch_token_bytes(dispatch_storage.hidden);
    const uint64_t dispatch_packet_bytes = uint64_t{kDispatchChunkRows} * dispatch_token_stride;
    const uint64_t dispatch_packet_count = dispatch_urma_write
        ? static_cast<uint64_t>(dispatch_storage.experts) * dispatch_chunks_per_expert : 0;
    Buffer<uint64_t, kL2SectorBytes> dispatch_source_epoch{
        dispatch_next_offset, dispatch_urma_write ? dispatch_storage.experts : 0u, dispatch_urma_write ? kL2SectorBytes : 1};
    Buffer<uint32_t> dispatch_source_rows{
        dispatch_next_offset, dispatch_urma_write ? dispatch_storage.experts : 0u, dispatch_urma_write ? kL2SectorBytes : 1};
    // The upper word holds the compact Combine return base for the sender only.
    Buffer<uint64_t> dispatch_source_packet_prefix{
        dispatch_next_offset, dispatch_urma_write ? dispatch_storage.experts : 0u, dispatch_urma_write ? kL2SectorBytes : 1};
    // One immutable directory bank per live metadata epoch. Root-sized across views.
    Buffer<uint32_t> dispatch_inbox_packet_prefix{
        dispatch_next_offset, dispatch_urma_write ? 2u * dispatch_storage.experts : 0u, dispatch_urma_write ? kL2SectorBytes : 1};
    // Per-chunk 8B arrival slot (128B L2 sector per packet; transport-agnostic for URMA SO & MTE).
    Buffer<uint64_t, kL2SectorBytes> dispatch_chunk_ready{
        dispatch_next_offset, dispatch_urma_write ? dispatch_packet_count : 0u, dispatch_urma_write ? kNumBufferAlignmentBytes : 1};
    Buffer<uint8_t> dispatch_send{
        dispatch_next_offset, dispatch_packet_count * dispatch_packet_bytes, dispatch_urma_write ? kNumBufferAlignmentBytes : 1};
    Buffer<uint8_t> dispatch_inbox{
        dispatch_next_offset, dispatch_packet_count * dispatch_packet_bytes, dispatch_urma_write ? kNumBufferAlignmentBytes : 1};

    const uint64_t num_aligned_bytes = aligned(
        next_offset > dispatch_next_offset ? next_offset : dispatch_next_offset, 2 * 1024 * 1024);

    constexpr __aicore__ Workspace(Config config, uint32_t num_max_progress_blocks = 0,
                                   bool dispatch_urma_write = false, DispatchStorage storage = {}):
        config(config), num_max_progress_blocks(num_max_progress_blocks ? num_max_progress_blocks : config.get_num_max_progress_blocks()),
        dispatch_urma_write(dispatch_urma_write),
        dispatch_storage(storage.base ? storage : DispatchStorage{
            next_offset, config.num_max_tokens_per_rank, config.num_experts, config.hidden}) {}
};

} // namespace deep_gemm::mega_moe::layout
