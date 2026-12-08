#pragma once

#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <c10/core/DeviceGuard.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include <deep_gemm/layout/mega_moe.hpp>

#include "../backends/hccl.hpp"
#include "../backends/tilexr_dispatch.hpp"
#include "../jit/jit.hpp"
#include "../jit_kernels/mega_moe.hpp"
#include "../jit_kernels/clock_align.hpp"

namespace deep_gemm::mega_moe {

namespace py = pybind11;

static layout::Workspace get_workspace(uint32_t num_ranks, uint32_t num_experts,
                                       uint32_t num_max_tokens_per_rank, uint32_t num_topk,
                                       uint32_t hidden, uint32_t intermediate_hidden, uint32_t num_shared_experts,
                                       uint32_t pod_union_sync, bool combine_sentinel = false) {
    DJ_HOST_ASSERT(num_ranks > 0 and num_ranks < 256);
    const auto union_sync = static_cast<layout::PodUnionSync>(pod_union_sync);
    DJ_HOST_ASSERT(union_sync == layout::PodUnionSync::kOff or union_sync == layout::PodUnionSync::kV2 or
                   union_sync == layout::PodUnionSync::kV3 or union_sync == layout::PodUnionSync::kV4 or
                   union_sync == layout::PodUnionSync::kV5,
                   "Invalid POD Union sync mode {}", pod_union_sync);
    DJ_HOST_ASSERT(union_sync == layout::PodUnionSync::kOff or layout::supports_pod_union(num_ranks),
                   "POD Union phases require EP32 or EP64");
    DJ_HOST_ASSERT(num_experts > 0 and num_experts % num_ranks == 0);
    DJ_HOST_ASSERT(num_experts <= layout::kNumMaxExperts and num_experts / num_ranks <= layout::kNumMaxLocalExperts);
    DJ_HOST_ASSERT(num_max_tokens_per_rank > 0);
    DJ_HOST_ASSERT(num_topk > 0 and num_topk <= 32);
    DJ_HOST_ASSERT(num_shared_experts <= 2);
    DJ_HOST_ASSERT(hidden > 0 and hidden % (layout::BLOCK_N * kNumLocalityDomains) == 0);
    DJ_HOST_ASSERT(intermediate_hidden >= 512 and
                   intermediate_hidden % layout::BLOCK_N == 0);
    DJ_HOST_ASSERT(static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank * num_topk <
                   layout::kCountArrivalBit);
    return layout::Workspace{{num_ranks, num_experts, num_shared_experts, num_max_tokens_per_rank,
                              num_topk, hidden, intermediate_hidden, union_sync, combine_sentinel}};
}

static ep64_dispatch::layout::Workspace get_dispatch_workspace(const layout::Config& config,
                                                              uint32_t num_max_progress_blocks = 0) {
    DJ_HOST_ASSERT((config.num_ranks == 16 or config.num_ranks == 2 * kNumAICores) and
                   config.pod_union_sync == layout::PodUnionSync::kOff,
                   "Dispatch URMA requires EP16/64 and POD Union disabled");
    return {{config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
             config.num_topk, config.hidden, config.intermediate_hidden, config.combine_sentinel}, num_max_progress_blocks,
            /*batched=*/false, /*peer_owner=*/true, /*window=*/2, /*route_cache=*/true,
            /*first_block=*/false, /*reclaim=*/false, /*direct_first_x=*/false,
            /*post_only=*/true, /*first_block_mte=*/true, /*merge_payload=*/true, /*expert_segments=*/true,
            /*interleave_pull=*/true, /*prioritize_epilogue=*/true, /*pack_after_recv_counts=*/true};
}

// The root Tensor owns the HCCL lease and peer offsets; data views borrow its memory
struct SymmBuffer {
    torch::Tensor buffer;
    torch::Tensor buffer_offsets;
    std::vector<int64_t> buffer_ptrs;
    std::shared_ptr<HCCLSymmetricBuffer> allocation;
    torch::Tensor combine_urma_rows;
    const bool dispatch_urma_write;
    uint64_t* tilexr_channels = nullptr;
    uint64_t* tilexr_combine_channels = nullptr;
    std::string tilexr_include;

    // 借用TileXR域和队列表；Python owner必须持有到同步和所有Tensor视图释放之后。
    SymmBuffer(uint32_t rank, const std::vector<int64_t>& peers, int64_t bytes,
               uint64_t channels, const std::string& include, uint64_t combine_channels): dispatch_urma_write(true),
               tilexr_channels(reinterpret_cast<uint64_t*>(channels)),
               tilexr_combine_channels(reinterpret_cast<uint64_t*>(combine_channels)), tilexr_include(include) {
        DJ_HOST_ASSERT(rank < peers.size() and peers.size() == 16 and bytes > 0 and channels != 0);
        int32_t device_idx;
        DJ_ACL_CHECK(aclrtGetDevice(&device_idx));
        const c10::Device device(c10::DeviceType::PrivateUse1, device_idx);
        buffer_ptrs = peers;
        buffer_offsets = torch::tensor(peers, torch::TensorOptions().dtype(torch::kInt64)).sub_(peers[rank]).to(device);
        buffer = torch::from_blob(reinterpret_cast<void*>(peers[rank]), {bytes},
                                  torch::TensorOptions().dtype(torch::kInt8).device(device));
        if (combine_channels != 0)
            combine_urma_rows = torch::empty({kNumAICores}, buffer.options().dtype(torch::kInt32));
    }

    SymmBuffer(uint32_t rank_idx, uint32_t num_ranks, const std::string& hccl_group_name, int64_t num_bytes,
               bool dispatch_urma_write = false): dispatch_urma_write(dispatch_urma_write) {
        DJ_HOST_ASSERT(num_bytes > 0 and num_ranks > 0 and rank_idx < num_ranks);
        DJ_HOST_ASSERT(not dispatch_urma_write or num_ranks == 2 * kNumAICores, "Dispatch URMA requires EP64");
        allocation = HCCLSymmetricBuffer::acquire(hccl_group_name, rank_idx, num_ranks, num_bytes);
        if (dispatch_urma_write)
            allocation->init_dispatch_urma();
        int32_t device_idx;
        DJ_ACL_CHECK(aclrtGetDevice(&device_idx));
        const c10::Device device(c10::DeviceType::PrivateUse1, device_idx);
        buffer_ptrs.assign(allocation->peer_ptrs.begin(), allocation->peer_ptrs.end());
        buffer_offsets = torch::tensor(buffer_ptrs, torch::TensorOptions().dtype(torch::kInt64)).sub_(buffer_ptrs[rank_idx]).to(device);
        buffer = torch::from_blob(allocation->buffer, {num_bytes}, [lease = allocation, device, offsets = buffer_offsets](void*) {
            // Wait for device work before the last owner returns the lease to the pool
            const c10::DeviceGuard guard(device);
            DJ_ACL_CHECK(aclrtSynchronizeDevice());
        }, torch::TensorOptions().dtype(torch::kInt8).device(device));
    }

    torch::Tensor prepare_combine_urma(const std::vector<uint32_t>& rank_hosts, uint32_t port_mode = 0) {
        DJ_HOST_ASSERT(not dispatch_urma_write, "Dispatch URMA requires MTE Combine");
        const auto num_ranks = static_cast<uint32_t>(buffer_ptrs.size());
        DJ_HOST_ASSERT(layout::supports_combine_urma(num_ranks), "Combine URMA does not support EP{}", num_ranks);
        DJ_HOST_ASSERT((num_ranks == 8 and rank_hosts.empty()) or rank_hosts.size() == num_ranks,
                       "EP{} Combine URMA requires one host ID per rank", num_ranks);
        const c10::DeviceGuard guard(buffer.device());
        allocation->init_urma(kNumAICores, rank_hosts, port_mode);
        if (!combine_urma_rows.defined()) {
            combine_urma_rows = torch::empty({kNumAICores}, buffer.options().dtype(torch::kInt32));
        }
        return combine_urma_rows;
    }

    layout::Workspace get_workspace(layout::Config config) {
        DJ_HOST_ASSERT(num_max_progress_blocks == 0 or pod_union_sync == config.pod_union_sync,
                       "POD Union 4x4 mode must match the registered buffer layout");
        DJ_HOST_ASSERT(num_max_progress_blocks == 0 or combine_sentinel == config.combine_sentinel,
                       "Combine sentinel mode must match the registered buffer layout");
        const layout::Workspace workspace{config, num_max_progress_blocks};
        DJ_HOST_ASSERT(workspace.num_max_progress_blocks >= config.get_num_max_progress_blocks(),
                       "The view requires more progress blocks than its base reserves");
        DJ_HOST_ASSERT(buffer.nbytes() >= workspace.num_aligned_bytes);
        num_max_progress_blocks = workspace.num_max_progress_blocks;
        pod_union_sync = config.pod_union_sync;
        combine_sentinel = config.combine_sentinel;
        return workspace;
    }

    ep64_dispatch::layout::Workspace get_dispatch_workspace(const layout::Config& config) {
        DJ_HOST_ASSERT(num_max_progress_blocks == 0 or combine_sentinel == config.combine_sentinel,
                       "Combine sentinel mode must match the registered Dispatch buffer layout");
        const auto workspace = mega_moe::get_dispatch_workspace(config, num_max_progress_blocks);
        DJ_HOST_ASSERT(workspace.num_max_progress_blocks >= workspace.config.get_num_max_progress_blocks(),
                       "The view requires more progress blocks than its base reserves");
        DJ_HOST_ASSERT(buffer.nbytes() >= workspace.num_aligned_bytes);
        num_max_progress_blocks = workspace.num_max_progress_blocks;
        combine_sentinel = config.combine_sentinel;
        return workspace;
    }

private:
    uint32_t num_max_progress_blocks = 0;
    layout::PodUnionSync pod_union_sync = layout::PodUnionSync::kOff;
    bool combine_sentinel = false;
};

#include "tilexr_clock.hpp"

static torch::Tensor slice_buffer(const torch::Tensor& buffer, uint64_t offset,
                                  torch::IntArrayRef shape, torch::ScalarType dtype) {
    const auto num_bytes = c10::multiply_integers(shape) * c10::elementSize(dtype);
    DJ_HOST_ASSERT(offset <= buffer.nbytes() and num_bytes <= buffer.nbytes() - offset);
    return torch::from_blob(static_cast<uint8_t*>(buffer.data_ptr()) + offset, shape, buffer.options().dtype(dtype));
}

static auto get_symm_buffer_size_for_mega_moe(
    uint32_t num_ranks, uint32_t num_experts, uint32_t num_max_tokens_per_rank, uint32_t num_topk,
    uint32_t hidden, uint32_t intermediate_hidden, const std::string& mma_type,
    const std::string& activation, uint32_t num_shared_experts = 0, uint32_t pod_union_sync = 0,
    bool dispatch_urma_write = false, bool combine_sentinel = false) {
    DJ_HOST_ASSERT(mma_type == "fp8xfp4" and activation == "swiglu");
    DJ_HOST_ASSERT(not (dispatch_urma_write and combine_sentinel) or num_ranks == 16,
                   "Dispatch URMA with Sentinel Combine requires TileXR EP16");
    const auto workspace = get_workspace(num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                                         hidden, intermediate_hidden, num_shared_experts, pod_union_sync, combine_sentinel);
    const auto slice_workspace = [](const auto& workspace, const torch::Tensor& buffer) {
        const auto& config = workspace.config;
        DJ_HOST_ASSERT(buffer.dim() == 1 and buffer.scalar_type() == torch::kInt8 and buffer.is_contiguous());
        const int64_t num_tokens = config.num_max_tokens_per_rank;
        const int64_t hidden = config.hidden, intermediate_hidden = config.intermediate_hidden;
        const int64_t num_ring_tokens = config.num_ring_rows;
        const int64_t shared_intermediate_hidden = config.shared_intermediate_hidden;
        auto x = slice_buffer(buffer, workspace.input.acts.data.offset, {num_tokens, hidden}, torch::kFloat8_e4m3fn);
        auto x_sf = slice_buffer(buffer, workspace.input.acts.sf.offset, {num_tokens, config.num_input_sf_pairs}, torch::kInt16);
        auto topk_idx = slice_buffer(buffer, workspace.input.topk_idx.offset, {num_tokens, config.num_topk}, torch::kInt64);
        auto topk_weights = slice_buffer(buffer, workspace.input.topk_weights.offset, {num_tokens, config.num_topk}, torch::kFloat32);

        auto shared_l1_acts_sf = config.num_shared_experts > 0 ? x_sf : torch::Tensor();
        auto shared_l2_acts = config.num_shared_experts > 0 ? slice_buffer(buffer, workspace.shared_l2_acts.data.offset,
            {num_tokens, shared_intermediate_hidden}, torch::kFloat8_e4m3fn) : torch::Tensor();
        // Linear2 SFs are physical storage: [M-block, K-pair, M] with fixed BLOCK_M
        auto shared_l2_acts_sf = config.num_shared_experts > 0 ? slice_buffer(buffer, workspace.shared_l2_acts.sf.offset,
            {config.num_padded_shared_rows * (shared_intermediate_hidden / MX_SF_DIVISOR)}, torch::kInt16) : torch::Tensor();
        auto l1_acts = slice_buffer(buffer, workspace.routed.l1_acts.data.offset, {num_ring_tokens, hidden}, torch::kFloat8_e4m3fn);
        auto l1_acts_sf = slice_buffer(buffer, workspace.routed.l1_acts.sf.offset, {num_ring_tokens, config.num_input_sf_pairs}, torch::kInt16);
        auto l2_acts = slice_buffer(buffer, workspace.routed.l2_acts.data.offset, {num_ring_tokens, intermediate_hidden}, torch::kFloat8_e4m3fn);
        auto l2_acts_sf = slice_buffer(buffer, workspace.routed.l2_acts.sf.offset,
            {num_ring_tokens * (intermediate_hidden / MX_SF_DIVISOR)}, torch::kInt16);
        auto expert_recv_count = slice_buffer(buffer, workspace.expert_recv_stats.offset,
            {config.num_ranks, config.num_experts / config.num_ranks}, torch::kInt32);
        return std::make_tuple(x, x_sf, topk_idx, topk_weights,
                               x, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                               l1_acts, l1_acts_sf, l2_acts, l2_acts_sf, expert_recv_count);
    };
    auto slice_input_buffers = [config = workspace.config, slice_workspace, dispatch_urma_write](SymmBuffer& handle) {
        DJ_HOST_ASSERT(handle.dispatch_urma_write == dispatch_urma_write,
                       "Dispatch mode must match the registered buffer layout");
        if (dispatch_urma_write) {
            DJ_HOST_ASSERT(not config.combine_sentinel or handle.tilexr_channels != nullptr,
                           "Dispatch URMA with Sentinel Combine requires TileXR");
            const auto registered_workspace = handle.get_dispatch_workspace(config);
            if (config.combine_sentinel) {
                const c10::DeviceGuard guard(handle.buffer.device());
                const auto& dispatch_config = registered_workspace.config;
                slice_buffer(handle.buffer, registered_workspace.combine_input.offset,
                             {static_cast<int64_t>(dispatch_config.num_combine_banks) * dispatch_config.num_topk *
                              dispatch_config.num_max_tokens_per_rank * dispatch_config.hidden}, torch::kInt16)
                    .fill_(static_cast<int16_t>(layout::kCombineSentinelU16));
            }
            return slice_workspace(registered_workspace, handle.buffer);
        }
        const auto registered_workspace = handle.get_workspace(config);
        if (config.combine_sentinel) {
            const c10::DeviceGuard guard(handle.buffer.device());
            slice_buffer(handle.buffer, registered_workspace.combine_input.offset,
                         {static_cast<int64_t>(config.num_combine_banks) * config.num_topk * config.num_max_tokens_per_rank * config.hidden}, torch::kInt16)
                .fill_(static_cast<int16_t>(layout::kCombineSentinelU16));
        }
        return slice_workspace(registered_workspace, handle.buffer);
    };
    const auto num_bytes = dispatch_urma_write ? get_dispatch_workspace(workspace.config).num_aligned_bytes
                                               : workspace.num_aligned_bytes;
    return std::make_tuple(num_bytes, std::function(slice_input_buffers));
}

static layout::LinearWeights check_weights(const std::tuple<torch::Tensor, torch::Tensor>& weights_tuple, uint32_t num_n_blocks,
                                           uint32_t num_k, uint32_t num_experts_per_rank = 0) {
    const auto& [weights, weights_sf] = weights_tuple;
    const bool is_shared = num_experts_per_rank == 0;
    DJ_HOST_ASSERT(weights.scalar_type() == (is_shared ? torch::kFloat8_e4m3fn : torch::kInt8) and weights.is_contiguous());
    DJ_HOST_ASSERT(weights_sf.scalar_type() == torch::kInt16 and weights_sf.is_contiguous());
    DJ_HOST_ASSERT(weights.device().type() == c10::DeviceType::PrivateUse1 and
                   weights_sf.device().type() == c10::DeviceType::PrivateUse1);
    // Shared weights omit the expert dimension and store unpacked FP8 data
    const int64_t weight_shape[]{num_experts_per_rank, num_n_blocks, layout::BLOCK_N, num_k / (is_shared ? 1 : 2)};
    const int64_t sf_shape[]{num_experts_per_rank, num_n_blocks, num_k / MX_SF_DIVISOR, layout::BLOCK_N};
    DJ_HOST_ASSERT(weights.sizes() == torch::IntArrayRef(weight_shape + is_shared, 4 - is_shared));
    DJ_HOST_ASSERT(weights_sf.sizes() == torch::IntArrayRef(sf_shape + is_shared, 4 - is_shared));
    return {static_cast<const uint8_t*>(weights.data_ptr()), static_cast<const int16_t*>(weights_sf.data_ptr())};
}

static std::array<int64_t, 3> get_dispatch_phase_trace_shape(int64_t record_capacity) {
    DJ_HOST_ASSERT(record_capacity > 0 and record_capacity % 2 == 0 and
                   record_capacity <= std::numeric_limits<uint32_t>::max() - 2,
                   "Dispatch phase trace record capacity must be a positive even number");
    return {kNumAICores + kNumAIVs, record_capacity + 2, 8};
}

static void fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l2_weights_tuple_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    SymmBuffer& handle,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const int& hidden, const int& intermediate_hidden, const int& num_shared_experts,
    const std::tuple<int, int, int>& recipe,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math,
    const std::optional<torch::Tensor>& rms_weight,
    const std::optional<float>& rms_eps,
    const std::optional<bool>& low_latency,
    const std::optional<torch::Tensor>& timer,
    bool combine_urma, uint32_t pod_union_sync,
    const std::function<void()>& before_launch,
    bool no_dispatch,
    const std::optional<torch::Tensor>& dispatch_phase_trace,
    const std::string& tilexr_op_mode,
    bool combine_sentinel = false
) {
    // Config checks
    TORCH_CHECK(!no_dispatch || pod_union_sync == 0,
                "no-dispatch requires MTE or URMA v0 without POD Union; use --combine-policy mte/urma-v0");
    const auto [rm, rn, rk] = recipe;
    DJ_HOST_ASSERT(rm == 1 and rn == 1 and rk == 32);
    DJ_HOST_ASSERT(activation == "swiglu" and fast_math);
    DJ_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_experts > 0 and num_topk > 0);
    DJ_HOST_ASSERT(hidden > 0 and intermediate_hidden > 0 and num_shared_experts >= 0);
    const auto num_ranks = static_cast<uint32_t>(sym_buffer_ptrs.size());
    DJ_HOST_ASSERT(pod_union_sync == 0 or low_latency.value_or(false),
                   "POD Union 4x4 requires explicit low_latency=True (rank={})", rank_idx);
    DJ_HOST_ASSERT(!combine_sentinel or (low_latency.value_or(false) and !rms_weight.has_value()),
                   "Combine sentinel polling requires explicit low_latency=True without RMSNorm (rank={})", rank_idx);
    // Use the registered layout dimensions, then validate tensors against them
    const auto requested = get_workspace(num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                                         hidden, intermediate_hidden, num_shared_experts, pod_union_sync, combine_sentinel);
    const bool dispatch = handle.dispatch_urma_write;
    DJ_HOST_ASSERT(not combine_sentinel or (not no_dispatch and tilexr_op_mode == "full" and
                                           (not dispatch or handle.tilexr_channels != nullptr)),
                   "Sentinel Combine requires a full native or TileXR Dispatch launch");
    const std::vector<std::string> modes{"full", "dispatch", "combine", "no-combine", "no-dispatch", "dispatch-combine"};
    const auto mode = std::find(modes.begin(), modes.end(), tilexr_op_mode);
    TORCH_CHECK(mode != modes.end(), "Unknown TileXR op-mode");
    const auto mode_index = static_cast<uint32_t>(mode - modes.begin());
    TORCH_CHECK(mode_index == 0 or (dispatch and handle.tilexr_channels != nullptr),
                "裁剪模式需要TileXR Dispatch工作区");
    DJ_HOST_ASSERT(not dispatch or (low_latency.value_or(false) and (not combine_urma or handle.tilexr_combine_channels != nullptr) and
                                   pod_union_sync == 0 and (not timer.has_value() or handle.tilexr_channels != nullptr)),
                   "Dispatch URMA requires LL1, prepared TileXR URMA or MTE Combine, no POD Union; timer needs TileXR");
    DJ_HOST_ASSERT(dispatch or not dispatch_phase_trace.has_value(), "dispatch_phase_trace requires Dispatch URMA");
    const auto workspace = dispatch ? requested : handle.get_workspace(requested.config);
    const auto dispatch_workspace = dispatch ? std::optional{handle.get_dispatch_workspace(requested.config)} : std::nullopt;
    const auto& sym_buffer = handle.buffer;
    DJ_HOST_ASSERT(y.dim() == 2 and y.size(0) <= num_max_tokens_per_rank and y.size(1) == hidden);
    DJ_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == (num_shared_experts > 0) and
                   shared_l2_weights_tuple_opt.has_value() == (num_shared_experts > 0));
    const auto num_tokens = static_cast<uint32_t>(y.size(0));
    DJ_HOST_ASSERT(not dispatch or num_tokens <= ep64_dispatch::layout::kNumFastSrcSlotsPerExpert,
                   "Dispatch URMA exceeds the low-latency token limit");
    DJ_HOST_ASSERT(!combine_urma or (layout::supports_combine_urma(num_ranks) and
                   low_latency.value_or(false) and handle.combine_urma_rows.defined()),
                   "Combine URMA requires prepared EP8/16/32/64 channels and explicit low_latency=True (rank={})", rank_idx);
    DJ_HOST_ASSERT(runtime->get_num_sms() == kNumAICores);

    // Registered allocations must remain valid until completion
    DJ_HOST_ASSERT(rank_idx >= 0 and rank_idx < num_ranks);
    DJ_HOST_ASSERT(sym_buffer.dim() == 1 and sym_buffer.scalar_type() == torch::kInt8 and sym_buffer.is_contiguous());
    DJ_HOST_ASSERT(sym_buffer.nbytes() >=
                   (dispatch ? dispatch_workspace->num_aligned_bytes : workspace.num_aligned_bytes));
    DJ_HOST_ASSERT(sym_buffer.device() == y.device());
    DJ_HOST_ASSERT(sym_buffer_ptrs == handle.buffer_ptrs and
                   sym_buffer_ptrs[rank_idx] == reinterpret_cast<int64_t>(sym_buffer.data_ptr()));
    DJ_HOST_ASSERT((y.scalar_type() == torch::kBFloat16 or y.scalar_type() == torch::kFloat32) and y.is_contiguous());
    DJ_HOST_ASSERT(y.device().type() == c10::DeviceType::PrivateUse1);

    if (timer.has_value()) {
        TORCH_CHECK(timer->dim() == 1 and timer->scalar_type() == torch::kInt64 and
                    timer->numel() == AscendTimer::TOTAL_BUFFER_SIZE and timer->is_contiguous() and
                    timer->device() == y.device() and reinterpret_cast<uintptr_t>(timer->data_ptr()) % 128 == 0,
                    "MegaMoE timer requires an aligned contiguous int64 buffer of ",
                    AscendTimer::TOTAL_BUFFER_SIZE, " elements on ", y.device(),
                    " (rank=", rank_idx, ", protocol=", AscendTimer::TIMER_PROTOCOL_VERSION,
                    "); allocate with deep_gemm.mega.timer.allocate_timer");
    }

    if (rms_weight.has_value()) {
        DJ_HOST_ASSERT(rms_weight->dim() == 1 and rms_weight->size(0) == hidden);
        DJ_HOST_ASSERT(rms_weight->scalar_type() == y.scalar_type() and rms_weight->is_contiguous());
        DJ_HOST_ASSERT(rms_weight->device() == y.device());
        DJ_HOST_ASSERT(rms_eps.has_value() and std::isfinite(rms_eps.value()) and rms_eps.value() > 0);
    }

    uint64_t* trace_ptr = nullptr;
    uint32_t trace_capacity = 0;
    if (dispatch_phase_trace) {
        const auto& trace = *dispatch_phase_trace;
        DJ_HOST_ASSERT(trace.defined() and trace.device() == y.device() and trace.scalar_type() == torch::kInt64 and
                       trace.is_contiguous() and trace.dim() == 3,
                       "Dispatch phase trace requires a contiguous int64 tensor on the output device");
        const auto geometry = get_dispatch_phase_trace_shape(trace.size(1) - 2);
        DJ_HOST_ASSERT(trace.sizes() == c10::IntArrayRef(geometry.data(), geometry.size()),
                       "Dispatch phase trace shape must match get_dispatch_phase_trace_shape(record_capacity)");
        const auto trace_address = reinterpret_cast<uintptr_t>(trace.data_ptr());
        DJ_HOST_ASSERT(trace_address % kL2SectorBytes == 0, "Dispatch phase trace must be aligned to an L2 sector");
        const auto check_no_overlap = [&](const torch::Tensor& other) {
            if (other.numel() == 0)
                return;
            const auto address = reinterpret_cast<uintptr_t>(other.data_ptr());
            const bool overlaps = trace_address <= address
                ? address - trace_address < trace.nbytes()
                : trace_address - address < other.nbytes();
            DJ_HOST_ASSERT(not overlaps, "Dispatch phase trace must not overlap another MegaMoE tensor");
        };
        check_no_overlap(sym_buffer);
        check_no_overlap(handle.buffer_offsets);
        check_no_overlap(y);
        for (const auto* pair : {&l1_weights_tuple, &l2_weights_tuple}) {
            check_no_overlap(std::get<0>(*pair));
            check_no_overlap(std::get<1>(*pair));
        }
        for (const auto* pair : {&shared_l1_weights_tuple_opt, &shared_l2_weights_tuple_opt}) {
            if (pair->has_value()) {
                check_no_overlap(std::get<0>(pair->value()));
                check_no_overlap(std::get<1>(pair->value()));
            }
        }
        if (cumulative_local_expert_recv_stats)
            check_no_overlap(*cumulative_local_expert_recv_stats);
        if (rms_weight)
            check_no_overlap(*rms_weight);
        if (timer)
            check_no_overlap(*timer);
        trace_ptr = reinterpret_cast<uint64_t*>(trace.data_ptr<int64_t>());
        trace_capacity = static_cast<uint32_t>(geometry[1] - 2);
    }

    // Check stats counter
    const uint32_t num_experts_per_rank = num_experts / num_ranks;
    if (cumulative_local_expert_recv_stats.has_value()) {
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt32);
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->device() == y.device());
    }

    // Check transformed weights and scales
    const auto l1 = check_weights(l1_weights_tuple, intermediate_hidden / (layout::BLOCK_N / 2), hidden, num_experts_per_rank);
    const auto l2 = check_weights(l2_weights_tuple, hidden / layout::BLOCK_N, intermediate_hidden, num_experts_per_rank);
    layout::LinearWeights shared_l1{}, shared_l2{};
    if (num_shared_experts > 0) {
        shared_l1 = check_weights(shared_l1_weights_tuple_opt.value(),
                                  workspace.config.shared_intermediate_hidden / (layout::BLOCK_N / 2), hidden);
        shared_l2 = check_weights(shared_l2_weights_tuple_opt.value(),
                                  hidden / layout::BLOCK_N, workspace.config.shared_intermediate_hidden);
    }
    // NOTES: All weights/SFs must be on the current device, like y and sym_buffer
    const auto activation_clamp = activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DJ_HOST_ASSERT(activation_clamp >= 0);
    const MegaMoEArgs args{
        .workspace = workspace,
        .sym_buffer = {sym_buffer_ptrs[rank_idx], static_cast<uint32_t>(rank_idx), handle.buffer_offsets.data_ptr<int64_t>()},
        .y = y,
        .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats.has_value() ?
            cumulative_local_expert_recv_stats->data_ptr<int32_t>() : nullptr,
        .weights = {l1, l2, shared_l1, shared_l2},
        .num_tokens = num_tokens,
        .activation_clamp = static_cast<float>(c10::BFloat16(activation_clamp)),
        .rms_weight = rms_weight.has_value() ? rms_weight->data_ptr() : nullptr,
        .rms_eps = rms_eps.value_or(0.0f),
        .low_latency = low_latency,
        .timer = timer.has_value() ? timer->data_ptr<int64_t>() : nullptr,
        .urma_channels = combine_urma ? (handle.tilexr_combine_channels != nullptr ?
            handle.tilexr_combine_channels : handle.allocation->urma->device_channels) : nullptr,
        .urma_rows = combine_urma ? handle.combine_urma_rows.data_ptr<int32_t>() : nullptr,
        .urma_port_mode = combine_urma and handle.tilexr_combine_channels == nullptr ? handle.allocation->urma->port_mode : 0,
        .before_launch = before_launch,
        .no_dispatch = no_dispatch,
        .tilexr_op_mode = mode_index,
    };
    if (dispatch) {
        if (handle.tilexr_channels != nullptr) {
            launch_dispatch_urma(args, *dispatch_workspace, handle.tilexr_channels,
                                 trace_ptr, trace_capacity, handle.tilexr_include);
        } else {
            const auto& channels = handle.allocation->dispatch_urma;
            DJ_HOST_ASSERT(channels != nullptr and channels->channels.size() == num_ranks - 1 and
                           channels->device_channels != nullptr, "Dispatch URMA channels were not initialized");
            launch_dispatch_urma(args, *dispatch_workspace, static_cast<uint64_t*>(channels->device_channels),
                                 trace_ptr, trace_capacity);
        }
    } else {
        launch_mega_moe(args);
    }
}

static void register_apis(py::module_& m) {
    m.attr("_mega_moe_block_n") = layout::BLOCK_N;
    m.def("_tilexr_dispatch_domain", &deep_gemm::tilexr_dispatch_domain);
    m.def("_tilexr_dispatch_buffer", [](uint32_t rank, const std::vector<int64_t>& peers, int64_t bytes,
                                        uint64_t channels, const std::string& include, uint64_t combine_channels) {
        return std::make_unique<SymmBuffer>(rank, peers, bytes, channels, include, combine_channels);
    });
    py::class_<SymmBuffer>(m, "SymmBuffer")
        .def(py::init<uint32_t, uint32_t, const std::string&, int64_t, bool>(),
             py::arg("rank_idx"), py::arg("num_ranks"), py::arg("hccl_group_name"), py::arg("num_bytes"),
             py::arg("dispatch_urma_write") = false)
        .def_readonly("buffer", &SymmBuffer::buffer)
        .def_readonly("combine_urma_rows", &SymmBuffer::combine_urma_rows)
        .def_readonly("dispatch_urma_write", &SymmBuffer::dispatch_urma_write)
        .def("prepare_combine_urma", &SymmBuffer::prepare_combine_urma,
             py::arg("rank_hosts") = std::vector<uint32_t>{}, py::arg("port_mode") = 0)
        .def_property_readonly("combine_urma_info", [](const SymmBuffer& handle) {
            TORCH_CHECK(handle.allocation->urma != nullptr, "Combine URMA channels are not prepared");
            py::dict info;
            info["port_mode"] = handle.allocation->urma->port_mode;
            info["endpoint_widths"] = handle.allocation->urma->endpoint_widths;
            return info;
        })
        .def_readonly("buffer_ptrs", &SymmBuffer::buffer_ptrs);
    register_tilexr_clock(m);
    m.attr("_clock_align_mailbox_bytes") = sizeof(clock_align::Mailbox);
    m.attr("_clock_align_samples") = clock_align::kSamples;
    m.def("_clock_align_warmup", [] {
        clock_align::compile_sync();
        clock_align::compile_sleep_until();
    });
    m.def("_clock_align_sample", [](const SymmBuffer& handle, uint32_t rank, const torch::Tensor& samples) {
        const auto& buffer = handle.buffer;
        const auto world = handle.buffer_ptrs.size();
        TORCH_CHECK(rank < world and world <= layout::kNumMaxRanks and
                    buffer.nbytes() == world * sizeof(clock_align::Mailbox) and
                    reinterpret_cast<uintptr_t>(buffer.data_ptr()) == static_cast<uint64_t>(handle.buffer_ptrs[rank]),
                    "clock-align requires a dedicated symmetric mailbox and its local rank");
        TORCH_CHECK(samples.device() == buffer.device() and samples.is_contiguous() and
                    samples.scalar_type() == torch::kInt64 and samples.dim() == 2 and
                    samples.size(0) == clock_align::kSamples and samples.size(1) == clock_align::kSampleWords,
                    "invalid clock-align sample tensor");
        const c10::DeviceGuard guard(buffer.device());
        clock_align::launch_sync(buffer.data_ptr(), handle.buffer_offsets.data_ptr<int64_t>(), rank,
                                 static_cast<uint32_t>(world), samples.data_ptr<int64_t>());
    });
    m.def("_clock_align_sleep_until", [](uint64_t deadline, const torch::Tensor& cycles) {
        TORCH_CHECK(cycles.device().type() == c10::DeviceType::PrivateUse1 and cycles.is_contiguous() and
                    cycles.scalar_type() == torch::kInt64 and cycles.dim() == 1 and cycles.numel() == 2,
                    "invalid clock-align release tensor");
        const c10::DeviceGuard guard(cycles.device());
        clock_align::launch_sleep_until(deadline, cycles.data_ptr<int64_t>());
    });
    m.def("get_symm_buffer_size_for_mega_moe", &get_symm_buffer_size_for_mega_moe,
          py::arg("num_ranks"), py::arg("num_experts"), py::arg("num_max_tokens_per_rank"), py::arg("num_topk"),
          py::arg("hidden"), py::arg("intermediate_hidden"), py::arg("mma_type"), py::arg("activation"),
          py::arg("num_shared_experts") = 0, py::arg("pod_union_sync") = 0, py::arg("dispatch_urma_write") = false,
          py::arg("combine_sentinel") = false);
    // Borrowed views: keep the handle and its registered layout alive throughout replay.
    m.def("_mega_moe_no_dispatch_views", [](SymmBuffer& handle, uint32_t experts, uint32_t capacity,
            uint32_t topk, uint32_t hidden, uint32_t intermediate, uint32_t shared) {
        const auto world = static_cast<uint32_t>(handle.buffer_ptrs.size());
        const auto w = handle.get_workspace(get_workspace(world, experts, capacity, topk, hidden, intermediate, shared, 0).config);
        const auto& b = handle.buffer;
        return py::make_tuple(
            slice_buffer(b, w.expert_src_m_end.offset, {experts / world, w.config.src_m_end_gm_stride}, torch::kInt32),
            slice_buffer(b, w.routed_m_block_count.offset, {1}, torch::kInt32),
            slice_buffer(b, w.progress.blocks.offset,
                {w.num_max_progress_blocks, layout::kNumProgressShards, kL2SectorBytes / sizeof(int32_t)}, torch::kInt32),
            w.config.get_num_ring_blocks());
    });
    m.def("get_dispatch_phase_trace_shape", &get_dispatch_phase_trace_shape, py::arg("record_capacity") = 4096);
    m.def("_tilexr_stage_views", [](SymmBuffer& handle, uint32_t experts, uint32_t capacity,
            uint32_t topk, uint32_t hidden, uint32_t intermediate, uint32_t shared) {
        TORCH_CHECK(handle.tilexr_channels != nullptr, "需要TileXR Dispatch工作区");
        const auto ranks = static_cast<uint32_t>(handle.buffer_ptrs.size());
        const auto w = handle.get_dispatch_workspace(get_workspace(ranks, experts, capacity, topk, hidden, intermediate, shared, 0).config);
        const auto& b = handle.buffer;
        py::dict views;
        views["prefixes"] = slice_buffer(b, w.expert_src_m_end.offset,
            {experts / ranks, w.config.src_m_end_gm_stride}, torch::kInt32);
        views["count"] = slice_buffer(b, w.routed_m_block_count.offset, {1}, torch::kInt32);
        views["progress"] = slice_buffer(b, w.progress.blocks.offset,
            {ep64_dispatch::layout::kNumProgressStages, w.num_max_progress_blocks,
             ep64_dispatch::layout::kNumProgressShards, kL2SectorBytes / sizeof(uint32_t)}, torch::kInt32);
        views["routed_output"] = slice_buffer(b, w.routed.output.offset,
            {w.config.num_ring_rows, hidden}, torch::kBFloat16);
        views["combine_input"] = slice_buffer(b, w.combine_input.offset,
            {(topk + (shared > 0)) * capacity, hidden}, torch::kBFloat16);
        views["source_metadata"] = slice_buffer(b, w.routed.src_metadata.offset,
            {w.config.num_full_pool_rows}, torch::kInt32);
        views["route_weights"] = slice_buffer(b, w.routed.topk_weights.offset,
            {w.config.num_full_pool_rows}, torch::kFloat32);
        views["ring_blocks"] = w.config.get_num_ring_blocks();
        return views;
    });
    m.def("fp8_fp4_mega_moe", &fp8_fp4_mega_moe,
          py::arg("y"), py::arg("l1_weights_tuple"), py::arg("l2_weights_tuple"),
          py::arg("shared_l1_weights_tuple_opt"), py::arg("shared_l2_weights_tuple_opt"),
          py::arg("cumulative_local_expert_recv_stats"), py::arg("sym_buffer"),
          py::arg("sym_buffer_ptrs"), py::arg("rank_idx"), py::arg("num_max_tokens_per_rank"),
          py::arg("num_experts"), py::arg("num_topk"), py::arg("hidden"),
          py::arg("intermediate_hidden"), py::arg("num_shared_experts"), py::arg("recipe"),
          py::arg("activation"), py::arg("activation_clamp_opt"), py::arg("fast_math"),
          py::arg("rms_weight") = py::none(), py::arg("rms_eps") = py::none(), py::arg("low_latency") = py::none(),
          py::arg("timer") = py::none(), py::arg("combine_urma") = false, py::arg("pod_union_sync") = 0,
          py::arg("before_launch") = nullptr, py::arg("no_dispatch") = false, py::arg("dispatch_phase_trace") = py::none(),
          py::arg("tilexr_op_mode") = "full", py::arg("combine_sentinel") = false);
}

} // namespace deep_gemm::mega_moe
