#pragma once
// Copyright (c) 2026, DeepGEMM Ascend contributors.
// PR2 Combine批次接口的TileXR队列适配；每个AIV独占QP16..47。
// 与Dispatch使用不同QP，WQE经MTE3发布，每行使用TileXR要求的独立CQE。
#include <deep_gemm/ascend.hpp>
#include <deep_gemm/ep64_dispatch/tilexr_channel.hpp>
#include <tilexr/comm/udma/device/api.h>

namespace deep_gemm::ep64_dispatch::tilexr_combine {
constexpr uint32_t kWqeBytes = 64, kBatchRows = 64;
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kWqeDone{6};
constexpr PipeEvent<PIPE_S, PIPE_MTE3> kWqeReady{6};
struct State {
    uint32_t head, committed_head, start_head, completions, completed, sq_depth, cq_depth;
};

struct PendingCompletion {
    __gm__ TileXR::UDMAInfo* info;
    uint32_t peer, qp, target;
    bool pending;

    __aicore__ void drain() const {
        if (pending) {
            const auto status = TileXR::UDMAPollCQ(info, peer, qp, target);
            assert(status == 0);
        }
    }
};

class Jetty {
    __gm__ TileXRChannel* peers_;
    __gm__ TileXR::UDMAInfo* info_;
    __gm__ TileXR::UDMAWQCtx* queue_;
    __ubuf__ uint8_t* scratch_;
    uint32_t rank_, qp_, stage_head_;
public:
    __ubuf__ State* state;
    uint32_t num_written_wqes = 0;
    __aicore__ Jetty(__ubuf__ State* s, __ubuf__ uint8_t* scratch, __gm__ TileXRChannel* peers,
                     uint32_t rank, uint32_t core): peers_(peers), scratch_(scratch), rank_(rank), qp_(16 + core), state(s) {
        info_ = reinterpret_cast<__gm__ TileXR::UDMAInfo*>(peers[0].info);
        // shared-QP域同一qp的所有peer共享物理SQ/CQ；选任一非self条目读取队列。
        queue_ = TileXR::UDMAGetWQCtx(info_, rank == 0 ? 1 : 0, qp_);
        const auto cq = TileXR::UDMAGetSCQCtx(info_, rank == 0 ? 1 : 0, qp_);
        TileXR::UDMADeviceQueueState device;
        state->head = state->committed_head = state->start_head = device.Load(queue_->headAddr);
        state->completions = state->completed = device.Load(cq->tailAddr);
        state->sq_depth = queue_->depth;
        state->cq_depth = cq->depth;
        notify<PIPE_MTE3, PIPE_S>(kWqeDone);
    }
    __aicore__ bool has_peer(uint32_t peer) const { return peer / 8 != rank_ / 8 && peers_[peer].bytes != 0; }
    __aicore__ void begin_stage(uint32_t head) {
        wait<PIPE_MTE3, PIPE_S>(kWqeDone);
        stage_head_ = head;
        num_written_wqes = 0;
    }
    __aicore__ uint32_t write_at(uint32_t head, uint32_t peer, uint64_t offset, __gm__ const void* src, uint32_t bytes) {
        assert(has_peer(peer) && offset <= peers_[peer].bytes && bytes <= peers_[peer].bytes - offset);
        assert(num_written_wqes < kBatchRows);
        auto wqe = scratch_ + num_written_wqes * kWqeBytes;
        TileXR::UDMAClearWqeScratch(wqe, kWqeBytes);
        TileXR::UDMAFillSqeCtx<TileXR::UDMAOpcode::WRITE>(reinterpret_cast<__ubuf__ TileXR::UDMASqeCtx*>(wqe),
            reinterpret_cast<__gm__ uint8_t*>(peers_[peer].remote_base + offset),
            TileXR::UDMAGetRemoteMemInfo(info_, peer, qp_), head, TileXR::TILEXR_UDMA_SQE_FLAG_ORDERED_COMPLETION);
        TileXR::UDMAFillSgeCtx(reinterpret_cast<__ubuf__ TileXR::UDMASgeCtx*>(wqe + sizeof(TileXR::UDMASqeCtx)),
            bytes, reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ void*>(src)), queue_->localTokenId);
        ++num_written_wqes;
        return head + 1;
    }
    // TileXR每行独立CQE，不能沿用Hcomm的末行checkpoint数量推导。
    __aicore__ void checkpoint_last_write() { state->completions += num_written_wqes; }
    __aicore__ void flush_stage() {
        asc_sync_data_barrier(DSB_UB);
        notify<PIPE_S, PIPE_MTE3>(kWqeReady);
        wait<PIPE_S, PIPE_MTE3>(kWqeReady);
        const uint32_t slot = stage_head_ % state->sq_depth;
        const uint32_t first = min(num_written_wqes, state->sq_depth - slot);
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(queue_->bufAddr + uint64_t{slot} * kWqeBytes),
            scratch_, 1, first * kWqeBytes, static_cast<asc_store_l2_cache_mode>(12), first * kWqeBytes, first * kWqeBytes);
        if (first != num_written_wqes) {
            const auto bytes = (num_written_wqes - first) * kWqeBytes;
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(queue_->bufAddr), scratch_ + first * kWqeBytes,
                1, bytes, static_cast<asc_store_l2_cache_mode>(12), bytes, bytes);
        }
        notify<PIPE_MTE3, PIPE_S>(kWqeDone);
        num_written_wqes = 0;
    }
    __aicore__ void commit() {
        if (state->head == state->committed_head) return;
        TileXR::UDMADeviceQueueState device;
        device.Store(queue_->headAddr, state->head);
        device.Store(queue_->wqeCntAddr, device.Load(queue_->wqeCntAddr) + state->head - state->committed_head);
        TileXR::UDMARingDoorbell(state->head, queue_);
        state->committed_head = state->head;
    }
    __aicore__ uint32_t poll() {
        if (state->completed != state->completions) {
            const auto status = TileXR::UDMAPollCQ(info_, rank_ == 0 ? 1 : 0, qp_, state->completions);
            assert(status == 0);
            state->completed = state->completions;
        }
        return state->completed;
    }
    __aicore__ PendingCompletion snapshot_completion() const {
        return {info_, rank_ == 0 ? 1u : 0u, qp_, state->completions,
                state->completed != state->completions};
    }
    __aicore__ void close() { wait<PIPE_MTE3, PIPE_S>(kWqeDone); }
};
}
