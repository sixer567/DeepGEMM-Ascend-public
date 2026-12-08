/* Copyright (c) 2026 DeepGEMM-Ascend contributors.
 * Dispatch URMA + MTE 最小消融实验独立 AIV Kernel。
 * - AIV 0..31  : URMA 核组（SIMT 构 64B WQE + SIMD/MTE3 刷 SQ + Doorbell + CQ 排空）
 * - AIV 32..63 : MTE  核组（双缓冲 MTE2 -> UB -> MTE3 搬运 Peer-Memory）
 * - 支持 READ / WRITE 双方向、按 M-block 节拍停顿（pauseCycles）以及 HeadMte 核间同步。
 */
#include "abi.h"
#include "kernel_operator.h"
#include "simt_api/device_functions.h"
#include <tilexr/comm/udma/device/api.h>

using namespace AscendC;

namespace DispatchAblation {

template <uint32_t Opcode>
__simt_vf__ __aicore__ LAUNCH_BOUND(kFanoutThreads) inline void BuildWqeSimt(
    __ubuf__ uint64_t *out, __ubuf__ const uint64_t *headers,
    __ubuf__ const UrmaTask *tasks, uint32_t totalTasks)
{
    for (uint32_t task = threadIdx.x; task < totalTasks; task += kFanoutThreads) {
        const auto *t = tasks + task;
        const auto *hdr = headers + uint64_t(t->headerIdx) * (kBbBytes / sizeof(uint64_t));
        auto *wqe = out + uint64_t(task) * (kBbBytes / sizeof(uint64_t));
        wqe[0] = hdr[0] | uint64_t(t->headWord) | (uint64_t(Opcode) << 40);
        wqe[1] = hdr[1];
        wqe[2] = hdr[2];
        wqe[3] = hdr[3];
        wqe[4] = hdr[4];
        wqe[5] = t->remoteAddr;
        wqe[6] = hdr[6] | uint64_t(t->length);
        wqe[7] = t->localAddr;
    }
}

__aicore__ inline void WriteU64Dev(uint64_t value, __gm__ uint32_t *dst)
{
    st_dev(uint32_t(value), dst, 0);
    st_dev(uint32_t(value >> 32), dst + 1, 0);
}

__aicore__ inline void FlushWaveSq(const __gm__ UrmaQueue *queues, const __gm__ UrmaWave &wave,
    LocalTensor<uint8_t> &wqe)
{
    const uint32_t activeLanes = wave.activeLanes;
    for (uint32_t i = 0; i < activeLanes; ++i) {
        const auto &op = wave.ops[i];
        const uint64_t sqBase = queues[op.lane].sqBase;
        TileXR::UDMAMte3CopyToSq(wqe, op.wqeOffset,
            reinterpret_cast<GM_ADDR>(sqBase + op.sqOffset), op.firstBytes);
        if (op.secondBytes != 0) {
            TileXR::UDMAMte3CopyToSq(wqe, op.wqeOffset + op.firstBytes,
                reinterpret_cast<GM_ADDR>(sqBase), op.secondBytes);
        }
    }
}

__aicore__ inline void RingWaveDoorbells(const __gm__ UrmaQueue *queues, const __gm__ UrmaWave &wave)
{
    const uint32_t mask = wave.ringMask;
    for (uint32_t lane = 0; lane < kLanesPerUrmaCore; ++lane) {
        if ((mask & (1U << lane)) != 0) {
            st_dev(wave.ringHeads[lane], reinterpret_cast<__gm__ uint32_t *>(queues[lane].sqDoorbell), 0);
        }
    }
}

__aicore__ inline void DrainUrmaQueues(const __gm__ UrmaQueue *queues)
{
    uint32_t tail[kLanesPerUrmaCore];
    uint32_t end[kLanesPerUrmaCore];
    uint32_t mask[kLanesPerUrmaCore];
    uint32_t shift[kLanesPerUrmaCore];
    __gm__ uint32_t *cqWords[kLanesPerUrmaCore];
    uint32_t pendingMask = 0;

    for (uint32_t lane = 0; lane < kLanesPerUrmaCore; ++lane) {
        const auto &q = queues[lane];
        if (q.cqeCount == 0) {
            continue;
        }
        tail[lane] = q.cqBegin;
        end[lane] = q.cqBegin + q.cqeCount;
        mask[lane] = q.cqMask;
        shift[lane] = q.cqShift - 2U;
        cqWords[lane] = reinterpret_cast<__gm__ uint32_t *>(q.cqBase);
        pendingMask |= (1U << lane);
    }

    while (pendingMask != 0) {
        for (uint32_t lane = 0; lane < kLanesPerUrmaCore; ++lane) {
            if ((pendingMask & (1U << lane)) == 0) {
                continue;
            }
            GlobalTensor<uint32_t> entries;
            entries.SetGlobalBuffer(cqWords[lane]);
            uint32_t t = tail[lane];
            while (t != end[lane]) {
                const uint32_t index = (t & mask[lane]) << shift[lane];
                const uint32_t previous = (t & (mask[lane] + 1U)) ? 4U : 0U;
                DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
                    entries[index]);
                const uint32_t header = ld_dev(cqWords[lane] + index, 0);
                if ((header & 4U) == previous) {
                    break;
                }
                ++t;
            }
            tail[lane] = t;
            if (t == end[lane]) {
                const auto &q = queues[lane];
                st_dev(q.finalHead, reinterpret_cast<__gm__ uint32_t *>(q.sqHead), 0);
                st_dev(q.finalHead, reinterpret_cast<__gm__ uint32_t *>(q.sqTail), 0);
                st_dev(t, reinterpret_cast<__gm__ uint32_t *>(q.cqTail), 0);
                st_dev(t & 0xFFFFFFU, reinterpret_cast<__gm__ uint32_t *>(q.cqDoorbell), 0);
                pendingMask &= ~(1U << lane);
            }
        }
    }
}

__aicore__ inline void WaitMteHeadDone(GM_ADDR syncAddr, uint32_t roundToken)
{
    auto *syncWords = reinterpret_cast<__gm__ uint32_t *>(syncAddr);
    GlobalTensor<uint32_t> syncTensor;
    syncTensor.SetGlobalBuffer(syncWords);
    for (uint32_t c = 0; c < kMteCores; ++c) {
        const uint32_t idx = c * kSyncLineWords;
        for (;;) {
            DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
                syncTensor[idx]);
            if (ld_dev(syncWords + idx, 0) == roundToken) {
                break;
            }
        }
    }
}

template <uint32_t Opcode>
__aicore__ inline void RunUrmaCore(uint32_t coreIdx, GM_ADDR urmaPlansAddr, GM_ADDR urmaWavesAddr,
    GM_ADDR urmaBlobAddr, GM_ADDR syncAddr, GM_ADDR traceAddr)
{
    constexpr uint32_t kTaskWords = sizeof(UrmaTask) / sizeof(uint32_t);
    constexpr uint32_t kStageTaskWords = kWaveMaxTasks * kTaskWords;
    constexpr uint32_t kStageWqeBytes = kWaveMaxTasks * kBbBytes;

    TPipe pipe;
    TBuf<TPosition::VECCALC> headersBuf, tasksBuf, wqeBuf;
    pipe.InitBuffer(headersBuf, kMaxCoreHeaders * kBbBytes);
    pipe.InitBuffer(tasksBuf, kStageTaskWords * sizeof(uint32_t));
    pipe.InitBuffer(wqeBuf, kStageWqeBytes);

    auto headers = headersBuf.Get<uint32_t>();
    auto tasks = tasksBuf.Get<uint32_t>();
    auto wqe = wqeBuf.Get<uint8_t>();

    const auto &plan = reinterpret_cast<const __gm__ UrmaCorePlan *>(urmaPlansAddr)[coreIdx];
    if (plan.headerCount != 0) {
        GlobalTensor<uint32_t> gmHeaders;
        gmHeaders.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(urmaBlobAddr + plan.headersOffset));
        DataCopy(headers, gmHeaders, plan.headerCount * (kBbBytes / sizeof(uint32_t)));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    }

    auto *headersPtr = reinterpret_cast<__ubuf__ const uint64_t *>(headers.GetPhyAddr());
    auto *tasksBasePtr = reinterpret_cast<__ubuf__ const UrmaTask *>(tasks.GetPhyAddr());
    auto *wqeBasePtr = reinterpret_cast<__ubuf__ uint64_t *>(wqe.GetPhyAddr());

    const uint64_t baseCycle = static_cast<uint64_t>(AscendC::GetSystemCycle());
    uint64_t firstIssueCycle = 0;
    uint64_t lastIssueCycle = 0;

    if (plan.waitMteHead != 0 && syncAddr != nullptr) {
        WaitMteHeadDone(syncAddr, plan.roundToken);
    }

    const uint64_t pauseCycles = plan.pauseCycles;
    uint64_t nextStageCycle = plan.waitMteHead != 0 ?
        static_cast<uint64_t>(AscendC::GetSystemCycle()) + pauseCycles : baseCycle;
    const auto *waves = reinterpret_cast<const __gm__ UrmaWave *>(urmaWavesAddr) + plan.firstWave;
    for (uint32_t w = 0; w < plan.waveCount; ++w) {
        const auto &wave = waves[w];
        if ((wave.flags & kWaveFlagPauseBefore) != 0 && pauseCycles != 0) {
            while (static_cast<uint64_t>(AscendC::GetSystemCycle()) < nextStageCycle) {}
        }
        if (wave.totalTasks != 0) {
            GlobalTensor<uint32_t> gmTasks;
            gmTasks.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(urmaBlobAddr + wave.tasksOffset));
            DataCopy(tasks[0], gmTasks, wave.totalTasks * kTaskWords);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Simt::VF_CALL<BuildWqeSimt<Opcode>>(AscendC::Simt::Dim3{kFanoutThreads, 1, 1},
                wqeBasePtr, headersPtr, tasksBasePtr, wave.totalTasks);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            FlushWaveSq(plan.queues, wave, wqe);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
        if ((wave.flags & kWaveFlagRingDoorbell) != 0 && wave.ringMask != 0) {
            if (firstIssueCycle == 0) {
                firstIssueCycle = static_cast<uint64_t>(AscendC::GetSystemCycle());
            }
            RingWaveDoorbells(plan.queues, wave);
            lastIssueCycle = static_cast<uint64_t>(AscendC::GetSystemCycle());
        }
        // 同块子波之间不停顿；下一块从本块最后一次提交结束后计时，不追赶绝对时间表。
        nextStageCycle = static_cast<uint64_t>(AscendC::GetSystemCycle()) + pauseCycles;
    }

    DrainUrmaQueues(plan.queues);
    const uint64_t doneCycle = static_cast<uint64_t>(AscendC::GetSystemCycle());
    if (traceAddr != nullptr) {
        auto *traceWords = reinterpret_cast<__gm__ uint32_t *>(traceAddr) +
            uint64_t(coreIdx) * (sizeof(CoreTrace) / sizeof(uint32_t));
        WriteU64Dev(baseCycle, traceWords + 0);
        WriteU64Dev(firstIssueCycle, traceWords + 2);
        WriteU64Dev(lastIssueCycle, traceWords + 4);
        WriteU64Dev(doneCycle, traceWords + 6);
    }
}

__aicore__ inline void RunMteCore(uint32_t mteCoreIdx, GM_ADDR mtePlansAddr, GM_ADDR mteStagesAddr,
    GM_ADDR mteTasksAddr, GM_ADDR syncAddr, GM_ADDR traceAddr)
{
    constexpr uint32_t kStageBytes = 32 * 1024; // 双缓冲每槽 32 KiB，总计 64 KiB UB
    constexpr uint32_t kStageWords = kStageBytes / sizeof(uint32_t);

    TPipe pipe;
    TBuf<TPosition::VECCALC> copyBuf;
    pipe.InitBuffer(copyBuf, 2 * kStageBytes);
    auto ub = copyBuf.Get<uint32_t>();

    const auto &plan = reinterpret_cast<const __gm__ MteCorePlan *>(mtePlansAddr)[mteCoreIdx];
    const auto *stages = reinterpret_cast<const __gm__ MteStage *>(mteStagesAddr) + plan.firstStage;
    const auto *allTasks = reinterpret_cast<const __gm__ MteTask *>(mteTasksAddr);

    const uint64_t baseCycle = static_cast<uint64_t>(AscendC::GetSystemCycle());
    uint64_t firstIssueCycle = 0;
    uint64_t lastIssueCycle = 0;
    const uint64_t pauseCycles = plan.pauseCycles;
    uint64_t nextStageCycle = baseCycle;

    // 预先释放 2 个 UB 槽的 MTE3 -> MTE2 复用信号
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    for (uint32_t s = 0; s < plan.stageCount; ++s) {
        const auto &stage = stages[s];
        if ((stage.flags & kMteFlagPauseBefore) != 0 && pauseCycles != 0) {
            while (static_cast<uint64_t>(AscendC::GetSystemCycle()) < nextStageCycle) {}
        }
        const uint32_t taskCount = stage.taskCount;
        if (taskCount != 0) {
            if (firstIssueCycle == 0) {
                firstIssueCycle = static_cast<uint64_t>(AscendC::GetSystemCycle());
            }
            const auto *stageTasks = allTasks + stage.firstTask;
            for (uint32_t i = 0; i < taskCount; ++i) {
                const uint32_t slot = i & 1U;
                const event_t evt = slot ? EVENT_ID1 : EVENT_ID0;
                const auto &t = stageTasks[i];
                const uint32_t words = t.bytes / sizeof(uint32_t);
                GlobalTensor<uint32_t> srcGm, dstGm;
                srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(t.srcAddr));
                dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(t.dstAddr));

                WaitFlag<HardEvent::MTE3_MTE2>(evt);
                DataCopy(ub[slot * kStageWords], srcGm, words);
                SetFlag<HardEvent::MTE2_MTE3>(evt);
                WaitFlag<HardEvent::MTE2_MTE3>(evt);
                DataCopy(dstGm, ub[slot * kStageWords], words);
                SetFlag<HardEvent::MTE3_MTE2>(evt);
            }
            // 等待当前 M-block 全部 MTE3 落盘
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            lastIssueCycle = static_cast<uint64_t>(AscendC::GetSystemCycle());
        }
        nextStageCycle = static_cast<uint64_t>(AscendC::GetSystemCycle()) + pauseCycles;
        if ((stage.flags & kMteFlagSignalHeadDone) != 0 && syncAddr != nullptr) {
            SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
            auto *syncWords = reinterpret_cast<__gm__ uint32_t *>(syncAddr);
            st_dev(plan.roundToken, syncWords + mteCoreIdx * kSyncLineWords, 0);
        }
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    const uint64_t doneCycle = static_cast<uint64_t>(AscendC::GetSystemCycle());
    if (traceAddr != nullptr) {
        auto *traceWords = reinterpret_cast<__gm__ uint32_t *>(traceAddr) +
            uint64_t(kUrmaCores + mteCoreIdx) * (sizeof(CoreTrace) / sizeof(uint32_t));
        WriteU64Dev(baseCycle, traceWords + 0);
        WriteU64Dev(firstIssueCycle, traceWords + 2);
        WriteU64Dev(lastIssueCycle, traceWords + 4);
        WriteU64Dev(doneCycle, traceWords + 6);
    }
}

template <uint32_t Opcode>
__aicore__ inline void RunDispatchAblation(GM_ADDR urmaPlans, GM_ADDR urmaWaves, GM_ADDR urmaBlob,
    GM_ADDR mtePlans, GM_ADDR mteStages, GM_ADDR mteTasks, GM_ADDR syncAddr, GM_ADDR traceAddr)
{
    const uint32_t coreIdx = GetBlockIdx();
    if (coreIdx < kUrmaCores) {
        RunUrmaCore<Opcode>(coreIdx, urmaPlans, urmaWaves, urmaBlob, syncAddr, traceAddr);
    } else if (coreIdx < kTotalCores) {
        RunMteCore(coreIdx - kUrmaCores, mtePlans, mteStages, mteTasks, syncAddr, traceAddr);
    }
}

} // namespace DispatchAblation

extern "C" __global__ __aicore__ void dispatch_ablation_write(
    GM_ADDR urmaPlans, GM_ADDR urmaWaves, GM_ADDR urmaBlob,
    GM_ADDR mtePlans, GM_ADDR mteStages, GM_ADDR mteTasks,
    GM_ADDR syncAddr, GM_ADDR traceAddr)
{
    DispatchAblation::RunDispatchAblation<uint32_t(TileXR::UDMAOpcode::WRITE)>(
        urmaPlans, urmaWaves, urmaBlob, mtePlans, mteStages, mteTasks, syncAddr, traceAddr);
}

extern "C" __global__ __aicore__ void dispatch_ablation_read(
    GM_ADDR urmaPlans, GM_ADDR urmaWaves, GM_ADDR urmaBlob,
    GM_ADDR mtePlans, GM_ADDR mteStages, GM_ADDR mteTasks,
    GM_ADDR syncAddr, GM_ADDR traceAddr)
{
    DispatchAblation::RunDispatchAblation<uint32_t(TileXR::UDMAOpcode::READ)>(
        urmaPlans, urmaWaves, urmaBlob, mtePlans, mteStages, mteTasks, syncAddr, traceAddr);
}

// 仅在 READ 用例开始前运行，读写超过 L2 容量的独立缓冲区；不进入采样计时。
extern "C" __global__ __aicore__ void dispatch_ablation_scrub(GM_ADDR scratch)
{
    constexpr uint32_t kChunkBytes = 32 * 1024;
    constexpr uint32_t kWords = kChunkBytes / sizeof(uint32_t);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, kChunkBytes);
    auto ub = buffer.Get<uint32_t>();
    GlobalTensor<uint32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(scratch));
    for (uint64_t offset = uint64_t(GetBlockIdx()) * kWords;
         offset < DispatchAblation::kCacheScrubBytes / sizeof(uint32_t);
         offset += uint64_t(DispatchAblation::kTotalCores) * kWords) {
        DataCopy(ub, gm[offset], kWords);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(gm[offset], ub, kWords);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
