/* Copyright (c) 2026 DeepGEMM-Ascend contributors.
 * 编排单轮 URMA (SIMT WQE + SIMD/MTE3 SQ) 与 MTE (Peer-Memory) 设备任务表。
 */
#include "round.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace DispatchAblation {
namespace {

void AlignBlob(std::vector<uint8_t> &blob, size_t alignment)
{
    const size_t aligned = (blob.size() + alignment - 1U) & ~(alignment - 1U);
    blob.resize(aligned, 0);
}

void AppendBytes(std::vector<uint8_t> &blob, const void *src, size_t bytes)
{
    if (bytes == 0) {
        return;
    }
    const size_t offset = blob.size();
    blob.resize(offset + bytes);
    std::memcpy(blob.data() + offset, src, bytes);
}

} // namespace

PreparedRound BuildRound(
    const CaseConfig &cfg,
    const RankPlan &plan,
    uint32_t rank,
    std::vector<HardwareQueue> &hardware,
    const std::array<uint64_t, kRanks> &mtePeerBases,
    uint64_t urmaLocalBase,
    uint64_t urmaRemoteOffset,
    uint64_t mteLocalOffset,
    uint64_t mteRemoteOffset,
    uint64_t pauseCycles,
    uint32_t roundToken)
{
    PreparedRound out;
    out.urmaPlans.resize(kUrmaCores);
    out.mtePlans.resize(kMteCores);

    const uint32_t totalBlocks = cfg.TotalBlocks();
    const bool waitMteHead = (cfg.mode == SplitMode::HeadMte && cfg.headMteSync && cfg.headMteBlocks > 0);

    // 1. 映射 URMA 队列到 [core][lane]
    std::array<std::array<int, kLanesPerUrmaCore>, kUrmaCores> laneMap{};
    for (auto &row : laneMap) {
        row.fill(-1);
    }
    for (size_t i = 0; i < plan.urmaQueues.size(); ++i) {
        const auto &q = plan.urmaQueues[i];
        if (q.packets.empty()) {
            continue;
        }
        Require(q.core < kUrmaCores && q.lane < kLanesPerUrmaCore && laneMap[q.core][q.lane] == -1,
            "URMA 队列到 (core, lane) 映射冲突");
        laneMap[q.core][q.lane] = int(i);
    }

    // 2. 编排 32 个 URMA AIV 的 header 模板、按 M-block 的 wave 与 SQ/CQ 状态
    for (uint32_t core = 0; core < kUrmaCores; ++core) {
        auto &cp = out.urmaPlans[core];
        cp.pauseCycles = pauseCycles;
        cp.roundToken = roundToken;
        cp.waitMteHead = waitMteHead ? 1U : 0U;

        std::vector<std::array<uint64_t, kBbBytes / sizeof(uint64_t)>> coreHeaders;
        std::unordered_map<uint32_t, uint32_t> headerIdxMap;
        std::array<std::vector<std::vector<const UrmaPacket *>>, kLanesPerUrmaCore> stagePackets;
        std::array<int, kLanesPerUrmaCore> lastStage{};
        lastStage.fill(-1);
        std::array<uint32_t, kLanesPerUrmaCore> laneCqeCount{};
        std::array<uint32_t, kLanesPerUrmaCore> headStart{};

        for (uint32_t lane = 0; lane < kLanesPerUrmaCore; ++lane) {
            stagePackets[lane].resize(totalBlocks);
            const int qi = laneMap[core][lane];
            if (qi < 0) {
                continue;
            }
            const auto &hw = hardware[qi];
            headStart[lane] = hw.head;
            for (const auto &p : plan.urmaQueues[qi].packets) {
                const uint32_t key = (lane << 16) | p.peer;
                if (headerIdxMap.find(key) == headerIdxMap.end()) {
                    const auto &ep = hw.peers[p.peer];
                    const auto &mem = ep.memory;
                    std::array<uint64_t, kBbBytes / sizeof(uint64_t)> hdr{};
                    const uint32_t ctrl = (uint32_t(mem.tokenValueValid) << 28) | (mem.rmtJettyType << 29);
                    hdr[0] = uint64_t(ctrl) | (uint64_t(mem.targetHint) << 32);
                    hdr[1] = uint64_t((mem.tpn & 0xFFFFFFU) | (1U << 24)) | (uint64_t(mem.tid & 0xFFFFFU) << 32);
                    hdr[2] = uint64_t(ep.eid[0]) | (uint64_t(ep.eid[1]) << 32);
                    hdr[3] = uint64_t(ep.eid[2]) | (uint64_t(ep.eid[3]) << 32);
                    hdr[4] = uint64_t(mem.rmtTokenValue);
                    hdr[5] = 0;
                    hdr[6] = uint64_t(hw.sq.localTokenId) << 32;
                    hdr[7] = 0;
                    headerIdxMap.emplace(key, uint32_t(coreHeaders.size()));
                    coreHeaders.push_back(hdr);
                }
                Require(p.stage < totalBlocks, "URMA packet stage 越界");
                stagePackets[lane][p.stage].push_back(&p);
                lastStage[lane] = std::max(lastStage[lane], int(p.stage));
            }
        }
        Require(coreHeaders.size() <= kMaxCoreHeaders, "单核 URMA WQE header 数量超过 UB 上限");
        AlignBlob(out.urmaBlob, kBbBytes);
        cp.headersOffset = uint32_t(out.urmaBlob.size());
        cp.headerCount = uint32_t(coreHeaders.size());
        AppendBytes(out.urmaBlob, coreHeaders.data(), coreHeaders.size() * kBbBytes);

        cp.firstWave = uint32_t(out.urmaWaves.size());
        const uint32_t firstUrmaStage = waitMteHead ? std::min(cfg.headMteBlocks, totalBlocks) : 0U;
        for (uint32_t stage = firstUrmaStage; stage < totalBlocks; ++stage) {
            // 将本 M-block 中该核两条 lane 的包切分为每波最多 kWaveMaxTasks 条 WQE
            std::array<size_t, kLanesPerUrmaCore> cursor{};
            bool firstSubWave = true;
            while (true) {
                bool anyRemain = false;
                for (uint32_t lane = 0; lane < kLanesPerUrmaCore; ++lane) {
                    if (cursor[lane] < stagePackets[lane][stage].size()) {
                        anyRemain = true;
                    }
                }
                if (!anyRemain) {
                    // 空块仍保留节拍，避免小 BS 下无包的核提前跳到后续块。
                    if (firstSubWave) {
                        UrmaWave empty{};
                        empty.stageIdx = stage;
                        empty.flags = kWaveFlagPauseBefore;
                        out.urmaWaves.push_back(empty);
                    }
                    break;
                }

                UrmaWave wave{};
                wave.stageIdx = stage;
                if (firstSubWave) {
                    wave.flags |= kWaveFlagPauseBefore;
                    firstSubWave = false;
                }
                std::vector<UrmaTask> waveTasks;
                uint32_t budget = kWaveMaxTasks;

                for (uint32_t lane = 0; lane < kLanesPerUrmaCore && budget > 0; ++lane) {
                    const int qi = laneMap[core][lane];
                    if (qi < 0 || cursor[lane] >= stagePackets[lane][stage].size()) {
                        continue;
                    }
                    auto &hw = hardware[qi];
                    const auto &vec = stagePackets[lane][stage];
                    const size_t remain = vec.size() - cursor[lane];
                    const size_t take = std::min<size_t>(remain, budget);
                    budget -= uint32_t(take);

                    const uint32_t startHead = hw.head;
                    const uint32_t wqeOffset = uint32_t(waveTasks.size()) * kBbBytes;
                    for (size_t i = 0; i < take; ++i) {
                        const auto *p = vec[cursor[lane] + i];
                        const bool isLastOfStage = (cursor[lane] + i + 1 == vec.size());
                        const bool isLastOfAll = isLastOfStage && (int(stage) == lastStage[lane]);
                        uint32_t flag = 0;
                        if (isLastOfAll) {
                            flag = kSqeFlagFencedCompletion;
                            laneCqeCount[lane] += 1;
                        } else if (isLastOfStage) {
                            flag = kSqeFlagCompletion;
                            laneCqeCount[lane] += 1;
                        }
                        const auto &ep = hw.peers[p->peer];
                        UrmaTask t{};
                        t.localAddr = urmaLocalBase + uint64_t(p->localRow) * cfg.tokenBytes + p->byteOffset;
                        t.remoteAddr = ep.base + urmaRemoteOffset + uint64_t(p->remoteRow) * cfg.tokenBytes + p->byteOffset;
                        t.length = p->bytes;
                        t.headWord = PackHeadWord(hw.head, hw.sqDepth, flag);
                        t.headerIdx = headerIdxMap.at((lane << 16) | p->peer);
                        waveTasks.push_back(t);
                        hw.head += 1;
                    }
                    cursor[lane] += take;

                    const uint32_t totalBytes = uint32_t(take) * kBbBytes;
                    const uint32_t sqSlot = startHead % hw.sqDepth;
                    const uint32_t tailBytes = (hw.sqDepth - sqSlot) * kBbBytes;
                    const uint32_t firstBytes = std::min(totalBytes, tailBytes);
                    const uint32_t secondBytes = totalBytes - firstBytes;

                    auto &op = wave.ops[wave.activeLanes++];
                    op.lane = lane;
                    op.wqeOffset = wqeOffset;
                    op.sqOffset = sqSlot * kBbBytes;
                    op.firstBytes = firstBytes;
                    op.secondBytes = secondBytes;
                    op.finalHead = hw.head % hw.sqDepth;

                    wave.ringMask |= (1U << lane);
                    wave.ringHeads[lane] = hw.head % hw.sqDepth;
                }

                AlignBlob(out.urmaBlob, 32);
                wave.tasksOffset = uint32_t(out.urmaBlob.size());
                wave.totalTasks = uint32_t(waveTasks.size());
                AppendBytes(out.urmaBlob, waveTasks.data(), waveTasks.size() * sizeof(UrmaTask));
                wave.flags |= kWaveFlagRingDoorbell;
                out.urmaWaves.push_back(wave);
            }
        }
        cp.waveCount = uint32_t(out.urmaWaves.size()) - cp.firstWave;

        for (uint32_t lane = 0; lane < kLanesPerUrmaCore; ++lane) {
            const int qi = laneMap[core][lane];
            if (qi < 0 || laneCqeCount[lane] == 0) {
                continue;
            }
            auto &hw = hardware[qi];
            Require(hw.head - headStart[lane] < hw.sqDepth && laneCqeCount[lane] < hw.cq.depth,
                "单轮 WQE/CQE 超过队列容量，请使用硬件默认 --sq-depth 0");
            auto &q = cp.queues[lane];
            q.sqBase = hw.sq.bufAddr;
            q.sqDoorbell = hw.sq.dbAddr;
            q.sqHead = hw.sq.headAddr;
            q.sqTail = hw.sq.tailAddr;
            q.cqBase = hw.cq.bufAddr;
            q.cqDoorbell = hw.cq.dbAddr;
            q.cqTail = hw.cq.tailAddr;
            q.cqMask = hw.cq.depth - 1U;
            q.cqShift = hw.cq.baseBkShift;
            q.cqBegin = hw.cqTail;
            q.cqeCount = laneCqeCount[lane];
            q.finalHead = hw.head;
            hw.cqTail += laneCqeCount[lane];
        }
    }

    // 3. 编排 32 个 MTE AIV 的 M-block 搬运阶段与任务
    const uint64_t myLocalMteBase = mtePeerBases[rank] + mteLocalOffset;
    for (uint32_t mteCore = 0; mteCore < kMteCores; ++mteCore) {
        auto &mp = out.mtePlans[mteCore];
        mp.firstStage = uint32_t(out.mteStages.size());
        mp.roundToken = roundToken;
        mp.pauseCycles = pauseCycles;

        const auto &pkts = plan.mteCorePackets[mteCore];
        size_t cursor = 0;
        const uint32_t signalStage = (waitMteHead && cfg.headMteBlocks > 0)
            ? std::min(cfg.headMteBlocks, totalBlocks) - 1U
            : totalBlocks;

        const uint32_t mteEnd = cfg.mode == SplitMode::HeadMte ?
            std::min(cfg.headMteBlocks, totalBlocks) : totalBlocks;
        for (uint32_t stage = 0; stage < mteEnd; ++stage) {
            const uint32_t firstTask = uint32_t(out.mteTasks.size());
            while (cursor < pkts.size() && pkts[cursor].stage == stage) {
                const auto &p = pkts[cursor++];
                const uint64_t localAddr = myLocalMteBase + uint64_t(p.localRow) * cfg.tokenBytes + p.byteOffset;
                const uint64_t remoteAddr = mtePeerBases[p.peer] + mteRemoteOffset +
                    uint64_t(p.remoteRow) * cfg.tokenBytes + p.byteOffset;
                MteTask t{};
                // READ (Pull): remote -> local; WRITE (Push): local -> remote
                t.srcAddr = cfg.read ? remoteAddr : localAddr;
                t.dstAddr = cfg.read ? localAddr : remoteAddr;
                t.bytes = p.bytes;
                out.mteTasks.push_back(t);
            }
            const uint32_t taskCount = uint32_t(out.mteTasks.size()) - firstTask;
            const bool needSignal = (stage == signalStage);
            MteStage ms{};
            ms.firstTask = firstTask;
            ms.taskCount = taskCount;
            ms.stageIdx = stage;
            ms.flags = kMteFlagPauseBefore | (needSignal ? kMteFlagSignalHeadDone : 0U);
            out.mteStages.push_back(ms);
        }
        mp.stageCount = uint32_t(out.mteStages.size()) - mp.firstStage;
    }

    return out;
}

} // namespace DispatchAblation
