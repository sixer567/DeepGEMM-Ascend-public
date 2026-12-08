/* Copyright (c) 2026 DeepGEMM-Ascend contributors.
 * 将 RankPlan 与当轮 SQ/CQ 状态、MR/Peer-Memory 偏移编排为设备侧数据结构。
 */
#pragma once
#include "runtime.h"
#include <cstdint>
#include <vector>

namespace DispatchAblation {

struct PreparedRound {
    std::vector<UrmaCorePlan> urmaPlans; // size = kUrmaCores (32)
    std::vector<UrmaWave> urmaWaves;
    std::vector<uint8_t> urmaBlob;

    std::vector<MteCorePlan> mtePlans;   // size = kMteCores (32)
    std::vector<MteStage> mteStages;
    std::vector<MteTask> mteTasks;
};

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
    uint32_t roundToken);

} // namespace DispatchAblation
