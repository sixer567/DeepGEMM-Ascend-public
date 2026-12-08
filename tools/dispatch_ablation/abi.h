/* Copyright (c) 2026 DeepGEMM-Ascend contributors.
 * Dispatch URMA + MTE 最小消融实验的 Host/Device 共享 ABI。
 * 分核方案 A：AIV 0..31 负责 URMA（24 六口 + 8 两口 + 7 机内 FullMesh），
 *             AIV 32..63 负责 MTE（机内 + 跨机 Peer-Memory）。
 */
#pragma once
#include <cstdint>

namespace DispatchAblation {

// 64P (8机x8卡) Flash 生产拓扑常量
constexpr uint32_t kRanks = 64;
constexpr uint32_t kNode = 8;
constexpr uint32_t kExpertsPerRank = 6;
constexpr uint32_t kRowsPerBlock = 256;

// Token Payload：FP8 (5120B) + Scale (160B) = 5280B（均为 32B 整数倍）
constexpr uint32_t kFp8Bytes = 5120;
constexpr uint32_t kScaleBytes = 160;
constexpr uint32_t kTokenBytes = kFp8Bytes + kScaleBytes;
constexpr uint32_t kAlignBytes = 4096;
constexpr uint32_t kTailBytes = kTokenBytes - kAlignBytes; // 1024 + 160 = 1184B

// 分核方案 A：32 URMA AIV + 32 MTE AIV = 64 AIV
constexpr uint32_t kUrmaCores = 32;
constexpr uint32_t kMteCores = 32;
constexpr uint32_t kTotalCores = kUrmaCores + kMteCores;

// URMA Jetty 布局：24 六口 + 8 两口 + 7 机内 FullMesh
constexpr uint32_t kSixPortQps = 24;
constexpr uint32_t kTwoPortQps = 8;
constexpr uint32_t kClosQps = kSixPortQps + kTwoPortQps; // 32
constexpr uint32_t kFullmeshQps = kNode - 1;             // 7
constexpr uint32_t kLanesPerUrmaCore = 2;                // lane 0: CLOS, lane 1: FullMesh (cores 0..6)

// WQE / SIMT / UB 参数
constexpr uint32_t kBbBytes = 64;
constexpr uint32_t kFanoutThreads = 128;
constexpr uint32_t kMaxCoreHeaders = 128; // 单核最多 64 CLOS peer + 1 FullMesh peer < 128
constexpr uint32_t kWaveMaxTasks = 64;    // 单波最多 64 条 WQE（4 KiB UB）
constexpr uint32_t kMteUbStageBytes = 64 * 1024; // MTE 双缓冲单槽 64 KiB（远大于 5280B）
constexpr uint32_t kSyncLineWords = 16;   // 每核独占 64B cache line 同步标志
constexpr uint64_t kCacheScrubBytes = 256ULL << 20; // A5 128 MiB L2 的两倍，计时外使用

// UDMA SQE 完成标志
constexpr uint32_t kSqeFlagCompletion = 0x20U;
constexpr uint32_t kSqeFlagFencedCompletion = 0x2DU;

// TileXR UDMASqeCtx：低 16 位为 BB 索引，16..23 为 flag，31 为 owner。
constexpr uint32_t PackHeadWord(uint32_t head, uint32_t sqDepth, uint32_t flag)
{
    return (head % sqDepth) | (((head & sqDepth) == 0 ? 1U : 0U) << 31) | (flag << 16);
}

// Wave / Stage 标志位
constexpr uint32_t kWaveFlagRingDoorbell = 1U << 0;
constexpr uint32_t kWaveFlagPauseBefore = 1U << 1;
constexpr uint32_t kWaveFlagWaitMteHead = 1U << 2;

constexpr uint32_t kMteFlagPauseBefore = 1U << 0;
constexpr uint32_t kMteFlagSignalHeadDone = 1U << 1;

// URMA 单条 WQE 任务（SIMT 消费）
struct alignas(8) UrmaTask {
    uint64_t localAddr;
    uint64_t remoteAddr;
    uint32_t length;
    uint32_t headWord;
    uint32_t headerIdx;
    uint32_t reserved;
};
static_assert(sizeof(UrmaTask) == 32);

// URMA 单波中每条 lane 的 SQ 搬运描述（SIMD/MTE3 刷 SQ）
struct UrmaLaneOp {
    uint32_t lane;
    uint32_t wqeOffset;
    uint32_t sqOffset;
    uint32_t firstBytes;
    uint32_t secondBytes;
    uint32_t finalHead;
};
static_assert(sizeof(UrmaLaneOp) == 24);

// URMA 单波发包描述（对应一个 M-block 或 M-block 的子波）
struct UrmaWave {
    uint32_t tasksOffset;
    uint32_t totalTasks;
    uint32_t activeLanes;
    uint32_t stageIdx;
    uint32_t ringMask;
    uint32_t flags;
    uint32_t ringHeads[kLanesPerUrmaCore];
    UrmaLaneOp ops[kLanesPerUrmaCore];
};
static_assert(sizeof(UrmaWave) == (6 + kLanesPerUrmaCore) * sizeof(uint32_t) +
    kLanesPerUrmaCore * sizeof(UrmaLaneOp));

// URMA 单条硬件队列上下文
struct UrmaQueue {
    uint64_t sqBase;
    uint64_t sqDoorbell;
    uint64_t sqHead;
    uint64_t sqTail;
    uint64_t cqBase;
    uint64_t cqDoorbell;
    uint64_t cqTail;
    uint32_t cqMask;
    uint32_t cqShift;
    uint32_t cqBegin;
    uint32_t cqeCount;
    uint32_t finalHead;
    uint32_t reserved;
};
static_assert(sizeof(UrmaQueue) == 80);

// 每个 URMA AIV (0..31) 的整轮计划
struct UrmaCorePlan {
    uint32_t headersOffset;
    uint32_t headerCount;
    uint32_t firstWave;
    uint32_t waveCount;
    uint64_t pauseCycles;
    uint32_t roundToken;
    uint32_t waitMteHead;
    UrmaQueue queues[kLanesPerUrmaCore];
};
static_assert(sizeof(UrmaCorePlan) == 6 * sizeof(uint32_t) + sizeof(uint64_t) +
    kLanesPerUrmaCore * sizeof(UrmaQueue));

// MTE 单条搬运任务（Host 已按 READ/WRITE 解析好 srcAddr -> dstAddr）
struct alignas(8) MteTask {
    uint64_t srcAddr;
    uint64_t dstAddr;
    uint32_t bytes;
    uint32_t reserved;
};
static_assert(sizeof(MteTask) == 24);

// MTE 单个 M-block 的搬运阶段
struct MteStage {
    uint32_t firstTask;
    uint32_t taskCount;
    uint32_t stageIdx;
    uint32_t flags;
};
static_assert(sizeof(MteStage) == 16);

// 每个 MTE AIV (32..63) 的整轮计划
struct MteCorePlan {
    uint32_t firstStage;
    uint32_t stageCount;
    uint32_t roundToken;
    uint32_t reserved;
    uint64_t pauseCycles;
};
static_assert(sizeof(MteCorePlan) == 4 * sizeof(uint32_t) + sizeof(uint64_t));

// 核间同步缓冲区（每 MTE 核独占一个 64B cache line，避免原子指令依赖）
struct SyncState {
    uint32_t mteCoreDone[kMteCores * kSyncLineWords];
};
static_assert(sizeof(SyncState) == kMteCores * 64);

// 64 个 AIV 的周期诊断记录
struct CoreTrace {
    uint64_t startCycle;
    uint64_t firstIssueCycle;
    uint64_t lastIssueCycle;
    uint64_t doneCycle;
};
static_assert(sizeof(CoreTrace) == 32);

} // namespace DispatchAblation
