/* Copyright (c) 2026 DeepGEMM-Ascend contributors.
 * 消融实验 Host 侧流量切分与 M-block 路由规划器（纯 CPU，无 NPU 依赖）。
 */
#pragma once
#include "abi.h"
#include <cstdint>
#include <string>
#include <vector>

namespace DispatchAblation {

enum class SplitMode : uint32_t {
    Ratio = 0,     // 按流量比例将 token 分配给 URMA 和 MTE
    Align4096 = 1, // 每条 token 前 4096B 走 URMA，余数 1184B (1024B FP8 + 160B Scale) 走 MTE
    HeadMte = 2    // 前 headMteBlocks 个 M-block 走 MTE，其余 M-block 走 URMA
};

struct CaseConfig {
    uint32_t bs = 256;                        // 8..1024
    SplitMode mode = SplitMode::Ratio;        // 切分模式
    uint32_t urmaRatio = 100;                 // Ratio 模式下的 URMA 百分比 [0..100]
    uint32_t headMteBlocks = 1;               // HeadMte 模式下前 K 块走 MTE (1 或 2)
    uint32_t pauseUs = 0;                     // M-block 之间的停顿时间 (us)
    uint32_t tokenBytes = kTokenBytes;        // 默认 5280B (5120 FP8 + 160 Scale)
    uint32_t alignBytes = kAlignBytes;        // Align4096 模式下 URMA 部分字节数 (4096B)
    bool read = true;                         // true: Dispatch READ (Pull), false: WRITE (Push)
    bool headMteSync = true;                  // HeadMte 模式下 URMA 是否等待前 K 块 MTE 完成

    uint32_t BlocksPerExpert() const
    {
        return (bs + kRowsPerBlock - 1U) / kRowsPerBlock;
    }

    uint32_t TotalBlocks() const
    {
        return kExpertsPerRank * BlocksPerExpert();
    }

    uint32_t TailBytes() const
    {
        return tokenBytes > alignBytes ? tokenBytes - alignBytes : 0U;
    }
};

struct UrmaPacket {
    uint32_t peer = 0;
    uint32_t stage = 0;      // M-block 编号 [0..TotalBlocks-1]
    uint32_t localRow = 0;   // 本 rank 本地行号
    uint32_t remoteRow = 0;  // 远端 peer 行号
    uint32_t byteOffset = 0; // 行内字节偏移（0）
    uint32_t bytes = 0;      // 有效传输字节（5280 或 4096）
    uint32_t routeId = 0;    // 全局唯一路由 ID（用于 payload 校验）
    bool fullmesh = false;
};

struct UrmaQpPlan {
    uint32_t qp = 0;       // CLOS: 0..31；FullMesh: peer % 8（跳过本卡）
    uint32_t core = 0;     // 归属 URMA AIV [0..31]
    uint32_t lane = 0;     // 0: CLOS, 1: FullMesh
    bool fullmesh = false;
    std::vector<UrmaPacket> packets;
};

struct MtePacket {
    uint32_t peer = 0;
    uint32_t stage = 0;
    uint32_t localRow = 0;
    uint32_t remoteRow = 0;
    uint32_t byteOffset = 0; // 0 (整行) 或 4096 (Align4096 尾数)
    uint32_t bytes = 0;      // 5280 或 1184
    uint32_t routeId = 0;
    bool intraNode = false;
};

struct PlanStats {
    uint64_t urmaSixBytes = 0;
    uint64_t urmaTwoBytes = 0;
    uint64_t urmaFullmeshBytes = 0;
    uint64_t mteInterBytes = 0;
    uint64_t mteIntraBytes = 0;
    uint64_t urmaSixPackets = 0;
    uint64_t urmaTwoPackets = 0;
    uint64_t urmaFullmeshPackets = 0;
    uint64_t mteInterPackets = 0;
    uint64_t mteIntraPackets = 0;

    uint64_t UrmaBytes() const { return urmaSixBytes + urmaTwoBytes + urmaFullmeshBytes; }
    uint64_t MteBytes() const { return mteInterBytes + mteIntraBytes; }
    uint64_t TotalBytes() const { return UrmaBytes() + MteBytes(); }
};

// WRITE 接收端必须到达的范围，由发送端相同的流量切分规则生成。
struct PayloadRange {
    uint32_t row;
    uint32_t byteOffset;
    uint32_t bytes;
    uint32_t routeId;
};

struct RankPlan {
    std::vector<UrmaQpPlan> urmaQueues;
    std::vector<std::vector<MtePacket>> mteCorePackets; // size = kMteCores (32)
    std::vector<uint32_t> localIds;   // 本 rank 本地行对应的 routeId
    std::vector<uint32_t> remoteIds;  // 本 rank 远端槽位对应的 routeId
    std::vector<PayloadRange> urmaWriteRanges;
    std::vector<PayloadRange> mteWriteRanges;
    uint32_t maxLocalRows = 0;
    uint32_t maxRemoteRows = 0;
    uint32_t minRemoteRows = 0;
    PlanStats stats;
};

std::string SplitModeName(SplitMode mode);
SplitMode ParseSplitMode(const std::string &name);

// 为指定 rank 生成确定性、所有 rank 互相一致的 Dispatch Plan
RankPlan MakeRankPlan(const CaseConfig &cfg, uint32_t rank);

} // namespace DispatchAblation
