/* Copyright (c) 2026 DeepGEMM-Ascend contributors.
 * 构造 EP64 均匀路由的 M-block 切分计划，严格保证：
 * 1) 先按专家分块：专家 token <= 256 整块发送，> 256 按 256 切块；
 * 2) 跨机 URMA 6口(24 QP) : 2口(8 QP) = 3 : 1，机内 URMA 走 7 条 FullMesh Jetty；
 * 3) MTE 覆盖机内+跨机 Peer-Memory，均分到 32 个 MTE AIV；
 * 4) 所有 rank 使用相同的全局路由表，localRow / remoteRow 精确配对便于端到端校验。
 */
#include "plan.h"
#include <algorithm>
#include <array>
#include <numeric>
#include <stdexcept>

namespace DispatchAblation {
namespace {

struct RouteEntry {
    uint32_t initiator = 0; // 发起读/写的 rank（对于 Dispatch Pull 即专家所在 rank）
    uint32_t peer = 0;      // 通信对端 rank
    uint32_t stage = 0;     // M-block 编号 [0..TotalBlocks-1]
    uint32_t routeId = 0;   // 全局唯一路由 ID
    uint32_t localRow = 0;  // initiator 的本地行索引
    uint32_t remoteRow = 0; // peer 的远端槽位索引
    bool intraNode = false;
    uint32_t urmaBytes = 0;
};

bool SelectUrmaByRatio(uint32_t seq, uint32_t ratio)
{
    if (ratio == 0) {
        return false;
    }
    if (ratio >= 100) {
        return true;
    }
    // 确定性 Bresenham 误差扩散，保证任意小 BS 下比例最接近目标值
    return ((seq * ratio) % 100U) < ratio;
}

} // namespace

std::string SplitModeName(SplitMode mode)
{
    switch (mode) {
        case SplitMode::Ratio: return "ratio";
        case SplitMode::Align4096: return "align4096";
        case SplitMode::HeadMte: return "head_mte";
    }
    throw std::invalid_argument("未知的 SplitMode");
}

SplitMode ParseSplitMode(const std::string &name)
{
    if (name == "ratio") {
        return SplitMode::Ratio;
    }
    if (name == "align4096") {
        return SplitMode::Align4096;
    }
    if (name == "head_mte") {
        return SplitMode::HeadMte;
    }
    throw std::invalid_argument("不支持的切分模式: " + name + "（可选 ratio / align4096 / head_mte）");
}

RankPlan MakeRankPlan(const CaseConfig &cfg, uint32_t rank)
{
    if (rank >= kRanks) {
        throw std::invalid_argument("rank 超出 64P 范围");
    }
    if (cfg.bs == 0 || cfg.bs > 1024) {
        throw std::invalid_argument("bs 必须在 [1, 1024]");
    }
    if (cfg.tokenBytes == 0 || (cfg.tokenBytes % 32U) != 0) {
        throw std::invalid_argument("tokenBytes 必须为 32B 正整数倍");
    }
    if (cfg.mode == SplitMode::Ratio && cfg.urmaRatio > 100) {
        throw std::invalid_argument("urmaRatio 必须在 [0, 100]");
    }
    if (cfg.mode == SplitMode::Align4096 &&
        (cfg.alignBytes == 0 || cfg.alignBytes >= cfg.tokenBytes || (cfg.alignBytes % 32U) != 0)) {
        throw std::invalid_argument("alignBytes 必须满足 0 < alignBytes < tokenBytes 且 32B 对齐");
    }

    // 1. 生成全 64 卡一致的均匀路由表：每卡 6 个专家，每专家 bs 条 token
    constexpr uint32_t kTotalExperts = kRanks * kExpertsPerRank;
    std::array<std::vector<uint32_t>, kTotalExperts> expertRoutes;
    for (auto &vec : expertRoutes) {
        vec.reserve(cfg.bs);
    }
    const uint64_t totalRoutes = uint64_t(kRanks) * cfg.bs * kExpertsPerRank;
    for (uint64_t route = 0; route < totalRoutes; ++route) {
        const uint32_t expert = uint32_t((route % kRanks) * kExpertsPerRank + (route / kRanks) % kExpertsPerRank);
        expertRoutes[expert].push_back(uint32_t(route));
    }

    // 2. 按专家切 M-block：<=256 整专家 1 块，>256 按 256 切块
    const uint32_t blocksPerExpert = cfg.BlocksPerExpert();
    uint32_t stride = (cfg.bs / kRanks + 1U) | 1U;
    while (std::gcd(stride, cfg.bs) != 1U) {
        stride += 2U; // 保证非 2 的幂 BS 也逐行覆盖、不重复。
    }
    std::array<uint32_t, kRanks> localCounts{};
    std::array<uint32_t, kRanks> remoteCounts{};
    std::array<uint32_t, kRanks> interSeq{}, intraSeq{};
    std::vector<RouteEntry> myEntries;
    RankPlan result;
    result.mteCorePackets.resize(kMteCores);

    for (uint32_t expert = 0; expert < kTotalExperts; ++expert) {
        const uint32_t ownerRank = expert / kExpertsPerRank;
        const uint32_t localExpert = expert % kExpertsPerRank;
        for (uint32_t m = 0; m < cfg.bs; ++m) {
            const uint32_t blockInExpert = m / kRowsPerBlock;
            const uint32_t stage = localExpert * blocksPerExpert + blockInExpert;
            const uint32_t routeId = expertRoutes[expert][(m * stride) % cfg.bs];
            const uint32_t originRank = routeId / (cfg.bs * kExpertsPerRank);
            if (ownerRank == originRank) {
                continue; // 跳过本卡自环
            }
            const uint32_t localRow = localCounts[ownerRank]++;
            const uint32_t remoteRow = remoteCounts[originRank]++;
            const bool intraNode = (ownerRank / kNode) == (originRank / kNode);
            const uint32_t seq = intraNode ? intraSeq[ownerRank]++ : interSeq[ownerRank]++;
            uint32_t urmaBytes = 0;
            switch (cfg.mode) {
                case SplitMode::Ratio:
                    urmaBytes = SelectUrmaByRatio(seq, cfg.urmaRatio) ? cfg.tokenBytes : 0U;
                    break;
                case SplitMode::Align4096:
                    urmaBytes = cfg.alignBytes;
                    break;
                case SplitMode::HeadMte:
                    urmaBytes = stage >= cfg.headMteBlocks ? cfg.tokenBytes : 0U;
                    break;
            }
            if (ownerRank == rank) {
                result.localIds.push_back(routeId);
                myEntries.push_back(RouteEntry{
                    ownerRank, originRank, stage, routeId, localRow, remoteRow,
                    intraNode, urmaBytes
                });
            }
            if (originRank == rank) {
                result.remoteIds.push_back(routeId);
                if (urmaBytes != 0) {
                    result.urmaWriteRanges.push_back({remoteRow, 0, urmaBytes, routeId});
                }
                if (urmaBytes != cfg.tokenBytes) {
                    result.mteWriteRanges.push_back({remoteRow, urmaBytes, cfg.tokenBytes - urmaBytes, routeId});
                }
            }
        }
    }

    result.maxLocalRows = *std::max_element(localCounts.begin(), localCounts.end());
    result.maxRemoteRows = *std::max_element(remoteCounts.begin(), remoteCounts.end());
    result.minRemoteRows = *std::min_element(remoteCounts.begin(), remoteCounts.end());

    // 3. 初始化 24(六口) + 8(两口) + 7(机内 FullMesh) = 39 条 URMA 队列（分核方案 A：32 个 URMA AIV）
    result.urmaQueues.resize(kClosQps + kFullmeshQps);
    for (uint32_t qp = 0; qp < kClosQps; ++qp) {
        auto &q = result.urmaQueues[qp];
        q.qp = qp;
        q.core = qp; // cores 0..23 持有六口 QP 0..23，cores 24..31 持有两口 QP 24..31
        q.lane = 0;
        q.fullmesh = false;
    }
    for (uint32_t fm = 0; fm < kFullmeshQps; ++fm) {
        auto &q = result.urmaQueues[kClosQps + fm];
        q.qp = ((rank % kNode) + fm + 1U) % kNode;
        q.core = fm; // cores 0..6 额外持有 1 条机内 FullMesh QP
        q.lane = 1;
        q.fullmesh = true;
    }

    // 4. 按阶段与切分模式分配到 URMA / MTE
    uint32_t closSlotCounter = rank; // 每 4 包严格按 3:1 交错分配到 24 六口与 8 两口 QP
    uint32_t sixRrCounter = rank % kSixPortQps;
    uint32_t twoRrCounter = rank % kTwoPortQps;
    uint32_t mteInterRr = rank % kMteCores;
    uint32_t mteIntraRr = (rank + 16U) % kMteCores;

    auto pushUrma = [&](const RouteEntry &e, uint32_t byteOffset, uint32_t bytes) {
        if (e.intraNode) {
            const uint32_t fmIdx = ((e.peer % kNode) + kNode - (rank % kNode)) % kNode - 1U;
            auto &q = result.urmaQueues[kClosQps + fmIdx];
            q.packets.push_back(UrmaPacket{
                e.peer, e.stage, e.localRow, e.remoteRow, byteOffset, bytes, e.routeId, true
            });
            result.stats.urmaFullmeshBytes += bytes;
            result.stats.urmaFullmeshPackets += 1;
        } else {
            // 每 4 个跨机包：3 个轮转到 24 条六口 QP (0..23)，1 个轮转到 8 条两口 QP (24..31) => 小 BS 也严格 3:1
            const bool useSix = ((closSlotCounter++) % 4U) < 3U;
            const uint32_t qp = useSix
                ? (sixRrCounter++ % kSixPortQps)
                : (kSixPortQps + (twoRrCounter++ % kTwoPortQps));
            auto &q = result.urmaQueues[qp];
            q.packets.push_back(UrmaPacket{
                e.peer, e.stage, e.localRow, e.remoteRow, byteOffset, bytes, e.routeId, false
            });
            if (useSix) {
                result.stats.urmaSixBytes += bytes;
                result.stats.urmaSixPackets += 1;
            } else {
                result.stats.urmaTwoBytes += bytes;
                result.stats.urmaTwoPackets += 1;
            }
        }
    };

    auto pushMte = [&](const RouteEntry &e, uint32_t byteOffset, uint32_t bytes) {
        const uint32_t mteCore = e.intraNode ? (mteIntraRr++ % kMteCores) : (mteInterRr++ % kMteCores);
        result.mteCorePackets[mteCore].push_back(MtePacket{
            e.peer, e.stage, e.localRow, e.remoteRow, byteOffset, bytes, e.routeId, e.intraNode
        });
        if (e.intraNode) {
            result.stats.mteIntraBytes += bytes;
            result.stats.mteIntraPackets += 1;
        } else {
            result.stats.mteInterBytes += bytes;
            result.stats.mteInterPackets += 1;
        }
    };

    for (const auto &e : myEntries) {
        if (e.urmaBytes != 0) {
            pushUrma(e, 0, e.urmaBytes);
        }
        if (e.urmaBytes != cfg.tokenBytes) {
            pushMte(e, e.urmaBytes, cfg.tokenBytes - e.urmaBytes);
        }
    }

    // 按 stage 稳定排序，保证每个核严格按 M-block 顺序推进
    for (auto &q : result.urmaQueues) {
        std::stable_sort(q.packets.begin(), q.packets.end(),
            [](const UrmaPacket &a, const UrmaPacket &b) {
                if (a.stage != b.stage) return a.stage < b.stage;
                return a.peer < b.peer;
            });
    }
    for (auto &vec : result.mteCorePackets) {
        std::stable_sort(vec.begin(), vec.end(),
            [](const MtePacket &a, const MtePacket &b) {
                if (a.stage != b.stage) return a.stage < b.stage;
                return a.peer < b.peer;
            });
    }

    return result;
}

} // namespace DispatchAblation
