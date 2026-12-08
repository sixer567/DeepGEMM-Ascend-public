/* Copyright (c) 2026 DeepGEMM-Ascend contributors.
 * 纯 CPU 单元测试：校验 M-block 切分、三种流量模式、24:8=3:1 配比、机内 FullMesh、
 * 字节守恒以及全 64 rank 路由配对一致性。
 */
#include "plan.h"
#include "payload.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include <set>
#include <tuple>

using namespace DispatchAblation;

namespace {

void CheckMBlocksAndConservation(uint32_t bs, uint32_t expectedBlocks)
{
    CaseConfig base;
    base.bs = bs;
    assert(base.TotalBlocks() == expectedBlocks);

    // 1. Ratio 100:0 与 0:100 的总字节必须严格一致
    CaseConfig fullUrma = base;
    fullUrma.mode = SplitMode::Ratio;
    fullUrma.urmaRatio = 100;
    const auto pUrma = MakeRankPlan(fullUrma, 0);

    CaseConfig fullMte = base;
    fullMte.mode = SplitMode::Ratio;
    fullMte.urmaRatio = 0;
    const auto pMte = MakeRankPlan(fullMte, 0);

    assert(pUrma.stats.MteBytes() == 0);
    assert(pMte.stats.UrmaBytes() == 0);
    assert(pUrma.stats.TotalBytes() == pMte.stats.TotalBytes());
    assert(pUrma.stats.TotalBytes() == uint64_t(pUrma.localIds.size()) * kTokenBytes);

    // 2. 跨机 URMA 6口(24 QP) : 2口(8 QP) 严格近似 3:1
    const uint64_t interUrmaPkts = pUrma.stats.urmaSixPackets + pUrma.stats.urmaTwoPackets;
    assert(interUrmaPkts > 0);
    const double sixShare = double(pUrma.stats.urmaSixPackets) / double(interUrmaPkts);
    assert(std::fabs(sixShare - 0.75) < 0.05);

    // 机内 URMA 全走 FullMesh
    assert(pUrma.stats.urmaFullmeshPackets > 0);
    for (size_t i = 0; i < kClosQps; ++i) {
        assert(!pUrma.urmaQueues[i].fullmesh);
        assert(pUrma.urmaQueues[i].core == i);
        for (const auto &p : pUrma.urmaQueues[i].packets) {
            assert(!p.fullmesh);
            assert(p.peer / kNode != 0); // rank 0 的跨机 peer 不在 node 0
        }
    }
    for (size_t i = 0; i < kFullmeshQps; ++i) {
        const auto &q = pUrma.urmaQueues[kClosQps + i];
        assert(q.fullmesh);
        assert(q.core == i && q.lane == 1);
        for (const auto &p : q.packets) {
            assert(p.fullmesh);
            assert(p.peer / kNode == 0 && p.peer != 0);
        }
    }

    // 3. Ratio 50:50
    CaseConfig half = base;
    half.mode = SplitMode::Ratio;
    half.urmaRatio = 50;
    const auto pHalf = MakeRankPlan(half, 0);
    assert(pHalf.stats.TotalBytes() == pUrma.stats.TotalBytes());
    const double urmaShare = double(pHalf.stats.UrmaBytes()) / double(pHalf.stats.TotalBytes());
    assert(std::fabs(urmaShare - 0.50) < 0.05);

    // 4. Align4096：每条 token 4096B URMA + 1184B MTE，总字节守恒且 offset 无重叠
    CaseConfig align = base;
    align.mode = SplitMode::Align4096;
    const auto pAlign = MakeRankPlan(align, 0);
    assert(pAlign.stats.TotalBytes() == pUrma.stats.TotalBytes());
    assert(pAlign.stats.UrmaBytes() == uint64_t(pAlign.localIds.size()) * 4096ULL);
    assert(pAlign.stats.MteBytes() == uint64_t(pAlign.localIds.size()) * 1184ULL);
    for (const auto &q : pAlign.urmaQueues) {
        for (const auto &p : q.packets) {
            assert(p.byteOffset == 0 && p.bytes == 4096U);
        }
    }
    for (const auto &vec : pAlign.mteCorePackets) {
        for (const auto &p : vec) {
            assert(p.byteOffset == 4096U && p.bytes == 1184U);
        }
    }

    // 5. HeadMte K=1, 2：前 K 块纯 MTE，其余块纯 URMA
    for (uint32_t k : {1U, 2U}) {
        CaseConfig head = base;
        head.mode = SplitMode::HeadMte;
        head.headMteBlocks = k;
        const auto pHead = MakeRankPlan(head, 0);
        assert(pHead.stats.TotalBytes() == pUrma.stats.TotalBytes());
        assert(pHead.stats.MteBytes() > 0 && pHead.stats.UrmaBytes() > 0);
        for (const auto &vec : pHead.mteCorePackets) {
            for (const auto &p : vec) {
                assert(p.stage < k);
            }
        }
        for (const auto &q : pHead.urmaQueues) {
            for (const auto &p : q.packets) {
                assert(p.stage >= k);
            }
        }
    }
}

void CheckAll64RanksRouteConsistency()
{
    CaseConfig cfg;
    cfg.bs = 64;
    cfg.mode = SplitMode::Align4096;
    std::vector<RankPlan> plans;
    plans.reserve(kRanks);
    uint64_t sumLocal = 0, sumRemote = 0;
    for (uint32_t r = 0; r < kRanks; ++r) {
        plans.push_back(MakeRankPlan(cfg, r));
        sumLocal += plans.back().localIds.size();
        sumRemote += plans.back().remoteIds.size();
    }
    assert(sumLocal == sumRemote);

    // 验证 rank 0 发出的每个 URMA/MTE 包在目标 peer 的 remoteIds 中 routeId 精确匹配
    const auto &p0 = plans[0];
    for (const auto &q : p0.urmaQueues) {
        for (const auto &pkt : q.packets) {
            assert(plans[0].localIds[pkt.localRow] == pkt.routeId);
            assert(plans[pkt.peer].remoteIds[pkt.remoteRow] == pkt.routeId);
        }
    }
    for (const auto &vec : p0.mteCorePackets) {
        for (const auto &pkt : vec) {
            assert(plans[0].localIds[pkt.localRow] == pkt.routeId);
            assert(plans[pkt.peer].remoteIds[pkt.remoteRow] == pkt.routeId);
        }
    }
}

void CheckWqeAndFullmeshSlots()
{
    constexpr uint32_t depth = 16384;
    assert(PackHeadWord(0, depth, 0) == 0x80000000U);
    assert(PackHeadWord(depth - 1, depth, 0x20) == 0x80203FFFU);
    assert(PackHeadWord(depth, depth, 0x2D) == 0x002D0000U);
    assert(PackHeadWord(2 * depth, depth, 0) == 0x80000000U);
    CaseConfig cfg;
    cfg.bs = 8;
    for (uint32_t rank = 0; rank < kRanks; ++rank) {
        const auto p = MakeRankPlan(cfg, rank);
        std::set<uint32_t> slots;
        for (const auto &q : p.urmaQueues) {
            if (!q.fullmesh) continue;
            assert(q.qp != rank % kNode && q.qp < kNode);
            assert(slots.insert(q.qp).second);
            for (const auto &packet : q.packets) {
                assert(q.qp == packet.peer % kNode);
            }
        }
        assert(slots.size() == kFullmeshQps);
    }
    cfg.bs = 72;
    const auto p = MakeRankPlan(cfg, 0);
    assert(std::set<uint32_t>(p.localIds.begin(), p.localIds.end()).size() == p.localIds.size());
}

void CheckFullPayloadAndReceiveRanges()
{
    using Key = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    for (uint32_t mode = 0; mode < 3; ++mode) {
        CaseConfig cfg;
        cfg.bs = 64;
        cfg.mode = SplitMode(mode);
        cfg.urmaRatio = 25;
        std::set<Key> sentUrma, receivedUrma, sentMte, receivedMte;
        for (uint32_t rank = 0; rank < kRanks; ++rank) {
            const auto p = MakeRankPlan(cfg, rank);
            for (const auto &q : p.urmaQueues) {
                for (const auto &t : q.packets) sentUrma.emplace(t.peer, t.remoteRow, t.byteOffset, t.bytes, t.routeId);
            }
            for (const auto &packets : p.mteCorePackets) {
                for (const auto &t : packets) sentMte.emplace(t.peer, t.remoteRow, t.byteOffset, t.bytes, t.routeId);
            }
            for (const auto &r : p.urmaWriteRanges) receivedUrma.emplace(rank, r.row, r.byteOffset, r.bytes, r.routeId);
            for (const auto &r : p.mteWriteRanges) receivedMte.emplace(rank, r.row, r.byteOffset, r.bytes, r.routeId);
            if (rank != 0) continue;
            for (bool read : {false, true}) {
                for (bool urma : {false, true}) {
                    const auto &ids = read ? p.localIds : p.remoteIds;
                    const uint32_t slot = read ? 14U : 0U;
                    constexpr uint32_t words = kTokenBytes / sizeof(uint64_t);
                    std::vector<uint64_t> got(ids.size() * words);
                    for (size_t row = 0; row < ids.size(); ++row) {
                        for (uint32_t w = 0; w < words; ++w) got[row * words + w] = PatternWord(ids[row], slot, w);
                    }
                    assert(VerifyPayload(got, p, read, urma, slot, kTokenBytes) > 0);
                    // 首、中、尾三个探测位置之外的损坏也必须被完整校验发现。
                    uint32_t row = 0, offset = 0;
                    if (!read) {
                        const auto &r = (urma ? p.urmaWriteRanges : p.mteWriteRanges).front();
                        row = r.row; offset = r.byteOffset;
                    } else if (urma) {
                        for (const auto &q : p.urmaQueues) {
                            if (q.packets.empty()) continue;
                            row = q.packets.front().localRow; offset = q.packets.front().byteOffset;
                            break;
                        }
                    } else {
                        for (const auto &packets : p.mteCorePackets) {
                            if (packets.empty()) continue;
                            row = packets.front().localRow; offset = packets.front().byteOffset;
                            break;
                        }
                    }
                    got[row * words + offset / sizeof(uint64_t) + 1] ^= 1;
                    bool rejected = false;
                    try { VerifyPayload(got, p, read, urma, slot, kTokenBytes); }
                    catch (const std::runtime_error &) { rejected = true; }
                    assert(rejected);
                }
            }
        }
        assert(sentUrma == receivedUrma && sentMte == receivedMte);
    }
    CaseConfig cfg;
    cfg.bs = 64;
    const auto p = MakeRankPlan(cfg, 0);
    std::vector<uint64_t> missing(p.remoteIds.size() * (kTokenBytes / sizeof(uint64_t)), 0xA5A5A5A5A5A5A5A5ULL);
    missing[0] = PatternWord(p.remoteIds[0], 0, 0);
    bool rejected = false;
    try { VerifyPayload(missing, p, false, true, 0, kTokenBytes); }
    catch (const std::runtime_error &) { rejected = true; }
    assert(rejected); // 仅写入一个正确 word 不能通过。
}

} // namespace

int main()
{
    CheckMBlocksAndConservation(8, 6);
    CheckMBlocksAndConservation(16, 6);
    CheckMBlocksAndConservation(32, 6);
    CheckMBlocksAndConservation(64, 6);
    CheckMBlocksAndConservation(128, 6);
    CheckMBlocksAndConservation(256, 6);
    CheckMBlocksAndConservation(512, 12);
    CheckMBlocksAndConservation(1024, 24);
    CheckAll64RanksRouteConsistency();
    CheckWqeAndFullmeshSlots();
    CheckFullPayloadAndReceiveRanges();
    std::cout << "ALL DISPATCH ABLATION CPU PLAN TESTS PASSED" << std::endl;
    return 0;
}
