/* Copyright (c) 2026 DeepGEMM-Ascend contributors.
 * Dispatch URMA + MTE 最小消融实验单进程多用例 Host Runner。
 * 一次建链（TileXR URMA 24+8+7 + TileXR Peer-Memory MTE + ClockAlign），
 * 连续执行整套消融矩阵：每用例热身 10 次 + 正式计时 10 次 + 计时外校验。
 */
#include "round.h"
#include "payload.h"
#include "tools/socket/tilexr_sock_exchange.h"
#include <tilexr/diagnostics/timestamp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace DispatchAblation {
namespace {

constexpr uint32_t kWarmup = 10;
constexpr uint32_t kSamples = 10;
constexpr uint32_t kRounds = kWarmup + kSamples;
constexpr uint32_t kVerifyEvery = 5;
constexpr uint32_t kDefaultClockLeadMs = 30;
constexpr uint32_t kDefaultMteMemMiB = 1024;

struct CaseSpec {
    std::string key;
    CaseConfig cfg;
};

struct Options {
    uint32_t rank = 0;
    uint32_t world = kRanks;
    uint32_t device = 0;
    uint32_t sqDepth = 0;
    uint32_t mteMemMiB = kDefaultMteMemMiB;
    std::string elf;
    std::vector<CaseSpec> cases;
};

uint32_t ResolveClockLeadMs()
{
    const char *raw = std::getenv("TILEXR_CLOCK_LEAD_MS");
    if (!raw || !*raw) {
        return kDefaultClockLeadMs;
    }
    const unsigned long v = std::stoul(raw);
    Require(v >= 5 && v <= 1000, "TILEXR_CLOCK_LEAD_MS 必须在 [5, 1000]");
    return uint32_t(v);
}

void Barrier(TileXR::TileXRSockExchange &exchange, uint32_t world)
{
    const uint8_t ready = 1;
    std::vector<uint8_t> all(world);
    Check(exchange.AllGather(&ready, 1, all.data(), kTimeoutMs), "同步 rank");
}

template <class T>
void PrintArray(const T &items)
{
    const char *sep = "";
    std::cout << '[';
    for (const auto &item : items) {
        std::cout << sep << item;
        sep = ",";
    }
    std::cout << ']';
}

class StartClock {
public:
    StartClock(uint32_t rank, uint32_t world, aclrtStream stream,
        TileXR::TileXRSockExchange &exchange, uint32_t leadMs)
        : rank_(rank), leadMs_(leadMs), stream_(stream), exchange_(exchange),
          targets_(world), states_(world), timestamp_(sizeof(TileXRTimestampRecord))
    {
        const char *transport = std::getenv("TILEXR_CLOCK_TRANSPORT");
        const bool rdma = transport && std::strcmp(transport, "rdma") == 0;
        Check(rdma ? TileXRCommInitRankWithDomain(kClockDomain, world, rank, &comm_)
                   : TileXRCommInitRankMemoryDomain(kClockDomain, world, rank, &comm_),
            "创建时钟 communicator");
        TileXRStragglerConfig config{};
        Check(TileXRStragglerConfigDefault(&config), "读取时钟配置");
        Check(setenv("TILEXR_CLOCK_DRIFT_WINDOW_US", "100000", 0), "设置时钟训练窗口");
        Check(TileXRStragglerCreate(comm_, &config, &detector_), "创建时钟模型");
        Train();
    }

    void Enqueue(uint64_t marker)
    {
        int64_t target = 0;
        if (rank_ == 0) {
            auto *deviceRecord = static_cast<TileXRTimestampRecord *>(timestamp_.ptr);
            Check(TileXRRecordTimestamp(stream_, marker, deviceRecord), "采样 rank 0 设备时钟");
            Check(aclrtSynchronizeStreamWithTimeout(stream_, kTimeoutMs), "等待时钟采样");
            const auto rec = ReadDevice<TileXRTimestampRecord>(reinterpret_cast<uint64_t>(deviceRecord));
            Require(rec.recordId == marker && rec.localCycle != 0, "无效的 rank 0 时钟采样");
            int64_t refCycle = 0;
            Check(TileXRClockCorrectCycle(&model_, rec.localCycle, &refCycle), "换算公共时钟");
            target = refCycle + model_.cyclesPerSecond * leadMs_ / 1000;
        }
        Check(exchange_.AllGather(&target, 1, targets_.data(), kTimeoutMs), "分发公共开跑时刻");
        Check(TileXRClockSleepAt(detector_, targets_.front(), stream_), "排入 TileXRClockSleepAt");
    }

    uint64_t PauseCycles(uint32_t pauseUs) const
    {
        return pauseUs == 0 ? 0ULL : (model_.cyclesPerSecond * uint64_t(pauseUs) + 500000ULL) / 1000000ULL;
    }

    void Close()
    {
        Check(TileXRStragglerDestroy(detector_), "销毁时钟模型");
        Check(TileXRCommDestroy(comm_), "销毁时钟 communicator");
    }

private:
    void Train()
    {
        const auto started = std::chrono::steady_clock::now();
        for (;;) {
            TileXRClockSyncResult result{};
            Check(TileXRClockSynchronize(detector_, stream_, &result), "校准设备时钟");
            Check(TileXRClockGetDriftModel(detector_, rank_, &model_), "读取时钟模型");
            Check(exchange_.AllGather(&model_.state, 1, states_.data(), kTimeoutMs), "交换时钟训练状态");
            if (std::all_of(states_.begin(), states_.end(),
                    [](uint32_t s) { return s == TILEXR_CLOCK_DRIFT_READY; })) {
                return;
            }
            Require(std::all_of(states_.begin(), states_.end(), [](uint32_t s) {
                return s == TILEXR_CLOCK_DRIFT_COLLECTING || s == TILEXR_CLOCK_DRIFT_READY;
            }), "设备时钟模型未达到 READY");
            Require(std::chrono::steady_clock::now() - started <
                std::chrono::microseconds(model_.requestedWindowUs) + std::chrono::seconds(5),
                "设备时钟训练超时");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    uint32_t rank_;
    uint32_t leadMs_;
    aclrtStream stream_;
    TileXR::TileXRSockExchange &exchange_;
    std::vector<int64_t> targets_;
    std::vector<uint32_t> states_;
    Buffer timestamp_;
    TileXRCommPtr comm_ = nullptr;
    TileXRStraggler detector_ = nullptr;
    TileXRClockDriftModel model_{};
};

void FillPlaneBuffers(uint64_t urmaBase, uint64_t mteBase, bool read, uint32_t tokenBytes, const RankPlan &plan,
    uint64_t localStride, uint64_t remoteStride, uint32_t remoteSlots, uint64_t totalBytes)
{
    const uint64_t bases[] = {urmaBase, mteBase};
    for (uint64_t base : bases) {
        Check(aclrtMemset(reinterpret_cast<void *>(base), totalBytes, 0xA5, totalBytes), "清零/填充通信缓冲区");
    }
    const auto &ids = read ? plan.remoteIds : plan.localIds;
    const uint32_t rowWords = tokenBytes / sizeof(uint64_t);
    std::vector<uint64_t> hostBuf(ids.size() * rowWords);
    const uint32_t numSlots = read ? remoteSlots : 1U;
    for (uint32_t slot = 0; slot < numSlots; ++slot) {
        for (size_t row = 0; row < ids.size(); ++row) {
            for (uint32_t w = 0; w < rowWords; ++w) {
                hostBuf[row * rowWords + w] = PatternWord(ids[row], slot, w);
            }
        }
        for (uint64_t base : bases) {
            const uint64_t dst = read ? (base + localStride + uint64_t(slot) * remoteStride) : base;
            if (!hostBuf.empty()) {
                Check(aclrtMemcpy(reinterpret_cast<void *>(dst), hostBuf.size() * sizeof(uint64_t),
                    hostBuf.data(), hostBuf.size() * sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE), "上传校验数据");
            }
        }
    }
}

void VerifyPlane(uint64_t baseAddr, bool read, uint32_t tokenBytes, const RankPlan &plan,
    uint64_t localStride, uint32_t slot, bool isUrma)
{
    if ((read && (isUrma ? plan.stats.UrmaBytes() : plan.stats.MteBytes()) == 0) ||
        (!read && (isUrma ? plan.urmaWriteRanges : plan.mteWriteRanges).empty())) {
        return;
    }
    const size_t rows = read ? plan.localIds.size() : plan.remoteIds.size();
    if (rows == 0) {
        return;
    }
    std::vector<uint64_t> got(rows * (tokenBytes / sizeof(uint64_t)));
    Download(got.data(), got.size() * sizeof(uint64_t), read ? baseAddr : baseAddr + localStride);
    VerifyPayload(got, plan, read, isUrma, read ? slot : 0U, tokenBytes);
}

void ClearDestination(uint64_t baseAddr, bool read, uint64_t localStride, uint64_t remoteStride)
{
    const uint64_t dst = read ? baseAddr : baseAddr + localStride;
    const uint64_t bytes = read ? localStride : remoteStride;
    Check(aclrtMemset(reinterpret_cast<void *>(dst), bytes, 0xA5, bytes), "清空待校验轮次的目标区");
}

uint32_t QpKey(const UrmaQpPlan &q)
{
    return (q.fullmesh ? (1U << 16) : 0U) | q.qp;
}

CaseSpec ParseCaseSpec(const std::string &raw)
{
    CaseSpec spec;
    spec.key = raw;
    std::stringstream ss(raw);
    std::string token;
    while (std::getline(ss, token, ',')) {
        const auto eq = token.find('=');
        Require(eq != std::string::npos, "无效的 case 参数: " + token);
        const std::string k = token.substr(0, eq);
        const std::string v = token.substr(eq + 1);
        if (k == "bs") spec.cfg.bs = uint32_t(std::stoul(v));
        else if (k == "mode") spec.cfg.mode = ParseSplitMode(v);
        else if (k == "ratio") spec.cfg.urmaRatio = uint32_t(std::stoul(v));
        else if (k == "head") spec.cfg.headMteBlocks = uint32_t(std::stoul(v));
        else if (k == "pause") spec.cfg.pauseUs = uint32_t(std::stoul(v));
        else if (k == "dir") {
            if (v == "read") spec.cfg.read = true;
            else if (v == "write") spec.cfg.read = false;
            else Require(false, "dir 仅支持 read/write: " + v);
        } else if (k == "sync") spec.cfg.headMteSync = (std::stoul(v) != 0);
        else Require(false, "未知的 case 字段: " + k);
    }
    return spec;
}

Options ParseArgs(int argc, char **argv)
{
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            Require(i + 1 < argc, "缺少参数值: " + arg);
            return argv[++i];
        };
        if (arg == "--rank") o.rank = uint32_t(std::stoul(next()));
        else if (arg == "--world") o.world = uint32_t(std::stoul(next()));
        else if (arg == "--device") o.device = uint32_t(std::stoul(next()));
        else if (arg == "--sq-depth") o.sqDepth = uint32_t(std::stoul(next()));
        else if (arg == "--mte-mem-mib") o.mteMemMiB = uint32_t(std::stoul(next()));
        else if (arg == "--elf") o.elf = next();
        else if (arg == "--case") o.cases.push_back(ParseCaseSpec(next()));
        else Require(false, "未知参数: " + arg);
    }
    Require(!o.elf.empty(), "必须提供 --elf");
    Require(!o.cases.empty(), "至少提供一个 --case");
    Require(o.world == kRanks, "当前 24+8+7 消融仅支持 64P (--world 64)");
    return o;
}

struct LedgerRow {
    uint64_t urmaSixBytes = 0;
    uint64_t urmaTwoBytes = 0;
    uint64_t urmaFullmeshBytes = 0;
    uint64_t mteInterBytes = 0;
    uint64_t mteIntraBytes = 0;
    uint32_t readSlots = 1;
    uint32_t totalBlocks = 0;
};

void PrintLedger(TileXR::TileXRSockExchange &exchange, uint32_t rank, uint32_t world,
    const RankPlan &plan, const CaseConfig &cfg, uint32_t remoteSlots)
{
    LedgerRow local{
        plan.stats.urmaSixBytes,
        plan.stats.urmaTwoBytes,
        plan.stats.urmaFullmeshBytes,
        plan.stats.mteInterBytes,
        plan.stats.mteIntraBytes,
        remoteSlots,
        cfg.TotalBlocks()
    };
    std::vector<LedgerRow> all(world);
    Check(exchange.AllGather(&local, 1, all.data(), kTimeoutMs), "汇总各 rank 账本");
    if (rank != 0) {
        return;
    }
    uint64_t six = 0, two = 0, fm = 0, mteInter = 0, mteIntra = 0;
    for (const auto &r : all) {
        six += r.urmaSixBytes;
        two += r.urmaTwoBytes;
        fm += r.urmaFullmeshBytes;
        mteInter += r.mteInterBytes;
        mteIntra += r.mteIntraBytes;
    }
    std::cout << "ABLATION_LEDGER "
              << "{\"urma_six_bytes\":" << six
              << ",\"urma_two_bytes\":" << two
              << ",\"urma_fullmesh_bytes\":" << fm
              << ",\"mte_inter_bytes\":" << mteInter
              << ",\"mte_intra_bytes\":" << mteIntra
              << ",\"total_bytes\":" << (six + two + fm + mteInter + mteIntra)
              << ",\"read_slots\":" << remoteSlots
              << ",\"total_blocks\":" << cfg.TotalBlocks()
              << "}" << std::endl;
}

void RunAll(const Options &o)
{
    Check(aclInit(nullptr), "aclInit");
    Check(aclrtSetDevice(o.device), "aclrtSetDevice");

    struct PreparedCase {
        CaseSpec spec;
        RankPlan plan;
        uint64_t localStride = 0;
        uint64_t remoteStride = 0;
        uint32_t remoteSlots = 1;
        uint64_t totalBytes = 0;
    };

    const uint64_t mteMemBytes = uint64_t(o.mteMemMiB) * 1024ULL * 1024ULL;
    std::vector<PreparedCase> prepared;
    prepared.reserve(o.cases.size());

    uint64_t maxUrmaArenaBytes = 64;
    std::unordered_map<uint32_t, size_t> unionIndex;
    std::vector<UrmaQpPlan> unionQueues;

    for (const auto &spec : o.cases) {
        PreparedCase item{spec, MakeRankPlan(spec.cfg, o.rank)};
        item.localStride = uint64_t(std::max(item.plan.maxLocalRows, 1U)) * spec.cfg.tokenBytes;
        item.remoteStride = uint64_t(std::max(item.plan.maxRemoteRows, 1U)) * spec.cfg.tokenBytes;
        // 每轮 READ 使用不同的源槽，20 轮内不回绕；小 BS 由计时外 cache scrub 避免初始缓存残留。
        const uint32_t slots = spec.cfg.read ? kRounds : 1U;
        item.remoteSlots = slots;
        item.totalBytes = item.localStride + uint64_t(slots) * item.remoteStride;
        Require(item.totalBytes <= mteMemBytes,
            "用例缓冲区超出 --mte-mem-mib 上限，请调大 --mte-mem-mib");
        maxUrmaArenaBytes = std::max(maxUrmaArenaBytes, item.totalBytes);

        for (const auto &q : item.plan.urmaQueues) {
            if (q.packets.empty()) {
                continue;
            }
            const uint32_t key = QpKey(q);
            auto [it, inserted] = unionIndex.emplace(key, unionQueues.size());
            if (inserted) {
                unionQueues.push_back(UrmaQpPlan{q.qp, q.core, q.lane, q.fullmesh, {}});
            }
            auto &dst = unionQueues[it->second].packets;
            dst.insert(dst.end(), q.packets.begin(), q.packets.end());
        }
        prepared.push_back(std::move(item));
    }

    // 1. 初始化 URMA 通信域（24 六口 + 8 两口 + 7 FullMesh）并注册 MR
    const Buffer urmaArena(maxUrmaArenaBytes, nullptr, ACL_MEM_MALLOC_HUGE_FIRST);
    const uint64_t urmaArenaBase = reinterpret_cast<uint64_t>(urmaArena.ptr);
    TileXRCommPtr urmaComm = nullptr;
    Check(TileXRCommInitRankWithSharedQpDomain(kUrmaCommDomain, o.world, o.rank, &urmaComm),
        "创建 URMA Shared-QP communicator");
    TileXRUDMAMemHandle mr{};
    Check(TileXRUDMARegister(urmaComm, reinterpret_cast<GM_ADDR>(urmaArenaBase), maxUrmaArenaBytes, &mr),
        "注册 URMA MR");
    {
        uint32_t six = 0, two = 0;
        Check(TileXRUDMAGetSharedQpPortCounts(urmaComm, &six, &two), "查询 Shared QP 端口分组");
        Require(six == kSixPortQps && two == kTwoPortQps,
            "Shared QP 端口分组必须为 24+8，当前为 " + std::to_string(six) + "+" + std::to_string(two));
    }

    std::unordered_map<uint32_t, HardwareQueue> qpPool;
    if (!unionQueues.empty()) {
        auto loaded = LoadUrmaQueues(urmaComm, o.rank, kNode, o.sqDepth, unionQueues);
        for (size_t i = 0; i < unionQueues.size(); ++i) {
            qpPool.emplace(QpKey(unionQueues[i]), std::move(loaded[i]));
        }
    }

    // 2. 初始化 MTE Peer-Memory 通信域（机内 + 跨机全映射）
    TileXRCommPtr mteComm = nullptr;
    Check(TileXRCommInitRankMemoryDomainWithSize(kMteMemDomain, int(o.mteMemMiB), o.world, o.rank, &mteComm),
        "创建 MTE Peer-Memory communicator");
    const auto mtePeerBases = LoadMtePeerBases(mteComm, o.rank, o.world);

    // 3. 加载单 ELF（read / write 与计时外 cache scrub）并初始化时钟对齐
    Kernel kernel(o.elf, {"dispatch_ablation_write", "dispatch_ablation_read", "dispatch_ablation_scrub"});
    Buffer cacheScratch;
    if (std::any_of(prepared.begin(), prepared.end(), [](const PreparedCase &c) { return c.spec.cfg.read; })) {
        cacheScratch.Upload(nullptr, kCacheScrubBytes);
    }
    aclrtStream stream = nullptr;
    aclrtEvent evStart = nullptr, evStop = nullptr;
    Check(aclrtCreateStream(&stream), "创建 stream");
    Check(aclrtCreateEvent(&evStart), "创建 start event");
    Check(aclrtCreateEvent(&evStop), "创建 stop event");

    TileXR::TileXRSockExchange exchange(o.rank, o.world, kExchangeDomain);
    StartClock clock(o.rank, o.world, stream, exchange, ResolveClockLeadMs());

    Buffer urmaPlansBuf, urmaWavesBuf, urmaBlobBuf;
    Buffer mtePlansBuf, mteStagesBuf, mteTasksBuf;
    const SyncState zeroSync{};
    Buffer syncBuf(sizeof(SyncState), &zeroSync);
    Buffer traceBuf(kTotalCores * sizeof(CoreTrace));

    std::vector<double> durations(o.world);
    uint64_t clockMarker = 1;
    uint32_t roundToken = 1;
    uint32_t filledBs = 0;
    bool filledRead = false;

    // 4. 逐个执行消融用例
    for (const auto &item : prepared) {
        std::vector<HardwareQueue> caseHw(item.plan.urmaQueues.size());
        for (size_t i = 0; i < item.plan.urmaQueues.size(); ++i) {
            if (!item.plan.urmaQueues[i].packets.empty()) {
                caseHw[i] = qpPool.at(QpKey(item.plan.urmaQueues[i]));
            }
        }

        // 相邻的比例、head 和 pause 用例复用源数据，避免重复上传 20 个源槽。
        if (filledBs != item.spec.cfg.bs || filledRead != item.spec.cfg.read) {
            FillPlaneBuffers(urmaArenaBase, mtePeerBases[o.rank], item.spec.cfg.read, item.spec.cfg.tokenBytes, item.plan,
                item.localStride, item.remoteStride, item.remoteSlots, item.totalBytes);
            filledBs = item.spec.cfg.bs;
            filledRead = item.spec.cfg.read;
        }
        if (item.spec.cfg.read) {
            kernel.ScrubCache(stream, cacheScratch);
            Check(aclrtSynchronizeStreamWithTimeout(stream, kTimeoutMs), "等待计时外 cache scrub");
        }
        Barrier(exchange, o.world);

        if (o.rank == 0) {
            std::cout << "ABLATION_CASE_BEGIN " << item.spec.key << std::endl;
        }
        PrintLedger(exchange, o.rank, o.world, item.plan, item.spec.cfg, item.remoteSlots);

        const uint64_t pauseCycles = clock.PauseCycles(item.spec.cfg.pauseUs);
        const std::string entry = item.spec.cfg.read ? "dispatch_ablation_read" : "dispatch_ablation_write";

        for (uint32_t r = 0; r < kRounds; ++r) {
            const uint32_t slot = item.spec.cfg.read ? r : 0U;
            const uint64_t remoteOffset = item.localStride + uint64_t(slot) * item.remoteStride;

            const auto round = BuildRound(item.spec.cfg, item.plan, o.rank, caseHw, mtePeerBases,
                urmaArenaBase, remoteOffset, 0ULL, remoteOffset, pauseCycles, roundToken++);

            urmaPlansBuf.Upload(round.urmaPlans.data(), round.urmaPlans.size() * sizeof(UrmaCorePlan));
            urmaWavesBuf.Upload(round.urmaWaves.data(), round.urmaWaves.size() * sizeof(UrmaWave));
            urmaBlobBuf.Upload(round.urmaBlob.data(), round.urmaBlob.size());
            mtePlansBuf.Upload(round.mtePlans.data(), round.mtePlans.size() * sizeof(MteCorePlan));
            mteStagesBuf.Upload(round.mteStages.data(), round.mteStages.size() * sizeof(MteStage));
            mteTasksBuf.Upload(round.mteTasks.data(), round.mteTasks.size() * sizeof(MteTask));

            const bool measured = (r >= kWarmup);
            const uint32_t sample = measured ? r - kWarmup + 1U : 0U;
            const bool verify = measured && sample % kVerifyEvery == 0;
            if (verify) {
                ClearDestination(urmaArenaBase, item.spec.cfg.read, item.localStride, item.remoteStride);
                ClearDestination(mtePeerBases[o.rank], item.spec.cfg.read, item.localStride, item.remoteStride);
            }
            Barrier(exchange, o.world);
            if (measured) {
                clock.Enqueue(clockMarker++);
                Check(aclrtRecordEvent(evStart, stream), "记录起始事件");
            }
            kernel.Launch(entry, stream, kTotalCores,
                urmaPlansBuf, urmaWavesBuf, urmaBlobBuf,
                mtePlansBuf, mteStagesBuf, mteTasksBuf,
                syncBuf, traceBuf.ptr);
            if (measured) {
                Check(aclrtRecordEvent(evStop, stream), "记录结束事件");
            }
            Check(aclrtSynchronizeStreamWithTimeout(stream, kTimeoutMs), "等待整轮完成");

            if (measured) {
                float ms = 0.0f;
                Check(aclrtEventElapsedTime(&ms, evStart, evStop), "读取设备事件耗时");
                const double us = double(ms) * 1000.0;
                Require(std::isfinite(us) && us > 0.0, "无效的设备事件耗时");
                Check(exchange.AllGather(&us, 1, durations.data(), kTimeoutMs), "汇总各 rank 耗时");
                if (o.rank == 0) {
                    std::cout << "ABLATION_SAMPLE " << std::setprecision(12);
                    PrintArray(durations);
                    std::cout << std::endl;
                }
            }

            if (verify) {
                Barrier(exchange, o.world);
                VerifyPlane(urmaArenaBase, item.spec.cfg.read, item.spec.cfg.tokenBytes, item.plan,
                    item.localStride, slot, true);
                VerifyPlane(mtePeerBases[o.rank], item.spec.cfg.read, item.spec.cfg.tokenBytes, item.plan,
                    item.localStride, slot, false);
                Barrier(exchange, o.world);
                if (o.rank == 0) {
                    std::cout << "ABLATION_VERIFY {\"sample\":" << sample << ",\"scope\":\"full\"}" << std::endl;
                }
            }
        }

        // 写回最新硬件 SQ/CQ 指针，供后续用例无缝复用同一批 QP
        for (size_t i = 0; i < item.plan.urmaQueues.size(); ++i) {
            if (!item.plan.urmaQueues[i].packets.empty()) {
                qpPool.at(QpKey(item.plan.urmaQueues[i])) = caseHw[i];
            }
        }
        Barrier(exchange, o.world);
        if (o.rank == 0) {
            std::cout << "ABLATION_CASE_END " << item.spec.key << " PASS" << std::endl;
        }
    }

    clock.Close();
    Check(aclrtDestroyEvent(evStop), "销毁 stop event");
    Check(aclrtDestroyEvent(evStart), "销毁 start event");
    Check(aclrtDestroyStream(stream), "销毁 stream");
    Check(TileXRCommDestroy(mteComm), "销毁 MTE communicator");
    Check(TileXRUDMAUnregister(urmaComm, mr), "注销 URMA MR");
    Check(TileXRCommDestroy(urmaComm), "销毁 URMA communicator");
    std::cout << "PASS rank=" << o.rank << " cases=" << prepared.size()
              << " warmup=" << kWarmup << " samples=" << kSamples << std::endl;
}

} // namespace
} // namespace DispatchAblation

int main(int argc, char **argv)
{
    try {
        DispatchAblation::RunAll(DispatchAblation::ParseArgs(argc, argv));
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FATAL: " << e.what() << std::endl;
        return 1;
    }
}
