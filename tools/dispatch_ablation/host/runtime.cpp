/* Copyright (c) 2026 DeepGEMM-Ascend contributors.
 * 从 TileXR 读取 URMA SQ/CQ/MR 与 Peer-Memory 基址，加载并启动独立 AIV ELF。
 */
#include "runtime.h"
#include <runtime/kernel.h>
#include <algorithm>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <unordered_set>

namespace DispatchAblation {

void Require(bool result, const std::string &message)
{
    if (!result) {
        throw std::runtime_error(message);
    }
}

void Check(int result, const char *stage)
{
    if (result != 0) {
        Require(false, std::string(stage) + " code=" + std::to_string(result));
    }
}

Buffer::Buffer(size_t bytes, const void *host, aclrtMemMallocPolicy policy)
{
    const size_t allocBytes = bytes == 0 ? 64 : bytes;
    Check(aclrtMalloc(&ptr, allocBytes, policy), "aclrtMalloc");
    capacity_ = allocBytes;
    if (host && bytes > 0) {
        Check(aclrtMemcpy(ptr, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "upload");
    }
}

Buffer::~Buffer()
{
    if (ptr) {
        aclrtFree(ptr);
    }
}

void Buffer::Upload(const void *host, size_t bytes)
{
    const size_t need = bytes == 0 ? 64 : bytes;
    if (need > capacity_) {
        if (ptr) {
            Check(aclrtFree(ptr), "aclrtFree");
            ptr = nullptr;
            capacity_ = 0;
        }
        Check(aclrtMalloc(&ptr, need, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc");
        capacity_ = need;
    }
    if (bytes > 0 && host) {
        Check(aclrtMemcpy(ptr, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "upload");
    }
}

void Download(void *dst, size_t bytes, uint64_t address)
{
    Check(aclrtMemcpy(dst, bytes, reinterpret_cast<void *>(address), bytes, ACL_MEMCPY_DEVICE_TO_HOST), "download");
}

std::vector<HardwareQueue> LoadUrmaQueues(TileXRCommPtr comm, uint32_t rank, uint32_t localSize,
    uint32_t depth, const std::vector<UrmaQpPlan> &queues)
{
    TileXR::CommArgs *args = nullptr;
    Check(TileXRGetCommArgsHost(comm, args), "读取 URMA CommArgs");
    Require(args->localRank == int(rank % localSize) && args->localRankSize == int(localSize),
        "实际节点拓扑与 8 卡/机配置不一致");
    const TileXR::TileXRUDMARegistry *registry = nullptr;
    Check(TileXRGetUDMARegistryHost(comm, &registry), "读取 URMA MR Registry");

    const TileXR::UDMAInfo empty{};
    const auto hasClos = std::any_of(queues.begin(), queues.end(), [](const UrmaQpPlan &q) { return !q.fullmesh; });
    const auto hasMesh = std::any_of(queues.begin(), queues.end(), [](const UrmaQpPlan &q) { return q.fullmesh; });
    if (hasClos) {
        Require(args->udmaInfoPtr != nullptr, "Shared QP view 未就绪");
    }
    const auto clos = hasClos ? ReadDevice<TileXR::UDMAInfo>(reinterpret_cast<uint64_t>(args->udmaInfoPtr)) : empty;
    TileXR::TileXRUDMAFullmeshHostView view{};
    if (hasMesh) {
        Check(TileXRUDMAFullmeshQuery(comm, &view), "读取 FullMesh view");
        Require(view.registrationReady && view.infoDev, "FullMesh 注册未就绪");
    }
    const auto mesh = hasMesh ? ReadDevice<TileXR::UDMAInfo>(reinterpret_cast<uint64_t>(view.infoDev)) : empty;

    std::vector<HardwareQueue> result;
    result.reserve(queues.size());
    std::unordered_set<uint64_t> sqBuffers, cqBuffers;

    for (const auto &plan : queues) {
        const auto &info = plan.fullmesh ? mesh : clos;
        Require(!plan.packets.empty() && plan.qp < info.qpNum, "无效的 URMA QP 任务");
        const uint64_t first = uint64_t(plan.packets.front().peer) * info.qpNum + plan.qp;
        auto &hw = result.emplace_back();
        hw.sq = ReadDevice<TileXR::UDMAWQCtx>(info.sqPtr + first * sizeof(hw.sq));
        hw.cq = ReadDevice<TileXR::UDMACQCtx>(info.scqPtr + first * sizeof(hw.cq));
        hw.sqDepth = depth == 0 ? hw.sq.depth : depth;
        Require(hw.sqDepth == hw.sq.depth, "--sq-depth 必须与实际硬件 SQ 深度一致（默认 0 自动查询）");
        Require(hw.sq.baseBkShift == 6 && hw.cq.baseBkShift >= 6 &&
            hw.sq.bufAddr && hw.sq.dbAddr && hw.cq.bufAddr && hw.cq.dbAddr &&
            hw.sqDepth > 0 && hw.sqDepth <= hw.sq.depth && (hw.sqDepth & (hw.sqDepth - 1U)) == 0 &&
            hw.cq.depth > 0 && (hw.cq.depth & (hw.cq.depth - 1U)) == 0, "URMA 队列布局不符");
        Require(sqBuffers.insert(hw.sq.bufAddr).second && cqBuffers.insert(hw.cq.bufAddr).second,
            "多个 URMA 队列指向同一物理 SQ/CQ");

        for (const auto &packet : plan.packets) {
            auto &ep = hw.peers[packet.peer];
            if (ep.base != 0) {
                continue;
            }
            const uint64_t entry = uint64_t(packet.peer) * info.qpNum + plan.qp;
            if (entry != first) {
                const auto sq = ReadDevice<TileXR::UDMAWQCtx>(info.sqPtr + entry * sizeof(hw.sq));
                const auto cq = ReadDevice<TileXR::UDMACQCtx>(info.scqPtr + entry * sizeof(hw.cq));
                Require(sq.bufAddr == hw.sq.bufAddr && cq.bufAddr == hw.cq.bufAddr &&
                    sq.localTokenId == hw.sq.localTokenId, "Shared QP 的 peer 映射不一致");
            }
            ep.memory = ReadDevice<TileXR::UDMAMemInfo>(info.memPtr + entry * sizeof(ep.memory));
            ep.eid = ReadDevice<decltype(ep.eid)>(ep.memory.eidAddr);
            ep.base = reinterpret_cast<uint64_t>(registry->regions[packet.peer].base);
            Require(ep.base != 0, "远端 URMA MR 未就绪");
        }
    }
    return result;
}

std::array<uint64_t, kRanks> LoadMtePeerBases(TileXRCommPtr memComm, uint32_t rank, uint32_t world)
{
    Require(world == kRanks, "当前 MTE Peer-Memory 加载仅针对 64P");
    TileXR::CommArgs *args = nullptr;
    Check(TileXRGetCommArgsHost(memComm, args), "读取 MTE MemoryDomain CommArgs");
    std::array<uint64_t, kRanks> bases{};
    for (uint32_t peer = 0; peer < kRanks; ++peer) {
        Require(args->peerMems[peer] != nullptr,
            "Peer-Memory 未映射: rank=" + std::to_string(rank) + " peer=" + std::to_string(peer));
        bases[peer] = reinterpret_cast<uint64_t>(args->peerMems[peer]) + kPeerMemFlagBytes;
    }
    return bases;
}

Kernel::Kernel(const std::string &elf, const std::vector<std::string> &entries)
{
    Require(!entries.empty(), "AIV 入口列表为空");
    std::ifstream file(elf, std::ios::binary);
    Require(bool(file), "打开 AIV ELF 失败: " + elf);
    image_.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    rtDevBinary_t binary{};
    binary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    binary.data = image_.data();
    binary.length = image_.size();
    Check(rtDevBinaryRegister(&binary, &handle_), "注册 AIV ELF");
    for (const auto &name : entries) {
        auto [it, inserted] = signatures_.emplace(name, uint8_t(0));
        if (inserted) {
            Check(rtFunctionRegister(handle_, &it->second, it->first.c_str(), it->first.c_str(), 0),
                "注册 AIV 函数");
        }
    }
}

Kernel::~Kernel()
{
    if (handle_) {
        rtDevBinaryUnRegister(handle_);
    }
}

void Kernel::Launch(const std::string &entry, aclrtStream stream, uint32_t blocks,
    const Buffer &urmaPlans, const Buffer &urmaWaves, const Buffer &urmaBlob,
    const Buffer &mtePlans, const Buffer &mteStages, const Buffer &mteTasks,
    const Buffer &syncBuf, void *tracePtr)
{
    struct {
        uint64_t ptrs[8];
    } args{{
        reinterpret_cast<uint64_t>(urmaPlans.ptr),
        reinterpret_cast<uint64_t>(urmaWaves.ptr),
        reinterpret_cast<uint64_t>(urmaBlob.ptr),
        reinterpret_cast<uint64_t>(mtePlans.ptr),
        reinterpret_cast<uint64_t>(mteStages.ptr),
        reinterpret_cast<uint64_t>(mteTasks.ptr),
        reinterpret_cast<uint64_t>(syncBuf.ptr),
        reinterpret_cast<uint64_t>(tracePtr)
    }};
    LaunchArgs(entry, stream, blocks, &args, sizeof(args));
}

void Kernel::ScrubCache(aclrtStream stream, const Buffer &scratch)
{
    uint64_t address = reinterpret_cast<uint64_t>(scratch.ptr);
    LaunchArgs("dispatch_ablation_scrub", stream, kTotalCores, &address, sizeof(address));
}

void Kernel::LaunchArgs(const std::string &entry, aclrtStream stream, uint32_t blocks,
    void *args, size_t bytes)
{
    auto it = signatures_.find(entry);
    Require(it != signatures_.end(), "未注册 AIV 函数: " + entry);
    rtArgsEx_t launch{};
    launch.args = args;
    launch.argsSize = bytes;
    rtTaskCfgInfo_t task{};
    task.schemMode = 1;
    task.localMemorySize = 192 * 1024;
    Check(rtKernelLaunchWithFlagV2(&it->second, blocks, &launch, nullptr, stream, 0, &task), "启动 AIV");
}

} // namespace DispatchAblation
