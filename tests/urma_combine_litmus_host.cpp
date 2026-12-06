#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_res.h>

#ifdef DS_URMA_TRANSPORT_PERF
#include "urma_ep8_perf_layout.hpp"
#endif

#ifndef DS_URMA_LITMUS_ENTRY
#ifdef DS_URMA_TRANSPORT_PERF
#define DS_URMA_LITMUS_ENTRY "ds_urma_ep8_perf"
#else
#define DS_URMA_LITMUS_ENTRY "ds_urma_combine_litmus"
#endif
#endif

namespace {

constexpr std::size_t kRegionBytes = 2 * 1024 * 1024;
#ifdef DS_URMA_TRANSPORT_PERF
constexpr uint32_t kResultWord = kPerfResultWord;
constexpr uint32_t kResultWords = kPerfResultWords;
#else
constexpr uint32_t kResultWord = 2592; // 同步 urma_combine_litmus.asc 的诊断结果偏移。
constexpr uint32_t kResultWords = 2;
#endif
constexpr uint32_t kPassed = 0x600d;
constexpr char kMemoryTag[] = "deepgemm_urma_combine_litmus_v1";
static_assert((kResultWord + kResultWords + 2) * sizeof(uint32_t) < kRegionBytes);

enum Status : int {
    kInvalidArgs = 10, kRepeatCall, kGetComm, kGetLayers, kGraphTooShallow,
    kAlloc, kAlignment, kZero, kRegister,
    kUbGetLinks = 20, kUbNoLink, kUbInitDesc, kUbAcquire, kUbRemoteMems, kUbNoRegion,
    kCtpGetLinks = 30, kCtpNoLink, kCtpInitDesc, kCtpAcquire, kCtpRemoteMems, kCtpNoRegion,
    kLoadBinary = 40, kGetFunction, kBarrier, kLaunch, kWait, kReadResult,
    kDeviceFailed, kUnload,
};

int failed(uint32_t rank, int stage, int code) {
    std::fprintf(stderr, "URMA litmus rank=%u stage=%d code=%d\n", rank, stage, code);
    return stage;
}

template <typename Protocol>
int acquire_next(HcclComm comm, uint32_t layer, uint32_t rank, uint32_t next, uint32_t prev,
                 HcclMemHandle& region, Protocol protocol, int stage, ChannelHandle& next_channel,
                 void*& next_address, void** prev_address = nullptr) {
    // 每 rank 仅为相邻 peer 取得对称通道；两个 peer 相同时只申请一个。
    const std::array<uint32_t, 2> peers{next < prev ? next : prev, next < prev ? prev : next};
    const uint32_t num_peers = next == prev ? 1u : 2u;
    std::array<HcclChannelDesc, 2> descriptors{};
    std::array<ChannelHandle, 2> channels{};
    uint32_t next_slot = 0;
    for (uint32_t i = 0; i < num_peers; ++i) {
        CommLink* links = nullptr;
        uint32_t count = 0;
        auto rc = HcclRankGraphGetLinks(comm, layer, rank, peers[i], &links, &count);
        if (rc != HCCL_SUCCESS)
            return failed(rank, stage, static_cast<int>(rc));
        const CommLink* chosen = nullptr;
        for (uint32_t l = 0; links != nullptr && l < count; ++l) {
            if (links[l].linkAttr.linkProtocol == protocol) {
                chosen = &links[l];
                break;
            }
        }
        if (chosen == nullptr)
            return failed(rank, stage + 1, static_cast<int>(peers[i]));
        auto& desc = descriptors[i];
        rc = HcclChannelDescInit(&desc, 1);
        if (rc != HCCL_SUCCESS)
            return failed(rank, stage + 2, static_cast<int>(rc));
        desc.remoteRank = peers[i];
        desc.channelProtocol = chosen->linkAttr.linkProtocol;
        desc.localEndpoint.protocol = chosen->srcEndpointDesc.protocol;
        desc.localEndpoint.commAddr = chosen->srcEndpointDesc.commAddr;
        desc.localEndpoint.loc = chosen->srcEndpointDesc.loc;
        desc.remoteEndpoint.protocol = chosen->dstEndpointDesc.protocol;
        desc.remoteEndpoint.commAddr = chosen->dstEndpointDesc.commAddr;
        desc.remoteEndpoint.loc = chosen->dstEndpointDesc.loc;
        desc.notifyNum = 3;
        desc.memHandles = &region;
        desc.memHandleNum = 1;
        if (peers[i] == next)
            next_slot = i;
    }

    auto rc = HcclChannelAcquire(comm, CommEngine::COMM_ENGINE_AIV, descriptors.data(), num_peers, channels.data());
    if (rc != HCCL_SUCCESS)
        return failed(rank, stage + 3, static_cast<int>(rc));
    next_channel = channels[next_slot];
    for (uint32_t slot = 0; slot < num_peers; ++slot) {
        if (slot != next_slot && prev_address == nullptr)
            continue;
        auto& address = slot == next_slot ? next_address : *prev_address;
        uint32_t count = 0;
        CommMem* remote_memory = nullptr;
        char** tags = nullptr;
        rc = HcclChannelGetRemoteMems(comm, channels[slot], &count, &remote_memory, &tags);
        if (rc != HCCL_SUCCESS)
            return failed(rank, stage + 4, static_cast<int>(rc));
        for (uint32_t i = 0; remote_memory != nullptr && tags != nullptr && i < count; ++i) {
            if (tags[i] != nullptr && std::strcmp(tags[i], kMemoryTag) == 0) {
                if (address != nullptr || remote_memory[i].addr == nullptr || remote_memory[i].size != kRegionBytes)
                    return failed(rank, stage + 5, static_cast<int>(peers[slot]));
                address = remote_memory[i].addr;
            }
        }
        if (address == nullptr)
            return failed(rank, stage + 5, static_cast<int>(peers[slot]));
    }
    if (prev_address != nullptr && next == prev)
        *prev_address = next_address;
    return 0;
}

struct KernelArgs {
    void* local;
    void* next_ctp;
    void* next_ubmem;
#ifdef DS_URMA_TRANSPORT_PERF
    void* prev_ubmem;
#endif
    ChannelHandle ctp_channel;
    uint32_t rank;
    uint32_t incoming_rank;
};

static_assert(sizeof(ChannelHandle) == sizeof(uint64_t));
#ifdef DS_URMA_TRANSPORT_PERF
static_assert(sizeof(KernelArgs) == 48 && offsetof(KernelArgs, ctp_channel) == 32 &&
              offsetof(KernelArgs, rank) == 40 && offsetof(KernelArgs, incoming_rank) == 44);
#else
static_assert(sizeof(KernelArgs) == 40 && offsetof(KernelArgs, ctp_channel) == 24 &&
              offsetof(KernelArgs, rank) == 32 && offsetof(KernelArgs, incoming_rank) == 36);
#endif

} // namespace

extern "C" uint32_t ds_urma_result_words() { return kResultWords; }

extern "C" int ds_urma_litmus(const char* group, uint32_t rank, uint32_t world,
                             const char* object_path, uint64_t stream, uint32_t* result) {
    if (group == nullptr || *group == '\0' || object_path == nullptr || *object_path == '\0' ||
        result == nullptr || world < 2 || world > 254 || rank >= world)
        return failed(rank, kInvalidArgs, 0);
    std::memset(result, 0, kResultWords * sizeof(uint32_t));
    // 专用进程一次性探针：HCCL 登记和通道存活至进程退出，无重复注册/过早释放。
    static std::atomic_flag called = ATOMIC_FLAG_INIT;
    if (called.test_and_set())
        return failed(rank, kRepeatCall, 0);

    HcclComm comm = nullptr;
    auto hccl_code = HcclCommGetHandleWithName(group, &comm);
    if (hccl_code != HCCL_SUCCESS)
        return failed(rank, kGetComm, static_cast<int>(hccl_code));
    uint32_t* layers = nullptr;
    uint32_t num_layers = 0;
    hccl_code = HcclRankGraphGetLayers(comm, &layers, &num_layers);
    if (hccl_code != HCCL_SUCCESS)
        return failed(rank, kGetLayers, static_cast<int>(hccl_code));
    if (num_layers < 2 || layers == nullptr)
        return failed(rank, kGraphTooShallow, static_cast<int>(num_layers));
    const uint32_t layer = layers[1];

    void* local = nullptr;
    auto acl_code = aclrtMalloc(&local, kRegionBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (acl_code != ACL_SUCCESS)
        return failed(rank, kAlloc, acl_code);
    if (local == nullptr || (reinterpret_cast<uintptr_t>(local) % kRegionBytes) != 0)
        return failed(rank, kAlignment, 0);
    acl_code = aclrtMemset(local, kRegionBytes, 0, kRegionBytes);
    if (acl_code != ACL_SUCCESS)
        return failed(rank, kZero, acl_code);
    CommMem memory{};
    memory.type = COMM_MEM_TYPE_DEVICE;
    memory.addr = local;
    memory.size = kRegionBytes;
    HcclMemHandle region = nullptr;
    hccl_code = HcclCommMemReg(comm, kMemoryTag, &memory, &region);
    if (hccl_code != HCCL_SUCCESS)
        return failed(rank, kRegister, static_cast<int>(hccl_code));

    const uint32_t next = (rank + 1) % world;
    const uint32_t prev = (rank + world - 1) % world;
    KernelArgs args{};
    args.local = local;
    args.rank = rank;
    args.incoming_rank = prev;
    ChannelHandle ub_channel{};
    int rc = acquire_next(comm, layer, rank, next, prev, region, COMM_PROTOCOL_UB_MEM,
                          kUbGetLinks, ub_channel, args.next_ubmem
#ifdef DS_URMA_TRANSPORT_PERF
                          , &args.prev_ubmem
#endif
    );
    if (rc != 0)
        return rc;
    rc = acquire_next(comm, layer, rank, next, prev, region, COMM_PROTOCOL_UBC_CTP,
                      kCtpGetLinks, args.ctp_channel, args.next_ctp);
    if (rc != 0)
        return rc;

    aclrtBinHandle binary = nullptr;
    acl_code = aclrtBinaryLoadFromFile(object_path, nullptr, &binary);
    if (acl_code != ACL_SUCCESS)
        return failed(rank, kLoadBinary, acl_code);
    aclrtFuncHandle kernel = nullptr;
    acl_code = aclrtBinaryGetFunction(binary, DS_URMA_LITMUS_ENTRY, &kernel);
    if (acl_code != ACL_SUCCESS)
        return failed(rank, kGetFunction, acl_code);

    // 同一 stream 先用注册区尾部的独立 2×u32 做同步，确保所有对端地址已解析。
    const auto npu_stream = reinterpret_cast<aclrtStream>(static_cast<uintptr_t>(stream));
    auto* sync_words = static_cast<int32_t*>(local) + kRegionBytes / sizeof(int32_t) - 2;
    hccl_code = HcclAllReduce(sync_words, sync_words + 1, 1, HCCL_DATA_TYPE_INT32,
                             HCCL_REDUCE_SUM, comm, npu_stream);
    if (hccl_code != HCCL_SUCCESS)
        return failed(rank, kBarrier, static_cast<int>(hccl_code));
    aclrtLaunchKernelAttr timeout{};
    timeout.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
    timeout.value.timeout = 25;
    aclrtLaunchKernelCfg config{};
    config.attrs = &timeout;
    config.numAttrs = 1;
    acl_code = aclrtLaunchKernelWithHostArgs(kernel, 1, npu_stream, &config, &args, sizeof(args), nullptr, 0);
    if (acl_code != ACL_SUCCESS)
        return failed(rank, kLaunch, acl_code);
    acl_code = aclrtSynchronizeStream(npu_stream);
    if (acl_code != ACL_SUCCESS)
        return failed(rank, kWait, acl_code);
    const std::size_t result_bytes = kResultWords * sizeof(uint32_t);
    acl_code = aclrtMemcpy(result, result_bytes, static_cast<uint32_t*>(local) + kResultWord,
                           result_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    const auto unload = aclrtBinaryUnLoad(binary);
    if (acl_code != ACL_SUCCESS)
        return failed(rank, kReadResult, acl_code);
    if (result[0] != kPassed)
        return failed(rank, kDeviceFailed, static_cast<int>(result[0]));
    if (unload != ACL_SUCCESS)
        return failed(rank, kUnload, unload);
    return 0;
}
