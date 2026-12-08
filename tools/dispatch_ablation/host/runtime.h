/* Copyright (c) 2026 DeepGEMM-Ascend contributors.
 * ACL 缓冲区、TileXR UDMA 队列、TileXR Peer-Memory 基址读取与独立 AIV ELF 启动。
 */
#pragma once
#include "plan.h"
#include <acl/acl.h>
#include <tilexr/comm/api.h>
#include <tilexr/comm/udma/types.h>
#include <array>
#include <map>
#include <string>
#include <vector>

namespace DispatchAblation {

constexpr int kUrmaCommDomain = 1;
constexpr int kExchangeDomain = 2;
constexpr int kClockDomain = 3;
constexpr int kMteMemDomain = 4;
constexpr uint32_t kTimeoutMs = 30000;
constexpr uint64_t kPeerMemFlagBytes = 4ULL * 1024ULL * 1024ULL; // TileXR MemoryDomain 前 4 MiB 为 flag 区

void Require(bool result, const std::string &message);
void Check(int result, const char *stage);

struct Endpoint {
    TileXR::UDMAMemInfo memory{};
    std::array<uint32_t, 4> eid{};
    uint64_t base = 0;
};

struct HardwareQueue {
    TileXR::UDMAWQCtx sq{};
    TileXR::UDMACQCtx cq{};
    uint32_t sqDepth = 0;
    uint32_t head = 0;
    uint32_t cqTail = 0;
    std::array<Endpoint, kRanks> peers{};
};

class Buffer {
public:
    Buffer() = default;
    Buffer(size_t bytes, const void *host = nullptr,
        aclrtMemMallocPolicy policy = ACL_MEM_MALLOC_NORMAL_ONLY);
    ~Buffer();
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    void Upload(const void *host, size_t bytes);
    void *ptr = nullptr;
private:
    size_t capacity_ = 0;
};

void Download(void *dst, size_t bytes, uint64_t address);

template <class T>
T ReadDevice(uint64_t address)
{
    T value{};
    Download(&value, sizeof(T), address);
    return value;
}

std::vector<HardwareQueue> LoadUrmaQueues(TileXRCommPtr comm, uint32_t rank, uint32_t localSize,
    uint32_t depth, const std::vector<UrmaQpPlan> &queues);

std::array<uint64_t, kRanks> LoadMtePeerBases(TileXRCommPtr memComm, uint32_t rank, uint32_t world);

class Kernel {
public:
    Kernel(const std::string &elf, const std::vector<std::string> &entries);
    ~Kernel();
    Kernel(const Kernel &) = delete;
    Kernel &operator=(const Kernel &) = delete;

    void Launch(const std::string &entry, aclrtStream stream, uint32_t blocks,
        const Buffer &urmaPlans, const Buffer &urmaWaves, const Buffer &urmaBlob,
        const Buffer &mtePlans, const Buffer &mteStages, const Buffer &mteTasks,
        const Buffer &syncBuf, void *tracePtr);
    void ScrubCache(aclrtStream stream, const Buffer &scratch);

private:
    void LaunchArgs(const std::string &entry, aclrtStream stream, uint32_t blocks,
        void *args, size_t bytes);
    std::vector<char> image_;
    void *handle_ = nullptr;
    std::map<std::string, uint8_t> signatures_;
};

} // namespace DispatchAblation
