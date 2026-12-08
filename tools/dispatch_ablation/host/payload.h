/* Copyright (c) 2026 DeepGEMM-Ascend contributors.
 * 生成每个路由/源槽的确定性 payload，逐字校验 READ 与 WRITE 应到达的完整范围。
 * Host Runner 在计时外下载目标区后调用；CPU 回归测试复用相同校验逻辑。
 */
#pragma once
#include "plan.h"
#include <stdexcept>

namespace DispatchAblation {

inline uint64_t PatternWord(uint32_t routeId, uint32_t slot, uint32_t wordIdx)
{
    uint64_t v = (uint64_t(routeId) << 32) | (uint64_t(slot) << 16) | wordIdx;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}

inline uint64_t VerifyPayload(const std::vector<uint64_t> &got, const RankPlan &plan,
    bool read, bool isUrma, uint32_t slot, uint32_t tokenBytes)
{
    const uint32_t rowWords = tokenBytes / sizeof(uint64_t);
    uint64_t verifiedBytes = 0;
    auto check = [&](uint32_t row, uint32_t offset, uint32_t bytes, uint32_t routeId) {
        for (uint32_t w = offset / sizeof(uint64_t); w < (offset + bytes) / sizeof(uint64_t); ++w) {
            if (got.at(uint64_t(row) * rowWords + w) != PatternWord(routeId, slot, w)) {
                throw std::runtime_error(std::string(isUrma ? "URMA" : "MTE") +
                    (read ? " READ" : " WRITE") + " 校验失败 row=" + std::to_string(row) +
                    " word=" + std::to_string(w));
            }
        }
        verifiedBytes += bytes;
    };
    if (!read) {
        for (const auto &r : isUrma ? plan.urmaWriteRanges : plan.mteWriteRanges) {
            check(r.row, r.byteOffset, r.bytes, r.routeId);
        }
    } else if (isUrma) {
        for (const auto &q : plan.urmaQueues) {
            for (const auto &p : q.packets) {
                check(p.localRow, p.byteOffset, p.bytes, p.routeId);
            }
        }
    } else {
        for (const auto &packets : plan.mteCorePackets) {
            for (const auto &p : packets) {
                check(p.localRow, p.byteOffset, p.bytes, p.routeId);
            }
        }
    }
    return verifiedBytes;
}

} // namespace DispatchAblation
