#pragma once

#include <cstdint>

// Shared ABI for the standalone device benchmark and its existing EP8 host runner.
constexpr uint32_t kPerfRowBytes = 10240;
constexpr uint32_t kPerfRowWords = kPerfRowBytes / sizeof(uint32_t);
constexpr uint32_t kPerfRows[] = {1, 16, 64};
constexpr uint32_t kPerfMaxRows = kPerfRows[2];
constexpr uint32_t kPerfShapeCount = sizeof(kPerfRows) / sizeof(kPerfRows[0]);
enum class PerfBackend { Mte, UrmaAuto, UrmaBatch };
constexpr PerfBackend kPerfWindows[] = {
    PerfBackend::Mte, PerfBackend::UrmaAuto, PerfBackend::UrmaBatch,
    PerfBackend::UrmaBatch, PerfBackend::UrmaAuto, PerfBackend::Mte,
};
constexpr uint32_t kPerfWindowCount = sizeof(kPerfWindows) / sizeof(kPerfWindows[0]);
constexpr uint32_t kPerfWarmups = 10;
constexpr uint32_t kPerfSamplesPerWindow = 20;
constexpr uint32_t kPerfSampleCount = kPerfShapeCount * kPerfWindowCount * kPerfSamplesPerWindow;
constexpr uint32_t kPerfDstWord = kPerfMaxRows * kPerfRowWords;
constexpr uint32_t kPerfReadyWord = 2 * kPerfDstWord;
constexpr uint32_t kPerfAckWord = kPerfReadyWord + 32;
constexpr uint32_t kPerfResultWord = kPerfAckWord + 32;
constexpr uint32_t kPerfResultWords = 2 + kPerfSampleCount;
constexpr uint32_t kPerfSuccess = 0x600d;

static_assert((kPerfResultWord + kPerfResultWords) * sizeof(uint32_t) < 2 * 1024 * 1024 - 8);
static_assert(kPerfShapeCount * kPerfWindowCount * (kPerfWarmups + kPerfSamplesPerWindow) < (1U << 10));
static_assert(kPerfMaxRows * kPerfRowWords < (1U << 18));
