#include <deep_gemm/scheduler/mega_moe.hpp>

#include <array>
#include <cassert>
#include <vector>

namespace layout = deep_gemm::mega_moe::layout;
namespace sched = deep_gemm::mega_moe::sched;
using deep_gemm::kNumAICores;

constexpr layout::Config kConfig{64, 384, 1, 2304, 6, 5120, 2304, layout::PodUnionSync::kV3};
constexpr layout::Config kV2Config{64, 384, 1, 2304, 6, 5120, 2304, layout::PodUnionSync::kV2};
constexpr layout::Workspace kWorkspace{kConfig};
constexpr layout::Workspace kV2Workspace{kV2Config};
constexpr layout::Workspace kV4Workspace{{64, 384, 1, 2304, 6, 5120, 2304, layout::PodUnionSync::kV4}};
constexpr layout::Workspace kV5Workspace{{64, 384, 1, 2304, 6, 5120, 2304, layout::PodUnionSync::kV5}};
static_assert(kV5Workspace.progress.blocks.offset == kV4Workspace.progress.blocks.offset);
constexpr layout::Workspace kDefaultWorkspace{{64, 384, 1, 2304, 6, 5120, 2304}};
constexpr layout::Workspace kEP32Workspace{
    {32, 192, 1, 2304, 6, 5120, 2304, layout::PodUnionSync::kV3}};
static_assert(kV2Workspace.num_max_progress_blocks == kWorkspace.num_max_progress_blocks);
static_assert(kV2Workspace.pod_phase0_blocks.offset == kWorkspace.pod_phase0_blocks.offset);
static_assert(kV2Workspace.progress.blocks.offset == kV2Workspace.pod_phase0_drained.offset);
static_assert(kWorkspace.progress.blocks.offset == kWorkspace.pod_phase0_drained.offset + deep_gemm::kL2SectorBytes);
constexpr uint32_t kLocalExperts = kConfig.num_experts / kConfig.num_ranks;

template <const auto& kTestWorkspace>
static void test_source_groups(uint32_t rank, bool empty_own_group) {
    constexpr auto& config = kTestWorkspace.config;
    constexpr uint32_t kGroupRanks = config.get_pod_union_group_ranks();
    // The cursor needs only the source prefix region, not the full payload allocation.
    std::vector<uint8_t> gm(kTestWorkspace.expert_src_m_stride.offset);
    std::array<std::array<uint32_t, kLocalExperts>, 2> rows{{
        {0, 259, 0, 9, 768, 0}, {17, 0, 257, 12, 0, 8}
    }};
    const uint32_t own_group = rank / kGroupRanks;
    if (empty_own_group)
        rows[own_group].fill(0);
    for (uint32_t expert = 0; expert < kLocalExperts; ++expert) {
        auto* prefix = kTestWorkspace.expert_src_m_end.get_ptr(gm.data(), expert * config.src_m_end_gm_stride);
        for (uint32_t source = 0; source < config.num_ranks; ++source) {
            const uint32_t group = source / kGroupRanks;
            prefix[source] = group == 0 ? rows[0][expert] : rows[0][expert] + rows[1][expert];
        }
    }

    sched::ExpertCursor<kTestWorkspace, true> cursor{.rank_idx = rank};
    uint32_t block = 0;
    for (uint32_t phase = 0; phase < 2; ++phase) {
        const uint32_t group = own_group ^ phase;
        for (uint32_t expert = 0; expert < kLocalExperts; ++expert) {
            uint32_t seen_rows = 0;
            for (uint32_t i = 0; i < kConfig.get_routed_m_blocks<true>(rows[group][expert]); ++i) {
                uint32_t begin;
                const uint32_t n = cursor.advance_to(gm.data(), block++, &begin);
                assert(cursor.local_expert_idx == expert);
                assert(cursor.expert_visit == phase * kLocalExperts + expert);
                assert(cursor.first_src_rank == group * kGroupRanks);
                assert(cursor.src_m_begin == (group == 0 ? 0 : rows[0][expert]));
                assert(begin == seen_rows && n > 0 && n <= layout::BLOCK_M);
                seen_rows += n;
            }
            assert(seen_rows == rows[group][expert]);
        }
    }
}

template <const auto& kTestWorkspace = kWorkspace>
static void test_task_order(uint32_t phase0, uint32_t total, uint8_t* buffer = nullptr) {
    constexpr uint32_t kSharedTokens = 1024;
    constexpr uint32_t kSharedBlocks = kSharedTokens / layout::BLOCK_M;
    const std::array<uint32_t, 4> widths{
        kConfig.get_num_linear1_n_blocks(), kConfig.get_num_linear2_n_blocks(),
        kConfig.get_num_shared_linear1_n_blocks(), kConfig.get_num_linear2_n_blocks()};
    std::array<std::vector<int>, 4> seen;
    for (size_t i = 0; i < seen.size(); ++i)
        seen[i].resize(widths[i] * (i < 2 ? total : kSharedBlocks));

    for (uint32_t core = 0; core < kNumAICores; ++core) {
        sched::LinearTaskState state;
        bool saw_phase1 = false;
        bool saw_shared_l2 = false;
        while (true) {
            sched::BlockPhase phase;
            const uint32_t task = sched::take_linear_task<kTestWorkspace, true>(kSharedTokens, total, state, core, phase, true, phase0, buffer);
            if (phase == sched::BlockPhase::kDone)
                break;
            assert(phase != sched::BlockPhase::kNone);
            const uint32_t i = static_cast<uint32_t>(phase) - 1;
            assert(task < seen[i].size());
            ++seen[i][task];
            if (i < 2) {
                assert(!saw_shared_l2);
                const uint32_t block = task / widths[i];
                assert(!saw_phase1 || block >= phase0);
                saw_phase1 |= block >= phase0;
            } else if (phase == sched::BlockPhase::kSharedLinear2) {
                saw_shared_l2 = true;
            }
        }
    }
    for (const auto& tasks : seen)
        for (int count : tasks)
            assert(count == 1);
}

static void test_completion_windows() {
    const uint32_t ring = kConfig.get_num_ring_blocks();
    assert(ring == 48);
    for (const uint32_t phase0 : {0u, 7u, 27u, 49u, 66u, 96u}) {
        constexpr uint32_t total = 96;
        for (uint32_t block = 0; block < total; ++block) {
            const uint32_t end = kConfig.get_combine_window_end<true>(block, total, phase0);
            assert(block < end && end <= total);
            assert(block >= phase0 || end <= phase0);
            assert(end - block <= layout::kNumCompletionMBlocks);
            assert(kConfig.get_combine_window_end<true>(end - 1, total, phase0) == end);
            if (block + ring < total)
                assert(end <= block + ring);
        }
    }
    assert(kConfig.get_combine_window_end<true>(26, 54, 27) == 27);
    assert(kConfig.get_combine_window_end<true>(27, 54, 27) == 32);
}

static void test_v4_original_block_sizes(uint32_t bs, bool skew) {
    constexpr uint32_t rank = 35;
    const auto size = [](const auto& workspace) { return workspace.expert_src_m_stride.offset; };
    std::vector<uint8_t> gm(size(kV4Workspace)), baseline(size(kDefaultWorkspace));
    std::vector<uint32_t> expected;
    for (uint32_t expert = 0; expert < kLocalExperts; ++expert) {
        const uint32_t total = skew ? (expert * 331u + 119u) % 1400u : bs;
        const uint32_t own_rows = skew ? (expert * 239u + 11u) % (total + 1u) : total / 2;
        for (uint32_t source = 0; source < 64; ++source) {
            const uint32_t prefix = source < 32 ? total - own_rows : total;
            *kV4Workspace.expert_src_m_end.get_ptr(gm.data(), expert * kConfig.src_m_end_gm_stride + source) = prefix;
            *kDefaultWorkspace.expert_src_m_end.get_ptr(baseline.data(), expert * kConfig.src_m_end_gm_stride + source) = prefix;
        }
        const uint32_t blocks = kConfig.get_routed_m_blocks<true>(total);
        for (uint32_t block = 0; block < blocks; ++block) {
            const uint32_t first = expert & 1;
            const uint32_t begin = layout::get_expert_block_rows(total, blocks, block).begin;
            const uint32_t end = layout::get_expert_block_rows(total, blocks, block).end;
            if (not skew)
                expected.push_back(bs < 512 ? layout::kPodUnionMixed : first ^ (block >= blocks / 2));
            else
                expected.push_back(layout::get_pod_union_traffic({begin, end}, first ? total - own_rows : own_rows, first));
        }
    }

    sched::ExpertCursor<kV4Workspace, true> v4{.rank_idx = rank};
    sched::ExpertCursor<kDefaultWorkspace, true> original{.rank_idx = rank};
    for (uint32_t block = 0; block < expected.size(); ++block) {
        uint32_t start, original_start;
        const uint32_t n = v4.advance_to(gm.data(), block, &start);
        assert(n == original.advance_to(baseline.data(), block, &original_start));
        assert(start == original_start && v4.local_expert_idx == original.local_expert_idx);
        const auto own = sched::get_pod_v4_rows(gm.data(), v4, start, n, 0);
        const auto cross = sched::get_pod_v4_rows(gm.data(), v4, start, n, 1);
        assert(own.end - own.begin + cross.end - cross.begin == n);
        assert(std::min(own.end, cross.end) <= std::max(own.begin, cross.begin));
        assert(own.first_src_rank == 32 && cross.first_src_rank == 0);
        assert(expected[block] == (own.end == own.begin ? 1u : (cross.end == cross.begin ? 0u : layout::kPodUnionMixed)));
    }

    uint32_t end = 0;
    while (end < expected.size()) {
        const uint32_t begin = end++, traffic = expected[begin];
        while (end < expected.size() && expected[end] == traffic &&
               (traffic != layout::kPodUnionMixed || end - begin < layout::kNumCompletionMBlocks))
            ++end;
        for (uint32_t block = begin; block < end; ++block)
            *kV4Workspace.pod_v4_segments.get_ptr(gm.data(), block) = (traffic << 24) | end;
        for (uint32_t block = begin; block < end; ++block) {
            const uint32_t window_end = sched::combine_window_end<kV4Workspace, true>(
                gm.data(), block, expected.size(), 0);
            assert(window_end > block && window_end <= end);
            assert((sched::combine_window_end<kV4Workspace, true>(
                gm.data(), window_end - 1, expected.size(), 0) == window_end));
        }
    }
    test_task_order<kV4Workspace>(0, expected.size(), gm.data());
}

static void test_v5_lag() {
    constexpr uint32_t split = 12, total = 24;
    std::vector<uint8_t> gm(kV5Workspace.expert_src_m_stride.offset);
    *kV5Workspace.pod_v4_schedule_ready.get_ptr(gm.data()) = layout::kPodLagSchedule;
    for (uint32_t expert = 0; expert < kLocalExperts; ++expert) {
        auto* prefix = kV5Workspace.expert_src_m_end.get_ptr(gm.data(), expert * kConfig.src_m_end_gm_stride);
        for (uint32_t src = 0; src < kConfig.num_ranks; ++src)
            prefix[src] = (src + 1) * 16;
    }
    for (uint32_t block = 0; block < total; ++block)
        *kV5Workspace.pod_v4_segments.get_ptr(gm.data(), block) = block < split ? split : (1u << 24) | total;

    for (uint32_t rank : {0u, 32u}) {
        sched::ExpertCursor<kV5Workspace, true> cursor{.rank_idx = rank};
        for (uint32_t block = 0; block < total; ++block) {
            assert(cursor.advance_to(gm.data(), block) == layout::BLOCK_M);
            assert(cursor.local_expert_idx == block / 2 % kLocalExperts);
            assert(cursor.first_src_rank == ((rank / 32) ^ (block / split)) * 32);
        }
    }
    test_task_order<kV5Workspace>(split, total, gm.data());

    using layout::PodLagPhase;
    const std::array<std::array<uint32_t, 2>, 4> expected{{{split, split}, {total, 0}, {total, split}, {total, total}}};
    for (uint32_t phase = 0; phase < expected.size(); ++phase) {
        const auto limits = layout::get_pod_lag_limits(static_cast<PodLagPhase>(phase), split, total);
        assert(limits.pull == expected[phase][0] && limits.push == expected[phase][1]);
    }
}

int main() {
    test_v5_lag();
    for (uint32_t rank : {0u, 31u, 32u, 63u}) {
        test_source_groups<kWorkspace>(rank, false);
        test_source_groups<kWorkspace>(rank, true);
    }
    for (uint32_t rank : {0u, 15u, 16u, 31u}) {
        test_source_groups<kEP32Workspace>(rank, false);
        test_source_groups<kEP32Workspace>(rank, true);
    }
    for (const auto& [phase0, total] : {std::array{0u, 0u}, std::array{0u, 7u}, std::array{7u, 7u},
                                       std::array{1u, 2u}, std::array{12u, 24u}, std::array{27u, 54u}}) {
        test_task_order(phase0, total);
    }
    test_completion_windows();
    for (uint32_t bs : {32u, 256u, 512u, 1024u})
        test_v4_original_block_sizes(bs, false);
    test_v4_original_block_sizes(0, true);
}
