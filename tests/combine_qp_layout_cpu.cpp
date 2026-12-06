#include <deep_gemm/comm/combine_qp_layout.hpp>

#include <array>
#include <cassert>
#include <numeric>

using namespace deep_gemm;
using namespace deep_gemm::urma;

static void test_lanes_and_tables() {
    for (const uint32_t world : {8u, 16u, 32u, 64u}) {
        const uint32_t lanes = combine_num_lanes(world);
        assert(lanes == (world == 32 || world == 64 ? 2u : 1u));
        for (uint32_t rank = 0; rank < world; ++rank) {
            uint32_t two_port = 0;
            for (uint32_t core = 0; core < kNumAICores; ++core) {
                const uint32_t lane = combine_lane(core, rank, world);
                assert(lane < lanes);
                two_port += lane == 1;
                const uint32_t base = combine_lane_table_offset(lane, kNumAICores, world);
                assert(base == lane * (32 + world));
                assert(base + core < base + 32);
                for (uint32_t peer = 0; peer < world; ++peer) {
                    const uint32_t peer_slot = base + kNumAICores + peer;
                    assert(peer_slot >= base + 32);
                    assert(peer_slot < (lane + 1) * (32 + world));
                }
            }
            assert(two_port == (lanes == 2 ? 8u : 0u));
        }
        if (lanes == 2)
            for (uint32_t core = 0; core < kNumAICores; ++core)
                for (uint32_t host = 0; host < world / 8; ++host) {
                    uint32_t two_port = 0;
                    for (uint32_t rank = host * 8; rank < host * 8 + 8; ++rank)
                        two_port += combine_lane(core, rank, world) == 1;
                    assert(two_port == 2);
                }
    }
}

// The two previously analysed balanced cases retain the same row ownership.
static void test_balanced_rows(uint32_t world, uint32_t tokens) {
    const uint32_t source_rows = tokens * 6 / 384;
    const uint32_t expert_rows = source_rows * world;
    uint32_t stride = (expert_rows + world - 1) / world;
    while (std::gcd(stride, expert_rows) != 1)
        ++stride;
    for (uint32_t rank = 0; rank < world; ++rank) {
        std::array<std::array<uint32_t, 2>, 64> sent{};
        for (uint32_t begin = 0; begin < expert_rows; begin += 256) {
            std::array<uint32_t, 256> deliveries{};
            for (uint32_t core = 0; core < kNumAICores; ++core)
                for (uint32_t row = core; row < 256; row += kNumAICores) {
                    ++deliveries[row];
                    const uint32_t peer = ((begin + row) * stride % expert_rows) / source_rows;
                    if (peer / 8 != rank / 8)
                        ++sent[peer][combine_lane(core, rank, world)];
                }
            for (const auto count : deliveries)
                assert(count == 1);
        }
        for (uint32_t peer = 0; peer < world; ++peer)
            if (peer / 8 == rank / 8) {
                assert(sent[peer][0] == 0 && sent[peer][1] == 0);
            } else {
                assert(sent[peer][1] == source_rows / 4);
                assert(sent[peer][0] == source_rows * 3 / 4);
            }
    }
}

int main() {
    test_lanes_and_tables();
    test_balanced_rows(32, 1024);
    test_balanced_rows(64, 256);
}
