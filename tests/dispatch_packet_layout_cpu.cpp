#include <deep_gemm/layout/mega_moe.hpp>

#include <cassert>
#include <vector>

namespace layout = deep_gemm::mega_moe::layout;

static void check_layout(const layout::Workspace& workspace) {
    const auto& config = workspace.config;
    const uint32_t raw_bytes = config.hidden + config.num_input_sf_pairs * sizeof(int16_t);
    const uint32_t encoded_bytes = layout::dispatch_token_bytes(config.hidden);
    assert(workspace.dispatch_token_stride % 512 == 0);
    assert(encoded_bytes <= workspace.dispatch_token_stride);
    assert(workspace.dispatch_packet_bytes == 16 * workspace.dispatch_token_stride);
    assert(layout::dispatch_zc_sf_offset(config.hidden) % 512 == 0);
    const auto sf = layout::dispatch_zc_sf_offset(workspace.dispatch_storage.hidden);
    assert(sf + layout::dispatch_sf_meta_bytes(config.hidden, layout::kDispatchChunkRows) <= workspace.dispatch_packet_bytes);
    for (uint32_t n = 1; n <= layout::kDispatchChunkRows; ++n) {
        const auto tail = sf + n * layout::dispatch_zc_sf_stride(config.hidden);
        assert(tail + n * sizeof(uint64_t) == sf + layout::dispatch_sf_meta_bytes(config.hidden, n));
    }
    assert(workspace.dispatch_chunk_ready.offset % 512 == 0);
    assert(workspace.dispatch_chunk_ready.offset + workspace.dispatch_packet_count * deep_gemm::kL2SectorBytes <=
           workspace.dispatch_send.offset);
    for (uint32_t rows = 1; rows <= layout::kDispatchChunkRows; ++rows) {
        for (uint32_t row = 0; row < rows; ++row) {
            const uint64_t token = row * uint64_t{workspace.dispatch_token_stride};
            assert((workspace.dispatch_send.offset + token) % 512 == 0);
            assert((workspace.dispatch_inbox.offset + token) % 512 == 0);
            assert(token + encoded_bytes <= workspace.dispatch_packet_bytes);
            for (uint32_t byte = 0; byte < raw_bytes; ++byte) {
                const uint32_t offset = layout::dispatch_payload_offset(byte);
                assert(offset < encoded_bytes && offset % 512 < 480);
            }
        }
    }
    // Packet slots cannot alias the next packet's token slots.
    assert(workspace.dispatch_send.offset + workspace.dispatch_packet_count * workspace.dispatch_packet_bytes <=
           workspace.dispatch_inbox.offset);
    assert(workspace.dispatch_inbox.offset + workspace.dispatch_packet_count * workspace.dispatch_packet_bytes <=
           workspace.num_aligned_bytes);
}

static void check_compact_sources(const layout::Workspace& workspace) {
    const auto& config = workspace.config;
    const uint32_t local = config.num_experts / config.num_ranks;
    const uint32_t samples[] = {0, 1, 15, 16, 17, config.num_max_tokens_per_rank};
    for (uint32_t source = 0; source < config.num_ranks; ++source) {
        uint64_t prefix = 0;
        for (uint32_t expert = 0; expert < local; ++expert) {
            uint32_t rows = samples[(source + expert) % 6];
            if (rows > config.num_max_tokens_per_rank) rows = config.num_max_tokens_per_rank;
            const uint32_t chunks = layout::dispatch_chunk_count(rows);
            for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
                const uint64_t packet = source * workspace.dispatch_packets_per_source + prefix + chunk;
                assert(packet < (source + 1) * workspace.dispatch_packets_per_source);
                const uint32_t remaining = rows - chunk * layout::kDispatchChunkRows;
                const uint32_t valid = remaining < layout::kDispatchChunkRows ? remaining : layout::kDispatchChunkRows;
                const uint64_t token = workspace.dispatch_inbox.offset + packet * workspace.dispatch_packet_bytes;
                assert(token % 512 == 0);
                assert(token + (valid - 1) * workspace.dispatch_token_stride +
                       layout::dispatch_token_bytes(config.hidden) <= token + workspace.dispatch_packet_bytes);
            }
            prefix += chunks;
        }
        assert(prefix <= workspace.dispatch_packets_per_source);
        // Even the maximally skewed permitted per-expert counts fit the root stride.
        assert(uint64_t{local} * layout::dispatch_chunk_count(config.num_max_tokens_per_rank) <= workspace.dispatch_packets_per_source);
    }
}

static void check_metadata_owner_ranges(uint32_t ranks, uint32_t experts) {
    const uint32_t local = experts / ranks;
    uint32_t owners = (experts + 31) / 32;
    if (owners < ranks) owners = ranks;
    if (owners > 32) owners = 32;
    std::vector<uint32_t> counts(experts);
    for (uint32_t expert = 0; expert < experts; ++expert)
        counts[expert] = (expert * 19) % 34;  // Includes zero and partial/multiple packets.
    for (uint32_t owner = 0; owner < owners; ++owner) {
        const uint32_t begin = owner * experts / owners, end = (owner + 1) * experts / owners;
        const uint32_t counted_begin = layout::dispatch_count_begin(begin, local);
        const uint32_t counted_end = layout::dispatch_count_end(end, local);
        for (uint32_t expert = begin; expert < end; ++expert) {
            const uint32_t peer_begin = expert / local * local;
            assert(counted_begin <= peer_begin and expert < counted_end);
            uint32_t prefix = 0;
            for (uint32_t previous = peer_begin; previous < expert; ++previous)
                prefix += layout::dispatch_chunk_count(counts[previous]);
            assert(prefix + layout::dispatch_chunk_count(counts[expert]) <= local * layout::dispatch_chunk_count(33));
        }
    }
}

// Model individual 64-bit flag arrivals. A token must stay unavailable even
// when the last unit arrives first or just one word still belongs to an old epoch.
static void check_flags(uint32_t hidden) {
    const uint32_t units = layout::dispatch_token_units(hidden);
    const uint32_t raw_bytes = hidden + hidden / 64 * 2;
    std::vector<uint8_t> raw(raw_bytes), wire(layout::dispatch_token_bytes(hidden), 0);
    for (uint32_t i = 0; i < raw_bytes; ++i) {
        raw[i] = (i * 17 + i / 251) & 255;
        wire[layout::dispatch_payload_offset(i)] = raw[i];
    }
    for (uint32_t i = 0; i < raw_bytes; ++i)
        assert(wire[layout::dispatch_payload_offset(i)] == raw[i]);
    std::vector<uint64_t> flags(units * 4, 5);
    const uint64_t epoch = (uint64_t{1} << 32) + 7; // Full epoch, not bank parity or low 32 bits.
    assert(not layout::dispatch_flags_ready(flags.data(), units, epoch));
    for (uint32_t i = flags.size(); i-- > 0;) {
        assert(not layout::dispatch_flags_ready(flags.data(), units, epoch));
        flags[i] = epoch;
    }
    assert(layout::dispatch_flags_ready(flags.data(), units, epoch));
    for (uint32_t i = 0; i < flags.size(); ++i) {
        flags[i] = epoch - 2; // Same bank, old generation.
        assert(not layout::dispatch_flags_ready(flags.data(), units, epoch));
        flags[i] = epoch;
    }
}

int main() {
    assert(layout::dispatch_token_units(5120) == 11);
    assert(layout::dispatch_token_bytes(5120) == 5632);
    assert(layout::dispatch_payload_offset(479) == 479);
    assert(layout::dispatch_payload_offset(480) == 512);
    assert(layout::dispatch_payload_offset(5119) == 5439);
    assert(layout::dispatch_payload_offset(5120) == 5440); // SF starts after 320B X in unit 10.
    assert(layout::dispatch_payload_offset(5279) == 5599);
    // All supported hidden multiples, including padded scale tails.
    for (uint32_t hidden : {512u, 1024u, 1536u, 5120u, 7168u, 8192u})
        check_flags(hidden);
    // Local-expert-major bulk assignment covers every packet exactly once,
    // including later chunks of the two warm experts and zero/partial tails.
    for (uint32_t ranks : {8u, 16u, 32u, 64u}) {
        for (uint32_t experts : {ranks, 384u}) {
            const uint32_t local = experts / ranks;
            std::vector<uint32_t> owners(experts), packets(experts);
            for (uint32_t core = 0; core < 32; ++core) {
                for (uint32_t index = core; index < experts; index += 32) {
                    const uint32_t expert = layout::dispatch_urma_expert(index, ranks, local);
                    assert(expert < experts);
                    assert(expert % local == index / ranks);
                    ++owners[expert];
                    const uint32_t rows = (expert * 19) % 34;
                    for (uint32_t chunk = 0; chunk < layout::dispatch_chunk_count(rows); ++chunk)
                        if (not layout::dispatch_mte_prefix(expert % local, chunk))
                            ++packets[expert];
                }
            }
            for (uint32_t expert = 0; expert < experts; ++expert) {
                const uint32_t rows = (expert * 19) % 34;
                const uint32_t chunks = layout::dispatch_chunk_count(rows);
                assert(owners[expert] == 1);
                assert(packets[expert] == chunks - (rows > 0 and layout::dispatch_mte_prefix(expert % local, 0)));
            }
        }
    }
    // Every warm packet has one owner; EP16 spreads the remote prefix to
    // sixteen cores instead of giving eight cores two packets apiece.
    for (uint32_t ranks : {8u, 16u, 32u, 64u}) {
        for (uint32_t experts : {ranks, 384u}) {
            const uint32_t local = experts / ranks, warm = local < 2 ? local : 2;
            bool seen[384]{};
            uint32_t packets_per_core[32]{};
            for (uint32_t index = 0; index < ranks * warm; ++index) {
                const uint32_t expert = layout::dispatch_mte_expert(index, local);
                assert(expert < experts and not seen[expert]);
                assert(layout::dispatch_mte_prefix(expert % local, 0));
                seen[expert] = true;
                if (expert / local >= 8) ++packets_per_core[index % 32];
            }
            for (uint32_t expert = 0; expert < experts; ++expert)
                assert(seen[expert] == layout::dispatch_mte_prefix(expert % local, 0));
            if (ranks == 16)
                for (auto count : packets_per_core) assert(count <= 1);
        }
    }
    // Two warm experts per remote peer; never turn later chunks into MTE.
    for (uint32_t ranks : {8u, 16u, 32u, 64u}) {
        check_metadata_owner_ranges(ranks, 384);
        const layout::Workspace packet_layout{{ranks, 384, 1, 1024, 6, 5120, 2304}, 0, true};
        check_layout(packet_layout);
        check_compact_sources(packet_layout);
        const uint32_t local_experts = 384 / ranks;
        uint32_t mte = 0, urma = 0;
        for (uint32_t expert = 8 * local_experts; expert < 384; ++expert) {
            if (layout::dispatch_mte_prefix(expert % local_experts, 0)) ++mte;
            else ++urma;
            assert(not layout::dispatch_mte_prefix(expert % local_experts, 1));
        }
        assert(mte == (ranks - 8) * 2);
        assert(mte + urma == (ranks - 8) * local_experts);
    }
    const layout::Workspace root{{16, 384, 1, 1024, 6, 5120, 2304}, 0, true};
    const layout::Workspace view{{16, 384, 1, 128, 6, 5120, 2304}, root.num_max_progress_blocks,
                                  true, root.dispatch_storage};
    const layout::Workspace smaller_shape{{16, 128, 1, 128, 6, 512, 512}, root.num_max_progress_blocks,
                                           true, root.dispatch_storage};
    const layout::Workspace small{{8, 384, 1, 17, 6, 512, 512}, 0, true};
    const layout::Workspace disabled{{16, 384, 1, 1024, 6, 5120, 2304}};
    for (const auto* workspace : {&root, &view, &smaller_shape, &small})
        { check_layout(*workspace); check_compact_sources(*workspace); }
    assert(root.dispatch_inbox.offset == view.dispatch_inbox.offset);
    assert(root.dispatch_packet_bytes == view.dispatch_packet_bytes);
    assert(root.dispatch_token_stride == smaller_shape.dispatch_token_stride);
    assert(root.dispatch_packets_per_source == smaller_shape.dispatch_packets_per_source);
    assert(root.dispatch_inbox.offset == smaller_shape.dispatch_inbox.offset);
    assert(root.dispatch_source_packet_prefix.offset == smaller_shape.dispatch_source_packet_prefix.offset);
    assert(root.dispatch_inbox_packet_prefix.offset == smaller_shape.dispatch_inbox_packet_prefix.offset);
    assert(root.dispatch_chunk_ready.offset == smaller_shape.dispatch_chunk_ready.offset);
    assert(root.dispatch_inbox_packet_prefix.offset + 2 * root.dispatch_storage.experts * sizeof(uint32_t) <= root.dispatch_chunk_ready.offset);
    assert(layout::dispatch_chunk_wqe_count(4) == 6);
    assert(layout::dispatch_chunk_wqe_count(layout::kDispatchChunkRows) == layout::kDispatchChunkRows + 2);
    check_metadata_owner_ranges(8, 16);
    assert(disabled.dispatch_packet_count == 0);
    // The disabled path reserves no Dispatch storage.
    assert(disabled.dispatch_next_offset == disabled.next_offset);

}
