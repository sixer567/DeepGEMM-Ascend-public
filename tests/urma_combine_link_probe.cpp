#include <cstdint>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hcomm/hcomm_res.h>

// Inspect the same graph layer as UrmaChannels. No registration, QP or data transfer here.
extern "C" int ds_urma_links(const char* name, uint32_t rank, uint32_t world,
                            uint32_t* layer_index, uint32_t* ctp, uint32_t* ubmem) {
    HcclComm comm = nullptr;
    if (const auto rc = HcclCommGetHandleWithName(name, &comm); rc != HCCL_SUCCESS)
        return static_cast<int>(rc);
    uint32_t* layers = nullptr;
    uint32_t count = 0;
    if (const auto rc = HcclRankGraphGetLayers(comm, &layers, &count); rc != HCCL_SUCCESS)
        return static_cast<int>(rc);
    if (count < 2 || layers == nullptr)
        return -1;
    *layer_index = layers[1];
    for (uint32_t peer = 0; peer < world; ++peer) {
        ctp[peer] = ubmem[peer] = 0;
        if (peer == rank)
            continue;
        CommLink* links = nullptr;
        uint32_t num_links = 0;
        if (const auto rc = HcclRankGraphGetLinks(comm, *layer_index, rank, peer, &links, &num_links);
            rc != HCCL_SUCCESS)
            return static_cast<int>(rc);
        for (uint32_t link = 0; link < num_links; ++link) {
            const auto protocol = links[link].linkAttr.linkProtocol;
            ctp[peer] += protocol == COMM_PROTOCOL_UBC_CTP;
            ubmem[peer] += protocol == COMM_PROTOCOL_UB_MEM;
        }
    }
    return 0;
}
