#pragma once
#include <cstdint>

namespace AscendC {
constexpr uint32_t HCOMM_URMA_DEFAULT_QP_IDX = 0;
struct UbMemInfo { uint32_t tokenId; uint64_t tokenValue; };
struct RmaProtection { struct { UbMemInfo ub; } memInfo; };
struct RmaBuffer { uint64_t addr; uint64_t size; RmaProtection protectionInfo; };
struct RemoteBufferEntry { struct { RmaBuffer rma; } bufferInfo; };
struct UbJfsContext {
    uint64_t sqVa, headAddr, dbVa, tailAddr;
    uint32_t sqDepth, wqeSize, tpID;
    uint8_t remoteEID[16];
};
struct UbJfcContext {
    uint64_t scqVa, tailAddr, dbVa;
    uint32_t cqDepth, cqeSize;
};
struct SqContextEntry { struct { UbJfsContext ubJfs; } contextInfo; };
struct CqContextEntry { struct { UbJfcContext ubJfc; } contextInfo; };
struct ChannelEntity {
    uint32_t sqNum, cqNum, remoteBufferNum;
    SqContextEntry sqContextAddr[1];
    CqContextEntry cqContextAddr[1];
    RemoteBufferEntry remoteBufferAddr[1];
};
} // namespace AscendC
