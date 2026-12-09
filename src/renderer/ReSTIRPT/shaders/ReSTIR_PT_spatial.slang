#ifndef RESTIR_PT_SPATIAL_SLANG
#define RESTIR_PT_SPATIAL_SLANG

#include "renderer/ReSTIRPT/ReSTIR_PTShaderio.h"

[[vk::push_constant]] ConstantBuffer<ReSTIR_PTPushConstant, ScalarDataLayout> pushConst;

// M2 neighbour table, ported from ReSTIR_GI2's getNeighborOffset (ReSTIR_GI2_spatial.slang:59-70) with
// ONE deliberate difference, reason first:
//   * GI2 generates 8192 offsets on the CPU from the R2/g plastic-number sequence, scales them by
//     <spatialRadius> (1..127), disk-clips them and packs int8 pairs into a 16 KiB buffer, so the
//     spatial pass can pick a random start and march a large radius.
//   * ReSTIR_PT is limited to ReSTIR_PT_MaxSpatialNeighbors = 8 (ReSTIR_PTShaderio.h:17) and its
//     fixture needs a 1-2 px radius only, so the table below is the fixed 8-neighbour ring.  That
//     keeps the descriptor layout untouched (no new binding = no risk to the frozen M1-A output) and
//     still gives M2 the exact same *contract*: getNeighborOffset(i) returns a non-self integer
//     offset, i in [0, ReSTIR_PT_NeighborOffsetCount).  If M2 ever needs a radius-scaled random table,
//     port createNeighborOffsets() verbatim (ReSTIR_GI2.cpp:1346-1424) and delete this array.
#define ReSTIR_PT_NeighborOffsetCount 8
static const int2 kReSTIRPTNeighborOffsets[ReSTIR_PT_NeighborOffsetCount] = {
    int2(-1, 0),  int2(1, 0),  int2(0, -1), int2(0, 1),
    int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1),
};

int2 getNeighborOffset(uint index) {
    return kReSTIRPTNeighborOffsets[index % ReSTIR_PT_NeighborOffsetCount];
}

// M2 only.  Deliberately empty: spatial reuse is not implemented in M0/M1-A.
[numthreads(ReSTIR_PT_GroupSize, ReSTIR_PT_GroupSize, 1)]
[shader("compute")]
void spatialMain(uint2 threadIndex : SV_DispatchThreadID) {
    if (threadIndex.x >= uint(pushConst.screenWidth) || threadIndex.y >= uint(pushConst.screenHeight))
        return;
}

#endif
