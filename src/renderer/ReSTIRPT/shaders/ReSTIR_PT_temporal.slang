#ifndef RESTIR_PT_TEMPORAL_SLANG
#define RESTIR_PT_TEMPORAL_SLANG

#include "renderer/ReSTIRPT/ReSTIR_PTShaderio.h"

[[vk::push_constant]] ConstantBuffer<ReSTIR_PTPushConstant, ScalarDataLayout> pushConst;

// M1 only.  Deliberately empty: temporal reuse is not implemented in M0.
[numthreads(ReSTIR_PT_GroupSize, ReSTIR_PT_GroupSize, 1)]
[shader("compute")]
void temporalMain(uint2 threadIndex : SV_DispatchThreadID) {
    if (threadIndex.x >= uint(pushConst.screenWidth) || threadIndex.y >= uint(pushConst.screenHeight))
        return;
}

#endif
