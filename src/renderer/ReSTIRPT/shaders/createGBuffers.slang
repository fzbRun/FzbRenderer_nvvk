#ifndef RESTIR_PT_CREATE_GBUFFERS_SLANG
#define RESTIR_PT_CREATE_GBUFFERS_SLANG

#include "renderer/ReSTIRPT/ReSTIR_PTShaderio.h"

[[vk::push_constant]] ConstantBuffer<ReSTIR_PTPushConstant, ScalarDataLayout> pushConst;

// M0 skeleton.  The velocity / depth prepass is reused from the GI2 createGBuffers pass when the
// first real pass lands; for now the entry point only exists so the renderer compiles and links it.
[numthreads(ReSTIR_PT_GroupSize, ReSTIR_PT_GroupSize, 1)]
[shader("compute")]
void createGBuffersMain(uint2 threadIndex : SV_DispatchThreadID) {
    if (threadIndex.x >= uint(pushConst.screenWidth) || threadIndex.y >= uint(pushConst.screenHeight))
        return;
}

#endif
