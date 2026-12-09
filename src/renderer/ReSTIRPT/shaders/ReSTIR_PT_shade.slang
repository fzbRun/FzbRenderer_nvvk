#ifndef RESTIR_PT_SHADE_SLANG
#define RESTIR_PT_SHADE_SLANG

#include "renderer/ReSTIRPT/ReSTIR_PTShaderio.h"

[[vk::push_constant]] ConstantBuffer<ReSTIR_PTPushConstant, ScalarDataLayout> pushConst;

// M0 skeleton, shade pass.  The real pass writes f(z) * W of the reservoir into the output image;
// until the initial pass produces a reservoir, the image comes from the PathTracingRenderer base
// (rendererInfo.xml maxDepth / useNEE), so shading has nothing to consume yet.
[numthreads(ReSTIR_PT_GroupSize, ReSTIR_PT_GroupSize, 1)]
[shader("compute")]
void shadeMain(uint2 threadIndex : SV_DispatchThreadID) {
    if (threadIndex.x >= uint(pushConst.screenWidth) || threadIndex.y >= uint(pushConst.screenHeight))
        return;
}

#endif
