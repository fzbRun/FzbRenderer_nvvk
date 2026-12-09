#ifndef RESTIR_PT_SHADE_SLANG
#define RESTIR_PT_SHADE_SLANG

// M0 shade pass: outImage = f(z) * W (mode 1, production) or f(z) / p_source (mode 0, A/B control).
// No NEE / directLight term may be added here: the M0 estimator is the pure BSDF-sampled direct term
// that initial already resolved into the reservoir.  Progressive accumulation follows the base path
// tracer (pathTracingNEEShaders.slang raygen): frame 0 overwrites, frame N>0 lerps with a = 1/(N+1),
// only while maxFrameCount > 1 (1 = the per-frame replace / 1 spp switch).
#include "feature/PathTracing/shaders/pathTracingCommon.slang"
#include "renderer/ReSTIRPT/ReSTIR_PTShaderio.h"

[[vk::push_constant]] ConstantBuffer<ReSTIR_PTPushConstant, ScalarDataLayout> pushConst;
// set 1: binding 0 is the TLAS declared by pathTracingCommon (hardcoded there), binding 1 is ours.
[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoir_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirBuffer;

[numthreads(ReSTIR_PT_GroupSize, ReSTIR_PT_GroupSize, 1)]
[shader("compute")]
void shadeMain(uint2 threadIndex : SV_DispatchThreadID) {
    if (threadIndex.x >= uint(pushConst.screenWidth) || threadIndex.y >= uint(pushConst.screenHeight))
        return;

    const int2 pixel = int2(threadIndex);
    const uint index = threadIndex.y * uint(pushConst.screenWidth) + threadIndex.x;
    const PTReservoir r = reservoirBuffer[index];

    float3 color = float3(0.0f);
    if (pushConst.mode == 1) {
        // M0 has one canonical sample: W = weightSum / pHat = 1 / p_source.
        const float W = r.pHat > 0.0f ? r.weightSum / r.pHat : 0.0f;
        color = r.radiance * W;
    }
    else {
        // mode 0 does not go through the reservoir: f / p_source (same sample, same seed).
        color = r.pSource > 0.0f ? r.radiance / r.pSource : float3(0.0f);
    }
    if (any(isnan(color)) || any(isinf(color))) color = float3(0.0f);

    if (pushConst.maxFrameCount > 1 && pushConst.frameIndex > 0) {
        const float a = 1.0f / float(pushConst.frameIndex + 1);
        const float3 oldColor = outImage[pixel].xyz;
        outImage[pixel] = float4(lerp(oldColor, color, a), 1.0f);
    }
    else {
        outImage[pixel] = float4(color, 1.0f);
    }
}

#endif
