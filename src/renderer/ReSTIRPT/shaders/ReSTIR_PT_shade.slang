#ifndef RESTIR_PT_SHADE_SLANG
#define RESTIR_PT_SHADE_SLANG

// M0 / S1c: dispatch proof only.  The pass binds the base class' set 0 (textures + outImage) with
// the base pipeline layout, so no new descriptor set / buffer is created here yet; the reservoir
// SSBO and its own set arrive with S1d.  Writing 0 makes the first dispatched image black, which is
// exactly what S1c asserts (meanLum == 0).
#include "feature/PathTracing/shaders/pathTracingCommon.slang"
#include "renderer/ReSTIRPT/ReSTIR_PTShaderio.h"

[numthreads(ReSTIR_PT_GroupSize, ReSTIR_PT_GroupSize, 1)]
[shader("compute")]
void shadeMain(uint2 threadIndex : SV_DispatchThreadID) {
    outImage[int2(threadIndex)] = float4(0.0, 0.0, 0.0, 1.0);
}

#endif
