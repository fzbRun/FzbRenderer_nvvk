#pragma once

#include <common/Shader/shaderStructType.h>

#ifdef __cplusplus
#include <cstddef>  // offsetof, only needed by the C++ half of this shared header
#endif

#ifndef FZBRENDERER_RESTIR_PT_SHADER_IO_H
#define FZBRENDERER_RESTIR_PT_SHADER_IO_H
NAMESPACE_SHADERIO_BEGIN()

// Compute tile size shared by all five ReSTIR_PT passes.
#define ReSTIR_PT_GroupSize 16
// Hard cap on <spatialNeighbors> (the spatial pass keeps its gathered candidates in a fixed array).
// M0 never uses it; the value is parsed and clamped on the C++ side already so the xml is stable.
#define ReSTIR_PT_MaxSpatialNeighbors 8

// ---------------------------------------------------------------------------------------------
// M0 skeleton reservoir.  This is deliberately NOT the final 96 B PTReservoir of the plan: the
// path-tree fields (lobe label, reconnection vertex, prefix length) are added in M0/M1 together
// with the pass that uses them.  Keeping the skeleton at 32 B now means the pipeline / descriptor
// plumbing can be exercised without pinning a layout that would have to change immediately.
// Scalar layout (GLSLForceScalarLayout = 1): float3 is 12 B / 4 B aligned, never 16 B.
// ---------------------------------------------------------------------------------------------
struct PTReservoir {
	float3 radiance;   //  0  L_o of the current sample (placeholder until the path tree lands)
	float  pHat;       // 12  target function value p_hat(y)
	float  weightSum;  // 16  sum_i w_i (streaming lane, NOT W)
	float  M;          // 20  candidate count (in pass) / confidence (across frames)
	uint   flags;      // 24  0 = invalid, 1 = has a usable sample
	uint   rngState;   // 28  seed that reproduces the canonical sample
};
CHECK_STRUCT_ALIGNMENT(PTReservoir)

// Push constant of the five ReSTIR_PT compute passes.  The base class has its own
// PathTracingPushConstant for the ray tracing pipeline; this one is only for our passes.
struct ReSTIR_PTPushConstant {
	int screenWidth;       //  0
	int screenHeight;      //  4
	int frameIndex;        //  8
	int maxFrameCount;     // 12
	int spp;               // 16
	int temporalReuse;     // 20
	int spatialNeighbors;  // 24
	int seedBase;          // 28
};
CHECK_STRUCT_ALIGNMENT(ReSTIR_PTPushConstant)

// The byte offsets above are the contract with Slang (scalar layout).  These compile time checks
// are the C++ half of the "write both sides in the same round" rule.
#ifdef __cplusplus
static_assert(sizeof(PTReservoir) == 32, "PTReservoir sizeof changed");
static_assert(offsetof(PTReservoir, radiance) == 0, "PTReservoir.radiance");
static_assert(offsetof(PTReservoir, pHat) == 12, "PTReservoir.pHat");
static_assert(offsetof(PTReservoir, weightSum) == 16, "PTReservoir.weightSum");
static_assert(offsetof(PTReservoir, M) == 20, "PTReservoir.M");
static_assert(offsetof(PTReservoir, flags) == 24, "PTReservoir.flags");
static_assert(offsetof(PTReservoir, rngState) == 28, "PTReservoir.rngState");

static_assert(sizeof(ReSTIR_PTPushConstant) == 32, "ReSTIR_PTPushConstant sizeof changed");
static_assert(offsetof(ReSTIR_PTPushConstant, screenWidth) == 0, "ReSTIR_PTPushConstant.screenWidth");
static_assert(offsetof(ReSTIR_PTPushConstant, screenHeight) == 4, "ReSTIR_PTPushConstant.screenHeight");
static_assert(offsetof(ReSTIR_PTPushConstant, frameIndex) == 8, "ReSTIR_PTPushConstant.frameIndex");
static_assert(offsetof(ReSTIR_PTPushConstant, maxFrameCount) == 12, "ReSTIR_PTPushConstant.maxFrameCount");
static_assert(offsetof(ReSTIR_PTPushConstant, spp) == 16, "ReSTIR_PTPushConstant.spp");
static_assert(offsetof(ReSTIR_PTPushConstant, temporalReuse) == 20, "ReSTIR_PTPushConstant.temporalReuse");
static_assert(offsetof(ReSTIR_PTPushConstant, spatialNeighbors) == 24, "ReSTIR_PTPushConstant.spatialNeighbors");
static_assert(offsetof(ReSTIR_PTPushConstant, seedBase) == 28, "ReSTIR_PTPushConstant.seedBase");
// Vulkan guarantees at least 128 B of push constant; this renderer must stay below 256 B.
static_assert(sizeof(ReSTIR_PTPushConstant) <= 256, "push constant exceeds 256 B");
#endif

NAMESPACE_SHADERIO_END()
#endif
