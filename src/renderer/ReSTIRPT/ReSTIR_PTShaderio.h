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

// Set 1 bindings of the ReSTIR_PT passes.  binding 0 must stay the TLAS because
// feature/PathTracing/shaders/pathTracingCommon.slang hardcodes it
// (DynamicSetBindingPoints_PT::eTlas_PT), and initial/shade include that header for RayQuery.
enum ReSTIR_PTSet1BindingPoints {
	eTlas_ReSTIR_PT      = 0,  // RaytracingAccelerationStructure (pathTracingCommon)
	eReservoir_ReSTIR_PT = 1,  // RWStructuredBuffer<PTReservoir>
};

// ---------------------------------------------------------------------------------------------
// M0 reservoir.  Deliberately NOT the final 96 B PTReservoir of the plan: the path-tree fields
// (lobe label, reconnection vertex, prefix length) are added in M0/M1 with the pass that uses them.
// Scalar layout (GLSLForceScalarLayout = 1): float3 is 12 B / 4 B aligned, never 16 B.
//
// Dump column order: SINGLE SOURCE is build/logs/restir_pt/compare_energy.py (docstring + parser,
// 16 columns, append-only).  Do not repeat the column list here; this comment only names the
// reservoir fields that feed it (radiance -> cols 6-8, pHat -> 10, weightSum -> 9, hitCount -> 11,
// hitPos -> 2-4, matIdx -> 5, pSource -> 15).
// ---------------------------------------------------------------------------------------------
struct PTReservoir {
	float3 radiance;   //  0  f(z): the canonical sample's contribution numerator (not / p_source)
	float  pHat;       // 12  target function value p_hat(y)
	float  weightSum;  // 16  sum_i w_i (streaming lane, NOT W); mode1 divisor is pHat
	float  M;          // 20  candidate count (in pass) / confidence (across frames)
	uint   hitCount;   // 24  BSDF rays of this pixel that hit an emissive body (dump only, not imaged)
	uint   rngState;   // 28  seed that reproduces the canonical sample
	float  pSource;    // 32  solid-angle pdf of the canonical sample (NEVER an area pdf; no extra cos/r^2)
	int    matIdx;     // 36  x1 (primary hit) material index; compare_energy.py uses it to mask the receiver
	float3 hitPos;     // 40  x1 world position; compare_energy.py rebuilds the closed form from it
	float  pad;        // 52  explicit padding: 56 B keeps sizeof % 8 == 0
};
CHECK_STRUCT_ALIGNMENT(PTReservoir)

// Push constant of the five ReSTIR_PT compute passes.  The base class has its own
// PathTracingPushConstant for the ray tracing pipeline; this one is only for our passes.
struct ReSTIR_PTPushConstant {
	int screenWidth;       //  0
	int screenHeight;      //  4
	int frameIndex;        //  8
	int maxFrameCount;     // 12
	int spp;               // 16  (kept for the future per-frame spp loop; no shader reads it yet)
	int temporalReuse;     // 20
	int spatialNeighbors;  // 24
	int seedBase;          // 28
	int mode;              // 32  0 = f / p_source (no reservoir), 1 = f * W
	int pad;               // 36  explicit padding: 40 B keeps sizeof % 8 == 0
	SceneInfo* sceneInfoAddress;  // 40  scene buffer address (same pattern as PathTracingPushConstant)
};                         // 48 B -- CHECK_STRUCT_ALIGNMENT is static_assert(sizeof % 8 == 0),
                           //        defined in src/common/Shader/nvvk/io_gltf.h:26
CHECK_STRUCT_ALIGNMENT(ReSTIR_PTPushConstant)

// The byte offsets above are the contract with Slang (scalar layout).  These compile time checks
// are the C++ half of the "write both sides in the same round" rule.
#ifdef __cplusplus
static_assert(sizeof(PTReservoir) == 56, "PTReservoir sizeof changed");
static_assert(offsetof(PTReservoir, radiance) == 0, "PTReservoir.radiance");
static_assert(offsetof(PTReservoir, pHat) == 12, "PTReservoir.pHat");
static_assert(offsetof(PTReservoir, weightSum) == 16, "PTReservoir.weightSum");
static_assert(offsetof(PTReservoir, M) == 20, "PTReservoir.M");
static_assert(offsetof(PTReservoir, hitCount) == 24, "PTReservoir.hitCount");
static_assert(offsetof(PTReservoir, rngState) == 28, "PTReservoir.rngState");
static_assert(offsetof(PTReservoir, pSource) == 32, "PTReservoir.pSource");
static_assert(offsetof(PTReservoir, matIdx) == 36, "PTReservoir.matIdx");
static_assert(offsetof(PTReservoir, hitPos) == 40, "PTReservoir.hitPos");
static_assert(offsetof(PTReservoir, pad) == 52, "PTReservoir.pad");

static_assert(sizeof(ReSTIR_PTPushConstant) == 48, "ReSTIR_PTPushConstant sizeof changed");
static_assert(offsetof(ReSTIR_PTPushConstant, screenWidth) == 0, "ReSTIR_PTPushConstant.screenWidth");
static_assert(offsetof(ReSTIR_PTPushConstant, screenHeight) == 4, "ReSTIR_PTPushConstant.screenHeight");
static_assert(offsetof(ReSTIR_PTPushConstant, frameIndex) == 8, "ReSTIR_PTPushConstant.frameIndex");
static_assert(offsetof(ReSTIR_PTPushConstant, maxFrameCount) == 12, "ReSTIR_PTPushConstant.maxFrameCount");
static_assert(offsetof(ReSTIR_PTPushConstant, spp) == 16, "ReSTIR_PTPushConstant.spp");
static_assert(offsetof(ReSTIR_PTPushConstant, temporalReuse) == 20, "ReSTIR_PTPushConstant.temporalReuse");
static_assert(offsetof(ReSTIR_PTPushConstant, spatialNeighbors) == 24, "ReSTIR_PTPushConstant.spatialNeighbors");
static_assert(offsetof(ReSTIR_PTPushConstant, seedBase) == 28, "ReSTIR_PTPushConstant.seedBase");
static_assert(offsetof(ReSTIR_PTPushConstant, mode) == 32, "ReSTIR_PTPushConstant.mode");
static_assert(offsetof(ReSTIR_PTPushConstant, pad) == 36, "ReSTIR_PTPushConstant.pad");
static_assert(offsetof(ReSTIR_PTPushConstant, sceneInfoAddress) == 40, "ReSTIR_PTPushConstant.sceneInfoAddress");
// Vulkan guarantees at least 128 B of push constant; this renderer must stay below 256 B.
static_assert(sizeof(ReSTIR_PTPushConstant) <= 256, "push constant exceeds 256 B");
#endif

NAMESPACE_SHADERIO_END()
#endif
