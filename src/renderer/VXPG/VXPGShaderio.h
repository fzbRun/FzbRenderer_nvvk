#pragma once

#include <common/Shader/shaderStructType.h>

#ifndef FZBRENDERER_VXPG_SHADER_IO_H
#define FZBRENDERER_VXPG_SHADER_IO_H

// Per-depth Gate 2b diagnostics. Depth index d means the transition
// x_(d+2) -> x_(d+3): d=0 is second bounce x2->x3, d=1 x3->x4, ...
// The buffer is reset before every integrator pass; all fields are uint counters.
#define VXPG_DIAG_DEPTH_COUNT 8
#define VXPG_DIAG_FIELDS 21
#define VXPG_DIAG_TOTAL 0
#define VXPG_DIAG_BSDF_CHOSEN 1
#define VXPG_DIAG_GUIDE_CHOSEN 2
#define VXPG_DIAG_GUIDE_ACCEPT 3
#define VXPG_DIAG_GUIDE_INVALID 4
#define VXPG_DIAG_GUIDE_SAME_VOXEL 5
#define VXPG_DIAG_GUIDE_OTHER_INVALID 6
#define VXPG_DIAG_GUIDE_MISS 7
#define VXPG_DIAG_GUIDE_OUTSIDE_VOXEL 8
#define VXPG_DIAG_GUIDE_BSDF_ZERO 9
#define VXPG_DIAG_BSDF_HIT_ACCEPT 10
#define VXPG_DIAG_BSDF_MISS 11
#define VXPG_DIAG_BSDF_INVALID 12
#define VXPG_DIAG_DELTA_ONLY 13
#define VXPG_DIAG_PLAIN_FALLBACK 14
#define VXPG_DIAG_PDF_CHECKED 15
#define VXPG_DIAG_PDF_MISMATCH 16
#define VXPG_DIAG_PDF_MAX_ERR_PPM 17
#define VXPG_DIAG_PDF_ZERO_DENOM 18
#define VXPG_DIAG_BSDF_PG_POSITIVE 19
#define VXPG_DIAG_REACHED 20

NAMESPACE_SHADERIO_BEGIN()

//------------------------------------------------------------------------------------------
// VXPG (voxel path guiding) port of SIByLEngine2023 "VXGuiding".
//
// The port keeps the reference data flow:
//   light injection (VPLs of the 1st indirect vertex) -> per voxel irradiance
//   geometry injection                              -> per voxel sub-voxel surface AABB
//   compact voxels                                  -> compact list + inverse index
//   superpixel clustering (gSLICr style)            -> spixel index + 4 fuzzy neighbours
//   light tree over the compact voxels              -> per voxel power hierarchy
//   per superpixel cluster importance (top level)   -> region dependent distribution
//   guide sampling + BSDF sampling with MIS         -> "Guide + BSDF" (sample mode 4)
//
// The faithful-implementation revision (2026-12-26) is documented in README.md and
// VXPG-faithful-implementation-log.md next to this file. All lit voxels are compacted
// without a semantic cap, KMPP clusters occupy exact subtrees of a perfect balanced power
// tree, the fallback rewrites every cluster label, ideal mirror/glass MIS is delta-safe,
// static geometry bounds are cached, and x2->x3 is guided by the global power tree.
//------------------------------------------------------------------------------------------

#define VXPG_CLUSTER_COUNT 32                 // clusters per superpixel (top level tree leaves)
#define VXPG_TOP_LEVEL_STRIDE 64              // floats per superpixel in the top level tree
#define VXPG_TOP_LEVEL_LEAF_OFFSET 32         // leaf i lives at [offset + 32 + i]
#define VXPG_MAX_VOXEL_RESOLUTION 128
#define VXPG_REP_SP_COUNT 128        // stratified jittered representative shading points (paper 5.2)
#define VXPG_SIGNATURE_WORDS 4       // 128 bit visibility signature
#define VXPG_THREADGROUP_SIZE_X 16
#define VXPG_THREADGROUP_SIZE_Y 16
#define VXPG_CLEAR_THREADGROUP_SIZE 512
#define VXPG_TREE_THREADGROUP_SIZE 256
#define VXPG_IRRADIANCE_SCALE 100.0f          // same packing as the reference (uint(irr*100))

// Sample mode. Only mode 4 of the reference ("Guide + BSDF") is implemented.
enum class VXPG_SampleMode : int
{
	eGuidePlusBsdf = 4,
};

// Sample mode 4 uses a two technique MIS. 0 = balance heuristic, 1 = power heuristic.
enum class VXPG_MisMode : int
{
	eOneSample = 0,
	eBalance = 1,
	ePower = 2,
};

// Superpixel visibility mode of the reference ("Spixel" / "Fuzzy Spixel").
enum class VXPG_VisibilityMode : int
{
	eSpixel = 0,
	eFuzzySpixel = 1,
};

// One record per pixel. Filled by the VBuffer pass, extended by the light injection pass.
struct VXPGPixelData
{
	float4 position;       // xyz: primary hit position, w: 1 if valid, 0 otherwise
	float4 normalMaterial; // xyz: shading normal,   w: asfloat(material index)
	float4 vplPos;         // xyz: injected VPL position (1st indirect vertex), w unused (0)
	uint4  info;           // x: superpixel id, y: primary voxel flat id, z: VPL voxel flat id, w: flags
	float4 texCoordsIsExt; // xy: texture coordinates, z: hasTexture w: 1 if ext, 0 otherwise
	float4 vplNormal;      // xyz: injected VPL surface normal (facing side is preserved), w unused
};

// Light tree node. Internal nodes are [0, numVoxels-1), leaves [numVoxels-1, 2*numVoxels-1).
// The reference stores the AABB in the node as well; only the traversal weight is used by the
// intensity-only traversal, so the port keeps the node minimal.
// SLIC cluster accumulators (kept apart from VXPGSpixelInfo, which holds the *means*: mixing the
// two in one buffer made every iteration divide the running sums again and collapsed the centres).
struct VXPGSpixelAccum
{
	float4 posSum;      // xyz sum of positions, w = sample count
	float4 normalSum;   // xyz sum of normals
	float2 xySum;       // sum of pixel coordinates
	uint2  pad;
};

struct VXPGTreeNode
{
	float intensity;   // leaf: importance of the voxel, internal: sum of the children
	uint  flag;        // leaf: cluster id (0xffffffff = mixed), used as merge lock in treeMerge
	uint  parentIdx;   // 0xffffffff for the root
	uint  leftIdx;     // 0xffffffff for leaves
	uint  rightIdx;    // 0xffffffff for leaves
	uint  voxelSlot;   // leaf: morgon ordered voxel slot, 0xffffffff for internal nodes
};

// Superpixel centre record (same role as gSLICr's "spixel_info").
struct VXPGSpixelInfo
{
	float4 pos;        // shading position of the centre
	float4 normal;     // shading normal of the centre
	float2 center;     // pixel coordinate of the centre
	int    noPixels;   // unused by the port (kept for layout parity)
	int    id;         // spixel flat id
};

// Compact per pixel record for the SLIC passes: they only need the shading position, the normal
// and the validity flag, so they read 32 bytes here instead of the 80 byte VXPGPixelData.
struct VXPGPixelCompact
{
	float4 posValid;   // xyz: shading position, w: 1 when the pixel has a valid primary hit
	float4 normal;     // xyz: shading normal (w unused)
};

struct VXPGGlobalInfo
{
	DispatchIndirectCommand cmd;     // 12 bytes: x/y/z group counts for vkCmdDispatchIndirect
	uint32_t               padding0; // explicit: puts globalMean at offset 16 in both layouts
	float3                 globalMean;   // xyz: sum of the lit voxel centres (divided by litCount)
	uint32_t               padding1;     // keeps the size a multiple of 16
};

// Push constants shared by every VXPG pass. Kept 16 byte friendly: a float3 is always
// followed by a float so that the C++ and the Slang (ScalarDataLayout) layout agree.
struct VXPGPushConstant
{
	int frameIndex;
	int maxFrameCount;
	int spp;
	int maxDepth;

	int voxelResolution;    // N, the cubic voxel grid resolution
	int spixelSize;         // S, superpixel edge length in pixels
	int spixelCount;        // ceil(W/S) * ceil(H/S)
	int clusterCount;       // VXPG_CLUSTER_COUNT

	int mode;               // VXPG_SampleMode (4 = guide + bsdf)
	int misMode;            // VXPG_MisMode
	int visibilityMode;     // VXPG_VisibilityMode

	int instanceIndex;      // geometry injection: current instance
	int triangleCount;      // geometry injection: triangles of the current instance
	int maxTreeLevel;       // log2(N)
	int flags;              // bit0: guide sampling enabled, bit1: fuzzy spixel

	float fireflyClamp;      // clamp for the indirect contributions, 0 = disabled
	float time;
	int randomFrameIndex;
	float jitterRadius;      // guide sampling: shading point (SP) jitter, in voxel sizes
	float padding0;          // guide sampling: superpixel lookup jitter, in pixels

	float3 VGBStartPos;     // world space min corner of the voxel grid cube
	float  VGBExtent;       // half extent of the voxel grid cube

	float3 VGBVoxelSize;    // world space size of one voxel
	float  padding1;         // light injection: VPL position jitter, in voxel sizes

	SceneInfo* sceneInfoAddress;
	uint2 screenSize;
	uint2 threadGroupCount;
	uint2 dispatchOffset;
	uint2 padding2;

	float kmppWeightE;  // Eq. (4) w_E: weight of the |E_p - E_q| irradiance term of the KMPP distance
	float neeTMin;      // shadow ray TMin for the directional light NEE (1e-3 in the shared helper
	                    // leaks light along wall corners: an occluder closer than 1 mm / sin(angle)
	                    // is skipped, which produced the bright hairlines on the edges)
	float3 padding3;
};

// Static descriptor set bindings. 0 and 1 are reserved by pathTracingCommon.slang
// (textures[] and outImage), exactly like the other renderers of this project.
enum class VXPGStaticBindingPoints
{
	eVoxelIrradiance = 2,   // RWStructuredBuffer<uint>   N^3, packed sum (uint(irradiance*100))
	eVoxelVplCount,         // RWStructuredBuffer<uint>   N^3, number of injected VPLs
	eVoxelBoundMin,         // RWStructuredBuffer<uint4>  N^3, packed sub-voxel surface AABB min
	eVoxelBoundMax,         // RWStructuredBuffer<uint4>  N^3, packed sub-voxel surface AABB max
	ePixelData,             // RWStructuredBuffer<VXPGPixelData>  W*H
	eTreeNodes,             // RWStructuredBuffer<VXPGTreeNode>   2*N^3-1
	eClusterRoots,          // RWStructuredBuffer<int>            32
	eTopLevelTree,          // RWStructuredBuffer<float>          spixelCount*64
	eSpixelInfo,            // RWStructuredBuffer<VXPGSpixelInfo> spixelCount
	eSpixelClusterWeight,   // RWStructuredBuffer<float>          spixelCount*32, Tbar*power
	eSpixelClusterTotal,    // RWStructuredBuffer<int>            retired legacy accumulator
	eLeafVoxel,             // RWStructuredBuffer<uint>           N^3, leaf slot -> flat voxel index
	eVoxelLeaf,             // RWStructuredBuffer<uint>           N^3, flat voxel index -> leaf slot
	eClusterRange,          // RWStructuredBuffer<uint2>          VXPG_CLUSTER_COUNT, leaf range per cluster
	eRepSP,                 // RWStructuredBuffer<float4>         128 stratified jittered representative SPs
	eVoxelSignature,        // RWStructuredBuffer<uint4>          N^3, 128 bit visibility signature
	eLitVoxelList,          // RWStructuredBuffer<uint>           voxelCount, compact lit voxel list
	eLitVoxelCount,         // RWStructuredBuffer<uint>           1, number of entries in the list
	eClusterCentroid,       // RWStructuredBuffer<uint4>          VXPG_CLUSTER_COUNT, signature centroids
	eVoxelCluster,          // RWStructuredBuffer<uint>           N^3, cluster id per voxel
	eSpixelAccum,           // RWStructuredBuffer<VXPGSpixelAccum> spixelCount, SLIC cluster sums
	eGlobalInfo,
	eClusterCentroidE,   // RWStructuredBuffer<float>         VXPG_CLUSTER_COUNT, centroid irradiance
	ePixelSpixelId,      // RWStructuredBuffer<uint>          pixels, spixel id of each pixel
	ePixelCompact,       // RWStructuredBuffer<VXPGPixelCompact> pixels, SLIC input
	eSpixelSvThroughput, // RWStructuredBuffer<float> spixelCount*32, Eq.(8) Tbar
	eSpixelMemberList,   // RWStructuredBuffer<uint> pixels, grouped by superpixel
	eSpixelMemberCursor, // RWStructuredBuffer<uint> spixelCount, count/fill cursor
	eSpixelMemberOffset, // RWStructuredBuffer<uint> spixelCount+1, prefix offsets
	eSvVplList,          // RWStructuredBuffer<uint> pixels, VPLs grouped by SV
	eSvVplCursor,        // RWStructuredBuffer<uint> 32, count/fill cursor
	eSvVplOffset,        // RWStructuredBuffer<uint> 33, prefix offsets
	eVXPGDiagnostics,    // RWStructuredBuffer<uint> DEPTH_COUNT*FIELDS, per-bounce counters
};

// Dynamic descriptor set bindings.
enum class VXPGDynamicBindingPoints
{
	eTlas = 0,
};

NAMESPACE_SHADERIO_END()
#endif
