#pragma once

#include <common/Shader/shaderStructType.h>
#include "renderer/VRPG/VRPGShaderio.h"
#include "renderer/VRPG/RIS/RISShaderio.h"

#ifndef FZBRENDERER_VRPG_PATHGUIDING_SHADER_IO_H
#define FZBRENDERER_VRPG_PATHGUIDING_SHADER_IO_H
NAMESPACE_SHADERIO_BEGIN()

//------------------------------------------------------------
// Path guiding compute pass: path tracing plus MIS between a BSDF sample and a guide sample that is
// drawn from the RIS candidate tables of the current pixel's geometric cluster.
//------------------------------------------------------------
#define FZB_PATHGUIDING_THREADGROUP_SIZE_X 16
#define FZB_PATHGUIDING_THREADGROUP_SIZE_Y 16

struct PathGuidingPushConstant_VRPG
{
	int maxFrameCount;
	int frameIndex = 0;
	int randomFrameIndex = 0;
	int staticScene = 0;
	float time;

	int maxDepth = 6;
	int spp = 1;

	int spatialRuse = 0;
	int ditherSample = 0;
	int nearbyNodeCount = NEARBY_NODE_COUNT_VRPG;
	int pathSampleMode = VRPG_PATH_SAMPLE_MODE;
	float jitterRadiusScale = 0.0f;

	float3 VGBVoxelSize;
	int maxOctreeLayer;
	float4 VGBStartPos_Size;

	float4 lightVGBStartPos_Size;
	float4 lightVGBVoxelSize;
	int lightMaxOctreeLayer;

	float3x3 randomRotateMatrix;
	uint2 dispatchOffset;
	int padding1; // reused: 1 = per-cluster outgoing rotation enabled

	SceneInfo* sceneInfoAddress;
	uint2 sceneSize;
	uint2 threadGroupCount;
};

enum class PathGuidingBindingPoints_VRPG : uint32_t
{
	eClusterInfo_Octree = 2,
	eLightNodeData_Octree,

	eCandidateSubTreeInfo,
	eCandidateLeafNodeData,

	eCandidateSampleData,
	eCandidateSamplePrefixWSum,

	eGlobalInfo,

	eClusterData_Octree,
	eNearbyClusterInfos,
	eClusterLabelGrid,
	eSortedCandidateRanges,

	eOutImage = 0,
	eTextures = 1,
};

NAMESPACE_SHADERIO_END()
#endif
