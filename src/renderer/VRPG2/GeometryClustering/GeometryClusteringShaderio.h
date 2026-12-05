#pragma once

#include <common/Shader/shaderStructType.h>
#include "renderer/VRPG2/VRPG2Shaderio.h"

#ifndef FZBRENDERER_Geometry_Clustering_VRPG_SHADERIO_H
#define FZBRENDERER_Geometry_Clustering_VRPG_SHADERIO_H

NAMESPACE_SHADERIO_BEGIN()

struct GeometryClusteringPushConstant_VRPG {
	int frameIndex;
	int randomFrameIndex = 0;

	uint32_t voxelTotalCount;      // geometry VGB
	float voxelVolume;
	float4 VGBStartPos_Size;          // geometry VGB
	float4 voxelSize;              // geometry VGB

	uint32_t octreeMaxLayer;
	uint32_t octreeNodeTotalCount;

	uint32_t currentLayer;
	uint32_t currentLayerBlockCount;
	uint32_t currentLayerNodeCount;

	SceneInfo* sceneInfoAddress;

	float clusteringThreshold;        // far / loose threshold (>= clusteringFarDistanceRatio)
	float clusteringThresholdNear;    // near / strict threshold (<= clusteringNearDistanceRatio)
	float clusteringNearDistanceRatio;
	float clusteringFarDistanceRatio;
	int   clusteringAdaptive;         // 0: use clusteringThreshold for every node
	float clusteringNearMaxAngle;     // radians: near node may stop splitting below this angular size
	float clusteringFarMaxAngle;      // radians: far node may stop splitting below this angular size

	float4 padding1;
};

struct GeometryClusteringDebugPushConstant_VRPG {
	int frameIndex;

	int mode = 0;
	int maxLayer;

	int normalIndex_G = 0;
	int curLayer_G;
	int curLayerNodeCount_G;

	int normalIndex_G_2 = 0;
	int curLayer_G_2;
	int curLayerNodeCount_G_2;

	SceneInfo* sceneInfoAddress;
};
//------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------
// Debug GBuffer of the geometry clustering (VRPG: GBuffers_Octree_VRPG). Only the geometry
// octree and the SVO are drawn here; the light tree lives in the LightClustering module.
enum class GBuffers_GeometryClustering_VRPG : uint32_t {
	eOctree = 0,
	eSVO,
	eBufferCount,
};
//------------------------------------------------------------------------------------------
enum class GeometryClusteringBindingPoints_VRPG : uint32_t {
	eVGB = 0,
	eGlobalInfo,

	eClusteringGlobalInfo,

	eClusterData_Octree,
	eClusterInfo_Octree,

	eClusterBlockInfos,
	eHasDataClusterBlockIndices,

	eClusterInfo_SVO,

	eSVODivisibleNodeInfos,
	eSVOThreadGroupInfos,

	eNearbyClusterTempInfos,
	eNearbyClusterInfos,
	eClusterLabelGrid,
};
//--------------------------------------Octree----------------------------------------------------
struct ClusterData_Octree_VRPG {
	float4 meanNormal;
	AABB aabb;
	float fillRate;
	uint indivisible;
};

struct ClusterInfo_Octree_VRPG {
	uint32_t label_indivisible;
};

//--------------------------------------Global----------------------------------------------------
struct ClusteringGlobalInfo_VRPG {
	uint hasDataClusterBlockCount;
	OctreeLayerInfo_VRPG2 layerInfos_G[MAX_OCTREE_LAYER_VRPG2];
};
//-------------------------------------CreateOctree-----------------------------------------------------
struct ClusterBlockInfo {
	int hasData;
};
struct ClusterBlockIndex {
	int blockIndex;
};
//-------------------------------------SVO-----------------------------------------------------
#define ClusterInfo_SVO_VRPG OctreeNodeInfo_VRPG2
//-------------------------------------CreateSVO-----------------------------------------------------
struct SVODivisibleNodeInfo {
	int nodeIndex;
};

struct SVOThreadGroupInfo_VRPG {
	uint threadGroupDivisibleNodeCount;
	uint threadGroupIndivisibleNodeCount;
};
//-------------------------------------NearbyCluster-----------------------------------------------------
struct NearbyClusterTempInfo_VRPG {
	OctreeNodeInfo_VRPG2 nearbyClusterInfos[VRPG_NEARBY_CLUSTER_COUNT];
	float nearbyClusterDistances[VRPG_NEARBY_CLUSTER_COUNT];
};
// Cached per-candidate data used by the PathGuiding jitter selection, so the hot path does not
// have to load ClusterData_Octree and walk the layer counts again.
struct NearbyClusterExtraInfo_VRPG {
	float3 center;
	float3 meanNormal;
	int    label;
};
struct NearbyClusterInfo_VRPG {
	OctreeNodeInfo_VRPG2 nearbyClusterInfos[VRPG_NEARBY_CLUSTER_COUNT];
	NearbyClusterExtraInfo_VRPG nearbyClusterExtra[VRPG_NEARBY_CLUSTER_COUNT];
};

//------------------------------------------------------------------------------------------
#define Clustering_CS_THREADGROUP_SIZE 256
#define CreateSVO_CS_THREADGROUP_SIZE 1024
// First nearby-cluster pass: ONE WARP per cluster, scanning all candidates with a strided loop.
// The threadgroup only groups several independent warps (8 clusters per 256-thread group); there is
// no cross-warp reduction and no second merge pass anymore, so the old "threadGroupCount_perCluster
// * 4 <= 32 lanes" limit (and its "Too many threads per cluster" error) is gone.
#define GetNearbyCluster_CS_THREADGROUP_SIZE 1024
#define GetNearbyCluster2_CS_THREADGROUP_SIZE 1024

NAMESPACE_SHADERIO_END()
#endif
