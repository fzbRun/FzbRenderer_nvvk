#pragma once

#include <common/Shader/shaderStructType.h>
#include "renderer/VRPG/VRPGShaderio.h"
#include "renderer/VRPG/GeometryClustering/GeometryClusteringShaderio.h"
#include "renderer/VRPG/LightClustering/LightClusteringShaderio.h"

#ifndef FZBRENDERER_VRPG_RIS_SHADER_IO_H
#define FZBRENDERER_VRPG_RIS_SHADER_IO_H
NAMESPACE_SHADERIO_BEGIN()

#define OUTGOING_COUNT_VRPG 64		// number of outgoing direction bins per cluster
#define HITTEST_COUNT_VRPG 8		// visibility samples per candidate
#define LIGHTCUT_RELATIVE_ERROR_VRPG 0.01f
#define LIGHTCUT_MAX_ITERATION_VRPG 20

#define RIS_INIT_CANDIDATE_NODES_CS_THREADGROUP_SIZE 256
#define RIS_GET_CANDIDATE_NODES_CS_THREADGROUP_SIZE 128
#define RIS_GET_CANDIDATE_LEAF_NODES_CS_THREADGROUP_SIZE 256
#define RIS_CLUSTER_PAIR_HITTEST_CS_THREADGROUP_SIZE 256
#define RIS_GET_CANDIDATE_NODE_WEIGHTS_CS_THREADGROUP_SIZE 32
#define RIS_PREFIX_WSUM_CS_THREADGROUP_SIZE 32

#define OUTGOING_TYPE_VRPG 0
#if OUTGOING_TYPE_VRPG == 0
#define getOutgoing_VRPG fibSpherePoint
#define inverseOutgoing_VRPG inverseSF
#endif

struct ClusterPairDebugGlobalInfo_VRPG {
	int clusterIndex_G;
	int candidateNodeCounts[MAX_OCTREE_LAYER_VRPG];
	OctreeNodeInfo_VRPG itertionResult[MAX_OCTREE_LAYER_VRPG][Candidate_Samples_Count];
};
//------------------------------------------------------------
struct RISPushConstant_VRPG {
	int frameIndex;
	int randomFrameIndex = 0;

	int candidateSampleBufferIndex = 0;
	int iterationIndex = 0;

	uint32_t lightOctreeMaxLayer;
	float3x3 randomRotateMatrix;
	int useOutgoingRotation = 0;

	SceneInfo* sceneInfoAddress;
	ClusterPairDebugGlobalInfo_VRPG* globalInfoAddress;
};

enum class RISBindingPoints_VRPG : uint32_t {
	eVGB = 2,

	eClusterData_Octree,
	eClusterInfo_Octree,
	eLightNodeData_Octree,

	eClusterInfo_SVO,

	eGlobalInfo,
	eRISGlobalInfo,

	eClusterPairInfo,
	eClusterPairHitInfo,

	eCandidateSubTreeInfo,
	eCandidateLeafNodeData,

	eCandidateSampleData,
	eCandidateSamplePrefixWSum,

	eCandidatePoolInfo,		// candidate count per cluster (both modes)

#if VRPG_Candidate_Samples_SampleMode == 1
	eCandidatePoolNodeInfo,	// pool contents (mode 1 only)
#endif

	eNearbyClusterInfos,	// debug pass only (VRPG: BindingPoints_Octree_VRPG::eNearbyNodeInfos)

	eSortedCandidateRanges,
};

//------------------------------------------------------------
// one candidate (a node of the light tree cut) of a geometric cluster
struct ClusterPairInfo_VRPG {
	int layerIndex_G;
	int nodeIndex_G;
	int clusterIndex;
	int layerIndex_E;
	int nodeIndex_E;
	int candidateNodeIndex;

	int leafNodeIndex_E;
	float leafNodePdf;
};

struct RISGlobalInfo_VRPG {
	uint32_t clusterPairCount;
	// TEMP(debug): set by the M>32 candidate passes when a write index would go out of bounds.
	uint32_t errorFlags;
};

struct ClusterPairHitInfo_VRPG {
	float3 pos_G;
	float isHit;
	float3 normal_G;
	int materialIndex;
	float3 sampleDir;
	float d;
	float cosine;
	float cosine_Light;
};

//------------------------------------------------------------
// light leaf reached by descending from a cut node, plus the probability of that descent
struct CandidateSubTreeInfo_VRPG {
	float ESum;
	int subTreeNodeIndex_layer;
	int leafStart; // first light-VGB leaf index covered by this candidate's light subtree
	int leafEnd;   // one past the last leaf index
};

// Candidate light subtree range sorted by leafStart (see sortCandidateRanges.slang).
struct SortedCandidateRange_VRPG {
	int leafStart;
	int leafEnd;
	float ESum;
	int originalCandidateIndex; // -1 for invalid candidates (kept at the end of the sorted array)
};

struct CandidateLeafNodeData_VRPG {
	AABB aabb;
	float3 radiance;
};

//------------------------------------------------------------
// per (outgoing bin, cluster, candidate)
struct CandidateSampleData_VRPG {
	float w;
	float p_hat;
};

//------------------------------------------------------------
// pool based light cut (mode 1)
struct CandidatePoolInfo_VRPG {
	int candidateNodeCount;
};

// Same layout as VRPG's CandidatePoolNodeInfo_VRPG: a candidate that fails the visibility test is
// only marked invalid and stays in the pool until the compaction pass drops it.
struct CandidatePoolNodeInfo_VRPG {
	int valid;
	int layer_E;		// -1 for the root
	int nodeIndex_E;
};

//------------------------------------------------------------
// greedy light cut (mode 0)
struct LightCutNode_VRPG {
	int layerIndex;
	int nodeIndex;
	float error;
	float I;
};

//------------------------------------------------------------
// Cluster pair debug pass, ported from VRPG (OctreeShaderio_VRPG.h /
// Octree_VRPG::clusterPairDebug). The global info holds the geometric cluster that was picked by
// the debug compute shader from the pixel under the cursor.

struct ClusterPairDebugPushConstant_VRPG {
	int frameIndex;
	int mode = 0;
	int mode2 = 0;
	int spatialReuse = 0;

	uint32_t octreeMaxLayer;
	uint32_t lightOctreeMaxLayer;
	uint32_t VGBVoxelTotalCount;
	float4 VGBStartPos_Size;
	float4 VGBVoxelSize;

	uint2 pixelIndex;
	uint2 screenSize;

	int outgoingIndex = 0;

	int iteration;
	int normalIndex;
	int padding;

	SceneInfo* sceneInfoAddress;
	ClusterPairDebugGlobalInfo_VRPG* globalInfoAddress;
};

// Debug GBuffer of the cluster pair pass (VRPG: GBuffers_Octree_VRPG::eClusterPairResult).


NAMESPACE_SHADERIO_END()
#endif