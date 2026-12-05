#include "common/Shader/Slang/commonFunction.slang"
#include "renderer/VRPG2/VRPG2Shaderio.h"
#include "renderer/VRPG2/GeometryClustering/GeometryClusteringShaderio.h"
#include "renderer/VRPG2/shaders/VRPGCommon.slang"

[[vk::push_constant]] ConstantBuffer<GeometryClusteringPushConstant_VRPG> pushConst;

[[vk::binding(GeometryClusteringBindingPoints_VRPG::eGlobalInfo)]] RWStructuredBuffer<GlobalInfo_VRPG2> GlobalInfoBuffer;
[[vk::binding(GeometryClusteringBindingPoints_VRPG::eClusteringGlobalInfo)]] RWStructuredBuffer<ClusteringGlobalInfo_VRPG> ClusteringGlobalInfoBuffer;

[[vk::binding(GeometryClusteringBindingPoints_VRPG::eClusterData_Octree)]] RWStructuredBuffer<ClusterData_Octree_VRPG, ScalarDataLayout> ClusterData_Octree[];
[[vk::binding(GeometryClusteringBindingPoints_VRPG::eClusterInfo_Octree)]] RWStructuredBuffer<ClusterInfo_Octree_VRPG, ScalarDataLayout> ClusterInfo_Octree[];

[[vk::binding(GeometryClusteringBindingPoints_VRPG::eClusterInfo_SVO)]] RWStructuredBuffer<ClusterInfo_SVO_VRPG, ScalarDataLayout> ClusterInfo_SVO;

[[vk::binding(GeometryClusteringBindingPoints_VRPG::eNearbyClusterTempInfos)]] RWStructuredBuffer<NearbyClusterTempInfo_VRPG, ScalarDataLayout> NearbyClusterTempInfo;
[[vk::binding(GeometryClusteringBindingPoints_VRPG::eNearbyClusterInfos)]] RWStructuredBuffer<NearbyClusterInfo_VRPG, ScalarDataLayout> NearbyClusterInfo;
void fillNearbyExtraInfo(int clusterLabel, int slot, OctreeNodeInfo_VRPG2 info) {
    NearbyClusterInfo[uint(clusterLabel)].nearbyClusterExtra[uint(slot)].label = -1;
    NearbyClusterInfo[uint(clusterLabel)].nearbyClusterExtra[uint(slot)].center = float3(0.0f);
    NearbyClusterInfo[uint(clusterLabel)].nearbyClusterExtra[uint(slot)].meanNormal = float3(0.0f);

    const int layer = info.layerIndex;
    const int nodeIndex = info.nodeIndex;
    if (layer < 0 || layer > int(pushConst.octreeMaxLayer)) return;
    const int layerNodeCount = 6 * (1 << (3 * layer));
    if (nodeIndex < 0 || nodeIndex >= layerNodeCount) return;

    const ClusterData_Octree_VRPG data = ClusterData_Octree[uint(layer)][uint(nodeIndex)];
    int label = 0;
    for (int l = 0; l < layer; ++l) label += int(GlobalInfoBuffer[0].layerInfos_G[uint(l)].indivisibleNodeCount);
    label += int(ClusterInfo_Octree[uint(layer)][uint(nodeIndex)].label_indivisible >> 1) - 1;

    NearbyClusterInfo[uint(clusterLabel)].nearbyClusterExtra[uint(slot)].label = label;
    NearbyClusterInfo[uint(clusterLabel)].nearbyClusterExtra[uint(slot)].center = (data.aabb.minimum + data.aabb.maximum) * 0.5f;
    NearbyClusterInfo[uint(clusterLabel)].nearbyClusterExtra[uint(slot)].meanNormal = data.meanNormal.xyz;
}

//---------------------------------------------------------------------------------------------------------
[numthreads(1, 1, 1)]
[shader("compute")]
void computeMain_dispatchGetNearbyCluster() {
    if (pushConst.padding1.x > 0.5f) {
        // warp-per-cluster variant: one warp (group) per cluster
        GlobalInfoBuffer[0].cmd.x = GlobalInfoBuffer[0].ClusterCount;
    } else {
        GlobalInfoBuffer[0].cmd.x = GlobalInfoBuffer[0].ClusterCount * (GlobalInfoBuffer[0].ClusterCount + GetNearbyCluster_CS_THREADGROUP_SIZE - 1) / GetNearbyCluster_CS_THREADGROUP_SIZE;
    }
}

struct ClusterData {
    AABB aabb;
    uint normalIndex;
    uint layer;
    float extent;
    float3 normal;
};

groupshared uint groupClusterCount;
groupshared ClusterData groupClusterData;

groupshared float groupDirWarpMinDistance[VRPG_NEARBY_CLUSTER_COUNT][GetNearbyCluster_CS_THREADGROUP_SIZE / 32];
groupshared uint  groupDirWarpMinLane[VRPG_NEARBY_CLUSTER_COUNT][GetNearbyCluster_CS_THREADGROUP_SIZE / 32];
groupshared int   groupDirWinnerWarp[VRPG_NEARBY_CLUSTER_COUNT];
groupshared uint  groupDirWinnerLane[VRPG_NEARBY_CLUSTER_COUNT];
groupshared float groupDirMinDistances[VRPG_NEARBY_CLUSTER_COUNT];
groupshared OctreeNodeInfo_VRPG2 groupDirMinDistanceClusterInfos[VRPG_NEARBY_CLUSTER_COUNT];

[numthreads(GetNearbyCluster_CS_THREADGROUP_SIZE, 1, 1)]
[shader("compute")]
void computeMain_getNearbyClusters1(uint threadIndex: SV_DispatchThreadID, uint threadGroupIndex: SV_GroupID, uint groupThreadIndex: SV_GroupThreadID) {
    int clusterCount = int(GlobalInfoBuffer[0].ClusterCount);
    uint threadGroupCount_perCluster = (uint(clusterCount) + GetNearbyCluster_CS_THREADGROUP_SIZE - 1) / GetNearbyCluster_CS_THREADGROUP_SIZE;
    uint clusterLabel = threadGroupIndex / threadGroupCount_perCluster;
    // One barrier only: thread0 does the shared init and the selected-cluster data in the same block.
    if (groupThreadIndex == 0) {
        groupClusterCount = uint(clusterCount);
        [unroll]
        for (int i = 0; i < VRPG_NEARBY_CLUSTER_COUNT; ++i) {
            groupDirMinDistances[i] = 1e30f;
            groupDirMinDistanceClusterInfos[i] = { -1, -1 };
        }
        OctreeNodeInfo_VRPG2 nodeInfo = ClusterInfo_SVO[clusterLabel];
        ClusterData_Octree_VRPG nodeData_origin = ClusterData_Octree[nodeInfo.layerIndex][nodeInfo.nodeIndex];
        ClusterData nodeData;
        uint octreeLayerNode = 1 << (3 * nodeInfo.layerIndex);
        nodeData.normalIndex = nodeInfo.nodeIndex / octreeLayerNode;
        nodeData.layer = nodeInfo.layerIndex;
        float3 selectedExtent = nodeData_origin.aabb.maximum - nodeData_origin.aabb.minimum;
        nodeData.extent = max(selectedExtent.x, max(selectedExtent.y, selectedExtent.z));
        nodeData.normal = normalize(nodeData_origin.meanNormal.xyz + float3(1e-8f));
        nodeData.aabb = nodeData_origin.aabb;
        groupClusterData = nodeData;
    }
    GroupMemoryBarrierWithGroupSync();
    uint threadGroupOffset = threadGroupIndex % threadGroupCount_perCluster;
    uint nearbyNodeLabel = threadGroupOffset * GetNearbyCluster_CS_THREADGROUP_SIZE + groupThreadIndex;
    if (nearbyNodeLabel >= clusterCount) return;

    uint remainingThreadCount = clusterCount - (threadGroupCount_perCluster - 1) * GetNearbyCluster_CS_THREADGROUP_SIZE;
    uint warpCount = (threadGroupIndex % threadGroupCount_perCluster) == threadGroupCount_perCluster - 1 ? (remainingThreadCount + 31) / 32 : GetNearbyCluster_CS_THREADGROUP_SIZE / 32;
    uint warpLane = groupThreadIndex & 31;
    uint warpIndex = groupThreadIndex / 32;

    ClusterData clusterData = groupClusterData;
    OctreeNodeInfo_VRPG2 nearbyClusterInfo = ClusterInfo_SVO[nearbyNodeLabel];
    ClusterData_Octree_VRPG nearbyClusterData = ClusterData_Octree[nearbyClusterInfo.layerIndex][nearbyClusterInfo.nodeIndex];
    uint octreeLayerNode = 1 << (3 * nearbyClusterInfo.layerIndex);
    uint nearbyNormalIndex = nearbyClusterInfo.nodeIndex / octreeLayerNode;

    float3 clusterCenter = (clusterData.aabb.minimum + clusterData.aabb.maximum) * 0.5f;
    float3 nearbyClusterCenter = (nearbyClusterData.aabb.minimum + nearbyClusterData.aabb.maximum) * 0.5f;

    // Use the tangent plane of the selected G normal. The two axes are the
    // world axes other than the normal axis, and each gets +/- slots.
    int normalAxis = int(clusterData.normalIndex) / 2;
    int axisA = (normalAxis + 1) % 3;
    int axisB = (normalAxis + 2) % 3;

    float3 delta = nearbyClusterCenter - clusterCenter;
    float projA = delta[axisA];
    float projB = delta[axisB];

    int dirIndex = 0;
    int extentAxis = axisA;
    if (abs(projA) >= abs(projB)) {
        dirIndex = projA >= 0.0f ? 0 : 1;
        extentAxis = axisA;
    } else {
        dirIndex = projB >= 0.0f ? 2 : 3;
        extentAxis = axisB;
    }

    // Requirement 2: only clusters with exactly the same normal partition.
    // Requirement 3: boundary AABB distance is the primary key.
    float boundaryDistance2 = AABBDistance2(clusterData.aabb, nearbyClusterData.aabb);
    float3 nearbyExtent3 = nearbyClusterData.aabb.maximum - nearbyClusterData.aabb.minimum;
    float nearbyExtent = max(nearbyExtent3.x, max(nearbyExtent3.y, nearbyExtent3.z));
    float minExtent = max(min(clusterData.extent, nearbyExtent), 1e-6f);
    float distance = boundaryDistance2 / (minExtent * minExtent);

    // A side neighbor must overlap the selected cluster on the other tangent
    // axis. Otherwise a cluster that is entirely below/above can be chosen as
    // the "left/right" neighbor just because its boundary is close.
    int otherAxis = extentAxis == axisA ? axisB : axisA;
    float overlap = min(clusterData.aabb.maximum[otherAxis],
                        nearbyClusterData.aabb.maximum[otherAxis]) -
                    max(clusterData.aabb.minimum[otherAxis],
                        nearbyClusterData.aabb.minimum[otherAxis]);
    if (overlap < 0.01f * minExtent)
        distance = 1e30f;

    // Direction alignment from the center delta is more stable than the
    // boundary vector when the AABBs overlap/touch: the boundary vector can be
    // zero there and would make every candidate look equally aligned.
    float3 directionVector = nearbyClusterCenter - clusterCenter;
    float directionLength = length(directionVector);
    float alignment = 0.0f;
    if (directionLength > 1e-6f)
        alignment = abs(directionVector[extentAxis]) / directionLength;
    distance += (1.0f - clamp(alignment, 0.0f, 1.0f)) * 1e-6f;

    // Requirement 4: when both distance and direction are equal, prefer the
    // cluster that is longer along the selected cardinal direction.
    float extentAlong = max(nearbyClusterData.aabb.maximum[extentAxis] -
                            nearbyClusterData.aabb.minimum[extentAxis], 1e-6f);
    float tieBreak = (1.0f - clamp(extentAlong / max(clusterData.extent, 1e-6f), 0.0f, 1.0f)) * 1e-9f;
    distance += tieBreak;

    #if VRPG_COSINE_NEIGHBOR
    // Cosine + coherence candidate gating instead of the hard "same normal partition" test: curved
    // (circle / sphere) and flat surfaces keep jittering across partition boundaries, while creases
    // are still refused because the average normal length drops there.
    // clusterData.normal is the normalised mean normal of the current cluster; its own
    // coherence is a per node constant and therefore does not change the ranking of the candidates.
    const float cosineCoherenceOther = length(nearbyClusterData.meanNormal.xyz);
    float cosineSim = -1.0f;
    if (cosineCoherenceOther > 1e-6f)
        cosineSim = dot(clusterData.normal, nearbyClusterData.meanNormal.xyz) / cosineCoherenceOther;
    const float cosineInRange = max(0.0f, cosineSim);
    const float cosineScore = pow(cosineInRange, VRPG_COSINE_POWER) * clamp(cosineCoherenceOther, 0.0f, 1.0f);
    if (cosineInRange < VRPG_COSINE_MIN_DOT || cosineScore <= 1e-6f)
        distance = 1e30f;
    else
        distance /= cosineScore; // the selector below minimises distance, so better score = smaller
    #else
    if (nearbyNormalIndex != clusterData.normalIndex)
        distance = 1e30f;
    #endif
    if (clusterLabel == nearbyNodeLabel) distance = 1e30f;

    // Performance: compute the four warp minima / prefix labels first and use a SINGLE group
    // barrier; afterwards run the original selection formulas for all four directions without
    // further barriers (the shared warp minima are already complete). Semantics are unchanged.
    float dirDistance[VRPG_NEARBY_CLUSTER_COUNT];
    float warpMinDistanceValue[VRPG_NEARBY_CLUSTER_COUNT];
    uint warpMinDistanceLabelValue[VRPG_NEARBY_CLUSTER_COUNT];
    [unroll]
    for (int i = 0; i < VRPG_NEARBY_CLUSTER_COUNT; ++i) {
        float dd = i == dirIndex ? distance : 1e30f;
        dirDistance[i] = dd;
        float wm = WaveActiveMin(dd);
        warpMinDistanceValue[i] = wm;
        warpMinDistanceLabelValue[i] = WavePrefixCountBits(dd == wm);
        if (warpLane == 0) groupDirWarpMinDistance[i][warpIndex] = wm;
    }
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (int i = 0; i < VRPG_NEARBY_CLUSTER_COUNT; ++i) {
        float sharedWarpMin = 1e30f;
        if (warpLane < warpCount) sharedWarpMin = groupDirWarpMinDistance[i][warpLane];
        float groupDirMinDistance = WaveActiveMin(sharedWarpMin);
        uint groupMinDistanceLabel = WavePrefixCountBits(sharedWarpMin == groupDirMinDistance);
        groupMinDistanceLabel = WaveReadLaneAt(groupMinDistanceLabel, warpIndex);

        if (dirDistance[i] == groupDirMinDistance && warpMinDistanceLabelValue[i] == 0 && groupMinDistanceLabel == 0)
            groupDirMinDistanceClusterInfos[i] = nearbyClusterInfo;

        if (groupThreadIndex == 0 && threadGroupCount_perCluster > 1) groupDirMinDistances[i] = groupDirMinDistance;
    }
    GroupMemoryBarrierWithGroupSync();

    if (groupThreadIndex == 0) {
        if (threadGroupCount_perCluster == 1) {
            NearbyClusterInfo[clusterLabel].nearbyClusterInfos = groupDirMinDistanceClusterInfos;
        } else {
            uint infoIndex = clusterLabel * threadGroupCount_perCluster + threadGroupOffset;
            NearbyClusterTempInfo[infoIndex].nearbyClusterInfos = groupDirMinDistanceClusterInfos;
            NearbyClusterTempInfo[infoIndex].nearbyClusterDistances = groupDirMinDistances;
        }
        if (threadIndex == 0) {
            DispatchIndirectCommand cmd;
            if (threadGroupCount_perCluster == 1) cmd.x = 0;
            else cmd.x = (clusterCount * 32 + GetNearbyCluster2_CS_THREADGROUP_SIZE - 1) / GetNearbyCluster2_CS_THREADGROUP_SIZE;
            cmd.y = 1; cmd.z = 1;

            if (threadGroupCount_perCluster * NEARBY_NODE_COUNT_VRPG > 32) {
                printf("Error: Too many threads per cluster for getNearbyNodes. currentThreadCount: %u,  maxThreadCount: %u\n",
                       threadGroupCount_perCluster * NEARBY_NODE_COUNT_VRPG, 32);
                cmd.x = 0; cmd.y = 0; cmd.z = 0;
            }

            GlobalInfoBuffer[0].cmd = cmd;
        }
    }
}

// Warp-per-cluster variant (A/B via VRPG2_NEARBY_WARP). Each warp scans one cluster's
// candidates (cand = lane + 32*k), keeps the best per tangential direction in registers and
// writes the four winners directly; pass2 is skipped (cmd = 0).
[numthreads(32, 1, 1)]
[shader("compute")]
void computeMain_getNearbyClusters1_warp(uint threadGroupIndex: SV_GroupID, uint groupThreadIndex: SV_GroupThreadID) {
    const int clusterCount = int(GlobalInfoBuffer[0].ClusterCount);
    if (threadGroupIndex == 0 && groupThreadIndex == 0) {
        DispatchIndirectCommand skipCmd; skipCmd.x = 0; skipCmd.y = 0; skipCmd.z = 0;
        GlobalInfoBuffer[0].cmd = skipCmd;
    }
    const int clusterLabel = int(threadGroupIndex);
    if (clusterLabel >= clusterCount) return;

    OctreeNodeInfo_VRPG2 nodeInfo = ClusterInfo_SVO[clusterLabel];
    ClusterData_Octree_VRPG nodeData_origin = ClusterData_Octree[nodeInfo.layerIndex][nodeInfo.nodeIndex];
    ClusterData clusterData;
    clusterData.normalIndex = nodeInfo.nodeIndex / (1 << (3 * nodeInfo.layerIndex));
    clusterData.layer = nodeInfo.layerIndex;
    float3 selectedExtent = nodeData_origin.aabb.maximum - nodeData_origin.aabb.minimum;
    clusterData.extent = max(selectedExtent.x, max(selectedExtent.y, selectedExtent.z));
    clusterData.normal = normalize(nodeData_origin.meanNormal.xyz + float3(1e-8f));
    clusterData.aabb = nodeData_origin.aabb;

    int normalAxis = int(clusterData.normalIndex) / 2;
    int axisA = (normalAxis + 1) % 3;
    int axisB = (normalAxis + 2) % 3;
    float3 clusterCenter = (clusterData.aabb.minimum + clusterData.aabb.maximum) * 0.5f;

    float bestD0 = 1e30f, bestD1 = 1e30f, bestD2 = 1e30f, bestD3 = 1e30f;
    OctreeNodeInfo_VRPG2 bestI0 = { -1, -1 }, bestI1 = { -1, -1 }, bestI2 = { -1, -1 }, bestI3 = { -1, -1 };

    for (int cand = int(groupThreadIndex); cand < clusterCount; cand += 32) {
        OctreeNodeInfo_VRPG2 nearbyClusterInfo = ClusterInfo_SVO[uint(cand)];
        ClusterData_Octree_VRPG nearbyClusterData = ClusterData_Octree[nearbyClusterInfo.layerIndex][nearbyClusterInfo.nodeIndex];
        uint octreeLayerNode = 1 << (3 * nearbyClusterInfo.layerIndex);
        uint nearbyNormalIndex = nearbyClusterInfo.nodeIndex / octreeLayerNode;
        float3 nearbyClusterCenter = (nearbyClusterData.aabb.minimum + nearbyClusterData.aabb.maximum) * 0.5f;

        float3 delta = nearbyClusterCenter - clusterCenter;
        float projA = delta[axisA];
        float projB = delta[axisB];
        int dirIndex = 0;
        int extentAxis = axisA;
        if (abs(projA) >= abs(projB)) {
            dirIndex = projA >= 0.0f ? 0 : 1;
            extentAxis = axisA;
        } else {
            dirIndex = projB >= 0.0f ? 2 : 3;
            extentAxis = axisB;
        }

        float boundaryDistance2 = AABBDistance2(clusterData.aabb, nearbyClusterData.aabb);
        float3 nearbyExtent3 = nearbyClusterData.aabb.maximum - nearbyClusterData.aabb.minimum;
        float nearbyExtent = max(nearbyExtent3.x, max(nearbyExtent3.y, nearbyExtent3.z));
        float minExtent = max(min(clusterData.extent, nearbyExtent), 1e-6f);
        float distance = boundaryDistance2 / (minExtent * minExtent);

        int otherAxis = extentAxis == axisA ? axisB : axisA;
        float overlap = min(clusterData.aabb.maximum[otherAxis], nearbyClusterData.aabb.maximum[otherAxis]) -
                        max(clusterData.aabb.minimum[otherAxis], nearbyClusterData.aabb.minimum[otherAxis]);
        if (overlap < 0.01f * minExtent)
            distance = 1e30f;

        float directionLength = length(delta);
        float alignment = 0.0f;
        if (directionLength > 1e-6f)
            alignment = abs(delta[extentAxis]) / directionLength;
        distance += (1.0f - clamp(alignment, 0.0f, 1.0f)) * 1e-6f;

        float extentAlong = max(nearbyClusterData.aabb.maximum[extentAxis] - nearbyClusterData.aabb.minimum[extentAxis], 1e-6f);
        float tieBreak = (1.0f - clamp(extentAlong / max(clusterData.extent, 1e-6f), 0.0f, 1.0f)) * 1e-9f;
        distance += tieBreak;

        #if VRPG_COSINE_NEIGHBOR
        const float cosineCoherenceOther = length(nearbyClusterData.meanNormal.xyz);
        float cosineSim = -1.0f;
        if (cosineCoherenceOther > 1e-6f)
            cosineSim = dot(clusterData.normal, nearbyClusterData.meanNormal.xyz) / cosineCoherenceOther;
        const float cosineInRange = max(0.0f, cosineSim);
        const float cosineScore = pow(cosineInRange, VRPG_COSINE_POWER) * clamp(cosineCoherenceOther, 0.0f, 1.0f);
        if (cosineInRange < VRPG_COSINE_MIN_DOT || cosineScore <= 1e-6f)
            distance = 1e30f;
        else
            distance /= cosineScore;
        #else
        if (nearbyNormalIndex != clusterData.normalIndex)
            distance = 1e30f;
        #endif
        if (uint(cand) == uint(clusterLabel)) distance = 1e30f;

        if (dirIndex == 0) { if (distance < bestD0) { bestD0 = distance; bestI0 = nearbyClusterInfo; } }
        else if (dirIndex == 1) { if (distance < bestD1) { bestD1 = distance; bestI1 = nearbyClusterInfo; } }
        else if (dirIndex == 2) { if (distance < bestD2) { bestD2 = distance; bestI2 = nearbyClusterInfo; } }
        else { if (distance < bestD3) { bestD3 = distance; bestI3 = nearbyClusterInfo; } }
    }

    const uint warpLane = groupThreadIndex;
    float m0 = WaveActiveMin(bestD0);
    uint mask0 = WaveActiveBallot(bestD0 == m0).x;
    if (bestD0 == m0 && warpLane == firstbitlow(mask0))
        NearbyClusterInfo[clusterLabel].nearbyClusterInfos[0] = bestI0;
    float m1 = WaveActiveMin(bestD1);
    uint mask1 = WaveActiveBallot(bestD1 == m1).x;
    if (bestD1 == m1 && warpLane == firstbitlow(mask1))
        NearbyClusterInfo[clusterLabel].nearbyClusterInfos[1] = bestI1;
    float m2 = WaveActiveMin(bestD2);
    uint mask2 = WaveActiveBallot(bestD2 == m2).x;
    if (bestD2 == m2 && warpLane == firstbitlow(mask2))
        NearbyClusterInfo[clusterLabel].nearbyClusterInfos[2] = bestI2;
    float m3 = WaveActiveMin(bestD3);
    uint mask3 = WaveActiveBallot(bestD3 == m3).x;
    if (bestD3 == m3 && warpLane == firstbitlow(mask3))
        NearbyClusterInfo[clusterLabel].nearbyClusterInfos[3] = bestI3;
}

[numthreads(GetNearbyCluster2_CS_THREADGROUP_SIZE, 1, 1)]
[shader("compute")]
void computeMain_getNearbyClusters2(uint threadIndex: SV_DispatchThreadID, uint threadGroupIndex: SV_GroupID, uint groupThreadIndex: SV_GroupThreadID) {
    if (groupThreadIndex == 0) groupClusterCount = GlobalInfoBuffer[0].ClusterCount;
    GroupMemoryBarrierWithGroupSync();
    int clusterCount = groupClusterCount;
    uint clusterLabel = threadIndex / 32;
    if (clusterLabel >= clusterCount) return;

    uint threadGroupCount_perCluster = (clusterCount + GetNearbyCluster_CS_THREADGROUP_SIZE - 1) / GetNearbyCluster_CS_THREADGROUP_SIZE;
    uint warpLane = groupThreadIndex & 31;

    float distance = 1e30f; OctreeNodeInfo_VRPG2 nearbyClusterInfo = { -1, -1 };
    if (warpLane < threadGroupCount_perCluster * VRPG_NEARBY_CLUSTER_COUNT) {
        uint infoIndex = clusterLabel * threadGroupCount_perCluster + warpLane / VRPG_NEARBY_CLUSTER_COUNT;
        distance = NearbyClusterTempInfo[infoIndex].nearbyClusterDistances[warpLane % VRPG_NEARBY_CLUSTER_COUNT];
        nearbyClusterInfo = NearbyClusterTempInfo[infoIndex].nearbyClusterInfos[warpLane % VRPG_NEARBY_CLUSTER_COUNT];
    }

    int dirIndex = warpLane & 3;
    for (int i = 0; i < VRPG_NEARBY_CLUSTER_COUNT; ++i) {
        float dirDistance = dirIndex == i ? distance : 1e30f;
        float minDistance = WaveActiveMin(dirDistance);
        uint minDistanceLabel = WavePrefixCountBits(dirDistance == minDistance);
        if (dirDistance == minDistance && minDistanceLabel == 0)
            NearbyClusterInfo[clusterLabel].nearbyClusterInfos[i] = nearbyClusterInfo;
    }
}


[numthreads(256, 1, 1)]
[shader("compute")]
void computeMain_fillNearbyExtraInfo(uint threadIndex: SV_DispatchThreadID) {
    // Runs after all nearby links are final so the cached entry always matches nearbyClusterInfos.
    const int clusterCount = int(GlobalInfoBuffer[0].ClusterCount);
    const int total = clusterCount * VRPG_NEARBY_CLUSTER_COUNT;
    if (int(threadIndex) >= total) return;
    const int clusterLabel = int(threadIndex) / VRPG_NEARBY_CLUSTER_COUNT;
    const int slot = int(threadIndex) % VRPG_NEARBY_CLUSTER_COUNT;
    fillNearbyExtraInfo(clusterLabel, slot, NearbyClusterInfo[clusterLabel].nearbyClusterInfos[slot]);
}
