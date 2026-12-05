#include "common/Shader/Slang/commonFunction.slang"
#include "renderer/VRPG2/VRPG2Shaderio.h"
#include "renderer/VRPG2/GeometryClustering/GeometryClusteringShaderio.h"
#include "renderer/VRPG2/shaders/VRPGCommon.slang"

// Maps every (normal partition, geometry VGB voxel) to the G cluster that contains it. PathGuiding
// uses this lookup grid instead of walking the cluster octree for every hit. The descent mirrors
// computeMain_Clustering1/getNodeAABB_E_VRPG exactly, but with integer voxel coordinates.

[[vk::push_constant]] ConstantBuffer<GeometryClusteringPushConstant_VRPG> pushConst;

[[vk::binding(GeometryClusteringBindingPoints_VRPG::eGlobalInfo)]] RWStructuredBuffer<GlobalInfo_VRPG2> GlobalInfoBuffer;
[[vk::binding(GeometryClusteringBindingPoints_VRPG::eClusterInfo_Octree)]] RWStructuredBuffer<ClusterInfo_Octree_VRPG, ScalarDataLayout> ClusterInfo_Octree[];
[[vk::binding(GeometryClusteringBindingPoints_VRPG::eClusterLabelGrid)]] RWStructuredBuffer<uint2> ClusterLabelGrid;

#define INVALID_CLUSTER_LABEL 0xFFFFFFFFu

[numthreads(256, 1, 1)]
[shader("compute")]
void computeMain_ClusterLabelGrid(uint threadIndex: SV_DispatchThreadID) {
    const uint voxelTotalCount = pushConst.voxelTotalCount;
    if (threadIndex >= voxelTotalCount * 6u) return;

    const uint normalIndex = threadIndex / voxelTotalCount;
    const uint voxelLinear = threadIndex - normalIndex * voxelTotalCount;
    const uint resolution = uint(pushConst.VGBStartPos_Size.w);
    const uint res2 = resolution * resolution;
    const uint vx = voxelLinear % resolution;
    const uint vy = (voxelLinear / resolution) % resolution;
    const uint vz = voxelLinear / res2;

    ClusterInfo_Octree_VRPG nodeInfo = ClusterInfo_Octree[0][normalIndex];
    int  label = int(nodeInfo.label_indivisible >> 1) - 1;
    int  layer = 0;
    int  nodeIndex = int(normalIndex);
    bool hitIndivisible = false;
    uint2 entry = uint2(INVALID_CLUSTER_LABEL, 0u);

    if (label >= 0) {
        bool indivisible = (nodeInfo.label_indivisible & 1u) == 1u;
        hitIndivisible = indivisible;
        if (!indivisible) {
            label = int(GlobalInfoBuffer[0].layerInfos_G[0].indivisibleNodeCount);
            for (int depth = 1; depth <= int(pushConst.octreeMaxLayer); ++depth) {
                const uint shift = uint(int(pushConst.octreeMaxLayer) - depth);
                const uint subNodeIndex = ((vz >> shift) & 1u) * 4u + ((vy >> shift) & 1u) * 2u + ((vx >> shift) & 1u);
                nodeIndex = nodeIndex * 8 + int(subNodeIndex);

                ClusterInfo_Octree_VRPG childInfo = ClusterInfo_Octree[depth][nodeIndex];
                const int nodeLayerLabel = int(childInfo.label_indivisible >> 1) - 1;
                if (nodeLayerLabel < 0) break;
                layer = depth;
                if ((childInfo.label_indivisible & 1u) == 1u) {
                    label += nodeLayerLabel;
                    hitIndivisible = true;
                    break;
                }
                label += int(GlobalInfoBuffer[0].layerInfos_G[depth].indivisibleNodeCount);
            }
        }
        if (!hitIndivisible) label = -1;
    }

    if (label >= 0) entry = uint2(uint(label), (uint(nodeIndex) << 4) | uint(layer));
    ClusterLabelGrid[threadIndex] = entry;
}
