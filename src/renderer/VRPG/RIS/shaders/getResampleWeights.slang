#include "common/Shader/Slang/commonFunction.slang"
#include "renderer/VRPG/VRPGShaderio.h"
#include "renderer/VRPG/RIS/RISShaderio.h"
#include "renderer/VRPG/shaders/outgoingRotation.slang"
#include "feature/PathTracing/shaders/pathTracingCommon.slang"
#include "renderer/VRPG/shaders/VRPGCommon.slang"

[[vk::push_constant]] ConstantBuffer<RISPushConstant_VRPG> pushConst;
[[vk::binding(RISBindingPoints_VRPG::eClusterData_Octree)]] RWStructuredBuffer<ClusterData_Octree_VRPG, ScalarDataLayout> ClusterData_Octree[];
[[vk::binding(RISBindingPoints_VRPG::eClusterInfo_Octree)]] RWStructuredBuffer<ClusterInfo_Octree_VRPG, ScalarDataLayout> ClusterInfo_Octree[];
[[vk::binding(RISBindingPoints_VRPG::eLightNodeData_Octree)]] RWStructuredBuffer<LightNodeData_Octree_VRPG, ScalarDataLayout> LightNodeData_Octree[];

[[vk::binding(RISBindingPoints_VRPG::eClusterInfo_SVO)]] RWStructuredBuffer<OctreeNodeInfo_VRPG> ClusterInfo_SVO;

[[vk::binding(RISBindingPoints_VRPG::eRISGlobalInfo)]] RWStructuredBuffer<RISGlobalInfo_VRPG, ScalarDataLayout> risGlobalInfoBuffer;
[[vk::binding(RISBindingPoints_VRPG::eGlobalInfo)]] RWStructuredBuffer<GlobalInfo_VRPG, ScalarDataLayout> GlobalInfoBuffer;

[[vk::binding(RISBindingPoints_VRPG::eClusterPairInfo)]] RWStructuredBuffer<ClusterPairInfo_VRPG, ScalarDataLayout> clusterPairInfoBuffer;
[[vk::binding(RISBindingPoints_VRPG::eClusterPairHitInfo)]] RWStructuredBuffer<ClusterPairHitInfo_VRPG, ScalarDataLayout> clusterPairHitTestInfoBuffer;

[[vk::binding(RISBindingPoints_VRPG::eCandidateSubTreeInfo)]] RWStructuredBuffer<CandidateSubTreeInfo_VRPG, ScalarDataLayout> candidateSubTreeInfoBuffer;
[[vk::binding(RISBindingPoints_VRPG::eCandidatePoolInfo)]] RWStructuredBuffer<CandidatePoolInfo_VRPG> candidatePoolInfoBuffer;
[[vk::binding(RISBindingPoints_VRPG::eCandidateLeafNodeData)]] RWStructuredBuffer<CandidateLeafNodeData_VRPG, ScalarDataLayout> candidateLeafNodeDataBuffer;

[[vk::binding(RISBindingPoints_VRPG::eCandidateSampleData)]] RWStructuredBuffer<CandidateSampleData_VRPG, ScalarDataLayout> candidateSampleDataBuffer;
[[vk::binding(RISBindingPoints_VRPG::eCandidateSamplePrefixWSum)]] RWStructuredBuffer<float> candidateSamplePrefixWSumBuffer;
//-------------------------------------------------------------------------------------------------------------------------
struct HitPayload_FzbWeight {
    float3 hitPos;
    float hit;
    float3 normal;
    float3 sampleDir;
    int materialIndex;
};
void traceRay(RayDesc ray, inout HitPayload_FzbWeight payload)
{
    // Initialize inline ray query with no special flags
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(topLevelAS, RAY_FLAG_NONE, 0xFF, ray);

    // Process all potential intersections along the ray
    while (q.Proceed())
    {
        // For non-opaque triangles, force them to be opaque (simplified alpha handling)
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit(); // Accept all intersections as solid
    }

    // Check if ray hit any geometry
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        // Extract intersection data from the committed hit
        float2 barycentricCoords = q.CommittedTriangleBarycentrics(); // (u,v) coordinates on triangle
        float4x3 worldToObject = q.CommittedWorldToObject4x3();       // Transform matrix
        float4x3 objectToWorld = q.CommittedObjectToWorld4x3();       // Inverse transform matrix
        int instanceIndex = q.CommittedInstanceIndex();               // Instance index in scene

        SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
        Instance instance = sceneInfo.instances[instanceIndex];         // Instance data
        // payload.material = sceneInfo.materials[instance.materialIndex]; // Material properties
        payload.materialIndex = instance.materialIndex;

        // Convert built-in barycentric coordinates to full barycentric coordinates
        const float3 barycentrics =
            float3(1.0 - barycentricCoords.x - barycentricCoords.y, barycentricCoords.x, barycentricCoords.y);

        // Process intersection data into world-space shading information
        // HitState hitState = getHitStateWithPositionFetch(barycentrics);
        float3 triPos[3];
        triPos = q.CommittedGetIntersectionTriangleVertexPositions();
        const float3 localPosition = triPos[0] * barycentrics.x + triPos[1] * barycentrics.y + triPos[2] * barycentrics.z;
        payload.hitPos = float3(mul(float4(localPosition, 1.0), objectToWorld));
        payload.hit = 1.0f;

        const float3 edge1 = triPos[1] - triPos[0];
        const float3 edge2 = triPos[2] - triPos[0];
        const float3 geoNormal = normalize(cross(edge1, edge2));
        // payload.normal = normalize(mul(worldToObject, geoNormal).xyz);
        payload.normal = normalize(mul(geoNormal, transpose(worldToObject)).xyz);
        // Make the geometric normal face the incoming ray. glTF triangle
        // winding is not guaranteed to match the normal partition; this is
        // shading orientation, not a post-hit rejection flip.
        if (dot(payload.normal, ray.Direction) > 0.0f)
            payload.normal = -payload.normal;
    }
    else payload.hit = 0.0f;
}
//--------------------------------------------------------------------------------------------------------------------------------------------------------
[numthreads(1, 1, 1)]
[shader("compute")]
void computeMain_dispatchGetCandidateLeafNodes() {
    GlobalInfoBuffer[0].cmd.x = (risGlobalInfoBuffer[0].clusterPairCount * 8 + 255) / 256;
}
//--------------------------------------------------------------------------------------------------------------------------------------------------------
struct LightLeafNode {
    AABB aabb;
    float3 radiance;
    float3 normal;

    float pdf;
    int nodeIndex;
};

groupshared uint groupClusterPairCount;

LightLeafNode getLightLeafNode(int warpLane, int layer, uint subTreeNodeIndex, float3 pos, uint randomSeed) {
    LightLeafNode leafNode;
    leafNode.pdf = 1.0f;
    leafNode.nodeIndex = -1;

    LightNodeData_Octree_VRPG node = LightNodeData_Octree[layer][subTreeNodeIndex];
    if (all(node.radiance == 0.0f)) {
        leafNode.aabb = node.aabb;
        leafNode.radiance = node.radiance;
        leafNode.normal = normalize(node.meanNormal.xyz);
        return leafNode;
    }
    if (layer == pushConst.lightOctreeMaxLayer) {
        leafNode.nodeIndex = subTreeNodeIndex;
        leafNode.aabb = node.aabb;
        leafNode.radiance = node.radiance;
        leafNode.normal = normalize(node.meanNormal.xyz);
        return leafNode;
    }

    int nodeIndex = subTreeNodeIndex;
    leafNode.pdf = 1.0f;
    for (; layer < pushConst.lightOctreeMaxLayer; ++layer) {
        node = LightNodeData_Octree[layer + 1][nodeIndex * 8 + (warpLane & 7)];

        float weight = 0.0f;
        if (any(node.radiance > 0.0f)) {
            float M = 1.0f;
            float G = 1.0f;
            float diagonalLength = length(node.aabb.maximum - node.aabb.minimum);
            float3 center = (node.aabb.maximum + node.aabb.minimum) * 0.5f;
            float d = max(length(pos - center), diagonalLength + 1e-3f);
            weight = dot(node.radiance, 1.0f);  //M * G * dot(node.radiance, 1.0f) / (d * d);
        }

        int blockLane = warpLane & 7;
        int blockFirstWarpLane = warpLane & ~7;

        float incl = weight;
        [unroll]
        for (int off = 1; off < 8; off *= 2) {
            float other = WaveReadLaneAt(incl, warpLane - off);
            if (blockLane >= off) incl += other;
        }

        float weightSum = WaveReadLaneAt(incl, blockFirstWarpLane + 7);
        if (weightSum == 0.0f) { leafNode.nodeIndex = -1; return leafNode; }

        float target = WaveReadLaneAt(rand(randomSeed), blockFirstWarpLane) * weightSum;
        uint belowBits = (WaveActiveBallot(incl <= target).x >> blockFirstWarpLane) & 0xFFu;
        int chosen = min((int)countbits(belowBits), 7);
        float chosenWeight = WaveReadLaneAt(weight, blockFirstWarpLane + chosen);

        nodeIndex = nodeIndex * 8 + chosen;
        leafNode.pdf *= chosenWeight / weightSum;
    }

    node = LightNodeData_Octree[pushConst.lightOctreeMaxLayer][nodeIndex];
    leafNode.aabb = node.aabb;
    leafNode.radiance = node.radiance;
    leafNode.normal = normalize(node.meanNormal.xyz);
    leafNode.nodeIndex = nodeIndex;
    return leafNode;
}

[numthreads(256, 1, 1)]
[shader("compute")]
void computeMain_getCandidateLeafNodes(uint threadIndex: SV_DispatchThreadID, uint threadGroupIndex: SV_GroupID, uint groupThreadIndex: SV_GroupThreadID) {
    if (groupThreadIndex == 0) groupClusterPairCount = risGlobalInfoBuffer[0].clusterPairCount;
    GroupMemoryBarrierWithGroupSync();
    int clusterPairCount = groupClusterPairCount;
    if (threadIndex >= clusterPairCount * 8) return;
    if (threadIndex == 0) GlobalInfoBuffer[0].cmd.x = (groupClusterPairCount * HITTEST_COUNT_VRPG + RIS_CLUSTER_PAIR_HITTEST_CS_THREADGROUP_SIZE - 1) / RIS_CLUSTER_PAIR_HITTEST_CS_THREADGROUP_SIZE;

    int clusterPairIndex = threadIndex / 8;
    ClusterPairInfo_VRPG clusterPairInfo = clusterPairInfoBuffer[clusterPairIndex];
    ClusterData_Octree_VRPG nodeData_G = ClusterData_Octree[clusterPairInfo.layerIndex_G][clusterPairInfo.nodeIndex_G];
    float3 centerPos_G = (nodeData_G.aabb.maximum + nodeData_G.aabb.minimum) * 0.5f;

    uint seed = xxhash32(uint3(clusterPairIndex, groupThreadIndex, (uint)pushConst.randomFrameIndex));
    LightLeafNode nodeData_E = getLightLeafNode(groupThreadIndex & 31, clusterPairInfo.layerIndex_E, clusterPairInfo.nodeIndex_E, centerPos_G, seed);
    if ((groupThreadIndex & 7) == 0) {
        clusterPairInfoBuffer[clusterPairIndex].leafNodeIndex_E = nodeData_E.nodeIndex;
        clusterPairInfoBuffer[clusterPairIndex].leafNodePdf = nodeData_E.pdf;

        CandidateSubTreeInfo_VRPG subTreeData;
        int candidateNodeIndex = clusterPairInfo.clusterIndex * Candidate_Samples_Count + clusterPairInfo.candidateNodeIndex;
        subTreeData.subTreeNodeIndex_layer = (clusterPairInfo.nodeIndex_E << 4) | clusterPairInfo.layerIndex_E;
        subTreeData.ESum = dot(LightNodeData_Octree[clusterPairInfo.layerIndex_E][clusterPairInfo.nodeIndex_E].radiance, 1.0f);
        const int subTreeLeafNodeCount = 1 << (3 * (int(pushConst.lightOctreeMaxLayer) - clusterPairInfo.layerIndex_E));
        subTreeData.leafStart = clusterPairInfo.nodeIndex_E * subTreeLeafNodeCount;
        subTreeData.leafEnd = subTreeData.leafStart + subTreeLeafNodeCount;
        candidateSubTreeInfoBuffer[candidateNodeIndex] = subTreeData;

        CandidateLeafNodeData_VRPG leafNodeData;
        leafNodeData.radiance = nodeData_E.radiance;
        leafNodeData.aabb = nodeData_E.aabb;
        candidateLeafNodeDataBuffer[candidateNodeIndex] = leafNodeData;
    }
}
//--------------------------------------------------------------------------------------------------------------------------------------------------------
groupshared ClusterPairInfo_VRPG groupClusterPairInfo_VRPGs[RIS_CLUSTER_PAIR_HITTEST_CS_THREADGROUP_SIZE / HITTEST_COUNT_VRPG];
groupshared ClusterData_Octree_VRPG groupNodeData_G[RIS_CLUSTER_PAIR_HITTEST_CS_THREADGROUP_SIZE / HITTEST_COUNT_VRPG];

[numthreads(RIS_CLUSTER_PAIR_HITTEST_CS_THREADGROUP_SIZE, 1, 1)]
[shader("compute")]
void computeMain_clusterPairHitTest(uint threadIndex: SV_DispatchThreadID, uint threadGroupIndex: SV_GroupID, uint groupThreadIndex: SV_GroupThreadID) {
    if (groupThreadIndex == 0) groupClusterPairCount = risGlobalInfoBuffer[0].clusterPairCount;
    GroupMemoryBarrierWithGroupSync();

    int clusterPairCount = groupClusterPairCount;
    if (groupThreadIndex < RIS_CLUSTER_PAIR_HITTEST_CS_THREADGROUP_SIZE / HITTEST_COUNT_VRPG) {
        int groupClusterPairStartIndex = threadGroupIndex * RIS_CLUSTER_PAIR_HITTEST_CS_THREADGROUP_SIZE / HITTEST_COUNT_VRPG;
        if (groupThreadIndex + groupClusterPairStartIndex < clusterPairCount) {
            ClusterPairInfo_VRPG clusterPairInfo = clusterPairInfoBuffer[groupClusterPairStartIndex + groupThreadIndex];
            groupClusterPairInfo_VRPGs[groupThreadIndex] = clusterPairInfo;
            groupNodeData_G[groupThreadIndex] = ClusterData_Octree[clusterPairInfo.layerIndex_G][clusterPairInfo.nodeIndex_G];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (threadIndex >= clusterPairCount * HITTEST_COUNT_VRPG) return;
    if (threadIndex == 0) GlobalInfoBuffer[0].cmd.x = clusterPairCount;

    int clusterPairIndex = threadIndex / HITTEST_COUNT_VRPG;
    int hitTestIndex = threadIndex & (HITTEST_COUNT_VRPG - 1);
    ClusterPairInfo_VRPG clusterPairInfo = groupClusterPairInfo_VRPGs[groupThreadIndex / HITTEST_COUNT_VRPG];
    if (clusterPairInfo.leafNodeIndex_E == -1) {
        clusterPairHitTestInfoBuffer[clusterPairIndex * HITTEST_COUNT_VRPG + hitTestIndex].isHit = -1.0f;
        return;
    }
    // CC-PANEL: couple the 8-hit quadrature panel across all candidate cut nodes of
    // the same G cluster. Every lane still has a uniform marginal; only the common
    // relative error across sibling candidates is removed.
    uint seed = xxhash32(uint3(clusterPairInfo.clusterIndex, hitTestIndex, (uint)pushConst.randomFrameIndex));
    ClusterData_Octree_VRPG nodeData_G = groupNodeData_G[groupThreadIndex / HITTEST_COUNT_VRPG];
    LightNodeData_Octree_VRPG nodeData_E = LightNodeData_Octree[pushConst.lightOctreeMaxLayer][clusterPairInfo.leafNodeIndex_E];
    bool isPrintf = pushConst.frameIndex == 0 && clusterPairInfo.clusterIndex == 1459;

    float3 randXYZ = float3(rand(seed), rand(seed), rand(seed));
    float3 samplePoint_G = randXYZ * (nodeData_G.aabb.maximum - nodeData_G.aabb.minimum) + nodeData_G.aabb.minimum;

    uint octreeLayerNode = 1 << (3 * clusterPairInfo.layerIndex_G);
    uint normalIndex = clusterPairInfo.nodeIndex_G / octreeLayerNode;
    float plusMinusSign = float(normalIndex & 1u) * 2.0f - 1.0f;
    float3 normal_G;
    normal_G.x = (1.0f - sign(normalIndex & 6u)) * plusMinusSign;
    normal_G.y = ((normalIndex & 2u) >> 1) * plusMinusSign;
    normal_G.z = ((normalIndex & 4u) >> 2) * plusMinusSign;

    randXYZ = float3(rand(seed), rand(seed), rand(seed));
    float3 samplePoint_E = randXYZ * (nodeData_E.aabb.maximum - nodeData_E.aabb.minimum) + nodeData_E.aabb.minimum;
    float3 sampleDir = normalize(samplePoint_G - samplePoint_E);
    samplePoint_E = getAABBPoint(nodeData_E.aabb, samplePoint_E, sampleDir);

    HitPayload_FzbWeight hitPayload;
    hitPayload.hit = -1.0f;
    hitPayload.sampleDir = sampleDir;

    bool hitTestAble = dot(nodeData_E.meanNormal.xyz, sampleDir) > 0.0f;
    hitTestAble &= dot(-sampleDir, normal_G) > 0.0f;
    if (hitTestAble) {
        RayDesc ray;
        ray.Direction = sampleDir;
        ray.Origin = samplePoint_E + sampleDir * 0.00001f;
        ray.TMin = 0.001;
        ray.TMax = INFINITE;
        traceRay(ray, hitPayload);
        if (hitPayload.hit > 0.0f) {
            bool check = true;  //checkOcclusion(samplePoint_E, hitPayload.hitPos, nodeData_G.aabb);
            check &= checkPointInAABBVrpg(hitPayload.hitPos, nodeData_G.aabb);
            check &= dot(hitPayload.normal, -sampleDir) > 0.0f;
            check &= all(GetPrincipalAxis(hitPayload.normal) == GetPrincipalAxis(normal_G)); // dot(hitPayload.normal, normal_G) > 0.707f;
            if (!check) hitPayload.hit = -2.0f;
        }
    }

    ClusterPairHitInfo_VRPG hitInfo;
    hitInfo.pos_G = hitPayload.hitPos;
    hitInfo.isHit = hitPayload.hit;
    hitInfo.normal_G = hitPayload.normal;
    hitInfo.materialIndex = hitPayload.materialIndex;
    hitInfo.sampleDir = hitPayload.sampleDir;
    hitInfo.d = distance(samplePoint_E, samplePoint_G);
    hitInfo.cosine = max(dot(-hitPayload.sampleDir, hitPayload.normal), 0.0f);
    hitInfo.cosine_Light = max(dot(hitPayload.sampleDir, nodeData_E.meanNormal.xyz), 0.0f);
    clusterPairHitTestInfoBuffer[clusterPairIndex * HITTEST_COUNT_VRPG + hitTestIndex] = hitInfo;
}
//--------------------------------------------------------------------------------------------------------------------------------------------------------

groupshared uint groupClusterCount;

[numthreads(RIS_GET_CANDIDATE_NODE_WEIGHTS_CS_THREADGROUP_SIZE, 1, 1)]
[shader("compute")]
void computeMain_getCandidateNodeWeight(uint threadIndex: SV_DispatchThreadID, uint threadGroupIndex: SV_GroupID, uint groupThreadIndex: SV_GroupThreadID) {
    // One warp per cluster pair: 32 lanes cover 4 outgoing directions x 8 hit tests per batch,
    // looping over the 16 batches of OUTGOING_COUNT_VRPG. Per-lane uniform data (cluster pair,
    // leaf node, hit info, material) is loaded once and reused for all batches.
    const int clusterPairIndex = threadGroupIndex;
    const int lane = int(groupThreadIndex) & 31;
    const int hitTestIndex = lane & (HITTEST_COUNT_VRPG - 1);
    const int laneHit = hitTestIndex;
    const int clusterPairCount = int(risGlobalInfoBuffer[0].clusterPairCount);
    const int clusterCount = int(GlobalInfoBuffer[0].ClusterCount);
    if (threadIndex == 0) GlobalInfoBuffer[0].cmd.x = OUTGOING_COUNT_VRPG * clusterCount;
    if (clusterPairIndex >= clusterPairCount) return;

    const ClusterPairInfo_VRPG clusterPairInfo = clusterPairInfoBuffer[clusterPairIndex];
    const bool pairValid = clusterPairInfo.leafNodeIndex_E >= 0;
    LightNodeData_Octree_VRPG leafNodeData_E;
    if (pairValid) leafNodeData_E = LightNodeData_Octree[pushConst.lightOctreeMaxLayer][clusterPairInfo.leafNodeIndex_E];
    if (!pairValid || all(leafNodeData_E.radiance == 0.0f)) {
        // No clear pass any more: explicitly zero this pair's candidate weights for every outgoing.
        // K is fixed at 32; one lane per outgoing row. The old lane+o*32
        // loop wrote rows 32..63 and could corrupt the next cluster's table.
        int outgoingIndex = lane;
        int candidateIndex = outgoingIndex * clusterCount * Candidate_Samples_Count +
                             clusterPairInfo.clusterIndex * Candidate_Samples_Count + clusterPairInfo.candidateNodeIndex;
        CandidateSampleData_VRPG zeroData; zeroData.w = 0.0f; zeroData.p_hat = 0.0f;
        candidateSampleDataBuffer[candidateIndex] = zeroData;
        return;
    }

    const ClusterPairHitInfo_VRPG hitInfo = clusterPairHitTestInfoBuffer[clusterPairIndex * HITTEST_COUNT_VRPG + hitTestIndex];

    BSDFMaterial material;
    const bool hasHit = hitInfo.isHit > 0;
    if (hasHit) material = pushConst.sceneInfoAddress[0].materials[hitInfo.materialIndex];

    float3 tangent, bitangent;
    orthonormalBasis(hitInfo.normal_G, tangent, bitangent);
    float3x3 TBN_G = float3x3(tangent, bitangent, hitInfo.normal_G);

    const float p = clusterPairInfo.leafNodePdf;
    const float3 leafRadiance = leafNodeData_E.radiance;
    const int clusterIndex = clusterPairInfo.clusterIndex;
    const int candidateNodeIndex = clusterPairInfo.candidateNodeIndex;
    const int blockBase = lane & ~(HITTEST_COUNT_VRPG - 1);
    const int outgoingInBatch = lane / HITTEST_COUNT_VRPG; // 0..3

    float3x3 binRotation = float3x3(1.0f);
    if (pushConst.useOutgoingRotation == 1)
        binRotation = vrpgClusterOutgoingRotation(clusterPairInfo.clusterIndex);
    else if (pushConst.useOutgoingRotation == 2)
        binRotation = vrpgClusterTemporalRotation(clusterPairInfo.clusterIndex, uint(pushConst.randomFrameIndex));
    [loop]
    for (int batch = 0; batch < OUTGOING_COUNT_VRPG / 4; ++batch) {
        const int outgoingIndex = batch * 4 + outgoingInBatch;
        float3 f = 0.0f;
        if (hasHit) {
            float3 outgoing = mul(getOutgoing_VRPG(outgoingIndex, OUTGOING_COUNT_VRPG), binRotation);
            float3 bsdf = getBSDF(material, -hitInfo.sampleDir, hitInfo.normal_G, outgoing, TBN_G, true);
            float d = hitInfo.d;
            f = leafRadiance * bsdf * hitInfo.cosine * hitInfo.cosine_Light / max(d * d, 1e-3f);
        }

        // 8-lane tree reduction (same order as before); only laneHit == 0 is used.
        [unroll]
        for (int offset = HITTEST_COUNT_VRPG / 2; offset > 0; offset /= 2) {
            f += WaveReadLaneAt(f, uint(blockBase + laneHit + offset));
        }

        if (laneHit == 0) {
            f /= HITTEST_COUNT_VRPG;
            float p_hat = dot(f, 1.0f);
            CandidateSampleData_VRPG candidateNodeData;
            candidateNodeData.w = p_hat > 0.0f ? p_hat / max(p, 1e-6f) : 0.0f;
            candidateNodeData.p_hat = p_hat;
            int candidateIndex = outgoingIndex * clusterCount * Candidate_Samples_Count +
                                 clusterIndex * Candidate_Samples_Count + candidateNodeIndex;
            candidateSampleDataBuffer[candidateIndex] = candidateNodeData;
        }
    }
}

//--------------------------------------------------------------------------------------------------------------------------------------------------------
groupshared float groupWSums[Candidate_Samples_Count / 32];

[numthreads(Candidate_Samples_Count, 1, 1)]
[shader("compute")]
void computeMain_createCandidatePrefixWSum(uint threadIndex: SV_DispatchThreadID, uint threadGroupIndex: SV_GroupID, uint groupThreadIndex: SV_GroupThreadID) {
    if (groupThreadIndex == 0) groupClusterCount = GlobalInfoBuffer[0].ClusterCount;
    GroupMemoryBarrierWithGroupSync();
    int clusterCount = int(groupClusterCount);

    int clusterIndex = threadGroupIndex % clusterCount;
    int outgoingIndex = threadGroupIndex / clusterCount;
    int candidateNodeIndex = groupThreadIndex;

    int candidateNodeGlobalIndex = outgoingIndex * clusterCount * Candidate_Samples_Count + clusterIndex * Candidate_Samples_Count + candidateNodeIndex;
    // The init pass no longer clears the whole candidate weight table; mask the stale slots.
    const int nodeCount = int(candidatePoolInfoBuffer[clusterIndex].candidateNodeCount);
    float w = candidateNodeIndex < nodeCount ? candidateSampleDataBuffer[candidateNodeGlobalIndex].w : 0.0f;

    int warpIndex = groupThreadIndex / 32;
    int warpLane = groupThreadIndex & 31;
    float incl = w;
    [unroll]
    for (int off = 1; off < 32; off *= 2) {
        float other = WaveReadLaneAt(incl, warpLane - off);
        if (warpLane >= off) incl += other;
    }
    if (warpLane == 31) groupWSums[warpIndex] = incl;
    GroupMemoryBarrierWithGroupSync();

    for (int i = 0; i < warpIndex; ++i) incl += groupWSums[i];
    candidateSamplePrefixWSumBuffer[candidateNodeGlobalIndex] = incl;
}
