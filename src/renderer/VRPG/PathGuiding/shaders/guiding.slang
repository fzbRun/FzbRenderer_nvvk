#pragma once
#include "feature/PathTracing/shaders/pathTracingCommon.slang"
#include "renderer/VRPG/PathGuiding/PathGuidingShaderio.h"
#include "renderer/VRPG/RIS/RISShaderio.h"
#include "renderer/VRPG/shaders/VRPGCommon.slang"
#include "renderer/VRPG/PathGuiding/shaders/common.slang"
#include "renderer/VRPG/shaders/outgoingRotation.slang"

//---------------------------------------------------------------------------------------------------
struct VRSampleData {
    float pdf;
    float wSum;
    float3 sampleDir;
    int nodeLabel_G;
    int outgoingIndex;
    AABB aabb;
    int normalIndex;
};
//----------------------------------------------Sample Function----------------------------------------------
bool SphericalRectangleSample(AABB aabb, float3 hitPos, inout uint randomSeed, inout float3 sampleDir, inout float pdf, uint2 threadIndex) {
    float3 distance = aabb.maximum - aabb.minimum;
    float3 nodeDirection = (aabb.maximum + aabb.minimum) * 0.5f - hitPos;

    float3 edge0 = float3(distance.x, 0.0f, 0.0f);
    float3 edge1 = float3(0.0f, distance.y, 0.0f);
    float3 edge2 = float3(0.0f, 0.0f, distance.z);

    float3 face0StartPos = aabb.minimum;
    face0StartPos.x += nodeDirection.x < 0 ? distance.x : 0.0f; // in left
    float3 face1StartPos = aabb.minimum;
    face1StartPos.y += nodeDirection.y < 0 ? distance.y : 0.0f; // in bottom
    float3 face2StartPos = aabb.minimum;
    face2StartPos.z += nodeDirection.z < 0 ? distance.z : 0.0f; // in back

    Quadrilateral_initialization quad0 = initQuadrilateral(hitPos, face0StartPos, edge2, edge1);
    quad0.S = isnan(quad0.S) ? 0.0f : quad0.S;
    Quadrilateral_initialization quad1 = initQuadrilateral(hitPos, face1StartPos, edge0, edge2);
    quad1.S = isnan(quad1.S) ? 0.0f : quad1.S;
    Quadrilateral_initialization quad2 = initQuadrilateral(hitPos, face2StartPos, edge0, edge1);
    quad2.S = isnan(quad2.S) ? 0.0f : quad2.S;

    float sphericalRectangleSampleProbability = 1.0f;
    float selectFaceProbability = rand(randomSeed);
    float randomU = rand(randomSeed); float randomV = rand(randomSeed);

    // The occurrence of this all-0 situation indicates that hitPos is located on the sampling plane, and we degenerate to BSDF sampling
    if (quad0.S + quad1.S + quad2.S == 0.0f) return false;
    else {
        float3 sphereQuadrilateralSolidAngle = float3(quad0.S, quad1.S, quad2.S);
        sphereQuadrilateralSolidAngle /= quad0.S + quad1.S + quad2.S;
        Quadrilateral_initialization sampleQuad;
        if (selectFaceProbability <= sphereQuadrilateralSolidAngle.x) {
            sampleQuad = quad0;
            sphericalRectangleSampleProbability *= sphereQuadrilateralSolidAngle.x;
        }
        else if (selectFaceProbability <= 1.0f - sphereQuadrilateralSolidAngle.z) {
            sampleQuad = quad1;
            sphericalRectangleSampleProbability *= sphereQuadrilateralSolidAngle.y;
        }
        else {
            sampleQuad = quad2;
            sphericalRectangleSampleProbability *= sphereQuadrilateralSolidAngle.z;
        }

        pdf *= sphericalRectangleSampleProbability;
        sampleDir = normalize(sphericalRectangleSample(sampleQuad, randomU, randomV, pdf)); // p *= 1 / quad.s

        // if (pushConst.frameIndex == 1 && all(threadIndex == uint2(740, 62))) {
        //     printf("pdf: %f, faceSelectPdf: %f, srPdf: %f\naabb: %f %f %f %f %f %f\n\n",
        //         pdf, sphericalRectangleSampleProbability, 1 / sampleQuad.S,
        //         aabb.minimum.x, aabb.minimum.y, aabb.minimum.z,
        //         aabb.maximum.x, aabb.maximum.y, aabb.maximum.z,
        //     );
        // }
    }

    return true;
}
// Same octree index, but the per-level 1/2 and 1/8 divisions become shifts (voxelCount is always
// a power of two, offset is in {0,1}), which avoids the runtime integer divisions in the loop.
int getNodeIndex_E(float3 hitPos, float3 hitNormal) {
    int3 voxelIndex = int3((hitPos - pushConst.lightVGBStartPos_Size.xyz) / pushConst.lightVGBVoxelSize.xyz);
    const int maxLayer = pushConst.lightMaxOctreeLayer;
    const int voxelCount = 1 << maxLayer;
    voxelIndex = clamp(voxelIndex, 0, voxelCount - 1);
    int voxelTotalCount = voxelCount * voxelCount * voxelCount;

    const uint normalIndex = getNormalIndex(hitNormal);
    int nodeIndex_E = voxelTotalCount * int(normalIndex);

    int shift = maxLayer;
    while (voxelTotalCount > 1) {
        --shift;
        voxelTotalCount >>= 3;

        const int3 offset = voxelIndex >> shift;

        nodeIndex_E += offset.z * 4 * voxelTotalCount;
        voxelIndex.z -= offset.z << shift;

        nodeIndex_E += offset.y * 2 * voxelTotalCount;
        voxelIndex.y -= offset.y << shift;

        nodeIndex_E += offset.x * voxelTotalCount;
        voxelIndex.x -= offset.x << shift;
    }

    return nodeIndex_E;
}
int getGlobalGLabelFromInfo(int2 info) {
    if (info.x < 0) return -1;
    int label = 0;
    for (int l = 0; l < info.x; ++l) {
        label += GlobalInfoBuffer[0].layerInfos_G[l].indivisibleNodeCount;
    }
    label += (ClusterInfo_Octree[info.x][info.y].label_indivisible >> 1) - 1;
    return label;
}

// Uniform disk sample in the tangent plane of the current G cluster, then
// choose the candidate G cluster containing the jittered point.
// Score of a candidate G cluster for the cosine based jitter. meanNormal is the averaged normal
// whose length is the coherence (1 = perfectly aligned normals, 0 = mixed/crease). The score is the
// direction cosine weighted by both coherences and by a smooth spatial falloff of the jittered
// point to the candidate AABB. A negative result means "do not use this candidate".
// Jitter score with the per-cluster invariants (reference coherence, inverse squared radius) and the
// candidate AABB passed in, so the 4-neighbour loop does not recompute them for every candidate.
float vrpgClusterJitterScore(float3 refNormal, float coherenceRef, float3 candNormal, float coherenceCandidate,
                                 float3 p, float invRadius2, AABB candAABB)
{
    if (coherenceRef <= 1e-6f || coherenceCandidate <= 1e-6f)
        return -1.0f;

    const float cosine = dot(refNormal, candNormal) / (coherenceRef * coherenceCandidate);
    const float similarity = max(0.0f, cosine);
    if (similarity < VRPG_COSINE_MIN_DOT)
        return -1.0f;

    const float3 center = (candAABB.minimum + candAABB.maximum) * 0.5f;
    const float d2 = dot(p - center, p - center);
    const float falloff = 1.0f / (1.0f + d2 * invRadius2);

    return (similarity * similarity)
         * clamp(coherenceRef, 0.0f, 1.0f) * clamp(coherenceCandidate, 0.0f, 1.0f) * falloff;
}

// Same score, but the candidate center/coherence come from the precomputed nearby cache.
float vrpgClusterJitterScoreCached(float3 refNormal, float coherenceRef, float3 candNormal, float coherenceCandidate,
                                   float3 candCenter, float3 p, float invRadius2)
{
    if (coherenceRef <= 1e-6f || coherenceCandidate <= 1e-6f)
        return -1.0f;

    const float cosine = dot(refNormal, candNormal) / (coherenceRef * coherenceCandidate);
    const float similarity = max(0.0f, cosine);
    if (similarity < VRPG_COSINE_MIN_DOT)
        return -1.0f;

    const float d2 = dot(p - candCenter, p - candCenter);
    const float falloff = 1.0f / (1.0f + d2 * invRadius2);

    return (similarity * similarity)
         * clamp(coherenceRef, 0.0f, 1.0f) * clamp(coherenceCandidate, 0.0f, 1.0f) * falloff;
}

int sampleJitteredClusterG(int currentNodeLabel, int currentLayer, int currentNodeIndex, float3 hitPos, float materialRoughness, inout uint randomSeed) {
    ClusterData_Octree_VRPG currentNode = ClusterData_Octree[currentLayer][currentNodeIndex];
    // With the jitter disabled the jittered point degenerates to the hit position, so the current
    // cluster always wins. Consume the same two randoms to keep the random stream unchanged.
    if (pushConst.jitterRadiusScale <= 0.0f)
    {
        rand(randomSeed); rand(randomSeed);
        return currentNodeLabel;
    }
    float3 normal = normalize(currentNode.meanNormal.xyz + float3(1e-8f));

    float3 tangent, bitangent;
    orthonormalBasis(normal, tangent, bitangent);

    // Smooth surfaces have a narrow BSDF lobe: keep the jitter disk small.
    // Rough surfaces can afford a wider spatial blend.
    float roughness = clamp(materialRoughness, 0.0f, 1.0f);
    float roughnessScale = 0.1f + 0.9f * roughness;
    float radius = max(length(currentNode.aabb.maximum - currentNode.aabb.minimum) *
                       pushConst.jitterRadiusScale * roughnessScale, 1e-5f);
    float r = radius * sqrt(rand(randomSeed));
    float theta = 2.0f * M_PI * rand(randomSeed);
    float3 jitteredPos = hitPos + (cos(theta) * tangent + sin(theta) * bitangent) * r;

    const int clusterCount = int(GlobalInfoBuffer[0].ClusterCount);
    if (currentNodeLabel < 0 || currentNodeLabel >= clusterCount || clusterCount <= 0)
        return currentNodeLabel;

    // Hoist the per-cluster invariants out of the candidate loop.
    const float coherenceRef = length(currentNode.meanNormal.xyz);
    const float invRadius2 = 1.0f / max(radius * radius, 1e-12f);
    int selectedLabel = currentNodeLabel;
    float bestScore = vrpgClusterJitterScore(currentNode.meanNormal.xyz, coherenceRef,
                                                 currentNode.meanNormal.xyz, coherenceRef,
                                                 jitteredPos, invRadius2, currentNode.aabb);
    // Candidate score/label come from the precomputed nearby cache (nearbyClusterExtra), so the
    // hot path needs one small load per neighbour instead of ClusterData_Octree + label walks.
    for (int i = 0; i < VRPG_NEARBY_CLUSTER_COUNT; ++i) {
        NearbyClusterExtraInfo_VRPG extra = NearbyClusterInfoBuffer[currentNodeLabel].nearbyClusterExtra[i];
        if (extra.label < 0 || extra.label >= clusterCount) continue;
        float score = vrpgClusterJitterScoreCached(currentNode.meanNormal.xyz, coherenceRef,
                                                  extra.meanNormal, length(extra.meanNormal),
                                                  extra.center, jitteredPos, invRadius2);
        if (score > bestScore) {
            bestScore = score;
            selectedLabel = extra.label;
        }
    }
    return selectedLabel;
}

bool getNodeAABB_E_VRPG(inout VRSampleData sampleData, inout HitPayload_VRPG payload, uint2 threadIndex) {

    if (payload.material.type == uint(MaterialType::Dielectric) ||
        payload.material.type == uint(MaterialType::RoughDielectric)) return false;

    float3 geoNormal = payload.isExt ? payload.hitNormal : -payload.hitNormal;
    uint normalIndex = getNormalIndex(geoNormal);
    float3 hitPos = payload.hitPos;

    ClusterInfo_Octree_VRPG nodeInfo_G = ClusterInfo_Octree[0][normalIndex];
    int nodeLabel_G = int(nodeInfo_G.label_indivisible >> 1) - 1;
    bool hasData = nodeLabel_G >= 0;
    if (!hasData) return false;

    bool indivisible = (nodeInfo_G.label_indivisible & 1u) == 1;
    bool hitIndivisible = false;
    int layerIndex_G = 0; int nodeIndex_G = normalIndex;
    // Fast path: lookup the G cluster from the per-voxel label grid built by
    // GeometryClustering::createClusterLabelGrid (1 load instead of walking the cluster octree).
    // Hits outside the geometry VGB fall through to the traversal below; an invalid grid entry means
    // there is no cluster data at this voxel, which is exactly what the traversal would report.
    {
        const uint resolution = uint(pushConst.VGBStartPos_Size.w);
        const uint voxelTotalCount = resolution * resolution * resolution;
        const float3 rel = (hitPos - pushConst.VGBStartPos_Size.xyz) / pushConst.VGBVoxelSize;
        const int3 vi = int3(floor(rel));
        if (all(vi >= int3(0)) && all(vi < int3(int(resolution)))) {
            const uint voxelLinear = uint(vi.x) + resolution * (uint(vi.y) + resolution * uint(vi.z));
            const uint2 entry = ClusterLabelGrid[normalIndex * voxelTotalCount + voxelLinear];
            const int gridLabel = int(entry.x);
            const int gridLayer = int(entry.y & 15u);
            const int gridNode = int(entry.y >> 4);
            if (gridLabel >= 0 && gridLabel < int(GlobalInfoBuffer[0].ClusterCount)) {
                nodeLabel_G = gridLabel;
                layerIndex_G = gridLayer;
                nodeIndex_G = gridNode;
                hitIndivisible = true;
            } else {
                return false; // no cluster data at this voxel
            }
        }
    }
    if (!hitIndivisible) {
        if (indivisible) hitIndivisible = true;
        else {
        nodeLabel_G = GlobalInfoBuffer[0].layerInfos_G[0].indivisibleNodeCount;

        float3 nodeSize = pushConst.VGBVoxelSize * (1 << (pushConst.maxOctreeLayer - 1));
        float3 nodeStartPos = pushConst.VGBStartPos_Size.xyz;

        for (layerIndex_G = 1; layerIndex_G <= pushConst.maxOctreeLayer; ++layerIndex_G) {
            int3 nodeIndex3 = min(int3((hitPos - nodeStartPos) / nodeSize), 1);
            int subNodeIndex = nodeIndex3.z * 4 + nodeIndex3.y * 2 + nodeIndex3.x;
            nodeIndex_G = nodeIndex_G * 8 + subNodeIndex;

            hasData = true;
            indivisible = false;
            int nodeLayerLabel = 0;
            nodeInfo_G = ClusterInfo_Octree[layerIndex_G][nodeIndex_G];

            nodeLayerLabel = int(nodeInfo_G.label_indivisible >> 1) - 1;
            hasData = nodeLayerLabel >= 0;
            indivisible = (nodeInfo_G.label_indivisible & 1u) == 1;

            if (!hasData) break;
            if (indivisible) {
                nodeLabel_G += nodeLayerLabel;
                hitIndivisible = true;
                break;
            }
            nodeLabel_G += GlobalInfoBuffer[0].layerInfos_G[layerIndex_G].indivisibleNodeCount;
            nodeStartPos += nodeIndex3 * nodeSize;
            nodeSize /= 2.0f;
        }
    }
    }
    if (!hitIndivisible) return false;

    #if VRPG_JITTER_SAMPLING == 1
    {
        float materialRoughness = payload.material.roughness;
        if (payload.material.type == uint(MaterialType::Diffuse)) materialRoughness = 1.0f;
        nodeLabel_G = sampleJitteredClusterG(nodeLabel_G, layerIndex_G, nodeIndex_G, hitPos, materialRoughness, payload.randomSeed);
    }
    #endif

    // The random rotation is still consumed to keep the random stream identical, but the outgoing
    // bin is picked deterministically (nearest front-facing Fibonacci bin). The stochastic 9-tap
    // rotation of inverseSF was ~7% of the whole PathGuiding pass and does not change the estimate:
    // the sampling pdf is evaluated with the same (table) index, so any bin choice stays unbiased.
    rand(payload.randomSeed);
    float3x3 binRotation = float3x3(1.0f);
    if (pushConst.padding1 == 1)
        binRotation = vrpgClusterOutgoingRotation(nodeLabel_G);
    else if (pushConst.padding1 == 2)
        binRotation = vrpgClusterTemporalRotation(nodeLabel_G, uint(pushConst.randomFrameIndex));
    float3 outgoing = mul(binRotation, payload.outgoing);
    float3 hitNormal = mul(binRotation, payload.hitNormal);
    int outgoingIndex = int(inverseOutgoing_VRPG(outgoing, OUTGOING_COUNT_VRPG, hitNormal));

    uint ClusterCount = GlobalInfoBuffer[0].ClusterCount;

    // Spatiotemporal reservoir: one selected sample per (outgoing, G).
    #if (VRPG_SPATIAL_REUSE || VRPG_TEMPORAL_REUSE)
    {
        int reservoirIndex = nodeLabel_G * OUTGOING_COUNT_VRPG + outgoingIndex;
        if (reservoir.weight <= 0.0f || reservoir.p_hat <= 0.0f) return false;

        sampleData.wSum = reservoir.weight;
        sampleData.aabb = reservoir.aabb;
        sampleData.normalIndex = reservoir.normalIndex;
        sampleData.nodeLabel_G = nodeLabel_G;
        sampleData.outgoingIndex = outgoingIndex;
        sampleData.pdf = reservoir.p_hat / reservoir.weight;
        return SphericalRectangleSample(sampleData.aabb, payload.hitPos, payload.randomSeed,
                                        sampleData.sampleDir, sampleData.pdf);
    }
    #endif

    int candidateNodeStartIndex = outgoingIndex * ClusterCount * Candidate_Samples_Count + nodeLabel_G * Candidate_Samples_Count;
    float wSum = candidateSamplePrefixWSumBuffer[candidateNodeStartIndex + Candidate_Samples_Count - 1];
    if (wSum == 0.0f) return false;

    float randomNumber = rand(payload.randomSeed) * wSum;
    int lo = 0;
    int hi = Candidate_Samples_Count - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (randomNumber < candidateSamplePrefixWSumBuffer[candidateNodeStartIndex + mid]) hi = mid;
        else lo = mid + 1;
    }
    int candidateIndex = lo;

    sampleData.wSum = wSum;
    #ifdef SpatialReuse_VRPG
    #if (VRPG_SPATIAL_REUSE || VRPG_TEMPORAL_REUSE)
    sampleData.pdf = candidateSampleData2Buffer[candidateNodeStartIndex + candidateIndex].p_hat / wSum;
    sampleData.aabb = candidateSampleAABBBuffer[candidateNodeStartIndex + candidateIndex];
    #else
    sampleData.pdf = candidateSampleDataBuffer[candidateNodeStartIndex + candidateIndex].p_hat / wSum;
    sampleData.aabb = candidateLeafNodeDataBuffer[nodeLabel_G * Candidate_Samples_Count + candidateIndex].aabb;
    #endif
    #else
    sampleData.pdf = candidateSampleDataBuffer[candidateNodeStartIndex + candidateIndex].p_hat / wSum;
    sampleData.aabb = candidateLeafNodeDataBuffer[nodeLabel_G * Candidate_Samples_Count + candidateIndex].aabb;
    #endif
    
    sampleData.nodeLabel_G = nodeLabel_G;
    sampleData.outgoingIndex = outgoingIndex;

    int subTreeNodeIndex_layer = candidateSubTreeDataBuffer[nodeLabel_G * Candidate_Samples_Count + candidateIndex].subTreeNodeIndex_layer;
    int subTreeLayer = subTreeNodeIndex_layer & 15;
    if (subTreeLayer == -1) return false;

    int subTreeIndex = subTreeNodeIndex_layer >> 4;
    int subTreeLayerNodeCount = (1 << (3 * subTreeLayer));
    sampleData.normalIndex = subTreeIndex / subTreeLayerNodeCount;


    return SphericalRectangleSample(sampleData.aabb, payload.hitPos, payload.randomSeed, sampleData.sampleDir, sampleData.pdf);
}

float getPgPdf_SPReuse(float wSum, float3 bsdfSamplePos, float3 bsdfSampleNormal, float3 hitPos, float3 sampleDir, float3 bsdf_cosine, uint2 threadIndex) {
    uint nodeIndex_E = getNodeIndex_E(bsdfSamplePos, bsdfSampleNormal);
    LightNodeData_Octree_VRPG nodeData_E = LightNodeData_Octree[pushConst.lightMaxOctreeLayer][nodeIndex_E];
    float cosine_Light = max(dot(bsdfSampleNormal, -sampleDir), 0.0f);
    float d = distance(bsdfSamplePos, hitPos);
    float3 f = nodeData_E.radiance * bsdf_cosine * cosine_Light / max(d * d, 1e-3f);
    float p_hat = dot(f, 1.0f);
    if (p_hat == 0.0f) return 0.0f;
    float pdf = p_hat / wSum;

    // getPdf from Sphere sample
    {
        float3 distance = nodeData_E.aabb.maximum - nodeData_E.aabb.minimum;
        float3 nodeDirection = (nodeData_E.aabb.maximum + nodeData_E.aabb.minimum) * 0.5f - hitPos;

        float3 edge0 = float3(distance.x, 0.0f, 0.0f);
        float3 edge1 = float3(0.0f, distance.y, 0.0f);
        float3 edge2 = float3(0.0f, 0.0f, distance.z);

        float3 face0StartPos = nodeData_E.aabb.minimum;
        face0StartPos.x += nodeDirection.x < 0 ? distance.x : 0.0f; // in left
        float3 face1StartPos = nodeData_E.aabb.minimum;
        face1StartPos.y += nodeDirection.y < 0 ? distance.y : 0.0f; // in bottom
        float3 face2StartPos = nodeData_E.aabb.minimum;
        face2StartPos.z += nodeDirection.z < 0 ? distance.z : 0.0f; // in back

        Quadrilateral_initialization quad0 = initQuadrilateral(hitPos, face0StartPos, edge2, edge1);
        quad0.S = isnan(quad0.S) ? 0.0f : quad0.S;
        Quadrilateral_initialization quad1 = initQuadrilateral(hitPos, face1StartPos, edge0, edge2);
        quad1.S = isnan(quad1.S) ? 0.0f : quad1.S;
        Quadrilateral_initialization quad2 = initQuadrilateral(hitPos, face2StartPos, edge0, edge1);
        quad2.S = isnan(quad2.S) ? 0.0f : quad2.S;

        float solidAngleSum = quad0.S + quad1.S + quad2.S;
        if (solidAngleSum == 0.0f) pdf = 0.0f;
        else pdf /= solidAngleSum;
    }

    return pdf;
}

float getPgPdf(float wSum, int label_G, int outgoingIndex, float3 bsdfSamplePos, float3 bsdfSampleNormal, float3 hitPos, float3 sampleDir, float3 bsdf_cosine) {
    // Cheap early outs before the 32-candidate search / E-node lookups: in both cases the
    // returned pdf is zero, so the work would be wasted.
    if (!(wSum > 0.0f)) return 0.0f;
    if (max(max(bsdf_cosine.x, bsdf_cosine.y), bsdf_cosine.z) <= 0.0f) return 0.0f;

    int gCount = int(GlobalInfoBuffer[0].ClusterCount);
    if (label_G < 0 || label_G >= gCount || outgoingIndex < 0 || outgoingIndex >= OUTGOING_COUNT_VRPG) return 0.0f;

    const uint nodeIndex_E = uint(getNodeIndex_E(bsdfSamplePos, bsdfSampleNormal));

    float ESum = 0.0f; int oriNodeIndex_E = -1;
    //float wi_ori = 0.0f;
    float p_hat = 0.0f;
    // The RIS sort pass keeps the candidate ranges sorted by leafStart, so the candidate that
    // contains nodeIndex_E is found in log2(Candidate_Samples_Count) steps.
#if VRPG_Candidate_Samples_SampleMode == 1
    {
        int lo = 0;
        int hi = Candidate_Samples_Count - 1;
        int found = -1;
        while (lo <= hi) {
            int mid = (lo + hi) >> 1;
            SortedCandidateRange_VRPG rangeEntry = SortedCandidateRangeBuffer[label_G * Candidate_Samples_Count + mid];
            if (rangeEntry.leafStart <= int(nodeIndex_E)) { found = mid; lo = mid + 1; }
            else { hi = mid - 1; }
        }
        if (found >= 0) {
            SortedCandidateRange_VRPG rangeEntry = SortedCandidateRangeBuffer[label_G * Candidate_Samples_Count + found];
            if (rangeEntry.originalCandidateIndex >= 0 && int(nodeIndex_E) < rangeEntry.leafEnd) {
                oriNodeIndex_E = rangeEntry.originalCandidateIndex;
                ESum = rangeEntry.ESum;
                int candidateIndex = outgoingIndex * gCount * Candidate_Samples_Count + label_G * Candidate_Samples_Count + rangeEntry.originalCandidateIndex;
                // wi_ori = candidateSampleDataBuffer[candidateIndex].w;
                p_hat = candidateSampleDataBuffer[candidateIndex].p_hat;
            }
        }
    }
#else
    for (int i = 0; i < Candidate_Samples_Count; ++i) {
        int subTreeIndex = label_G * Candidate_Samples_Count + i;
        CandidateSubTreeInfo_VRPG subTreeInfo = candidateSubTreeDataBuffer[subTreeIndex];
        if (subTreeInfo.subTreeNodeIndex_layer == -1) break;
        if (nodeIndex_E >= subTreeInfo.leafStart && nodeIndex_E < subTreeInfo.leafEnd) {
            oriNodeIndex_E = i;
            ESum = subTreeInfo.ESum;
            int candidateIndex = outgoingIndex * gCount * Candidate_Samples_Count + label_G * Candidate_Samples_Count + i;
            //wi_ori = candidateSampleDataBuffer[candidateIndex].w;
            p_hat = candidateSampleDataBuffer[candidateIndex].p_hat;
            break;
        }
    }
#endif
    if (ESum == 0.0f) return 0.0f;
    if (oriNodeIndex_E < 0) return 0.0f;
    if (!checkPointInAABBVrpg(bsdfSamplePos,
                          candidateLeafNodeDataBuffer[label_G * Candidate_Samples_Count + oriNodeIndex_E].aabb))
        return 0.0f;
    // float pdf = wi_ori / max(wSum, 1e-3f);
    float pdf = p_hat / wSum;
    LightNodeData_Octree_VRPG nodeData_E = LightNodeData_Octree[pushConst.lightMaxOctreeLayer][nodeIndex_E];

    /*
    LightNodeData_Octree_VRPG nodeData_E = LightNodeData_Octree[pushConst.lightMaxOctreeLayer][nodeIndex_E];
    float p = dot(nodeData_E.radiance, 1.0f) / ESum;
    if (p == 0.0f) return 0.0f;

    float cosine_Light = max(dot(bsdfSampleNormal, -sampleDir), 0.0f);
    float d = distance(bsdfSamplePos, hitPos);
    float3 f = nodeData_E.radiance * bsdf_cosine * cosine_Light / max(d * d, 1e-3f);
    float p_hat = dot(f, 1.0f);

    float wi = p_hat / p;
    wSum = wSum + wi - wi_ori;
    float pdf = p_hat / max(wSum, 1e-3f);
    if (pdf == 0.0f) return 0.0f;
    */

    // getPdf from Sphere sample
    {
        float3 distance = nodeData_E.aabb.maximum - nodeData_E.aabb.minimum;
        float3 nodeDirection = (nodeData_E.aabb.maximum + nodeData_E.aabb.minimum) * 0.5f - hitPos;

        float3 edge0 = float3(distance.x, 0.0f, 0.0f);
        float3 edge1 = float3(0.0f, distance.y, 0.0f);
        float3 edge2 = float3(0.0f, 0.0f, distance.z);

        float3 face0StartPos = nodeData_E.aabb.minimum;
        face0StartPos.x += nodeDirection.x < 0 ? distance.x : 0.0f; // in left
        float3 face1StartPos = nodeData_E.aabb.minimum;
        face1StartPos.y += nodeDirection.y < 0 ? distance.y : 0.0f; // in bottom
        float3 face2StartPos = nodeData_E.aabb.minimum;
        face2StartPos.z += nodeDirection.z < 0 ? distance.z : 0.0f; // in back

        Quadrilateral_initialization quad0 = initQuadrilateral(hitPos, face0StartPos, edge2, edge1);
        quad0.S = isnan(quad0.S) ? 0.0f : quad0.S;
        Quadrilateral_initialization quad1 = initQuadrilateral(hitPos, face1StartPos, edge0, edge2);
        quad1.S = isnan(quad1.S) ? 0.0f : quad1.S;
        Quadrilateral_initialization quad2 = initQuadrilateral(hitPos, face2StartPos, edge0, edge1);
        quad2.S = isnan(quad2.S) ? 0.0f : quad2.S;

        float solidAngleSum = quad0.S + quad1.S + quad2.S;
        if (solidAngleSum == 0.0f) pdf = 0.0f;
        else pdf /= solidAngleSum;
    }

    return pdf;
}
//-------------------------------------------------------------------------------------------------------------
struct VRPGTechniqueSample
{
    bool valid;
    float3 dir;
    float3 bsdfCosine;
    float bsdfPdf;
    float guidePdf;
};

// Samples the BSDF technique. Returns the direct lighting term of the current vertex (it has to be
// captured before BSDF_SAMPLE, which folds the BRDF into directionLightRadiance).
VRPGTechniqueSample vrpgSampleBsdf(inout HitPayload_VRPG payload, SceneInfo sceneInfo) {
    VRPGTechniqueSample s;
    s.valid = false;
    s.dir = float3(0.0f, 0.0f, 1.0f);
    s.bsdfCosine = float3(0.0f);
    s.bsdfPdf = 0.0f;
    s.guidePdf = 0.0f;

    BSDF_SAMPLE(payload);

    s.dir = payload.incidence;
    s.bsdfCosine = payload.bsdf * abs(dot(s.dir, payload.hitNormal));
    s.bsdfPdf = payload.pdf;
    if (!(s.bsdfPdf >= 0.0f) || isinf(s.bsdfPdf)) s.bsdfPdf = 0.0f;
    if (any(isnan(s.bsdfCosine)) || any(isinf(s.bsdfCosine))) s.bsdfCosine = float3(0.0f);
    s.valid = (s.bsdfPdf > 0.0f) && any(s.bsdfCosine > 0.0f);
    return s;
}

// Shading point counterpart of the same data for the guide direction.
VRPGTechniqueSample vrpgSampleGuide(HitPayload_VRPG payload, VRSampleData vrSampleData, bool getVrSample) {
    VRPGTechniqueSample s;
    s.valid = false;
    s.dir = float3(0.0f, 0.0f, 1.0f);
    s.bsdfCosine = float3(0.0f);
    s.bsdfPdf = 0.0f;
    s.guidePdf = 0.0f;

    if (!getVrSample) return s;
    s.guidePdf = vrSampleData.pdf;
    if (!(s.guidePdf > 0.0f) || isinf(s.guidePdf)) {
        s.guidePdf = 0.0f;
        return s;
    }

    s.dir = vrSampleData.sampleDir;
    const float cosine = abs(dot(payload.hitNormal, s.dir));
    s.bsdfCosine = cosine * getBSDF(payload.material, s.dir, payload.hitNormal, payload.outgoing, payload.TBN, payload.isExt);
    if (any(isnan(s.bsdfCosine)) || any(isinf(s.bsdfCosine))) s.bsdfCosine = float3(0.0f);

    s.bsdfPdf = getPdf(payload.material, s.dir, payload.hitNormal, payload.outgoing, payload.TBN, payload.isExt);
    if (!(s.bsdfPdf >= 0.0f) || isinf(s.bsdfPdf)) s.bsdfPdf = 0.0f;
    s.valid = any(s.bsdfCosine > 0.0f);
    return s;
}

// Guide density along an arbitrary direction (needs the payload of the vertex that direction hits).
float vrpgGuidePdfAt(HitPayload_VRPG nextPayload, float3 previousHitPos, VRSampleData vrSampleData,
                     float3 dir, float3 bsdfCosine, uint2 threadIndex)
{
    float pdf;
    #if (VRPG_SPATIAL_REUSE || VRPG_TEMPORAL_REUSE)
    pdf = getPgPdf_SPReuse(vrSampleData.wSum, nextPayload.hitPos, nextPayload.hitNormal,
                           previousHitPos, dir, bsdfCosine, threadIndex);
    #else
    pdf = getPgPdf(vrSampleData.wSum, vrSampleData.nodeLabel_G, vrSampleData.outgoingIndex,
                    nextPayload.hitPos, nextPayload.hitNormal, previousHitPos, dir, bsdfCosine);
    #endif
    if (!(pdf >= 0.0f) || isinf(pdf)) pdf = 0.0f;
    return pdf;
}
