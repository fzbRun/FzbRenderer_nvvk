#include "renderer/VRPG2/VRPG2Shaderio.h"
#include "renderer/VRPG2/RIS/RISShaderio.h"

// Sorts the M candidate light subtrees of every geometric cluster by their light-VGB leaf range, so
// PathGuiding can binary search for the candidate that contains a given light node instead of
// scanning all M candidates.
//   M == 32: one warp handles one cluster: lane == candidate index (original fast path).
//   M >  32: one threadgroup of M threads handles one cluster; the bitonic network runs in
//            groupshared memory so everything stays inside a single threadgroup.
// Candidate_Samples_Count must be a power of two and <= 1024 for the threadgroup path.

[[vk::binding(RISBindingPoints_VRPG2::eCandidateSubTreeInfo)]] RWStructuredBuffer<CandidateSubTreeInfo_VRPG2> candidateSubTreeInfoBuffer;
[[vk::binding(RISBindingPoints_VRPG2::eSortedCandidateRanges)]] RWStructuredBuffer<SortedCandidateRange_VRPG2> sortedCandidateRangeBuffer;
[[vk::binding(RISBindingPoints_VRPG2::eGlobalInfo)]] RWStructuredBuffer<GlobalInfo_VRPG2> GlobalInfoBuffer;

#define INVALID_SORT_KEY 0x7FFFFFFF

#if Candidate_Samples_Count == 32
[numthreads(256, 1, 1)]
[shader("compute")]
void computeMain_sortCandidateRanges(uint threadIndex: SV_DispatchThreadID) {
    const int clusterCount = int(GlobalInfoBuffer[0].ClusterCount);
    const uint clusterIndex = threadIndex / uint(Candidate_Samples_Count);
    if (int(clusterIndex) >= clusterCount) return;

    const uint lane = threadIndex % uint(Candidate_Samples_Count);
    const int srcIndex = int(clusterIndex) * Candidate_Samples_Count + int(lane);
    const CandidateSubTreeInfo_VRPG2 info = candidateSubTreeInfoBuffer[srcIndex];

    const bool valid = info.subTreeNodeIndex_layer != -1;
    int   key = valid ? info.leafStart : INVALID_SORT_KEY;
    int   leafEnd = valid ? info.leafEnd : 0;
    float ESum = valid ? info.ESum : 0.0f;
    int   original = valid ? int(lane) : -1;

    // In-register bitonic sort of the 32 lanes, ascending by leafStart.
    [unroll]
    for (int k = 2; k <= 32; k <<= 1) {
        [unroll]
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int partner = int(lane) ^ j;
            const bool up = (int(lane) & k) == 0;
            const bool lower = (int(lane) & j) == 0;
            const bool keepMin = (up == lower);
            const int partnerKey = WaveReadLaneAt(key, partner);
            const int partnerLeafEnd = WaveReadLaneAt(leafEnd, partner);
            const float partnerESum = WaveReadLaneAt(ESum, partner);
            const int partnerOriginal = WaveReadLaneAt(original, partner);
            const bool takePartner = keepMin ? (partnerKey < key) : (partnerKey > key);
            if (takePartner) {
                key = partnerKey;
                leafEnd = partnerLeafEnd;
                ESum = partnerESum;
                original = partnerOriginal;
            }
        }
    }

    SortedCandidateRange_VRPG2 out;
    out.leafStart = key;
    out.leafEnd = leafEnd;
    out.ESum = ESum;
    out.originalCandidateIndex = original;
    sortedCandidateRangeBuffer[srcIndex] = out;
}
#else
groupshared int   gSortKey[Candidate_Samples_Count];
groupshared int   gSortLeafEnd[Candidate_Samples_Count];
groupshared float gSortESum[Candidate_Samples_Count];
groupshared int   gSortOriginal[Candidate_Samples_Count];

[numthreads(Candidate_Samples_Count, 1, 1)]
[shader("compute")]
void computeMain_sortCandidateRanges(uint threadIndex: SV_DispatchThreadID, uint groupThreadIndex: SV_GroupThreadID) {
    const int clusterCount = int(GlobalInfoBuffer[0].ClusterCount);
    const uint clusterIndex = threadIndex / uint(Candidate_Samples_Count);
    if (int(clusterIndex) >= clusterCount) return; // uniform for the whole threadgroup

    const uint lane = groupThreadIndex;
    const int srcIndex = int(clusterIndex) * Candidate_Samples_Count + int(lane);
    const CandidateSubTreeInfo_VRPG2 info = candidateSubTreeInfoBuffer[srcIndex];

    const bool valid = info.subTreeNodeIndex_layer != -1;
    gSortKey[lane] = valid ? info.leafStart : INVALID_SORT_KEY;
    gSortLeafEnd[lane] = valid ? info.leafEnd : 0;
    gSortESum[lane] = valid ? info.ESum : 0.0f;
    gSortOriginal[lane] = valid ? int(lane) : -1;
    GroupMemoryBarrierWithGroupSync();

    // Threadgroup bitonic sort, ascending by leafStart. The two barriers per compare-exchange make
    // sure every lane reads its partner before any lane writes back its own value.
    for (uint k = 2u; k <= uint(Candidate_Samples_Count); k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            const uint partner = lane ^ j;
            const bool up = (lane & k) == 0u;
            const bool lower = (lane & j) == 0u;
            const bool keepMin = (up == lower);
            GroupMemoryBarrierWithGroupSync();
            const int partnerKey = gSortKey[partner];
            const int partnerLeafEnd = gSortLeafEnd[partner];
            const float partnerESum = gSortESum[partner];
            const int partnerOriginal = gSortOriginal[partner];
            GroupMemoryBarrierWithGroupSync();
            const bool takePartner = keepMin ? (partnerKey < gSortKey[lane]) : (partnerKey > gSortKey[lane]);
            if (takePartner) {
                gSortKey[lane] = partnerKey;
                gSortLeafEnd[lane] = partnerLeafEnd;
                gSortESum[lane] = partnerESum;
                gSortOriginal[lane] = partnerOriginal;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    SortedCandidateRange_VRPG2 out;
    out.leafStart = gSortKey[lane];
    out.leafEnd = gSortLeafEnd[lane];
    out.ESum = gSortESum[lane];
    out.originalCandidateIndex = gSortOriginal[lane];
    sortedCandidateRangeBuffer[srcIndex] = out;
}
#endif
