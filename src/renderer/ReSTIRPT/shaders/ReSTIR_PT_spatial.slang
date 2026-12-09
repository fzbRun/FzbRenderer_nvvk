#ifndef RESTIR_PT_SPATIAL_SLANG
#define RESTIR_PT_SPATIAL_SLANG

// M2 spatial pass, first step (DEPTH3_CONTRACT §8): direction-identity reuse only (J = 1), no
// reconnection, and the *spatial* MIS -- the defensive generalized pairwise weights of ReSTIR PT
// (paper Eq 38, doc01.txt:1512-1532) with |R| = 1 and M = 1 + k slots (rejected slots still occupy a
// slot).  The temporal c/(1+c) "confidence" semantics must NOT appear here: those weights do not sum to
// 1 over the slots and bias the estimate (RESTIR_PT_SPATIAL_MIS=1 reproduces that mistake as the
// negative control).
//
// Buffer roles are mirrored on purpose: the host binds the *other* parity set for this pass, so
//   reservoirDst (binding 1) = the slot that is free this frame (it was "prev" for temporal), and
//   reservoirSrc (binding 2) = this frame's temporal output (it was "cur").
// That is why spatial can gather this frame's neighbours without a third buffer, and why shade must
// read the slot this pass writes (the host's "final buffer index").
#include "feature/PathTracing/shaders/pathTracingCommon.slang"
#include "renderer/ReSTIRPT/shaders/ReSTIR_PT_common.slang"

// pushConst is declared by ReSTIR_PT_common.slang (included above); do not redeclare it here.

[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoir_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirDst;
[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoirPrev_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirSrc;
[[vk::binding(ReSTIR_PTSet1BindingPoints::eNeighborOffsets, 1)]] StructuredBuffer<uint> neighborOffsetBuffer;

// int8 pairs, two per 32 bit word: bits 0..7 = dx(2i), 8..15 = dy(2i), 16..23 = dx(2i+1), 24..31 = dy(2i+1).
int2 getNeighborOffset(uint index) {
    const uint word = neighborOffsetBuffer[index >> 1];
    const uint shift = (index & 1u) * 16u;
    const int dx = int(int8_t((word >> shift) & 0xFFu));
    const int dy = int(int8_t((word >> (shift + 8u)) & 0xFFu));
    return int2(dx, dy);
}

[numthreads(ReSTIR_PT_GroupSize, ReSTIR_PT_GroupSize, 1)]
[shader("compute")]
void spatialMain(uint2 threadIndex : SV_DispatchThreadID) {
    if (threadIndex.x >= uint(pushConst.screenWidth) || threadIndex.y >= uint(pushConst.screenHeight))
        return;

    const uint index = threadIndex.y * uint(pushConst.screenWidth) + threadIndex.x;
    PTReservoir canonical = reservoirSrc[index];
    const int k = pushConst.spatialNeighbors;
    if (k <= 0) {
        reservoirDst[index] = canonical;  // no spatial reuse: pass the frame's reservoir through
        return;
    }

    // Rebuild this pixel's receiver so every candidate is evaluated on the SAME target as the canonical
    // (direction identity: the reused variable is the neighbour's world direction, measured on our x1).
    RayDesc primary = makeStaticPrimaryRayPT(threadIndex);
    CallablePayload surface;
    surface.randomSeed = canonical.rngState;
    surface.outgoing = -primary.Direction;
    surface.isExt = true;
    int mat = -1;
    if (!traceSurfacePT(primary, surface, mat)) {
        reservoirDst[index] = canonical;
        return;
    }

    // Defensive pairwise MIS, degenerate p_hat<-j == p_hat(y) (same pixel, same target):
    //   m_c = (2k+1)/(1+k)^2, m_j = k/(1+k)^2, sum = 1 (junit-checked by spatial_mis_check.py).
    const float C = 1.0f + float(k);
    float mCanonical = (2.0f * float(k) + 1.0f) / (C * C);
    float mCandidate = float(k) / (C * C);
    if (pushConst.spatialMis != 0) {
        // Negative control: the temporal confidence weights.  Sum = 1/(1+c) + k*c/(1+c) != 1 for k > 1.
        const float c = min(canonical.M, float(pushConst.mCap));
        mCanonical = 1.0f / (1.0f + c);
        mCandidate = c / (1.0f + c);
    }

    PTReservoir outRes = canonical;
    float weightSum = 0.0f;
    if (canonical.pHat > 0.0f && canonical.pSource > 0.0f)
        weightSum = mCanonical * canonical.pHat / canonical.pSource;

    uint seed = canonical.rngState;
    const uint start = min(uint(rand(seed) * float(ReSTIR_PT_NeighborOffsetCount)),
                           uint(ReSTIR_PT_NeighborOffsetCount - 1));
    for (int j = 0; j < k; ++j) {
        const int2 off = getNeighborOffset((start + uint(j)) % uint(ReSTIR_PT_NeighborOffsetCount));
        const int2 np = int2(threadIndex) + off;
        if (np.x < 0 || np.y < 0 || np.x >= pushConst.screenWidth || np.y >= pushConst.screenHeight)
            continue;  // rejected slot: still counted in M (= C), contributes no weight
        const PTReservoir nb = reservoirSrc[uint(np.y) * uint(pushConst.screenWidth) + uint(np.x)];
        if (!(nb.pHat > 0.0f) || !(nb.pSource > 0.0f))
            continue;
        const float lenSq = dot(nb.omega, nb.omega);
        if (!(lenSq > 0.25f) || !(lenSq > 0.0f && lenSq < 2.25f))
            continue;

        RayDesc ray;
        ray.Origin = surface.hitPos + 1e-3f * nb.omega;
        ray.Direction = nb.omega;
        ray.TMin = 0.001f;
        ray.TMax = INFINITE;
        CallablePayload hit;
        hit.randomSeed = canonical.rngState;
        hit.outgoing = -nb.omega;
        hit.isExt = true;
        int hitMat = -1;
        if (!traceSurfacePT(ray, hit, hitMat))
            continue;
        if (!any(hit.material.emissive > float3(0.0f)))
            continue;
        const float cos1 = dot(surface.hitNormal, nb.omega);
        if (cos1 <= 0.0f)
            continue;
        const float3 bsdf = getBSDF(surface.material, nb.omega, surface.hitNormal, surface.outgoing,
                                    surface.TBN, true);
        const float3 f = bsdf * cos1 * hit.material.emissive;
        const float pHat = luminancePT(f);
        if (!(pHat > 0.0f))
            continue;

        const float w = mCandidate * pHat / nb.pSource;
        weightSum += w;
        if (rand(seed) * weightSum < w) {  // RIS: keep the neighbour's sample, re-evaluated on our target
            outRes = nb;
            outRes.radiance = f;
            outRes.pHat = pHat;
            outRes.hitCount = canonical.hitCount;
            outRes.hitPos = canonical.hitPos;
            outRes.matIdx = canonical.matIdx;
        }
    }

    outRes.weightSum = weightSum;
    outRes.M = C;  // slot count (diagnostic); never the temporal confidence
    outRes.rngState = seed;
    if (!(outRes.weightSum > 0.0f) || !(outRes.pHat > 0.0f)) {
        outRes.weightSum = 0.0f;
        outRes.pHat = 0.0f;
        outRes.radiance = float3(0.0f);
        outRes.omega = float3(0.0f);
        outRes.pSource = 0.0f;
        outRes.rcFlags = 0u;
    }
    reservoirDst[index] = outRes;
}

#endif
