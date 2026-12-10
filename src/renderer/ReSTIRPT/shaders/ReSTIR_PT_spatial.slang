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
[[vk::binding(ReSTIR_PTSet1BindingPoints::eDebug_ReSTIR_PT, 1)]] RWStructuredBuffer<PTDebugPixel, ScalarDataLayout> debugBuffer;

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

    // Defensive pairwise MIS (paper Eq 38), |R| = 1, C = 1 + k, and **r = number of REJECTED slots**:
    //   each valid slot's term   p_hat/(p_hat + k*p_hat) = 1/C
    //   each rejected slot's term p_hat/(p_hat + 0)      = 1   <- the share goes back to the canonical
    //   m_c = 1/C + (1/C)*[r*1 + (k-r)/C] = (1+r)/C + (k-r)/C^2 ,  m_j = k/C^2 for each valid slot
    // (unit-checked for k=1..8 x r=0..k by build/logs/restir_pt/spatial_mis_check.py; all-valid reduces to
    // (2k+1)/(1+k)^2 and all-rejected to 1).
    //
    // TWO PHASES on purpose: gather first, count r, then weight.  Computing m_c while accumulating would
    // weight early candidates with a different C-effective and bias the RIS selection order.
    const int kMax = ReSTIR_PT_MaxSpatialNeighbors;
    PTReservoir cand[ReSTIR_PT_MaxSpatialNeighbors];
    float candPhat[ReSTIR_PT_MaxSpatialNeighbors];
    float candW[ReSTIR_PT_MaxSpatialNeighbors];
    int accepted = 0;
    int rejected = 0;

    uint seed = canonical.rngState;
    const uint start = min(uint(rand(seed) * float(ReSTIR_PT_NeighborOffsetCount)),
                           uint(ReSTIR_PT_NeighborOffsetCount - 1));
    for (int j = 0; j < k && accepted < kMax; ++j) {
        const int2 off = getNeighborOffset((start + uint(j)) % uint(ReSTIR_PT_NeighborOffsetCount));
        const int2 np = int2(threadIndex) + off;
        if (np.x < 0 || np.y < 0 || np.x >= pushConst.screenWidth || np.y >= pushConst.screenHeight) {
            ++rejected;
            continue;
        }
        const PTReservoir nb = reservoirSrc[uint(np.y) * uint(pushConst.screenWidth) + uint(np.x)];
        const float lenSq = dot(nb.omega, nb.omega);
        // S4: the reused direction MUST be unit length.  The old band (0.25, 2.25) silently accepted
        // |omega| up to 1.5, and cos1 = dot(n, nb.omega) without a normalize then scaled f (hence p_hat
        // and w) by |omega| -- a uniform brightness bias.  Band is now 1 +- 1e-2 and the direction is
        // normalized explicitly before every use.
        const bool omegaUnit = abs(lenSq - 1.0f) <= 1e-2f;
        if (!(nb.pHat > 0.0f) || !(nb.pSource > 0.0f) || !omegaUnit) {
            ++rejected;
            continue;
        }
        const float3 omegaN = nb.omega * rsqrt(lenSq);
        RayDesc ray;
        ray.Origin = surface.hitPos + 1e-3f * omegaN;
        ray.Direction = omegaN;
        ray.TMin = 0.001f;
        ray.TMax = INFINITE;
        CallablePayload hit;
        hit.randomSeed = canonical.rngState;
        hit.outgoing = -omegaN;
        hit.isExt = true;
        int hitMat = -1;
        const float cos1 = dot(surface.hitNormal, omegaN);
        float3 f = float3(0.0f);
        float pHat = 0.0f;
        if (cos1 > 0.0f && traceSurfacePT(ray, hit, hitMat) && any(hit.material.emissive > float3(0.0f))) {
            const float3 bsdf = getBSDF(surface.material, omegaN, surface.hitNormal, surface.outgoing,
                                        surface.TBN, true);
            f = bsdf * cos1 * hit.material.emissive;
            pHat = luminancePT(f);
        }
        if (!(pHat > 0.0f)) {
            ++rejected;
            continue;
        }
        cand[accepted] = nb;
        cand[accepted].omega = omegaN;
        cand[accepted].radiance = f;
        cand[accepted].pHat = pHat;
        candPhat[accepted] = pHat;
        ++accepted;
    }
    // Defensive generalized pairwise MIS (paper Eq 38), |R| = 1, C = 1 + k, evaluated with the REAL
    // per-candidate target p_hat_j = candPhat[i] (the neighbour direction re-evaluated on our receiver).
    // The earlier version assumed p_hat_j == p_hat_c and used constant weights; that OVER-weights weak
    // candidates and brightened the image by up to +46% (k=3).  With the true p_hat_j:
    //   m_c = (1 + sum_j p_hat_c/(p_hat_c + k*p_hat_j)) / C
    //   m_j = (k/C) * p_hat_j/(p_hat_c + k*p_hat_j)
    // and sum_i m_i == 1 identically; a rejected slot (p_hat_j = 0) gives m_c += 1/C and m_j = 0, i.e. the
    // share returns to the canonical -- no separate r statistics needed.
    const float C = 1.0f + float(k);
    const float phatC = canonical.pHat;
    float mCanonical = 1.0f / C;
    if (phatC > 0.0f) {
        float sumTerm = 0.0f;
        for (int i = 0; i < accepted; ++i) {
            const float pj = (pushConst.spatialMis == 2) ? phatC : candPhat[i];  // control 2: constant weights
            const float den = phatC + float(k) * pj;
            if (den > 0.0f)
                sumTerm += phatC / den;
        }
        mCanonical = (1.0f + sumTerm) / C;
    }
    if (pushConst.spatialMis == 1) {
        // Control 1: temporal confidence semantics.  Sum = 1/(1+c) + k*c/(1+c) != 1 for k > 1.
        const float c = min(canonical.M, float(pushConst.mCap));
        mCanonical = 1.0f / (1.0f + c);
    }

    // Bisect switches (no MIS algebra involved): 3 = canonical only (m_c = 1, m_j = 0), the spatial pass
    // must then be a byte-identical pass-through of the initial/M0 output; 4 = neighbours only
    // (m_c = 0, m_j = 1) which isolates the candidate's W / p_hat / density plumbing.
    if (pushConst.spatialMis == 3)
        mCanonical = 1.0f;
    PTReservoir outRes = canonical;
    float weightSum = 0.0f;
    if (canonical.pHat > 0.0f && canonical.pSource > 0.0f)
        weightSum = mCanonical * canonical.pHat / canonical.pSource;
    for (int i = 0; i < accepted; ++i) {
        float mJ = 0.0f;
        if (pushConst.spatialMis == 1) {
            const float c = min(canonical.M, float(pushConst.mCap));
            mJ = c / (1.0f + c);
        }
        else {
            const float pj = (pushConst.spatialMis == 2) ? phatC : candPhat[i];
            const float den = phatC + float(k) * pj;
            mJ = (den > 0.0f) ? (float(k) / C) * pj / den : 0.0f;
        }
        if (pushConst.spatialMis == 3)
            mJ = 0.0f;
        else if (pushConst.spatialMis == 4)
            mJ = 1.0f;
        const float w = mJ * candPhat[i] / cand[i].pSource;
        weightSum += w;
        if (rand(seed) * weightSum < w) {
            outRes = cand[i];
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
    debugBuffer[index].rSave = uint(rejected);
    reservoirDst[index] = outRes;
}

#endif
