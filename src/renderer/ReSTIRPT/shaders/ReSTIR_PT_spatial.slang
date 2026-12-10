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
    PTDebugPixel dbg = debugBuffer[index];  // cumulative counters (route B / reconnection rejects)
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
    float candJ[ReSTIR_PT_MaxSpatialNeighbors];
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

        // RECONNECTION (paper 5.3): the neighbour's suffix path x2 -> omega2 -> Le(x3) is attached to OUR
        // receiver y1; the shift Jacobian J converts the source density to ours.  This replaces the
        // direction-carry version (which multiplied f by a neighbour-half-space density and came out
        // +40% on the analytic fixture -- frozen as a control arm in git commit c3a9da1).
        if ((nb.rcFlags & ReSTIR_PT_RcHasSecond) == 0u || !(nb.pHat > 0.0f) || !(nb.pSource > 0.0f)) {
            dbg.rejNoSuffix += 1u;
            ++rejected;
            continue;
        }
        const float3 y1 = surface.hitPos;
        const float3 x1b = nb.hitPos;   // the receiver that generated the suffix = its base point
        const float3 x2 = nb.rcPos;
        const float3 n2 = nb.rcNormal;
        const float3 toCur = x2 - y1;
        const float3 toBase = x2 - x1b;
        const float dCur2 = dot(toCur, toCur);
        const float dBase2 = dot(toBase, toBase);
        dbg.jEvalFrames += 1u;
        // d_min (paper 5.3): a degenerate reconnection vertex would explode J.
        if (!(dCur2 > 0.0f) || !(dBase2 > 0.0f)
            || min(dCur2, dBase2) < ReSTIR_PT_DMin * ReSTIR_PT_DMin) {
            dbg.jRejectFrames += 1u;
            dbg.rejDmin += 1u;
            ++rejected;
            continue;
        }
        const float3 wy = toCur * rsqrt(dCur2);
        const float3 wb = toBase * rsqrt(dBase2);
        const float cos1 = dot(surface.hitNormal, wy);
        const float cos2y = dot(n2, -wy);
        const float cos2x = dot(n2, -wb);
        const float cos2Out = dot(n2, nb.rcOutDir);
        if (!(cos1 > 0.0f) || !(cos2y > 0.0f) || !(cos2x > 0.0f) || !(cos2Out > 0.0f)) {
            dbg.jRejectFrames += 1u;
            dbg.rejCos += 1u;
            ++rejected;
            continue;
        }
        // alpha_min: the bend at x2 must stay below 60 deg (cos >= 0.5), else the reconnection is grazing.
        if (dot(-wy, nb.rcOutDir) > 1.0f || dot(-wy, nb.rcOutDir) < ReSTIR_PT_AlphaMinCos) {
            dbg.jRejectFrames += 1u;
            dbg.rejAlpha += 1u;
            ++rejected;
            continue;
        }
        // J = cos2y*|x2-x1_base|^2 / (cos2x*|x2-y1|^2)  (source distance on top; FD-validated to 1e-8)
        const float J = cos2y * dBase2 / (cos2x * dCur2);
        if (!(J > 0.0f) || !isfinite(J) || J < ReSTIR_PT_JMin || J > ReSTIR_PT_JMax) {
            dbg.jRejectFrames += 1u;
            dbg.rejJ += 1u;
            ++rejected;
            continue;
        }
        if (pushConst.visibility != 0 && !visibleToSample(y1, x2)) {
            dbg.jRejectFrames += 1u;
            dbg.rejVis += 1u;
            ++rejected;
            continue;
        }
        float3 t2, b2;
        orthonormalBasis(n2, t2, b2);
        const float3x3 tbn2 = float3x3(t2, b2, n2);
        const BSDFMaterial mat2 = pushConst.sceneInfoAddress[0].materials[nb.rcMatIdx];
        const float3 bsdf1 = getBSDF(surface.material, wy, surface.hitNormal, surface.outgoing, surface.TBN, true);
        const float3 bsdf2 = getBSDF(mat2, nb.rcOutDir, n2, -wy, tbn2, true);
        const float3 f = bsdf1 * cos1 * bsdf2 * cos2Out * nb.rcSuffixRad;  // J goes into the weight
        const float pHat = luminancePT(f);
        if (!(pHat > 0.0f)) {
            ++rejected;
            continue;
        }
        // The source reservoir's weight must use ITS OWN p_hat (nb.pHat before the overwrite below):
        // W_j = weightSum_j / p_hat_old.  Using the re-evaluated p_hat here scaled w by
        // p_hat_old/p_hat_new and also polluted the RIS selection (+1.6% on the multibounce arm).
        candW[accepted] = (nb.pHat > 0.0f) ? nb.weightSum / nb.pHat : 0.0f;
        cand[accepted] = nb;
        cand[accepted].radiance = f;
        cand[accepted].pHat = pHat;
        cand[accepted].omega = nb.rcOutDir;
        candPhat[accepted] = pHat;
        candJ[accepted] = J;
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
    // C counts only the SCORED slots: rejected slots are not scored, so they must not dilute the
    // canonical's share (contract 8.8c).  With no accepted candidate C = 1 and m_c = 1, i.e. the
    // pass is a no-op -- that is what the analytic fixture (no second segment at all) checks.
    const float kEff = float(accepted);
    const float C = 1.0f + kEff;
    const float phatC = canonical.pHat;
    float mCanonical = 1.0f / C;
    if (phatC > 0.0f) {
        float sumTerm = 0.0f;
        for (int i = 0; i < accepted; ++i) {
            const float pj = (pushConst.spatialMis == 2) ? phatC : candPhat[i];  // control 2: constant weights
            const float den = phatC + kEff * pj;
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
            const float den = phatC + kEff * pj;
            mJ = (den > 0.0f) ? (kEff / C) * pj / den : 0.0f;
        }
        if (pushConst.spatialMis == 3)
            mJ = 0.0f;
        else if (pushConst.spatialMis == 4)
            mJ = 1.0f;
        // paper: w_i = m_i * p_hat(y) * W_i * |dT/dX| with W_i the SOURCE reservoir's weight; the
        // demarginalised generating density is pSource/J and is stored with the sample.
        const float nW = candW[i];
        const float w = mJ * candPhat[i] * nW * candJ[i];
        weightSum += w;
        if (rand(seed) * weightSum < w) {
            outRes = cand[i];
            dbg.jSaveBits = asuint(candJ[i]);  // dump col 19 = the SELECTED candidate's J only
            outRes.pSource = (candJ[i] > 0.0f) ? cand[i].pSource / candJ[i] : cand[i].pSource;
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
    dbg.rSave = uint(rejected);
    debugBuffer[index] = dbg;
    reservoirDst[index] = outRes;
}

#endif
