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
    float candPj[ReSTIR_PT_MaxSpatialNeighbors];
    int pullNonZeroDbg = 0;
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
        if ((nb.pathFlags & ReSTIR_PT_RcHasSecond) == 0u || !(nb.pHat > 0.0f) || !(nb.pSource > 0.0f)) {
            dbg.rejNoSuffix += 1u;
            ++rejected;
            continue;
        }
        const float3 y1 = surface.hitPos;
        const float3 x1b = nb.hitPos;   // the receiver that generated the suffix = its base point
        // S1a: x2/n2/mat come from the stored (instance, primitive, bary) instead of stored floats.
        float3 x2, n2;
        int rcMat = -1;
        if (!reconnectionVertex(nb, x2, n2, rcMat)) {
            dbg.rejNoSuffix += 1u;
            ++rejected;
            continue;
        }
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
        const float cos2Out = dot(n2, nb.rcWi);
        if (!(cos1 > 0.0f) || !(cos2y > 0.0f) || !(cos2x > 0.0f) || !(cos2Out > 0.0f)) {
            dbg.jRejectFrames += 1u;
            dbg.rejCos += 1u;
            ++rejected;
            continue;
        }
        // alpha_min: the bend at x2 must stay below 60 deg (cos >= 0.5), else the reconnection is grazing.
        if (dot(-wy, nb.rcWi) > 1.0f || dot(-wy, nb.rcWi) < ReSTIR_PT_AlphaMinCos) {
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
        const BSDFMaterial mat2 = pushConst.sceneInfoAddress[0].materials[rcMat];
        const float3 bsdf1 = getBSDF(surface.material, wy, surface.hitNormal, surface.outgoing, surface.TBN, true);
        const float3 bsdf2 = getBSDF(mat2, nb.rcWi, n2, -wy, tbn2, true);
        const float3 f = bsdf1 * cos1 * bsdf2 * cos2Out * nb.rcRadiance;  // J goes into the weight
        const float pHat = luminancePT(f);
        if (!(pHat > 0.0f)) {
            ++rejected;
            continue;
        }
        // The source reservoir's weight must use ITS OWN p_hat (nb.pHat before the overwrite below):
        // W_j = weightSum_j / p_hat_old.  Using the re-evaluated p_hat here scaled w by
        // p_hat_old/p_hat_new and also polluted the RIS selection (+1.6% on the multibounce arm).
        candW[accepted] = (nb.pHat > 0.0f) ? nb.weightSum / nb.pHat : 0.0f;
        candPj[accepted] = nb.pHat;  // the neighbour's target at its own sample (Eq 35 pull-back)
        cand[accepted] = nb;
        cand[accepted].radiance = f;
        cand[accepted].pHat = pHat;
        cand[accepted].omega = nb.rcWi;
        candPhat[accepted] = pHat;
        candJ[accepted] = (pushConst.spatialMis == 5) ? 1.0f : J;  // C arm: force J = 1
        ++accepted;
    }

    // Eq 38 with the Eq 35 pull-back, evaluated per term at a SINGLE y (audit rule §9.1):
    //   p_hat_{<-j}(y) = p_hat_j(T_j^{-1}(y)) * |dT_j^{-1}/dY_j|, 0 outside T_j(supp X_j).
    //
    // m_j  at y = y_j:   p_hat(y_j) = candPhat[j]            (our target at the candidate's sample)
    //                    p_hat_{<-j}(y_j) = candPj[j] / J      (neighbour target pulled back, x 1/J)
    // m_c  at y = y_c:   p_hat(y_c) = canonical.pHat
    //                    p_hat_{<-j}(y_c) = 0  (conservative support test: y_c is not in T_j(supp X_j);
    //                                        the term becomes p_c/(p_c + 0) = 1, i.e. the share returns
    //                                        to the canonical -- that is what the defensive variant wants)
    // => m_c = (1 + accepted)/C = 1 and m_j = (k/C)*(p_hat_j/J)/(p_hat_c(y_j) + k*(p_hat_j/J)).
    // Paper L1468/L1478: M = 1 + k, and every formula uses M-1 = k (ALL non-canonical slots, rejected
    // ones included: their p_hat_{<-j} = 0 makes m_j = 0 and their m_c term = 1).  Using `accepted`
    // here (the old code) was wrong whenever accepted < k.
    const float kEff = float(k);
    const float C = 1.0f + float(k);   // paper L1468/L1478: M = 1 + k, rejected slots still occupy slots

    // Eq 38 normalization needs p_hat_{<-j}(y_c): the canonical's sample evaluated in candidate j's domain
    // (Eq 35 / L983; same target function, different y; NO re-trace).  A slot whose pull cannot be
    // computed contributes the L234/L993 zero => term 1 (share back to the canonical).
    // APPROXIMATION (documented): the neighbour receiver's normal/material are not in the reservoir, so
    // its BSDF is evaluated with OUR receiver's material/TBN -- exact on a planar fixture, TODO store them.
    float pullSum = float(k - accepted);   // rejected slots: term = 1 each
    float3 x2c, n2c;
    int matCIdx = -1;
    if ((canonical.pathFlags & ReSTIR_PT_RcHasSecond) != 0u
        && reconnectionVertex(canonical, x2c, n2c, matCIdx)) {
        for (int i = 0; i < accepted; ++i) {
            const float3 nbPos = cand[i].hitPos;
            const float3 toC = x2c - surface.hitPos;
            const float3 toB = x2c - nbPos;
            const float dC2 = dot(toC, toC);
            const float dB2 = dot(toB, toB);
            float term = 1.0f;
            if (dC2 > 1e-8f && dB2 > 1e-8f) {
                const float3 wy = toC * rsqrt(dC2);
                const float3 wb = toB * rsqrt(dB2);
                const float cT = dot(n2c, -wy);
                const float cB = dot(n2c, -wb);
                const float cOutC = dot(n2c, canonical.rcWi);
                const bool visOk = (pushConst.visibility == 0) || visibleToSample(nbPos, x2c);
                if (cT > 0.0f && cB > 0.0f && cOutC > 0.0f && visOk) {
                    const float3 dirPre = wb;
                    const float cos1Pre = dot(surface.hitNormal, dirPre);
                    if (cos1Pre > 0.0f) {
                        float3 t2c, b2c;
                        orthonormalBasis(n2c, t2c, b2c);
                        const BSDFMaterial matC = pushConst.sceneInfoAddress[0].materials[matCIdx];
                        const float3 bsdf1Pre = getBSDF(surface.material, dirPre, surface.hitNormal,
                                                        -dirPre, surface.TBN, true);
                        const float3 bsdf2Pre = getBSDF(matC, canonical.rcWi, n2c, -dirPre,
                                                        float3x3(t2c, b2c, n2c), true);
                        const float phatPre = luminancePT(bsdf1Pre * cos1Pre * bsdf2Pre * cOutC
                                                          * canonical.rcRadiance);
                        const float Jp = cT * dB2 / (cB * dC2);
                        if (Jp > 0.0f && isfinite(Jp)) {
                            const float pull = phatPre / Jp;
                            const float denP = canonical.pHat + kEff * pull;
                            if (pull > 0.0f && isfinite(pull) && denP > 0.0f) {
                                term = canonical.pHat / denP;
                                ++pullNonZeroDbg;
                            }
                        }
                    }
                }
            }
            pullSum += term;
        }
    }
    else {
        pullSum += float(accepted);   // no second segment on the canonical: every pull is 0 => term 1
    }
    float mCanonical = (1.0f + pullSum) / C;
    if (pushConst.spatialMis == 1) {
        const float c = min(canonical.M, float(pushConst.mCap));
        mCanonical = 1.0f / (1.0f + c);
    }

    PTReservoir outRes = canonical;
    float weightSum = 0.0f;
    // The canonical term must use the reservoir's ACCUMULATED unbiased weight, exactly like the
    // candidates (candW = weightSum/pHat): m_c * p_hat_c * W_c = m_c * (p_hat_c * weightSum_c/pHat_c)
    // = m_c * weightSum_c.  Using p_hat_c/pSource_c is a SINGLE-SAMPLE weight; it is identical only while
    // the reservoir holds one sample (temporal off), and explodes (1/pSource at grazing / GGX) once the
    // temporal pass has accumulated thousands of frames -- that was the 11.5x veach-ajar blow-up.
    if (canonical.weightSum > 0.0f)
        weightSum = mCanonical * canonical.weightSum;
    for (int i = 0; i < accepted; ++i) {
        const float pjPull = (candJ[i] > 0.0f) ? candPj[i] / candJ[i] : 0.0f;
        const float den = candPhat[i] + kEff * pjPull;
        float mJ = (den > 0.0f) ? (kEff / C) * pjPull / den : 0.0f;
        if (pushConst.spatialMis == 6) mJ = 0.0f;  // D arm: canonical only
        if (pushConst.spatialMis == 1) {
            const float c = min(canonical.M, float(pushConst.mCap));
            mJ = c / (1.0f + c);
        }
        const float w = mJ * candPhat[i] * candW[i] * candJ[i];
        weightSum += w;
        if (rand(seed) * weightSum < w) {
            outRes = cand[i];
            outRes.pSource = (candJ[i] > 0.0f) ? cand[i].pSource / candJ[i] : cand[i].pSource;
            dbg.jSaveBits = asuint(candJ[i]);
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
        outRes.pathFlags = 0u;
        outRes.rcWi = float3(0.0f);
        outRes.rcRadiance = float3(0.0f);
        outRes.rcSeed = 0u;
        outRes.rcInstanceID = 0xFFFFFFFFu;
        outRes.rcPrimIndex = 0xFFFFFFFFu;
        outRes.rcBary = float2(0.0f);
        outRes.rcCached = float3(0.0f);
    }
    dbg.rSave = uint(rejected);
    debugBuffer[index] = dbg;
    reservoirDst[index] = outRes;
}

#endif
