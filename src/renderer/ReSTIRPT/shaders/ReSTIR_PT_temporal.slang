#ifndef RESTIR_PT_TEMPORAL_SLANG
#define RESTIR_PT_TEMPORAL_SLANG

// M1-B temporal pass: static self-pixel strict version (no reprojection, no cross-pixel reuse, J_t = 1).
//   cur  = this frame's canonical reservoir written by initialMain (M = 1, weightSum = p_hat/p_source)
//   prev = this pixel's *final* reservoir of the previous frame (ping-pong, set 1 binding 2)
// The candidate is prev.omega re-traced at the current receiver x1; its integrand / target are
// recomputed there.  The merge is the generalized Talbot MIS of ReSTIR_GI2_temporal.slang:82-108/236-250:
//   c      = min(M_prev, mCap)
//   P_prev = p_hat_cur(omega_prev)     (recomputed at the current receiver, = pHatCurPrev)
//   P_cur  = stored prev.pHat / J_t    (the previous frame's target of the same candidate; J_t = 1)
//   m_prev = c * P_cur / (P_prev + c * P_cur),  m_c = 1 - m_prev
//   w_prev = m_prev * P_prev * W_prev,          w_c = m_c * p_hat(canonical) * (1 / p_source)
//   weightSum = w_c + w_prev, M = min(1 + M_prev, mCap), W = weightSum / p_hat(z)
// On a static self-pixel frame P_prev == P_cur bit exactly, so m_prev == c/(1+c): the self check below
// counts every frame whose |m_prev - c/(1+c)| > 1e-6 (cumulative, per pixel) for the CPU report.
// A candidate that cannot produce a sample (no history / re-trace miss or ordinary surface / degenerate
// omega) does NOT enter the merge: the canonical reservoir is passed through unchanged (M = 1), never
// polluted with a zero weight.  hitCount is pixel-level and is never copied from a candidate.
#include "feature/PathTracing/shaders/pathTracingCommon.slang"
#include "renderer/ReSTIRPT/shaders/ReSTIR_PT_common.slang"

[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoir_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirCur;
[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoirPrev_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirPrev;
[[vk::binding(ReSTIR_PTSet1BindingPoints::eDebug_ReSTIR_PT, 1)]] RWStructuredBuffer<PTDebugPixel, ScalarDataLayout> debugBuffer;

[numthreads(ReSTIR_PT_GroupSize, ReSTIR_PT_GroupSize, 1)]
[shader("compute")]
void temporalMain(uint2 threadIndex : SV_DispatchThreadID) {
    if (threadIndex.x >= uint(pushConst.screenWidth) || threadIndex.y >= uint(pushConst.screenHeight))
        return;

    const uint index = threadIndex.y * uint(pushConst.screenWidth) + threadIndex.x;
    const PTReservoir canonical = reservoirCur[index];
    const PTReservoir previous = reservoirPrev[index];

    PTDebugPixel dbg = debugBuffer[index];  // keeps the cumulative violation counter across frames
    dbg.mPrev = 0.0f;
    dbg.pHatCurPrev = 0.0f;
    dbg.pPrevMapped = 0.0f;
    dbg.merged = 0u;

    // A usable history candidate: a finalized previous reservoir whose selected sample carries a BSDF
    // proposal (p_source in (0,1): p_source == 1 is the camera-emissive terminal, not a BSDF sample).
    // frameIndex 0 has no history and the ping-pong buffers are uninitialised, so it never merges.
    const bool candidateUsable = (pushConst.frameIndex > 0) && (previous.M > 0.0f) && (previous.pHat > 0.0f)
                                 && (previous.pSource > 0.0f) && (previous.pSource < 1.0f)
                                 && !any(isnan(previous.omega)) && (dot(previous.omega, previous.omega) > 1e-6f)
                                 && (canonical.matIdx >= 0);

    float  mPrev = 0.0f;
    float  pHatCurPrev = 0.0f;
    float3 fPrev = float3(0.0f);

    if (candidateUsable) {
        // Rebuild the current receiver x1.  The pinned sub-pixel (see ReSTIR_PT_common.slang) makes this
        // the very same world point initialMain used, which is what the static self-pixel version assumes.
        RayDesc primary = makeStaticPrimaryRayPT(threadIndex);
        CallablePayload surface;
        surface.randomSeed = canonical.rngState;
        surface.outgoing = -primary.Direction;
        surface.isExt = true;
        int x1Mat = -1;
        if (traceSurfacePT(primary, surface, x1Mat)) {
            RayDesc candidateRay;
            candidateRay.Origin = surface.hitPos + 1e-3f * previous.omega;
            candidateRay.Direction = previous.omega;
            candidateRay.TMin = 0.001f;
            candidateRay.TMax = INFINITE;

            CallablePayload hit2;
            hit2.randomSeed = canonical.rngState;
            hit2.outgoing = -previous.omega;
            hit2.isExt = true;
            int x2Mat = -1;
            if (traceSurfacePT(candidateRay, hit2, x2Mat) && any(hit2.material.emissive > float3(0.0f))) {
                const float cosX1 = dot(surface.hitNormal, previous.omega);
                if (cosX1 > 0.0f) {
                    const float3 bsdfPrev = getBSDF(surface.material, previous.omega, surface.hitNormal,
                                                    surface.outgoing, surface.TBN, true);
                    fPrev = bsdfPrev * cosX1 * hit2.material.emissive;
                    pHatCurPrev = luminancePT(fPrev);
                }
            }
        }
    }

    bool merge = false;
    if (candidateUsable && pHatCurPrev > 0.0f) {
        const float c = min(previous.M, float(pushConst.mCap));
        const float pPrevMapped = previous.pHat;  // J_t = 1 in M1-B, so no division
        const float denominator = pHatCurPrev + c * pPrevMapped;
        if (pPrevMapped > 0.0f && denominator > 0.0f) {
            mPrev = clamp((c * pPrevMapped) / denominator, 0.0f, 1.0f);
        }
        if (mPrev > 0.0f) {
            merge = true;
            // Self check (SPEC 4.2, static self-pixel): P_prev == P_cur => m_prev == c/(1+c).
            const float expected = c / (1.0f + c);
            const float diff = abs(mPrev - expected);
            if (diff > 1e-6f)
                dbg.violations += 1u;
            dbg.maxDiffBits = max(dbg.maxDiffBits, asuint(diff));
        }
    }

    PTReservoir merged;
    if (merge) {
        const float mC = 1.0f - mPrev;
        const float wC = mC * canonical.pHat * (canonical.pSource > 0.0f ? (1.0f / canonical.pSource) : 0.0f);
        const float wPrev = mPrev * pHatCurPrev * (previous.pHat > 0.0f ? previous.weightSum / previous.pHat : 0.0f);

        // The candidate sample with its target re-evaluated at the current receiver; hitCount stays the
        // pixel-level value of this frame's canonical sample.
        PTReservoir candidateSample = previous;
        candidateSample.radiance = fPrev;
        candidateSample.pHat = pHatCurPrev;
        candidateSample.hitCount = canonical.hitCount;
        candidateSample.hitPos = canonical.hitPos;
        candidateSample.matIdx = canonical.matIdx;

        // MakeGIReservoir(canonical, 1/p_source, p_hat(canonical), m_c).  W is not stored in the
        // reservoir (dump / shade derive it as weightSum / pHat), only weightSum / pHat / M are.
        merged = canonical;
        merged.M = 1.0f;
        merged.weightSum = wC;
        merged.pHat = canonical.pHat;

        // CombineGIReservoirs(previousCandidate, w_prev): add first, then test the replacement.
        merged.weightSum += wPrev;
        merged.M += previous.M;
        uint randomSeed = canonical.rngState;
        const float replacementUniform = rand(randomSeed);
        if (replacementUniform * merged.weightSum < wPrev) {
            merged.radiance = candidateSample.radiance;
            merged.pHat = candidateSample.pHat;
            merged.omega = candidateSample.omega;
            merged.pSource = candidateSample.pSource;
        }
        merged.rngState = randomSeed;

        // FinalizeGIResampling(): exit M clamp; W is derived from weightSum / p_hat(z) at use time.
        merged.M = min(merged.M, float(pushConst.mCap));
        if (!(merged.weightSum > 0.0f) || !(merged.pHat > 0.0f)) {
            merged.weightSum = 0.0f;
            merged.pHat = 0.0f;
            merged.radiance = float3(0.0f);
            merged.omega = float3(0.0f);
            merged.pSource = 0.0f;
        }
    }
    else {
        merged = canonical;  // no usable history: unchanged canonical reservoir (M = 1)
    }

    dbg.mPrev = mPrev;
    dbg.pHatCurPrev = pHatCurPrev;
    dbg.pPrevMapped = candidateUsable ? previous.pHat : 0.0f;
    dbg.merged = merge ? 1u : 0u;
    reservoirCur[index] = merged;
    debugBuffer[index] = dbg;
}

#endif
