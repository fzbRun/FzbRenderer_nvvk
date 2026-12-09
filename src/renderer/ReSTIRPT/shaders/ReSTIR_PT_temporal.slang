#ifndef RESTIR_PT_TEMPORAL_SLANG
#define RESTIR_PT_TEMPORAL_SLANG

// M1-A temporal pass: direction identity with reprojection (J = 1, M1_TEMPORAL_PREFLIGHT.md prop. 1).
//   cur  = this frame's canonical reservoir written by initialMain (M = 1, weightSum = p_hat/p_source)
//   prev = the previous frame's *final* reservoir, read at the pixel the current x1 projects to through
//          SceneInfo.prevViewProjMatrix (ping-pong, set 1 binding 2).  Static geometry/camera makes the
//          projection exact; the PT base class has no velocity buffer (createGBuffers.slang is a stub),
//          so this is the "prevViewProj fallback" of M1_CONTRACT.md §7 MA4.  TODO (dynamic geometry):
//          instances that move/deform need a velocity buffer or the TLAS must stay static.
//
// The reuse variable is the world-space direction omega: moving the receiver x1_prev -> x1 does not
// change omega nor the world solid-angle measure, so the change of variables is the identity and
// J == 1 (no replay/PSS, no J field).  The proposal density of the reused sample is the *generating*
// BSDF pdf stored in prev.pSource -- never the current x1's BSDF pdf: recomputing q at the new receiver
// would not be the density with which the sample appeared (资料/移位映射与雅可比行列式.md §7.2(b)).
// prev.pSource therefore travels with the sample (initial and the replacement below), and W_prev =
// prev.weightSum / prev.pHat is that sample's reservoir weight for the previous target.
//
// Candidate = prev.omega re-traced at the current receiver x1; its integrand / target are recomputed
// there.  The merge is the generalized Talbot MIS of ReSTIR_GI2_temporal.slang:82-108/236-250:
//   c      = min(M_prev, mCap)
//   P_prev = prev.pHat                 (previous frame's target of the same direction; J = 1, no division)
//   P_cur  = p_hat_cur(omega_prev)     (recomputed at the current receiver, = pHatCurPrev)
//   m_prev = c * P_prev / (P_cur + c * P_prev),  m_c = 1 - m_prev
//   w_prev = m_prev * P_cur * W_prev,           w_c = m_c * p_hat(canonical) * (1 / p_source_canonical)
//   weightSum = w_c + w_prev, M = min(1 + M_prev, mCap), W = weightSum / p_hat(z)
// Data-independent weights (M1-B fix, kept as-is): M is merged on EVERY frame with a candidate slot
// (M += M_prev, GI2 semantics) and m_prev falls back to the deterministic c/(1+c) when the candidate
// cannot produce a sample; w_prev is 0 then, so an invalid candidate never injects energy.  If m_prev
// were zeroed on invalid candidates instead, m_c = 1 - m_prev would correlate with the previous output
// (out_prev is large exactly when the candidate is valid), which is a biased merge: measured as a large
// +1/N transient (frame 2 output +47%, 512-frame mean +15.8%).  The static-control self check below only
// judges the identity m_prev == c/(1+c) on pixels where the premise P_prev == P_cur holds, i.e. the
// reprojected pixel is this same pixel (cross-pixel / camera motion is outside the identity's proof).
//
// M1-A diag (2026-12-09, M1A_DIAG.md): RESTIR_PT_FORCE_INVALID=1 measured this fallback as the dominant
// energy loss when the candidate is invalid (invalid-only 4096-frame energy = 1/21 = 0.048).  Simply
// excluding invalid candidates from the MIS (m_c = 1) was tried and reverted: it fixes that probe but the
// mixed valid/invalid path over-shoots (off0 +11.3%, M1-B B3 4096/512 = 0.588) because an invalid frame
// writes a single-sample W (1/pSource) while M += M_prev keeps c at 20 for the next merge.  The correct
// confidence bookkeeping is still an open decision; do not re-apply the one-sided change.
//
// Reprojection validity is geometry/timing only (never sample content): frame 0, a background pixel
// (matIdx < 0), a non-finite / behind-camera clip, a projected pixel outside the image, a previous pixel
// without a receiver, or a failed primary re-trace => no merge, and the reason is counted in the debug
// channel (MA4).  A pixel whose camera ray misses the scene passes the canonical reservoir through.
// hitCount is pixel-level and is never copied from a candidate.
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

    PTDebugPixel dbg = debugBuffer[index];  // keeps the cumulative counters across frames
    // Save-frame flags describe this frame only, so they are cleared unconditionally first.
    dbg.mPrev = 0.0f;
    dbg.pHatCurPrev = 0.0f;
    dbg.pPrevMapped = 0.0f;
    dbg.merged = 0u;
    dbg.acceptSave = 0u;
    dbg.attemptSave = 0u;
    dbg.reprojOkSave = 0u;
    dbg.receiverSave = 0u;
    dbg.crossAttemptSave = 0u;
    dbg.crossHitSave = 0u;

    PTReservoir merged = canonical;
    float mPrev = 0.0f;
    float pHatCurPrev = 0.0f;
    float pPrevMapped = 0.0f;

    // frameIndex 0 has no history (the ping-pong buffers are uninitialised); a background pixel has no
    // receiver x1 to re-trace from.  Both are geometry/timing facts, not sample-content facts.
    if (pushConst.frameIndex == 0 || canonical.matIdx < 0) {
        reservoirCur[index] = merged;
        debugBuffer[index] = dbg;
        return;
    }

    // Rebuild the current receiver x1 (pinned sub-pixel: the very same world point initialMain used).
    RayDesc primary = makeStaticPrimaryRayPT(threadIndex);
    CallablePayload surface;
    surface.randomSeed = canonical.rngState;
    surface.outgoing = -primary.Direction;
    surface.isExt = true;
    int x1Mat = -1;
    if (!traceSurfacePT(primary, surface, x1Mat)) {
        // The initial pass found a receiver but the re-trace did not: treat as a degenerate projection.
        dbg.reprojFailDegenerateFrames += 1u;
        reservoirCur[index] = merged;
        debugBuffer[index] = dbg;
        return;
    }
    dbg.receiverSave = 1u;
    dbg.receiverFrames += 1u;

    // MA4 reprojection fallback: current x1 -> previous frame's pixel through prevViewProjMatrix.
    // Row-vector convention (`mul(float4(world, 1), M)`) is the one every pass in this renderer uses.
    const SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    const float4 prevClip = mul(float4(surface.hitPos, 1.0f), sceneInfo.prevViewProjMatrix);
    bool reprojectionOk = false;
    int2 prevPixel = int2(0, 0);
    if (any(isnan(prevClip)) || any(isinf(prevClip)) || prevClip.w <= 0.0f) {
        dbg.reprojFailDegenerateFrames += 1u;
    }
    else {
        const float2 ndc = prevClip.xy / prevClip.w;
        const float2 imageSize = float2(float(pushConst.screenWidth), float(pushConst.screenHeight));
        prevPixel = int2(floor((ndc * 0.5f + 0.5f) * imageSize));
        // M1-A offset experiment (RESTIR_PT_REPROJ_OFFSET, test only): shifting the reuse source pixel in
        // x manufactures the cross-pixel parallax the static fixture lacks.  offset == 0 leaves prevPixel
        // untouched (byte-identical to the self-pixel behavior); the shifted pixel goes through the same
        // bounds check below, so an out-of-image source is counted as a bounds failure / skip.
        prevPixel.x += pushConst.reprojOffset;
        if (prevPixel.x < 0 || prevPixel.y < 0 || prevPixel.x >= pushConst.screenWidth
            || prevPixel.y >= pushConst.screenHeight) {
            dbg.reprojFailBoundsFrames += 1u;
        }
        else {
            reprojectionOk = true;
        }
    }

    if (reprojectionOk) {
        const uint prevIndex = uint(prevPixel.y) * uint(pushConst.screenWidth) + uint(prevPixel.x);
        const PTReservoir previous = reservoirPrev[prevIndex];
        // The previous pixel must have had a receiver too, otherwise there is no target to reuse.
        if (previous.matIdx < 0) {
            dbg.reprojFailNoPrevReceiverFrames += 1u;
        }
        else {
            dbg.reprojOkFrames += 1u;
            dbg.reprojOkSave = 1u;

            const bool crossPixel =
                (prevPixel.x != int(threadIndex.x)) || (prevPixel.y != int(threadIndex.y));
            // MA1's A: the reprojected reservoir holds a reusable direction sample (generating pdf > 0,
            // unit-length world direction).  Camera-direct-emissive pixels store omega = (0,0,0) and are
            // rejected here (they have no direction to reuse).
            const float omegaLengthSq = dot(previous.omega, previous.omega);
            // M1-A diagnostic (RESTIR_PT_FORCE_INVALID, test only): pretend there is no reusable
            // direction at all so the w_prev = 0 / m_c path can be measured on its own.  Everything
            // else (M += M_prev, m_prev fallback, selection) is unchanged.
            const bool forceInvalid = pushConst.forceInvalid != 0;
            const bool candidateValid = !forceInvalid && (previous.M > 0.0f) && (previous.pHat > 0.0f)
                                        && (previous.pSource > 0.0f) && !isnan(previous.pSource)
                                        && !isinf(previous.pSource) && !any(isnan(previous.omega))
                                        && !any(isinf(previous.omega)) && (omegaLengthSq > 0.25f)
                                        && (omegaLengthSq < 2.25f);
            // Candidate slot: geometry/timing only (B's data-independent M bookkeeping; M is merged even
            // when the candidate cannot produce a sample).
            const bool mergeFrame = previous.M > 0.0f;

            if (mergeFrame) {
                const float c = min(previous.M, float(pushConst.mCap));
                pPrevMapped = previous.pHat;  // P_prev, J = 1

                bool candidateHit = false;
                float3 fPrev = float3(0.0f);
                if (candidateValid) {
                    dbg.attemptSave = 1u;
                    dbg.attemptFrames += 1u;
                    if (crossPixel)
                        dbg.crossAttemptSave = 1u;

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
                    if (!traceSurfacePT(candidateRay, hit2, x2Mat)) {
                        dbg.failMissFrames += 1u;
                    }
                    else if (!any(hit2.material.emissive > float3(0.0f))) {
                        dbg.failNonEmissiveFrames += 1u;
                    }
                    else {
                        const float cosX1 = dot(surface.hitNormal, previous.omega);
                        if (cosX1 <= 0.0f) {
                            dbg.failBacksideFrames += 1u;
                        }
                        else {
                            const float3 bsdfPrev = getBSDF(surface.material, previous.omega,
                                                            surface.hitNormal, surface.outgoing,
                                                            surface.TBN, true);
                            fPrev = bsdfPrev * cosX1 * hit2.material.emissive;
                            pHatCurPrev = luminancePT(fPrev);
                            candidateHit = pHatCurPrev > 0.0f;
                        }
                    }

                    if (candidateHit) {
                        dbg.acceptSave = 1u;
                        dbg.hitFrames += 1u;
                        if (crossPixel)
                            dbg.crossHitSave = 1u;
                    }
                }
                else {
                    dbg.candidateInvalidFrames += 1u;
                }

                // Talbot m_prev.  Under the static self-pixel identity P_prev == P_cur this is exactly
                // c/(1+c).  When the candidate cannot produce a sample (P_prev or P_cur == 0) the weight
                // must still be the deterministic c/(1+c): zeroing it would make m_c correlate with
                // out_prev and bias the merge (see the file comment).  w_prev itself stays 0 in that
                // case, so no ghost energy is added.
                const float numerator = c * pPrevMapped;
                const float denominator = pHatCurPrev + numerator;
                if (candidateHit && pPrevMapped > 0.0f && denominator > 0.0f) {
                    mPrev = clamp(numerator / denominator, 0.0f, 1.0f);
                    // B1 statistics range (M1_CONTRACT §4.1): a candidate that produced a sample, i.e.
                    // M_prev>0 && pHat_prev>0 && P_cur>0.  ("merged" in the dump log = this count.)
                    dbg.merged = 1u;
                    // Self check (M1_CONTRACT §4, static self-pixel only): P_prev == P_cur => m_prev ==
                    // c/(1+c).  Cross-pixel candidates have no such premise (MA1/M4 only measure them).
                    if (!crossPixel) {
                        const float expected = c / (1.0f + c);
                        const float diff = abs(mPrev - expected);
                        if (diff > 1e-6f)
                            dbg.violations += 1u;
                        dbg.maxDiffBits = max(dbg.maxDiffBits, asuint(diff));
                    }
                }
                else {
                    mPrev = c / (1.0f + c);
                }

                const float mC = 1.0f - mPrev;
                const float wC = mC * canonical.pHat
                                 * (canonical.pSource > 0.0f ? (1.0f / canonical.pSource) : 0.0f);
                // W_prev = weightSum_prev / pHat_prev is the reused sample's reservoir weight; its
                // generating density is prev.pSource (the sample field that travels with omega).
                const float wPrev = mPrev * pHatCurPrev
                                    * (previous.pHat > 0.0f ? previous.weightSum / previous.pHat : 0.0f);

                // The candidate sample with its target re-evaluated at the current receiver; hitCount stays
                // the pixel-level value of this frame's canonical sample.
                PTReservoir candidateSample = previous;
                candidateSample.radiance = fPrev;
                candidateSample.pHat = pHatCurPrev;
                candidateSample.hitCount = canonical.hitCount;
                candidateSample.hitPos = canonical.hitPos;
                candidateSample.matIdx = canonical.matIdx;

                // MakeGIReservoir(canonical, 1/p_source, p_hat(canonical), m_c).  W is not stored in the
                // reservoir (dump / shade derive it as weightSum / pHat), only weightSum / pHat / M are.
                merged.M = 1.0f;
                merged.weightSum = wC;
                merged.pHat = canonical.pHat;

                // CombineGIReservoirs(previousCandidate, w_prev): add first, then test the replacement.
                merged.weightSum += wPrev;
                merged.M += previous.M;
                uint randomSeed = canonical.rngState;
                const float replacementUniform = rand(randomSeed);
                if (merged.weightSum > 0.0f && replacementUniform * merged.weightSum < wPrev) {
                    merged.radiance = candidateSample.radiance;
                    merged.pHat = candidateSample.pHat;
                    merged.omega = candidateSample.omega;
                    merged.pSource = candidateSample.pSource;
                    dbg.selectedFrames += 1u;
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
        }
    }

    dbg.mPrev = mPrev;
    dbg.pHatCurPrev = pHatCurPrev;
    dbg.pPrevMapped = pPrevMapped;
    reservoirCur[index] = merged;
    debugBuffer[index] = dbg;
}

#endif
