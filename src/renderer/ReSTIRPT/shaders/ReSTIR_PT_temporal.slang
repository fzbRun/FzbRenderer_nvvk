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
// Invalid-candidate bookkeeping (M1-A closure, MERGE_BOOKKEEPING.md option (c)).  The MIS coefficients
// stay data-independent: c = min(M_prev, mCap) only, m_prev = c/(1+c), m_c = 1 - m_prev, and M is merged
// on EVERY frame with a candidate slot (M += M_prev, GI2 semantics) whether or not the candidate
// produced a sample.  What changes is the candidate's *weight* when the previous reservoir exists but
// cannot produce a sample: instead of w_prev = 0 (the old behavior, which in the degenerate
// "every candidate invalid" probe measured 4096-frame energy = 1/21 = 0.048; it now measures 1.000268
// with off0 unchanged byte for byte), the previous estimate is carried as a scalar,
// w_prev = m_prev * previous.weightSum.  For a same-pixel reuse (J = 1, the sample direction is
// unchanged) that scalar is exactly what the valid branch degenerates to when P_prev == P_cur, and it
// makes the recursion O_t = m_c*s_c + m_prev*O_{t-1} hold with constant coefficients, i.e. a fixed point
// E[O] = E[s_c] = I for any valid/invalid sequence -- no coefficient 1 <-> 1/(1+c) switching while the
// previous estimate is non-zero (that was the biased "m_c = 1 on invalid" diag fix, 0a046fa) and no
// full-weight single-sample passthrough while it is non-zero (the M=1 reset, which showed a 1/N
// transient).
// On such a frame the selected sample is the previous one (merged keeps previous.radiance/pHat/omega/
// pSource) so the carried scalar is normalised by its own target (lum(f) == pHat => shade == weightSum);
// this is also what keeps the reservoir alive when this frame's canonical sample is a miss (97.9% of the
// frames on the analytic fixture), which would otherwise be zeroed by Finalize's pHat <= 0 clear.
// Cross-pixel invalid candidates keep w_prev = 0: the scalar carry has no room for the shift, (x1_prev ->
// x1) spatial bias must not leak into the A1 energy gate (depth3 reconnection owns that case).
// M1-A closed 2026-12-09 on: off0 unbiased (1.000268 global / 0.998866 block median, B3 0.9992,
// invalid-only 1.000268, empty-slot reuse policy in place).  KNOWN RESIDUAL, NOT A GATE: off2/off8 are
// still ~10% low (0.8780/0.8988 global; off8 block median 1.1025 > 1, i.e. a spatial redistribution).
// It is the acceptance/reconnection error of *cross-pixel direction* reuse and belongs to depth3.
//
// DO NOT RETRY (measured, three times):
//  1. "Empty slot => canonical at full weight".  The image is the per-frame mean of the estimate and a
//     deposited sample is re-added by every later frame's carry, so the total gain is
//     sum_k m_prev^k = 1/(1-m_prev) = 1+c.  Depositing m_c*s gives gain 1; depositing the full s while
//     the carry is live gives 1+c (measured off0 1.0236 / off2 1.4657 / off8 1.9054, B3 0.534; 1-D
//     simulation in build/logs/restir_pt/sim_merge.py reproduces 2.08/1.68/1.17/1.03).  So 1/(1+c) is an
//     amortisation rate, not lost energy (off0 1.000268 + B3 0.9992 prove it), and the deposit weight is
//     the wrong knob for the empty slot.
//  2. "M = 1 restart" (drop the carry and reset the confidence).  Same over-count, same 1/N transient.
//  3. "m_c = 1 on invalid candidates" (0a046fa).  +11.3% on off0, B3 0.588.
//  The correct fix was a reuse-policy one: when the cross-pixel source is empty, keep the history chain
//  alive by falling back to this pixel's own previous reservoir (see the fallback below).  off8 went
//  0.4308 -> 0.8988 with off0 byte-identical.
// The static-control self check below only judges m_prev == c/(1+c) on pixels where the premise
// P_prev == P_cur holds, i.e. the reprojected pixel is this same pixel (cross-pixel / camera motion is
// outside the identity's proof).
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


// depth3 route B (DEPTH3_CONTRACT §7): reconnect the stored x2 to THIS frame's receiver y1 and put the
// shift Jacobian into the weight.  J = cos2y*|x2-x1_base|^2 / (cos2x*|x2-y1|^2), both cosines SIGNED
// (never abs); this form -- SOURCE distance squared on top -- is the one a finite-difference test of the
// shift mapping reproduces to 1e-8 (build/logs/restir_pt/j_fd_check.py, three geometries); the inverted
// ratio is off by 18-107% and must not be used.  x1_base = previous.hitPos (each pixel writes its own x1
// into hitPos every frame, so the source reservoir carries the receiver that generated the suffix).
bool depth3RouteB(PTReservoir previous, CallablePayload surface, inout PTDebugPixel dbg,
                  out float3 fOut, out float pHatOut, out float jOut, out bool needsReplay) {
    fOut = float3(0.0f);
    pHatOut = 0.0f;
    jOut = 0.0f;
    needsReplay = false;

    const float3 y1 = surface.hitPos;
    const float3 x1b = previous.hitPos;
    // S1a: x2 and its normal are reconstructed from the stored (instance, primitive, bary), not stored.
    float3 x2, n2;
    int rcMat = -1;
    if (!reconnectionVertex(previous, x2, n2, rcMat))
        return false;
    const float3 toCur = x2 - y1;
    const float3 toBase = x2 - x1b;
    const float dCur2 = dot(toCur, toCur);
    const float dBase2 = dot(toBase, toBase);
    if (!(dCur2 > 1e-8f) || !(dBase2 > 1e-8f)) {
        dbg.reprojFailDegenerateFrames += 1u;  // degenerate distance (failDist)
        return false;
    }
    const BSDFMaterial mat2 = pushConst.sceneInfoAddress[0].materials[rcMat];
    // d_min / delta-lobe guard (paper 5.3): the shift is undefined there, so S1b-2 defers to the replay
    // fallback (counted as failReplay at the call site) instead of dropping the candidate.
    if (min(dCur2, dBase2) < ReSTIR_PT_DMin * ReSTIR_PT_DMin || isDeltaMaterial(surface.material)
        || isDeltaMaterial(mat2)) {
        dbg.rejDmin += 1u;
        needsReplay = true;
        return false;
    }
    const float3 wy = toCur * rsqrt(dCur2);      // y1 -> x2
    const float3 wb = toBase * rsqrt(dBase2);    // x1_base -> x2
    const float cos1 = dot(surface.hitNormal, wy);
    float cos2y, cos2x;
    float J = eq52Jacobian(y1, x1b, x2, n2, cos2y, cos2x);  // Eq 52, shared with the spatial pass
    const float cos2Out = dot(n2, previous.rcWi);
    if (!(cos1 > 0.0f) || !(cos2y > 0.0f) || !(cos2x > 0.0f) || !(cos2Out > 0.0f)) {
        dbg.failBacksideFrames += 1u;
        return false;
    }
    if (pushConst.rcJMode == 1) {
        J = 1.0f;  // negative control 1: pretend the shift is the identity
    }
    else if (pushConst.rcJMode == 2) {
        J = abs(cos2y) * dBase2 / (abs(cos2x) * dCur2);  // negative control 2: drop the sign
    }
    else if (pushConst.rcJMode == 3) {
        J = -J;  // negative control 3: flip the sign
    }
    dbg.jEvalFrames += 1u;
    if (!isfinite(J) || !(J > 0.0f)) {
        dbg.failBacksideFrames += 1u;
        return false;
    }
    if (pushConst.rcJMode == 0 && (J < ReSTIR_PT_JMin || J > ReSTIR_PT_JMax)) {
        dbg.jRejectFrames += 1u;  // failJ: reject, never clamp (clamping would bias)
        return false;
    }
    if (pushConst.visibility != 0 && !visibleToSample(y1, x2)) {
        dbg.failMissFrames += 1u;  // failV: connection blocked
        return false;
    }

    float3 t2, b2;
    orthonormalBasis(n2, t2, b2);
    const float3x3 tbn2 = float3x3(t2, b2, n2);
    const float3 bsdf1 = getBSDF(surface.material, wy, surface.hitNormal, surface.outgoing, surface.TBN, true);
    const float3 bsdf2 = getBSDF(mat2, previous.rcWi, n2, -wy, tbn2, true);
    dbg.suffixHitFrames += 1u;
    fOut = bsdf1 * cos1 * bsdf2 * cos2Out * previous.rcRadiance * J;
    pHatOut = luminancePT(fOut);
    jOut = J;
    return pHatOut > 0.0f;
}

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
    // depth3 support observability (dump col 18): did THIS frame's canonical sample reach a second
    // segment (x2 non-emissive, x3 emissive)?  The flag is produced by initial and travels in pathFlags,
    // so the temporal pass only has to read it -- no extra ray, no seed drift.
    dbg.hit2Save = (canonical.pathFlags & ReSTIR_PT_RcHasSecond) != 0u ? 1u : 0u;
    dbg.hit2Frames += dbg.hit2Save;
    dbg.jSaveBits = 0u;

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
        uint prevIndex = uint(prevPixel.y) * uint(pushConst.screenWidth) + uint(prevPixel.x);
        PTReservoir previous = reservoirPrev[prevIndex];
        // The previous pixel must have had a receiver too, otherwise there is no target to reuse.
        if (previous.matIdx < 0) {
            dbg.reprojFailNoPrevReceiverFrames += 1u;
        }
        else {
            dbg.reprojOkFrames += 1u;
            dbg.reprojOkSave = 1u;

            bool crossPixel = (prevPixel.x != int(threadIndex.x)) || (prevPixel.y != int(threadIndex.y));
            // GUARD (DEPTH3_CONTRACT §8.1): a temporal candidate must come from the pixel the camera
            // reprojects to.  A *spatially* different source feeds a neighbour's history into this pixel's
            // temporal M accumulation (M += M_prev), which is silently biased; only the test-only
            // REPROJ_OFFSET probe may do that, and it must say so explicitly.
            if (crossPixel && pushConst.allowCrossPixel == 0) {
                dbg.crossGuardFrames += 1u;
                previous.pHat = 0.0f;
                previous.weightSum = 0.0f;
            }
            // M1-A reuse policy (2026-12-09): if the reprojected (cross-pixel) source has no estimate --
            // Finalize cleared it because its own canonical sample missed -- fall back to this pixel's own
            // previous reservoir.  Without the fallback the merge slot is empty and the frame can only
            // write the canonical sample at the m_c share, with no carry: the direction-reuse chain dies
            // and off2/off8 go dark (measured 0.7396/0.4308 global; with the fallback 0.8780/0.8988, while
            // off0 is bit-identical because prevIndex == index there).  Keeping the history chain alive is
            // the fix; the deposit weight must NOT be raised to compensate (a full-weight deposit while the
            // carry is live has total gain sum_k m_prev^k = 1/(1-m_prev) = 1+c, i.e. a (1+c)x double count:
            // measured off0 1.0236 / off8 1.9054, B3 0.534).  The reused direction stays the one this pixel
            // generated, so the sample and its p_source remain a matched pair.
            if (crossPixel && (previous.pHat <= 0.0f || previous.weightSum <= 0.0f)) {
                dbg.fallbackFrames += 1u;  // M1-A policy: empty cross source -> this pixel's own history
                prevIndex = index;
                previous = reservoirPrev[prevIndex];
                prevPixel = int2(threadIndex);
                crossPixel = false;
            }
            // M1-A diagnostic (RESTIR_PT_FORCE_EMPTY_SRC, test only): make every cross-pixel candidate look
            // like an empty source reservoir (pHat = weightSum = 0), i.e. exactly what a cleared previous
            // pixel carries.  Same-pixel candidates are untouched, so off0 stays the self-pixel control.
            if (pushConst.forceEmptySrc != 0 && crossPixel) {
                previous.pHat = 0.0f;
                previous.weightSum = 0.0f;
            }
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
            // when the previous reservoir is empty, so m_prev stays a function of c alone).  Making the
            // empty slot a "no-op merge" (canonical at full weight, M = 1) was measured 2026-12-09 and
            // rejected: it over-shoots as a 1/N transient -- off0 1.9168/1.3555/1.0935/1.0236 at
            // 64/256/1024/4096 frames, B3 (64 vs 4096) = 0.534, off2 1.4657, off8 1.9054.  Reason: the
            // carried value is hit-conditioned (huge), so restarting the confidence at M = 1 gives it
            // m_prev = 1/2 instead of 1/21 and the image starts ~2x too bright.  See the file comment.
            const bool mergeFrame = previous.M > 0.0f;

            if (mergeFrame) {
                const float c = min(previous.M, float(pushConst.mCap));
                pPrevMapped = previous.pHat;  // P_prev, J = 1

                bool candidateHit = false;
                bool candidateIsDepth3 = false;  // the accepted candidate is a 2-vertex (indirect) path
                float rcDensityScale = 1.0f;     // DEAD multiplier: never assigned anywhere (the p2_old/p2_new rescale was never implemented); reserved hook only
                float rcJ = 0.0f;                // route B: the accepted candidate's Jacobian
                bool  usedReplay = false;        // S1b-2 (a): candidate came from the replay fallback
                float replayPdf = 1.0f;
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
                        // depth3 route A (DEPTH3_CONTRACT §0.3): the x1 -> omega1 -> x2 segment landed on
                        // an ordinary surface, so the reused sample may be a 2-vertex path.  Re-trace its
                        // SUFFIX direction from THIS frame's x2: the anchor moved (x1 is rebuilt every
                        // frame), but the reuse variable is the direction omega2, so J = 1 and the
                        // generating density stays prev.pSource (== p1*p2).  The target p_hat MUST be
                        // re-evaluated on the new x3 -- never reuse the stored pHat.
                        if (pushConst.depth3 != 0 && (previous.pathFlags & ReSTIR_PT_RcHasSecond) != 0u) {
                            dbg.suffixAttemptFrames += 1u;
                            if (pushConst.rcMode == 1) {
                                float jv = 0.0f;
                                bool needsReplay = false;
                                if (depth3RouteB(previous, surface, dbg, fPrev, pHatCurPrev, jv, needsReplay)) {
                                    candidateHit = true;
                                    candidateIsDepth3 = true;
                                    rcJ = jv;
                                    dbg.jSaveBits = asuint(jv);
                                }
                                else if (needsReplay) {
                                    // S1b-2 (a): d_min / delta lobe => the shift is undefined, so replay
                                    // the path from the current receiver with the stored root seed.  This is
                                    // the PSS fallback branch; its MIS is the conservative one (see contract).
                                    dbg.failReplay += 1u;
                                    const PTReplayPath rp =
                                        replayPath_PT(surface, previous.initRandomSeed, pushConst.maxPathLength);
                                    if (rp.pSource > 0.0f && any(rp.radiance > float3(0.0f))) {
                                        fPrev = rp.radiance;
                                        pHatCurPrev = luminancePT(fPrev);
                                        candidateHit = pHatCurPrev > 0.0f;
                                        candidateIsDepth3 = false;  // skeleton: no suffix carried by replay
                                        rcJ = 1.0f;
                                        replayPdf = rp.pSource;
                                        usedReplay = true;
                                    }
                                }
                            }
                            else {
                            // E3 (RESTIR_PT_RC_MODE=2, structural negative control): re-sample omega2 at
                            // the current x2 instead of reusing the stored direction.  The carried weight
                            // is deliberately left untouched, so this MUST move the difference gate.
                            float3 suffixDir = previous.rcWi;
                            bool suffixDirOk = true;
                            if (pushConst.rcMode == 2) {
                                CallablePayload resample = hit2;
                                resample.randomSeed = canonical.rngState;
                                resample.outgoing = -previous.omega;
                                resample.isExt = true;
                                BSDF_SAMPLE(resample);
                                suffixDir = normalize(resample.incidence);
                                suffixDirOk = (resample.pdf > 0.0f) && !any(isnan(suffixDir))
                                              && !any(isinf(suffixDir));
                            }
                            RayDesc suffixRay;
                            suffixRay.Origin = hit2.hitPos + 1e-3f * suffixDir;
                            suffixRay.Direction = suffixDir;
                            suffixRay.TMin = 0.001f;
                            suffixRay.TMax = INFINITE;

                            CallablePayload hit3;
                            hit3.randomSeed = canonical.rngState;
                            hit3.outgoing = -suffixDir;
                            hit3.isExt = true;
                            int x3Mat = -1;
                            if (!suffixDirOk || !traceSurfacePT(suffixRay, hit3, x3Mat)
                                || !any(hit3.material.emissive * pushConst.rcLeScale > float3(0.0f))) {
                                dbg.failMissFrames += 1u;  // suffix ray missed / hit a non-emitter
                            }
                            else {
                                dbg.suffixHitFrames += 1u;
                                const float cosX1 = dot(surface.hitNormal, previous.omega);
                                const float cosX2 = dot(hit2.hitNormal, suffixDir);
                                if (cosX1 <= 0.0f || cosX2 <= 0.0f) {
                                    dbg.failBacksideFrames += 1u;
                                }
                                else {
                                    const float3 bsdf1 = getBSDF(surface.material, previous.omega,
                                                                  surface.hitNormal, surface.outgoing,
                                                                  surface.TBN, true);
                                    const float3 bsdf2 = getBSDF(hit2.material, suffixDir,
                                                                 hit2.hitNormal, -previous.omega,
                                                                 hit2.TBN, true);
                                    fPrev = bsdf1 * cosX1 * bsdf2 * cosX2
                                            * (hit3.material.emissive * pushConst.rcLeScale);
                                    pHatCurPrev = luminancePT(fPrev);
                                    candidateHit = pHatCurPrev > 0.0f;
                                    candidateIsDepth3 = true;
                                }
                            }
                        }
                        }
                        else {
                            dbg.failNonEmissiveFrames += 1u;
                        }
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

                // Talbot m_prev, B accounting: m_prev = p_hat_prev / (p_hat_c + p_hat_prev); c does not
                // enter m (it lives in W via weightSum).  No valid candidate => p_hat_prev = 0 => m_prev
                // = 0 and the canonical keeps the full share (no scalar/EMA carry).
                const float numerator = pPrevMapped;  // B-accounting: M/c is a relative weight (L1594), never divides W or m
                const float denominator = pHatCurPrev + numerator;
                if (candidateHit && pPrevMapped > 0.0f && denominator > 0.0f) {
                    mPrev = clamp(numerator / denominator, 0.0f, 1.0f);
                    // B1 statistics range (M1_CONTRACT §4.1): a candidate that produced a sample, i.e.
                    // M_prev>0 && pHat_prev>0 && P_cur>0.  ("merged" in the dump log = this count.)
                    dbg.merged = 1u;
                    // Self check (M1_CONTRACT §4, static self-pixel only).  Under the B accounting
                    // (c does not enter m) the identity is P_prev == P_cur => m_prev == 1/2.  Only check
                    // when that premise actually holds (cross-frame sample changes break it by design).
                    const float premise = abs(pHatCurPrev - pPrevMapped);
                    if (!crossPixel && premise <= 1e-6f * max(1.0f, abs(pPrevMapped))) {
                        const float expected = 0.5f;
                        const float diff = abs(mPrev - expected);
                        if (diff > 1e-6f)
                            dbg.violations += 1u;
                        dbg.maxDiffBits = max(dbg.maxDiffBits, asuint(diff));
                    }
                }
                else {
                    // Root cause C: no valid candidate => p_hat_prev = 0 => m_prev = 0 (Eq 36
                    // normalisation), so the canonical keeps the full share.  The old c/(1+c) +
                    // whole-previous-estimate carry was an EMA (temporal smoothing), not a MIS weight,
                    // and it welded the time correlation.
                    mPrev = 0.0f;
                }

                // Test-only MIS extremes (RESTIR_PT_MIS_FORCE): 1 = canonical only, 2 = candidate only
                // (where a candidate produced a sample).  Never a production default.
                if (pushConst.misForce == 1) mPrev = 0.0f;
                else if (pushConst.misForce == 2 && candidateHit) mPrev = 1.0f;
                else if (pushConst.misForce == 3 && candidateHit) mPrev = 0.5f;  // E3: fixed 50/50, no sample freeze

                const float mC = 1.0f - mPrev;
                const float wC = mC * canonical.pHat
                                 * (canonical.pSource > 0.0f ? (1.0f / canonical.pSource) : 0.0f);
                // Candidate weight.  With a sample, W_prev = weightSum_prev / pHat_prev is the reused
                // sample's reservoir weight for the previous target, and its generating density is
                // prev.pSource (the field that travels with omega).
                float wPrev = mPrev * pHatCurPrev
                              * (previous.pHat > 0.0f ? previous.weightSum / previous.pHat : 0.0f)
                              * rcDensityScale;
                // E3 diagnostic only: dump the wPrev/wC ratio in col 19 (J is unused on this arm).
                if (pushConst.misForce == 3 && wC > 0.0f)
                    dbg.jSaveBits = asuint(wPrev / wC);
                // Scalar carry REMOVED (root cause C): the previous estimate is never added as a fake
                // candidate.  With mPrev = 0 the wPrev above is already 0 for an invalid candidate.

                // The candidate sample with its target re-evaluated at the current receiver; hitCount
                // stays the pixel-level value of this frame's canonical sample.  With a scalar carry and
                // no re-traced sample the previous sample itself is carried (its radiance / pHat / omega
                // / pSource), which keeps lum(radiance) == pHat so the shade normalisation stays exact.
                PTReservoir candidateSample = previous;
                if (candidateHit) {
                    candidateSample.radiance = fPrev;
                    candidateSample.pHat = pHatCurPrev;
                    if (usedReplay) {
                        candidateSample.pSource = replayPdf;
                    }
                    else if (candidateIsDepth3 && pushConst.rcMode == 1 && rcJ > 0.0f) {
                        // route B demarginalisation: the generating density expressed at the new receiver
                        // is p_source/J, and it must travel with the sample (J appears exactly twice,
                        // multiplied in w_prev and divided here).
                        candidateSample.pSource = previous.pSource / rcJ;
                    }
                    if (!candidateIsDepth3) {
                        // The reused direction now terminates on the emissive x2, so the carried path is
                        // one vertex shorter: the previous sample's suffix fields must not travel with it.
                        candidateSample.pathFlags = 2u << ReSTIR_PT_RcPathLenShift;
                        candidateSample.rcWi = float3(0.0f);
                        candidateSample.rcRadiance = float3(0.0f);
                        candidateSample.rcSeed = 0u;
                        candidateSample.rcInstanceID = 0xFFFFFFFFu;
                        candidateSample.rcPrimIndex = 0xFFFFFFFFu;
                        candidateSample.rcBary = float2(0.0f);
                        candidateSample.rcCached = float3(0.0f);
                    }
                }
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
