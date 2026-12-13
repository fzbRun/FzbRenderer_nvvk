#pragma once

// M3 of ReSTIR_GI2: one canonical GI sample per pixel and frame (M1), temporal reuse (M2) and spatial
// reuse (M3), with the reservoir semantics of SPEC section 3 (MakeGIReservoir / CombineGIReservoirs /
// FinalizeGIResampling).
//
// initialMain: primary ray -> x1, one *BSDF-sampled* direction (Phase B) -> x2, and (Phase A) *no* NEE at
//              x2.  The radiance baked into the reservoir depends on where x2 landed, in four cases:
//              the material emissive when x2 is on an emissive body (this is the shipped direct-light
//              path, because neeAtX1 defaults to 0 and rule 1 is then gated off), 0 when x2 is on an
//              ordinary surface, RayMiss() for a miss, and 0 for a declared-light hit while neeAtX1 = 1
//              (that transport belongs to the x1 NEE).  Plus the canonical reservoir (M = 1,
//              weightSum = w_c, W = 1 / p_source).  Reads H (only for the M1 accumulate carry), writes
//              W (this frame's canonical candidate).
// temporalMain: the temporal merge of M2 with the reprojected reservoir of the previous frame, in
//              place on W: reads W[this pixel] + H[reprojected / neighbour pixels], writes
//              W[this pixel] (<ReSTIR_GI2_temporal.slang> owns that block).
// spatialMain: the temporally merged reservoir becomes the *first* candidate (SPEC V3), then k =
//              <spatialNeighbors> neighbour reservoirs taken from the int8 offset table are merged
//              with the defensive pairwise MIS of SPEC 4.2, C = 1 + k.  Reads W (own pixel and the
//              neighbours), writes H (the finished reservoir, i.e. this frame's final result).
// shadeMain:   out = emissive + direct(x1) + f(z) * W, where f(z) is the integrand of the sample
//              that ended up selected by the merges (V12: f must belong to z).  Reads H.
//
// M5a: the whole ping pong is index driven (pushConst.inputBufferIndex / outputBufferIndex), see
// loadPixelData / storePixelData below.  The roles are fixed (H = history, W = workspace) and need no
// parity flip: initialMain consumes the *whole* previous frame's H before spatialMain rewrites it.
//
// mode 0 shades f(z) / p_source, mode 1 shades f(z) * W.  Both use the very same sample and the
// same seed (xxhash32(pixel, frame)), so the two runs differ only by the reservoir bookkeeping.
// Temporal reuse only runs in mode 1, so mode 0 is the untouched M0/M1 single sample baseline.
//
// Phase A: the shipped estimator is the *pure BSDF-sampled direct light*, so pushConst.neeAtX1
// defaults to 0.  It drops the direct term at x1 (evalNEE is still called and its random stream is
// rolled back, so every downstream draw stays bit identical to the neeAtX1 = 1 run) and it also gates
// rule 1 off, so the BSDF sample at x2 keeps the declared emitters and carries the direct light.
// pushConst.zeroDeclaredEmitterHit only matters while neeAtX1 = 1 (it disables rule 1 there); with
// neeAtX1 = 1 and zeroDeclaredEmitterHit = 1 the image is the pre-Phase-A one (x1 NEE + rule 1).
//
// <accumulate> (default **0** from M2 on) is the temporary M1 device: it sums the shaded color over
// frames in PixelData.accum / sampleCount and outputs the mean.  It MUST stay off now that the
// reservoir itself is reused across frames, otherwise the temporal reuse and this sliding average
// count the same history twice (V8 / old ReSTIRGI D6).  The switch is kept for the M1 checks only.
//
// <maxFrames> is the length of the temporal window (pushConst.maxFrameCount): <= 1 turns temporal
// reuse off (a dynamic scene has no usable previous frame) and also disables the render() frame cap.

#include "feature/PathTracing/shaders/pathTracingCommon.slang"
#include "renderer/ReSTIRGI2/ReSTIR_GI2Shaderio.h"

// Bindings 0 (textures) and 1 (out image) plus the TLAS of set 1 are declared by pathTracingCommon.
[[vk::push_constant]] ConstantBuffer<ReSTIR_GI2Constant, ScalarDataLayout> pushConst;
// Phase B: the analytic area light buffer (binding 2) is gone.  evalNEE() samples the scene XML
// <light> array out of SceneInfo.lights[] -- the same list PathTracing samples (see evalNEE below).
// M5a zero copy ping pong: the two PixelData buffers live in *one* descriptor array and are selected by
// the push constant indices (0 = H history, 1 = W workspace).  The C++ side decides which pass reads /
// writes which element (ReSTIR_GI2::render()) and hands the indices in; no entry point derives them.
[[vk::binding(StaticBindingPoints_ReSTIR_GI2::ePixelData, 0)]] RWStructuredBuffer<PixelData_ReSTIR_GI2, ScalarDataLayout> pixelDataBuffers[2];
[[vk::binding(StaticBindingPoints_ReSTIR_GI2::eVelocityImage, 0)]] RWTexture2D<float4> velocityImage;
[[vk::binding(StaticBindingPoints_ReSTIR_GI2::eDebugBuffer, 0)]] RWStructuredBuffer<DebugPixel_ReSTIR_GI2, ScalarDataLayout> debugBuffer;
// M3: two int8 neighbour offsets packed per word (see getNeighborOffset).
[[vk::binding(StaticBindingPoints_ReSTIR_GI2::eNeighborOffsets, 0)]] RWStructuredBuffer<uint, ScalarDataLayout> neighborOffsetBuffer;
// M5b: light selection histogram, one uint per *scene* light (index == the SceneInfo.lights[] index).
// Debug only: every increment is behind pushConst.lightHistogram, so a normal run never touches it.
[[vk::binding(StaticBindingPoints_ReSTIR_GI2::eLightHistogram, 0)]] RWStructuredBuffer<uint, ScalarDataLayout> lightHistogramBuffer;
// Phase C acceptance: one float2 per pixel, (direct, reservoir) = (luminance of the emissive + NEE
// term at x1, luminance of f(z) * W).  Written by shadeMain only when pushConst.termStats != 0 and
// summed on the CPU into one "term stats" line per frame; with the default 0 nothing is stored, so a
// normal run pays one bool test and an 8 byte dummy allocation.
[[vk::binding(StaticBindingPoints_ReSTIR_GI2::eTermStats, 0)]] RWStructuredBuffer<float2, ScalarDataLayout> termStatsBuffer;
// Phase D follow-up (diagnostic only): spatial-pass MIS statistics, four float4 per pixel:
//   [4i + 0] = (sumMSurviving, misSum, rejectedAfterMIS, C_used)
//   [4i + 1] = (rejJacobian, rejCosOrDistance, rejVisibility, rejEnvironment)
//   [4i + 2] = (misWeightCur, zeroWeightCandidates, selectedNeighbour, mergedCount)
//   [4i + 3] = (C_valid, C_used / C_valid, validCandidateCount, nearSpecularGuarded)
// sumMSurviving = m_c(Y_c) + sum of the m_j of the candidates that were evaluated successfully.  The
// two halves are evaluated on *different* samples now (the canonical branch on Y_c, the m_j on their
// own Y_j), so this sum is no longer ~1 by construction: sum_i m_i(y) = 1 holds at one and the same y
// only.  It is kept as a distribution readout, not as a self check.
// rejectedAfterMIS counts the candidates that failed the validity chain (shift Jacobian / receiver
// cosine or degenerate distance / visibility ray / environment sample); zeroWeightCandidates counts
// every candidate with m_j == 0, including those whose radiance is 0 (a legal zero target, not a
// rejection).  C_valid is the number of sources that could actually produce y (the canonical plus every
// candidate with J > 0 && visible && cos > 0); the MIS denominator uses the constant proxy (C - 1), so
// ratio = C_used / C_valid > 1 means "the denominator counts sources that cannot contribute".
// Written by spatialMain only when pushConst.misStats != 0 (env RESTIR_GI2_MIS_STATS).
[[vk::binding(StaticBindingPoints_ReSTIR_GI2::eMisStats, 0)]] RWStructuredBuffer<float4, ScalarDataLayout> misStatsBuffer;

// The only two places that touch the ping pong pair.  The index is always the one the C++ side put into
// this pass's push constant, so the "which buffer" decision exists exactly once per pass.
PixelData_ReSTIR_GI2 loadPixelData(uint pixelIndex)
{
    return pixelDataBuffers[pushConst.inputBufferIndex][pixelIndex];
}

void storePixelData(uint pixelIndex, PixelData_ReSTIR_GI2 pixelData)
{
    pixelDataBuffers[pushConst.outputBufferIndex][pixelIndex] = pixelData;
}

// SPEC 1 / SPEC 2.2 (Phase C): p_hat = lum(L_o * f_s * cos_r), i.e. the *integrand* f of the sample.
// The receiver cosine is part of the target from Phase C on: a direction that lands behind the receiver
// has no target, p_hat = 0, and therefore weight 0.  luminance() itself comes from
// nvshaders/functions.h.slang (Rec.709 weights).
//
// This is the *only* place a target is evaluated.  The four consumers -- the candidate weight
// w_i = m_i * p_hat(Y_i) * W_i * |J_i|, the final division W = weightSum / p_hat(Y), the MIS target
// P_j^cur, and the pulled-back p_hat_{<-j} = stored.pHat / J_j -- all read this same field, so they
// cannot disagree about the cosine.  `cosAtReceiver` must be the geometric cosine at the receiver the
// target is evaluated at (a stored p_hat already carries its own receiver's cosine).
float giTargetFunction(float3 radiance, float3 bsdf, float cosAtReceiver) {
    if (!(cosAtReceiver > 0.0f)) return 0.0f;   // behind the receiver: no target, hence no weight
    const float target = luminance(radiance * bsdf * cosAtReceiver);
    return (isfinite(target) && target > 0.0f) ? target : 0.0f;
}

//----------------------------------------------------------------------------------------------
// Reservoir semantics (SPEC section 3).  These three functions are the only places that write
// weightSum / W / M, and they are written for an arbitrary number of candidates so that the
// temporal (M2) and spatial (M3) passes can reuse them unchanged.  M1 feeds exactly one
// canonical candidate, which is a special case, not a hard coded assumption.
//----------------------------------------------------------------------------------------------

// SPEC 3.2: M_cap (GRIS 8.3, default 20).  It is applied at the exit of a pass only.
// M5b: M_cap is a runtime push constant now (pushConst.mCap, <mCap> / RESTIR_GI2_MCAP), so the
// {20, 40, 80} matrix experiment runs without recompiling.  It is read in exactly two places, both
// marked "M5b M_cap": the exit clamp in FinalizeGIResampling() and c_prev in the temporal Talbot
// merge.  With the default 20 the arithmetic is the one the old constant 20.0f gave: 20 is exactly
// representable, so min(x, float(20)) == min(x, 20.0f) bitwise.

// SPEC 2.2 / 3.4: turn one candidate into a one-candidate reservoir.
//   sample : the candidate's sample fields (position / normal / radiance / RNGState / isEnvironment)
//   Wc     : the *input* UCW of that candidate; for the canonical sample it is the analytic
//            1 / p_source, the BSDF solid angle density of the sampled direction (SPEC V20), never
//            p_hat / p_source
//   pHat   : p_hat evaluated at the candidate's sample, at the *current* receiver (SPEC 2.2)
//   misWeight : m_i of that candidate.  A single canonical candidate has m_c = 1 (Eq.38 with M = 1)
//            and J_c = 1 (identity shift), so w_c = 1 * pHat * Wc and W = weightSum / pHat.
//            The temporal pass passes m_c = 1 - m_prev instead.
// An environment sample (isEnvironment != 0) keeps its p_hat on purpose: it is a valid sample for
// its own pixel, it is only barred from reuse (see the GIReservoir.isEnvironment comment).
GIReservoir MakeGIReservoir(GIReservoir sample, float Wc, float pHat, float misWeight = 1.0f)
{
    if (!isfinite(pHat) || pHat < 0.0f) pHat = 0.0f;
    if (!isfinite(Wc) || Wc < 0.0f) Wc = 0.0f;
    if (!isfinite(misWeight) || misWeight < 0.0f) misWeight = 0.0f;
    misWeight = min(misWeight, 1.0f);

    GIReservoir res = sample;
    res.M         = 1.0f;                       // one candidate has entered the stream
    res.weightSum = misWeight * pHat * Wc;      // w_c = m_c * p_hat * W_c * J_c, with J_c = 1
    res.pHat      = pHat;                       // the denominator FinalizeGIResampling() needs
    res.W         = (pHat > 0.0f) ? (res.weightSum / pHat) : 0.0f;
    return res;
}

// SPEC 3.1 / V22: ADD FIRST, THEN TEST.  The replacement probability is w_i / weightSum_updated,
// never w_i / weightSum_before.
//   wIn      : w_i = m_i * p_hat(Y_i) * src.W * |J_i| (SPEC 2.2); the caller computes it, so the
//              Jacobian is multiplied exactly once (SPEC section 5)
//   src.pHat : must already be p_hat(Y_i) evaluated at the *current* receiver, because that value
//              becomes the denominator of the merged reservoir
// Invalid candidates (p_hat = 0, J <= 0 / non finite, shift failed, occluded) arrive with wIn = 0.
// They are NOT skipped: weightSum += 0 and M += src.M still happen, and the candidate still takes
// part in the MIS denominator of the caller (SPEC 3.5, V1).  There is no early return here.
// Returns true when the candidate in src replaced the one stored in dst.
bool CombineGIReservoirs(inout GIReservoir dst, GIReservoir src, float wIn, inout uint randomSeed)
{
    if (!isfinite(wIn) || wIn < 0.0f)
        wIn = 0.0f;

    dst.weightSum += wIn;                       // add first (SPEC 3.1 / V22)
    dst.M += src.M;                             // M merges by addition, not by max (SPEC 3.2)

    // Consume the uniform unconditionally, i.e. *before* the "pool still empty" early out.  Skipping
    // it for pixels whose candidates all had w_i = 0 made the random stream fork on sample content,
    // which breaks reproducibility (and the random replay that SPEC appendix A7 wants).  It is the
    // last RNG use of initialMain and Combine is also reused by the M3 spatial loop, so keeping the
    // consumption independent of the data is the safe contract.
    const float replacementUniform = rand(randomSeed);

    if (!(dst.weightSum > 0.0f))
        return false;                           // still 0: every candidate so far had w_i = 0

    if (replacementUniform * dst.weightSum < wIn)  // then test with the updated weightSum
    {
        dst.position = src.position;
        dst.normal   = src.normal;
        dst.radiance = src.radiance;
        dst.pHat     = src.pHat;
        dst.age      = src.age;
        dst.RNGState = src.RNGState;
        dst.isEnvironment = src.isEnvironment;   // never let the flag desynchronise from the sample
        return true;
    }
    return false;
}

// SPEC 3.3: W = weightSum / p_hat(z) and nothing else -- no 1/M, no 1/Z (both are already inside
// the m_i of w_i).  weightSum == 0 means "no candidate contributed": W = 0 and the sample becomes
// empty, so this can never produce 0/0 (a NaN would spread over the whole screen through reuse).
void FinalizeGIResampling(inout GIReservoir res)
{
    // M5b M_cap (1/2): the exit clamp.  SPEC 3.2: clamp at the exit, never while merging.
    // With pushConst.mCap == 20 this is bit identical to the old `min(res.M, 20.0f)`.
    res.M = min(res.M, float(pushConst.mCap));

    if (!(res.weightSum > 0.0f) || !(res.pHat > 0.0f))
    {
        res.weightSum = 0.0f;
        res.W         = 0.0f;
        res.pHat      = 0.0f;
        res.position  = float3(0.0f);
        res.normal    = float3(0.0f);
        res.radiance  = float3(0.0f);
        return;                                 // M keeps the candidate count (SPEC 3.2 / 3.5)
    }

    res.W = res.weightSum / res.pHat;
}

//----------------------------------------------------------------------------------------------
// M2 temporal reuse helpers (SPEC 4.1/4.2/5, engineering guide 7.2/9.2)
//----------------------------------------------------------------------------------------------

// Neighbor validity check that only looks at the G-buffer (engineering guide 9.2, the same test and
// the same thresholds as SIByL's gbuffer_prev_interface.hlsli:60-68 / SE.Addon.RestirGI.cpp:165-166:
// temporalNormalThreshold = 0.5 dot (~60 degrees), temporalDepthThreshold = 0.1 relative).
// This is the *only* legal early out (SPEC 3.5): it never looks at W, radiance or M, so it cannot
// conditionalise the reservoir sample (V18).
bool IsValidNeighbor(float3 normalCur, float3 normalPrev, float depthCur, float depthPrev)
{
    if (!(dot(normalCur, normalPrev) > 0.5f))
        return false;

    const float maxDepth = max(depthCur, depthPrev);
    if (!(maxDepth > 0.0f) || !isfinite(maxDepth))
        return false;

    return abs(depthCur - depthPrev) / maxDepth < 0.1f;
}

// SPEC 5.1 / engineering guide 7.2, J = d_omega_target / d_omega_source:
//   J = |cos phi2_target| / |cos phi2_source| * d_source^2 / d_target^2
// "cosine follows the target, distance squared follows the source" (SPEC 5.2): both cosines use the
// *sample* normal n2, the numerator distance runs from the *source* receiver to x2, the denominator
// distance from the *target* receiver to x2.
// Returns 0 for a degenerate shift, which SPEC 5.4 turns into w_i = 0 (never into a skip).
//
// M3: the same function serves the temporal pass (source = previous frame's receiver, target =
// current receiver) and the spatial pass (source = the neighbour pixel's receiver, target = the
// current receiver).  It is the only place that computes J, and J still appears exactly twice in
// the callers (multiplied in w_i, divided in p_hat_{<-i}), SPEC 5 / A1.
//
// M4 follow-up: why a shift was rejected.  This only feeds the debug readback (the CPU breaks the
// "J_t <= 0" count down by cause); no weight depends on it.
static const uint kJacobianRejectNone        = 0u;  // valid ratio, or the identity early out
static const uint kJacobianRejectEmptyPrev   = 1u;  // previous reservoir empty (assigned by the caller)
static const uint kJacobianRejectBackside    = 2u;  // signed cosine <= 0 / < 1e-4  (SPEC 5.4 step 3)
static const uint kJacobianRejectDistance    = 3u;  // receiver -> sample distance below 1e-4 (step 2)
static const uint kJacobianRejectNonFinite   = 4u;  // ratio non finite or <= 0            (step 4)

// SPEC 5.4 (M2 F1): the decision order is part of the contract --
//   1) the two receivers are the *same world point* (<= 1e-5 m) -> return exactly 1, early out.
//      This must come first: deciding it after the degenerate guards returns 1 +/- round-off for
//      the ratio of two nearly equal distances/cosines, and that breaks the "identity shift is
//      bit-exactly 1" self check (SPEC 5.3 Tip 5.1) as well as the static-scene m_prev = c/(1+c)
//      identity (the residual 1e-7 wobble in J_t becomes a wobble in m_prev).
//   2) any distance < eps                            -> 0
//   3) either *signed* cosine <= 0 (< 1e-4)          -> 0
//   4) otherwise the ratio, taking |cos|             <- abs() is used *only* here
//
// M4 (M3 review issue 1): step 3 must test the *signed* cosine.  Both cosines used to be wrapped in
// abs() before the test, so "the connection lands on the back side of the sample's surface"
// (cos phi_2^r <= 0 or cos phi_2^q <= 0) could never reject anything and a back facing reuse kept a
// positive weight: exactly the two rows of the SPEC 5.4 table that say p_hat(Y) = 0 => w = 0.
// The sign rejects, the magnitude only enters the ratio, which is what SPEC 5.1/5.2 write as
// |cos phi_2^r| / |cos phi_2^q|.
//
// rejectReason is a *diagnostic* out parameter (kJacobianReject*): it reports which guard rejected the
// shift.  It never influences the returned value, and the spatial caller ignores it.
float shiftJacobian(float3 receiverTarget, float3 receiverSource, float3 samplePos, float3 sampleNormal,
                    out uint rejectReason)
{
    rejectReason = kJacobianRejectNone;
    if (distance(receiverTarget, receiverSource) <= 1e-5f)
        return 1.0f;

    const float3 vecTarget = receiverTarget - samplePos;
    const float3 vecSource = receiverSource - samplePos;
    const float  distTarget = length(vecTarget);
    const float  distSource = length(vecSource);

    const float kMinDistance = 1e-4f;  // SPEC 5.4: pathological Jacobian below ~0.1 mm
    if (!(distTarget > kMinDistance) || !(distSource > kMinDistance))
    {
        rejectReason = kJacobianRejectDistance;
        return 0.0f;
    }

    // SPEC 5.4 step 3: signed cosines decide the rejection (1e-4 also rejects grazing connections).
    const float cosTargetSigned = dot(sampleNormal, vecTarget / distTarget);
    const float cosSourceSigned = dot(sampleNormal, vecSource / distSource);
    if (!(cosTargetSigned > 1e-4f) || !(cosSourceSigned > 1e-4f))
    {
        rejectReason = kJacobianRejectBackside;
        return 0.0f;
    }

    // SPEC 5.4 step 4: abs() only in the ratio (both values are > 1e-4 here, so it is a no-op).
    const float cosTarget = abs(cosTargetSigned);
    const float cosSource = abs(cosSourceSigned);
    const float jacobian = (cosTarget * distSource * distSource) / (cosSource * distTarget * distTarget);
    if (!isfinite(jacobian) || !(jacobian > 0.0f))
    {
        rejectReason = kJacobianRejectNonFinite;
        return 0.0f;
    }
    // B2 diagnostic: every rejection above still applies, only the ratio is replaced.
    if (pushConst.diagForceJacobianOne != 0) return 1.0f;
    return jacobian;
}

// Visibility of a reused sample point seen from the *current* receiver (SPEC 3.5, V19).  A blocked
// connection turns p_hat into 0, which turns the candidate weight into 0, never into a skip.
bool visibleToSample(float3 receiverPos, float3 samplePos)
{
    const float3 toSample = samplePos - receiverPos;
    const float  distSq = dot(toSample, toSample);
    if (!(distSq > 1e-8f))
        return false;

    const float dist = sqrt(distSq);
    const float3 wi = toSample / dist;
    const float  tMax = dist * 0.9999f;  // stop just before the sample point itself
    if (!(tMax > 1e-5f))
        return false;

    RayDesc shadowRay;
    shadowRay.Origin = receiverPos + 1e-4f * wi;
    shadowRay.Direction = wi;
    shadowRay.TMin = 0.0f;
    shadowRay.TMax = tMax;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(topLevelAS, RAY_FLAG_NONE, 0xFF, shadowRay);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit();
    }
    return q.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
}

CallablePayload makeEmptyPayload(uint seed, float3 outgoing) {
    CallablePayload payload;
    payload.randomSeed = seed;
    payload.bsdf = float3(1.0f);
    payload.pdf = 1.0f;
    payload.hitPos = float3(0.0f);
    payload.hitNormal = float3(0.0f);
    payload.outgoing = outgoing;
    payload.incidence = outgoing;
    payload.isExt = true;
    payload.directionLightDir = float3(0.0f);
    payload.directionLightRadiance = float3(0.0f);
    return payload;
}

PixelData_ReSTIR_GI2 makeEmptyPixelData(uint seed) {
    PixelData_ReSTIR_GI2 pixelData;
    pixelData.reservoir.position = float3(0.0f);
    pixelData.reservoir.normal = float3(0.0f);
    pixelData.reservoir.radiance = float3(0.0f);
    pixelData.reservoir.weightSum = 0.0f;
    pixelData.reservoir.W = 0.0f;
    pixelData.reservoir.M = 0.0f;
    pixelData.reservoir.age = 0;
    pixelData.reservoir.RNGState = seed;
    pixelData.reservoir.pHat = 0.0f;
    pixelData.reservoir.isEnvironment = 0;
    pixelData.hitPos = float3(0.0f);
    pixelData.hitNormal = float3(0.0f);
    pixelData.outgoing = float3(0.0f);
    pixelData.emissive = float3(0.0f);
    pixelData.directLight = float3(0.0f);
    pixelData.f = float3(0.0f);
    pixelData.sourcePdf = 1.0f / (2.0f * M_PI);
    pixelData.materialIndex = -1;
    pixelData.accum = float3(0.0f);
    pixelData.sampleCount = 0;
    pixelData.texCoords = float2(0.0f);
    return pixelData;
}

float3 RayMiss(float3 rayDirection) {
    SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    if (sceneInfo.useSky == 1) return evalSimpleSky(sceneInfo.skySimpleParam, rayDirection);
    else return sceneInfo.backgroundColor;
}

// Inline ray query for the shading point: position, shading normal, TBN, emissive and the
// textured material (same construction as the ReSTIR_GI reference implementation).
// `texCoords` is the (already y flipped) UV that was used to texture the material, or (0,0) when the
// material has no texture map.  M3 stores it in PixelData so that the separate spatial pass can
// rebuild the very same textured BSDFMaterial of this pixel (it has no CallablePayload).
bool traceSurface(RayDesc ray, inout CallablePayload payload, out int materialIndex, out float2 texCoords) {
    materialIndex = -1;
    texCoords = float2(0.0f);
    if (any(isnan(ray.Direction))) return false;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(topLevelAS, RAY_FLAG_NONE, 0xFF, ray);

    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit();
    }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return false;

    float2 barycentricCoords = q.CommittedTriangleBarycentrics();
    float4x3 worldToObject = q.CommittedWorldToObject4x3();
    float4x3 objectToWorld = q.CommittedObjectToWorld4x3();
    int instanceIndex = q.CommittedInstanceIndex();
    uint primitiveIndex = q.CommittedPrimitiveIndex();

    SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    Instance instance = sceneInfo.instances[instanceIndex];
    Mesh mesh = sceneInfo.meshes[instance.meshIndex];

    materialIndex = instance.materialIndex;
    payload.material = sceneInfo.materials[instance.materialIndex];

    const float3 barycentrics = float3(1.0 - barycentricCoords.x - barycentricCoords.y,
                                       barycentricCoords.x, barycentricCoords.y);

    float3 triPos[3];
    triPos = q.CommittedGetIntersectionTriangleVertexPositions();
    const float3 localPosition = triPos[0] * barycentrics.x + triPos[1] * barycentrics.y + triPos[2] * barycentrics.z;
    payload.hitPos = float3(mul(float4(localPosition, 1.0), objectToWorld));

    const float3 edge1 = triPos[1] - triPos[0];
    const float3 edge2 = triPos[2] - triPos[0];
    const float3 geoNormal = normalize(cross(edge1, edge2));
    payload.hitNormal = normalize(mul(geoNormal, transpose(worldToObject)).xyz);

    float cosineON = dot(payload.hitNormal, -ray.Direction);
    if (cosineON <= 0.0f) payload.hitNormal = -payload.hitNormal;
    if (payload.material.type != MaterialType::Dielectric && payload.material.type != MaterialType::RoughDielectric)
        payload.material.emissive *= cosineON > 0.0f ? 1.0f : 0.0f;

    float3 tangent, bitangent;
    orthonormalBasis(payload.hitNormal, tangent, bitangent);
    payload.TBN = float3x3(tangent, bitangent, payload.hitNormal);

    if (payload.material.materialMapIndex.x >= 0 || payload.material.materialMapIndex.y >= 0 || payload.material.materialMapIndex.z >= 0) {
        int3 indices = getTriangleIndices(mesh.dataBuffer, mesh.triMesh, primitiveIndex);
        float2 sampleTexCoords = getTriangleAttribute<float2>(mesh.dataBuffer, mesh.triMesh.texCoords, indices, barycentrics);
        sampleTexCoords.y = 1.0f - sampleTexCoords.y;
        texCoords = sampleTexCoords;
        getTextueData(payload, sampleTexCoords);
    }

    return true;
}

//----------------------------------------------------------------------------------------------
// Phase B / B1+B2: next event estimation against the *scene* lights.
//
// The light list is SceneInfo.lights[0 .. min(numLights, LIGHT_COUNT)) -- the scene XML <light>
// entries, i.e. exactly the list PathTracing samples (pathTracingCommon.slang initNEE).  The emitted
// radiance is
//     radiance = light.color * light.intensity            (PathTracing's Light{color,intensity})
// and *not* the material emissive of the emitter geometry.  The two happen to agree in veach-ajar
// (<intensity>100</intensity> vs <bsdf><emissive>100</emissive>), which is exactly why mixing them up
// is so easy to miss: the material emissive is the radiance the emitter *surface* shows to a camera,
// and Phase C is the only place that may look at it (the x2 self-emission test).  The pre-Phase-B
// version of this function used material.emissive as the light radiance and produced the 8x / 10x
// brightness accidents.
//
// One light is selected uniformly among the lights <lightMask> allows, so the density of a sampled
// direction is
//     p = (1 / allowedCount) * p_light(wi)
// where p_light is a solid angle density for an area light (1/S for the spherical rectangle sampler,
// d^2/(area*cos_l) for uniform area sampling) and 1 (a delta) for direction / point / spot.  Every
// branch below is the same estimator
//     radiance * bsdf * cos_r / p
// which is what makes the four types comparable and the two area samplers provably equivalent.
//----------------------------------------------------------------------------------------------

// Shadow ray toward a sample point at distance `dist`, stopped just before it so the emitter itself
// never blocks its own sample.  Returns true when the connection is occluded.
bool neeOccludedAtDistance(float3 pos, float3 wi, float dist)
{
    const float tMax = dist * 0.9999f;
    if (!(tMax > 1e-5f)) return true;

    RayDesc shadowRay;
    shadowRay.Origin = pos + 1e-4f * wi;
    shadowRay.Direction = wi;
    shadowRay.TMin = 0.0f;
    shadowRay.TMax = tMax;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(topLevelAS, RAY_FLAG_NONE, 0xFF, shadowRay);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit();
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

// Shadow ray to infinity, for the delta lights that have no sample point on a surface (direction,
// point, spot).  The origin offset / TMin follow PathTracing's direction light (hitTest()).
bool neeOccludedToInfinity(float3 pos, float3 wi)
{
    RayDesc shadowRay;
    shadowRay.Origin = pos + 1e-3f * wi;
    shadowRay.Direction = wi;
    shadowRay.TMin = 1e-3f;
    shadowRay.TMax = INFINITE;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(topLevelAS, RAY_FLAG_NONE, 0xFF, shadowRay);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit();
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

// B3: uniform *solid angle* sampling of one one-sided rectangular area light.
//
// Geometry (Scene.cpp:325-334): corner = pos, the rectangle is pos + u*edge1 + v*edge2 with u,v in
// [0,1], and the emission normal is n = normalize(cross(edge1, edge2)) -- the same normal and the same
// single sidedness PathTracing uses (`dot(-sampleDir, light.direction) > 0`).  The receiver has to be
// on the +n side, i.e. z0 = dot(n, pos - hitPos) < 0; then cos_l > 0 holds for *every* point of the
// rectangle (the sign of dot(n, p - x) cannot change across a plane), so no abs() is needed anywhere.
//
// The returned sample is uniform over the solid angle S the rectangle subtends (Urena et al. 2013; the
// Girard sum is the same math as commonFunction.slang sphereRectangleSample / initQuadrilateral), so
// the density is a *solid angle* density:
//     p_light(wi) = 1 / S      [1/sr]
// Equivalence with the uniform area sampler: domega = cos_l / d^2 dA, hence
//     p_light = p_area * d^2 / cos_l,   p_area = 1/area
// and the two estimators
//     solid angle : radiance * bsdf * cos_r / (1/S)
//     area        : radiance * bsdf * cos_r * cos_l / (d^2 * p_area)
// are the same integral.  The RESTIR_GI2_AREA_SAMPLER self check renders both and compares the means.
//
// Assumes edge1 perpendicular to edge2 (true for every analytic light of these scenes -- all of them
// are built from the unit plane.  PathTracing makes the same assumption: it uses |e1| * |e2| as area).
bool sampleSphericalRectangle(float3 hitPos, float3 corner, float3 edge1, float3 edge2, float u, float v,
                              out float3 wi, out float distToLight, out float pdfLight)
{
    wi = float3(0.0f);
    distToLight = 0.0f;
    pdfLight = 0.0f;

    const float exl = length(edge1);
    const float eyl = length(edge2);
    if (!(exl > 1e-8f) || !(eyl > 1e-8f)) return false;

    const float3 axisX = edge1 / exl;
    const float3 axisY = edge2 / eyl;
    const float3 axisZ = normalize(cross(axisX, axisY));   // == normalize(cross(edge1, edge2))

    // Single sided: the receiver must see the emitting side.  z0 < 0 is exactly cos_l > 0 over the
    // whole rectangle, so the (u, v) sample can never land on the dark side.
    const float3 d = corner - hitPos;
    const float  z0 = dot(d, axisZ);
    if (!(z0 < 0.0f)) return false;

    const float z0sq = z0 * z0;
    const float x0 = dot(d, axisX);
    const float y0 = dot(d, axisY);
    const float x1 = x0 + exl;
    const float y1 = y0 + eyl;
    const float y0sq = y0 * y0;
    const float y1sq = y1 * y1;

    // Normals of the four planes through the eye and one rectangle edge; only z is normalised (the
    // Girard sum only needs its cosine).
    float3 n0 = float3(0.0f, z0, -y0);
    n0.z /= sqrt(z0sq + y0sq);
    float3 n1 = float3(-z0, 0.0f, x1);
    n1.z /= sqrt(z0sq + x1 * x1);
    float3 n2 = float3(0.0f, -z0, y1);
    n2.z /= sqrt(z0sq + y1sq);
    float3 n3 = float3(z0, 0.0f, -x0);
    n3.z /= sqrt(z0sq + x0 * x0);

    const float g0 = acos(clamp(-n0.z * n1.z, -1.0f, 1.0f));
    const float g1 = acos(clamp(-n1.z * n2.z, -1.0f, 1.0f));
    const float g2 = acos(clamp(-n2.z * n3.z, -1.0f, 1.0f));
    const float g3 = acos(clamp(-n3.z * n0.z, -1.0f, 1.0f));

    const float b0 = n0.z;
    const float b1 = n2.z;
    const float b0sq = b0 * b0;
    const float k = 2.0f * M_PI - g2 - g3;
    const float S = max(g0 + g1 - k, 0.0f);   // solid angle of the rectangle [sr]
    if (!(S > 0.0f)) return false;
    pdfLight = 1.0f / S;

    const float au = u * S + k;
    const float fu = (cos(au) * b0 - b1) / sin(au);
    float cu = 1.0f / sqrt(fu * fu + b0sq) * (fu > 0.0f ? 1.0f : -1.0f);
    cu = clamp(cu, -1.0f + 1e-6f, 1.0f - 1e-6f);
    float xu = -(cu * z0) / sqrt(1.0f - cu * cu);
    xu = clamp(xu, x0, x1);

    const float dl = sqrt(xu * xu + z0sq);
    const float h0 = y0 / sqrt(dl * dl + y0sq);
    const float h1 = y1 / sqrt(dl * dl + y1sq);
    const float hv = h0 + v * (h1 - h0);
    const float hv2 = hv * hv;
    const float yv = hv2 < 1.0f - 1e-6f ? (hv * dl) / sqrt(1.0f - hv2) : y1;

    // Vector from the receiver to the sampled point of the rectangle (same frame reconstruction as the
    // reference implementation: xu / yv are the in-plane coordinates, z0 * axisZ the plane offset).
    const float3 toLight = xu * axisX + yv * axisY + z0 * axisZ;
    distToLight = length(toLight);
    if (!(distToLight > 1e-8f) || !isfinite(distToLight)) return false;
    wi = toLight / distToLight;
    return true;
}

//----------------------------------------------------------------------------------------------
// Is the second bounce hit x2 on one of the *declared* area lights (the NEE light list)?
//
// Why the question exists: the reservoir bakes exactly one radiance estimate per path, so what the
// BSDF sample finds at x2 has to be classified into mutually exclusive cases, and this predicate is
// the boundary between the first two (Phase A: it is only consulted while neeAtX1 != 0):
//   * x2 on a declared area light (this function), neeAtX1 = 1 and zeroDeclaredEmitterHit = 1 ->
//     radiance = 0.  The path "this emitter -> x1 -> eye" is exactly what the NEE at x1 already
//     estimated (the BSDF sample and the light sample cover the same transport), so adding it again
//     would count that light twice.  With neeAtX1 = 0 there is no x1 NEE, so this test is short
//     circuited away and the emitter is kept (the shipped BSDF-only direct light).
//   * x2 on any other emissive body -> radiance = material emissive.  With neeAtX1 = 1 such a body is
//     outside the NEE sampling domain, so the BSDF sample is the only estimator that can see it.
//   * x2 on an ordinary surface -> radiance = 0 (Phase A: direct light only, no 1-bounce indirect).
//
// Why not pathTracingCommon.slang's isPosInLight(): it loops `i < NEE_MAX_SAMPLE_NUM` (= 1), so it
// would only ever test lights[0] and silently miss lights[1..].  This renderer's NEE list is
// lights[0 .. min(numLights, LIGHT_COUNT)) (see evalNEE below), so the loop bound must be that one.
// isPosInDirectionLight() is shared code (PathTracing / LightInject compile it), so it is left
// untouched; the Area branch below is the same 2x2 solve, written out per light with the right bound.
//
// Two conditions, both necessary:
//   1. x2 lies in the light's plane:  |dot(x2 - corner, direction)| < 1e-3   [metres]
//      (Scene.cpp:325-334: pos = corner v0, direction = normalize(cross(edge1, edge2)))
//   2. x2 lies inside the parallelogram: solve (x2 - corner) = u * edge1 + v * edge2 and require
//      u, v in [0, 1], with a small *parametric* epsilon (a fraction of the edge lengths, so it
//      scales with the light instead of being an absolute distance in metres).
// Only LightType::Area can own geometry, so every other type is skipped.
//----------------------------------------------------------------------------------------------
bool isPosOnNeeLightList(float3 pos, SceneInfo s) {
    const float kPlaneEpsilon = 1e-3f;   // plane distance [m]: same order as the old isPosInDirectionLight
    const float kEdgeEpsilon  = 1e-4f;   // parametric slack of u / v (fraction of edge1 / edge2)

    const uint lightCount = uint(clamp(s.numLights, 0, int(LIGHT_COUNT)));
    for (uint i = 0u; i < lightCount; ++i) {
        const Light light = s.lights[i];
        if (light.type != int(LightType::Area)) continue;

        const float3 w = pos - light.pos;
        // Written as !(abs(...) < eps) so a NaN (a broken hit position) counts as "not on the light".
        if (!(abs(dot(w, light.direction)) < kPlaneEpsilon)) continue;

        const float3 e1 = light.edge1;
        const float3 e2 = light.edge2;
        const float d11 = dot(e1, e1);
        const float d12 = dot(e1, e2);
        const float d22 = dot(e2, e2);
        const float det = d11 * d22 - d12 * d12;
        if (!(det > 1e-12f)) continue;   // degenerate (zero area) light: never "inside"

        const float invDet = 1.0f / det;
        const float we1 = dot(w, e1);
        const float we2 = dot(w, e2);
        // Same solve as isPosInDirectionLight()'s Area branch (Cramer on the 2x2 Gram matrix).
        const float u = (d22 * we1 - d12 * we2) * invDet;
        const float v = (d11 * we2 - d12 * we1) * invDet;
        if ((u >= -kEdgeEpsilon) && (u <= 1.0f + kEdgeEpsilon) &&
            (v >= -kEdgeEpsilon) && (v <= 1.0f + kEdgeEpsilon))
            return true;
    }
    return false;
}

float3 getDirectLight(inout uint randomSeed, float3 pos, float3 normal, float3 outgoing, float3x3 TBN, BSDFMaterial material, bool isExt) {
    const int numLights = pushConst.sceneInfoAddress[0].numLights;
    if (numLights <= 0) return float3(0.0f);
    const uint lightCount = min(uint(numLights), uint(LIGHT_COUNT));
    if (lightCount == 0u) return float3(0.0f);

    const uint mask = pushConst.lightMask;
    const uint maskBits = min(lightCount, 32u);

    uint allowedCount = 0u;
    for (uint i = 0u; i < maskBits; ++i) allowedCount += (mask >> i) & 1u;
    if (allowedCount == 0u) return float3(0.0f); // no allowed light: contribute 0 (never divide by zero); logged once on the CPU

    const uint k = min(uint(rand(randomSeed) * float(allowedCount)), allowedCount - 1u);
    uint lightIndex = 0u;
    uint seen = 0u;
    for (uint i = 0u; i < maskBits; ++i){
        if (((mask >> i) & 1u) == 0u) continue;
        if (seen == k){
            lightIndex = i;
            break;
        }
        ++seen;
    }

    if (pushConst.lightHistogram != 0) InterlockedAdd(lightHistogramBuffer[lightIndex], 1u);

    const Light light = pushConst.sceneInfoAddress[0].lights[lightIndex];
    const float3 radiance = light.color * light.intensity;

    if (light.type == int(LightType::Direction)) {
        // delta light: its pdf is 1 (the selection probability 1/N is applied by the light mask /
        // allowedCount normalisation).  Do NOT also divide by 1/(4*pi*d^2): the delta already collapses
        // the solid-angle measure, dividing again would be 4*pi too bright.
        const float3 wi = -light.direction; // light.direction points from the light into the scene
        const float cosAtReceiver = dot(wi, normal);
        if (!(cosAtReceiver > 0.0f)) return float3(0.0f);
        if (neeOccludedToInfinity(pos, wi)) return float3(0.0f);

        const float3 bsdf = getBSDF(material, wi, normal, outgoing, TBN, isExt);
        const float3 result = radiance * bsdf * cosAtReceiver; // / pdf, pdf = 1
        if (any(isnan(result)) || any(isinf(result))) return float3(0.0f);
        return result;
    }

    return float3(0.0f);
}

// One next event estimation sample against the scene light list (see the block comment above).
// Uniform light selection * per light sampling, so
//   p = (1 / allowedCount) * p_light(wi)
// and every branch returns radiance * bsdf * cos_r / p.
float3 evalNEE(inout uint randomSeed, float3 pos, float3 normal, float3 outgoing, float3x3 TBN, BSDFMaterial material, bool isExt) {
    // Scene.cpp never stores more than LIGHT_COUNT lights, so the clamp is defensive only (a corrupt
    // numLights must never index past lights[]).
    const int numLights = pushConst.sceneInfoAddress[0].numLights;
    if (numLights <= 0) return float3(0.0f);
    const uint lightCount = min(uint(numLights), uint(LIGHT_COUNT));
    if (lightCount == 0u) return float3(0.0f);

    // M5b lightMask (debug switch, default 0xFFFFFFFF = every light allowed).  The selection has to be
    // unbiased, so the masked lights are removed from the *sampling domain*, not rejected afterwards:
    //   allowedCount = popcount(mask & ((1 << lightCount) - 1))
    //   k            = floor(U * allowedCount)              (U = rand, uniform in [0,1))
    //   lightIndex   = index of the k-th allowed bit
    // and p is normalised by 1 / allowedCount, i.e. exactly the full-mask expression with lightCount
    // replaced by allowedCount.  "Draw from all lights, then drop the masked ones" would bias the
    // estimator (it renormalises over a random subset); this mapping does not.
    const uint mask       = pushConst.lightMask;
    // The mask is 32 bits wide, so a scene with more than 32 lights could not address them all;
    // clamping the loop bound avoids a shift >= 32 (undefined in SPIR-V).  LIGHT_COUNT is 2 today.
    const uint maskBits   = min(lightCount, 32u);

    uint allowedCount = 0u;
    for (uint i = 0u; i < maskBits; ++i)
        allowedCount += (mask >> i) & 1u;
    if (allowedCount == 0u)
        return float3(0.0f);  // no allowed light: contribute 0 (never divide by zero); logged once on the CPU

    const uint k = min(uint(rand(randomSeed) * float(allowedCount)), allowedCount - 1u);
    uint lightIndex = 0u;
    uint seen       = 0u;
    for (uint i = 0u; i < maskBits; ++i)
    {
        if (((mask >> i) & 1u) == 0u)
            continue;
        if (seen == k)
        {
            lightIndex = i;
            break;
        }
        ++seen;
    }
    // With mask == 0xFFFFFFFF this loop is the identity (the k-th set bit of an all-ones mask is k), so
    // lightIndex and the single rand() above are bit identical to the pre-M5b selection.

    // M5b: light selection histogram.  Counted at the *selection* point (before any of the geometric
    // early outs below), so the counts are "how often was light i chosen", not "how often did it
    // survive".  The bin index is the SceneInfo light index.  Guarded, so a normal run has no atomic.
    if (pushConst.lightHistogram != 0)
        InterlockedAdd(lightHistogramBuffer[lightIndex], 1u);

    const Light light = pushConst.sceneInfoAddress[0].lights[lightIndex];
    // PathTracing convention (pathTracingCommon.slang initNEE): color * intensity is the radiance.
    const float3 radiance = light.color * light.intensity;

    //--------------------------------------------------------------------------------------------
    // Direction light: a delta, so there is no sampling and pdf = 1.  Only visibility is tested; no
    // distance falloff and no cos at the light (an infinitely distant emitter).
    //--------------------------------------------------------------------------------------------
    if (light.type == int(LightType::Direction)) {
        // delta light: its pdf is 1 (the selection probability 1/N is applied by the light mask /
        // allowedCount normalisation).  Do NOT also divide by 1/(4*pi*d^2): the delta already collapses
        // the solid-angle measure, dividing again would be 4*pi too bright.
        const float3 wi = -light.direction;   // light.direction points from the light into the scene
        const float cosAtReceiver = dot(wi, normal);
        if (!(cosAtReceiver > 0.0f)) return float3(0.0f);
        if (neeOccludedToInfinity(pos, wi)) return float3(0.0f);

        const float3 bsdf = getBSDF(material, wi, normal, outgoing, TBN, isExt);
        const float3 result = radiance * bsdf * cosAtReceiver;   // / pdf, pdf = 1
        if (any(isnan(result)) || any(isinf(result))) return float3(0.0f);
        return result;
    }

    //--------------------------------------------------------------------------------------------
    // Point / Spot: a delta emitter at light.pos.  L_i = intensity / d^2, so the contribution is
    // color*intensity * bsdf * cos_r / d^2 with pdf = 1 (the delta carries no density to divide out;
    // the "one sample on a 4*pi sphere at distance d" density 1/(4*pi*d^2) is *not* divided out here:
    // this renderer has no BSDF/light-sample MIS, so dividing by it would only scale the image by 4*pi).
    // A spot additionally requires the receiver to be inside its cone (coneAngle in degrees,
    // Scene.cpp:301-303); the cone axis is light.direction, which points from the light into the scene.
    //--------------------------------------------------------------------------------------------
    if (light.type == int(LightType::Point) || light.type == int(LightType::Spot)) {
        // delta light: its pdf is 1 (the selection probability 1/N is applied by the light mask /
        // allowedCount normalisation).  Do NOT also divide by 1/(4*pi*d^2): the delta already collapses
        // the solid-angle measure, dividing again would be 4*pi too bright.
        const float3 toLight = light.pos - pos;
        const float  distSq  = dot(toLight, toLight);
        if (!(distSq > 1e-8f)) return float3(0.0f);
        const float dist = sqrt(distSq);
        const float3 wi  = toLight / dist;

        const float cosAtReceiver = dot(wi, normal);
        if (!(cosAtReceiver > 0.0f)) return float3(0.0f);

        if (light.type == int(LightType::Spot)) {
            // Spot is a delta as well: the same pdf = 1 rule applies to its contribution (the cone is
            // only a support test, not a density).
            // coneAngle is in degrees (Scene.cpp:301-303); avoid radians() so no extra stdlib symbol
            // is needed in the else-unused branch.
            const float cosCone = cos(clamp(light.coneAngle, 0.0f, 180.0f) * (M_PI / 180.0f));
            if (!(dot(-wi, light.direction) > cosCone)) return float3(0.0f);
        }
        if (neeOccludedAtDistance(pos, wi, dist)) return float3(0.0f);

        const float3 bsdf = getBSDF(material, wi, normal, outgoing, TBN, isExt);
        const float3 result = radiance * bsdf * cosAtReceiver / distSq;
        if (any(isnan(result)) || any(isinf(result))) return float3(0.0f);
        return result;
    }

    //--------------------------------------------------------------------------------------------
    // Area light: two samplers, one estimator (B3).
    //   geometric = cos_l / d^2 for the uniform area sampler (whose density is an *area* density),
    //               1 for the solid angle sampler (its density is already a solid angle density).
    //   p_light   = 1/area  or  1/S
    //   return      radiance * bsdf * cos_r * geometric / (p_light / allowedCount)
    //--------------------------------------------------------------------------------------------
    if (light.type == int(LightType::Area)) {
        // B3 self check: 0 = follow the XML attribute, 1 = force uniform area, 2 = force solid angle.
        bool spherical = (light.SphericalRectangleSample != 0);
        if (pushConst.areaSampler == 1) spherical = false;
        else if (pushConst.areaSampler == 2) spherical = true;

        float3 wi        = float3(0.0f);
        float  dist      = 0.0f;   // receiver -> sampled light point
        float  pdfLight  = 0.0f;   // per light density: area [1/m^2] or solid angle [1/sr]
        float  geometric = 1.0f;   // cos_l / d^2 for the area sampler, 1 for the solid angle sampler
        bool   sampled   = false;

        if (spherical) {
            sampled = sampleSphericalRectangle(pos, light.pos, light.edge1, light.edge2, rand(randomSeed),
                                               rand(randomSeed), wi, dist, pdfLight);
            // cos_l > 0 is guaranteed by the single sided sampler, so only the receiver cosine is left.
        } else {
            const float area = length(cross(light.edge1, light.edge2));
            if (area > 1e-8f) {
                const float3 lightPos = light.pos + rand(randomSeed) * light.edge1 + rand(randomSeed) * light.edge2;
                const float3 toLight  = lightPos - pos;
                const float  distSq   = dot(toLight, toLight);
                if (distSq > 1e-8f) {
                    dist = sqrt(distSq);
                    wi   = toLight / dist;
                    // Single sided: the light cosine uses the scene normal (cross(edge1, edge2)), never
                    // abs().  A receiver on the back side of the emitter gets no contribution, exactly
                    // like the solid angle sampler's z0 < 0 rejection.
                    const float cosAtLight = dot(light.direction, -wi);
                    if (cosAtLight > 0.0f) {
                        geometric = cosAtLight / distSq;
                        pdfLight  = 1.0f / area;
                        sampled   = true;
                    }
                }
            }
        }
        if (!sampled) return float3(0.0f);

        const float cosAtReceiver = dot(wi, normal);
        if (!(cosAtReceiver > 0.0f)) return float3(0.0f);
        if (neeOccludedAtDistance(pos, wi, dist)) return float3(0.0f);

        const float3 bsdf   = getBSDF(material, wi, normal, outgoing, TBN, isExt);
        const float  p      = pdfLight / float(allowedCount);   // light selection * per light density
        const float3 result = radiance * bsdf * (cosAtReceiver * geometric) / p;
        if (any(isnan(result)) || any(isinf(result))) return float3(0.0f);
        return result;
    }

    // LightType::Non (or anything unknown): no contribution.
    return float3(0.0f);
}
