#pragma once

// M3 of ReSTIR_GI2: one canonical GI sample per pixel and frame (M1), temporal reuse (M2) and spatial
// reuse (M3), with the reservoir semantics of SPEC section 3 (MakeGIReservoir / CombineGIReservoirs /
// FinalizeGIResampling).
//
// initialMain: primary ray -> x1, one NEE sample at x1 (direct light), one uniform hemisphere
//              BSDF sample -> x2, one NEE sample at x2 (baked as the reservoir radiance), and the
//              canonical reservoir (M = 1, weightSum = w_c, W = 1 / p_omega).  Reads H (only for the
//              M1 accumulate carry), writes W (this frame's canonical candidate).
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
[[vk::binding(StaticBindingPoints_ReSTIR_GI2::eAreaLights, 0)]] RWStructuredBuffer<AreaLight_ReSTIR_GI2, ScalarDataLayout> areaLightsBuffer;
// M5a zero copy ping pong: the two PixelData buffers live in *one* descriptor array and are selected by
// the push constant indices (0 = H history, 1 = W workspace).  The C++ side decides which pass reads /
// writes which element (ReSTIR_GI2::render()) and hands the indices in; no entry point derives them.
[[vk::binding(StaticBindingPoints_ReSTIR_GI2::ePixelData, 0)]] RWStructuredBuffer<PixelData_ReSTIR_GI2, ScalarDataLayout> pixelDataBuffers[2];
[[vk::binding(StaticBindingPoints_ReSTIR_GI2::eVelocityImage, 0)]] RWTexture2D<float4> velocityImage;
[[vk::binding(StaticBindingPoints_ReSTIR_GI2::eDebugBuffer, 0)]] RWStructuredBuffer<DebugPixel_ReSTIR_GI2, ScalarDataLayout> debugBuffer;
// M3: two int8 neighbour offsets packed per word (see getNeighborOffset).
[[vk::binding(StaticBindingPoints_ReSTIR_GI2::eNeighborOffsets, 0)]] RWStructuredBuffer<uint, ScalarDataLayout> neighborOffsetBuffer;
// M5b: light selection histogram, one uint per analytic area light (index == the areaLightsBuffer index).
// Debug only: every increment is behind pushConst.lightHistogram, so a normal run never touches it.
[[vk::binding(StaticBindingPoints_ReSTIR_GI2::eLightHistogram, 0)]] RWStructuredBuffer<uint, ScalarDataLayout> lightHistogramBuffer;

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

// SPEC 1: p_hat = lum(L_o * f_s); used for w_c, for the W denominator and (from M1 on) for the MIS.
// luminance() itself comes from nvshaders/functions.h.slang (Rec.709 weights).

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
//            1 / p_omega (SPEC V20), never p_hat / p_omega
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

// One next event estimation sample against the analytic area light list.
// Uniform light selection * uniform area sampling, so
//   p_nee(x) = 1 / (allowedCount * area)    [1/m^2]
// (allowedCount is areaLightCount unless <lightMask> disables lights; see below) and the estimator is
//   L_e * f_s * cos_x1 * cos_light / (d^2 * p_area)  (no MIS in M0).
float3 evalNEE(inout uint randomSeed, float3 pos, float3 normal, float3 outgoing, float3x3 TBN, BSDFMaterial material, bool isExt) {
    if (pushConst.areaLightCount <= 0) return float3(0.0f);

    // M5b lightMask (debug switch, default 0xFFFFFFFF = every light allowed).  The selection has to be
    // unbiased, so the masked lights are removed from the *sampling domain*, not rejected afterwards:
    //   allowedCount = popcount(mask & ((1 << lightCount) - 1))
    //   k            = floor(U * allowedCount)              (U = rand, uniform in [0,1))
    //   lightIndex   = index of the k-th allowed bit
    // and p_area is normalised by 1 / (allowedCount * area), i.e. exactly the full-mask expression with
    // areaLightCount replaced by allowedCount.  "Draw from all lights, then drop the masked ones" would
    // bias the estimator (it renormalises over a random subset); this mapping does not.
    const uint lightCount = uint(pushConst.areaLightCount);
    const uint mask       = pushConst.lightMask;
    // The mask is 32 bits wide, so a scene with more than 32 analytic lights could not address them
    // all; clamping the loop bound avoids a shift >= 32 (undefined in SPIR-V).  Every scene here has
    // fewer than 32 lights, so maskBits == lightCount and nothing changes.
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
    // survive" -- with the uniform selection above they must all be within noise of each other, and a
    // light that is never picked (or is masked out) shows up as a 0.  Guarded, so a normal run has no
    // atomic at all.
    if (pushConst.lightHistogram != 0)
        InterlockedAdd(lightHistogramBuffer[lightIndex], 1u);
    AreaLight_ReSTIR_GI2 light = areaLightsBuffer[lightIndex];

    float area = length(cross(light.edge1, light.edge2));
    if (!(area > 1e-8f)) return float3(0.0f);

    float u = rand(randomSeed);
    float v = rand(randomSeed);
    float3 lightPos = light.startPos + u * light.edge1 + v * light.edge2;

    float3 toLight = lightPos - pos;
    float distSq = dot(toLight, toLight);
    if (!(distSq > 1e-8f)) return float3(0.0f);
    float dist = sqrt(distSq);
    float3 wi = toLight / dist;

    float cosAtReceiver = dot(wi, normal);
    // The light cosine must never be able to switch a light off: light.normal comes from the mesh
    // triangle winding (see createSourceData()), which is the same side that traceSurface() keeps
    // emissive on.  For the rare light that has no usable triangle, the C++ side falls back to the
    // AABB axis and sets twoSided = 1, in which case |cos| is used (a two sided emitter) instead.
    float cosAtLight = dot(light.normal, -wi);
    if (light.twoSided != 0)
        cosAtLight = abs(cosAtLight);
    if (!(cosAtReceiver > 0.0f) || !(cosAtLight > 0.0f)) return float3(0.0f);

    // Shadow ray, stopped just before the sampled point so the light quad itself never blocks.
    float tMax = dist * 0.9999f;
    if (!(tMax > 1e-5f)) return float3(0.0f);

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
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) return float3(0.0f);

    float3 bsdf = getBSDF(material, wi, normal, outgoing, TBN, isExt);
    // M5b: same expression as before with areaLightCount -> allowedCount, which is bit identical when
    // the mask allows every light (allowedCount == lightCount).
    float pArea = 1.0f / (float(allowedCount) * area);
    float3 result = light.color * bsdf * (cosAtReceiver * cosAtLight / distSq) / pArea;
    if (any(isnan(result)) || any(isinf(result))) return float3(0.0f);
    return result;
}
