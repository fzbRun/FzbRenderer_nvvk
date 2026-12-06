// M3 of ReSTIR_GI2: one canonical GI sample per pixel and frame (M1), temporal reuse (M2) and spatial
// reuse (M3), with the reservoir semantics of SPEC section 3 (MakeGIReservoir / CombineGIReservoirs /
// FinalizeGIResampling).
//
// initialMain: primary ray -> x1, one NEE sample at x1 (direct light), one uniform hemisphere
//              BSDF sample -> x2, one NEE sample at x2 (baked as the reservoir radiance), the
//              canonical reservoir (M = 1, weightSum = w_c, W = 1 / p_omega), then the temporal
//              merge with the reprojected reservoir of the previous frame (see the temporal block).
//              Reads H (the previous frame's final reservoir), writes W (this frame's temporal result).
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
float3 evalNEE(inout uint randomSeed, float3 pos, float3 normal, float3 outgoing, float3x3 TBN,
               BSDFMaterial material, bool isExt) {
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

[numthreads(ReSTIR_GI2_GroupSize, ReSTIR_GI2_GroupSize, 1)]
[shader("compute")]
void initialMain(uint2 threadIndex : SV_DispatchThreadID) {
    if (any(threadIndex >= pushConst.screenSize)) return;
    uint pixelIndex = threadIndex.y * pushConst.screenSize.x + threadIndex.x;

    SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];

    // Seed depends only on pixel and frame (mode independent, so mode 0 and mode 1 are comparable).
    // M5b: the seed base shifts the whole stochastic chain for the paired-seed matrix experiment; with
    // pushConst.seedBase == 0 the added term is exactly 0u, so the hash input -- and every sample
    // drawn from it -- is bit identical to the pre-M5b build.
    uint randomSeed = xxhash32(uint3(threadIndex, uint(pushConst.frameIndex) + uint(pushConst.seedBase) * 0x9E3779B1u));

    PixelData_ReSTIR_GI2 pixelData = makeEmptyPixelData(randomSeed);
    const float pOmega = pixelData.sourcePdf;  // uniform hemisphere: p_omega = 1 / (2 pi)
    float pHat = 0.0f;
    // Temporal MIS state.  Declared here (not inside the shading branch) so the debug dump can
    // report it for every pixel; only read when pushConst.debugDump != 0.
    //   misWeightPrev : m_prev of the temporal Talbot merge (0 = no temporal candidate this frame)
    //   misWeightCur  : m_c = 1 - m_prev, exactly the weight handed to MakeGIReservoir()
    //   pHatCurPrev   : p_hat(Y_prev) evaluated at the *current* receiver
    //   jacobianTemporal : J_t actually used (1 when <temporalJacobian> is off)
    //   jacobianRejectReason : why J_t was rejected (kJacobianReject*), debug only -- the CPU splits
    //                          the "J_t <= 0" count by cause with it
    // Self check (SPEC 4.2, static scene): pHatCurPrev == pPrevMapped => m_prev == c / (1 + c)
    // with c = min(M_prev, mCap), so at the cap m_prev == mCap/(1+mCap) and m_c == 1/(1+mCap)
    // (20/21 and 1/21 with the default mCap = 20).
    float misWeightPrev = 0.0f;
    float pHatCurPrev = 0.0f;
    float jacobianTemporal = 1.0f;
    uint  jacobianRejectReason = kJacobianRejectNone;

    // M1 image space frame accumulation: carry the running sum over from the previous frame.
    // Application::onPreRender() does frameIndex = min(++frameIndex, MAX_FRAME) starting from -1, so
    // the very first frame has frameIndex == 0 and the first frame after resetFrame() (resize /
    // camera change / UI edit / scene switch) has frameIndex == 1: the sum restarts in both cases.
    // M1 leftover C: the condition used to be `frameIndex > 1`, which threw away the result of frame
    // 0 (SAVE_FRAME = n then summed n frames instead of n + 1).  The sum must restart on frame 0
    // only, which is exactly `frameIndex > 0`.
    if (pushConst.accumulate != 0 && pushConst.frameIndex > 0) {
        // M5a: inputBufferIndex is H, i.e. exactly the buffer shadeMain updated last frame.
        PixelData_ReSTIR_GI2 previous = loadPixelData(pixelIndex);
        pixelData.accum = previous.accum;
        pixelData.sampleCount = previous.sampleCount;
    }

    //--------------------------------------------------------------------------------------------
    // x1: primary ray
    //--------------------------------------------------------------------------------------------
    RayDesc ray;
    ray.TMin = 0.001f;
    ray.TMax = INFINITE;
    ray.Origin = sceneInfo.cameraPosition;

    const float2 pixelCenter = float2(threadIndex) + float2(0.5f, 0.5f);
    const float2 clipCoords = pixelCenter / float2(pushConst.screenSize) * 2.0f - 1.0f;
    float4 viewCoords = mul(float4(clipCoords, 1.0, 1.0), sceneInfo.projInvMatrix);
    viewCoords /= viewCoords.w;
    ray.Direction = normalize(mul(float4(normalize(viewCoords.xyz), 0.0), sceneInfo.viewInvMatrix).xyz);

    CallablePayload payload = makeEmptyPayload(randomSeed, -ray.Direction);
    int materialIndex = -1;
    float2 texCoords = float2(0.0f);

    if (!traceSurface(ray, payload, materialIndex, texCoords)) {
        // Background: nothing to shade, reservoir stays empty (W = 0).
        pixelData.emissive = RayMiss(ray.Direction);
    } else {
        pixelData.materialIndex = materialIndex;
        pixelData.hitPos = payload.hitPos;
        pixelData.hitNormal = payload.hitNormal;
        pixelData.outgoing = payload.outgoing;
        pixelData.emissive = payload.material.emissive;
        pixelData.texCoords = texCoords;   // M3: spatialMain rebuilds the textured BSDF from this
        pixelData.reservoir.position = payload.hitPos;
        pixelData.reservoir.normal = payload.hitNormal;

        const bool isLightSurface = luminance(payload.material.emissive) > 0.0f;
        if (!isLightSurface) {
            // Direct light at x1 (SPEC 2.2: separate pass, never folded into radiance or W).
            pixelData.directLight = evalNEE(randomSeed, payload.hitPos, payload.hitNormal,
                                            payload.outgoing, payload.TBN, payload.material, payload.isExt);

            // Canonical GI sample: uniform hemisphere around n1 (p_omega = 1/(2 pi) exactly,
            // which is what makes the SPEC 3.4 identity W * p_omega == 1 checkable).
            float r1 = rand(randomSeed);
            float r2 = rand(randomSeed);
            float phi = 2.0f * M_PI * r1;
            float cosTheta = r2;
            float sinTheta = sqrt(max(0.0f, 1.0f - cosTheta * cosTheta));
            float3 tangent, bitangent;
            orthonormalBasis(payload.hitNormal, tangent, bitangent);
            float3 wi = normalize(tangent * (sinTheta * cos(phi)) + bitangent * (sinTheta * sin(phi)) +
                                  payload.hitNormal * cosTheta);

            float cosAtReceiver = max(0.0f, dot(wi, payload.hitNormal));
            float3 bsdf = getBSDF(payload.material, wi, payload.hitNormal, payload.outgoing,
                                  payload.TBN, payload.isExt);

            //----------------------------------------------------------------------------------------
            // x2: second bounce, its outgoing radiance toward x1 is baked into the reservoir
            //----------------------------------------------------------------------------------------
            float3 radiance = float3(0.0f);
            float3 samplePos = float3(0.0f);
            float3 sampleNormal = float3(0.0f);
            int sampleIsEnvironment = 0;

            // M5b directOnly: with the switch on this condition is false, so the second bounce (one
            // traceSurface + the x2 evalNEE shadow ray) is skipped entirely; radiance / pHat / f stay 0
            // and the reservoir is still built below exactly as usual (shadeMain just does not use it).
            // With directOnly == 0 the second operand is constant true, so the branch is the old one.
            if (cosAtReceiver > 0.0f && pushConst.directOnly == 0) {
                RayDesc ray2;
                ray2.Origin = payload.hitPos + 0.00001f * wi;
                ray2.Direction = wi;
                ray2.TMin = 0.0f;
                ray2.TMax = INFINITE;

                CallablePayload payload2 = makeEmptyPayload(randomSeed, -wi);
                int materialIndex2 = -1;
                float2 texCoords2 = float2(0.0f);
                if (traceSurface(ray2, payload2, materialIndex2, texCoords2)) {
                    samplePos = payload2.hitPos;
                    sampleNormal = payload2.hitNormal;
                    // V7 / A8: an emissive hit is already owned by the NEE at x1 (M0 has no MIS),
                    // so it must not be baked into radiance a second time.
                    if (!(luminance(payload2.material.emissive) > 0.0f)) {
                        radiance = evalNEE(randomSeed, payload2.hitPos, payload2.hitNormal,
                                           payload2.outgoing, payload2.TBN, payload2.material, payload2.isExt);
                    }
                } else {
                    // Background / sky is never part of the analytic NEE, so it is sampled here.
                    // M1 leftover A: there is no surface point behind this radiance, so the sample
                    // is flagged.  It stays a valid sample for *this* pixel (p_hat and W are left
                    // untouched, so mode 0 and mode 1 still agree and the SPEC 3.4 identity holds),
                    // but the temporal pass refuses to reuse it: its (0, 0, 0) position must never
                    // reach p_hat_{<-prev} or the shift Jacobian.  M is still counted (SPEC 3.5).
                    radiance = RayMiss(wi);
                    sampleIsEnvironment = 1;
                }
            }

            // f(z) and p_hat(z) share this single BSDF evaluation (SPEC 2.2, V11, V12).
            // f carries <cos> and L_o; p_hat does not carry <cos>.
            pixelData.f = bsdf * cosAtReceiver * radiance;
            pHat = luminance(radiance * bsdf);
            if (!isfinite(pHat)) pHat = 0.0f;  // never let a non finite target reach weightSum / W

            // Canonical candidate.  Its input UCW is the analytic 1/p_omega (SPEC V20) and it is
            // the first candidate to enter the reservoir (V3).
            GIReservoir canonicalSample;
            canonicalSample.position = samplePos;
            canonicalSample.normal   = sampleNormal;
            canonicalSample.radiance = radiance;
            canonicalSample.weightSum = 0.0f;
            canonicalSample.W = 0.0f;
            canonicalSample.M = 0.0f;
            canonicalSample.age = 0;
            canonicalSample.RNGState = randomSeed;
            canonicalSample.pHat = 0.0f;
            canonicalSample.isEnvironment = sampleIsEnvironment;

            //----------------------------------------------------------------------------------------
            // Temporal reuse (M2): merge this frame's canonical candidate with the reprojected
            // reservoir of the previous frame.  Two candidates only, generalized Talbot MIS with a
            // confidence (SPEC 4.1/4.2):
            //   c_cur = 1, c_prev = min(M_prev, mCap)
            //   m_prev = c_prev * P_prev / (P_cur + c_prev * P_prev),   m_cur = 1 - m_prev
            // with
            //   P_cur  = p_hat(Y_cur), evaluated at *this* receiver             (pHat above)
            //   P_prev = p_hat_prev(x_prev) / J_t, the previous frame's target function mapped into
            //            this pixel's domain (the previous frame stored exactly p_hat_prev(x_prev)
            //            in reservoir.pHat when it finalized)
            // and the merged weights of SPEC 2.2
            //   w_prev = m_prev * p_hat_cur(Y_prev) * W_prev * J_t
            //   w_cur  = m_cur  * p_hat_cur(Y_cur)  * W_cur  * 1     (J_c = 1, identity shift)
            // J_t appears exactly twice (multiplied in w_prev, divided in P_prev) and nowhere else,
            // which is the SPEC section 5 rule; both of its cosines use the *sample* normal n2.
            //----------------------------------------------------------------------------------------
            float3 fPrev = float3(0.0f);           // integrand of Y_prev at *this* receiver (V12)
            GIReservoir previousSample = canonicalSample;      // overwritten when one is found
            bool hasPreviousSample = false;

            // The temporal window is closed for the first frame after a reset (there is no usable
            // history yet) and when <maxFrames> <= 1 (dynamic scene: the previous frame's reservoirs
            // are stale).  Mode 0 is the no-reservoir baseline and must stay a plain MC sample.
            const bool temporalEnabled = (pushConst.mode != 0) && (pushConst.frameIndex > 0) &&
                                         (pushConst.maxFrameCount > 1);
            if (temporalEnabled) {
                const float2 screenSizeF = float2(pushConst.screenSize);
                const float2 currentUV = (float2(threadIndex) + 0.5f) / screenSizeF;

                // createGBuffers.slang:61 writes velocity = screenPos_Current - screenPos_Last in
                // [0, 1] screen space, so the previous frame's uv is currentUV - velocity.
                const float2 velocity = velocityImage[int2(threadIndex)].xy;

                // 5 taps around the reprojected uv plus the zero motion fallback (the same pixel in
                // the previous frame), which is what keeps disocclusion edges usable.
                int2 previousPixels[6];
                int  previousPixelCount = 0;
                if (!any(isnan(velocity)) && !any(isinf(velocity))) {
                    const float2 previousUV = currentUV - velocity;
                    if (all(previousUV >= 0.0f) && all(previousUV < 1.0f)) {
                        const int2 screenSizeI = int2(pushConst.screenSize);
                        const int2 center = clamp(int2(previousUV * screenSizeF), int2(0, 0), screenSizeI - int2(1, 1));
                        previousPixels[previousPixelCount++] = center;
                        previousPixels[previousPixelCount++] = center + int2(1, 0);
                        previousPixels[previousPixelCount++] = center + int2(-1, 0);
                        previousPixels[previousPixelCount++] = center + int2(0, 1);
                        previousPixels[previousPixelCount++] = center + int2(0, -1);
                    }
                }
                previousPixels[previousPixelCount++] = int2(threadIndex);

                // "depth" for the validity test is the linear distance from the *current* camera to
                // the hit point, measured the same way for both pixels so the relative test means
                // something even when the camera moved a little.
                const float depthCur = distance(payload.hitPos, sceneInfo.cameraPosition);
                float3 previousHitPos = float3(0.0f);

                for (int i = 0; i < previousPixelCount; ++i) {
                    const int2 candidatePixel = previousPixels[i];
                    // These are the only legal early outs (SPEC 3.5): geometry / bounds only.
                    if (any(candidatePixel < int2(0, 0)) || any(candidatePixel >= int2(pushConst.screenSize)))
                        continue;

                    // M5a: H (previous frame's final reservoir) is read straight out of the ping pong
                    // pair; there is no end of frame copy into a separate _lastFrame buffer any more.
                    const PixelData_ReSTIR_GI2 candidate =
                        loadPixelData(uint(candidatePixel.y) * pushConst.screenSize.x + uint(candidatePixel.x));
                    if (candidate.materialIndex < 0)
                        continue;  // no surface in the previous frame (background / first frame)

                    const float depthPrev = distance(candidate.hitPos, sceneInfo.cameraPosition);
                    if (!IsValidNeighbor(payload.hitNormal, candidate.hitNormal, depthCur, depthPrev))
                        continue;

                    previousSample = candidate.reservoir;
                    previousHitPos = candidate.hitPos;
                    hasPreviousSample = true;
                    break;
                }

                // M1 leftover A / M2 review: an environment (sky) sample has no usable position, so it
                // must not enter p_hat_{<-prev} or the shift Jacobian (both would be evaluated at the
                // bogus origin).  SPEC 3.5 / V1 does *not* allow discarding the candidate though: an
                // invalid candidate is merged with w = 0 and still counts in M, exactly like the
                // occluded / degenerate-Jacobian cases.  So the candidate is kept and the two
                // quantities below simply stay 0 for it (=> m_prev = 0, w_prev = 0, M += M_prev).
                // The 5-tap loop keeps its `break` on the first G-buffer-valid tap: whether the stored
                // sample is an environment sample is sample *content*, and continuing the scan because
                // of it would select the neighbour by sample content (V18).
                const bool previousIsEnvironment = hasPreviousSample && previousSample.isEnvironment != 0;

                if (hasPreviousSample && !previousIsEnvironment) {
                    // <temporalJacobian value="1"/> (M4 default): the real shift Jacobian, computed
                    // from the *previous* frame's receiver geometry (receiverSource) and this
                    // pixel's (receiverTarget).  0 keeps J_t = 1, the ReSTIR GI 2021 temporal stage
                    // approximation of SPEC appendix A3.
                    if (pushConst.temporalJacobian != 0) {
                        jacobianTemporal = shiftJacobian(payload.hitPos, previousHitPos,
                                                         previousSample.position, previousSample.normal,
                                                         jacobianRejectReason);
                        // Diagnostic attribution only (it never changes a weight): FinalizeGIResampling()
                        // empties a reservoir by zeroing position *and* normal, so an empty previous
                        // sample reaches the cosine test with n2 = 0 and would be reported as "back
                        // side".  The real cause is "the previous reservoir is empty", which is what the
                        // J_t statistics have to attribute it to.
                        if (jacobianRejectReason == kJacobianRejectBackside
                            && (previousSample.W <= 0.0f || !(previousSample.pHat > 0.0f)))
                            jacobianRejectReason = kJacobianRejectEmptyPrev;
                    }

                    // p_hat_cur(Y_prev) and the matching integrand, both at the *current* receiver.
                    const float3 toSample = previousSample.position - payload.hitPos;
                    const float  distSqToSample = dot(toSample, toSample);
                    if (distSqToSample > 1e-8f && jacobianTemporal > 0.0f) {
                        const float3 wiPrev = toSample / sqrt(distSqToSample);
                        const float cosAtReceiverPrev = dot(wiPrev, payload.hitNormal);
                        if (cosAtReceiverPrev > 0.0f && visibleToSample(payload.hitPos, previousSample.position)) {
                            const float3 bsdfPrev = getBSDF(payload.material, wiPrev, payload.hitNormal,
                                                           payload.outgoing, payload.TBN, payload.isExt);
                            fPrev = bsdfPrev * cosAtReceiverPrev * previousSample.radiance;
                            pHatCurPrev = luminance(previousSample.radiance * bsdfPrev);
                            if (!isfinite(pHatCurPrev) || pHatCurPrev < 0.0f)
                                pHatCurPrev = 0.0f;
                        }
                    }

                    // Talbot MIS.  A candidate that cannot produce a valid sample here (occluded,
                    // back facing, degenerate Jacobian) gets m_prev = 0, so the canonical candidate
                    // keeps the full share instead of the pixel being darkened by a lost share
                    // (SPEC 3.5: "m_i = 0 when source i cannot produce y").
                    //
                    // M2 fix: every p_hat of one m_i must be evaluated on the *same* y (the shifted
                    // sample Y_prev), so the current-receiver term of the denominator is
                    // p_hat_cur(Y_prev) = pHatCurPrev, NOT the canonical sample's pHat.  Using the
                    // canonical's own pHat made m_prev depend on the random p_hat of a *different*
                    // sample, which grew into a systematic energy bias as c_prev = M_prev grew.
                    // With the same-point geometry of a static scene
                    //   pHatCurPrev == pPrevMapped  =>  m_prev = c / (1 + c),  c = min(M_prev, mCap),
                    // i.e. exactly the 1/M constant of paper Alg.3 (mCap/(1+mCap) and 1/(1+mCap) at the cap).
                    if (pHatCurPrev > 0.0f && jacobianTemporal > 0.0f) {
                        const float pPrevMapped = previousSample.pHat / jacobianTemporal;  // N / J_t
                        // M5b M_cap (2/2): c_prev = min(M_prev, mCap).  The only other reader of M_cap;
                        // with mCap == 20 this is the old `min(previousSample.M, 20.0f)` bit for bit.
                        const float confidencePrev = min(previousSample.M, float(pushConst.mCap));
                        const float denominator = pHatCurPrev + confidencePrev * pPrevMapped;
                        if (isfinite(pPrevMapped) && pPrevMapped > 0.0f && denominator > 0.0f)
                            misWeightPrev = clamp((confidencePrev * pPrevMapped) / denominator, 0.0f, 1.0f);
                    }
                }
            }

            GIReservoir reservoir = MakeGIReservoir(canonicalSample, 1.0f / pOmega, pHat, 1.0f - misWeightPrev);

            if (hasPreviousSample) {
                // Zero weight candidates are merged all the same: M += M_prev and weightSum += 0
                // (SPEC 3.5 / V1).  pHat of the candidate must be p_hat evaluated at *this* receiver,
                // because it becomes the denominator if the candidate is selected.
                GIReservoir previousCandidate = previousSample;
                previousCandidate.pHat = pHatCurPrev;
                const float weightPrev = misWeightPrev * pHatCurPrev * previousSample.W * jacobianTemporal;
                if (CombineGIReservoirs(reservoir, previousCandidate, weightPrev, randomSeed))
                    pixelData.f = fPrev;  // V12: f(z) has to belong to the selected sample
            }

            FinalizeGIResampling(reservoir);   // W = weightSum / p_hat(z), M capped at the exit
            reservoir.age += 1;                // M2: age = number of frames this sample has survived

            // SPEC 3.4: with M = 1, m_c = 1, J_c = 1 and W_c = 1/p_omega this yields W = 1/p_omega.
            pixelData.reservoir = reservoir;
        }
    }

    storePixelData(pixelIndex, pixelData);

    // Debug channel of SPEC appendix A2.  Off by default: one bool test on the main path.
    // pHat is read back from the reservoir on purpose: it is p_hat of the *stored* (possibly
    // temporally merged) sample, while the local pHat is only the canonical candidate's.  With
    // temporal reuse active M > 1, so the SPEC 3.4 identity W * p_source == 1 no longer applies
    // (use <maxFrames value="1"/> or mode 0 to reproduce the M0/M1 numbers).
    if (pushConst.debugDump != 0) {
        DebugPixel_ReSTIR_GI2 debugPixel;
        debugPixel.W = pixelData.reservoir.W;
        debugPixel.p_source = pOmega;
        debugPixel.M = pixelData.reservoir.M;
        debugPixel.pHat = pixelData.reservoir.pHat;
        // Temporal MIS self check (SPEC 4.2): m_prev must be c / (1 + c) on a static scene, and
        // m_prev + m_c must be exactly 1.  1 - m_prev is the same expression that was handed to
        // MakeGIReservoir(), so a mismatch would already be a code bug, not a rounding issue.
        debugPixel.misWeightPrev = misWeightPrev;
        debugPixel.misWeightCur = 1.0f - misWeightPrev;
        debugPixel.pHatCurPrev = pHatCurPrev;
        debugPixel.jacobianTemporal = jacobianTemporal;
        // M4 follow-up: cause of a rejected J_t (kJacobianReject*), read only by the J_t statistics
        // line on the CPU.  It does not appear in the text dump (the 17 columns are unchanged).
        debugPixel.jacobianRejectReason = float(jacobianRejectReason);
        // Final sum_i w_i of the temporal stage.  spatialMain overwrites it with the value that also
        // includes the spatial merge, so the dump always reports the reservoir shadeMain actually
        // shaded (and W * pHat == weightSum must hold for it, SPEC 1 / 3.1).
        debugPixel.weightSum = pixelData.reservoir.weightSum;
        // M3 spatial columns: the pass through default, overwritten by spatialMain when it merges.
        debugPixel.misWeightSpatial = 1.0f;
        debugPixel.spatialCandidates = 1.0f;
        debugPixel.spatialMisSum = 0.0f;
        // Initialised here, filled by shadeMain (the linear HDR color only exists after shading).
        debugPixel.linearColor = float3(0.0f);
        debugBuffer[pixelIndex] = debugPixel;
    }
}

//----------------------------------------------------------------------------------------------
// M3 spatial reuse (SPEC 4.1/4.2: defensive pairwise MIS with the candidate count C = 1 + k)
//----------------------------------------------------------------------------------------------

// The groupshared neighbour cache (engineering guide 10.1 item 2; the same construction as
// ReSTIR_GI.slang:18,24-26: a neighbour inside this 16x16 tile is read from shared memory, one
// outside of it from global memory).
//
// It stores a *projection* of PixelData that contains exactly the fields the merge needs, and every
// member is a 4-component type on purpose: PixelData_ReSTIR_GI2 carries the ScalarDataLayout used by
// the storage buffers, but a groupshared array has no such declaration, so a struct containing float3
// members would have an implementation defined (possibly 16 B padded) layout.  7 * 16 B = 112 B per
// pixel makes the tile 16 * 16 * 112 = 28 KiB, which is unambiguous and comfortably below the 48 KiB
// per-block limit of the target GPU (a full PixelData would have been 42-56 KiB depending on the
// layout rule).
struct SpatialNeighborTile {
    float4 hitPosDepth;     // xyz = x1,             w = |x1 - camera|
    float4 hitNormalMat;    // xyz = n1,             w = materialIndex (-1 is exact in a float)
    float4 samplePosPad;    // xyz = x2
    float4 sampleNormalPad; // xyz = n2
    float4 radianceAndW;    // xyz = L_o(x2, -wi),   w = W
    float4 mPHatEnvPad;     // x = M, y = pHat, z = isEnvironment
    uint4  rngStateAgePad;  // x = RNGState, y = age
};
groupshared SpatialNeighborTile spatialSharedTile[ReSTIR_GI2_GroupSize][ReSTIR_GI2_GroupSize];

// One gathered spatial candidate.  The defensive pairwise weight needs C = 1 + k, which is only
// known once every candidate has been collected, so the loop is split into a gather and a merge
// phase (exactly the two-pass shape of SPEC 4.2).
struct SpatialCandidate {
    GIReservoir reservoir;  // neighbour reservoir: W / M / pHat are all in the *neighbour's* domain
    float3      f;          // f(Y_j) at this receiver (V12: f has to belong to the selected sample)
    float       pHatCur;    // P_j^cur = p_hat_cur(Y_j), the candidate's target at THIS receiver
    float       pHatLeft;   // P_j^<-  = p_hat_j(x_j) / J_j, the candidate's own target mapped here
    float       jacobian;   // J_j, multiplied in w_j and divided in pHatLeft (the only two places)
    float       misWeight;  // m_j of the defensive pairwise MIS
};

// Two int8 offsets are packed per 32 bit word, see ReSTIR_GI2::createNeighborOffsets: bits 0..7 are
// dx of entry 2i, 8..15 dy of 2i, 16..23 dx of 2i+1, 24..31 dy of 2i+1.  The sign extension is done
// by hand because the pairs are stored as raw bytes.
int2 getNeighborOffset(uint index) {
    const uint word = neighborOffsetBuffer[index >> 1];
    const uint bits = ((index & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16);
    int dx = int(bits & 0xFFu);
    int dy = int((bits >> 8) & 0xFFu);
    if (dx >= 128) dx -= 256;
    if (dy >= 128) dy -= 256;
    return int2(dx, dy);
}

// Neighbour read that prefers the groupshared tile.  `groupMin` is this group's origin in pixels.
// The caller has already checked the screen bounds, so an in-tile pixel is always initialised (the
// tile fill skips pixels outside the screen exactly like the bounds check does).
SpatialNeighborTile getNeighborTile(int2 pixel, int2 groupMin, float3 cameraPosition) {
    if (all(pixel >= groupMin) && all(pixel < groupMin + int2(ReSTIR_GI2_GroupSize, ReSTIR_GI2_GroupSize)))
        return spatialSharedTile[uint(pixel.y - groupMin.y)][uint(pixel.x - groupMin.x)];

    // Outside this group: one global read, then project it into the same tile shape.
    // M5a: spatialMain reads W (this frame's temporal result), which is also its own inputBufferIndex.
    const PixelData_ReSTIR_GI2 source = loadPixelData(uint(pixel.y) * pushConst.screenSize.x + uint(pixel.x));
    SpatialNeighborTile tile;
    tile.hitPosDepth     = float4(source.hitPos, distance(source.hitPos, cameraPosition));
    tile.hitNormalMat    = float4(source.hitNormal, float(source.materialIndex));
    tile.samplePosPad    = float4(source.reservoir.position, 0.0f);
    tile.sampleNormalPad = float4(source.reservoir.normal, 0.0f);
    tile.radianceAndW    = float4(source.reservoir.radiance, source.reservoir.W);
    tile.mPHatEnvPad     = float4(source.reservoir.M, source.reservoir.pHat,
                                  float(source.reservoir.isEnvironment), 0.0f);
    tile.rngStateAgePad  = uint4(source.reservoir.RNGState, source.reservoir.age, 0u, 0u);
    return tile;
}

// Rebuild the parts of a GIReservoir the merge needs out of a tile entry.  weightSum is deliberately
// not carried: CombineGIReservoirs() never reads the *source* accumulator, only src.M / src.W /
// src.pHat and the sample fields it copies on a replacement.
GIReservoir tileToReservoir(SpatialNeighborTile tile) {
    GIReservoir reservoir;
    reservoir.position      = tile.samplePosPad.xyz;
    reservoir.normal        = tile.sampleNormalPad.xyz;
    reservoir.radiance      = tile.radianceAndW.xyz;
    reservoir.weightSum     = 0.0f;
    reservoir.W             = tile.radianceAndW.w;
    reservoir.M             = tile.mPHatEnvPad.x;
    reservoir.pHat          = tile.mPHatEnvPad.y;
    reservoir.isEnvironment = int(tile.mPHatEnvPad.z);
    reservoir.RNGState      = tile.rngStateAgePad.x;
    reservoir.age           = tile.rngStateAgePad.y;
    return reservoir;
}

[numthreads(ReSTIR_GI2_GroupSize, ReSTIR_GI2_GroupSize, 1)]
[shader("compute")]
void spatialMain(uint2 threadIndex : SV_DispatchThreadID, uint2 groupThreadIndex : SV_GroupThreadID) {
    const uint2 screenSize = pushConst.screenSize;
    const uint  pixelIndex = threadIndex.y * screenSize.x + threadIndex.x;

    // 1) Publish this group's neighbour data in groupshared memory.  The barrier is outside the bounds
    //    test on purpose: every thread of the group has to reach it.
    PixelData_ReSTIR_GI2 pixelData;
    if (all(threadIndex < screenSize)) {
        pixelData = loadPixelData(pixelIndex);
        const SceneInfo sceneInfoFill = pushConst.sceneInfoAddress[0];
        SpatialNeighborTile tile;
        tile.hitPosDepth     = float4(pixelData.hitPos, distance(pixelData.hitPos, sceneInfoFill.cameraPosition));
        tile.hitNormalMat    = float4(pixelData.hitNormal, float(pixelData.materialIndex));
        tile.samplePosPad    = float4(pixelData.reservoir.position, 0.0f);
        tile.sampleNormalPad = float4(pixelData.reservoir.normal, 0.0f);
        tile.radianceAndW    = float4(pixelData.reservoir.radiance, pixelData.reservoir.W);
        tile.mPHatEnvPad     = float4(pixelData.reservoir.M, pixelData.reservoir.pHat,
                                      float(pixelData.reservoir.isEnvironment), 0.0f);
        tile.rngStateAgePad  = uint4(pixelData.reservoir.RNGState, pixelData.reservoir.age, 0u, 0u);
        spatialSharedTile[groupThreadIndex.y][groupThreadIndex.x] = tile;
    }
    GroupMemoryBarrierWithGroupSync();

    if (any(threadIndex >= screenSize))
        return;

    // Pass through unchanged when there is nothing to merge:
    //  * mode 0 is the no-reservoir baseline f(z) / p_source (SPEC 3.4) and has to stay a plain
    //    canonical sample -- shadeMain would otherwise divide the f of a *reused* sample by p_omega,
    //    which is not the baseline any more; initialMain skips the temporal merge in mode 0 for the
    //    very same reason;
    //  * a pixel without a canonical candidate (background, or an emissive surface which the renderer
    //    deliberately shades with its own L_e only) has nothing to contribute.
    if (pushConst.mode == 0 || pixelData.materialIndex < 0 || !(pixelData.reservoir.M > 0.0f)) {
        storePixelData(pixelIndex, pixelData);
        return;
    }

    const SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    const float3 receiverCur = pixelData.hitPos;
    const float3 normalCur = pixelData.hitNormal;
    // Same "depth" definition as the temporal neighbour test: distance from the current camera, so the
    // relative test compares like with like (both receivers see the same camera this frame).
    const float depthCur = distance(receiverCur, sceneInfo.cameraPosition);

    // The textured material of *this* pixel.  traceSurface() baked the texture into its payload, but
    // the spatial pass is a separate entry point without a payload, so it is rebuilt here from the
    // stored UV with the same guard traceSurface() uses.
    BSDFMaterial materialCur = sceneInfo.materials[pixelData.materialIndex];
    if ((materialCur.materialMapIndex.x >= 0 || materialCur.materialMapIndex.y >= 0 ||
         materialCur.materialMapIndex.z >= 0) &&
        any(pixelData.texCoords != float2(0.0f, 0.0f)))
        getBSDFTextureData(materialCur, pixelData.texCoords);

    float3 tangent, bitangent;
    orthonormalBasis(normalCur, tangent, bitangent);
    const float3x3 TBNCur = float3x3(tangent, bitangent, normalCur);

    // Per pixel RNG, salted so the neighbour selection is independent of initialMain's stream, and a
    // *random start* into the offset table so that neither a pixel nor a frame always sees the same
    // batch of neighbours (task: "random start, not the same sequential batch").
    // M5b: same seed base as initialMain, so one seedBase selects one whole-frame random stream (the
    // 0x5bf03635 salt keeps this pass's stream independent of initialMain's).  With seedBase == 0 the
    // added term is 0u and the hash input is unchanged.
    uint randomSeed = xxhash32(uint3(threadIndex, uint(pushConst.frameIndex) + 0x5bf03635u + uint(pushConst.seedBase) * 0x9E3779B1u));

    const int neighborCount = clamp(pushConst.spatialNeighbors, 0, ReSTIR_GI2_MaxSpatialNeighbors);
    uint offsetStart = 0;
    if (neighborCount > 0)
        offsetStart = min(uint(rand(randomSeed) * float(ReSTIR_GI2_NeighborOffsetCount)),
                          uint(ReSTIR_GI2_NeighborOffsetCount - 1));

    const int2 groupMin = int2(threadIndex) - int2(groupThreadIndex);

    //------------------------------------------------------------------------------------------
    // Gather phase: only the G-buffer decides whether a neighbour enters the stream
    //------------------------------------------------------------------------------------------
    SpatialCandidate candidates[ReSTIR_GI2_MaxSpatialNeighbors];
    int mergedCount = 0;   // k

    for (int i = 0; i < neighborCount; ++i) {
        const uint offsetIndex = (offsetStart + uint(i)) % uint(ReSTIR_GI2_NeighborOffsetCount);
        const int2 neighborPixel = int2(threadIndex) + getNeighborOffset(offsetIndex);

        // These are the only legal early outs (SPEC 3.5): bounds and geometry, never sample content.
        if (any(neighborPixel < int2(0, 0)) || any(neighborPixel >= int2(screenSize)))
            continue;

        const SpatialNeighborTile neighbor = getNeighborTile(neighborPixel, groupMin, sceneInfo.cameraPosition);
        const int neighborMaterialIndex = int(neighbor.hitNormalMat.w);
        if (neighborMaterialIndex < 0)
            continue;   // no surface behind that pixel (G-buffer only, V18)

        const float3 neighborHitPos = neighbor.hitPosDepth.xyz;
        const float  depthNeighbor = neighbor.hitPosDepth.w;
        if (!IsValidNeighbor(normalCur, neighbor.hitNormalMat.xyz, depthCur, depthNeighbor))
            continue;   // normal > 0.5 dot, relative depth < 0.1 (SPEC 3.5 / guide 9.2)

        SpatialCandidate candidate;
        candidate.reservoir  = tileToReservoir(neighbor);
        candidate.f          = float3(0.0f);
        candidate.pHatCur    = 0.0f;
        candidate.pHatLeft   = 0.0f;
        candidate.jacobian   = 0.0f;
        candidate.misWeight  = 0.0f;

        // An environment sample (no surface at x2) is a legal candidate that simply never produces a
        // non zero weight: both p_hat terms stay 0, so m_j = 0 and w_j = 0, and it is still merged
        // (M += M_j, SPEC 3.5).  It is NOT skipped.  Note that this decision is about the *validity*
        // of the sample the neighbour stores, not about how good it looks: the G-buffer prefilter
        // above already selected the neighbour, so V18 is not violated.
        if (candidate.reservoir.isEnvironment == 0) {
            // SPEC 5.2: source = the neighbour's receiver, target = this receiver.  Identity
            // (same world point) returns exactly 1, so a duplicated self candidate is exact.
            // The reject reason only feeds the temporal debug readback, so it is ignored here.
            uint jacobianRejectReason = kJacobianRejectNone;
            const float jacobian = shiftJacobian(receiverCur, neighborHitPos,
                                                 candidate.reservoir.position, candidate.reservoir.normal,
                                                 jacobianRejectReason);
            if (jacobian > 0.0f) {
                const float3 toSample = candidate.reservoir.position - receiverCur;
                const float  distSq = dot(toSample, toSample);
                if (distSq > 1e-8f) {
                    const float3 wi = toSample / sqrt(distSq);
                    const float  cosAtReceiver = dot(wi, normalCur);
                    if (cosAtReceiver > 0.0f) {
                        // SPEC V19 / A4: the shadow ray runs from *this* x_v to the sample point x2.
                        // <spatialVisibility value="0"/> omits it, and that is BIASED (darker or
                        // brighter depending on the surface, always too bright in shadow): with the
                        // ray omitted an occluded connection keeps a positive f and p_hat, i.e. it
                        // still contributes weight.  p_hat is allowed to omit V, f is not -- here f
                        // and p_hat share the single BSDF evaluation below, behind the same
                        // visibleToSample() gate, so omitting the ray drops V from f as well.
                        const bool visible = (pushConst.spatialVisibility == 0) ||
                                             visibleToSample(receiverCur, candidate.reservoir.position);
                        if (visible) {
                            // f(Y_j) and p_hat_cur(Y_j) share this single BSDF evaluation
                            // (SPEC 2.2 / V11 / V12), exactly like the canonical candidate's.
                            const float3 bsdf = getBSDF(materialCur, wi, normalCur, pixelData.outgoing,
                                                        TBNCur, true /* isExt: always true here */);
                            candidate.pHatCur = luminance(candidate.reservoir.radiance * bsdf);
                            candidate.f = bsdf * cosAtReceiver * candidate.reservoir.radiance;
                            candidate.pHatLeft = candidate.reservoir.pHat / jacobian;   // p_hat_{<-j}
                            candidate.jacobian = jacobian;
                            if (!isfinite(candidate.pHatCur) || candidate.pHatCur < 0.0f)
                                candidate.pHatCur = 0.0f;
                            if (!isfinite(candidate.pHatLeft) || candidate.pHatLeft < 0.0f)
                                candidate.pHatLeft = 0.0f;
                        }
                    }
                }
            }
        }

        // Even an occluded / degenerate / environment candidate enters the stream with w_j = 0 and is
        // counted in M (SPEC 3.5 / V1).  This is why it is appended unconditionally: whether the
        // candidate could produce a non zero weight is *not* allowed to change the neighbour set.
        candidates[mergedCount] = candidate;
        ++mergedCount;
    }

    //------------------------------------------------------------------------------------------
    // MIS + merge phase (SPEC 4.2, |R| = 1)
    //------------------------------------------------------------------------------------------
    // C is the number of candidates in this pass, C = 1 + k.  It is a *count*, never a confidence
    // (SPEC 4.3(2), B2 ruling): feeding a confidence sum into C breaks sum_i m_i = 1 by construction.
    const float C = float(1 + mergedCount);

    float misSum = 0.0f;
    for (int i = 0; i < mergedCount; ++i) {
        // m_j = (C-1)/C * P_j^<- / (P_j^cur + (C-1) * P_j^<-)
        // A candidate that cannot produce y has P_j^cur = P_j^<- = 0, so m_j = 0 and its share falls
        // back to the canonical candidate (SPEC 3.5: "m_i = 0 when source i cannot produce y").
        const float denominator = candidates[i].pHatCur + (C - 1.0f) * candidates[i].pHatLeft;
        candidates[i].misWeight = (denominator > 0.0f)
                                      ? ((C - 1.0f) / C) * candidates[i].pHatLeft / denominator
                                      : 0.0f;
        misSum += candidates[i].misWeight;
    }
    // m_c = 1 - sum m_j: mathematically equal to the sum form of SPEC 4.2 but it satisfies the
    // partition of unity to floating point accuracy for free (SPEC 4.2 "code shape").
    const float misWeightCur = clamp(1.0f - misSum, 0.0f, 1.0f);

    //------------------------------------------------------------------------------------------
    // Streaming merge: the canonical candidate goes in FIRST (SPEC V3 / old ReSTIRGI D3), the k
    // neighbours follow.  weightSum, W and M are written only through Make/Combine/Finalize.
    //------------------------------------------------------------------------------------------
    GIReservoir reservoir = pixelData.reservoir;
    // w_c = m_c * p_hat(Y_c) * W_c * J_c with J_c = 1 (identity shift).  W_c here is the *temporal*
    // result, and FinalizeGIResampling() made it exactly W_c = weightSum_t / p_hat(Y_c), so
    // p_hat(Y_c) * W_c is weightSum_t.  Writing the reduced form keeps the k = 0 case (no spatial
    // neighbour at all) bit-exactly identical to the temporal result instead of picking up a
    // p_hat * (weightSum / p_hat) rounding wobble.
    // M is *not* reset: the canonical candidate represents the M_t samples the temporal stage
    // accumulated, and the temporal merge of the next frame must keep seeing that confidence.  M and
    // weightSum therefore accumulate over the very same candidate set {canonical, each merged
    // neighbour} (SPEC 3.2 / V2).
    reservoir.weightSum = misWeightCur * pixelData.reservoir.weightSum;
    float3 integrandSelected = pixelData.f;   // f(Y_c) until a neighbour replaces it

    for (int i = 0; i < mergedCount; ++i) {
        // w_j = m_j * P_j^cur * W_j * J_j.  J_j is multiplied here and divided in pHatLeft above:
        // those are the only two appearances of J in the whole pass (SPEC 5 / A1).
        const float weight = candidates[i].misWeight * candidates[i].pHatCur *
                             candidates[i].reservoir.W * candidates[i].jacobian;
        GIReservoir candidate = candidates[i].reservoir;
        // The candidate's p_hat must be the one at *this* receiver, because it becomes the denominator
        // of FinalizeGIResampling() if the candidate is selected (SPEC 3.3).
        candidate.pHat = candidates[i].pHatCur;
        if (CombineGIReservoirs(reservoir, candidate, weight, randomSeed))
            integrandSelected = candidates[i].f;   // V12: f(z) has to belong to the selected sample
    }

    FinalizeGIResampling(reservoir);   // W = weightSum / p_hat(z), M clamped at the exit

    pixelData.reservoir = reservoir;
    pixelData.f = integrandSelected;

    // Debug channel: refresh the reservoir columns so the dump reports the *final* reservoir (M3 checks
    // W * pHat == weightSum on it) and record the spatial MIS state.
    if (pushConst.debugDump != 0) {
        DebugPixel_ReSTIR_GI2 debugPixel = debugBuffer[pixelIndex];
        debugPixel.W = reservoir.W;
        debugPixel.M = reservoir.M;
        debugPixel.pHat = reservoir.pHat;
        debugPixel.weightSum = reservoir.weightSum;
        debugPixel.misWeightSpatial = misWeightCur;
        debugPixel.spatialCandidates = C;
        debugPixel.spatialMisSum = misSum;
        debugBuffer[pixelIndex] = debugPixel;
    }

    storePixelData(pixelIndex, pixelData);
}

[numthreads(ReSTIR_GI2_GroupSize, ReSTIR_GI2_GroupSize, 1)]
[shader("compute")]
void shadeMain(uint2 threadIndex : SV_DispatchThreadID) {
    if (any(threadIndex >= pushConst.screenSize)) return;
    uint pixelIndex = threadIndex.y * pushConst.screenSize.x + threadIndex.x;

    // M5a: shade the reservoir that survived the spatial pass, i.e. H = outputBufferIndex of the
    // spatial pass = inputBufferIndex of this pass.  It is also the buffer the next frame's
    // initialMain reads as history, which is why the end of frame copy could be deleted.
    PixelData_ReSTIR_GI2 pixelData = loadPixelData(pixelIndex);

    // Direct light (including L_e seen directly) is always added outside the reservoir.
    float3 result = pixelData.emissive + pixelData.directLight;

    // M5b directOnly: with the switch on the whole GI term is skipped (both the mode 0 f/p_source and
    // the mode 1 f*W form), so the image is emissive + direct(NEE at x1) only.  With directOnly == 0
    // the extra operand is constant true and the branch is exactly the old one.
    if (pushConst.directOnly == 0 && pixelData.materialIndex >= 0 && pixelData.reservoir.M > 0.0f) {
        if (pushConst.mode == 0) {
            // No reservoir: the plain canonical estimator f(z) / p_omega.
            result += pixelData.f / pixelData.sourcePdf;
        } else {
            // Through the reservoir: f(z) * W, with W = weightSum / p_hat(z) (SPEC 3.3).
            result += pixelData.f * pixelData.reservoir.W;
        }
    }

    // SPEC 3.6: linear HDR debug channel.  This is the *pre tonemap* radiance of this frame
    // (emissive + direct + f(z) * W, or f(z)/p_source in mode 0), which is what an unbiased energy
    // comparison needs: an 8-bit tonemapped image goes through a concave mapping and already reads
    // -18% at 1 spp.  Written before the accumulate block below so the value is the single frame
    // estimate; the read-modify-write keeps the reservoir columns that initialMain wrote.
    if (pushConst.debugDump != 0) {
        DebugPixel_ReSTIR_GI2 debugPixel = debugBuffer[pixelIndex];
        debugPixel.linearColor = any(isnan(result)) || any(isinf(result)) ? float3(0.0f) : result;
        debugBuffer[pixelIndex] = debugPixel;
    }

    // M1 image space frame accumulation: sum the per frame estimates and divide by the number of
    // frames.  This is a temporary M1 device so that the estimator can be checked for convergence
    // and for energy against a 512 frame PathTracing reference.
    // M2 default is <accumulate value="0"/>: once the reservoir itself is reused across frames, an
    // additional sliding average counts the same history twice (SPEC V8, old ReSTIRGI D6).  The
    // switch is kept so the M1 checks stay reproducible, but it must never be enabled together with
    // temporal reuse.
    if (pushConst.accumulate != 0) {
        // One bad frame must not poison the whole accumulated image (SPEC V13: no NaN spread).
        if (any(isnan(result)) || any(isinf(result)))
            result = float3(0.0f);

        const uint sampleCount = pixelData.sampleCount + 1u;
        pixelData.accum += result;
        pixelData.sampleCount = sampleCount;
        // M5a: only H (this pass's inputBufferIndex) carries the sum.  initialMain reads exactly that
        // buffer back next frame; W is rewritten by initialMain before anything could read it, so the
        // old "write both buffers" was a leftover of the three buffer layout.
        storePixelData(pixelIndex, pixelData);

        result = pixelData.accum / float(sampleCount);
    }

    outImage[int2(threadIndex)] = float4(result, 1.0f);
}

