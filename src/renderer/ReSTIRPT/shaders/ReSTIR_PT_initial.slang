#ifndef RESTIR_PT_INITIAL_SLANG
#define RESTIR_PT_INITIAL_SLANG

// M0/M1-B initial pass: one canonical path sample per pixel.
//   primary ray -> x1 -> one BSDF-sampled direction omega -> x2.
// Pure BSDF sampling, no NEE, no environment / sky term:
//   * x2 on an emissive body: f = bsdf * cos(x1) * emissive(x2), pHat = luminance(f),
//     p_source = p_bsdf(omega) in solid angle -- NEVER multiplied by cos/r^2, and omega is stored so
//     the temporal pass can re-trace the very same direction next frame.
//   * primary ray hits an emissive body: f = emissive (camera segment, p_source = 1).
//   * anything else (ordinary x2, or a miss): f = 0, but omega / p_source are still stored.
// M1-B: the reservoir is ping-ponged (set 1 binding 1 = this frame's buffer, binding 2 = last frame's
// final reservoir).  initial reads the previous buffer only for the pixel-level hitCount counter.
#include "feature/PathTracing/shaders/pathTracingCommon.slang"
#include "renderer/ReSTIRPT/shaders/ReSTIR_PT_common.slang"

// set 1: binding 0 is the TLAS declared by pathTracingCommon (hardcoded there).
[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoir_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirCur;
[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoirPrev_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirPrev;
// S0a (1): fixed-quota fail counters (cumulative, dumped by the host at the save frame).
[[vk::binding(ReSTIR_PTSet1BindingPoints::eDebug_ReSTIR_PT, 1)]] RWStructuredBuffer<PTDebugPixel, ScalarDataLayout> debugBuffer;

[numthreads(ReSTIR_PT_GroupSize, ReSTIR_PT_GroupSize, 1)]
[shader("compute")]
void initialMain(uint2 threadIndex : SV_DispatchThreadID) {
    if (threadIndex.x >= uint(pushConst.screenWidth) || threadIndex.y >= uint(pushConst.screenHeight))
        return;

    const uint index = threadIndex.y * uint(pushConst.screenWidth) + threadIndex.x;
    const SceneInfo* sceneInfo = pushConst.sceneInfoAddress;
    // S0a (1): the fail counters are cumulative over the run but the debug buffer is not cleared on
    // creation, so frame 0 initialises them.  They stay 0 unless the fixed-quota closure breaks.
    if (pushConst.frameIndex == 0) {
        debugBuffer[index].rngOverflow   = 0u;
        debugBuffer[index].quotaOverflow = 0u;
    }

    // hitCount is a pixel-level cross-frame counter (dump only, never imaged); the temporal merge must
    // not carry a candidate's value.  The device buffers are not cleared on creation, so frameIndex 0
    // is the frame that initialises the ping-pong pair.
    PTReservoir outRes;
    outRes.radiance = float3(0.0f);
    outRes.pHat = 0.0f;
    outRes.weightSum = 0.0f;
    outRes.M = 1.0f;
    outRes.hitCount = pushConst.frameIndex > 0 ? reservoirPrev[index].hitCount : 0u;
    outRes.rngState = 0u;
    outRes.pSource = 0.0f;
    outRes.matIdx = -1;
    outRes.hitPos = float3(0.0f);
    outRes.pad = 0.0f;
    outRes.omega = float3(0.0f);
    outRes.pad2 = 0.0f;
    outRes.rcOutDir = float3(0.0f);
    outRes.rcP2 = 0.0f;
    outRes.rcFlags = 0u;
    outRes.pad3 = 0.0f;
    outRes.rcPos = float3(0.0f);
    outRes.rcNormal = float3(0.0f);
    outRes.rcSuffixRad = float3(0.0f);
    outRes.rcMatIdx = -1;

    // Same seed / jitter rule as the base path tracer raygen.  M1-B static control: when temporal
    // reuse is on, the jitter is pinned to the pixel centre so x1 stays fixed across frames (the
    // premise of the static self-pixel identity); temporalReuse == 0 keeps the M0 rule bit for bit.
    uint seed = xxhash32(uint3(uint2(threadIndex.xy), uint(pushConst.frameIndex)));
    float r1 = rand(seed);
    float r2 = rand(seed);
    float2 subpixelJitter = (pushConst.frameIndex == 0 || pushConst.temporalReuse != 0) ? float2(0.5f, 0.5f)
                                                                                      : float2(r1, r2);
    outRes.rngState = seed;

    const float2 launchSize = float2(pushConst.screenWidth, pushConst.screenHeight);
    const float2 pixelCenter = float2(threadIndex) + subpixelJitter;
    const float2 clipCoords = pixelCenter / launchSize * 2.0 - 1.0;
    float4 viewCoords = mul(float4(clipCoords, 1.0, 1.0), sceneInfo[0].projInvMatrix);
    viewCoords /= viewCoords.w;

    RayDesc primaryRay;
    primaryRay.Origin = sceneInfo[0].cameraPosition;
    primaryRay.Direction = normalize(mul(float4(normalize(viewCoords.xyz), 0.0), sceneInfo[0].viewInvMatrix).xyz);
    primaryRay.TMin = 0.001f;
    primaryRay.TMax = INFINITE;

    CallablePayload surface;
    surface.randomSeed = seed;
    surface.outgoing = -primaryRay.Direction;
    surface.isExt = true;
    int x1MatIdx = -1;
    if (!traceSurfacePT(primaryRay, surface, x1MatIdx)) {
        reservoirCur[index] = outRes;  // camera ray missed: M0 has no environment term
        return;
    }

    outRes.matIdx = x1MatIdx;
    outRes.hitPos = surface.hitPos;
    outRes.rngState = surface.randomSeed;

    // Camera sees an emitter: camera segment pdf = 1, so f = emissive and weightSum = pHat keeps
    // mode0 == mode1 exactly.  There is no BSDF-sampled direction for this pixel: the contract
    // (M1_CONTRACT.md §1.1) requires the sentinel omega = (0,0,0) with pSource = 1, so the temporal
    // candidate-validity guard (|omega| ~ 1) rejects this pixel as a candidate in the next frame.
    if (any(surface.material.emissive > float3(0.0f))) {
        outRes.radiance = surface.material.emissive;
        outRes.pHat = luminancePT(outRes.radiance);
        outRes.pSource = 1.0f;
        outRes.weightSum = outRes.pHat;
        outRes.omega = float3(0.0f);  // sentinel: camera-direct emitter has no reusable direction
        reservoirCur[index] = outRes;
        return;
    }

    // x1: sample one BSDF direction (cosine hemisphere / GGX / mirror, per material type).
    sampleLobe_PT(surface);
	const uint hop1Used = sampleBSDF_PT(surface);
    if (hop1Used == 0xFFFFFFFFu)
        debugBuffer[index].rngOverflow += 1u;
    else if (hop1Used > ReSTIR_PT_SampleQuota)
        debugBuffer[index].quotaOverflow += 1u;
    outRes.rngState = surface.randomSeed;
    const float3 sampledDir = normalize(surface.incidence);
    if (!(surface.pdf > 0.0f) || any(isnan(sampledDir)) || any(isinf(sampledDir))) {
        reservoirCur[index] = outRes;
        return;
    }
    // M1-B: omega and p_source always describe the same sampled direction.
    outRes.pSource = surface.pdf;
    outRes.omega = sampledDir;

    RayDesc bsdfRay;
    bsdfRay.Origin = surface.hitPos + 0.001f * sampledDir;
    bsdfRay.Direction = sampledDir;
    bsdfRay.TMin = 0.001f;
    bsdfRay.TMax = INFINITE;

    CallablePayload hit2;
    hit2.randomSeed = surface.randomSeed;
    hit2.outgoing = -sampledDir;
    hit2.isExt = true;
    int x2MatIdx = -1;
    if (!traceSurfacePT(bsdfRay, hit2, x2MatIdx)) {
        reservoirCur[index] = outRes;  // miss: M0 has no sky / environment term
        return;
    }
    if (any(hit2.material.emissive > float3(0.0f))) {
        const float cosX1 = abs(dot(surface.hitNormal, sampledDir));
        outRes.radiance = surface.bsdf * cosX1 * hit2.material.emissive;
        outRes.pHat = luminancePT(outRes.radiance);
        outRes.weightSum = outRes.pHat > 0.0f ? outRes.pHat / surface.pdf : 0.0f;
        outRes.rcFlags = 2u << ReSTIR_PT_RcPathLenShift;  // pathLen = 2 (direct)
        outRes.hitCount += 1u;  // counted only when the canonical BSDF ray hits an emissive body
    }
    else if (pushConst.depth3 != 0) {
        // depth3 route A, second segment (DEPTH3_CONTRACT §0.3): x2 is an ordinary surface, so sample
        // the BSDF once more at x2 and require x3 to be emissive.  Pure BSDF, NO NEE, NO MIS (§0.2).
        // radiance = f1 * f2 (f2 = bsdf2 * cos2 * Le(x3)), p_source = p1 * p2 (product of the two
        // solid-angle densities), omega2 / p2 travel in the reservoir for the temporal pass to reuse.
        CallablePayload hit3 = hit2;
        hit3.randomSeed = outRes.rngState;
        hit3.outgoing = -sampledDir;
        hit3.isExt = true;
        sampleLobe_PT(hit3);
	const uint hop2Used = sampleBSDF_PT(hit3);  // NOTE: samples at x2; does NOT touch hit2 (kept for bsdf2 below)
        if (hop2Used == 0xFFFFFFFFu)
            debugBuffer[index].rngOverflow += 1u;
        else if (hop2Used > ReSTIR_PT_SampleQuota)
            debugBuffer[index].quotaOverflow += 1u;
        const float3 dir2 = normalize(hit3.incidence);
        if (hit3.pdf > 0.0f && !any(isnan(dir2)) && !any(isinf(dir2))) {
            RayDesc suffixRay;
            suffixRay.Origin = hit2.hitPos + 1e-3f * dir2;
            suffixRay.Direction = dir2;
            suffixRay.TMin = 0.001f;
            suffixRay.TMax = INFINITE;

            CallablePayload hit4;
            hit4.randomSeed = hit3.randomSeed;
            hit4.outgoing = -dir2;
            hit4.isExt = true;
            int x3MatIdx = -1;
            if (traceSurfacePT(suffixRay, hit4, x3MatIdx)
                && any(hit4.material.emissive * pushConst.rcLeScale > float3(0.0f))) {
                const float cosX1 = abs(dot(surface.hitNormal, sampledDir));
                const float cosX2 = abs(dot(hit2.hitNormal, dir2));
                // f1 is surface.bsdf (the BSDF at x1 for sampledDir); f2 needs its own evaluation at x2.
                const float3 bsdf2 = getBSDF(hit2.material, dir2, hit2.hitNormal, -sampledDir, hit2.TBN, true);
                outRes.radiance = surface.bsdf * cosX1 * bsdf2 * cosX2
                                  * (hit4.material.emissive * pushConst.rcLeScale);
                outRes.pHat = luminancePT(outRes.radiance);
                outRes.pSource = surface.pdf * hit3.pdf;
                outRes.weightSum = outRes.pHat > 0.0f ? outRes.pHat / outRes.pSource : 0.0f;
                outRes.rcOutDir = dir2;
                outRes.rcP2 = hit3.pdf;
                outRes.rcFlags = ReSTIR_PT_RcHasSecond | (3u << ReSTIR_PT_RcPathLenShift);
                // route B needs the vertex itself: x2 position/normal/material for the reconnection, and
                // the suffix radiance (x3 is never stored).  x1_base is not stored -- the temporal pass
                // reads it from the previous reservoir's hitPos.
                outRes.rcPos = hit2.hitPos;
                outRes.rcNormal = hit2.hitNormal;
                outRes.rcSuffixRad = hit4.material.emissive * pushConst.rcLeScale;
                outRes.rcMatIdx = x2MatIdx;
                outRes.hitCount += 1u;  // the second-segment ray hit an emissive body
            }
        }
    }
    reservoirCur[index] = outRes;
}

#endif
