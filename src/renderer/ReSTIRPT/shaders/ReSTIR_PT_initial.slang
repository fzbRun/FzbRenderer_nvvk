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
        debugBuffer[index].replayMaxErrBits = 0u;
        debugBuffer[index].replayMismatch   = 0u;
        debugBuffer[index].replayR1Mismatch = 0u;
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
    outRes.omega = float3(0.0f);
    // S1a replay schema: only the "segment 3 hit the light" branch below writes the rc* block.
    outRes.pathFlags = 0u;
    outRes.initRandomSeed = 0u;
    outRes.rcSeed = 0u;
    outRes.rcInstanceID = 0xFFFFFFFFu;
    outRes.rcPrimIndex = 0xFFFFFFFFu;
    outRes.rcBary = float2(0.0f);
    outRes.rcWi = float3(0.0f);
    outRes.rcRadiance = float3(0.0f);
    outRes.rcCached = float3(0.0f);

    // Same seed / jitter rule as the base path tracer raygen.  M1-B static control: when temporal
    // reuse is on, the jitter is pinned to the pixel centre so x1 stays fixed across frames (the
    // premise of the static self-pixel identity); temporalReuse == 0 keeps the M0 rule bit for bit.
    uint seed = xxhash32(uint3(uint2(threadIndex.xy), uint(pushConst.frameIndex)));
    float r1 = rand(seed);
    float r2 = rand(seed);
    float2 subpixelJitter = (pushConst.frameIndex == 0 || pushConst.temporalReuse != 0) ? float2(0.5f, 0.5f)
                                                                                      : float2(r1, r2);
    outRes.rngState = seed;
    outRes.initRandomSeed = seed;  // S1a: the path root the replay restarts from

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

    // S0b: pure-BSDF path loop.  maxPathLength counts SEGMENTS (camera -> x1 is segment 1), so there
    // are maxPathLength - 1 BSDF hops, each consuming exactly 1 (lobe) + 3 (BSDF) draws.  A path ends
    // when a segment hits an emissive body (a light vertex terminates the pure-BSDF path), when a
    // segment misses, or when maxPathLength is reached.  radiance = beta * Le, pSource = pdfProd.
    // The multiplication order is kept identical to the pre-S0b depth2/depth3 code so the analytic
    // S0a baseline stays bit-equal, and so does every path whose BSDF samples are all valid.
    const int maxHops = max(pushConst.maxPathLength - 1, 1);
    float3 beta = float3(1.0f);
    float pdfProd = 1.0f;
    uint rng = outRes.rngState;
    CallablePayload cur = surface;  // vertex the current hop starts from (x1 on the first iteration)
    // BSDF_SAMPLE early-outs (invalid GGX micro-normal / back-facing half vector) leave bsdf/pdf/
    // incidence untouched; without an explicit value the stale read is undefined (the pre-S0b code
    // happened to trace it).  Zero them so an invalid sample reads as NaN direction and ends the path.
    cur.bsdf = float3(0.0f);
    cur.pdf = 0.0f;
    cur.incidence = float3(0.0f);
    uint curInst = 0xFFFFFFFFu;
    uint curPrim = 0xFFFFFFFFu;
    float2 curBary = float2(0.0f);
    float3 incoming = primaryRay.Direction;

    // S1b-1 self-check: the base vertex sequence, captured only when the test-only switch is on.
    PTReplayVertex basePath[ReSTIR_PT_MaxPathLength];
    for (int i = 0; i < ReSTIR_PT_MaxPathLength; ++i) {
        basePath[i].pos = float3(0.0f);
        basePath[i].normal = float3(0.0f);
        basePath[i].valid = 0u;
    }
    basePath[0].pos = surface.hitPos;
    basePath[0].normal = surface.hitNormal;
    basePath[0].valid = 1u;
    int baseCount = 0;

    for (int hop = 1; hop <= maxHops; ++hop) {
        CallablePayload sample = cur;
        sample.randomSeed = rng;
        sample.outgoing = -incoming;
        sample.isExt = true;
        sampleLobe_PT(sample);
        const uint used = sampleBSDF_PT(sample);
        if (used == 0xFFFFFFFFu)
            debugBuffer[index].rngOverflow += 1u;
        else if (used > ReSTIR_PT_SampleQuota)
            debugBuffer[index].quotaOverflow += 1u;
        rng = sample.randomSeed;
        if (hop == 1)
            outRes.rngState = rng;  // baseline stores the post-hop-1 state even when the sample is invalid
        const float3 dir = normalize(sample.incidence);
        if (!(sample.pdf > 0.0f) || any(isnan(dir)) || any(isinf(dir)))
            break;  // hop 1 keeps pSource = omega = 0; later hops keep the committed p1 / omega1
        if (hop == 1) {
            // The receiver's reusable direction is always the first BSDF direction (temporal contract).
            outRes.pSource = sample.pdf;
            outRes.omega = dir;
        }
        pdfProd *= sample.pdf;
        // f at this vertex: hop 1 uses BSDF_SAMPLE's bsdf; later hops re-evaluate with getBSDF (the
        // exact depth3 evaluation), which keeps the L=3 baseline bit-identical.
        const float3 f = (hop == 1) ? sample.bsdf
                                    : getBSDF(cur.material, dir, cur.hitNormal, -incoming, cur.TBN, true);
        beta = beta * f * abs(dot(cur.hitNormal, dir));

        RayDesc ray;
        ray.Origin = cur.hitPos + 0.001f * dir;
        ray.Direction = dir;
        ray.TMin = 0.001f;
        ray.TMax = INFINITE;

        CallablePayload next;
        next.randomSeed = rng;
        next.outgoing = -dir;
        next.isExt = true;
        next.bsdf = float3(0.0f);
        next.pdf = 0.0f;
        next.incidence = float3(0.0f);
        int nextMatIdx = -1;
        uint nextInst = 0xFFFFFFFFu;
        uint nextPrim = 0xFFFFFFFFu;
        float2 nextBary = float2(0.0f);
        if (!traceSurfacePTVertex(ray, next, nextMatIdx, nextInst, nextPrim, nextBary))
            break;  // miss: no environment / sky term
        if (pushConst.replayCheck != 0 && hop < ReSTIR_PT_MaxPathLength) {
            basePath[hop].pos = next.hitPos;
            basePath[hop].normal = next.hitNormal;
            basePath[hop].valid = 1u;
            baseCount = hop;
        }
        // rcLeScale is the depth3 negative control and only ever applied to Le(x3), so keep it there.
        const float  leScale = (hop == 2) ? pushConst.rcLeScale : 1.0f;
        const float3 le = next.material.emissive * leScale;
        if (any(le > float3(0.0f))) {
            outRes.radiance = beta * le;
            outRes.pHat = luminancePT(outRes.radiance);
            outRes.pSource = pdfProd;
            outRes.weightSum = outRes.pHat > 0.0f ? outRes.pHat / outRes.pSource : 0.0f;
            outRes.hitCount += 1u;
            // rc* only describes "exactly one indirect vertex": segment 3 hit the light with x2 an
            // ordinary surface.  Every other terminal shape (direct hit, deeper hit, miss, length
            // limit) leaves pathFlags = 0 and rc* unwritten, so temporal can never read a second
            // segment that does not exist.
            if (hop == 2) {
                // The only shape that writes the rc* block: exactly one indirect vertex (segment 3 hit
                // the light with x2 an ordinary surface).  rcSeed is the RNG state at x2, i.e. the root
                // the suffix replay will restart from; rcWi is the sampled suffix direction.
                outRes.pathFlags = ReSTIR_PT_RcHasSecond | (0u << ReSTIR_PT_RcTechShift)
                                   | (3u << ReSTIR_PT_RcPathLenShift) | (2u << ReSTIR_PT_RcIdShift);
                outRes.rcInstanceID = curInst;
                outRes.rcPrimIndex = curPrim;
                outRes.rcBary = curBary;
                outRes.rcWi = dir;
                outRes.rcRadiance = le;
                outRes.rcSeed = outRes.rngState;
            }
            break;
        }
        cur = next;
        curInst = nextInst;
        curPrim = nextPrim;
        curBary = nextBary;
        incoming = dir;
    }

    // S1b-1 self-check (test-only): replay from the base path's OWN receiver x1 with its own root seed.
    // R2 = the replayed vertex sequence must equal the base one; R1 = two identical replays must be
    // bitwise identical.  Both are reported through the debug channel and summed by the host.
    if (pushConst.replayCheck != 0) {
        const PTReplayPath r1 = replayPath_PT(surface, outRes.initRandomSeed, pushConst.maxPathLength);
        const PTReplayPath r2 = replayPath_PT(surface, outRes.initRandomSeed, pushConst.maxPathLength);
        float maxErr = 0.0f;
        uint  mismatch = 0u;
        uint  r1Mismatch = 0u;
        for (int i = 0; i < ReSTIR_PT_MaxPathLength; ++i) {
            // R1: bitwise equality of the two replays.
            if (r1.v[i].valid != r2.v[i].valid || any(asuint(r1.v[i].pos) != asuint(r2.v[i].pos))
                || any(asuint(r1.v[i].normal) != asuint(r2.v[i].normal)))
                r1Mismatch = 1u;
            // R2: vertex-by-vertex against the base path.
            if (i <= baseCount) {
                if (r1.v[i].valid == 0u || basePath[i].valid == 0u) {
                    mismatch = 1u;
                } else {
                    maxErr = max(maxErr, length(r1.v[i].pos - basePath[i].pos));
                    maxErr = max(maxErr, length(r1.v[i].normal - basePath[i].normal));
                }
            }
        }
        if (maxErr > 1e-6f)
            mismatch = 1u;
        debugBuffer[index].replayMaxErrBits = asuint(maxErr);
        debugBuffer[index].replayMismatch   = mismatch;
        debugBuffer[index].replayR1Mismatch = r1Mismatch;
    }
    reservoirCur[index] = outRes;
}

#endif
