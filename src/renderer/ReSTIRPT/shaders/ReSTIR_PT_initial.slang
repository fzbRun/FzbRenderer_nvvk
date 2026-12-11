#ifndef RESTIR_PT_INITIAL_SLANG
#define RESTIR_PT_INITIAL_SLANG

// =============================================================================================
// M3 (GRIS path tree) initial pass.
//
// One path TREE per pixel instead of one pure-BSDF path:
//   primary ray -> x1, then for hop = 1 .. maxHops (maxHops = max(pushConst.maxPathLength - 1, 1))
//   at the current vertex do BOTH of:
//     (a) BSDF continuation : sampleLobe_PT + sampleBSDF_PT -> trace -> next vertex.
//         If the segment hits an emitter it terminates a candidate of length D = hop + 1.
//     (b) NEE               : sample one point on light[0] (uniform area) + shadow ray.
//         If visible it produces a candidate of length D = hop + 1.
//   The BSDF chain continues while the segment hits a non-emissive surface; a light hit terminates
//   the chain (all deeper lengths are absent from the tree for that pixel).
//
// Length semantics (must stay consistent with pathFlags::pathLen and with 落地方案 §2.8):
//   pathLen = number of vertices after the camera.  1 = camera directly sees an emitter,
//   2 = x1 -> light (direct), 3 = x1 -> x2 -> light (direct + 1 bounce), ...
//   A length D that produced no candidate (BSDF miss / NEE blocked / chain terminated earlier) is
//   simply absent from the RIS pool -- the tree does not pad it.  Each generated candidate is
//   individually a valid estimator of its own A^D, and different D are disjoint path spaces, so the
//   in-tree resampling MIS weight is m_i = 1 (资料整理 §9.3, L1769) and the tree only does RIS:
//       w_i = pHat_i / pSource_i,   pHat_i = luminance(f_i).
//
// Technical MIS of the LAST segment (only when both techniques can generate the path).  Balance
// heuristic: m_BSDF = p_bsdf / (p_bsdf + p_light_sa), m_NEE = 1 - m_BSDF, with both pdfs in SOLID
// ANGLE; f_i is multiplied by its own m_i.  Per-path "can this technique generate y": p_bsdf is
// evaluated at the candidate direction and p_light_sa at the candidate's light point, so a path on
// light[0] that the BSDF lobe cannot reach (p_bsdf == 0) gets m_NEE = 1, and a BSDF hit on a
// non-light[0] emitter gets m_BSDF = 1.
//
// pSource is the GENERATION density in solid angle:
//   BSDF candidate : product of the BSDF pdfs of the chain (never a cos/r^2 factor);
//   NEE candidate  : product of the BSDF pdfs of the prefix * p_light_sa.
//
// RNG contract (hard): every hop consumes exactly ReSTIR_PT_HopQuota = 7 draws
//   = 4 (1 lobe + ReSTIR_PT_SampleQuota BSDF) + 3 (NEE: 1 reserved + 2 area),
// independent of material, hit result or visibility; a failed candidate still burns the full hop
// quota.  The tree RIS selection consumes exactly one further draw, unconditionally (data
// independent).  So the stream position after hop k depends on k alone.
//   * outRes.initRandomSeed = the path root (xxhash of pixel/frame/seedBase);
//   * outRes.rngState       = the RNG state AFTER ALL HOPS, i.e. after hop maxHops' 7 draws and
//                             BEFORE the RIS selection draw (documented definition for M3; the
//                             temporal replay restarts from initRandomSeed, not from rngState).
//   * outRes.rcSeed         = the RNG state at the reconnection vertex x2 (= after hop 1's quota).
//   * outRes.suffixSeed     = the same state, under the P0 name; the DYNAMIC suffix replay
//                             (evalPathTarget(..., allowSuffixReplay = true) -> evalPathTargetByReplay,
//                             hops k .. D-1) starts from it.  A static scene never replays the suffix.
//
// Output reservoir (33-column contract unchanged):
//   radiance  = selected candidate's f (incl. m_t), pHat = luminance(radiance),
//   pSource   = selected candidate's generation pdf,
//   weightSum = SUM_i w_i over the tree (RIS normaliser, 落地方案 §2.8: W = Sum w_i / pHat_sel).
//   NOTE: this is the one deliberate divergence from the round's task text ("weightSum = the
//   selected candidate's pHat/pSource"): with m_t in f, a single-candidate normaliser would drop
//   the MIS share of the technique that did not produce the selected sample, i.e. the estimator
//   would no longer be E[Sum_i f_i/pSource_i] = integral.  Sum w_i is required by §2.8 and by the
//   [0.99, 1.01] energy gate.  Flagged in the hand-off report.
//   omega     = selected candidate's FIRST world direction (camera-direct emitter keeps the
//               (0,0,0) sentinel + pSource = 1, as before),
//   pathFlags = tech (0 BSDF / 1 NEE) | pathLen (D) | rcId (bits 12-19) | hasSecond (legacy bit),
//   rc* + P0 tail = the selected candidate's reconnection record, in one of THREE shift classes:
//     * rcId = 2..D-1, RcHasSecond set : BSDF-VERTEX reconnection.  The minimum connectable BSDF
//       vertex (x2 today) is the reconnection point, k = rcId.  Filled only for D >= 3 and a
//       connectable x2 (|x2-x1| >= d_min and neither x1 nor x2 is a delta lobe), built once at hop 2.
//     * rcId = D                       : LIGHT-ENDPOINT reconnection.  The light vertex x_D itself
//       is the reconnection point (D == 2 always; D >= 3 when no BSDF vertex is connectable).  x_D is
//       carried in rcCached (float3 world position, because an NEE area sample has no triangle
//       index), rcNormal = the light's outward normal, rcRadiance = Le(x_D), rcWi = x_{D-1} -> x_D,
//       rcLobeKm1 = the lobe sampled at x_{D-1}, rcLobeK = 0xFF, rcMatIdx = -1 (see below),
//       suffixSeed/rcJ/rcLightPdf unused.  J = Eq 52 (see temporal.slang).
//     * rcId = 0xFF                    : DIRECTION-IDENTITY fallback (J = 1): the light point is not
//       representable (a BSDF hit on a non-light[0] emitter) or nothing is connectable.
//   The P0 record for the BSDF-vertex class (kept verbatim):
//     rcInstanceID/rcPrimIndex/rcBary = x2, rcNormal = its geometric normal,
//                 rcMatIdx = its material, rcLobeKm1/rcLobeK = the lobe sampled at x1 / at x2,
//                 rcJ = signed Eq 6.15 base-side term cos(theta^x2)/|x2-x1|^2,
//                 suffixSeed = the RNG state at x2 (DYNAMIC scenes only; static scenes copy the
//                 suffix), vis = 1 (every segment of a generated base path was traced, so its
//                 connectivity is proven unoccluded this frame).
//                 rcWi = omega_k = x_k -> x_{k+1} (the copied suffix direction; for D == 3 this is
//                 the candidate's own last direction, for D >= 4 the hop-2 BSDF direction).
//                 rcRadiance = L_k = the ENTIRE suffix incident radiance at x_{k+1}... i.e. every
//                 remaining segment's f_s*cos/p product times Le(x_D), NOT "Le of the last segment"
//                 (资料整理 §9.10 L2164 + 落地方案 §2.7 L197).  The product starts AFTER x_k, because
//                 the shift re-evaluates the segment at y_k with the new incoming direction.
//                   * D == k+1 (x_{k+1} IS the light vertex): no BSDF vertex after x_k, so
//                     L_k = Le(x_{k+1}), and the technical MIS factor m_t(omega_k) is applied by
//                     evalPathTarget (it needs the *new* BSDF pdf at y_k);
//                   * D > k+1: L_k = prod_{i=k+1}^{D-1} f_s cos/p * Le * m_t(last segment), i.e. the
//                     last segment's m_t is baked in (it cannot be recomputed without re-deriving
//                     that segment), and evalPathTarget uses m_t = 1 at y_k.
//                 D >= 4 is reusable for that reason alone: path length never restricts reuse,
//                 only rcId == 0xFF does.  The suffix is NOT replayed in a static scene.
// =============================================================================================
//#include "feature/PathTracing/shaders/pathTracingCommon.slang"
#include "renderer/ReSTIRPT/shaders/ReSTIR_PT_common.slang"

// set 1: binding 0 is the TLAS declared by pathTracingCommon (hardcoded there).
[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoir_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirCur;
[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoirPrev_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirPrev;
// S0a (1): fixed-quota fail counters (cumulative, dumped by the host at the save frame).
[[vk::binding(ReSTIR_PTSet1BindingPoints::eDebug_ReSTIR_PT, 1)]] RWStructuredBuffer<PTDebugPixel, ScalarDataLayout> debugBuffer;

// One candidate of the path tree.  Everything the reservoir needs after selection is carried here,
// because the tree is built in one pass and only the selected candidate survives.  P0: the
// reconnection block is NOT per candidate -- x2 is shared by every candidate of length D >= 3 and is
// recorded once at hop 2 (see x2* below); a candidate only carries its own last-segment rcWi/Le for
// the D == 3 shape.
struct PTPathCandidate {
    float3 radiance;      // f = beta * Le * m_t (technical MIS included)
    float3 omega;         // FIRST segment world direction (D == 2: the light direction)
    float3 rcWi;          // omega_k = x_k -> x_{k+1} of this candidate (copied suffix direction)
    float3 rcL;           // L_k = copied suffix incident radiance (see the header block)
    float  rcLightPdf;    // solid-angle light[0] pdf of the copied x_k -> x_{k+1} segment (0 = not on light)
    // LIGHT-ENDPOINT metadata (k = D): the base path's LAST vertex x_D is the light vertex.  These
    // fields exist so the selected candidate can publish rcId = D with x_D carried as a world
    // position (PTReservoir.rcCached) and the light's outward normal in rcNormal.  They are only
    // read by evalPathTargetLightEndpoint / eq52StaticJLightEndpoint (the no-connectable-BSDF-vertex
    // shift class).  Not stored in the reservoir directly: rcCached/rcNormal/rcRadiance/rcWi are.
    float3 lightPos;      // x_D world position (NEE nee.lightPos / BSDF next.hitPos) -> rcCached
    float3 lightNormal;   // light[0] outward normal (light.direction / hit normal) -> rcNormal
    float3 lightLe;       // Le(x_D) -> rcRadiance for this class
    float3 lastDir;       // unit x_{D-1} -> x_D -> rcWi for this class
    uint   lobeKm1;       // lobe sampled at x_{D-1} -> rcLobeKm1
    bool   lightEndpoint; // x_D representable as light[0]'s analytic area sample
    float  pHat;          // luminance(radiance)
    float  pSource;       // solid-angle generation pdf
    float  w;             // pHat / pSource (RIS weight; in-tree m_i = 1)
    uint   pathLen;       // D = hop + 1
    uint   tech;          // ReSTIR_PT_TechBsdf / ReSTIR_PT_TechNee
    uint   vis;           // visibility of THIS candidate's connection segment (1 = proven visible
                          // this frame, 0 = no connection segment / not established).  Written into
                          // PTReservoir.vis only for the SELECTED candidate; a cache bit for
                          // RESTIR_PT_VISIBILITY_REUSE, never a weight.
};

// P0.5 test-only self-checks of one sample (reported by the log line of logM1AStats; deliberately NO
// dump column, the dump stays 33 wide).  Two invariants, both on the *contribution* f/p_source (the
// reservoir's own split is (radiance, pSource), so the base's contribution is
// luminance(radiance)/pSource; the static suffix reuses (omega_k, L_k) so its f/p_source must still be
// the same physical contribution):
//   (A) identity  : evalPathTarget(own x1) vs the sample initialMain just selected;
//   (B) conservation: static reuse evalPathTarget vs full replay evalPathTargetByReplay, split by
//       D == 3 and D >= 4 (the "reuse == replay" evidence of the corrected contract).
// Off unless RESTIR_PT_TARGET_SELFCHECK=1; it can never change the image (the helpers keep their own
// RNG copies and the receiver payload is passed by value).
void targetSelfcheck(uint index, CallablePayload receiver, const PTReservoir res) {
    if (pushConst.targetSelfcheck == 0 || !(res.pHat > 0.0f) || !(res.pSource > 0.0f))
        return;
    // Only a sample with a connectable vertex has a hybrid-shift target to check; rcId == 0xFF means
    // "not reusable" (0 without a disconnect: nothing to compare against).
    const uint rcId = (res.pathFlags >> ReSTIR_PT_RcIdShift) & 0xFFu;
    if (rcId == ReSTIR_PT_RcIdNone)
        return;
    const uint  maxLen      = uint(pushConst.maxPathLength);
    const float contribSelf = luminancePT(res.radiance) / res.pSource;

    // (A) identity shift: the static-reuse evaluation of the base's own path.
    const PTPathEval a = evalPathTarget(receiver, res, maxLen);
    debugBuffer[index].targetCheckFrames += 1u;
    if (!a.valid || !(a.pSource > 0.0f)
        || !(abs(a.pHat / a.pSource - contribSelf) <= 1e-5f * abs(contribSelf)))
        debugBuffer[index].targetCheckFailFrames += 1u;

    // (B) conservation: static (omega_k, L_k) reuse == whole-path replay.
    const PTPathEval b = evalPathTargetByReplay(receiver, res, maxLen);
    const uint       D = (res.pathFlags >> ReSTIR_PT_RcPathLenShift) & 0xFu;
    if (D >= 4u) {
        debugBuffer[index].conserveD4Frames += 1u;
        if (!b.valid || !(b.pSource > 0.0f) || !a.valid || !(a.pSource > 0.0f)
            || !(abs(a.pHat / a.pSource - b.pHat / b.pSource) <= 1e-5f * abs(b.pHat / b.pSource)))
            debugBuffer[index].conserveD4FailFrames += 1u;
    } else {
        debugBuffer[index].conserveD3Frames += 1u;
        if (!b.valid || !(b.pSource > 0.0f) || !a.valid || !(a.pSource > 0.0f)
            || !(abs(a.pHat / a.pSource - b.pHat / b.pSource) <= 1e-5f * abs(b.pHat / b.pSource)))
            debugBuffer[index].conserveD3FailFrames += 1u;
    }
}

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
        // D1 (m_c / reverse-shifted target): defined defaults so a temporalReuse=0 run never dumps
        // uninitialised memory.  The temporal pass overwrites both every frame it runs.
        debugBuffer[index].mC  = 0.0f;
        debugBuffer[index].pPc = 0.0f;
        // Step 0 spatial decomposition (dump cols 23-28): the spatial pass is not dispatched at all
        // in a temporalReuse=0 && spatialNeighbors=0 run, so frame 0 must define them (device memory
        // is not cleared on creation).
        debugBuffer[index].wC        = 0.0f;
        debugBuffer[index].sumWj     = 0.0f;
        debugBuffer[index].Jsel      = 0.0f;
        debugBuffer[index].wSel      = 0.0f;
        debugBuffer[index].candPjSel = 0.0f;
        debugBuffer[index].candWSel  = 0.0f;
        // Step 1 (dump cols 29-32): same reason -- define them on frame 0 for runs that never
        // dispatch the spatial pass.
        debugBuffer[index].mC_spatial  = 0.0f;
        debugBuffer[index].pullNonZero = 0.0f;
        debugBuffer[index].acceptedCnt = 0.0f;
        debugBuffer[index].pullSumDbg  = 0.0f;
        // P0.5 target self-check (RESTIR_PT_TARGET_SELFCHECK): run-cumulative, both 0 when off.
        debugBuffer[index].targetCheckFrames     = 0u;
        debugBuffer[index].targetCheckFailFrames = 0u;
        // P0.5 conservation (static (omega_k,L_k) reuse vs whole-path replay), split by D.
        debugBuffer[index].conserveD3Frames     = 0u;
        debugBuffer[index].conserveD3FailFrames = 0u;
        debugBuffer[index].conserveD4Frames     = 0u;
        debugBuffer[index].conserveD4FailFrames = 0u;
        // RESTIR_PT_VISIBILITY_REUSE hit-rate counters (run-cumulative; 0 when the switch is off, and
        // NOT a dump column -- the dump stays 37 columns wide).
        debugBuffer[index].visHits   = 0.0f;
        debugBuffer[index].visMisses = 0.0f;
    }

    // hitCount is a pixel-level cross-frame counter (dump only, never imaged); the temporal merge must
    // not carry a candidate's value.  The device buffers are not cleared on creation, so frameIndex 0
    // is the frame that initialises the ping-pong pair.
    PTReservoir outRes;
    {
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
        outRes.pathFlags = 0u;
        outRes.initRandomSeed = 0u;
        outRes.rcSeed = 0u;
        outRes.rcInstanceID = 0xFFFFFFFFu;
        outRes.rcPrimIndex = 0xFFFFFFFFu;
        outRes.rcBary = float2(0.0f);
        outRes.rcWi = float3(0.0f);
        outRes.rcRadiance = float3(0.0f);
        outRes.rcCached = float3(0.0f);
        // P0 hybrid-shift tail: "no reconnection" defaults.  rcId lives in pathFlags (0xFF = none).
        outRes.rcNormal = float3(0.0f);
        outRes.rcMatIdx = -1;
        outRes.rcLobeKm1 = 0u;
        outRes.rcLobeK = 0u;
        outRes.rcJ = 0.0f;
        outRes.rcLightPdf = 0.0f;
        outRes.suffixSeed = 0u;
        outRes.vis = 0u;
    }

    // Same seed / jitter rule as the base path tracer raygen: when temporal reuse is on the jitter is
    // pinned to the pixel centre so x1 stays fixed across frames; temporalReuse == 0 keeps the M0
    // per-frame jitter.  seedBase offsets the frame component by a golden-ratio stride per seed
    // (seedBase == 0 reproduces the old seed bit for bit), so a seed sweep draws disjoint frames.
    uint seed = xxhash32(uint3(uint2(threadIndex.xy), uint(pushConst.frameIndex) + uint(pushConst.seedBase) * 0x9E3779B9u));
    float r1 = rand(seed);
    float r2 = rand(seed);
    float2 subpixelJitter = (pushConst.frameIndex == 0 || pushConst.temporalReuse != 0) ? float2(0.5f, 0.5f) : float2(r1, r2);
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
        reservoirCur[index] = outRes;  // camera ray missed: no environment / sky term
        return;
    }

    outRes.matIdx = x1MatIdx;
    outRes.hitPos = surface.hitPos;
    outRes.rngState = surface.randomSeed;

    // D = 1: camera sees an emitter.  Camera-segment pdf = 1, so f = emissive and weightSum = pHat.
    // There is no BSDF-sampled direction for this pixel: the contract requires the sentinel
    // omega = (0,0,0) with pSource = 1, so the temporal candidate-validity guard rejects it.
    if (any(surface.material.emissive > float3(0.0f))) {
        outRes.radiance = surface.material.emissive;
        outRes.pHat = luminancePT(outRes.radiance);
        outRes.pSource = 1.0f;
        outRes.weightSum = outRes.pHat;
        outRes.omega = float3(0.0f);
        // pathLen = 1, tech = BSDF, no reconnection vertex (rcId = 0xFF, the P0 "not connectable"
        // sentinel -- new code tests rcId != 0xFF, never a zero bit pattern).
        outRes.pathFlags = (1u << ReSTIR_PT_RcPathLenShift) | (ReSTIR_PT_RcIdNone << ReSTIR_PT_RcIdShift);
        targetSelfcheck(index, surface, outRes);
        reservoirCur[index] = outRes;
        return;
    }

    const int maxHops = max(pushConst.maxPathLength - 1, 1);
    uint rng = outRes.rngState;

    PTPathCandidate cands[ReSTIR_PT_MaxCandidates];
    int candCount = 0;

    CallablePayload cur = surface;  // vertex the current hop starts from (x1 on the first iteration)
    cur.bsdf = float3(0.0f);
    cur.pdf = 0.0f;
    cur.incidence = float3(0.0f);
    uint   curInst = 0xFFFFFFFFu;
    uint   curPrim = 0xFFFFFFFFu;
    float2 curBary = float2(0.0f);
    int    curMatIdx = x1MatIdx;
    float3 incoming = primaryRay.Direction;
    float3 beta = float3(1.0f);
    float  pdfProd = 1.0f;
    float3 firstDir = float3(0.0f);
    bool   firstDirValid = false;
    uint   seedAtX2 = rng;  // RNG state at x2 = after hop 1's full quota
    // ---- P0: base-side reconnection record x_k (k = 2) --------------------------------------
    // x2 is shared by every candidate of length D >= 3, so it is recorded once (at hop 2) and attached
    // to the selected candidate only.  x2Valid is the read of the GRIS §7.5 connectability conditions
    // (Eq 6.8 distance + Eq 6.9 lobe roughness); evalPathTarget re-tests the same predicate on the
    // offset side, so the two must stay identical (the self-check enforces it on the identity shift).
    bool   x2Valid = false;
    uint   x2Inst = 0xFFFFFFFFu;
    uint   x2Prim = 0xFFFFFFFFu;
    float2 x2Bary = float2(0.0f);
    float3 x2Normal = float3(0.0f);
    int    x2MatIdx = -1;
    uint   x2LobeKm1 = 0u;
    uint   x2LobeK = 0u;
    float  x2Jacobian = 0.0f;
    uint   x2Seed = 0u;
    float3 x2Wi = float3(0.0f);  // x2 -> x3 (the hop-2 BSDF direction; D >= 4 only)
    uint   lobeAtX1 = 0u;        // sampled lobe of x_{k-1} = x1
    // P0 static suffix (资料整理 §9.10 L2164): throughput of the vertices x_{k+1} .. so that L_k can be
    // formed per candidate as suffixThr * (last segment f_s*cos/p) * Le * m_t.  Reset when the chain
    // arrives at x_{k+1} (hop 2's advance), so the segment at x_k is never inside L_k.
    float3 suffixThr = float3(1.0f);

    for (int hop = 1; hop <= maxHops; ++hop) {
        // -------------------------------------------------------------------------------------
        // (a) BSDF continuation -- exactly 1 (lobe) + ReSTIR_PT_SampleQuota (3) draws.
        // -------------------------------------------------------------------------------------
        CallablePayload sample = cur;
        sample.randomSeed = rng;
        sample.outgoing = -incoming;
        sample.isExt = true;
        const uint lobe = sampleLobe_PT(sample);
        const uint used = sampleBSDF_PT(sample);
        if (used == 0xFFFFFFFFu) debugBuffer[index].rngOverflow += 1u;
        else if (used > ReSTIR_PT_SampleQuota) debugBuffer[index].quotaOverflow += 1u;
        rng = sample.randomSeed;

        const float3 bsdfDir = normalize(sample.incidence);
        const bool bsdfOk = (sample.pdf > 0.0f) && !any(isnan(bsdfDir)) && !any(isinf(bsdfDir));
        if (hop == 1 && bsdfOk) {
            firstDir = bsdfDir;  // the receiver's reusable direction is always the first BSDF dir
            firstDirValid = true;
            lobeAtX1 = lobe;     // lobe sampled at x1 = x_{k-1}
        }

        // ---- P0: record the base-side reconnection vertex x_k, k = 2 -------------------------
        // x2 exists as soon as hop 2 starts (hop 1 traced x1 -> x2).  Its connectability is the
        // build-time read of GRIS §7.5 (Eq 6.8/6.9 -> 落地方案 §2.7 hard constraint 1):
        //   distance  |x2 - x1| >= d_min   AND   no delta lobe at x1 or x2 ("sufficiently rough").
        // A delta vertex has no solid-angle neighbourhood, so reconnecting to or from it is
        // undefined; isDeltaMaterial is the coarse roughness proxy this repo already uses (there is
        // no alpha_min parameter).  The lobe tags rcLobeKm1/rcLobeK are stored for the round that
        // makes sampleLobe_PT choose a real lobe.  k = 2 is the smallest k >= 2, so "there is no
        // smaller connectable k'" (the strongest invertibility condition, GRIS §7.5) is vacuous.
        if (hop == 2) {
            const float3 toX2 = cur.hitPos - outRes.hitPos;
            const float  dBase2 = dot(toX2, toX2);
            x2Valid = (dBase2 >= ReSTIR_PT_DMin * ReSTIR_PT_DMin)
                      && !isDeltaMaterial(surface.material) && !isDeltaMaterial(cur.material);
            x2Inst    = curInst;
            x2Prim    = curPrim;
            x2Bary    = curBary;
            x2Normal  = cur.hitNormal;
            x2MatIdx  = curMatIdx;
            x2LobeKm1 = lobeAtX1;
            x2LobeK   = lobe;
            // Signed Eq 6.15 base side (see ReSTIR_PTShaderio.h): cos(theta^x_k) / |x_k - x_{k-1}|^2
            // with theta measured at x_k against the base's incoming direction (x1 -> x2).
            x2Jacobian = dBase2 > 0.0f ? dot(cur.hitNormal, -incoming) / dBase2 : 0.0f;
            x2Seed = seedAtX2;
            x2Wi   = bsdfDir;  // x2 -> x3; only used for D >= 4 (D == 3 uses the candidate's last dir)
        }

        bool bsdfHit = false;
        bool bsdfHitLight0 = false;  // the BSDF segment ended on light[0]'s emitting quad
        float lastLightPdf = 0.0f;   // solid-angle light[0] pdf of that segment (P0: rcLightPdf)
        CallablePayload next;
        uint   nextInst = 0xFFFFFFFFu;
        uint   nextPrim = 0xFFFFFFFFu;
        float2 nextBary = float2(0.0f);
        int    nextMatIdx = -1;  // P0: the next vertex's material, kept for the x2 record
        if (bsdfOk) {
            RayDesc ray;
            ray.Origin = cur.hitPos + 0.001f * bsdfDir;
            ray.Direction = bsdfDir;
            ray.TMin = 0.001f;
            ray.TMax = INFINITE;

            next.randomSeed = rng;
            next.outgoing = -bsdfDir;
            next.isExt = true;
            next.bsdf = float3(0.0f);
            next.pdf = 0.0f;
            next.incidence = float3(0.0f);
            if (traceSurfacePTVertex(ray, next, nextMatIdx, nextInst, nextPrim, nextBary)) {
                bsdfHit = true;
                if (any(next.material.emissive > float3(0.0f))) {
                    float3 leAtHit = float3(0.0f);
                    bsdfHitLight0 = light0SolidAnglePdf(cur.hitPos, next.hitPos, bsdfDir, lastLightPdf, leAtHit);
                }
            }
        }

        // -------------------------------------------------------------------------------------
        // (b) NEE at the current vertex -- exactly ReSTIR_PT_NeeQuota (3) draws, always.
        // -------------------------------------------------------------------------------------
        PTNeeSample nee = sampleLight0NEE(cur.hitPos, cur.hitNormal, rng);

        // The rcLeScale negative control (RESTIR_PT_RC_LE_PCT) only ever scales the SECOND
        // segment's Le, i.e. the D = 3 (hop == 2) candidates; keep that contract.
        const float leScale = (hop == 2) ? pushConst.rcLeScale : 1.0f;

        // --- NEE candidate, D = hop + 1 -----------------------------------------------------
        if (nee.valid && nee.pLightSa > 0.0f && any(nee.Le > float3(0.0f))) {
            const float3 fBsdf = getBSDF(cur.material, nee.wi, cur.hitNormal, -incoming, cur.TBN, true);
            const float  cosV = nee.cosReceiver;
            const float  pBsdf = bsdfPdfPT(cur.material, nee.wi, cur.hitNormal, incoming, cur.TBN);
            // Balance heuristic per PATH: if the BSDF lobe cannot generate this direction
            // (p_bsdf == 0: delta lobe / below the surface) NEE takes the full weight.
            float mNee = 1.0f;
            if (pBsdf > 0.0f && nee.pLightSa > 0.0f)
                mNee = nee.pLightSa / (pBsdf + nee.pLightSa);
            const float3 leNee = nee.Le * leScale;
            const float3 fPrefix = beta * fBsdf * cosV;
            // RESTIR_PT_VISIBILITY_REUSE write point: this is the candidate's CONNECTION segment
            // (x_k -> light) and the visibility test below is exactly what proves it.  The result is
            // published into PTReservoir.vis when this candidate is selected (see the RIS block).
            const bool neeVisible = visibleToSample(cur.hitPos, nee.lightPos);
            if (neeVisible) {
                const float3 rad = fPrefix * leNee * mNee;
                const float  pHat = luminancePT(rad);
                if (pHat > 0.0f && isfinite(pHat) && candCount < ReSTIR_PT_MaxCandidates) {
                    PTPathCandidate c;
                    c.radiance = rad;
                    c.omega = (hop == 1) ? nee.wi : firstDir;
                    // L_k = the copied suffix radiance (see the header block).  x_{k+1} is the light
                    // vertex when hop == k (== 2), so L_k = Le there and the last segment's f/p/m_t
                    // are applied at y_k by evalPathTarget; otherwise the whole suffix folds in.
                    c.rcWi = (hop == 2) ? nee.wi : x2Wi;
                    c.rcL = (hop == 2)
                                ? leNee
                                : suffixThr * (fBsdf * cosV / nee.pLightSa) * leNee * mNee;
                    // The copied segment's light pdf (only when it ends on light[0], i.e. hop == k).
                    c.rcLightPdf = (hop == 2) ? nee.pLightSa : 0.0f;
                    // LIGHT-ENDPOINT metadata: light[0]'s outward normal is `light.direction` -- the
                    // exact sign sampleLight0NEE uses (cosLight = dot(light.direction, -wi) > 0), i.e.
                    // pointing from the emitting quad toward the receiver.  Do NOT negate it:
                    // eq52Jacobian's n_k must face the receiver or cos2x < 0 for every connection.
                    c.lightPos      = nee.lightPos;
                    c.lightNormal   = sceneInfo[0].lights[0].direction;
                    c.lightLe       = leNee;
                    c.lastDir       = nee.wi;
                    c.lobeKm1       = lobe;
                    c.lightEndpoint = true;
                    c.pHat = pHat;
                    c.pSource = pdfProd * nee.pLightSa;
                    c.w = c.pSource > 0.0f ? pHat / c.pSource : 0.0f;
                    c.pathLen = uint(hop + 1);
                    c.tech = ReSTIR_PT_TechNee;
                    c.vis = 1u;  // the x_k -> light connection segment passed visibleToSample above
                    cands[candCount] = c;
                    candCount++;
                }
            }
        }

        // --- BSDF candidate, D = hop + 1 (only when the segment actually hit an emitter) ------
        if (bsdfHit && any(next.material.emissive > float3(0.0f))) {
            const float3 leHit = next.material.emissive * leScale;
            // Technical MIS on the last segment: p_bsdf (the actual sampling density) vs the NEE
            // solid-angle pdf of the very same light point.  Non-light[0] emitters -> m = 1.
            float mBsdf = 1.0f;
            if (bsdfHitLight0) {
                float pLightSa = 0.0f;
                float3 leAtHit = float3(0.0f);
                if (light0SolidAnglePdf(cur.hitPos, next.hitPos, bsdfDir, pLightSa, leAtHit)) {
                    const float pBsdf = sample.pdf;
                    if (pBsdf + pLightSa > 0.0f)
                        mBsdf = pBsdf / (pBsdf + pLightSa);
                }
            }
            const float3 fPrefix = beta * sample.bsdf * abs(dot(cur.hitNormal, bsdfDir));
            const float3 rad = fPrefix * leHit * mBsdf;
            const float  pHat = luminancePT(rad);
            if (pHat > 0.0f && isfinite(pHat) && candCount < ReSTIR_PT_MaxCandidates) {
                PTPathCandidate c;
                c.radiance = rad;
                c.omega = (hop == 1) ? bsdfDir : firstDir;
                // L_k = the copied suffix radiance (see the header block); x_{k+1} is the light
                // vertex when hop == k (== 2) -> L_k = Le and evalPathTarget applies the segment at
                // y_k itself (incl. its m_t); otherwise the whole suffix folds into L_k.
                c.rcWi = (hop == 2) ? bsdfDir : x2Wi;
                c.rcL = (hop == 2)
                            ? leHit
                            : suffixThr * (sample.bsdf * abs(dot(cur.hitNormal, bsdfDir)) / sample.pdf)
                                  * leHit * mBsdf;
                // The copied segment's light pdf (0 unless the BSDF hit landed on light[0]).
                c.rcLightPdf = (hop == 2) ? (bsdfHitLight0 ? lastLightPdf : 0.0f) : 0.0f;
                // LIGHT-ENDPOINT metadata: only light[0] is representable as an analytic area sample
                // here (both light0SolidAnglePdf and the NEE technique describe light[0]).  A BSDF
                // hit on a non-light[0] emitter leaves lightEndpoint = false, so that sample keeps
                // the direction-identity shift (J = 1) as the fallback class.
                c.lightPos      = next.hitPos;
                c.lightNormal   = next.hitNormal;  // already flipped toward x_{D-1} by traceSurfacePTVertex
                c.lightLe       = leHit;
                c.lastDir       = bsdfDir;
                c.lobeKm1       = lobe;
                c.lightEndpoint = bsdfHitLight0;
                c.pHat = pHat;
                c.pSource = pdfProd * sample.pdf;
                c.w = c.pSource > 0.0f ? pHat / c.pSource : 0.0f;
                c.pathLen = uint(hop + 1);
                c.tech = ReSTIR_PT_TechBsdf;
                c.vis = 1u;  // the last segment was traced and hit an emitter: proven visible
                cands[candCount] = c;
                candCount++;
            }
        }

        // Advance the BSDF chain, or stop: an invalid sample, a miss or a light hit terminates it.
        if (!bsdfOk || !bsdfHit) break;
        if (any(next.material.emissive > float3(0.0f))) break;
        beta = beta * sample.bsdf * abs(dot(cur.hitNormal, bsdfDir));
        pdfProd *= sample.pdf;
        // P0 static-suffix bookkeeping: L_k's product starts at x_{k+1} (the segment at x_k is
        // re-evaluated by evalPathTarget, so it must NOT be inside L_k).  At hop 2 we have just
        // arrived at x_{k+1} = x3 -> reset; from hop 3 on each continued hop contributes its own
        // f_s*cos/p at the vertex the chain leaves.
        if (hop == 2) suffixThr = float3(1.0f);
        else if (hop >= 3)
            suffixThr *= (sample.bsdf * abs(dot(cur.hitNormal, bsdfDir))) / sample.pdf;
        cur = next;
        curInst = nextInst;
        curPrim = nextPrim;
        curBary = nextBary;
        curMatIdx = nextMatIdx;
        incoming = bsdfDir;
        if (hop == 1) seedAtX2 = rng;  // state after hop 1's 7 draws == the RNG state at x2
    }

    // -----------------------------------------------------------------------------------------
    // Tree RIS: w_i = pHat_i / pSource_i, weighted reservoir selection with exactly ONE draw.
    // Different D are different A^D (disjoint), so in-tree m_i = 1; the technical MIS of the last
    // segment is already inside each f_i.  The draw is taken unconditionally (data independent).
    // -----------------------------------------------------------------------------------------
    const uint postHopRng = rng;  // documented outRes.rngState: after ALL hops, before selection
    float totalW = 0.0f;
    for (int i = 0; i < candCount; ++i) totalW += cands[i].w;

    int sel = -1;
    if (candCount > 0 && totalW > 0.0f && isfinite(totalW)) {
        const float u = rand(rng);  // 1 draw, data independent
        const float target = u * totalW;
        float acc = 0.0f;
        for (int i = 0; i < candCount; ++i) {
            acc += cands[i].w;
            if (target <= acc) {
                sel = i;
                break;
            }
        }
        if (sel < 0) sel = candCount - 1;
    }

    if (sel >= 0) {
        const PTPathCandidate c = cands[sel];
        outRes.radiance = c.radiance;
        outRes.pHat = c.pHat;
        outRes.pSource = c.pSource;
        // RIS normaliser Sum_i w_i (落地方案 §2.8: W = Sum w_i / pHat_sel).  With technical MIS in
        // f, using only the selected w would drop the other technique's MIS share.
        outRes.weightSum = totalW;
        outRes.omega = c.omega;
        outRes.pathFlags = (c.tech << ReSTIR_PT_RcTechShift) | (c.pathLen << ReSTIR_PT_RcPathLenShift);
        // P0: attach the hybrid-shift metadata of the SELECTED candidate only (one branch per pixel;
        // every candidate of length D >= 3 shares the same x2 record, so per-candidate work would be
        // wasted on samples the RIS draw is about to discard).  Any selected candidate proves its own
        // connectivity: every segment of a generated base path was traced this frame.
        // RESTIR_PT_VISIBILITY_REUSE write point: publish THAT candidate's connection-segment
        // visibility instead of an unconditional 1.  D = 1 (camera-direct) writes 0 (initialised
        // above, no connection segment exists).
        outRes.vis = c.vis;
        if (c.pathLen >= 3u && x2Valid) {
            outRes.pathFlags |= ReSTIR_PT_RcHasSecond | (2u << ReSTIR_PT_RcIdShift);
            outRes.rcInstanceID = x2Inst;
            outRes.rcPrimIndex = x2Prim;
            outRes.rcBary = x2Bary;
            outRes.rcNormal = x2Normal;
            outRes.rcMatIdx = x2MatIdx;
            outRes.rcLobeKm1 = x2LobeKm1;
            outRes.rcLobeK = x2LobeK;
            outRes.rcJ = x2Jacobian;
            outRes.suffixSeed = x2Seed;
            outRes.rcSeed = x2Seed;  // old name of the same RNG state
            // rcWi = omega_k = x_k -> x_{k+1} and rcRadiance = L_k for EVERY length D >= 3 (the
            // candidate carries both; x3 is the light vertex only for D == 3, which is exactly the
            // case where L_k = Le -- see the header block).  No pathLen special case: reuse is
            // limited by rcId alone.
            outRes.rcWi = c.rcWi;
            outRes.rcRadiance = c.rcL;
            outRes.rcLightPdf = c.rcLightPdf;
            // The light vertex x_D (x_{k+1} only for D == 3) is also the k = D light endpoint.  Store
            // its world position so a reader can degrade to it when no BSDF vertex is connectable.
            outRes.rcCached = c.lightPos;
        } else if (c.lightEndpoint) {
            // LIGHT-ENDPOINT reconnection (k = D): the light vertex ITSELF is the reconnection point.
            // RcHasSecond stays 0 (there is no second BSDF vertex) and rcInstanceID/prim/bary stay at
            // their sentinels: an NEE area sample has no triangle, so x_D is carried as a WORLD
            // POSITION in rcCached (the field that used to be the unused "NEE placeholder").
            outRes.pathFlags |= (c.pathLen << ReSTIR_PT_RcIdShift);  // rcId = k = D
            outRes.rcCached   = c.lightPos;
            outRes.rcNormal   = c.lightNormal;
            // shaderio::Light carries no material index and the light instance is not looked up here,
            // so rcMatIdx = -1 ("not available"); nothing in this class reads it (J uses rcNormal).
            outRes.rcMatIdx   = -1;
            outRes.rcRadiance = c.lightLe;
            outRes.rcWi       = c.lastDir;
            outRes.rcLobeKm1  = c.lobeKm1;
            outRes.rcLobeK    = ReSTIR_PT_RcIdNone;  // 0xFF: no lobe at the light vertex
            outRes.rcJ        = 0.0f;
            outRes.rcLightPdf = 0.0f;
            outRes.suffixSeed = 0u;  // not used by this class
            outRes.rcSeed     = 0u;
        } else {
            // P0: the "no connectable vertex" sentinel.  It must be written explicitly -- 0 would be
            // read as "reconnection vertex 0" by the new readers (rcId is a 8-bit index, 0xFF = none).
            outRes.pathFlags |= (ReSTIR_PT_RcIdNone << ReSTIR_PT_RcIdShift);
            // Contract: every candidate writes its light-vertex position into rcCached.  With
            // rcId == 0xFF the direction-identity fallback (J = 1) is used and no reader consumes it.
            outRes.rcCached = c.lightPos;
        }
        outRes.hitCount += 1u;
    } else {
        // No candidate at any length (e.g. all NEE blocked and the BSDF chain missed).  Each absent
        // length is simply not in the pool; there is no zero-valued placeholder to emit.
        outRes.pSource = 0.0f;
        outRes.omega = firstDirValid ? firstDir : float3(0.0f);
    }

    outRes.rngState = postHopRng;
    targetSelfcheck(index, surface, outRes);  // P0.5 acceptance; off unless RESTIR_PT_TARGET_SELFCHECK=1
    reservoirCur[index] = outRes;
}

#endif
