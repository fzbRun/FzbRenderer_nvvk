#ifndef RESTIR_PT_TEMPORAL_SLANG
#define RESTIR_PT_TEMPORAL_SLANG

// =============================================================================================
// RESTIR_PT_VISIBILITY_REUSE (pushConst.visReuse, default 0) -- 方案 A: cache PTReservoir.vis.
//
// ANY visibility reuse introduces BIAS (Course Notes S8 p.47).  The switch defaults to 0 and is a
// PERFORMANCE option only; visReuse == 0 must keep the existing behavior byte-for-byte (the legacy
// direction-identity / reconnection arms below are untouched and only the new branch is added).
//
// READ POINT (the ONLY place a ray may be skipped, TEMPORAL only -- spatial never skips): the static
// connection-segment visibleSegmentPT() call inside evalPathTargetStatic /
// evalPathTargetLightEndpoint is suppressed when ALL of the following hold:
//   * pushConst.visReuse == 1 -- visMode A.  visMode 0 (off) never skips, so only the value 1
//     opens this path;
//   * pushConst.sceneDynamic == 0 -- the host proved NO instance moved since the last frame.  This is
//     the real static-scene flag.  hybridDynamic is NOT one: it only selects suffix replay, and a
//     dynamic scene may run with hybridDynamic == 0;
//   * this pixel's velocity is ~0 (|velocity| <= ReSTIR_PT_VisVelocityEps, velocityImage read
//     unconditionally by temporalMain): the camera reprojection did not move the visible surface;
//   * the sample is UNSHIFTED: this frame's receiver is the same world point as the previous frame's
//     (all(surface.hitPos == previous.hitPos), the exact form of the |dp| <= 1e-4*(1+|p|) test);
//   * the shift class owns a separate connection ray AND the reconnection vertex is x_2 with no
//     prefix replay to drift: BSDF-vertex rcId == 2 with D >= 3 (segment x1 -> x2) or the
//     light-endpoint class rcId == D == 2 (segment x1 -> light);
//   * previous.vis == 1 (that stored segment was proven visible when the sample was stored), plus the
//     geometry key still being representable.  "能比就比": the temporal pass has no second key for
//     the stored vertex, so the key comparison degrades to "same pixel + static + same world point".
// V == 0 is NEVER skipped: vis == 0 falls through to the normal ray, and a cached visible segment
// still goes through the same target/J math (only the shadow ray is gone).  The weight is not
// changed by the cache: w_prev keeps m_prev * p_hat_cur * W_prev * J.  A stale vis bit (moved
// geometry that somehow still passes the four static tests) is the bias this option accepts.
//
// HIT-RATE INSTRUMENTATION (no dump column): PTDebugPixel.visHits / visMisses are incremented at
// this exact stage from PTPathEval.visRaySkipped / visRayTested, so they count actual skipped /
// traced rays only; the host reduces them into one line when visReuse == 1 (visMode A).
// =============================================================================================
// M3 (GRIS path tree) temporal pass.
//
// Inputs:
//   cur  = this frame's canonical reservoir written by initialMain (M = 1, weightSum = Sum_i w_i
//          over the tree, pHat/pSource of the SELECTED candidate -- see ReSTIR_PT_initial.slang).
//   prev = the previous frame's *final* reservoir at the pixel the current x1 projects to.  With
//          RESTIR_PT_HYBRID_DYNAMIC=1 (Step 1) that pixel comes from the raster velocity G-buffer
//          (createGBuffers.slang, set 1 binding eVelocityImage); with 0 (production default) it is
//          SceneInfo.prevViewProjMatrix, the byte-identical legacy fallback (M1_CONTRACT §7 MA4).
//          The velocity arm is a dynamic-instance *preview*, not an unbiased estimator:
//          TODO(dynamic-as): there is no previous-frame TLAS, so a moving / deforming instance is
//          re-raytraced against the CURRENT geometry and the reused path's receiver/target is not
//          the true previous-frame one.  Step 3 (previous AS) is what removes that bias.
//
// THE DESIGN IS BIASED, ON PURPOSE.  Temporal reuse plus the M cap ("confidence"
// c = min(M_prev, mCap)) is the biased design of GRIS §6.5 (and ReSTIR PT §5): the merged
// estimator uses Talbot-style confidence weights, which are unbiased only while the proposal/target
// premise p_hat_prev(y_c) == p_hat_cur(y_p) holds and M is not capped.  With c = min(M_prev, mCap)
// the temporal recursion is an amortised average, not an unbiased estimator.
// THE CORRECTNESS ANCHOR IS THEREFORE "TEMPORAL REUSE OFF + PROGRESSIVE FRAME ACCUMULATION"
// (temporalReuse=0, maxFrames=N, shade's 1/(N+1) accumulation).  That path touches no reuse weight
// at all, and it is what the [0.99, 1.01] energy gate measures.  Do not judge the reuse arms by that
// gate alone.
//
// Merge order (per pixel, per frame):
//   0. Reproject the current x1 -> prevPixel (MA4).  Frame 0, a background pixel, a failed
//      reprojection/primary re-trace, a previous pixel without a receiver, the cross-pixel guard and
//      the empty-cross-source fallback behave exactly as before; all of them are geometry/timing
//      facts, never sample-content facts.
//   1. EMPTY RESERVOIR POLICY (hard-coded, NOT a switch):
//        previous.weightSum <= 0 || previous.pHat <= 0  =>  DO NOT MERGE.
//      This is a STRUCTURAL decision, not a confidence reset: an empty reservoir holds no sample,
//      so there is nothing to resample and nothing to MIS-weight.  The frame's reservoir is this
//      frame's canonical one unchanged (M = 1, weightSum exactly the value initial wrote), nothing
//      is carried, M += M_prev is NOT executed, and the per-frame dump fields are
//      dbg.mC = 1, dbg.pPc = 0.  (Resetting the confidence instead -- M = 1 while keeping the old
//      M cap semantics -- was measured as a 1/N transient and is not what this branch does.)
//   2. c    = min(previous.M, mCap)
//      pC   = canonical.pHat
//      pP   = previous.pHat
//      pCur = p_hat_cur(previous.omega)   (forward evaluation, existing code below, kept as-is)
//   3. pPc = p_hat_prev(T^-1(y_c)), the canonical sample shifted back into the source pixel domain:
//        * prevPixel == this pixel (and no fallback rewrote it) => T is the identity: pPc = pC,
//          computed by an early-out and NOT re-traced.
//        * otherwise: rebuild the SOURCE receiver from makeStaticPrimaryRayPT(uint2(prevPixel)) +
//          traceSurfacePT (never from previous.hitPos / previous.matIdx -- the temporal pass itself
//          writes x1 into hitPos, so those fields do not describe the candidate's receiver), then:
//            - canonical pathLen == 2 : trace canonical.omega, an emissive hit gives
//              f = bsdf(srcSurf) * cos * Le and pPc = luminance(f), anything else pPc = 0;
//            - canonical RcHasSecond (the D == 3 shape): trace omega to x2' (a light hit or a miss
//              there means the source domain has another shape => pPc = 0), then rcWi to x3'
//              (must be emissive), f = bsdf1*cos1*bsdf2*cos2*Le with the SAME factor order as
//              initial's forward evaluation;
//            - canonical pathLen >= 4 : pPc = 0.
//              TODO(debug): D>=4 has no reusable suffix shape -- initial only stores one rcWi and
//              the RcHasSecond flag for D == 3 -- so the inverse shift is not computable.  pPc = 0
//              makes m_c = 1 (canonical keeps the whole share), i.e. it silently disables the
//              reverse MIS for these pixels instead of biasing it.
//            - canonical pathLen == 1 (camera-direct emissive sentinel, omega = 0): pPc = 0, there is
//              no direction to shift.
//          No RNG is consumed: only the stored directions and geometry queries are used.
//          m_t: the HYBRID reverse (m3ReverseTargetHybrid) now carries the technical MIS factor --
//          directionIdentityReverseTarget (rcId == 0xFF), evalPathTargetLightEndpoint (rcId == D)
//          and evalPathTarget (BSDF vertex) all rebuild it, so pC and pPc use the same m_t and
//          m_c = pC/(pC + c*pPc) is not over-conservative on NEE-dominated pixels.  The LEGACY
//          reverse (m3ReverseTarget, only the hybridShift == 0 path) deliberately still omits it:
//          that path must stay byte-identical.
//   4. m_c    = pC / (pC + c*pPc)  (mcReverse == 1, the production / mathematically correct side;
//              pC == 0 => m_c = 1)
//      m_prev = c*pP / (pCur + c*pP)
//      wC     = m_c * canonical.weightSum       (weightSum, NOT pHat/pSource: initial stores the
//              RIS normaliser Sum_i w_i, see its header, and the two must use the same convention)
//      wPrev  = m_prev * pCur * W_prev,  W_prev = previous.weightSum / previous.pHat
//      weightSum = wC + wPrev;  one replacement draw;  M = min(1 + previous.M, mCap);  Finalize
//      (same clear rule as before).
//
// RESTIR_PT_MC_REVERSE == 0 keeps the OLD arm m_c = 1 - m_prev as an A/B control.  That arm is only
// exact when p_hat_prev(y_c) == p_hat_cur(y_p) (the temporal target is a fixed point), which is
// exactly the static self-pixel premise of the B1 self check.  It is NOT the production default.
//
// B1 SELF CHECK (kept): on the save frame, for a self-pixel candidate whose premise
// p_hat_cur(previous.omega) == previous.pHat actually holds, m_prev must equal c/(1+c).  Violations
// are accumulated per pixel and reported by the C++ side.  RESTIR_PT_MIS_FORCE != 0 overwrites
// m_prev after the check by design, so the C++ side prints DISABLED rather than a summary.
//
// hitCount is pixel-level and is never copied from a candidate.  The reused variable is the
// world-space direction omega; moving the receiver x1_prev -> x1 changes neither omega nor the
// world solid-angle measure, so J == 1 for direction reuse.  The generating density of the reused
// sample is previous.pSource (never the current x1's BSDF pdf) and it travels with the sample.
// =============================================================================================
#include "feature/PathTracing/shaders/pathTracingCommon.slang"
#include "renderer/ReSTIRPT/shaders/ReSTIR_PT_common.slang"

[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoir_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirCur;
[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoirPrev_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirPrev;
[[vk::binding(ReSTIR_PTSet1BindingPoints::eDebug_ReSTIR_PT, 1)]] RWStructuredBuffer<PTDebugPixel, ScalarDataLayout> debugBuffer;
// Step 1: the raster velocity G-buffer (createGBuffers.slang fragmentMain).  It stores
// screenPos_Current - screenPos_Last in [0, 1] screen space (y down), so prevUV = uv - velocity.
// temporalMain reads it UNCONDITIONALLY: the hybridDynamic arm uses it for reprojection, and the
// visibility-reuse gate needs it even when hybridDynamic == 0 (a moving instance is exactly the case
// hybridDynamic does not describe).  spatial never reads it.
[[vk::binding(ReSTIR_PTSet1BindingPoints::eVelocityImage, 1)]] RWTexture2D<float4> velocityImage;

// Visibility reuse: a pixel whose screen-space velocity is at or below this length is treated as
// "did not move".  The raster pass writes exactly 0 for a static camera + static instance, so the
// threshold only absorbs fp noise; it is ~1/400 of a 4096-wide pixel.
#define ReSTIR_PT_VisVelocityEps 1.0e-6f

// M3 pathLen of a reservoir (initial.slang writes D = hop + 1 into pathFlags bits 8-11).
uint ptPathLen(uint pathFlags) {
    return (pathFlags >> ReSTIR_PT_RcPathLenShift) & 0xFu;
}

// ---------------------------------------------------------------------------------------------
// Inverse-shift target p_hat_prev(T^-1(y_c)).
//
// Rebuilds the SOURCE pixel's receiver (geometry only, no RNG) and evaluates the previous frame's
// target of the canonical path there.  The caller handles the identity case (prevPixel == this
// pixel) with pPc = pC before calling this, so this function only runs for genuine cross-pixel (or
// shifted) reuse.
//
// TODO(debug): no technical MIS factor, see the file header.  TODO(debug): D>=4 and the
// camera-direct sentinel return 0 (no representable suffix shape), see the file header.
// ---------------------------------------------------------------------------------------------
float m3ReverseTarget(PTReservoir canonical, int2 prevPixel) {
    RayDesc srcRay = makeStaticPrimaryRayPT(uint2(prevPixel));
    CallablePayload srcSurf;
    srcSurf.randomSeed = canonical.rngState;  // never advances: the queries below consume no RNG
    srcSurf.outgoing = -srcRay.Direction;
    srcSurf.isExt = true;
    int srcMat = -1;
    // A failed source-receiver reconstruction means T^-1 is undefined => pPc = 0 (a legitimate
    // result, not an error branch).
    if (!traceSurfacePT(srcRay, srcSurf, srcMat))
        return 0.0f;

    const bool hasSecond = (canonical.pathFlags & ReSTIR_PT_RcHasSecond) != 0u;
    const uint pathLen = ptPathLen(canonical.pathFlags);

    if (hasSecond) {
        // Shape "camera -> x1 -> x2 non-emissive -> x3 emissive" (D == 3, the only suffix shape
        // initial stores: rcWi / rcRadiance / rcInstanceID = x2).
        const float3 dir1 = canonical.omega;
        const float3 dir2 = canonical.rcWi;
        const float len1Sq = dot(dir1, dir1);
        const float len2Sq = dot(dir2, dir2);
        if (!(len1Sq > 0.25f) || !(len2Sq > 0.25f)) return 0.0f;
        if (any(isnan(dir1)) || any(isinf(dir1)) || any(isnan(dir2)) || any(isinf(dir2))) return 0.0f;

        RayDesc ray1;
        ray1.Origin = srcSurf.hitPos + 1e-3f * dir1;
        ray1.Direction = dir1;
        ray1.TMin = 0.001f;
        ray1.TMax = INFINITE;
        CallablePayload hit1;
        hit1.randomSeed = canonical.rngState;
        hit1.outgoing = -dir1;
        hit1.isExt = true;
        int hit1Mat = -1;
        // The source domain must have the SAME path shape: a light hit or a miss on the first hop
        // means y_c is outside T(supp) and the target is 0.
        if (!traceSurfacePT(ray1, hit1, hit1Mat)) return 0.0f;
        if (any(hit1.material.emissive > float3(0.0f))) return 0.0f;

        RayDesc ray2;
        ray2.Origin = hit1.hitPos + 1e-3f * dir2;
        ray2.Direction = dir2;
        ray2.TMin = 0.001f;
        ray2.TMax = INFINITE;
        CallablePayload hit2;
        hit2.randomSeed = canonical.rngState;
        hit2.outgoing = -dir2;
        hit2.isExt = true;
        int hit2Mat = -1;
        if (!traceSurfacePT(ray2, hit2, hit2Mat)) return 0.0f;
        const float3 le2 = hit2.material.emissive * pushConst.rcLeScale;  // test-only probe, 1.0 in production
        if (!any(le2 > float3(0.0f))) return 0.0f;

        const float cos1 = dot(srcSurf.hitNormal, dir1);
        const float cos2 = dot(hit1.hitNormal, dir2);
        if (!(cos1 > 0.0f) || !(cos2 > 0.0f)) return 0.0f;

        const float3 bsdf1 = getBSDF(srcSurf.material, dir1, srcSurf.hitNormal, srcSurf.outgoing,
                                     srcSurf.TBN, true);
        const float3 bsdf2 = getBSDF(hit1.material, dir2, hit1.hitNormal, -dir1, hit1.TBN, true);
        // Multiplication order identical to initial's forward route (D == 3): bsdf1*cos1*bsdf2*cos2*Le.
        const float3 f = bsdf1 * cos1 * bsdf2 * cos2 * le2;
        const float p = luminancePT(f);
        return isfinite(p) && p > 0.0f ? p : 0.0f;
    }

    if (pathLen == 2) {
        // Shape "camera -> x1 -> x2 emissive" (direct): trace the stored omega from the SOURCE
        // receiver.  The direct light vertex does NOT take rcLeScale (only the second-segment
        // Le(x3) does, see initial.slang), so the reverse target must not apply it either.
        const float3 dir = canonical.omega;
        const float lenSq = dot(dir, dir);
        if (!(lenSq > 0.25f) || any(isnan(dir)) || any(isinf(dir))) return 0.0f;

        RayDesc ray;
        ray.Origin = srcSurf.hitPos + 1e-3f * dir;
        ray.Direction = dir;
        ray.TMin = 0.001f;
        ray.TMax = INFINITE;
        CallablePayload hit;
        hit.randomSeed = canonical.rngState;
        hit.outgoing = -dir;
        hit.isExt = true;
        int hitMat = -1;
        // A miss or a non-emissive hit means y_c has no counterpart in the source domain.
        if (!traceSurfacePT(ray, hit, hitMat)) return 0.0f;
        if (!any(hit.material.emissive > float3(0.0f))) return 0.0f;

        const float cos1 = dot(srcSurf.hitNormal, dir);
        if (!(cos1 > 0.0f)) return 0.0f;
        const float3 bsdf = getBSDF(srcSurf.material, dir, srcSurf.hitNormal, srcSurf.outgoing,
                                    srcSurf.TBN, true);
        const float p = luminancePT(bsdf * cos1 * hit.material.emissive);
        return isfinite(p) && p > 0.0f ? p : 0.0f;
    }

    // pathLen == 1 (camera-direct sentinel, omega = 0) or pathLen >= 4 (no stored suffix shape).
    // TODO(debug): see the file header.
    return 0.0f;
}

// ---------------------------------------------------------------------------------------------
// M5 hybrid shift (GRIS §7.4 / CN §6.6), TEMPORAL side.  Both helpers are only reached when
// pushConst.hybridShift != 0; with hybridShift == 0 the legacy direction-identity code below runs
// unchanged (byte-identical requirement of the 4096-frame / 16-frame legacy dumps).
//
// THE EVALUATION ITSELF LIVES IN ReSTIR_PT_common.slang's evalPathTarget(): it replays the base
// path's prefix from previous.initRandomSeed with a LOCAL seed copy (no global RNG draw), reconnects
// at previous.rcId, re-evaluates the BSDF at y_k with the new incoming direction, and then either
// copies the stored (omega_k, L_k) suffix (static, allowSuffixReplay = false) or replays the suffix
// from suffixSeed (dynamic, allowSuffixReplay = true).  Nothing here duplicates that math.
//
// THREE shift classes, dispatched on rcId (STATIC branch, hybridDynamic == 0):
//   1. BSDF-VERTEX reconnection -- rcId != 0xFF && rcId != D:
//        k = rcId (2 today) is the minimum connectable BSDF vertex, and J = Eq 52 with n_k = that
//        vertex's normal (eq52StaticJ below).  A degenerate Eq 52 (signed cosine <= 0, d_min,
//        non-finite, no x_k) is a REJECT (w = 0), never a clamp -- and never the old [JMin, JMax]
//        window: that window was a placeholder for J = previous.rcJ, the BASE-side Eq 6.15 term
//        cos(theta^x_k)/|x_k - x_{k-1}|^2, a 1/m^2 area term (wrong dimension here).  The window
//        still gates the DYNAMIC arm and the legacy / spatial arms, which keep rcJ.
//   2. LIGHT-ENDPOINT reconnection -- rcId == D:
//        the light vertex x_D IS the reconnection point (D == 2 always; D >= 3 when no BSDF vertex
//        is connectable).  x_k = previous.rcCached, n_k = previous.rcNormal (light outward normal),
//        Le = previous.rcRadiance, no suffix; target = bsdf(y_1 -> x_k) * |cos| * Le * m_t with
//        BOTH pdfs re-evaluated on the new connection (common.slang's evalPathTargetLightEndpoint),
//        and J = Eq 52 with n_k = the light normal (eq52StaticJLightEndpoint).  If the light point
//        is not representable / the connection fails (d_min, signed cosine, occlusion), the
//        candidate falls back to class 3 (J = 1) instead of being dropped.
//   3. DIRECTION-IDENTITY -- rcId == 0xFF (fallback class, J = 1 exactly):
//        the reused variable is the world direction, so J = 1 and the target is
//        common.slang's evalPathTargetDirectionIdentity.  It has its own target, so MIS must treat
//        it as a candidate -- it is not a compensation.  It used to be the default for every D = 2
//        sample; now it only serves the cases where class 2 is not representable.  If it also fails
//        the candidate contributes nothing (w = 0).
// The prefix is PSS (J = 1) and the static suffix contributes no Jacobian.  PSS's Eq 6.16-6.18
// per-segment pdf ratios apply to the DYNAMIC branch (replayed suffix) and are not formed here:
// the reservoir stores no per-hop pdf product (initial writes only the sampled path, not the
// product), so JpssDbg is -1 = "not available", never a guessed value.
// TODO(debug): J 缺 pdf 比 -- the full reconnection Jacobian is J_geom * (p^y_{k-1}/p^x_{k-1}) *
// (p^y_k/p^x_k); with only the geometric factor the candidate weight is off by that ratio (visible
// as a scale / fireflies of w_prev, not as an invalid sample).  First check col9 W and col19
// Jsel/col21 m_c on the 16-frame smoke; cols 33-36 now carry the J forensics (rcMatIdx / Jcode /
// Jeq52 / Jpss).
// TODO(debug): roughness is only isDeltaMaterial() (Conductor/Dielectric), not the paper's
// alpha_min(lobe); a smooth-but-not-delta material reconnects with a near-singular density ratio.
// First check: J / pCur distribution on a rough-vs-smooth fixture (common.slang:747 is the predicate).
// TODO(debug): the lobe tags rcLobeKm1 / rcLobeK are always 0 (sampleLobe_PT never picks a lobe,
// common.slang:296), so "copy l_{k-1}, fail when y_{k-1} has no such lobe" (CN Eq 6.12) is vacuous.
// TODO(debug): DYNAMIC AS -- with hybridDynamic = 1 only the suffix RNG is replayed; x_k's position /
// normal still come from THIS frame's TLAS reconstruction (common.slang:872).  A moving instance
// therefore shifts to a vertex that no longer matches the base path (no per-instance transform).
// First check: veach-ajar-dynamic with/without hybridDynamic.
// ---------------------------------------------------------------------------------------------
// Eq 52 (path-space reconnection), STATIC branch with a connectable vertex.  The branch connects the
// current receiver y_1 to the previous frame's stored reconnection vertex x_k, so the shift maps the
// source pixel's solid-angle measure onto this pixel's.  With a STATIC suffix that is a pure geometry
// map, and its Jacobian is
//   J_static = |cos(theta^y_k) / cos(theta^x_k)| * |x_k - x_{k-1}|^2 / |x_k - y_{k-1}|^2,
// where y_{k-1} = y_1 = this frame's receiver (surface.hitPos, k = 2 today: the only reachable rcId),
// x_{k-1} = previous.hitPos (the base receiver that generated x_k) and x_k / n_k = the stored
// reconnection vertex position / normal.  Both cosines are SIGNED and must be > 0, otherwise the two
// segments are not on the same side of n_k and the shift is undefined => return 0 (the caller then
// rejects the candidate with w = 0; never clamp).
//
// Eq 6.15's rcJ is retained ONLY for the dynamic / legacy arms: it is the base-side half of the PSS
// Jacobian, not the path-space one, so applying it to a static path-space reconnection leaves the
// candidate weight off by a 1/m^2 scale.
// ---------------------------------------------------------------------------------------------
float eq52StaticJ(PTReservoir previous, CallablePayload surface) {
    float3 xkPos = float3(0.0f);
    if (!reconstructVertexPosition(previous.rcInstanceID, previous.rcPrimIndex, previous.rcBary, xkPos))
        return 0.0f;
    // Same normal convention / fallback as evalPathTargetStatic (common.slang:646-653): the traced
    // rcNormal faces back toward x_{k-1}; a zero stored normal falls back to the geometric one.
    float3 xkNormal = previous.rcNormal;
    if (!(dot(xkNormal, xkNormal) > 0.5f)) {
        float3 geoPos = float3(0.0f);
        float3 geoNormal = float3(0.0f);
        if (!reconstructVertex(previous.rcInstanceID, previous.rcPrimIndex, previous.rcBary, geoPos, geoNormal))
            return 0.0f;
        xkNormal = geoNormal;
    }
    xkNormal = normalize(xkNormal);
    // d_min guard (paper 5.3 / Eq 6.10), the same floor the spatial pass and depth3RouteB apply: a
    // near-degenerate reconnection makes Eq 52 unbounded, so the candidate is rejected (w = 0),
    // never clamped.  eq52Jacobian only guards its own 1e-8 singularity, not the DMin floor.
    const float3 toCur  = xkPos - surface.hitPos;
    const float3 toBase = xkPos - previous.hitPos;
    const float  dMin2  = ReSTIR_PT_DMin * ReSTIR_PT_DMin;
    if (!(dot(toCur, toCur) >= dMin2) || !(dot(toBase, toBase) >= dMin2))
        return 0.0f;
    float cos2y, cos2x;
    const float J = eq52Jacobian(surface.hitPos, previous.hitPos, xkPos, xkNormal, cos2y, cos2x);
    if (!(cos2y > 0.0f) || !(cos2x > 0.0f))
        return 0.0f;
    // Both cosines are > 0 here, so eq52Jacobian's signed ratio is already the |cos^y/cos^x| ratio.
    return (isfinite(J) && J > 0.0f) ? abs(J) : 0.0f;
}

// Eq 52 for the LIGHT-ENDPOINT class (rcId == D).  x_k is NOT reconstructable from
// (instance, primitive, bary) -- an NEE area sample has no triangle -- so it comes from
// PTReservoir.rcCached and the light outward normal from rcNormal.  x_{k-1} = previous.hitPos is
// exact for D == 2 only (x1 is the base receiver that generated the light point); evalPathTarget-
// LightEndpoint is likewise restricted to D == 2, and D >= 3 falls back to direction identity.
// Same guards/sign convention as eq52StaticJ (d_min floor, SIGNED cosines, abs ratio, no clamp).
//
// MEASURE: SOLID ANGLE + J = Eq 52, matching initialMain's pSource = pLightSa.  The area-measure
// alternative (same light point => J = 1) would need pSource = p_light_area and target = f*G*Le;
// do not mix the two.  rcJ (the base-side Eq 6.15 cos/|x_k-x_{k-1}|^2 term) is NOT a shift Jacobian
// and is never used as one on this (or any static) branch -- the old j0 arm stays deleted.
float eq52StaticJLightEndpoint(PTReservoir previous, CallablePayload surface) {
    const float3 xkPos = previous.rcCached;
    if (!(dot(xkPos, xkPos) >= 1e-12f))
        return 0.0f;  // x_k not stored
    float3 xkNormal = previous.rcNormal;
    if (!(dot(xkNormal, xkNormal) > 0.5f))
        return 0.0f;  // light normal not stored: never guess
    xkNormal = normalize(xkNormal);
    const float3 toCur  = xkPos - surface.hitPos;
    const float3 toBase = xkPos - previous.hitPos;
    const float  dMin2  = ReSTIR_PT_DMin * ReSTIR_PT_DMin;
    if (!(dot(toCur, toCur) >= dMin2) || !(dot(toBase, toBase) >= dMin2))
        return 0.0f;  // d_min (Eq 6.10): undefined, never clamped
    float cos2y, cos2x;
    const float J = eq52Jacobian(surface.hitPos, previous.hitPos, xkPos, xkNormal, cos2y, cos2x);
    if (!(cos2y > 0.0f) || !(cos2x > 0.0f))
        return 0.0f;  // signed-cosine reject: the two segments are not on the light's emitting side
    return (isfinite(J) && J > 0.0f) ? abs(J) : 0.0f;  // 0 = degenerate => fallback, not a clamp
}

bool m3HybridCandidate(CallablePayload surface, PTReservoir previous, float2 pixelVelocity, out float3 f,
                       out float pHat, out float J, out float jEq52, out bool visSkipped, out bool visTested) {
    // RESTIR_PT_VISIBILITY_REUSE instrumentation: reported to the caller (temporalMain owns the
    // `dbg` local and writes it back once at the end, so a direct debugBuffer write here would be
    // clobbered).  visSkipped / visTested come from the connection-visibility branch of the FIRST
    // shift evaluation only.
    visSkipped = false;
    visTested  = false;
    const uint rcId = (previous.pathFlags >> ReSTIR_PT_RcIdShift) & 0xFFu;
    const uint D    = (previous.pathFlags >> ReSTIR_PT_RcPathLenShift) & 0xFu;
    const bool staticBranch = (pushConst.hybridDynamic == 0);
    const uint maxLen = uint(pushConst.maxPathLength);

    // ---- RESTIR_PT_VISIBILITY_REUSE read gate (see the file header; BIASED perf option, default 0).
    // The scene is static only when the host says so (sceneDynamic == 0), THIS pixel's velocity is ~0
    // and the receiver is the same world point.  hybridDynamic is deliberately NOT used: it only says
    // "suffix replay", so a moving scene running with hybridDynamic == 0 is not static.
    // Conservative by construction: only the UNSHIFTED static sample whose reconnection vertex is x_2
    // -- so there is NO prefix replay to drift -- may skip the connection visibility ray.  Everything
    // else (any shift, vis == 0, D != 2 light endpoint, rcId > 2) keeps tracing the ray as before.
    const bool sceneStatic = (pushConst.sceneDynamic == 0);
    const bool pixelStatic = !any(isnan(pixelVelocity)) && !any(isinf(pixelVelocity))
                             && dot(pixelVelocity, pixelVelocity)
                                    <= ReSTIR_PT_VisVelocityEps * ReSTIR_PT_VisVelocityEps;
    // World point identity: the exact form of |previous.hitPos - surface.hitPos| <= 1e-4*(1+|p|)
    // (bit equality is STRICTER than the tolerance, so it cannot admit a moved receiver).
    const bool sameWorldPoint = all(surface.hitPos == previous.hitPos);
    bool skipVis = false;
    if (pushConst.visReuse == 1 && sceneStatic && pixelStatic && previous.vis == 1u && sameWorldPoint) {
        if (rcId == 2u && D >= 3u) {
            // BSDF-VERTEX class: geometry key = (instance, primitive, bary) of the stored x_2.
            // No second key exists in the temporal pass, so this is the documented degradation of
            // "key match" to "same pixel + static".
            skipVis = previous.rcInstanceID != 0xFFFFFFFFu && previous.rcPrimIndex != 0xFFFFFFFFu;
        } else if (rcId == D && D == 2u) {
            // LIGHT-ENDPOINT class: x_k is the light vertex carried in rcCached (world position), so
            // the key is always representable; require it and the light normal to be stored.
            skipVis = dot(previous.rcCached, previous.rcCached) >= 1e-12f
                      && dot(previous.rcNormal, previous.rcNormal) > 0.5f;
        }
    }

    // ---- forward shift p_cur = p_hat_cur(previous.sample), dispatched by SHIFT CLASS -------------
    PTPathEval ev;
    jEq52 = 0.0f;
    J     = 1.0f;
    bool jOk = false;
    if (!staticBranch) {
        // DYNAMIC arm (suffix replayed): out of scope for this round.  J keeps the base-side Eq 6.15
        // rcJ and the [JMin, JMax] placeholder window still gates it (a 1/m^2 value; never clamp).
        ev   = evalPathTarget(surface, previous, maxLen, true);
        J    = (isfinite(previous.rcJ) && previous.rcJ > 0.0f) ? previous.rcJ : 1.0f;
        jOk  = isfinite(J) && J >= ReSTIR_PT_JMin && J <= ReSTIR_PT_JMax;
    } else if (rcId == ReSTIR_PT_RcIdNone) {
        // 3. DIRECTION-IDENTITY fallback class: the world direction is the reused variable, J = 1.
        ev  = evalPathTargetDirectionIdentity(surface, previous, maxLen);
        J   = 1.0f;
        jOk = isfinite(J) && J > 0.0f;
    } else if (rcId == D) {
        // 2. LIGHT-ENDPOINT reconnection: x_k = previous.rcCached (light vertex), J = Eq 52 with
        // n_k = the light outward normal.  A failure of this class (light point not representable,
        // d_min, signed cosine, occlusion, non-finite J) falls back to class 3 (J = 1); it is NOT a
        // clamp and NOT a dropped candidate by itself.
        ev    = evalPathTargetLightEndpoint(surface, previous, maxLen, skipVis);
        // RESTIR_PT_VISIBILITY_REUSE hit-rate instrumentation (set at the ray branch itself).
        visSkipped = ev.visRaySkipped;
        visTested  = ev.visRayTested;
        jEq52 = eq52StaticJLightEndpoint(previous, surface);
        J     = jEq52;
        if (!ev.valid || !(J > 0.0f) || !isfinite(J)) {
            ev    = evalPathTargetDirectionIdentity(surface, previous, maxLen);
            J     = 1.0f;
            jEq52 = 0.0f;  // "Eq 52 not used": the column must not claim a light-endpoint J
        }
        jOk = isfinite(J) && J > 0.0f;
    } else {
        // 1. BSDF-VERTEX reconnection (k = rcId, 2 today): unchanged.  Eq 52 path-space Jacobian
        // (dimensionless); 0 = degenerate => w = 0, never a clamp and never the [JMin, JMax] window
        // (that window was calibrated for the 1/m^2 rcJ and threw legitimate Eq 52 candidates out).
        ev    = evalPathTarget(surface, previous, maxLen, false, skipVis);
        // RESTIR_PT_VISIBILITY_REUSE hit-rate instrumentation (set at the ray branch itself).
        visSkipped = ev.visRaySkipped;
        visTested  = ev.visRayTested;
        jEq52 = eq52StaticJ(previous, surface);
        J     = jEq52;
        jOk   = isfinite(J) && J > 0.0f;
    }
    f    = ev.valid ? ev.f : float3(0.0f);
    pHat = ev.valid ? ev.pHat : 0.0f;
    if (!isfinite(pHat) || pHat < 0.0f)
        pHat = 0.0f;
    // An invalid shift makes the candidate contribute nothing (w_prev = 0); M is still accumulated
    // and the merge is never skipped by the caller.
    return ev.valid && pHat > 0.0f && jOk;
}

// Inverse direction-identity target p_hat_prev(T^-1(y_c)): the canonical sample's own direction
// traced from the SOURCE pixel's receiver.  J = 1 (the direction is a copied variable), so the
// target has the same f = bsdf * |cos| * Le * m_t form as the forward helper -- including the
// technical MIS factor m_t, which the legacy m3ReverseTarget does not form (that arm stays untouched:
// it is the hybridShift == 0 path and must remain byte-identical).
float directionIdentityReverseTarget(CallablePayload srcSurf, PTReservoir canonical) {
    const float3 dir = canonical.omega;
    if (dot(dir, dir) < 0.5f || any(isnan(dir)) || any(isinf(dir)))
        return 0.0f;  // camera-direct sentinel: no direction to shift
    RayDesc ray;
    ray.Origin    = srcSurf.hitPos + 1e-3f * dir;
    ray.Direction = dir;
    ray.TMin      = 0.001f;
    ray.TMax      = INFINITE;
    CallablePayload hit;
    hit.randomSeed = canonical.rngState;
    hit.outgoing   = -dir;
    hit.isExt      = true;
    int hitMat = -1;
    if (!traceSurfacePT(ray, hit, hitMat))
        return 0.0f;
    const float3 le = hit.material.emissive;
    if (!any(le > float3(0.0f)))
        return 0.0f;
    const float cos1 = dot(srcSurf.hitNormal, dir);
    if (!(cos1 > 0.0f))
        return 0.0f;
    float mT, pBsdf, pLight;
    if (!directionIdentityMt(canonical, srcSurf, dir, hit.hitPos, mT, pBsdf, pLight))
        return 0.0f;
    const float3 f = getBSDF(srcSurf.material, dir, srcSurf.hitNormal, srcSurf.outgoing, srcSurf.TBN,
                             true) * abs(cos1) * le * mT;
    const float p = luminancePT(f);
    return isfinite(p) && p > 0.0f ? p : 0.0f;
}

// Symmetric hybrid call for the canonical MIS share: p_hat_prev(T^-1(y_c)), i.e. the canonical
// sample evaluated at the SOURCE pixel's receiver (the previous frame's domain).  Same structure as
// m3ReverseTarget above, but the reverse target is evalPathTarget() itself, so both sides of
// m_c = pC / (pC + c*pPc) use the same target function and the same reconnection vertex.  The two
// exceptions are the non-BSDF classes: rcId == 0xFF (direction identity, J = 1) and rcId == D
// (light endpoint, x_k = canonical.rcCached, reverse-evaluated at the source receiver).
float m3ReverseTargetHybrid(PTReservoir canonical, int2 prevPixel) {
    RayDesc srcRay = makeStaticPrimaryRayPT(uint2(prevPixel));
    CallablePayload srcSurf;
    srcSurf.randomSeed = canonical.rngState;  // never advances: evalPathTarget uses a local copy
    srcSurf.outgoing = -srcRay.Direction;
    srcSurf.isExt = true;
    int srcMat = -1;
    if (!traceSurfacePT(srcRay, srcSurf, srcMat))
        return 0.0f;
    const uint rcId = (canonical.pathFlags >> ReSTIR_PT_RcIdShift) & 0xFFu;
    const uint D    = (canonical.pathFlags >> ReSTIR_PT_RcPathLenShift) & 0xFu;
    const uint maxLen = uint(pushConst.maxPathLength);
    if (pushConst.hybridDynamic == 0) {
        if (rcId == ReSTIR_PT_RcIdNone)
            return directionIdentityReverseTarget(srcSurf, canonical);
        if (rcId == D) {
            // 2. LIGHT-ENDPOINT: the reverse side MUST use the same shift class as the forward side,
            // otherwise the D = 2 MIS share is wrong (not just the carry): reconnect the canonical's
            // stored light point x_k = canonical.rcCached at the SOURCE receiver and re-evaluate the
            // new segment there (J is not needed here: this is a target evaluation p_hat_prev).
            const PTPathEval le = evalPathTargetLightEndpoint(srcSurf, canonical, maxLen);
            if (le.valid && isfinite(le.pHat) && le.pHat > 0.0f)
                return le.pHat;
            // The connection is not representable at the source domain either: same class-3 fallback
            // the forward side applies (J = 1).
            return directionIdentityReverseTarget(srcSurf, canonical);
        }
    }
    const PTPathEval ev = evalPathTarget(srcSurf, canonical, maxLen, false);
    if (!ev.valid || !isfinite(ev.pHat) || ev.pHat < 0.0f)
        return 0.0f;
    return ev.pHat;
}

// ---------------------------------------------------------------------------------------------
// depth3 route B (DEPTH3_CONTRACT §7), kept for the FORWARD evaluation of the reused candidate.
// Reconnect the stored x2 to THIS frame's receiver y1 and put the shift Jacobian into the weight.
// J = cos2y*|x2-x1_base|^2 / (cos2x*|x2-y1|^2), both cosines SIGNED (never abs); this form -- the
// SOURCE distance squared on top -- is the one a finite-difference test of the shift mapping
// reproduces to 1e-8 (build/logs/restir_pt/j_fd_check.py, three geometries); the inverted ratio is
// off by 18-107% and must not be used.  x1_base = previous.hitPos (each pixel writes its own x1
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
    // d_min / delta-lobe guard (paper 5.3): the shift is undefined there, so the replay fallback is
    // used (counted as failReplay at the call site) instead of dropping the candidate.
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
    // Defaults: the canonical keeps the full share and no reverse evaluation ran.  Only a merge
    // writes the real m_c / pPc below.
    dbg.mC = 1.0f;
    dbg.pPc = 0.0f;
    dbg.merged = 0u;
    dbg.acceptSave = 0u;
    dbg.attemptSave = 0u;
    dbg.reprojOkSave = 0u;
    dbg.receiverSave = 0u;
    dbg.crossAttemptSave = 0u;
    dbg.crossHitSave = 0u;
    // depth3 support observability (dump col 18): did THIS frame's canonical sample reach a second
    // segment (x2 non-emissive, x3 emissive)?  The flag is produced by initial and travels in
    // pathFlags, so the temporal pass only has to read it -- no extra ray, no seed drift.
    dbg.hit2Save = (canonical.pathFlags & ReSTIR_PT_RcHasSecond) != 0u ? 1u : 0u;
    dbg.hit2Frames += dbg.hit2Save;
    dbg.jSaveBits = 0u;
    // J-forensics (dump cols 33-36): per-frame, 0 = "not applicable".  Only the static hybrid branch
    // below overwrites them, so a hybrid=0 / hybridDynamic=1 / no-candidate frame stays 0.
    dbg.rcMatIdxDbg = 0.0f;
    dbg.JcodeDbg = 0.0f;
    dbg.Jeq52Dbg = 0.0f;
    dbg.JpssDbg = 0.0f;

    PTReservoir merged = canonical;
    float mPrev = 0.0f;
    float pHatCurPrev = 0.0f;
    float pPrevMapped = 0.0f;
    // p_hat_prev(T^-1(y_c)): the previous frame's target of THIS frame's canonical sample, evaluated
    // after shifting it back into the source pixel's domain.  Not a reservoir field.
    float pPc = 0.0f;

    // frameIndex 0 has no history (the ping-pong buffers are uninitialised); a background pixel has
    // no receiver x1 to re-trace from.  Both are geometry/timing facts, not sample-content facts.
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

    // MA4 reprojection: source pixel = velocity reprojection (hybridDynamic == 1, Step 1) or the
    // prevViewProj fallback (hybridDynamic == 0, the byte-identical legacy path).  Row-vector
    // convention (`mul(float4(world, 1), M)`) is the one every pass in this renderer uses.
    //
    // TODO(dynamic-as): the velocity arm reconstructs the previous path from the CURRENT TLAS, so a
    // moving / deforming instance's reused receiver is not the previous frame's.  The switch is a
    // preview of the dynamic data flow, not an unbiased estimator, until Step 3 lands.
    const SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    const float2 imageSize = float2(float(pushConst.screenWidth), float(pushConst.screenHeight));
    // Visibility-reuse dynamic gate: THIS pixel's velocity is needed in every configuration, not
    // only on the hybridDynamic reprojection arm below.  The read has no side effect and feeds only
    // m3HybridCandidate's skipVis predicate, which requires visReuse == 1 (visMode A), so the
    // visReuse == 0 values (and their baselines) are untouched.
    const int2   pixelTexel          = int2(threadIndex);
    const float2 pixelVelocity       = velocityImage[pixelTexel].xy;
    bool reprojectionOk = false;
    // True when prevPixel came from the velocity G-buffer.  The cross-pixel GUARD below exists to
    // reject an *arbitrary* source pixel (the REPROJ_OFFSET probe); a velocity pixel is the camera
    // reprojection of THIS surface point, i.e. exactly what the guard asks for, so the dynamic arm
    // must not be discarded by it.  hybridDynamic == 0 leaves the flag false -> guard unchanged.
    bool velocityReprojected = false;
    int2 prevPixel = int2(0, 0);

    if (pushConst.hybridDynamic != 0) {
        // Step 1 convention: velocity = screenPos_Current - screenPos_Last ([0,1], y down), so the
        // previous frame's uv is currentUV - velocity (same read as ReSTIR_GI2_temporal.slang).
        const int2   texel    = pixelTexel;
        const float2 velocity = pixelVelocity;
        const float2 currentUV = (float2(threadIndex) + 0.5f) / imageSize;
        const bool velocityUsable = !any(isnan(velocity)) && !any(isinf(velocity))
                                    && (dot(velocity, velocity) > 0.0f);
        if (!velocityUsable) {
            // Zero / non-finite velocity carries no reprojection information (static camera or an
            // untouched pixel): fall back to the prevViewProj pixel below.
            dbg.reprojFailDegenerateFrames += 1u;
        }
        else {
            const float2 prevUV = currentUV - velocity;
            if (all(prevUV >= 0.0f) && all(prevUV < 1.0f)) {
                prevPixel = int2(prevUV * imageSize);
                if (prevPixel.x >= 0 && prevPixel.y >= 0 && prevPixel.x < pushConst.screenWidth
                    && prevPixel.y < pushConst.screenHeight) {
                    reprojectionOk = true;
                    velocityReprojected = true;
                }
                else {
                    dbg.reprojFailBoundsFrames += 1u;
                }
            }
            else {
                dbg.reprojFailBoundsFrames += 1u;
            }
        }
    }

    if (!reprojectionOk) {
        const float4 prevClip = mul(float4(surface.hitPos, 1.0f), sceneInfo.prevViewProjMatrix);
        if (any(isnan(prevClip)) || any(isinf(prevClip)) || prevClip.w <= 0.0f) {
            dbg.reprojFailDegenerateFrames += 1u;
        }
        else {
            const float2 ndc = prevClip.xy / prevClip.w;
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
            // Step 1 exception: the velocity G-buffer pixel IS the camera reprojection of this surface
            // point (hybridDynamic == 1), so rejecting it would make the dynamic switch a no-op.  The
            // arm remains biased for moving geometry (TODO(dynamic-as): no previous-frame AS).
            if (crossPixel && pushConst.allowCrossPixel == 0 && !velocityReprojected) {
                dbg.crossGuardFrames += 1u;
                previous.pHat = 0.0f;
                previous.weightSum = 0.0f;
            }
            // Empty cross-pixel source: fall back to this pixel's own previous reservoir.  The
            // fallback keeps the history chain alive; the reused direction is still the one this
            // pixel generated, so the sample and its p_source remain a matched pair.  The deposit
            // weight must NOT be raised to compensate (a full-weight deposit while the carry is live
            // has total gain sum_k m_prev^k = 1/(1-m_prev) = 1+c, i.e. a (1+c)x double count).
            if (crossPixel && (previous.pHat <= 0.0f || previous.weightSum <= 0.0f)) {
                dbg.fallbackFrames += 1u;  // empty cross source -> this pixel's own history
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

            // STEP 1 (structural, hard-coded): an empty previous reservoir is NOT merged.  There is
            // no sample to resample, so there is nothing to weight; see the file header.  The
            // canonical reservoir is written back untouched (M = 1, weightSum from initial).
            const bool previousHasSample = (previous.weightSum > 0.0f) && (previous.pHat > 0.0f);
            if (!previousHasSample) {
                // dbg.mC = 1 / dbg.pPc = 0 are already set above; nothing is carried.
                dbg.candidateInvalidFrames += 1u;
            }
            else {
                const float c = min(previous.M, float(pushConst.mCap));
                const float pC = canonical.pHat;
                pPrevMapped = previous.pHat;  // P_prev: the previous frame's target of the reused sample

                // ---- STEP 3: inverse shift p_pc = p_hat_prev(T^-1(y_c)) ------------------------
                // The source receiver is rebuilt from prevPixel's own primary ray, never from
                // previous.hitPos / previous.matIdx.  Geometry only: no RNG is consumed.
                bool identityShift = all(prevPixel == int2(threadIndex));
                if (identityShift) {
                    // Self pixel: T is the identity and the receiver is bit-identical, so
                    // p_hat_prev(y_c) == p_hat_cur(y_c) exactly.  No re-trace.
                    pPc = pC;
                }
                else if (pushConst.hybridShift != 0) {
                    // M5: the symmetric hybrid call -- the canonical sample is evaluated at the
                    // SOURCE pixel's receiver (previous-frame domain), so pPc uses the same target
                    // function as the forward candidate evaluation.  The identity early-out above is
                    // kept: it is exact and avoids the ~1e-6 reconstruction drift on self pixels.
                    pPc = m3ReverseTargetHybrid(canonical, prevPixel);
                }
                else {
                    pPc = m3ReverseTarget(canonical, prevPixel);
                }
                // Diagnostic hygiene: dump col 22 must be finite and >= 0.
                if (!isfinite(pPc) || pPc < 0.0f)
                    pPc = 0.0f;
                dbg.pPc = pPc;

                // ---- STEP 2: forward evaluation p_cur = p_hat_cur(previous.omega) --------------
                // Unchanged from the M1-A / depth3 machinery: the reused world direction is re-traced
                // at THIS frame's receiver and its integrand / target are recomputed there.
                bool candidateHit = false;
                bool candidateIsDepth3 = false;  // the accepted candidate is a 2-vertex (indirect) path
                float rcJ = 0.0f;                // route B: the accepted candidate's Jacobian
                bool  usedReplay = false;        // S1b-2 (a): candidate came from the replay fallback
                float replayPdf = 1.0f;
                float3 fPrev = float3(0.0f);
                // M5 hybrid shift: m3HybridCandidate() selects the shift class from previous.pathFlags:
                // BSDF-vertex reconnection (Eq 52) / light-endpoint reconnection (Eq 52, n_k = light
                // normal) / direction identity (J = 1, rcId == 0xFF fallback).  All stay false/1 on
                // the legacy path.
                bool  candidateHybrid = false;
                float hybridJ = 1.0f;

                // MA1's A: the reprojected reservoir holds a reusable direction sample (generating pdf
                // > 0, unit-length world direction).  Camera-direct-emissive pixels store omega =
                // (0,0,0) and are rejected here (they have no direction to reuse).
                const float omegaLengthSq = dot(previous.omega, previous.omega);
                // M1-A diagnostic (RESTIR_PT_FORCE_INVALID, test only): pretend there is no reusable
                // direction at all so the w_prev = 0 path can be measured on its own.
                const bool forceInvalid = pushConst.forceInvalid != 0;
                const bool candidateValid = !forceInvalid && (previous.M > 0.0f) && (previous.pHat > 0.0f)
                                            && (previous.pSource > 0.0f) && !isnan(previous.pSource)
                                            && !isinf(previous.pSource) && !any(isnan(previous.omega))
                                            && !any(isinf(previous.omega)) && (omegaLengthSq > 0.25f)
                                            && (omegaLengthSq < 2.25f);
                if (candidateValid) {
                    dbg.attemptSave = 1u;
                    dbg.attemptFrames += 1u;
                    if (crossPixel)
                        dbg.crossAttemptSave = 1u;

                    if (pushConst.hybridShift != 0) {
                        // ---- M5 hybrid shift: dispatch inside m3HybridCandidate ---------------
                        // Connectable vertex: prefix replay + reconnection + suffix, inside
                        // ReSTIR_PT_common.slang (local RNG only).  rcId == 0xFF: direction identity
                        // (J = 1).  candidateHybrid marks the candidate as a shifted sample so that its
                        // rc* fields travel with it (T3) instead of being wiped by the D == 2 clean-up
                        // below, and so that w_prev gets the shift Jacobian.
                        candidateHybrid = true;
                        float jEq52 = 0.0f;
                        bool  visSkipped = false;  // RESTIR_PT_VISIBILITY_REUSE: ray skipped (cache hit)
                        bool  visTested  = false;  // RESTIR_PT_VISIBILITY_REUSE: ray traced (refresh)
                        candidateHit = m3HybridCandidate(surface, previous, pixelVelocity, fPrev, pHatCurPrev,
                                                         hybridJ, jEq52, visSkipped, visTested);
                        // Hit-rate counters live in the `dbg` local that temporalMain writes back once
                        // at the end; incrementing debugBuffer[] here would be overwritten.
                        if (visSkipped)
                            dbg.visHits += 1.0f;
                        else if (visTested)
                            dbg.visMisses += 1.0f;
                        candidateIsDepth3 = false;
                        // An undefined shift must contribute NOTHING: the Talbot weight below is
                        // m_prev * pCur * W_prev, so a leftover pCur would keep w_prev alive even
                        // though the candidate was rejected.  The candidate still occupies its slot
                        // (M is accumulated, the merge is not skipped).
                        if (!candidateHit) {
                            fPrev = float3(0.0f);
                            pHatCurPrev = 0.0f;
                        }
                        // keep the dump's J column defined for the hybrid arm (diagnostic only)
                        dbg.jSaveBits = asuint(hybridJ);
                        // J-forensics, STATIC branch only (hybridDynamic == 0).  The dynamic arm
                        // replays the suffix, so rcJ / Eq 52 / the pdf ratios do not describe it and
                        // the columns stay 0.  rcMatIdxDbg maps the "no vertex" sentinels to -1.
                        if (pushConst.hybridDynamic == 0) {
                            int rcMat = previous.rcMatIdx;
                            if (rcMat < 0 || rcMat == int(ReSTIR_PT_RcIdNone))
                                rcMat = -1;
                            dbg.rcMatIdxDbg = float(rcMat);
                            dbg.JcodeDbg = hybridJ;   // the J actually multiplied into w_prev
                            dbg.Jeq52Dbg = jEq52;
                            // PSS pdf-ratio product (p^y_{k-1}/p^x_{k-1})*(p^y_k/p^x_k): NOT
                            // AVAILABLE.  initial stores no per-hop pdf product (only the sampled
                            // path + rcLightPdf of the copied last segment), and evalPathTarget's
                            // static branch only builds the SHIFTED path's pdfProd -- there is no
                            // base-side per-segment density to divide by.  -1 = "cannot compute",
                            // never a fabricated 1.
                            dbg.JpssDbg = -1.0f;
                        }
                    }
                    else {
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
                        // depth3 route A: the x1 -> omega1 -> x2 segment landed on an ordinary
                        // surface, so the reused sample may be a 2-vertex path.  Re-trace its SUFFIX
                        // direction from THIS frame's x2: the anchor moved (x1 is rebuilt every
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
                                    // the path from the current receiver with the stored root seed.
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
                    }  // end legacy (hybridShift == 0) candidate evaluation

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

                // ---- STEP 4: Talbot weights ---------------------------------------------------
                // m_prev = c * pP / (pCur + c * pP).  The confidence c is in the target of the
                // candidate (Eq 4.7).  pCur == 0 (no sample) gives m_prev = 1, but then
                // w_prev = m_prev * pCur * W_prev = 0: the empty candidate contributes no energy.
                const float numerator = c * pPrevMapped;
                const float denominator = pHatCurPrev + numerator;
                if (denominator > 0.0f && pPrevMapped > 0.0f) {
                    mPrev = clamp(numerator / denominator, 0.0f, 1.0f);
                }
                else {
                    mPrev = 0.0f;
                }
                // B1 statistics range (M1_CONTRACT §4.1): a merge frame whose candidate produced a
                // sample, i.e. M_prev>0 && pHat_prev>0 && P_cur>0.  ("merged" in the dump log = this.)
                if (candidateHit && pPrevMapped > 0.0f && denominator > 0.0f)
                    dbg.merged = 1u;

                // B1 SELF CHECK (M1_CONTRACT §4, static self-pixel only).  The identity at a static
                // self pixel whose premise holds (P_prev == P_cur) is m_prev == c/(1+c).  Only check
                // when that premise actually holds (cross-frame sample changes break it by design),
                // and never under RESTIR_PT_MIS_FORCE: that test-only probe overwrites m_prev after
                // this block, which invalidates the next frame's premise by design, so the check is
                // DISABLED rather than failing.
                const float premise = abs(pHatCurPrev - pPrevMapped);
                if (!crossPixel && candidateHit && pushConst.misForce == 0
                    && premise <= 1e-6f * max(1.0f, abs(pPrevMapped))) {
                    const float expected = c / (1.0f + c);
                    const float diff = abs(mPrev - expected);
                    if (diff > 1e-6f)
                        dbg.violations += 1u;
                    dbg.maxDiffBits = max(dbg.maxDiffBits, asuint(diff));
                }

                // Test-only MIS extremes (RESTIR_PT_MIS_FORCE): 1 = canonical only, 2 = candidate only
                // (where a candidate produced a sample).  Never a production default.
                if (pushConst.misForce == 1) mPrev = 0.0f;
                else if (pushConst.misForce == 2 && candidateHit) mPrev = 1.0f;
                else if (pushConst.misForce == 3 && candidateHit) mPrev = 0.5f;  // E3: fixed 50/50, no sample freeze

                // Canonical MIS share.  mcReverse == 1 (default) evaluates the canonical at its own y:
                // m_c = p_c / (p_c + c * p_pc).  p_c == 0 => m_c = 1.  mcReverse == 0 is the old
                // A/B arm m_c = 1 - m_prev, which is exact only when p_hat_prev(y_c) == p_hat_cur(y_p).
                float mC = 1.0f;
                if (pushConst.mcReverse != 0) {
                    const float denom = pC + c * pPc;
                    // The share is in (0,1] by construction; the clamp only absorbs the single-ulp
                    // overshoot the GPU division can produce when c*pPc is negligible against pC.
                    mC = (pC > 0.0f && denom > 0.0f) ? clamp(pC / denom, 0.0f, 1.0f) : 1.0f;
                }
                else {
                    mC = 1.0f - mPrev;
                }
                dbg.mC = mC;

                // wC uses the ACCUMULATED weightSum (the RIS normaliser Sum_i w_i initial stores),
                // not pHat/pSource: those are two different quantities, see initial.slang's header.
                const float wC = mC * canonical.weightSum;
                // Candidate weight.  W_prev = weightSum_prev / pHat_prev is the reused sample's
                // reservoir weight for the previous target, and its generating density (pSource)
                // travels with omega; pCur is the current-frame target of that same direction.
                float wPrev = mPrev * pHatCurPrev
                              * (previous.pHat > 0.0f ? previous.weightSum / previous.pHat : 0.0f);
                // M5 Eq 19/36: w_prev = m_prev * p_hat_cur(y_p) * W_prev * J.  J is the shift Jacobian;
                // on the legacy path hybridJ == 1 exactly (identity shift), so the byte-identical
                // requirement is untouched.
                if (candidateHybrid)
                    wPrev *= hybridJ;
                // E3 diagnostic only: dump the wPrev/wC ratio in col 19 (J is unused on this arm).
                if (pushConst.misForce == 3 && wC > 0.0f)
                    dbg.jSaveBits = asuint(wPrev / wC);

                // The candidate sample with its target re-evaluated at the current receiver; hitCount
                // stays the pixel-level value of this frame's canonical sample.
                //
                // M5: candidateSample is a full copy of `previous`, so for the hybrid arm the T3
                // fields (pathFlags / rc* / rcNormal / rcMatIdx / rcLobe* / rcJ / suffixSeed / vis /
                // initRandomSeed) travel with the sample by construction; only radiance / pHat are
                // replaced by the shifted evaluation.  TODO(debug): pSource is still the base path's
                // generation density.  The shifted sample's density is not simply previous.pSource/J
                // while the pdf ratio (see J above) is missing, so it is left untouched rather than
                // guessed; it only gates reuse (nb.pSource > 0) and is not imaged.
                PTReservoir candidateSample = previous;
                if (candidateHit) {
                    candidateSample.radiance = fPrev;
                    candidateSample.pHat = pHatCurPrev;
                    // RESTIR_PT_VISIBILITY_REUSE refresh: this evaluation just re-verified the
                    // candidate's connection segment on THIS frame's geometry (the shift's own ray for
                    // a moved receiver, or the base trace for the unshifted one), so the cache bit is
                    // 1 for the sample that travels on.  Gated so visReuse == 0 leaves the reservoir
                    // bytes exactly as before.
                    if (pushConst.visReuse == 1)
                        candidateSample.vis = 1u;
                    if (usedReplay) {
                        candidateSample.pSource = replayPdf;
                    }
                    else if (candidateIsDepth3 && pushConst.rcMode == 1 && rcJ > 0.0f) {
                        // route B demarginalisation: the generating density expressed at the new receiver
                        // is p_source/J, and it must travel with the sample (J appears exactly twice,
                        // multiplied in w_prev and divided here).
                        candidateSample.pSource = previous.pSource / rcJ;
                    }
                    if (!candidateIsDepth3 && !candidateHybrid) {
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

                // MakeReservoir(canonical, weightSum_c, p_hat(canonical), m_c).
                merged.M = 1.0f;
                merged.weightSum = wC;
                merged.pHat = canonical.pHat;

                // CombineReservoirs(previousCandidate, w_prev): add first, then test the replacement.
                merged.weightSum += wPrev;
                merged.M += previous.M;
                uint randomSeed = canonical.rngState;
                const float replacementUniform = rand(randomSeed);
                if (merged.weightSum > 0.0f && replacementUniform * merged.weightSum < wPrev) {
                    merged.radiance = candidateSample.radiance;
                    merged.pHat = candidateSample.pHat;
                    merged.omega = candidateSample.omega;
                    merged.pSource = candidateSample.pSource;
                    // M5 / T3: a shifted candidate is a DIFFERENT base path (its x_k, suffix seed
                    // and lobe tags are the candidate's, not the canonical's), so all of the
                    // hybrid-shift metadata must travel with it.  Without this, spatial would read
                    // canonical's rc* next to the candidate's omega.  hybridShift == 0 keeps the
                    // legacy behavior (only the four sample fields above are moved).
                    if (candidateHybrid) {
                        merged.pathFlags      = candidateSample.pathFlags;
                        merged.initRandomSeed = candidateSample.initRandomSeed;
                        merged.rcSeed         = candidateSample.rcSeed;
                        merged.rcInstanceID   = candidateSample.rcInstanceID;
                        merged.rcPrimIndex    = candidateSample.rcPrimIndex;
                        merged.rcBary         = candidateSample.rcBary;
                        merged.rcWi           = candidateSample.rcWi;
                        merged.rcRadiance     = candidateSample.rcRadiance;
                        merged.rcCached       = candidateSample.rcCached;
                        merged.rcNormal       = candidateSample.rcNormal;
                        merged.rcMatIdx       = candidateSample.rcMatIdx;
                        merged.rcLobeKm1      = candidateSample.rcLobeKm1;
                        merged.rcLobeK        = candidateSample.rcLobeK;
                        merged.rcJ            = candidateSample.rcJ;
                        merged.suffixSeed     = candidateSample.suffixSeed;
                        merged.vis            = candidateSample.vis;
                        merged.rcLightPdf     = candidateSample.rcLightPdf;
                    }
                    dbg.selectedFrames += 1u;
                }
                merged.rngState = randomSeed;

                // Finalize (same clear rule as before): W is derived from weightSum / p_hat(z) at
                // use time; M is capped after the merge.  M5: a non-finite weightSum is cleared too
                // -- the hybrid arm's interim J (rcJ without the pdf ratio) can inflate the Talbot
                // recursion past float range, and an inf weight is never energy.  This cannot fire
                // on the legacy path (verified: the hybrid=0 16-frame dump is byte-identical).
                merged.M = min(merged.M, float(pushConst.mCap));
                if (!(merged.weightSum > 0.0f) || !(merged.pHat > 0.0f) || !isfinite(merged.weightSum)
                    || !isfinite(merged.pHat)) {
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
