#ifndef RESTIR_PT_TEMPORAL_SLANG
#define RESTIR_PT_TEMPORAL_SLANG

#include "feature/PathTracing/shaders/pathTracingCommon.slang"
#include "renderer/ReSTIRPT/shaders/ReSTIR_PT_common.slang"

[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoir_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirCur;
[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoirPrev_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirPrev;
[[vk::binding(ReSTIR_PTSet1BindingPoints::eVelocityImage, 1)]] RWTexture2D<float4> velocityImage;

#define ReSTIR_PT_VisVelocityEps 1.0e-6f

uint ptPathLen(uint pathFlags) {
    return (pathFlags >> ReSTIR_PT_RcPathLenShift) & 0xFu;
}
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

struct PTPrefixReplay {
    bool           valid;
    CallablePayload v;
    float3         incoming;
    float          pdf;
};

PTPrefixReplay replayPrefixPT(CallablePayload start, uint seed, uint k, uint maxLen) {
    PTPrefixReplay r;
    r.valid    = false;
    r.v        = start;
    r.incoming = -start.outgoing;
    r.pdf      = 1.0f;
    if (k < 2u || k > maxLen) return r;

    CallablePayload cur = start;
    float3 incoming     = -start.outgoing;
    uint   rng          = seed;
    for (uint hop = 1u; hop + 1u < k; ++hop) {
        CallablePayload sample = cur;
        sample.randomSeed = rng;
        sample.outgoing   = -incoming;
        sample.isExt      = true;
        sampleLobe_PT(sample);
        sampleBSDF_PT(sample);
        rng = sample.randomSeed;
        PTNeeSample nee = sampleLight0NEE(cur.hitPos, cur.hitNormal, rng);
        if (!(nee.pLightSa >= 0.0f)) return r;  // keep the fixed quota live

        const float3 dir = normalize(sample.incidence);
        if (!(sample.pdf > 0.0f) || any(isnan(dir)) || any(isinf(dir)))
            return r;
        RayDesc ray;
        ray.Origin    = cur.hitPos + 0.001f * dir;
        ray.Direction = dir;
        ray.TMin      = 0.001f;
        ray.TMax      = INFINITE;
        CallablePayload next;
        next.randomSeed = rng;
        next.outgoing   = -dir;
        next.isExt      = true;
        int nextMatIdx  = -1;
        if (!traceSurfacePT(ray, next, nextMatIdx))
            return r;
        if (any(next.material.emissive > float3(0.0f)))
            return r;  // the base prefix must not terminate before k
        r.pdf *= sample.pdf;
        cur      = next;
        incoming = dir;
    }
    r.valid    = true;
    r.v        = cur;
    r.incoming = incoming;
    return r;
}

bool dynamicPSSJ(PTReservoir previous, CallablePayload surface, int2 prevPixel, uint rcId, uint D, uint maxLen, out float J) {
    J = 0.0f;
    if (rcId == ReSTIR_PT_RcIdNone) return false;
    if (rcId != D && (rcId < 2u || rcId + 1u > D)) return false;

    // Base x1 payload: the source pixel's primary hit, checked against the stored x1.  For a static
    // camera/scene this is exact; dynamic camera/AS hits the documented fallback (rcJ placeholder).
    RayDesc srcRay = makeStaticPrimaryRayPT(uint2(prevPixel));
    CallablePayload baseSurf;
    baseSurf.randomSeed = previous.initRandomSeed;
    baseSurf.outgoing   = -srcRay.Direction;
    baseSurf.isExt      = true;
    int baseMat = -1;
    if (!traceSurfacePT(srcRay, baseSurf, baseMat)) return false;
    if (!all(baseSurf.hitPos == previous.hitPos) || baseMat != previous.matIdx) return false;

    float3 xkPos    = float3(0.0f);
    float3 xkNormal = float3(0.0f);
    if (rcId == D) {
        xkPos    = previous.rcCached;
        xkNormal = previous.rcNormal;
        if (!(dot(xkPos, xkPos) >= 1e-12f) || !(dot(xkNormal, xkNormal) > 0.5f)) return false;
        xkNormal = normalize(xkNormal);
    } else {
        if (!reconstructVertexPosition(previous.rcInstanceID, previous.rcPrimIndex, previous.rcBary,
                                       xkPos))
            return false;
        xkNormal = previous.rcNormal;
        if (!(dot(xkNormal, xkNormal) > 0.5f)) {
            float3 geoPos    = float3(0.0f);
            float3 geoNormal = float3(0.0f);
            if (!reconstructVertex(previous.rcInstanceID, previous.rcPrimIndex, previous.rcBary,
                                   geoPos, geoNormal))
                return false;
            xkNormal = geoNormal;
        }
        xkNormal = normalize(xkNormal);
    }

    const uint k = (rcId == D) ? D : rcId;
    const PTPrefixReplay bp = replayPrefixPT(baseSurf, previous.initRandomSeed, k, maxLen);
    const PTPrefixReplay sp = replayPrefixPT(surface, previous.initRandomSeed, k, maxLen);
    if (!bp.valid || !sp.valid) return false;

    const float3 dB = normalize(xkPos - bp.v.hitPos);
    const float3 dS = normalize(xkPos - sp.v.hitPos);
    if (!(dot(xkPos - bp.v.hitPos, xkPos - bp.v.hitPos) > 1e-8f)
        || !(dot(xkPos - sp.v.hitPos, xkPos - sp.v.hitPos) > 1e-8f))
        return false;

    float pKB = 0.0f;
    float pKS = 0.0f;
    if (rcId == D) {
        const uint tech = (previous.pathFlags >> ReSTIR_PT_RcTechShift) & 0xFu;
        if (tech == ReSTIR_PT_TechNee) {
            float  pB = 0.0f;
            float  pS = 0.0f;
            float3 leB = float3(0.0f);
            float3 leS = float3(0.0f);
            const bool onB = light0SolidAnglePdf(bp.v.hitPos, xkPos, dB, pB, leB);
            const bool onS = light0SolidAnglePdf(sp.v.hitPos, xkPos, dS, pS, leS);
            if (!onB || !onS || !(pB > 0.0f) || !(pS > 0.0f)) return false;
            pKB = pB;
            pKS = pS;
        } else if (tech == ReSTIR_PT_TechBsdf) {
            pKB = bsdfPdfPT(bp.v.material, dB, bp.v.hitNormal, bp.incoming, bp.v.TBN);
            pKS = bsdfPdfPT(sp.v.material, dS, sp.v.hitNormal, sp.incoming, sp.v.TBN);
        } else {
            return false;
        }
    } else {
        pKB = bsdfPdfPT(bp.v.material, dB, bp.v.hitNormal, bp.incoming, bp.v.TBN);
        pKS = bsdfPdfPT(sp.v.material, dS, sp.v.hitNormal, sp.incoming, sp.v.TBN);
    }
    if (!(pKB > 0.0f) || !(pKS > 0.0f) || !(bp.pdf > 0.0f) || !(sp.pdf > 0.0f)) return false;

    float cos2y = 0.0f;
    float cos2x = 0.0f;
    const float jReconnect =
        eq52Jacobian(sp.v.hitPos, bp.v.hitPos, xkPos, xkNormal, cos2y, cos2x);
    if (!(cos2y > 0.0f) || !(cos2x > 0.0f) || !(jReconnect > 0.0f)) return false;

    const float j = jReconnect * (sp.pdf / bp.pdf) * (pKS / pKB);
    if (!isfinite(j) || !(j > 0.0f)) return false;
    J = j;
    return true;
}

bool m3HybridCandidate(CallablePayload surface, PTReservoir previous, int2 prevPixel, float2 pixelVelocity, out float3 f, out float pHat, out float J) {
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
    // No reconnection candidate: discard in BOTH the static and the dynamic arm.
    if (rcId == ReSTIR_PT_RcIdNone) {
        f    = float3(0.0f);
        pHat = 0.0f;
        J    = 1.0f;
        return false;
    }

    PTPathEval ev;
    J     = 1.0f;
    bool jOk = false;
    if (!staticBranch) {
        // DYNAMIC arm (suffix replayed).  Full PSS J: prefix pdf ratio + reconnection pdf ratio +
        // Eq52.  The replay covers k>2 as well; when the source receiver cannot be reconstructed
        // exactly, dynamicPSSJ returns false and the base-side rcJ placeholder is kept.
        ev = evalPathTarget(surface, previous, maxLen, true);
        const bool jFull = dynamicPSSJ(previous, surface, prevPixel, rcId, D, maxLen, J);
        if (!jFull) {
            J   = (isfinite(previous.rcJ) && previous.rcJ > 0.0f) ? previous.rcJ : 1.0f;
            jOk = isfinite(J) && J >= ReSTIR_PT_JMin && J <= ReSTIR_PT_JMax;
        } else {
            jOk = isfinite(J) && J > 0.0f;
        }
    } else if (rcId == D) {
        // 2. LIGHT-ENDPOINT reconnection: x_k = previous.rcCached (light vertex), J = Eq 52 with
        // n_k = the light outward normal.  A failure of this class (light point not representable,
        // d_min, signed cosine, occlusion, non-finite J) falls back to class 3 (J = 1); it is NOT a
        // clamp and NOT a dropped candidate by itself.
        ev    = evalPathTargetLightEndpoint(surface, previous, maxLen, skipVis);
        J     = eq52StaticJLightEndpoint(previous, surface);
        if (!ev.valid || !(J > 0.0f) || !isfinite(J)) {
            ev    = evalPathTargetDirectionIdentity(surface, previous, maxLen);
            J     = 1.0f;
        }
        jOk = isfinite(J) && J > 0.0f;
    } else {
        // 1. BSDF-VERTEX reconnection (k = rcId, 2 today): unchanged.  Eq 52 path-space Jacobian
        // (dimensionless); 0 = degenerate => w = 0, never a clamp and never the [JMin, JMax] window
        // (that window was calibrated for the 1/m^2 rcJ and threw legitimate Eq 52 candidates out).
        ev    = evalPathTarget(surface, previous, maxLen, false, skipVis);
        J     = eq52StaticJ(previous, surface);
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
            return 0.0f;  // no reconnection candidate: the canonical has no previous-domain target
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
    // DYNAMIC: replay the suffix here too, otherwise pPc uses a static suffix while the forward
    // arm uses evalPathTargetByReplay -- two different target functions.
    const PTPathEval ev = evalPathTarget(srcSurf, canonical, maxLen, pushConst.hybridDynamic != 0);
    if (!ev.valid || !isfinite(ev.pHat) || ev.pHat < 0.0f)
        return 0.0f;
    return ev.pHat;
}

bool depth3RouteB(PTReservoir previous, CallablePayload surface, out float3 fOut, out float pHatOut, out float jOut, out bool needsReplay) {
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
        return false;  // degenerate distance (failDist)
    }
    const BSDFMaterial mat2 = pushConst.sceneInfoAddress[0].materials[rcMat];
    // d_min / delta-lobe guard (paper 5.3): the shift is undefined there, so the replay fallback is
    // used (counted as failReplay at the call site) instead of dropping the candidate.
    if (min(dCur2, dBase2) < ReSTIR_PT_DMin * ReSTIR_PT_DMin || isDeltaMaterial(surface.material)
        || isDeltaMaterial(mat2)) {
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
    if (!isfinite(J) || !(J > 0.0f)) {
        return false;
    }
    if (pushConst.rcJMode == 0 && (J < ReSTIR_PT_JMin || J > ReSTIR_PT_JMax)) {
        return false;  // failJ: reject, never clamp (clamping would bias)
    }
    if (pushConst.visibility != 0 && !visibleToSample(y1, x2)) {
        return false;  // failV: connection blocked
    }

    float3 t2, b2;
    orthonormalBasis(n2, t2, b2);
    const float3x3 tbn2 = float3x3(t2, b2, n2);
    const float3 bsdf1 = getBSDF(surface.material, wy, surface.hitNormal, surface.outgoing, surface.TBN, true);
    const float3 bsdf2 = getBSDF(mat2, previous.rcWi, n2, -wy, tbn2, true);
    fOut = bsdf1 * cos1 * bsdf2 * cos2Out * previous.rcRadiance * J;
    pHatOut = luminancePT(fOut);
    jOut = J;
    return pHatOut > 0.0f;
}
//---------------------------------------------------------------------------------------------------------
[numthreads(ReSTIR_PT_GroupSize, ReSTIR_PT_GroupSize, 1)]
[shader("compute")]
void temporalMain(uint2 threadIndex : SV_DispatchThreadID) {
    if (threadIndex.x >= uint(pushConst.screenWidth) || threadIndex.y >= uint(pushConst.screenHeight)) return;

    const uint index = threadIndex.y * uint(pushConst.screenWidth) + threadIndex.x;
    const PTReservoir canonical = reservoirCur[index];

    PTReservoir merged = canonical;
    float mPrev = 0.0f;
    float pHatCurPrev = 0.0f;
    float pPrevMapped = 0.0f;
    float pPc = 0.0f;

    if (pushConst.frameIndex == 0 || canonical.matIdx < 0) {
        reservoirCur[index] = merged;
        return;
    }

    RayDesc primary = makeStaticPrimaryRayPT(threadIndex);
    CallablePayload surface;
    surface.randomSeed = canonical.rngState;
    surface.outgoing = -primary.Direction;
    surface.isExt = true;
    int x1Mat = -1;
    if (!traceSurfacePT(primary, surface, x1Mat)) {
        reservoirCur[index] = merged;
        return;
    }
    //-----------------------------------------------------------------------------------
    const SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    const float2 imageSize = float2(float(pushConst.screenWidth), float(pushConst.screenHeight));
    const int2   pixelTexel          = int2(threadIndex);
    const float2 pixelVelocity       = velocityImage[pixelTexel].xy;
    bool reprojectionOk = false;
    int2 prevPixel = int2(0, 0);
    bool velocityReprojected = false;

    if (pushConst.hybridDynamic != 0) {
        // Step 1 convention: velocity = screenPos_Current - screenPos_Last ([0,1], y down), so the
        // previous frame's uv is currentUV - velocity (same read as ReSTIR_GI2_temporal.slang).
        const int2   texel    = pixelTexel;
        const float2 velocity = pixelVelocity;
        const float2 currentUV = (float2(threadIndex) + 0.5f) / imageSize;
        const bool velocityUsable = !any(isnan(velocity)) && !any(isinf(velocity)) && (dot(velocity, velocity) > 0.0f);
        // Zero / non-finite velocity carries no reprojection information (static camera or an
        // untouched pixel): fall back to the prevViewProj pixel below.
        if (velocityUsable) {
            const float2 prevUV = currentUV - velocity;
            if (all(prevUV >= 0.0f) && all(prevUV < 1.0f)) {
                prevPixel = int2(prevUV * imageSize);
                if (prevPixel.x >= 0 && prevPixel.y >= 0 && prevPixel.x < pushConst.screenWidth && prevPixel.y < pushConst.screenHeight) {
                    reprojectionOk = true;
                    velocityReprojected = true;
                }
            }
        }
    }
    if (!reprojectionOk) {
        reservoirCur[index] = merged;
        return;
    }
    //-----------------------------------------------------------------------------------
    uint prevIndex = uint(prevPixel.y) * uint(pushConst.screenWidth) + uint(prevPixel.x);
    PTReservoir previous = reservoirPrev[prevIndex];
    
    const float c = min(previous.M, float(pushConst.mCap));
    const float pC = canonical.pHat;
    pPrevMapped = previous.pHat;

    bool identityShift = all(prevPixel == int2(threadIndex));
    if (identityShift) pPc = pC;
    else if (pushConst.hybridShift != 0) pPc = m3ReverseTargetHybrid(canonical, prevPixel);
    else pPc = m3ReverseTarget(canonical, prevPixel);
    if (!isfinite(pPc) || pPc < 0.0f) pPc = 0.0f;

    bool candidateHit = false;
    bool candidateIsDepth3 = false; 
    float rcJ = 0.0f;               
    bool usedReplay = false;        
    float replayPdf = 1.0f;
    float3 fPrev = float3(0.0f);
    bool candidateHybrid = false;
    float hybridJ = 1.0f;

    const float omegaLengthSq = dot(previous.omega, previous.omega);
    const bool forceInvalid = pushConst.forceInvalid != 0;
    const bool candidateValid = !forceInvalid && previous.matIdx < 0
                                            && (previous.M > 0.0f) && (previous.pHat > 0.0f)
                                            && (previous.pSource > 0.0f) && !isnan(previous.pSource)
                                            && !isinf(previous.pSource) && !any(isnan(previous.omega))
                                            && !any(isinf(previous.omega)) && (omegaLengthSq > 0.25f)
                                            && (omegaLengthSq < 2.25f);
    if (!candidateValid) {
        reservoirCur[index] = merged;
        return;
    }
    //-----------------------------------------------------------------------------------
    {

        if (candidateValid) {
            if (pushConst.hybridShift != 0) {
                // ---- M5 hybrid shift: dispatch inside m3HybridCandidate ---------------
                // Connectable vertex: prefix replay + reconnection + suffix, inside
                // ReSTIR_PT_common.slang (local RNG only).  rcId == 0xFF: direction identity
                // (J = 1).  candidateHybrid marks the candidate as a shifted sample so that its
                // rc* fields travel with it (T3) instead of being wiped by the D == 2 clean-up
                // below, and so that w_prev gets the shift Jacobian.
                candidateHybrid = true;
                candidateHit = m3HybridCandidate(surface, previous, prevPixel, pixelVelocity, fPrev, pHatCurPrev, hybridJ);
                candidateIsDepth3 = false;
                // An undefined shift must contribute NOTHING: the Talbot weight below is
                // m_prev * pCur * W_prev, so a leftover pCur would keep w_prev alive even
                // though the candidate was rejected.  The candidate still occupies its slot
                // (M is accumulated, the merge is not skipped).
                if (!candidateHit) {
                    fPrev = float3(0.0f);
                    pHatCurPrev = 0.0f;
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
                    // Miss: nothing to reuse this frame.
                }
                else if (!any(hit2.material.emissive > float3(0.0f))) {
                    // depth3 route A: the x1 -> omega1 -> x2 segment landed on an ordinary
                    // surface, so the reused sample may be a 2-vertex path.  Re-trace its SUFFIX
                    // direction from THIS frame's x2: the anchor moved (x1 is rebuilt every
                    // frame), but the reuse variable is the direction omega2, so J = 1 and the
                    // generating density stays prev.pSource (== p1*p2).  The target p_hat MUST be
                    // re-evaluated on the new x3 -- never reuse the stored pHat.
                    if (pushConst.depth3 != 0 && (previous.pathFlags & ReSTIR_PT_RcHasSecond) != 0u) {
                        if (pushConst.rcMode == 1) {
                            float jv = 0.0f;
                            bool needsReplay = false;
                            if (depth3RouteB(previous, surface, fPrev, pHatCurPrev, jv, needsReplay)) {
                                candidateHit = true;
                                candidateIsDepth3 = true;
                                rcJ = jv;
                            }
                            else if (needsReplay) {
                                // S1b-2 (a): d_min / delta lobe => the shift is undefined, so replay
                                // the path from the current receiver with the stored root seed.
                                const PTReplayPath rp =
                                    replayPath_PT(surface, previous.initRandomSeed, pushConst.maxPathLength);
                                if (rp.pSource > 0.0f && any(rp.radiance > float3(0.0f))) {
                                    fPrev = rp.radiance;
                                    pHatCurPrev = luminancePT(fPrev);
                                    candidateHit = pHatCurPrev > 0.0f;
                                    candidateIsDepth3 = false; // skeleton: no suffix carried by replay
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
                                // Suffix ray missed / hit a non-emitter.
                            }
                            else {
                                const float cosX1 = dot(surface.hitNormal, previous.omega);
                                const float cosX2 = dot(hit2.hitNormal, suffixDir);
                                if (cosX1 > 0.0f && cosX2 > 0.0f) {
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
                }
                else {
                    const float cosX1 = dot(surface.hitNormal, previous.omega);
                    if (cosX1 > 0.0f) {
                        const float3 bsdfPrev = getBSDF(surface.material, previous.omega,
                                                                surface.hitNormal, surface.outgoing,
                                                                surface.TBN, true);
                        fPrev = bsdfPrev * cosX1 * hit2.material.emissive;
                        pHatCurPrev = luminancePT(fPrev);
                        candidateHit = pHatCurPrev > 0.0f;
                    }
                }
            } // end legacy (hybridShift == 0) candidate evaluation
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

        // Test-only MIS extremes (RESTIR_PT_MIS_FORCE): 1 = canonical only, 2 = candidate only
        // (where a candidate produced a sample).  Never a production default.
        if (pushConst.misForce == 1) mPrev = 0.0f;
        else if (pushConst.misForce == 2 && candidateHit) mPrev = 1.0f;
        else if (pushConst.misForce == 3 && candidateHit) mPrev = 0.5f; // E3: fixed 50/50, no sample freeze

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
                merged.pathFlags = candidateSample.pathFlags;
                merged.initRandomSeed = candidateSample.initRandomSeed;
                merged.rcSeed = candidateSample.rcSeed;
                merged.rcInstanceID = candidateSample.rcInstanceID;
                merged.rcPrimIndex = candidateSample.rcPrimIndex;
                merged.rcBary = candidateSample.rcBary;
                merged.rcWi = candidateSample.rcWi;
                merged.rcRadiance = candidateSample.rcRadiance;
                merged.rcCached = candidateSample.rcCached;
                merged.rcNormal = candidateSample.rcNormal;
                merged.rcMatIdx = candidateSample.rcMatIdx;
                merged.rcLobeKm1 = candidateSample.rcLobeKm1;
                merged.rcLobeK = candidateSample.rcLobeK;
                merged.rcJ = candidateSample.rcJ;
                merged.suffixSeed = candidateSample.suffixSeed;
                merged.vis = candidateSample.vis;
                merged.rcLightPdf = candidateSample.rcLightPdf;
            }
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

    reservoirCur[index] = merged;
}

#endif
