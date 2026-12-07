#ifndef RESTIR_GI2_INITIAL_SLANG
#define RESTIR_GI2_INITIAL_SLANG

#include "renderer/ReSTIRGI2/shaders/ReSTIR_GI2_common.slang"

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
    // Phase A: the temporal MIS state (misWeightPrev / pHatCurPrev / jacobianTemporal /
    // jacobianRejectReason) and the merge itself moved to ReSTIR_GI2_temporal.slang (temporalMain),
    // which runs between this pass and spatialMain.  This pass only builds the canonical candidate.

    // Light surfaces are shaded with their own L_e only and never enter the reservoir; the canonical
    // candidate below is built for every other hit.  temporalMain tells "there is a candidate" from
    // reservoir.M == 1, which MakeGIReservoir() sets at the end of this pass.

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
            // Phase D: pushConst.neeAtX1 = 0 (diagnostic switch) drops the term.  evalNEE() is called
            // unconditionally and its random stream is then rolled back, because evalNEE() consumes a
            // *geometry dependent* number of rand() draws (it returns early before the light sample
            // when there is no light / no sample / etc.), so merely skipping the call would shift every
            // downstream draw (r1/r2 of the hemisphere sample and the x2 payload seed).
            const uint seedBeforeNEE = randomSeed;
            const float3 nee = evalNEE(randomSeed, payload.hitPos, payload.hitNormal,
                                       payload.outgoing, payload.TBN, payload.material, payload.isExt);
            // neeAtX1 = 0: drop the direct term AND roll the RNG back, so x2 / downstream draws are
            // bit identical to the neeAtX1 = 1 case.  The two modes then differ by exactly the direct
            // term.  The shadow ray is still traced on purpose: keeping the random stream identical
            // matters more than the saved work for a diagnostic switch -- do NOT "optimise" this away.
            pixelData.directLight = (pushConst.neeAtX1 != 0) ? nee : float3(0.0f);
            if (pushConst.neeAtX1 == 0) randomSeed = seedBeforeNEE;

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
            // traceSurface + the M6a radiance classification, which runs its own NEE) is skipped
            // entirely; radiance / pHat / f stay 0 and the reservoir is still built below exactly as
            // usual (shadeMain just does not use it).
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
                    //--------------------------------------------------------------------------------
                    // M6a: the radiance x2 sends back toward x1.  Four mutually exclusive cases, and the
                    // whole point is that their domains do not overlap -- which is why no MIS is needed:
                    //   (1) x2 is on a *declared* area light (the NEE light list) -> 0.  The path
                    //       "that emitter -> x1 -> eye" is the same transport the NEE at x1 already
                    //       estimated, so baking it here would count that light twice.
                    //   (2) x2 is on an emissive body that is NOT in the light list -> the material
                    //       emissive.  Such a body is outside the NEE sampling domain, so the BSDF
                    //       sample is the only way to see it; the two domains are complementary.
                    //   (3) the ray missed everything -> RayMiss(wi), the environment (kept: the
                    //       analytic NEE can never produce a sky / background sample).
                    //   (4) M6a: anything else (an ordinary surface) -> evalNEE(x2), i.e. one more
                    //       bounce of NEE from the second vertex.  This is the 1-bounce indirect light;
                    //       x1's NEE and this one estimate disjoint transport (direct vs one-bounce
                    //       indirect), so the two NEE estimates simply add and no MIS is needed.
                    // Note that traceSurface() already multiplied a back facing material emissive by
                    // 0, so case (2) never returns the emission of a surface we are behind.
                    //--------------------------------------------------------------------------------
                    // Phase D: rule 1 (case (1) above) is behind pushConst.zeroDeclaredEmitterHit.
                    // With 1 (default) the behaviour is exactly Phase C.  With 0 the declared emitter's
                    // own material emissive is used, i.e. the BSDF sample takes over the transport the
                    // x1 NEE would otherwise estimate (rules 2/3/4 are unchanged).  Paired with
                    // neeAtX1 = 0 this is a genuine BSDF-only estimator: it is unbiased, its image is
                    // noisy, and it must converge to the neeAtX1 = 1 image.  That agreement is the
                    // self check -- if the two converged runs disagree, the NEE/BSDF bookkeeping is
                    // wrong, not the noise.
                    if (pushConst.zeroDeclaredEmitterHit != 0 && isPosOnNeeLightList(payload2.hitPos, sceneInfo)) {
                        radiance = float3(0.0f);                      // (1) already in the x1 NEE
                    } else if (luminance(payload2.material.emissive) > 0.0f) {
                        radiance = payload2.material.emissive;        // (2) unlisted emitter
                    } else {
                        // (4) M6a: an ordinary surface is no longer black.  Its own NEE sample estimates
                        // the light it receives one bounce deeper (same argument list as the x1 NEE,
                        // evaluated at x2: position / shading normal / outgoing = -wi / TBN / material).
                        radiance = evalNEE(randomSeed, payload2.hitPos, payload2.hitNormal,
                                           payload2.outgoing, payload2.TBN, payload2.material,
                                           payload2.isExt);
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

            // Phase A (temporal pass split): this pass stops at the canonical candidate.  The
            // temporal merge with the previous frame's reprojected reservoir -- and the temporal
            // pass finalizes the merged reservoir afterwards -- lives in ReSTIR_GI2_temporal.slang
            // (temporalMain), which runs between this pass and spatialMain and rewrites W[this
            // pixel] in place.  M = 1 is the marker "a canonical candidate exists here"; the pass
            // reads p_hat(Y_cur) and W_c back from reservoir.pHat / sourcePdf, so the single
            // candidate bookkeeping MakeGIReservoir() writes below is all it needs.
            pixelData.reservoir = MakeGIReservoir(canonicalSample, 1.0f / pOmega, pHat, 1.0f);
        }
    }

    storePixelData(pixelIndex, pixelData);

    // Debug channel of SPEC appendix A2.  Off by default: one bool test on the main path.
    // Phase A: the temporal MIS columns and the *final* temporal reservoir columns belong to
    // ReSTIR_GI2_temporal.slang (temporalMain), the pass that last writes the temporal reservoir;
    // spatialMain then refreshes W / M / pHat / weightSum with the spatially merged values.  This
    // pass writes the canonical values plus exactly the defaults the old code initialised the
    // temporal columns to, so a pixel temporalMain passes through (no canonical candidate:
    // background / light surface) keeps the values it always had.  With temporal reuse active
    // M > 1, so the SPEC 3.4 identity W * p_source == 1 no longer applies (use
    // <maxFrames value="1"/> or mode 0 to reproduce the M0/M1 numbers).
    if (pushConst.debugDump != 0) {
        DebugPixel_ReSTIR_GI2 debugPixel;
        debugPixel.W = pixelData.reservoir.W;
        debugPixel.p_source = pOmega;
        debugPixel.M = pixelData.reservoir.M;
        debugPixel.pHat = pixelData.reservoir.pHat;
        // Temporal MIS defaults; temporalMain overwrites them for every pixel that has a canonical
        // candidate.  Same values the old code had before its merge (m_prev == 0, m_c == 1).
        debugPixel.misWeightPrev = 0.0f;
        debugPixel.misWeightCur = 1.0f;
        debugPixel.pHatCurPrev = 0.0f;
        debugPixel.jacobianTemporal = 1.0f;
        // M4 follow-up: cause of a rejected J_t (kJacobianReject*), read only by the J_t statistics
        // line on the CPU.  It does not appear in the text dump (the 17 columns are unchanged).
        debugPixel.jacobianRejectReason = float(kJacobianRejectNone);
        // Final sum_i w_i of the temporal stage.  temporalMain overwrites it with the value of its
        // finalized reservoir, then spatialMain with the value that also includes the spatial
        // merge, so the dump always reports the reservoir shadeMain actually shaded (and
        // W * pHat == weightSum must hold for it, SPEC 1 / 3.1).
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

#endif // RESTIR_GI2_INITIAL_SLANG
