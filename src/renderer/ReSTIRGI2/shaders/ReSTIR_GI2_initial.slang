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
    // Bucketing column (debug dump only): the canonical direction's cosine at x1.  It is assigned
    // inside the canonical branch below and read only by the `debugDump != 0` block at the end;
    // nothing on the shading / RNG path reads it.
    float canonicalCosX1 = 0.0f;
    // Phase B: pOmega (the canonical direction's solid angle pdf) is only known after the BSDF
    // sample below, so the canonical candidate reads pixelData.sourcePdf directly.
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

            // Phase B: the canonical direction is sampled from the BSDF instead of a uniform
            // hemisphere.  The six material branches are *not* rewritten here: BSDF_SAMPLE() (the
            // shared callable dispatcher in feature/PathTracing/shaders/pathTracingCommon.slang)
            // fills incidence / bsdf / pdf for one sampled direction.
            //
            // RISK (why acceptance 1 exists): BSDF_SAMPLE() and getPdf() are two separate
            // implementations of the same density.  If any of the six materials disagrees, f / pdf is
            // biased and the *converged* image moves; the "converged value must not change" gate is
            // what catches that.
            CallablePayload canonicalPayload = payload;   // copy: BSDF_SAMPLE mutates the payload
            BSDF_SAMPLE(canonicalPayload);
            // Keep the outer stream in sync with the copy, so RNGState still means "after this
            // candidate's draws" and x2 / the next frame continue the same stream.
            randomSeed = canonicalPayload.randomSeed;

            float3 wi = canonicalPayload.incidence;
            float  cosAtReceiver = max(0.0f, dot(wi, payload.hitNormal));
            // The *solid angle* pdf of that direction, from the shared getPdf() (never derived
            // analytically here).  f below still uses getBSDF(payload.material, ...) exactly as
            // before, so f and pdf describe the same material.
            float sourcePdf = getPdf(payload.material, wi, payload.hitNormal, payload.outgoing,
                                     payload.TBN, payload.isExt);
            // Degenerate sample (one of the callable's zero-bsdf early outs, or a non positive /
            // non finite density): there is no direction to trace.  Fall back to the existing
            // "zero target" candidate -- cosAtReceiver = 0 skips the x2 trace, f stays 0 and pHat = 0,
            // so weightSum / W are exactly 0 and 1/pdf is never evaluated with a bad pdf (W must never
            // become inf).
            if (!(sourcePdf > 0.0f) || !isfinite(sourcePdf)) {
                wi = payload.hitNormal;
                cosAtReceiver = 0.0f;
                sourcePdf = 1.0f;   // placeholder, never used as a weight: pHat == 0
            }
            canonicalCosX1 = cosAtReceiver;   // debug dump only (0 for a degenerate sample)
            pixelData.sourcePdf = sourcePdf;
            // f(z) is unchanged: bsdf * <cos> * L_o.  Only the sampling density changed (Phase B).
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
                    // x2 送回 x1 的辐射度：默认取该点的自发光（发光体才非零，普通面天然为 0）。
                    radiance = payload2.material.emissive;
                    // 唯一需要覆盖的情况：x2 落在声明过的面光上，且 x1 的 NEE 正在工作
                    //   => 同一条传输（该发光体 -> x1 -> eye）已被 NEE 估计过，再烘一次就是重复计数。
                    // 门控必须同时要求 neeAtX1 != 0：neeAtX1 = 0（默认）时 x1 根本没有 NEE，这条
                    // 传输必须由 BSDF 采样保留，否则默认配置的灯会被整个抹掉（见 push constant 注释）。
                    // traceSurface() 已把背面的 material emissive 乘 0，所以这里不会取到身后的发光面。
                    if (pushConst.zeroDeclaredEmitterHit != 0 && pushConst.neeAtX1 != 0 &&
                        isPosOnNeeLightList(payload2.hitPos, sceneInfo)) {
                        radiance = float3(0.0f);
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
            // Phase C: p_hat is the integrand, i.e. it now carries the receiver cosine too, and both go
            // through giTargetFunction() so every consumer of the target agrees (never re-derive it by
            // hand anywhere else).
            pixelData.f = bsdf * cosAtReceiver * radiance;
            pHat = giTargetFunction(radiance, bsdf, cosAtReceiver);

            // Canonical candidate.  Its input UCW is 1 / sourcePdf (Phase B: the BSDF density; SPEC V20) and it is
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
            // Phase B: the input UCW of the canonical candidate is 1 / sourcePdf, with sourcePdf the
            // *BSDF* solid angle density of the sampled direction (SPEC V20 keeps the 1/p form; only
            // the density changed from the old analytic 1 / (2 pi)).
            pixelData.reservoir = MakeGIReservoir(canonicalSample, 1.0f / pixelData.sourcePdf, pHat, 1.0f);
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
        debugPixel.p_source = pixelData.sourcePdf;
        debugPixel.M = pixelData.reservoir.M;
        debugPixel.pHat = pixelData.reservoir.pHat;
        // Temporal MIS defaults; temporalMain overwrites them for every pixel that has a canonical
        // candidate.  Same values the old code had before its merge (m_prev == 0, m_c == 1).
        debugPixel.misWeightPrev = 0.0f;
        debugPixel.misWeightCur = 1.0f;
        debugPixel.pHatCurPrev = 0.0f;
        debugPixel.jacobianTemporal = 1.0f;
        // M4 follow-up: cause of a rejected J_t (kJacobianReject*), read only by the J_t statistics
        // line on the CPU.  It does not appear in the text dump (the original 17 columns are
        // unchanged; the dump now has 20, see writeDebugDump).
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
        // Phase E per candidate / summary columns: "empty" defaults (J = 0 in every slot) for pixels
        // spatialMain skips; spatialMain overwrites them for every merged pixel.
        for (int i = 0; i < ReSTIR_GI2_DumpCandidateCount; ++i) {
            debugPixel.candA[i] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            debugPixel.candB[i] = float2(0.0f, 0.0f);
        }
        debugPixel.wCanonical = 0.0f;
        debugPixel.sumWj = 0.0f;
        // Step 2 attribution columns (dump only): p_source_j / M_j of the three candidate slots.
        debugPixel.candPsrc = float4(0.0f);
        debugPixel.candM = float4(0.0f);
        // Anchor dump (dump only, appended after the 46 existing text columns): x1 in world space, so
        // the analytic fixture is evaluated at the measured hit position.
        debugPixel.hitPosX1 = float4(pixelData.hitPos, 0.0f);
        // Bucketing columns (appended after the 17 original ones): x1 material index, the canonical
        // direction's cosine at x1, and the camera distance of x1.  matIdx = -1 means "no surface"
        // (miss); cosX1 = 0 means "no canonical direction" (light surface / degenerate BSDF sample).
        debugPixel.matIdx = float(pixelData.materialIndex);
        debugPixel.cosX1 = canonicalCosX1;
        debugPixel.depthX1 = (pixelData.materialIndex >= 0)
                                 ? length(pixelData.hitPos - sceneInfo.cameraPosition)
                                 : 0.0f;
        debugBuffer[pixelIndex] = debugPixel;
    }
}

#endif // RESTIR_GI2_INITIAL_SLANG
