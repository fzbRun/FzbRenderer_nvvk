#ifndef RESTIR_GI2_TEMPORAL_SLANG
#define RESTIR_GI2_TEMPORAL_SLANG

#include "renderer/ReSTIRGI2/shaders/ReSTIR_GI2_common.slang"

//----------------------------------------------------------------------------------------------
// M2 temporal reuse, Phase A: a compilation unit of its own.
//
// Pass order: initialMain -> temporalMain -> spatialMain -> shadeMain.
//   initialMain  : H -> W, writes this pixel's canonical candidate only (M = 1 marks "there is a
//                  candidate to merge").  It never touches the previous frame's reservoirs.
//   temporalMain : W[this pixel] + H[reprojected / neighbour pixels] -> W[this pixel], in place.
//                  Every thread touches only *its own* pixel of W, so the in place
//                  read-modify-write is race free: this pass has no cross thread W access at all.
//   spatialMain  : W (neighbours too) -> H, unchanged.
//   shadeMain    : H, unchanged.
//
// This file is the temporal block of the old single-file initialMain moved verbatim (was
// ReSTIR_GI2_initial.slang:169-338): 5 tap reprojection + the zero motion fallback, the
// IsValidNeighbor() G buffer test, the J_t shift Jacobian, the Talbot MIS (m_prev / m_c), the
// CombineGIReservoirs() merge, FinalizeGIResampling() and age += 1.  Nothing of the math changed.
//
// Uniforms that the old block read out of its local variables are recovered from what initialMain
// stored in PixelData:
//   pOmega / pHat      -> pixelData.sourcePdf / pixelData.reservoir.pHat
//   canonicalSample    -> pixelData.reservoir   (MakeGIReservoir overrides its M / weightSum / W /
//                          pHat, so the stored canonical bookkeeping never leaks into the merge)
//   payload.pos/normal/outgoing/material/TBN/isExt -> the same values rebuilt below exactly like
//                          spatialMain does it (a separate entry point has no CallablePayload).
//
// Random stream: the only rand() of the old block is the replacement uniform inside
// CombineGIReservoirs().  Between `canonicalSample.RNGState = randomSeed` and that draw, initialMain
// consumed no other rand(), so seeding this pass with the stored RNGState reproduces the exact same
// uniform -- the merge decision (and therefore the whole image) stays bit identical.
//----------------------------------------------------------------------------------------------

[numthreads(ReSTIR_GI2_GroupSize, ReSTIR_GI2_GroupSize, 1)]
[shader("compute")]
void temporalMain(uint2 threadIndex : SV_DispatchThreadID) {
    if (any(threadIndex >= pushConst.screenSize)) return;
    uint pixelIndex = threadIndex.y * pushConst.screenSize.x + threadIndex.x;

    // Own pixel of W: outputBufferIndex is the workspace element.  loadPixelData() below addresses
    // inputBufferIndex, i.e. H, which is exactly what the old block read for the reprojection.
    PixelData_ReSTIR_GI2 pixelData = pixelDataBuffers[pushConst.outputBufferIndex][pixelIndex];

    // Nothing to merge: a primary ray miss and an emissive surface (shades with its own L_e only) are
    // the pixels initialMain never builds a canonical candidate for, which is exactly "M == 0".  The
    // pass through reproduces the old empty reservoir (and the old debug defaults) bit for bit.
    if (pixelData.materialIndex < 0 || !(pixelData.reservoir.M > 0.0f)) {
        storePixelData(pixelIndex, pixelData);
        return;
    }

    const SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];

    // The receiver of this pixel, rebuilt from the fields initialMain stored.
    const float3 hitPos = pixelData.hitPos;
    const float3 hitNormal = pixelData.hitNormal;
    const float3 outgoing = pixelData.outgoing;

    // getBSDF() only reads material fields, and getTextueData() re-derived the TBN with the very same
    // orthonormalBasis call, so this rebuild is the CallablePayload material / TBN of the old code.
    BSDFMaterial materialCur = sceneInfo.materials[pixelData.materialIndex];
    if ((materialCur.materialMapIndex.x >= 0 || materialCur.materialMapIndex.y >= 0 ||
         materialCur.materialMapIndex.z >= 0) &&
        any(pixelData.texCoords != float2(0.0f, 0.0f)))
        getBSDFTextureData(materialCur, pixelData.texCoords);

    float3 tangent, bitangent;
    orthonormalBasis(hitNormal, tangent, bitangent);
    const float3x3 TBNCur = float3x3(tangent, bitangent, hitNormal);

    const float pOmega = pixelData.sourcePdf;              // uniform hemisphere: p_omega = 1 / (2 pi)
    const float pHatCanonical = pixelData.reservoir.pHat;  // p_hat of the canonical candidate
    GIReservoir canonicalSample = pixelData.reservoir;     // sample fields + the canonical bookkeeping
    // Continue the random stream exactly where initialMain stopped (see the file comment).
    uint randomSeed = canonicalSample.RNGState;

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

    //----------------------------------------------------------------------------------------
    // Temporal reuse (M2): merge this frame's canonical candidate with the reprojected
    // reservoir of the previous frame.  Two candidates only, generalized Talbot MIS with a
    // confidence (SPEC 4.1/4.2):
    //   c_cur = 1, c_prev = min(M_prev, mCap)
    //   m_prev = c_prev * P_prev / (P_cur + c_prev * P_prev),   m_cur = 1 - m_prev
    // with
    //   P_cur  = p_hat(Y_cur), evaluated at *this* receiver             (pHatCanonical above)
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
        const float depthCur = distance(hitPos, sceneInfo.cameraPosition);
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
            if (!IsValidNeighbor(hitNormal, candidate.hitNormal, depthCur, depthPrev))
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
        // Phase C: a previous sample whose baked radiance is exactly 0 cannot contribute anything --
        // w_prev = m_prev * p_hat_cur(Y_prev) * W_prev * J_t and p_hat is proportional to that
        // radiance (f_prev does not even reach the image without it) -- so the shift Jacobian and the
        // x1 -> x2 shadow ray can be skipped.  This is *not* "J_t happens to be 1": the weight is
        // genuinely 0 whatever J_t is.  Phase C makes this the common case: x2 on a declared light or
        // on an ordinary diffuse surface now bakes radiance = 0, so those pixels would only compute a
        // J_t and a visibility ray for a weight that is then multiplied by 0 anyway.
        const bool previousHasNoRadiance = all(previousSample.radiance == float3(0.0f));

        // temporalReuse == 0 takes the same 'previous sample unusable' path as an environment /
        // no-radiance candidate: m_prev stays 0 and w_prev stays 0.  The merge below is skipped as
        // well, so M_prev never enters M (no history: M = 1, weightSum = the canonical's only).
        if (hasPreviousSample && pushConst.temporalReuse != 0 && !previousIsEnvironment && !previousHasNoRadiance) {
            // <temporalJacobian value="1"/> (M4 default): the real shift Jacobian, computed
            // from the *previous* frame's receiver geometry (receiverSource) and this
            // pixel's (receiverTarget).  0 keeps J_t = 1, the ReSTIR GI 2021 temporal stage
            // approximation of SPEC appendix A3.
            if (pushConst.temporalJacobian != 0) {
                jacobianTemporal = shiftJacobian(hitPos, previousHitPos,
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
            const float3 toSample = previousSample.position - hitPos;
            const float  distSqToSample = dot(toSample, toSample);
            if (distSqToSample > 1e-8f && jacobianTemporal > 0.0f) {
                const float3 wiPrev = toSample / sqrt(distSqToSample);
                const float cosAtReceiverPrev = dot(wiPrev, hitNormal);
                if (cosAtReceiverPrev > 0.0f && visibleToSample(hitPos, previousSample.position)) {
                    const float3 bsdfPrev = getBSDF(materialCur, wiPrev, hitNormal,
                                                    outgoing, TBNCur, true);  // isExt, as in initialMain
                    fPrev = bsdfPrev * cosAtReceiverPrev * previousSample.radiance;
                    // Phase C: the target carries the *current receiver's* cosine, via the same helper
                    // as the canonical / spatial targets.  Re-evaluated from the candidate's own
                    // radiance L_j (previousSample.radiance) with this receiver's bsdf / cos; the stored
                    // p_hat is only used as the pulled-back P_j^<- (pPrevMapped) below.
                    pHatCurPrev = giTargetFunction(previousSample.radiance, bsdfPrev, cosAtReceiverPrev);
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

    GIReservoir reservoir = MakeGIReservoir(canonicalSample, 1.0f / pOmega, pHatCanonical, 1.0f - misWeightPrev);

    if (hasPreviousSample && pushConst.temporalReuse != 0) {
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

    // Debug channel of SPEC appendix A2 (Phase A: this pass is now the last writer of the temporal
    // reservoir, so it owns the reservoir columns and the temporal MIS columns; initialMain wrote
    // p_source / the spatial pass through defaults / linearColor = 0, spatialMain refreshes the
    // reservoir columns and the spatial MIS afterwards, shadeMain writes linearColor).  Off by
    // default: one bool test on the main path.
    if (pushConst.debugDump != 0) {
        DebugPixel_ReSTIR_GI2 debugPixel = debugBuffer[pixelIndex];
        debugPixel.W = reservoir.W;
        debugPixel.pHat = reservoir.pHat;
        debugPixel.M = reservoir.M;
        debugPixel.weightSum = reservoir.weightSum;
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
        debugBuffer[pixelIndex] = debugPixel;
    }

    storePixelData(pixelIndex, pixelData);
}

#endif // RESTIR_GI2_TEMPORAL_SLANG
