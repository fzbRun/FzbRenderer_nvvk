#ifndef RESTIR_GI2_SHADE_SLANG
#define RESTIR_GI2_SHADE_SLANG

#include "renderer/ReSTIRGI2/shaders/ReSTIR_GI2_common.slang"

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
    const float3 directTerm = pixelData.emissive + pixelData.directLight;
    float3       reservoirTerm = float3(0.0f);

    // M5b directOnly: with the switch on the whole GI term is skipped (both the mode 0 f/p_source and
    // the mode 1 f*W form), so the image is emissive + direct(NEE at x1) only.  With directOnly == 0
    // the extra operand is constant true and the branch is exactly the old one.
    if (pushConst.directOnly == 0 && pixelData.materialIndex >= 0 && pixelData.reservoir.M > 0.0f) {
        if (pushConst.mode == 0) {
            // No reservoir: the plain canonical estimator f(z) / p_omega.
            reservoirTerm = pixelData.f / pixelData.sourcePdf;
        } else {
            // Through the reservoir: f(z) * W, with W = weightSum / p_hat(z) (SPEC 3.3).
            reservoirTerm = pixelData.f * pixelData.reservoir.W;
        }
    }

    float3 result = directTerm + reservoirTerm;

    // Phase C acceptance (env RESTIR_GI2_TERM_STATS, default 0 = completely inert): one float2 per
    // pixel, (direct, reservoir), summed on the CPU into one "term stats" line per frame.  The two
    // buckets are exactly the two halves of the line above, so
    //     direct + reservoir == the untonemapped shaded result of this pixel
    // and their shares of the image mean therefore add up to 100%.
    //   * direct    = emissive (L_e seen directly at x1) + directLight (the NEE at x1)
    //   * reservoir = f(z) * W (mode 1) or f(z) / p_source (mode 0), i.e. everything the second
    //                 bounce contributes.  Phase A (default neeAtX1 = 0): this is the *direct light*
    //                 sampled by the BSDF, i.e. nonzero wherever x2 landed on an emissive body (the
    //                 declared lights included, rule 1 being gated off); an ordinary surface is 0.
    // Written *before* the accumulate block below, so the number is the single frame estimate.
    if (pushConst.termStats != 0) {
        termStatsBuffer[pixelIndex] = float2(luminance(directTerm), luminance(reservoirTerm));
    }

    // SPEC 3.6: linear HDR debug channel.  This is the *pre tonemap* radiance of this frame
    // (emissive + direct + f(z) * W, or f(z)/p_source in mode 0), which is what an unbiased energy
    // comparison needs: an 8-bit tonemapped image goes through a concave mapping and already reads
    // -18% at 1 spp.  Written before the accumulate block below so the value is the single frame
    // estimate; the read-modify-write keeps the reservoir columns that initialMain wrote.
    if (pushConst.debugDump != 0) {
        DebugPixel_ReSTIR_GI2 debugPixel = debugBuffer[pixelIndex];
        // Phase E: RESTIR_GI2_DUMP_ACCUM = 1 turns the three linear columns into the *accumulated*
        // (converged) color.  This mirrors exactly what the accumulate block below computes -- same
        // NaN guard, same sampleCount -- without touching it or the shaded image.
        float3 debugColor = result;
        if (pushConst.dumpAccum != 0 && pushConst.accumulate != 0) {
            float3 accumulator = result;
            if (any(isnan(accumulator)) || any(isinf(accumulator)))
                accumulator = float3(0.0f);
            debugColor = (pixelData.accum + accumulator) / float(pixelData.sampleCount + 1u);
        }
        debugPixel.linearColor =
            any(isnan(debugColor)) || any(isinf(debugColor)) ? float3(0.0f) : debugColor;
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

#endif // RESTIR_GI2_SHADE_SLANG
