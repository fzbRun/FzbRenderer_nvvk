#ifndef RESTIR_GI2_SPATIAL_SLANG
#define RESTIR_GI2_SPATIAL_SLANG

#include "renderer/ReSTIRGI2/shaders/ReSTIR_GI2_common.slang"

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
// members would have an implementation defined (possibly 16 B padded) layout.  8 * 16 B = 128 B per
// pixel makes the tile 16 * 16 * 128 = 32 KiB, which is unambiguous and comfortably below the 48 KiB
// per-block limit of the target GPU (a full PixelData would have been 42-56 KiB depending on the
// layout rule).
struct SpatialNeighborTile {
    float4 hitPosDepth;     // xyz = x1,             w = |x1 - camera|
    float4 hitNormalMat;    // xyz = n1,             w = materialIndex (-1 is exact in a float)
    float4 samplePosPad;    // xyz = x2,             w = texCoords.y of x1 (see outgoingAndTexCoords)
    float4 sampleNormalPad; // xyz = n2
    float4 radianceAndW;    // xyz = L_o(x2, -wi),   w = W
    float4 mPHatEnvPad;     // x = M, y = pHat, z = isEnvironment, w = sourcePdf (dump only)
    // xyz = w_o at x1 (the neighbour's *receiver* outgoing direction), w = texCoords.x of x1.  Only
    // the canonical MIS round (step ② of spatialMain) reads this pair: it has to rebuild the
    // neighbour's BSDF at the neighbour's receiver, which needs that receiver's outgoing vector and
    // its UVs.  The UVs live in the two spare w lanes (y in samplePosPad.w) purely to keep the tile
    // at 8 * 16 B; both are written by every tile producer and read by nobody else.
    float4 outgoingAndTexCoords;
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
    // Step ② of the canonical MIS (Eq 38 branch (2), the m_c(Y_c) weight): neighbour j's target
    // *pulled back to and evaluated at the canonical sample* Y_c, i.e.
    //   pHatLeftCanon = p_hat_j(T_j^{-1}(Y_c)) / J* = p_hat_j(canonical radiance, neighbour BSDF) / J*
    // It is a separate evaluation -- different sample point, different receiver material, different
    // Jacobian -- and must never reuse pHatCur / pHatLeft / jacobian above (those live on Y_j).
    // 0 = the term was rejected (J* <= 0 / neighbour cosine <= 0 / degenerate distance / non finite).
    float       pHatLeftCanon;
    float       jacobianCanon;  // J* of that shift (dump only: its value is already divided into pHatLeftCanon)
    float       misWeight;  // m_j of the defensive pairwise MIS
    float       pSource;    // neighbour's sourcePdf (tile w); dump only, never read by the merge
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
    tile.samplePosPad    = float4(source.reservoir.position, source.texCoords.y);
    tile.sampleNormalPad = float4(source.reservoir.normal, 0.0f);
    tile.radianceAndW    = float4(source.reservoir.radiance, source.reservoir.W);
    // w carries the neighbour's sourcePdf through the tile so the per candidate dump can report
    // p_source_j next to W_j (Step 2: W_j * p_source_j == 1 with M == 1).  Dump only -- nothing in the
    // merge reads this component.
    tile.mPHatEnvPad     = float4(source.reservoir.M, source.reservoir.pHat,
                                  float(source.reservoir.isEnvironment), source.sourcePdf);
    tile.outgoingAndTexCoords = float4(source.outgoing, source.texCoords.x);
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
        tile.samplePosPad    = float4(pixelData.reservoir.position, pixelData.texCoords.y);
        tile.sampleNormalPad = float4(pixelData.reservoir.normal, 0.0f);
        tile.radianceAndW    = float4(pixelData.reservoir.radiance, pixelData.reservoir.W);
        tile.mPHatEnvPad     = float4(pixelData.reservoir.M, pixelData.reservoir.pHat,
                                      float(pixelData.reservoir.isEnvironment), pixelData.sourcePdf);
        tile.outgoingAndTexCoords = float4(pixelData.outgoing, pixelData.texCoords.x);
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
    if ((materialCur.materialMapIndex.x >= 0 || materialCur.materialMapIndex.y >= 0 || materialCur.materialMapIndex.z >= 0) &&
        any(pixelData.texCoords != float2(0.0f, 0.0f)))
        getBSDFTextureData(materialCur, pixelData.texCoords);

    float3 tangent, bitangent;
    orthonormalBasis(normalCur, tangent, bitangent);
    const float3x3 TBNCur = float3x3(tangent, bitangent, normalCur);

    // The canonical candidate of this pass: the sample the temporal stage handed over.  Two rounds read
    // it -- the first one (m_j(Y_j), unchanged) never looks at it, the canonical one (step ②/③ below)
    // evaluates every neighbour's target *at this sample*.  It is captured here because the merge
    // overwrites pixelData.reservoir at the end of the pass.
    //   x2_c = canonicalPos, n2_c = canonicalNormal (the shift Jacobian's sample normal),
    //   L_c  = canonicalRadiance (the radiance that pairs with the *neighbour's* BSDF in round two),
    //   p_hat(Y_c) = pHatCanonical (the target of the canonical sample at this receiver, i.e. exactly
    //   the denominator FinalizeGIResampling() left behind, so p_hat(Y_c) * W_c == weightSum_t).
    const float3 canonicalPos      = pixelData.reservoir.position;
    const float3 canonicalNormal   = pixelData.reservoir.normal;
    const float3 canonicalRadiance = pixelData.reservoir.radiance;
    const float  pHatCanonical     = pixelData.reservoir.pHat;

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
        offsetStart = min(uint(rand(randomSeed) * float(ReSTIR_GI2_NeighborOffsetCount)), uint(ReSTIR_GI2_NeighborOffsetCount - 1));

    const int2 groupMin = int2(threadIndex) - int2(groupThreadIndex);

    //------------------------------------------------------------------------------------------
    // Gather phase: only the G-buffer decides whether a neighbour enters the stream
    //------------------------------------------------------------------------------------------
    SpatialCandidate candidates[ReSTIR_GI2_MaxSpatialNeighbors];
    int mergedCount = 0;   // k
    // Phase D follow-up (statistics only: these counters never feed a weight, a sample or the RNG).
    // `rejectReason` is written by the *else* branches of the validity chain below; 1 = shift Jacobian,
    // 2 = receiver cosine / degenerate distance, 3 = visibility ray, 4 = environment sample.  0 means
    // the candidate was evaluated successfully (it may still have pHat == 0 if its radiance is 0).
    int rejJacobian      = 0;
    int rejCosOrDistance = 0;
    int rejVisibility    = 0;
    int rejEnvironment   = 0;
    // Step ② statistics only: candidates whose canonical term p_hat_j(T_j^{-1}(Y_c)) / J* was rejected
    // (J* <= 0, neighbour cosine <= 0, degenerate neighbour -> Y_c distance, non finite quotient).  A
    // rejected term is 0 in the step ③ sum, i.e. "no pulled back target", never a skip.
    int rejCanonical     = 0;
    int rejCanonicalOccluded = 0;   // statistics only: step ② rejected by visibility alone

    for (int i = 0; i < neighborCount; ++i) {
        const uint offsetIndex = (offsetStart + uint(i)) % uint(ReSTIR_GI2_NeighborOffsetCount);
        const int2 neighborPixel = (pushConst.diagSelfNeighbor != 0)
                                       ? int2(threadIndex)
                                       : int2(threadIndex) + getNeighborOffset(offsetIndex);

        // These are the only legal early outs (SPEC 3.5): bounds and geometry, never sample content.
        if (any(neighborPixel < int2(0, 0)) || any(neighborPixel >= int2(screenSize))) continue;

        const SpatialNeighborTile neighbor = getNeighborTile(neighborPixel, groupMin, sceneInfo.cameraPosition);
        const int neighborMaterialIndex = int(neighbor.hitNormalMat.w);
        if (neighborMaterialIndex < 0) continue;   // no surface behind that pixel (G-buffer only, V18)

        const float3 neighborHitPos = neighbor.hitPosDepth.xyz;
        const float  depthNeighbor = neighbor.hitPosDepth.w;
        if (!IsValidNeighbor(normalCur, neighbor.hitNormalMat.xyz, depthCur, depthNeighbor)) continue;   // normal > 0.5 dot, relative depth < 0.1 (SPEC 3.5 / guide 9.2)

        SpatialCandidate candidate;
        candidate.reservoir  = tileToReservoir(neighbor);
        candidate.pSource    = neighbor.mPHatEnvPad.w;
        candidate.f          = float3(0.0f);
        candidate.pHatCur    = 0.0f;
        candidate.pHatLeft   = 0.0f;
        candidate.jacobian   = 0.0f;
        candidate.pHatLeftCanon = 0.0f;
        candidate.jacobianCanon = 0.0f;
        candidate.misWeight  = 0.0f;

        // Phase D follow-up: reason bookkeeping for the statistics below (see the counters' comment).
        int rejectReason = 0;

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
                        const bool visible = (pushConst.spatialVisibility == 0) || visibleToSample(receiverCur, candidate.reservoir.position);
                        if (visible) {
                            // f(Y_j) and p_hat_cur(Y_j) share this single BSDF evaluation
                            // (SPEC 2.2 / V11 / V12), exactly like the canonical candidate's.
                            // P_j^cur is *re-evaluated* here: the candidate's own stored radiance L_j
                            // with THIS receiver's bsdf / cos.  Never this pixel's radiance, and never
                            // the neighbour's stored p_hat -- that one only enters as the pulled-back
                            // P_j^<- below.  Do not "optimise" it back into a reuse of the stored value.
                            const float3 bsdf = getBSDF(materialCur, wi, normalCur, pixelData.outgoing,
                                                        TBNCur, true /* isExt: always true here */);
                            // Phase C: the MIS target carries the receiver cosine (the same helper as
                            // the canonical / temporal targets); f stays bsdf * cos * L_o.
                            candidate.pHatCur = giTargetFunction(candidate.reservoir.radiance, bsdf, cosAtReceiver);
                            candidate.f = bsdf * cosAtReceiver * candidate.reservoir.radiance;
                            candidate.pHatLeft = candidate.reservoir.pHat / jacobian;   // p_hat_{<-j}
                            candidate.jacobian = jacobian;
                            if (!isfinite(candidate.pHatCur) || candidate.pHatCur < 0.0f) candidate.pHatCur = 0.0f;
                            if (!isfinite(candidate.pHatLeft) || candidate.pHatLeft < 0.0f) candidate.pHatLeft = 0.0f;
                        }
                        else rejectReason = 3; // statistics only
                    } else rejectReason = 2; // statistics only: receiver cosine <= 0
                } else rejectReason = 2; // statistics only: degenerate receiver distance
            } else rejectReason = 1; // statistics only: shift Jacobian rejected
        } else rejectReason = 4; // statistics only: environment sample

        //------------------------------------------------------------------------------------------
        // Step ② of the canonical MIS: neighbour j's target evaluated at the *canonical* sample
        //------------------------------------------------------------------------------------------
        // Eq 38's canonical branch needs p_hat_{<-j}(Y_c) = p_hat_j(T_j^{-1}(Y_c)) / |dT_j/dx|, i.e. the
        // same pull-back as candidate.pHatLeft, but with the sample point replaced by Y_c = (x2_c, L_c)
        // and the *neighbour's* receiver (its material / normal / outgoing / TBN).  It is the dual of
        // the first round ("this receiver + the neighbour's radiance" -> "the neighbour's receiver +
        // the canonical's radiance"), so it is a separate BSDF evaluation and a separate
        // shiftJacobian() call.  candidate.jacobian belongs to the shift that carries Y_j here and must
        // NOT be reused: the sample point is a different one.
        //
        // Independent of the first round's validity: a candidate whose own sample is occluded / an
        // environment sample can still have a perfectly good target at Y_c, and vice versa.  A rejected
        // term is 0, which is exactly "p_hat_j(T_j^{-1}(Y_c)) = 0" in the step ③ sum; the candidate
        // stays in the neighbour set (the sample content never changes C, SPEC 3.5 / V1).
        // p_hat(Y_c) == 0 makes every term 0 as well (the step ③ denominator would be p_hat(Y_c) = 0),
        // so the round is skipped in that case -- that is the step ④ early out below.
        if (pHatCanonical > 0.0f) {
            uint        canonicalJacobianReason = kJacobianRejectNone;
            const float jacobianCanon = shiftJacobian(receiverCur, neighborHitPos, canonicalPos,
                                                      canonicalNormal, canonicalJacobianReason);
            candidate.jacobianCanon = jacobianCanon;
            if (jacobianCanon > 0.0f) {
                const float3 toCanonical = canonicalPos - neighborHitPos;
                const float  distSqCanon = dot(toCanonical, toCanonical);
                if (distSqCanon > 1e-8f) {
                    const float3 wiCanon = toCanonical / sqrt(distSqCanon);
                    const float cosAtNeighbor = dot(neighbor.hitNormalMat.xyz, wiCanon);
                    // Round 2 must gate on visibility as well (GRIS "On Visibility"): an occluded
                    // shift would still keep a positive p_hat_j(T_j^-1(Y_c)), so this candidate
                    // subtracts its share from m_c while its own w_j is 0 (the `visible` gate of
                    // round 1) -- the pixel silently loses that share, i.e. it goes darker exactly
                    // where x1j -> x2c is blocked (creases / contact edges / penumbra).
                    // Same switch as round 1, so <spatialVisibility value="0"/> still reproduces
                    // the old (biased) numbers for an A/B.
                    const bool canonicalVisible = (pushConst.spatialVisibility == 0) || visibleToSample(neighborHitPos, canonicalPos);
                    if (cosAtNeighbor > 0.0f && canonicalVisible) {
                        // The neighbour's receiver material, rebuilt from its own G-buffer material
                        // index and its own UVs -- the same construction as materialCur above for this
                        // pixel (a separate compute entry point has no CallablePayload to reuse).
                        const float2 neighborTexCoords =
                            float2(neighbor.outgoingAndTexCoords.w, neighbor.samplePosPad.w);
                        BSDFMaterial materialNeighbor = sceneInfo.materials[neighborMaterialIndex];
                        if ((materialNeighbor.materialMapIndex.x >= 0 || materialNeighbor.materialMapIndex.y >= 0 ||
                             materialNeighbor.materialMapIndex.z >= 0) &&
                            any(neighborTexCoords != float2(0.0f, 0.0f)))
                            getBSDFTextureData(materialNeighbor, neighborTexCoords);
                        float3 tangentNeighbor, bitangentNeighbor;
                        orthonormalBasis(neighbor.hitNormalMat.xyz, tangentNeighbor, bitangentNeighbor);
                        const float3x3 TBNNeighbor =
                            float3x3(tangentNeighbor, bitangentNeighbor, neighbor.hitNormalMat.xyz);
                        const float3 bsdfCanon = getBSDF(materialNeighbor, wiCanon, neighbor.hitNormalMat.xyz,
                                                         neighbor.outgoingAndTexCoords.xyz, TBNNeighbor,
                                                         true /* isExt: always true here */);
                        // Same target helper, same cosine convention as the first round: this is
                        // p_hat_j at the *point that maps to* Y_c, on the neighbour's receiver.
                        const float pHatCanonJ = giTargetFunction(canonicalRadiance, bsdfCanon, cosAtNeighbor);
                        // Divide by J exactly like the first round's p_hat_{<-j}; J is multiplied in
                        // w_j and divided here and nowhere else (SPEC 5 / A1).
                        const float pLeftCanon = pHatCanonJ / jacobianCanon;
                        if (isfinite(pLeftCanon) && pLeftCanon > 0.0f)
                            candidate.pHatLeftCanon = pLeftCanon;
                        else
                            ++rejCanonical; // non finite / non positive quotient
                    } else {                     // cosine <= 0, or the x1j -> x2c segment is occluded
                        ++rejCanonical;
                        if (cosAtNeighbor > 0.0f) ++rejCanonicalOccluded;   // cosine passed => it was V
                    }
                } else ++rejCanonical;          // degenerate neighbour receiver -> Y_c distance
            } else ++rejCanonical;              // J* rejected (back side / degenerate / non finite)
        }

        // Statistics only: a candidate that failed the validity chain keeps m_j = 0 and is still
        // counted in C (SPEC 3.5 / V1: the neighbour set must not depend on the sample content).
        if (rejectReason == 1)      ++rejJacobian;
        else if (rejectReason == 2) ++rejCosOrDistance;
        else if (rejectReason == 3) ++rejVisibility;
        else if (rejectReason == 4) ++rejEnvironment;

        // Even an occluded / degenerate / environment candidate enters the stream with w_j = 0 and is
        // counted in M (SPEC 3.5 / V1).  This is why it is appended unconditionally: whether the
        // candidate could produce a non zero weight is *not* allowed to change the neighbour set.
        candidates[mergedCount] = candidate;
        ++mergedCount;
    }

    // B4 diagnostic: give every candidate the canonical's (W, p_hat_<-) pair, so m_j and w_j use one
    // set of quantities and the only difference left between a candidate and the canonical is the
    // sample position.  Deliberately not an estimator -- a bisection probe only.
    if (pushConst.diagForcePairOwn != 0) {
        const float pHatOwn = pixelData.reservoir.pHat;
        const float WOwn = (pixelData.sourcePdf > 0.0f) ? (1.0f / pixelData.sourcePdf) : 0.0f;
        for (int i = 0; i < mergedCount; ++i) {
            candidates[i].pHatLeft        = pHatOwn;
            candidates[i].reservoir.W     = WOwn;
        }
    }

    //------------------------------------------------------------------------------------------
    // MIS + merge phase (SPEC 4.2, |R| = 1)
    //------------------------------------------------------------------------------------------
    // C is the number of candidates in this pass, C = 1 + k.  It is a *count*, never a confidence
    // (SPEC 4.3(2), B2 ruling): feeding a confidence sum into C breaks sum_i m_i = 1 by construction.
    const float C = float(1 + mergedCount);

    // Phase B guard (near-specular reuse): a BSDF-sampled direction that is perfectly valid for its
    // own receiver can fall outside the *current* receiver's BSDF support.  p_hat_cur is then exactly
    // 0 (or numerically so), the pairwise denominator collapses towards (C-1)*p_hat_left, and the
    // candidate would be handed a full 1/C of the MIS budget while its own w_j is ~0: the canonical
    // share shrinks and a later W = weightSum / p_hat could divide by ~0.  Treat such a candidate as
    // "cannot produce y": m_j = 0, hence w_j = 0, and it is still merged (M += M_j).  The canonical
    // branch of step ③ is unaffected by this guard: it is evaluated on y = Y_c, i.e. from p_hat(Y_c)
    // and the step ② terms, never from m_j.  The guard is counted into the mis-stats record (rec3.w).
    const float kMinPHatCur = 1e-8f;
    int nearSpecularGuarded = 0;    // statistics only
    float misSum = 0.0f;
    int zeroWeightCandidates = 0;   // statistics only: candidates with m_j == 0 (see the record layout)
    for (int i = 0; i < mergedCount; ++i) {
        // m_j = (C-1)/C * P_j^<- / (P_j^cur + (C-1) * P_j^<-)
        // A candidate that cannot produce y has P_j^cur = P_j^<- = 0, so m_j = 0 and its share falls
        // back to the canonical candidate (SPEC 3.5: "m_i = 0 when source i cannot produce y").
        const float denominator = candidates[i].pHatCur + (C - 1.0f) * candidates[i].pHatLeft;
        candidates[i].misWeight = (denominator > 0.0f) ? ((C - 1.0f) / C) * candidates[i].pHatLeft / denominator : 0.0f;
        if (!(candidates[i].pHatCur > kMinPHatCur) && candidates[i].misWeight > 0.0f) {
            candidates[i].misWeight = 0.0f;   // Phase B guard, see the comment above
            ++nearSpecularGuarded;            // statistics only
        }
        misSum += candidates[i].misWeight;
        if (candidates[i].misWeight == 0.0f) ++zeroWeightCandidates;   // statistics only
    }
    // misSum (= sum_j m_j(Y_j)) is deliberately NOT turned into a canonical weight any more: it is only
    // a same-y identity, and every m_j above was evaluated on its own sample Y_j.  It stays as the
    // dump contrast term (spatialMisSum); the weight that is actually used is computed below from Y_c.

    //------------------------------------------------------------------------------------------
    // Step ③: the canonical weight m_c(Y_c), Eq 38 branch (2)
    //------------------------------------------------------------------------------------------
    //   m_c(y) = 1/C + (1/C) * sum_j p_hat(y) / (p_hat(y) + (C-1) * p_hat_{<-j}(y))
    // and the `1 - sum` shape below is the same expression rewritten algebraically *at one and the same
    // y*.  That "same y" is the entire point: every term here is evaluated on y = Y_c (the p_hat(Y_c)
    // denominator plus the step ② terms p_hat_{<-j}(Y_c) / J*), never on a Y_j.
    //
    // 1 - sum_j m_j(Y_j) would be a different number: it silently assumes the candidate's own sample is
    // the same y, so a candidate that cannot produce Y_c still hands its share to the canonical -- and
    // the change of that share between "neighbour valid" and "neighbour invalid" is exactly the
    // k-dependent bias this pass used to have.
    float misSumAtYc   = 0.0f;
    float misWeightCur = 1.0f;
    bool  canonicalEarlyOut = false;
    if (pHatCanonical > 0.0f) {
        for (int i = 0; i < mergedCount; ++i) {
            const float pLeftCanon = candidates[i].pHatLeftCanon;
            if (!(pLeftCanon > 0.0f)) continue;   // rejected / zero target: contributes nothing
            // p_hat(Y_c) > 0 here, so the denominator is strictly positive and cannot divide by 0.
            misSumAtYc += ((C - 1.0f) / C) * pLeftCanon / (pHatCanonical + (C - 1.0f) * pLeftCanon);
        }
        misWeightCur = clamp(1.0f - misSumAtYc, 0.0f, 1.0f);
    } else {
        // Step ④: p_hat(Y_c) == 0, i.e. the canonical sample's own target is empty (a BSDF ray that
        // ended on an ordinary surface or on the black background).  Eq 38 (2) then gives m_c = 1/C
        // exactly -- the p_hat(y) numerator of every term vanishes -- so the canonical keeps 1/C of the
        // budget instead of absorbing the whole share of the neighbours.  w_c = m_c * weightSum_t is 0
        // either way (weightSum_t == 0 when p_hat(Y_c) == 0), so this branch changes no energy on the
        // canonical side; it only stops the neighbours from being under-weighted.  Step ② is skipped
        // (its result cannot enter the sum), which is why the share of skipping pixels is measurable.
        misWeightCur = 1.0f / C;
        canonicalEarlyOut = true;
    }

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
    const float canonicalWeightSum = misWeightCur * pixelData.reservoir.weightSum;   // = w_c
    float sumWj = 0.0f;   // Phase E dump only (sum_j w_j)
    reservoir.weightSum = canonicalWeightSum;
    float3 integrandSelected = pixelData.f;   // f(Y_c) until a neighbour replaces it
    bool selectedNeighbour = false;           // statistics only (the record layout below)

    for (int i = 0; i < mergedCount; ++i) {
        // w_j = m_j * P_j^cur * W_j * J_j.  J_j is multiplied here and divided in pHatLeft above:
        // those are the only two appearances of J in the whole pass (SPEC 5 / A1).
        float Wj = candidates[i].reservoir.W;
        // B3 diagnostic: deliberately inconsistent -- neighbour sample weighted with OUR 1/pdf.
        if (pushConst.diagForceWOwn != 0) Wj = 1.0f / pixelData.sourcePdf;
        const float weight = candidates[i].misWeight * candidates[i].pHatCur * Wj * candidates[i].jacobian;
        GIReservoir candidate = candidates[i].reservoir;
        // The candidate's p_hat must be the one at *this* receiver, because it becomes the denominator
        // of FinalizeGIResampling() if the candidate is selected (SPEC 3.3).
        candidate.pHat = candidates[i].pHatCur;
        if (pushConst.debugDump != 0)
            sumWj += weight;   // Phase E dump only; a uniform branch, no effect on the merge
        if (CombineGIReservoirs(reservoir, candidate, weight, randomSeed)) {
            integrandSelected = candidates[i].f;   // V12: f(z) has to belong to the selected sample
            selectedNeighbour = true;              // statistics only
        }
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
        // Phase E: per candidate columns (W_j, J_j, p_hat_cur, p_hat_<-j, m_j, visibility) and the
        // spatial summary w_c / sum_j w_j.  An unused slot keeps J = 0 (impossible for a valid
        // candidate); visibility = 1 iff the candidate passed the validity chain.
        // Step 2 dump only: candPsrc / candM carry p_source_j and M_j of the same slots (x/y/z = slot
        // 0/1/2, w unused).  Neither value is read by the merge above, so this block cannot change a
        // weight, a sample or the RNG stream.
        float candPsrc[ReSTIR_GI2_DumpCandidateCount] = {0.0f, 0.0f, 0.0f};
        float candM[ReSTIR_GI2_DumpCandidateCount] = {0.0f, 0.0f, 0.0f};
        // Step ② / ③ dump only: the canonical round.  pLeftCanon.xyz and jacobianCanon.xyz are the
        // same three candidate slots as candA / candB; canonMis carries the step ③ sum, the step ④
        // early out flag and the rejected-term count.  Nothing here is read by the merge.
        float candPLeftCanon[ReSTIR_GI2_DumpCandidateCount] = {0.0f, 0.0f, 0.0f};
        float candJacobianCanon[ReSTIR_GI2_DumpCandidateCount] = {0.0f, 0.0f, 0.0f};
        for (int i = 0; i < ReSTIR_GI2_DumpCandidateCount; ++i) {
            if (i < mergedCount) {
                debugPixel.candA[i] = float4(candidates[i].reservoir.W, candidates[i].jacobian,
                                             candidates[i].pHatCur, candidates[i].pHatLeft);
                debugPixel.candB[i] = float2(candidates[i].misWeight,
                                             (candidates[i].jacobian > 0.0f) ? 1.0f : 0.0f);
                candPsrc[i] = candidates[i].pSource;
                candM[i]   = candidates[i].reservoir.M;
                candPLeftCanon[i]   = candidates[i].pHatLeftCanon;
                candJacobianCanon[i] = candidates[i].jacobianCanon;
            } else {
                debugPixel.candA[i] = float4(0.0f, 0.0f, 0.0f, 0.0f);
                debugPixel.candB[i] = float2(0.0f, 0.0f);
            }
        }
        debugPixel.candPsrc = float4(candPsrc[0], candPsrc[1], candPsrc[2], 0.0f);
        debugPixel.candM    = float4(candM[0], candM[1], candM[2], 0.0f);
        debugPixel.pLeftCanon = float4(candPLeftCanon[0], candPLeftCanon[1], candPLeftCanon[2],
                                       candPLeftCanon[0] + candPLeftCanon[1] + candPLeftCanon[2]);
        debugPixel.jacobianCanon = float4(candJacobianCanon[0], candJacobianCanon[1], candJacobianCanon[2], 0.0f);
        debugPixel.canonMis = float4(misSumAtYc, canonicalEarlyOut ? 1.0f : 0.0f, float(rejCanonical),
                                     float(rejCanonicalOccluded));
        debugPixel.wCanonical = canonicalWeightSum;
        debugPixel.sumWj = sumWj;
        // H test (dump only, never read back into a weight): the canonical's pHat before the merge.
        debugPixel.canonical = float4(pHatCanonical, 0.0f, 0.0f, 0.0f);
        debugBuffer[pixelIndex] = debugPixel;
    }

    // Phase D follow-up (measurement only, env RESTIR_GI2_MIS_STATS): the per pixel MIS bookkeeping,
    // see the record layout at the misStatsBuffer declaration in ReSTIR_GI2_common.slang.  Nothing in
    // this block feeds back into a weight, a sample or the random stream.
    if (pushConst.misStats != 0) {
        const uint base = 4u * pixelIndex;
        const int  rejectedAfterMIS = rejJacobian + rejCosOrDistance + rejVisibility + rejEnvironment;
        // C_valid: the sources that could actually have produced y, i.e. the canonical plus every
        // candidate that passed the validity chain (J > 0 && visible && cos > 0).  The MIS denominator
        // uses the constant proxy (C - 1) instead, so ratio = C_used / C_valid > 1 measures the
        // "denominator counts sources that cannot contribute" hypothesis directly.
        const int   validCandidates = mergedCount - rejectedAfterMIS;
        const float cValid = float(1 + validCandidates);
        const float cRatio = (cValid > 0.0f) ? (C / cValid) : 0.0f;
        misStatsBuffer[base + 0u] = float4(misWeightCur + misSum, misSum, float(rejectedAfterMIS), C);
        misStatsBuffer[base + 1u] = float4(float(rejJacobian), float(rejCosOrDistance),
                                           float(rejVisibility), float(rejEnvironment));
        misStatsBuffer[base + 2u] = float4(misWeightCur, float(zeroWeightCandidates),
                                           selectedNeighbour ? 1.0f : 0.0f, float(mergedCount));
        misStatsBuffer[base + 3u] = float4(cValid, cRatio, float(validCandidates),
                                           float(nearSpecularGuarded));
    }

    storePixelData(pixelIndex, pixelData);
}

#endif // RESTIR_GI2_SPATIAL_SLANG
