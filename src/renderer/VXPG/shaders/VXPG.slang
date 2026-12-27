// VXPG - the integrator. This is the port of the reference "Guide + BSDF" sample mode
// (sample_stragegy == 4 of vxguiding-gi.slang): one BSDF sampled ray and one guided ray are
// traced from the primary vertex, both are combined with one-sample/balance/power MIS, and
// the guided sample is only accepted when its hit lies inside the sampled voxel. x2->x3 is
// the second-bounce VXPG power guide mixed with BSDF by one-sample 50/50 MIS. Gate 2b extends
// the same global-root power guide to every deeper x_k->x_{k+1} step (beyond-paper extension).
// VXPG-I1: compile-time specialization of the canonical hot configuration.
// VXPGRenderer::compileAndCreateShaders compiles this file twice: once without
// VXPG_HOT_CONFIG (generic entry, all values from push constants) and once with
// VXPG_HOT_CONFIG=1 (hot entry, canonical E9 veach/staircase configuration).
// Both compilations share the same body in vxpgIntegratorMain below.
#ifndef VXPG_HOT_CONFIG
#define VXPG_HOT_CONFIG 0
#endif

#if VXPG_HOT_CONFIG
#define VXPG_INTEGRATOR_SPP 1
#define VXPG_INTEGRATOR_MAX_DEPTH 5
#define VXPG_INTEGRATOR_MIS_MODE 1
#define VXPG_INTEGRATOR_FLAGS 2561
#else
#define VXPG_INTEGRATOR_SPP (pushConst.spp)
#define VXPG_INTEGRATOR_MAX_DEPTH (pushConst.maxDepth)
#define VXPG_INTEGRATOR_MIS_MODE (pushConst.misMode)
#define VXPG_INTEGRATOR_FLAGS (pushConst.flags)
#endif

#include "renderer/VXPG/shaders/VXPGCommon.slang"

// Candidate guide-support gate: positive-ray slab test against the unshifted leaf surface sub-box.
bool rayIntersectsAABB(float3 origin, float3 direction, float3 bmin, float3 bmax)
{
    if (any(isnan(direction)) || any(isinf(direction))) return false;
    const float e = 1e-6;
    float tEnter = 0.0;
    float tExit = 1e30;
    for (int axis = 0; axis < 3; ++axis)
    {
        const float o = origin[axis];
        const float d = direction[axis];
        const float mn = bmin[axis] - e;
        const float mx = bmax[axis] + e;
        if (abs(d) < 1e-8)
        {
            if (o < mn || o > mx) return false;
            continue;
        }
        const float inv = 1.0 / d;
        float a = (mn - o) * inv;
        float b = (mx - o) * inv;
        if (a > b) { const float tmp = a; a = b; b = tmp; }
        tEnter = max(tEnter, a);
        tExit = min(tExit, b);
        if (tEnter > tExit) return false;
    }
    return tExit >= tEnter;
}

void vxpgDiagInc(bool enabled, uint index)
{
    if (enabled) InterlockedAdd(diagnostics[index], 1u);
}

void vxpgIntegratorMain(uint2 threadIndex)
{
    threadIndex += pushConst.dispatchOffset;
    if (any(threadIndex >= pushConst.screenSize))
        return;

    SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    uint seed = xxhash32(uint3(threadIndex, uint(pushConst.randomFrameIndex)));
    int2 pixel = int2(threadIndex);
    float2 launchSize = float2(pushConst.screenSize);

    float3 accumulated = float3(0.0);
    int spp = max(VXPG_INTEGRATOR_SPP, 1);

    for (int sampleIndex = 0; sampleIndex < spp; ++sampleIndex)
    {
        float rnd0 = rand(seed);
        float rnd1 = rand(seed);
        float2 jitter = (pushConst.frameIndex == 0 && sampleIndex == 0) ? float2(0.5, 0.5) : float2(rnd0, rnd1);

        float2 clipCoords = (float2(threadIndex) + jitter) / launchSize * 2.0 - 1.0;
        float4 viewCoords = mul(float4(clipCoords, 1.0, 1.0), sceneInfo.projInvMatrix);
        viewCoords /= viewCoords.w;

        RayDesc cameraRay;
        cameraRay.Origin = sceneInfo.cameraPosition;
        cameraRay.Direction = normalize(mul(float4(normalize(viewCoords.xyz), 0.0), sceneInfo.viewInvMatrix).xyz);
        cameraRay.TMin = 0.001;
        cameraRay.TMax = INFINITE;

        //if (pushConst.frameIndex == 0 && all(threadIndex >= uint2(635, 355)) && all(threadIndex <= uint2(645, 365))) {
        //    printf("pixel: %d %d\n", pixel.x, pixel.y);
        //}

        VXPGHit primary = VXPG_TraceRay(cameraRay);
        if (!primary.hit){
            accumulated += VXPG_RayMiss(cameraRay.Direction);
            continue;
        }

        CallablePayload primaryPayload;
        VXPG_MakePayload(primaryPayload, primary, -cameraRay.Direction, seed, sceneInfo);
        primaryPayload.isExt = true;

        // Debug view of the guiding structure (VXPG_DEBUG=16):
        //   red   : VPL count of the primary hit voxel (0.25 -> 1)
        //   green : superpixel assigned for this pixel
        //   blue  : fraction of the superpixel's clusters that are usable (weight and a valid root)
        if ((VXPG_INTEGRATOR_FLAGS & 32) != 0){
            // "Is guiding data available at this pixel?" view:
            //   red   : VPLs in the visible voxel (light injection reached this region)
            //   green : accumulated weight sum(T * Phi) of the pixel's superpixel
            //   blue  : the superpixel's dominant cluster has a valid light tree root
            const int3 voxel = VXPG_WorldToVoxelID(primary.position);
            const float r = saturate(float(voxelVplCount[VXPG_FlatIndex(voxel)]) * 0.25);
            const int sp = VXPG_SelectSpixel(pixel);   // -1 for background pixels

            float g = 0.0;
            float b = 0.0;
            if (sp >= 0)   // never index the top level tree with the -1 sentinel
            {
                const int offset = sp * VXPG_TOP_LEVEL_STRIDE;
                // Log scale: the accumulated weights are fixed point (x1000), so a linear 1e-3 scale
                // saturates to white as soon as any guiding data exists.
                const float total = max(topLevelTree[offset + 1], 0.0);
                g = saturate(log2(1.0 + total) * 0.0625);   // 0 at 0, ~0.6 at 1e3, 1 at 6.4e4

                // Blue: fraction of the superpixel's clusters that hold weight and own a valid light
                // tree root, i.e. how much of the 32 cluster distribution is actually usable.
                int usableClusters = 0;
                for (int c = 0; c < VXPG_CLUSTER_COUNT; ++c)
                {
                    const float w = topLevelTree[offset + VXPG_TOP_LEVEL_LEAF_OFFSET + c];
                    if (w > 0.0 && clusterRoots[c] >= 0)
                        ++usableClusters;
                }
                b = float(usableClusters) / float(VXPG_CLUSTER_COUNT);
            }

            outImage[pixel] = float4(r, g, b, 1.0);
            continue;
        }

        // Debug view of the guide sampler (VXPG_DEBUG=32):
        //   red   : SampleVoxelGuiding produced a valid sample
        //   green : the top level tree returned a cluster
        //   blue  : the light tree traversal reached a leaf
        if ((VXPG_INTEGRATOR_FLAGS & 64) != 0)
        {
            float topProb = 0.0f;
            int sp = VXPG_SelectSpixel(pixel);
            int cluster = VXPG_SampleTopLevelTree(sp, rand(seed), topProb);
            float blue = 0.0;
            if (cluster >= 0 && clusterRoots[cluster] >= 0)
            {
                float bottomProb = 0.0f;
                uint leaf = VXPG_TraverseTree(uint(clusterRoots[cluster]), rand(seed), bottomProb);
                blue = (leaf != VXPG_INVALID_INDEX && bottomProb > 0.0f) ? 1.0 : 0.0;
            }
            VXPGGuideSample guide = VXPG_SampleVoxelGuiding(pixel, primary.position, primaryPayload.hitNormal, VXPG_WorldToVoxelID(primary.position), seed);
            outImage[pixel] = float4(guide.valid ? 1.0 : 0.0, (cluster >= 0) ? 1.0 : 0.0, blue, 1.0);
            continue;
        }

        // Direct lighting of the camera visible vertex.
        {
            CallablePayload neePayload = primaryPayload;
            accumulated += VXPG_DirectionalLightPT(neePayload, sceneInfo);
        }

        int3 primaryVoxel = VXPG_WorldToVoxelID(primary.position);
        const bool useBsdfBranch = (VXPG_INTEGRATOR_FLAGS & 8) == 0;
        const bool useGuideBranch = (VXPG_INTEGRATOR_FLAGS & 16) == 0;

        // Path length in vertices (1 = primary only). x1->x2 is traced by both first-bounce
        // techniques; x2->x3 uses the second-bounce power guide/BSDF one-sample MIS below;
        // vertices beyond x3 use plain BSDF + NEE.
        const int maxPathVertices = max(VXPG_INTEGRATOR_MAX_DEPTH, 1);
        const int extraBounces = clamp(maxPathVertices - 2, 0, 8);
        const bool traceIndirect = maxPathVertices >= 2;
        const bool primaryDelta = VXPG_IsDeltaMaterial(primaryPayload.material);
        // VXPG_DEBUG=65536 -> flags bit 17: ideal delta-material mask (red=Conductor,
        // green=Dielectric, black=continuous BSDF) for the targeted MIS energy test.
        if ((VXPG_INTEGRATOR_FLAGS & 131072) != 0)
        {
            outImage[pixel] = float4(primaryPayload.material.type == MaterialType::Conductor ? 1.0 : 0.0,
                                     primaryPayload.material.type == MaterialType::Dielectric ? 1.0 : 0.0,
                                     primaryDelta ? 1.0 : 0.0, 1.0);
            return;
        }
        // Guiding only makes sense for shading points inside the camera centred voxel domain.
        // An ideal Conductor/Dielectric has a discrete direction law, so the continuous guide
        // has zero density on it and must not be mixed into its MIS weight.
        const bool guideUsable = ((VXPG_INTEGRATOR_FLAGS & 1) != 0) && traceIndirect && !primaryDelta
                              && VXPG_PositionInDomain(primary.position);

        // Guide pdf breakdown (VXPG_DEBUG=512): which factor of guide.pdf is off.
        //   red   = log2(1 + guide.pdf) / 25
        //   green = p(leaf | cluster)          (0..1)
        //   blue  = p(cluster | pixel) * 32    (1 = uniform over the 32 clusters)
        if ((VXPG_INTEGRATOR_FLAGS & 1024) != 0)
        {
            VXPGGuideSample g = VXPG_SampleVoxelGuiding(pixel, primary.position, primaryPayload.hitNormal, primaryVoxel, seed);
            float leafProb = 0.0;
            float clusterProb = 0.0;
            if (g.valid)
            {
                int3 gv = g.voxel;
                uint gflat = VXPG_FlatIndex(gv);
                uint gslot = voxelLeaf[gflat];
                if (gslot != VXPG_INVALID_INDEX)
                {
                    uint gleaf = VXPG_LeafNodeIndex(gslot);
                    int gcluster = VXPG_ClusterOfLeafSlot(gslot);
                    if (gcluster >= 0 && clusterRoots[gcluster] >= 0)
                        leafProb = VXPG_TreePathProbability(uint(clusterRoots[gcluster]), gleaf);
                    int ids[4];
                    float wts[4];
                    if (VXPG_SpixelMixture(pixel, primary.position, primaryPayload.hitNormal, ids, wts) != 0)
                        clusterProb = VXPG_TopLevelProbabilityMixture(ids, wts, gcluster);
                }
            }
            // Write the breakdown into the pixel record so it can be read back on the CPU through
            // the dump (the image goes through the tonemapper and cannot be read quantitatively).
            //   vplPos.x = p_sph (= 1 / sum S), .y = p(leaf|cluster), .z = p(cluster|pixel),
            //   .w = guide.pdf
            {
                const float denom = max(leafProb * clusterProb, 1e-30);
                uint dumpIndex = pixel.y * pushConst.screenSize.x + pixel.x;
                VXPGPixelData dumpRecord = pixelData[dumpIndex];
                dumpRecord.vplPos = float4(g.valid ? g.pdf / denom : 0.0, leafProb, clusterProb, g.pdf);
                pixelData[dumpIndex] = dumpRecord;
            }
            float pdfView = clamp(log2(1.0 + g.pdf) / 25.0, 0.0, 1.0);
            outImage[pixel] = float4(g.valid ? pdfView : 0.0,
                                     clamp(leafProb, 0.0, 1.0),
                                     clamp(clusterProb * 32.0, 0.0, 1.0), 1.0);
            continue;
        }

        // MIS weight consistency diagnostic (VXPG_DEBUG=4096 -> flags bit 13).
        // It records, for one guide-sampled path and one BSDF-sampled path:
        //   pixelData.vplPos.xyz = (BSDF-branch weight wB, guide-branch weight wG,
        //                           guide.pdf / VXPG_PdfVoxelGuiding)
        //   pixelData.info.x/y/z = (guide sample valid, BSDF sample valid,
        //                           W > 0 while treeNodes[leaf].intensity <= 0)
        // Only fields that are not consumed by later passes are overwritten (vplPos.w keeps
        // the injection Eq.(8) average throughput) and the host dump aggregates them.
        if ((VXPG_INTEGRATOR_FLAGS & 8192) != 0)
        {
            float wB = 0.0;
            float wG = 0.0;
            float guideRatio = 0.0;
            float guideValid = 0.0;
            float bsdfValid = 0.0;
            float supportBad = 0.0;

            if (guideUsable)
            {
                VXPGGuideSample g = VXPG_SampleVoxelGuiding(pixel, primary.position, primaryPayload.hitNormal,
                                                             primaryVoxel, seed);
                if (g.valid && g.pdf > 0.0)
                {
                    RayDesc rayG = VXPG_SpawnRay(primary.position, primary.normal, g.direction);
                    VXPGHit hitG = VXPG_TraceRay(rayG);
                    const bool inVoxelG = hitG.hit
                        && all(hitG.position >= g.aabbMin) && all(hitG.position <= g.aabbMax)
                        && all(VXPG_WorldToVoxelID(hitG.position) == g.voxel);
                    if (inVoxelG)
                    {
                        float3 bsdfG = getBSDF(primaryPayload.material, g.direction, primaryPayload.hitNormal,
                                               primaryPayload.outgoing, primaryPayload.TBN, primaryPayload.isExt);
                        float3 weightG = bsdfG * abs(dot(g.direction, primaryPayload.hitNormal));
                        if (any(weightG > 0.0))
                        {
                            const float pBsdf = getPdf(primaryPayload.material, g.direction, primaryPayload.hitNormal,
                                                       primaryPayload.outgoing, primaryPayload.TBN, primaryPayload.isExt);
                            const float pGuideWeight = VXPG_PdfVoxelGuiding(
                                pixel, g.voxel, primaryVoxel, primary.position, primaryPayload.hitNormal);
                            const float pExact = VXPG_PdfVoxelGuiding(
                                pixel, g.voxel, primaryVoxel, primary.position, primaryPayload.hitNormal);
                            if (pBsdf > 0.0)
                            {
                                // Same density proxy the guide branch uses in its MIS weight.
                                const float guideBranchW2 = pGuideWeight;
                                wB = pBsdf / max(pBsdf + pGuideWeight, 1e-8);
                                wG = guideBranchW2 / max(pBsdf + guideBranchW2, 1e-8);
                                guideRatio = (pExact > 0.0) ? g.pdf / pExact : -1.0;
                                guideValid = 1.0;
                            }
                        }
                    }
                }

                // Support check on the BSDF-sampled direction, which is where the guide density is
                // queried for a voxel that the sampler never chose (possibly an unlit leaf).
                CallablePayload diagPayload = primaryPayload;
                BSDF_SAMPLE(diagPayload);
                const float3 bsdfD = diagPayload.bsdf * abs(dot(diagPayload.incidence, diagPayload.hitNormal));
                if (diagPayload.pdf > 0.0 && any(bsdfD > 0.0))
                {
                    RayDesc rayD = VXPG_SpawnRay(primary.position, primary.normal, diagPayload.incidence);
                    VXPGHit hitD = VXPG_TraceRay(rayD);
                    if (hitD.hit && VXPG_PositionInDomain(hitD.position))
                    {
                        const int3 voxelD = VXPG_WorldToVoxelID(hitD.position);
                        float3 bminD, bmaxD;
                        const bool supportD = VXPG_VoxelSurfaceBounds(voxelD, bminD, bmaxD)
                                           && rayIntersectsAABB(primary.position, rayD.Direction, bminD, bmaxD);
                        const float wD = supportD ? VXPG_PdfVoxelGuiding(
                            pixel, voxelD, primaryVoxel, primary.position, primaryPayload.hitNormal) : 0.0f;
                        const uint slotD = VXPG_VoxelLeafSlot(voxelD);
                        const uint leafD = (slotD != VXPG_INVALID_INDEX) ? VXPG_LeafNodeIndex(slotD) : VXPG_INVALID_INDEX;
                        const float leafIntensity = (leafD < VXPG_NodeCount()) ? treeNodes[leafD].intensity : 0.0f;
                        if (wD > 0.0f && leafIntensity <= 0.0f)
                            supportBad = 1.0;
                        bsdfValid = 1.0;
                    }
                }
            }

            const uint diagIndex = pixel.y * pushConst.screenSize.x + pixel.x;
            VXPGPixelData diagRecord = pixelData[diagIndex];
            diagRecord.vplPos.x = wB;
            diagRecord.vplPos.y = wG;
            diagRecord.vplPos.z = guideRatio;
            diagRecord.info.x = uint(guideValid);
            diagRecord.info.y = uint(bsdfValid);
            diagRecord.info.z = uint(supportBad);
            pixelData[diagIndex] = diagRecord;
            outImage[pixel] = float4(wB, wG, guideRatio, 1.0);
            continue;
        }

        // MIS mode: 0 = one sample MIS (pick one technique with probability 1/2 and scale by 2).
        // Its weights contain no per voxel pdf ratio, which is what painted the voxel grid onto
        // the shaded surfaces as blocks. 1 = balance, 2 = power heuristic.
        const bool oneSampleMis = (VXPG_INTEGRATOR_MIS_MODE == 0);
        const bool guideMixtureActive = useGuideBranch && guideUsable;
        // A delta BSDF or a non-guideable vertex has only the BSDF technique (c=1), not a
        // rejected half of a 50/50 mixture. This preserves an unbiased estimate without waste.
        const float selectProb = guideMixtureActive ? 0.5f : 1.0f;
        bool pickBsdf = true;
        if (oneSampleMis && guideMixtureActive) pickBsdf = rand(seed) < selectProb;
        const float3 indirectBefore = accumulated;

        // Debug view of the guided branch (VXPG_DEBUG=128):
        //   red: valid sample, green: hit inside the sampled voxel, blue: non zero BSDF weight
        if ((VXPG_INTEGRATOR_FLAGS & 256) != 0)
        {
            VXPGGuideSample guideDbg = VXPG_SampleVoxelGuiding(pixel, primary.position, primaryPayload.hitNormal, primaryVoxel, seed);
            float r = 0.0;
            float g = 0.0;
            float b = 0.0;
            if (guideDbg.valid)
            {
                // red: 1 = sane direction, 0.75 = NaN/zero direction, 0.5 = direction points
                // away from the sampled voxel (the sampler disagrees with the pdf)
                r = 1.0;
                if (any(isnan(guideDbg.direction)) || all(guideDbg.direction == float3(0.0)))
                    r = 0.75;
                RayDesc rayDbg = VXPG_SpawnRay(primary.position, primary.normal, guideDbg.direction);
                VXPGHit hitDbg = VXPG_TraceRay(rayDbg);
                if (hitDbg.hit)
                {
                    g = (all(hitDbg.position >= guideDbg.aabbMin) && all(hitDbg.position <= guideDbg.aabbMax)) ? 1.0 : 0.5;
                    if (g == 1.0)
                    {
                        float3 bsdfDbg = getBSDF(primaryPayload.material, guideDbg.direction, primaryPayload.hitNormal,
                                                 primaryPayload.outgoing, primaryPayload.TBN, primaryPayload.isExt);
                        float3 wDbg = bsdfDbg * abs(dot(guideDbg.direction, primaryPayload.hitNormal));
                        b = any(wDbg > 0.0) ? 1.0 : 0.25;
                    }
                }
            }
            outImage[pixel] = float4(r, g, b, 1.0);
            continue;
        }
        //----------------------------------------------------------------------------------
        // Technique A: BSDF sampling of x1->x2. Its x2 direct/emissive contribution is
        // combined with the first-bounce MIS weight; deeper paths are handled separately.
        //----------------------------------------------------------------------------------
        if (useBsdfBranch && traceIndirect && (!oneSampleMis || pickBsdf))
        {
            CallablePayload bsdfPayload = primaryPayload;
            BSDF_SAMPLE(bsdfPayload);
            const bool bsdfDelta = bsdfPayload.isDelta;
            float bsdfPdf = bsdfPayload.pdf;
            float3 bsdfWeight = bsdfPayload.bsdf * abs(dot(bsdfPayload.incidence, bsdfPayload.hitNormal));

            if (bsdfPdf > 0.0 && any(bsdfWeight > 0.0))
            {
                RayDesc rayA = VXPG_SpawnRay(primary.position, primary.normal, bsdfPayload.incidence);
                VXPGHit hitA = VXPG_TraceRay(rayA);

                if (!hitA.hit)
                {
                    // The continuous guide has zero density on the sky/miss event. In
                    // one-sample mode the BSDF selection probability is still divided out.
                    const float missWeight = (VXPG_INTEGRATOR_FLAGS & 128) != 0 ? 1.0f
                                           : (oneSampleMis ? 1.0f / selectProb : 1.0f);
                    accumulated += VXPG_RayMiss(rayA.Direction) * bsdfWeight / bsdfPdf * missWeight;
                }
                else{
                    CallablePayload payloadA;
                    VXPG_MakePayload(payloadA, hitA, -bsdfPayload.incidence, bsdfPayload.randomSeed, sceneInfo);
                    payloadA.isExt = bsdfPayload.isExt;
                    float3 radianceA = VXPG_DirectionalLightPT(payloadA, sceneInfo);
                    float3 contributionA = radianceA * bsdfWeight / bsdfPdf;
                    if (any(isnan(contributionA)) || any(isinf(contributionA))) contributionA = float3(0.0);
                    if (pushConst.fireflyClamp > 0.0)
                    {
                        const float peakA = max(max(contributionA.x, contributionA.y), contributionA.z);
                        if (peakA > pushConst.fireflyClamp) contributionA *= pushConst.fireflyClamp / peakA;
                    }

                    int3 voxelA = VXPG_WorldToVoxelID(hitA.position);
                    bool guideSupport = false;
                    if (guideMixtureActive && !bsdfDelta && VXPG_PositionInDomain(hitA.position))
                    {
                        float3 bmin, bmax;
                        const bool validBoundsA = VXPG_VoxelSurfaceBounds(voxelA, bmin, bmax);
                        // Whole positive ray from the shading origin: do not clip at hitA and
                        // do not require hitA itself to lie inside the leaf surface sub-box.
                        guideSupport = validBoundsA && rayIntersectsAABB(primary.position, rayA.Direction, bmin, bmax);
                    }
                    float guidePdfA = (guideMixtureActive && !bsdfDelta && VXPG_PositionInDomain(hitA.position) && guideSupport)
                        ? VXPG_PdfVoxelGuiding(pixel, voxelA, primaryVoxel, primary.position, primaryPayload.hitNormal)
                        : 0.0;
                    float w1 = bsdfPdf;
                    float w2 = guidePdfA;
                    if (VXPG_INTEGRATOR_MIS_MODE == int(VXPG_MisMode::ePower))
                    {
                        w1 *= w1;
                        w2 *= w2;
                    }

                    // One-sample MIS (Veach): every pixel evaluates a single technique, so the
                    // balance weight has to be divided by the selection probability:
                    //     F = f(X_i) / (c_i * (p1(X_i) + p2(X_i)))
                    // Without the c_i division (and with the weight pinned to 1) the estimator was
                    // only valid when both techniques cover the whole hemisphere; the guided
                    // technique only covers directions towards injected voxels, so it converged too
                    // dark. VXPG_DEBUG=64 keeps the unweighted variant for energy experiments.
                    const float balanceA = w1 / max(w1 + w2, 1e-8);
                    // Ideal mirror/glass directions have a discrete BSDF measure. Their BSDF
                    // sample weight is 1 and no continuous guide PDF enters the denominator.
                    const float misA = ((VXPG_INTEGRATOR_FLAGS & 128) != 0 || bsdfDelta) ? 1.0f
                                     : (oneSampleMis ? balanceA / selectProb : balanceA);
                    accumulated += contributionA * misA;
                }
            }
        }

        //----------------------------------------------------------------------------------
        // Technique B: voxel guided sampling. The sample is only accepted when the traced
        // hit lies inside the sampled voxel (the reference's semi NEE acceptance test).
        //----------------------------------------------------------------------------------
        if (guideMixtureActive && (!oneSampleMis || !pickBsdf))
        {
            VXPGGuideSample guide = VXPG_SampleVoxelGuiding(pixel, primary.position, primaryPayload.hitNormal, primaryVoxel, seed);
            if (guide.valid && guide.pdf > 0.0)
            {
                RayDesc rayB = VXPG_SpawnRay(primary.position, primary.normal, guide.direction);
                VXPGHit hitB = VXPG_TraceRay(rayB);

                // The hit has to land in the *sampled voxel itself*, not merely inside its AABB: at wall
                // corners the wall surface lies exactly on the voxel boundary, so an AABB test accepts the
                // occluder as if it were the VPL and light leaks along every edge (the bright hairlines).
                const bool hitInVoxel = hitB.hit && all(hitB.position >= guide.aabbMin) && all(hitB.position <= guide.aabbMax)
                                     && all(VXPG_WorldToVoxelID(hitB.position) == guide.voxel);

                if (hitInVoxel)
                {
                    float3 bsdfB = getBSDF(primaryPayload.material, guide.direction, primaryPayload.hitNormal,
                                           primaryPayload.outgoing, primaryPayload.TBN, primaryPayload.isExt);
                    float3 bsdfWeightB = bsdfB * abs(dot(guide.direction, primaryPayload.hitNormal));
                    if (any(bsdfWeightB > 0.0))
                    {
                        CallablePayload payloadB;
                        VXPG_MakePayload(payloadB, hitB, -guide.direction, seed, sceneInfo);
                        payloadB.isExt = primaryPayload.isExt;
                        float3 radianceB = VXPG_DirectionalLightPT(payloadB, sceneInfo);
                        float3 contributionB = radianceB * bsdfWeightB / guide.pdf;
                        if (any(isnan(contributionB)) || any(isinf(contributionB))) contributionB = float3(0.0);
                        if (pushConst.fireflyClamp > 0.0)
                        {
                            const float peakB = max(max(contributionB.x, contributionB.y), contributionB.z);
                            if (peakB > pushConst.fireflyClamp) contributionB *= pushConst.fireflyClamp / peakB;
                        }

                        float w1 = getPdf(primaryPayload.material, guide.direction, primaryPayload.hitNormal,
                                          primaryPayload.outgoing, primaryPayload.TBN, primaryPayload.isExt);
                        // G1: reuse the exact guide sampling density already computed by
                        // VXPG_SampleVoxelGuiding; this is reached only after hitInVoxel confirms the
                        // hit voxel equals guide.voxel, so it is the same density as the PDF query.
                        float w2 = guide.pdf;
                        if (VXPG_INTEGRATOR_MIS_MODE == int(VXPG_MisMode::ePower))
                        {
                            w1 *= w1;
                            w2 *= w2;
                        }
                        const float balanceB = w2 / max(w1 + w2, 1e-8);
                        const float misB = (VXPG_INTEGRATOR_FLAGS & 128) != 0 ? 1.0f
                                         : (oneSampleMis ? balanceB / selectProb : balanceB);
                        accumulated += contributionB * misB;
                    }
                }
            }
        }

        // Paths beyond the first bounce. x1->x2 stays an independent BSDF sample whose x2
        // direct/emissive contribution is already owned by the first-bounce A/B MIS above.
        // x2->x3 is the paper's second-bounce power guide mixed with BSDF by our explicit
        // one-sample 50/50 MIS. Gate 2b applies the same global-root power proposal to all
        // deeper bounces until the maxDepth vertex budget (beyond-paper extension).
        if (extraBounces > 0)
        {
            const bool secondDiag = (VXPG_INTEGRATOR_FLAGS & 65536) != 0;
            CallablePayload bouncePayload = primaryPayload;
            BSDF_SAMPLE(bouncePayload);
            const float firstBouncePdf = bouncePayload.pdf;
            const float3 firstBounceWeight = bouncePayload.bsdf * abs(dot(bouncePayload.incidence, bouncePayload.hitNormal));
            if (firstBouncePdf > 0.0 && any(firstBounceWeight > 0.0))
            {
                const float3 throughputToX2 = firstBounceWeight / firstBouncePdf;
                RayDesc bounceRay = VXPG_SpawnRay(bouncePayload.hitPos, bouncePayload.hitNormal, bouncePayload.incidence);
                VXPGHit bounceHit = VXPG_TraceRay(bounceRay);
                if (bounceHit.hit)
                {
                    // Advance the random stream at every vertex. A miss here is a length-2 sky
                    // path already generated by first-bounce technique A, so it contributes
                    // nothing in this beyond-first-bounce estimator.
                    const bool bouncePrevIsExt = bouncePayload.isExt;
                    VXPG_MakePayload(bouncePayload, bounceHit, -bouncePayload.incidence, bouncePayload.randomSeed, sceneInfo);
                    bouncePayload.isExt = bouncePrevIsExt;

                    const int3 x2Voxel = VXPG_WorldToVoxelID(bouncePayload.hitPos);
                    const bool x2Delta = VXPG_IsDeltaMaterial(bouncePayload.material);
                    const bool x2InDomain = VXPG_PositionInDomain(bouncePayload.hitPos);
                    const bool x2MixActive = x2InDomain && !x2Delta && ((VXPG_INTEGRATOR_FLAGS & 1) != 0);
                    bool chooseGuide = false;
                    if (x2MixActive)
                        chooseGuide = rand(bouncePayload.randomSeed) >= 0.5f;

                    bool haveNext = false;
                    CallablePayload nextPayload;
                    float3 nextThroughput = float3(0.0);
                    vxpgDiagInc(secondDiag, VXPG_DIAG_REACHED);
                    if (x2MixActive) vxpgDiagInc(secondDiag, VXPG_DIAG_TOTAL);

                    if (!x2MixActive || !chooseGuide)
                    {
                        // Plain BSDF for delta/outside-domain/guide-off, and the c=0.5 BSDF arm
                        // of the second-bounce mixture.
                        if (x2MixActive)
                            vxpgDiagInc(secondDiag, VXPG_DIAG_BSDF_CHOSEN);
                        else if (x2Delta)
                            vxpgDiagInc(secondDiag, VXPG_DIAG_DELTA_ONLY);
                        else
                            vxpgDiagInc(secondDiag, VXPG_DIAG_PLAIN_FALLBACK);

                        BSDF_SAMPLE(bouncePayload);
                        const float bsdfPdf = bouncePayload.pdf;
                        const float3 bsdfWeight = bouncePayload.bsdf * abs(dot(bouncePayload.incidence, bouncePayload.hitNormal));
                        if (bsdfPdf > 0.0 && any(bsdfWeight > 0.0))
                        {
                            bounceRay = VXPG_SpawnRay(bouncePayload.hitPos, bouncePayload.hitNormal, bouncePayload.incidence);
                            bounceHit = VXPG_TraceRay(bounceRay);
                            if (!bounceHit.hit)
                            {
                                if (x2MixActive) vxpgDiagInc(secondDiag, VXPG_DIAG_BSDF_MISS);
                                const float missWeight = x2MixActive ? 2.0f : 1.0f;
                                accumulated += VXPG_RayMiss(bounceRay.Direction) * throughputToX2 * (bsdfWeight / bsdfPdf) * missWeight;
                            }
                            else
                            {
                                if (x2MixActive) vxpgDiagInc(secondDiag, VXPG_DIAG_BSDF_HIT_ACCEPT);
                                const int3 x3Voxel = VXPG_WorldToVoxelID(bounceHit.position);
                                float guidePdfAtBsdf = 0.0f;
                                if (x2MixActive && VXPG_PositionInDomain(bounceHit.position))
                                {
                                    guidePdfAtBsdf = VXPG_PdfVoxelGuidingPower(bouncePayload.hitPos, x2Voxel,
                                                                               x3Voxel, bouncePayload.incidence);
                                    if (guidePdfAtBsdf > 0.0f) vxpgDiagInc(secondDiag, VXPG_DIAG_BSDF_PG_POSITIVE);
                                }
                                const float mixWeight = x2MixActive
                                    ? 2.0f * bsdfPdf / max(bsdfPdf + guidePdfAtBsdf, 1e-30f) : 1.0f;
                                if (x2MixActive && !(bsdfPdf + guidePdfAtBsdf > 0.0f))
                                {
                                    vxpgDiagInc(secondDiag, VXPG_DIAG_PDF_ZERO_DENOM);
                                }
                                else
                                {
                                    nextThroughput = throughputToX2 * (bsdfWeight / bsdfPdf) * mixWeight;
                                    const bool prevIsExt = bouncePayload.isExt;
                                    VXPG_MakePayload(nextPayload, bounceHit, -bouncePayload.incidence,
                                                     bouncePayload.randomSeed, sceneInfo);
                                    nextPayload.isExt = prevIsExt;
                                    haveNext = true;
                                }
                            }
                        }
                        else if (x2MixActive)
                        {
                            vxpgDiagInc(secondDiag, VXPG_DIAG_BSDF_INVALID);
                        }
                    }
                    else
                    {
                        // c=0.5 VXPG power-guide arm: global root, then surface boxing and the
                        // same hit-in-sampled-voxel acceptance as the first bounce. Failure is a
                        // zero contribution; never retry with BSDF.
                        vxpgDiagInc(secondDiag, VXPG_DIAG_GUIDE_CHOSEN);
                        VXPGGuideSample guide = VXPG_SamplePowerVoxelGuiding(bouncePayload.hitPos, x2Voxel,
                                                                              bouncePayload.randomSeed);
                        if (!guide.valid || !(guide.pdf > 0.0f))
                        {
                            vxpgDiagInc(secondDiag, VXPG_DIAG_GUIDE_INVALID);
                            if (guide.rejectReason == VXPG_DIAG_GUIDE_SAME_VOXEL)
                                vxpgDiagInc(secondDiag, VXPG_DIAG_GUIDE_SAME_VOXEL);
                            else
                                vxpgDiagInc(secondDiag, VXPG_DIAG_GUIDE_OTHER_INVALID);
                        }
                        else
                        {
                            RayDesc guideRay = VXPG_SpawnRay(bouncePayload.hitPos, bouncePayload.hitNormal, guide.direction);
                            VXPGHit guideHit = VXPG_TraceRay(guideRay);
                            if (!guideHit.hit)
                            {
                                vxpgDiagInc(secondDiag, VXPG_DIAG_GUIDE_MISS);
                            }
                            else
                            {
                                const bool hitInSampledVoxel = all(guideHit.position >= guide.aabbMin)
                                                           && all(guideHit.position <= guide.aabbMax)
                                                           && all(VXPG_WorldToVoxelID(guideHit.position) == guide.voxel);
                                if (!hitInSampledVoxel)
                                {
                                    vxpgDiagInc(secondDiag, VXPG_DIAG_GUIDE_OUTSIDE_VOXEL);
                                }
                                else
                                {
                                    const float3 bsdfG = getBSDF(bouncePayload.material, guide.direction,
                                                                 bouncePayload.hitNormal, bouncePayload.outgoing,
                                                                 bouncePayload.TBN, bouncePayload.isExt);
                                    const float3 bsdfWeightG = bsdfG * abs(dot(guide.direction, bouncePayload.hitNormal));
                                    if (all(bsdfWeightG <= 0.0))
                                    {
                                        vxpgDiagInc(secondDiag, VXPG_DIAG_GUIDE_BSDF_ZERO);
                                    }
                                    else
                                    {
                                        vxpgDiagInc(secondDiag, VXPG_DIAG_GUIDE_ACCEPT);
                                        const float bsdfPdfG = getPdf(bouncePayload.material, guide.direction,
                                                                      bouncePayload.hitNormal, bouncePayload.outgoing,
                                                                      bouncePayload.TBN, bouncePayload.isExt);
                                        const float guidePdfQuery = VXPG_PdfVoxelGuidingPower(
                                            bouncePayload.hitPos, x2Voxel, guide.voxel, guide.direction);
                                        if (secondDiag)
                                        {
                                            InterlockedAdd(diagnostics[VXPG_DIAG_PDF_CHECKED], 1u);
                                            const float relErr = (guidePdfQuery > 0.0f)
                                                ? abs(guide.pdf / guidePdfQuery - 1.0f) : 1e9f;
                                            if (!(relErr <= 1e-5f))
                                                InterlockedAdd(diagnostics[VXPG_DIAG_PDF_MISMATCH], 1u);
                                            const float capped = min(relErr, 1.0e6f);
                                            InterlockedMax(diagnostics[VXPG_DIAG_PDF_MAX_ERR_PPM], uint(capped * 1.0e6f));
                                        }
                                        const float denom = bsdfPdfG + guide.pdf;
                                        if (!(denom > 0.0f))
                                        {
                                            vxpgDiagInc(secondDiag, VXPG_DIAG_PDF_ZERO_DENOM);
                                        }
                                        else
                                        {
                                            // f/p_g * w_g with w_g = 2*p_g/(p_b+p_g).
                                            nextThroughput = throughputToX2 * bsdfWeightG * (2.0f / denom);
                                            const bool prevIsExt = bouncePayload.isExt;
                                            VXPG_MakePayload(nextPayload, guideHit, -guide.direction,
                                                             bouncePayload.randomSeed, sceneInfo);
                                            nextPayload.isExt = prevIsExt;
                                            haveNext = true;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (haveNext)
                    {
                        // Direct/emissive at x3. The shared helper also draws a BSDF direction;
                        // that pre-sampled direction is the BSDF arm at x3->x4 if chosen. Save
                        // isExt before the draw so its side effects cannot leak into a guide arm.
                        bool currentIsExt = nextPayload.isExt;
                        accumulated += VXPG_DirectionalLightPT(nextPayload, sceneInfo) * nextThroughput;
                        // Gate 2b beyond-paper extension: every vertex x_k (k>=3) that has a
                        // further vertex repeats the same global-root power-guide / BSDF
                        // one-sample 50/50 MIS. The power distribution is always the shared
                        // first-bounce injection tree; no per-bounce injection or per-SP
                        // visibility/Tbar is used.
                        for (int b = 1; b < extraBounces; ++b)
                        {
                            const uint diagBase = uint(b) * uint(VXPG_DIAG_FIELDS);
                            const int3 curVoxel = VXPG_WorldToVoxelID(nextPayload.hitPos);
                            const bool curDelta = VXPG_IsDeltaMaterial(nextPayload.material);
                            const bool curInDomain = VXPG_PositionInDomain(nextPayload.hitPos);
                            const bool curMix = curInDomain && !curDelta && ((VXPG_INTEGRATOR_FLAGS & 1) != 0);
                            bool chooseGuide = false;
                            if (curMix) chooseGuide = rand(nextPayload.randomSeed) >= 0.5f;

                            vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_REACHED);
                            if (curMix) vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_TOTAL);

                            bool haveFollowing = false;
                            CallablePayload followingPayload;
                            float3 followingThroughput = float3(0.0f);

                            if (!curMix || !chooseGuide)
                            {
                                // Plain BSDF for delta/outside/guide-off, or BSDF arm c=0.5.
                                // nextPayload already holds the BSDF direction drawn by the
                                // direct-light helper at this vertex.
                                if (curMix)
                                    vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_BSDF_CHOSEN);
                                else if (curDelta)
                                    vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_DELTA_ONLY);
                                else
                                    vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_PLAIN_FALLBACK);

                                const float bsdfPdf = nextPayload.pdf;
                                const float3 bsdfWeight = nextPayload.bsdf * abs(dot(nextPayload.incidence, nextPayload.hitNormal));
                                if (bsdfPdf > 0.0f && any(bsdfWeight > 0.0f))
                                {
                                    RayDesc stepRay = VXPG_SpawnRay(nextPayload.hitPos, nextPayload.hitNormal,
                                                                     nextPayload.incidence);
                                    VXPGHit stepHit = VXPG_TraceRay(stepRay);
                                    if (!stepHit.hit)
                                    {
                                        if (curMix) vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_BSDF_MISS);
                                        const float missWeight = curMix ? 2.0f : 1.0f;
                                        accumulated += VXPG_RayMiss(stepRay.Direction) * nextThroughput
                                                     * (bsdfWeight / bsdfPdf) * missWeight;
                                    }
                                    else
                                    {
                                        if (curMix) vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_BSDF_HIT_ACCEPT);
                                        const int3 nextVoxel = VXPG_WorldToVoxelID(stepHit.position);
                                        float guidePdfAtBsdf = 0.0f;
                                        if (curMix && VXPG_PositionInDomain(stepHit.position))
                                        {
                                            guidePdfAtBsdf = VXPG_PdfVoxelGuidingPower(
                                                nextPayload.hitPos, curVoxel, nextVoxel, nextPayload.incidence);
                                            if (guidePdfAtBsdf > 0.0f)
                                                vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_BSDF_PG_POSITIVE);
                                        }
                                        const float mixWeight = curMix
                                            ? 2.0f * bsdfPdf / max(bsdfPdf + guidePdfAtBsdf, 1e-30f) : 1.0f;
                                        if (curMix && !(bsdfPdf + guidePdfAtBsdf > 0.0f))
                                        {
                                            vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_PDF_ZERO_DENOM);
                                        }
                                        else
                                        {
                                            followingThroughput = nextThroughput * (bsdfWeight / bsdfPdf) * mixWeight;
                                            VXPG_MakePayload(followingPayload, stepHit, -nextPayload.incidence,
                                                             nextPayload.randomSeed, sceneInfo);
                                            // BSDF arm: keep the medium-side change made by the
                                            // chosen BSDF sample (important for rough dielectric).
                                            followingPayload.isExt = nextPayload.isExt;
                                            haveFollowing = true;
                                        }
                                    }
                                }
                                else if (curMix)
                                {
                                    vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_BSDF_INVALID);
                                }
                            }
                            else
                            {
                                // Freshly draw the guide arm; never reuse the discarded BSDF
                                // direction above. One-sample budget: only this arm is traced.
                                vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_GUIDE_CHOSEN);
                                VXPGGuideSample guide = VXPG_SamplePowerVoxelGuiding(
                                    nextPayload.hitPos, curVoxel, nextPayload.randomSeed);
                                if (!guide.valid || !(guide.pdf > 0.0f))
                                {
                                    vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_GUIDE_INVALID);
                                    if (guide.rejectReason == VXPG_DIAG_GUIDE_SAME_VOXEL)
                                        vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_GUIDE_SAME_VOXEL);
                                    else
                                        vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_GUIDE_OTHER_INVALID);
                                }
                                else
                                {
                                    RayDesc guideRay = VXPG_SpawnRay(nextPayload.hitPos, nextPayload.hitNormal,
                                                                     guide.direction);
                                    VXPGHit guideHit = VXPG_TraceRay(guideRay);
                                    if (!guideHit.hit)
                                    {
                                        vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_GUIDE_MISS);
                                    }
                                    else
                                    {
                                        const bool hitInSampledVoxel = all(guideHit.position >= guide.aabbMin)
                                                                   && all(guideHit.position <= guide.aabbMax)
                                                                   && all(VXPG_WorldToVoxelID(guideHit.position) == guide.voxel);
                                        if (!hitInSampledVoxel)
                                        {
                                            vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_GUIDE_OUTSIDE_VOXEL);
                                        }
                                        else
                                        {
                                            const float3 bsdfG = getBSDF(nextPayload.material, guide.direction,
                                                                         nextPayload.hitNormal, nextPayload.outgoing,
                                                                         nextPayload.TBN, currentIsExt);
                                            const float3 bsdfWeightG = bsdfG * abs(dot(guide.direction, nextPayload.hitNormal));
                                            if (all(bsdfWeightG <= 0.0))
                                            {
                                                vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_GUIDE_BSDF_ZERO);
                                            }
                                            else
                                            {
                                                vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_GUIDE_ACCEPT);
                                                const float bsdfPdfG = getPdf(nextPayload.material, guide.direction,
                                                                              nextPayload.hitNormal, nextPayload.outgoing,
                                                                              nextPayload.TBN, currentIsExt);
                                                const float guidePdfQuery = VXPG_PdfVoxelGuidingPower(
                                                    nextPayload.hitPos, curVoxel, guide.voxel, guide.direction);
                                                if (secondDiag)
                                                {
                                                    InterlockedAdd(diagnostics[diagBase + VXPG_DIAG_PDF_CHECKED], 1u);
                                                    const float relErr = (guidePdfQuery > 0.0f)
                                                        ? abs(guide.pdf / guidePdfQuery - 1.0f) : 1e9f;
                                                    if (!(relErr <= 1e-5f))
                                                        InterlockedAdd(diagnostics[diagBase + VXPG_DIAG_PDF_MISMATCH], 1u);
                                                    const float capped = min(relErr, 1.0e6f);
                                                    InterlockedMax(diagnostics[diagBase + VXPG_DIAG_PDF_MAX_ERR_PPM],
                                                                   uint(capped * 1.0e6f));
                                                }
                                                const float denom = bsdfPdfG + guide.pdf;
                                                if (!(denom > 0.0f))
                                                {
                                                    vxpgDiagInc(secondDiag, diagBase + VXPG_DIAG_PDF_ZERO_DENOM);
                                                }
                                                else
                                                {
                                                    followingThroughput = nextThroughput * bsdfWeightG * (2.0f / denom);
                                                    VXPG_MakePayload(followingPayload, guideHit, -guide.direction,
                                                                     nextPayload.randomSeed, sceneInfo);
                                                    followingPayload.isExt = currentIsExt;
                                                    haveFollowing = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if (!haveFollowing) break;
                            nextPayload = followingPayload;
                            nextThroughput = followingThroughput;
                            currentIsExt = nextPayload.isExt;
                            accumulated += VXPG_DirectionalLightPT(nextPayload, sceneInfo) * nextThroughput;
                        }
                    }
                }
            }
        }

        // First-bounce and second-bounce contributions are already in their proper MIS arms
        // above; the bounded random stream and per-sample accumulation stay additive.
        accumulated = indirectBefore + (accumulated - indirectBefore);
    }

    accumulated /= float(spp);

    // Debug outputs (VXPG_DEBUG environment variable of the renderer):
    //   bit1: constant grey, to check the tonemapper / image plumbing
    //   bit2: tonemapped radiance without temporal accumulation
    if ((VXPG_INTEGRATOR_FLAGS & 2) != 0)
    {
        outImage[pixel] = float4(0.5f, 0.5f, 0.5f, 1.0f);
        return;
    }
    // Self check (VXPG_DEBUG=512): what this shader actually sees for the estimator switch.
    //   red   = 1 when one sample MIS is active (misMode == 0)
    //   green = misMode / 4
    //   blue  = (flags & 255) / 255  (bit0 guiding, bit1 fuzzy, bit3/4 disable branches)
    if ((VXPG_INTEGRATOR_FLAGS & 1024) != 0)
    {
        const float oneSample = (VXPG_INTEGRATOR_MIS_MODE == 0) ? 1.0 : 0.0;
        outImage[pixel] = float4(oneSample,
                                 float(VXPG_INTEGRATOR_MIS_MODE) * 0.25,
                                 float(VXPG_INTEGRATOR_FLAGS & 255) / 255.0, 1.0);
        return;
    }

    if ((VXPG_INTEGRATOR_FLAGS & 4) != 0)
    {
        float3 mapped = accumulated / (1.0f + accumulated);
        outImage[pixel] = float4(mapped, 1.0f);
        return;
    }

    //if (pushConst.frameIndex == 0 && all(threadIndex >= uint2(635, 355)) && all(threadIndex <= uint2(645, 365))) accumulated = float3(10.0f, 0.0f, 0.0f);

    if (any(isnan(accumulated)) || any(isinf(accumulated))) accumulated = float3(0.0);

    // Temporal accumulation, identical to the VRPG renderer:
    //   maxFrames == 1 : current frame only (no accumulation)
    //   maxFrames == 2 : rolling average of the current and the previous frame (alpha 0.5)
    //   maxFrames >  2 : progressive average, alpha = 1 / (frameIndex + 1)
    if (pushConst.maxFrameCount == 2)
    {
        const float a = 0.5f;
        float3 oldColor = outImage[pixel].xyz;
        if (any(isnan(oldColor)) || any(isinf(oldColor)))
            oldColor = float3(0.0);
        outImage[pixel] = float4(lerp(oldColor, accumulated, a), 1.0f);
    }
    else if (pushConst.maxFrameCount > 1 && pushConst.frameIndex > 0)
    {
        float a = 1.0f / float(pushConst.frameIndex + 1);
        float3 oldColor = outImage[pixel].xyz;
        if (any(isnan(oldColor)) || any(isinf(oldColor)))
            oldColor = float3(0.0);
        outImage[pixel] = float4(lerp(oldColor, accumulated, a), 1.0f);
    }
    else
    {
        outImage[pixel] = float4(accumulated, 1.0f);
    }
}

#if VXPG_HOT_CONFIG
[numthreads(VXPG_THREADGROUP_SIZE_X, VXPG_THREADGROUP_SIZE_Y, 1)]
[shader("compute")]
void computeMain_VXPGHot(uint2 threadIndex : SV_DispatchThreadID)
{
    vxpgIntegratorMain(threadIndex);
}
#else
[numthreads(VXPG_THREADGROUP_SIZE_X, VXPG_THREADGROUP_SIZE_Y, 1)]
[shader("compute")]
void computeMain_VXPG(uint2 threadIndex : SV_DispatchThreadID)
{
    vxpgIntegratorMain(threadIndex);
}
#endif
