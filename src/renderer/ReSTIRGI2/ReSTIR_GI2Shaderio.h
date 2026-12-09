#pragma once

#include <common/Shader/shaderStructType.h>

#ifdef __cplusplus
#include <cstddef>  // offsetof, only needed by the C++ half of this shared header
#endif

#ifndef FZBRENDERER_RESTIR_GI2_SHADER_IO_H
#define FZBRENDERER_RESTIR_GI2_SHADER_IO_H
NAMESPACE_SHADERIO_BEGIN()

// Compute tile size shared by all three compute passes (initial sample + spatial reuse + shading).
// It is also the side of the groupshared PixelData tile of the spatial pass.
#define ReSTIR_GI2_GroupSize 16

// M3: length of the precomputed neighbour offset table (R2 low discrepancy sequence, disk clipped,
// int8 pairs, see ReSTIR_GI2::createNeighborOffsets).  8192 is the size the SIByL reference uses.
#define ReSTIR_GI2_NeighborOffsetCount 8192
// Hard cap on <spatialNeighbors>: the spatial pass keeps its gathered candidates in a fixed size
// array, so the xml value is clamped to this on the C++ side and again in the shader.
#define ReSTIR_GI2_MaxSpatialNeighbors 8
// Phase E: number of per-candidate dump slots (the dump analysis uses k <= 3).
#define ReSTIR_GI2_DumpCandidateCount 3

// ---------------------------------------------------------------------------------------------
// set 0 bindings.
// Bindings 0 (textures) and 1 (out image) are declared in feature/PathTracing/shaderio.h
// (StaticSetBindingPoints_PT::eTextures_PT / eOutImage_PT) and already bound by the path tracing
// common shader, so the renderer specific slots start at 2.  set 1 only holds the TLAS
// (DynamicSetBindingPoints_PT::eTlas_PT).  Never write raw numbers in the .slang files.
// ---------------------------------------------------------------------------------------------
enum class StaticBindingPoints_ReSTIR_GI2 {
	// Phase B: the analytic area light buffer (binding 2) is gone.  evalNEE() reads the scene XML
	// lights out of SceneInfo.lights[] instead (see ReSTIR_GI2_common.slang), so no descriptor, no
	// upload and no dynamic light refresh exist any more.  Slot 2 stays unused on purpose: the
	// remaining bindings keep their numbers, so an old .spv / an old log stays readable.
	// M5a zero copy ping pong: *one* descriptor array of two PixelData buffers, selected by the push
	// constant indices inputBufferIndex / outputBufferIndex.  It replaces the old M3 triplet
	//   ePixelData            (this frame's temporal result)
	//   ePixelData_lastFrame  (the previous frame's final reservoir, filled by an end of frame copy)
	//   ePixelData_spatial    (this frame's spatial result, ~147 MB at 1280x720)
	// The end of frame vkCmdCopyBuffer2 and the third buffer are gone.
	ePixelData = 3,
	eVelocityImage,
	eDebugBuffer,
	// M3: the int8 neighbour offset table (RWStructuredBuffer<uint>, two int8 pairs per word).
	eNeighborOffsets,
	// M5b: light selection histogram (one uint per *scene* light, index == the SceneInfo.lights[]
	// index 0..numLights-1, atomicAdd in evalNEE).  A debug only channel: <lightHistogram> /
	// RESTIR_GI2_LIGHT_HISTOGRAM, default off.
	eLightHistogram,
	// Phase C acceptance: per pixel float2 (direct, reservoir) term statistics, written by shadeMain
	// only when pushConst.termStats != 0 (env RESTIR_GI2_TERM_STATS, default 0 -> no store at all).
	// One float2 per pixel instead of two atomic counters on purpose: atomicAdd on float needs
	// VK_EXT_shader_atomic_float, and a uint fixed point accumulator would silently overflow (the
	// sum of 1280x720 HDR luminances is far past 2^32).  The CPU sums the buffer into one line per
	// frame (see ReSTIR_GI2::logTermStats).
	eTermStats,
	// Phase D follow-up (diagnostic only): per pixel spatial-pass MIS statistics, two float4 records
	// per pixel, written by spatialMain only when pushConst.misStats != 0 (env RESTIR_GI2_MIS_STATS,
	// default 0 -> nothing is written).  See ReSTIR_GI2_spatial.slang for the record layout and
	// ReSTIR_GI2::logMisStats() for the readback.  It measures the MIS bookkeeping; it does not change
	// any weight, sample or random number.
	eMisStats,
};

// ---------------------------------------------------------------------------------------------
// GI reservoir, field list and order from SPEC section 3.
//
// weightSum and W are two different lanes (SPEC 3.1) and must never be the same field:
//   weightSum = sum_i w_i          (streaming accumulator of this pass, invalidated at pass end)
//   W         = weightSum / p_hat  (unbiased contribution weight, read by the next pass / frame)
// M carries the candidate count inside the pass and the confidence across frames (SPEC 3.2).
// ---------------------------------------------------------------------------------------------
struct GIReservoir {
	float3 position;   //  0  x2: second bounce hit position
	float3 normal;     // 12  n2: shading normal at x2 (used by the Jacobian from M1 on)
	float3 radiance;   // 24  L_o(x2, -w_i), baked: already contains the second bounce f/p
	float  weightSum;  // 36  sum_i w_i (streaming lane, NOT W)
	float  W;          // 40  unbiased contribution weight = weightSum / p_hat(z)
	float  M;          // 44  candidate count (in pass) / confidence (across frames)
	uint   age;        // 48
	uint   RNGState;   // 52  seed that reproduces the canonical sample
	float  pHat;       // 56  p_hat(z) of the *stored* sample, evaluated at the current receiver
	                   //     (the FinalizeGIResampling() denominator, SPEC 3.3; never part of w_i)
	// 60 (the slot that was `padding` in M1).  1 = the second bounce missed all geometry, so the
	// sample carries the background / sky radiance and its `position` / `normal` are NOT a real
	// surface point.  Such a sample is a perfectly valid sample for its *own* pixel (the estimator
	// stays f * W with W = 1 / p_omega, which is what keeps mode 0 and mode 1 comparable), but it
	// must never be reused: the temporal pass refuses it before computing p_hat_{<-prev} or the
	// shift Jacobian, because both would be evaluated at a bogus (0, 0, 0) position.  It is still
	// counted in M by CombineGIReservoirs() (SPEC 3.5), it just never produces a non zero weight.
	int    isEnvironment;
};
CHECK_STRUCT_ALIGNMENT(GIReservoir)

// Per pixel payload written by initialMain and consumed by shadeMain.
struct PixelData_ReSTIR_GI2 {
	GIReservoir reservoir;   //   0
	float3      hitPos;      //  64  x1
	float3      hitNormal;   //  76  n1
	float3      outgoing;    //  88  w_o = -primary ray direction
	float3      emissive;    // 100  material emissive at x1 (camera sees the light)
	float3      directLight; // 112  one sample NEE to the analytic area lights at x1
	float3      f;           // 124  integrand f(z) = bsdf(w_o,w_i) * <cos> * z.radiance (SPEC 2.2)
	float       sourcePdf;   // 136  solid angle pdf of the canonical direction (Phase B: the BSDF
	                          //      density from getPdf(); it used to be the analytic 1 / (2 pi))
	int         materialIndex; // 140 -1 = primary ray miss
	// M1 only: image space frame accumulation (see the <accumulate> switch).  M2 must disable it,
	// because temporal reservoir reuse plus a sliding average would count history twice (V8).
	float3      accum;       // 144  sum of the shaded per frame colors
	uint        sampleCount; // 156  number of frames summed into accum
	// M3: the (already y flipped) texture coordinates of x1.  initialMain bakes the texture into
	// payload.material, but the separate spatial pass has no payload, and its p_hat_cur(Y_j) /
	// f(Y_j) have to use the *textured* material of this pixel as well (otherwise a textured
	// surface would be re-evaluated with the untextured base albedo).  Appended at the end so the
	// M2 dump/offset contract in front of it stays untouched.
	float2      texCoords;   // 160
};
CHECK_STRUCT_ALIGNMENT(PixelData_ReSTIR_GI2)

// Phase B (removed): the per-renderer `AreaLight_ReSTIR_GI2` parallelogram is gone.  The NEE light
// list is the scene XML `<light>` array in SceneInfo (Light{pos, type, direction, intensity, color,
// coneAngle, edge1, SphericalRectangleSample, edge2}) -- one shared definition for every renderer,
// exactly the one PathTracing samples.  The geometry convention (Scene.cpp:325-334) is:
//   pos = corner v0, edge1 = v1 - v0, edge2 = v3 - v0, direction = normalize(cross(edge1, edge2)),
//   any point = pos + u * edge1 + v * edge2, u/v in [0,1], area = |cross(edge1, edge2)|.

// SPEC appendix A2: per pixel debug readback (text dump, never a PNG).  It was 64 B / 17 columns;
// the bucketing columns grow it to 80 B / 20 columns, the Phase E per-candidate columns to
// 160 B / 40 columns, the Step 2 attribution columns to 192 B / 46 columns and the anchor / canonical
// pHat columns to 224 B / 50 columns (the first 17, the next 3 and the next 40 are byte for byte what
// they always were).  The canonical MIS columns (step ② + ③ of the spatial pass) append 48 B / 10
// columns at the end, so every earlier column keeps its index.
// The first four floats are the M1 layout (unchanged, so existing dump parsers keep working); the
// next four M2 floats are the temporal MIS self check, the next three are the SPEC 3.6 linear HDR
// color (the shaded estimate *before* the tonemapper, which is what the energy bias test needs:
// comparing 8-bit tonemapped images introduces a concave mapping error of -18% at 1 spp), and the
// last four M3 floats are the spatial defensive pairwise MIS self check.
struct DebugPixel_ReSTIR_GI2 {
	float W;                //  0
	float p_source;         //  4  source sampling pdf p_omega, NOT p_hat
	float M;                //  8
	float pHat;             // 12  p_hat of the stored (possibly temporally merged) sample
	float misWeightPrev;    // 16  m_prev of the temporal Talbot merge (0 = no temporal candidate)
	float misWeightCur;     // 20  m_c = 1 - m_prev (the weight handed to MakeGIReservoir)
	float pHatCurPrev;      // 24  p_hat(Y_prev) evaluated at the current receiver
	float jacobianTemporal; // 28  J_t used this frame (1 while <temporalJacobian> is off)
	float3 linearColor;     // 32  emissive + direct(x1) + f(z) * W (or f(z)/p_source in mode 0), linear
	                        //     HDR radiance of *this* frame, written by shadeMain before accumulate
	// M3 spatial merge self check (all written by spatialMain; a pixel without a canonical
	// candidate keeps the pass through values, i.e. m_c = 1, C = 1, sum m_j = 0).
	// The two sums below are evaluated on *different* samples and therefore no longer add up to 1:
	//   misWeightSpatial = m_c(Y_c), Eq 38 branch (2), every term on the canonical sample (the fix);
	//   spatialMisSum    = sum_j m_j(Y_j), the first round, every term on the candidate's own sample.
	// Sum_i m_i(y) = 1 is an identity at one and the same y only, so a dumped
	// misWeightSpatial + spatialMisSum != 1 is the expected state, not an error.
	float misWeightSpatial;    // 44  m_c(Y_c) of the defensive pairwise merge (Eq 38 (2))
	float spatialCandidates;   // 48  C = 1 + k, the *candidate count* (never a confidence, SPEC 4.3(2))
	float spatialMisSum;       // 52  sum_j m_j(Y_j), kept as the same-y contrast term
	float weightSum;           // 56  final sum_i w_i; W * pHat == weightSum exactly (SPEC 1 / 3.1)
	// M4 follow-up: why shiftJacobian() rejected the temporal shift, i.e. the per cause breakdown of
	// "J_t <= 0".  0 = no rejection (J_t is a valid ratio, or the identity early out fired),
	// 1 = the previous reservoir was empty (Finalize zeroed position / normal, so n2 = 0),
	// 2 = signed cosine <= 0 / < 1e-4 (the connection lands on the back side, SPEC 5.4),
	// 3 = a receiver -> sample distance below 1e-4 (degenerate, SPEC 5.4),
	// 4 = the ratio was non finite or <= 0 (SPEC 5.4).  It occupies the slot M1 called `padding`, so
	// the readback size (64 B) and the 17 text columns of the dump are unchanged.
	float jacobianRejectReason;  // 60
	// Bucketing follow-up (diagnostic only).  Written by initialMain inside the same
	// `if (pushConst.debugDump != 0)` block that fills the columns above, so DEBUG_DUMP = 0 does not
	// touch them and the rendered image / random stream are unaffected.  They let the offline deficit
	// analysis bucket pixels by material, canonical cosine and camera depth.
	float matIdx;                // 64  x1 material index (pixelData.materialIndex); -1 = no surface
	float cosX1;                 // 68  dot(wi_canonical, n1); 0 when there is no canonical direction
	float depthX1;               // 72  |x1 - cameraPosition| in metres; 0 when there is no surface
	float padding0;              // 76  keeps sizeof a multiple of 8 (CHECK_STRUCT_ALIGNMENT)
	// Phase E: per candidate spatial dump (diagnostic only, written by spatialMain inside its
	// `debugDump != 0` block).  Slot i:
	//   candA[i] = (W_j, J_j, p_hat_cur, p_hat_<-j)
	//   candB[i] = (m_j, visibility)   visibility = 1 iff the candidate passed the validity chain
	//                                     (J > 0 && cos > 0 && visible)
	// An unused slot keeps J = 0, which no valid candidate can have (a real zero-weight candidate
	// still has J > 0), so "empty" and "zero weight" are distinguishable offline.
	float4 candA[ReSTIR_GI2_DumpCandidateCount];   //  80
	float2 candB[ReSTIR_GI2_DumpCandidateCount];   // 128
	// Spatial summary (Phase E): w_c = m_c * weightSum_t and sum_j w_j.  p_hat_sel is NOT duplicated:
	// it is the existing column 5 (`pHat`), which spatialMain refreshes to the selected sample's
	// p_hat_cur.  Written by spatialMain only when the dump is on.
	float wCanonical;            // 152  w_c = m_c * weightSum_t (the canonical candidate's weight)
	float sumWj;                 // 156  sum_j w_j over the merged neighbours
	// Step 2 attribution (dump only, never read back into a weight): per candidate slot i < 3,
	//   candPsrc[i] = p_source_j of the neighbour (its own sourcePdf, carried through the tile w)
	//   candM[i]    = M_j of the neighbour reservoir (the confidence *entering* this merge)
	// so the offline check can test W_j * p_source_j == 1 (exact while M_j == 1) and correlate
	// rho_j = p_source_c / p_source_j with m_j.  x/y/z = slot 0/1/2, w is always 0.
	float4 candPsrc;             // 160
	float4 candM;                // 176
	// Anchor dump (dump only, never read back into a weight): the world space position x1 of the
	// canonical sample this pixel shaded, so an analytic fixture can be evaluated at the actual
	// geometry instead of a camera reprojection.  xyz = x1, w = 0.
	float4 hitPosX1;             // 192
	// Step 1 (H test, dump only, never read back into a weight): the canonical's pHat *before* the
	// spatial merge, so an offline check can condition on "the canonical can produce y"
	// (pHatCanonical > 0).  x = pHatCanonical, yzw = 0.
	float4 canonical;            // 208
	// Step ② + ③ (canonical MIS, dump only, never read back into a weight): the second evaluation of
	// the spatial pass, i.e. neighbour j's target pulled back to and evaluated *at the canonical
	// sample* Y_c.  Slot i (< 3) is the same candidate slot as candA / candB.
	//   pLeftCanon.xyz    = p_hat_j(T_j^{-1}(Y_c)) / J*  of slots 0/1/2
	//   pLeftCanon.w      = sum over the dumped slots (not over every merged candidate when k > 3)
	//   jacobianCanon.xyz = J* of the same shift (a different Jacobian than candA[i].y = J_j)
	float4 pLeftCanon;           // 224
	float4 jacobianCanon;        // 240
	// canonMis = (misSumAtYc, canonicalSkipped, rejectedCanonicalTerms, rejectedByVisibilityOnly):
	//   x = sum_j ((C-1)/C) * p_hat_{<-j}(Y_c) / (p_hat(Y_c) + (C-1) * p_hat_{<-j}(Y_c)), i.e. the
	//       step ③ sum that m_c = clamp(1 - that, 0, 1) is built from,
	//   y = 1 iff the p_hat(Y_c) == 0 early out (step ④) fired, in which case m_c = 1/C and no term
	//       was evaluated,
	//   z = number of candidates whose canonical term was rejected (J* <= 0, neighbour cosine <= 0,
	//       degenerate neighbour -> Y_c distance, or a non finite quotient); those terms are 0.
	//   w = the subset of z rejected by *visibility alone* (cosine and J* were fine, the
	//       x1j -> x2c segment is blocked); tells occlusion rejections from geometric ones.
	float4 canonMis;             // 256
};
CHECK_STRUCT_ALIGNMENT(DebugPixel_ReSTIR_GI2)

// Push constant of the raster velocity pass (same shape as the ReSTIR_GI one).
struct CreateGBufferPushConstant_ReSTIR_GI2 {
	float4x4  vpMatrix_lastFrame;       //   0
	float4x4  tansfromMatrix_lastFrame; //  64
	int       instanceIndex;            // 128
	int       padding0;                 // 132
	SceneInfo* sceneInfoAddress;        // 136
};
CHECK_STRUCT_ALIGNMENT(CreateGBufferPushConstant_ReSTIR_GI2)

// Push constant of all three compute passes.  Must stay <= 256 B (VkPushConstantRange limit).
struct ReSTIR_GI2Constant {
	int mode           = 1;      //  0  0 = f / p_source (no reservoir), 1 = f * W (through reservoir)
	int frameIndex     = 0;      //  4
	int maxFrameCount   = 512;   //  8  length of the temporal accumulation window (<maxFrames>):
	                             //     <= 1 disables temporal reuse and the render() frame cap
	int spp            = 1;      // 12  M1 always feeds 1 canonical sample per pixel
	// Phase B: the area light *count* moved out of the push constant -- the shader reads
	// SceneInfo.numLights (clamped to LIGHT_COUNT), which is where the light list lives now.  This
	// slot is the B3 self check instead:
	//   RESTIR_GI2_AREA_SAMPLER / <areaSampler>  0 = follow the XML (SphericalRectangleSample)
	//                                            1 = force the uniform area sampler
	//                                            2 = force the solid angle (spherical rectangle) sampler
	// Both samplers estimate the same integral, so the two forced runs must agree within noise; a
	// disagreement is a pdf bookkeeping bug, not noise.
	int areaSampler    = 0;      // 16
	int debugDump      = 0;      // 20  0/1 boolean switch (int: C++ bool is 1 B, Slang bool is 4 B)
	int accumulate     = 0;      // 24  0/1 image space frame accumulation (M1 only, see PixelData)
	int temporalJacobian = 1;    // 28  1 = real shift Jacobian from the previous frame's G-buffer
	                             //     (M4 default); 0 = J_t = 1 (ReSTIR GI 2021 temporal stage, SPEC A3)
	SceneInfo* sceneInfoAddress = nullptr; // 32
	uint2      screenSize       = { 0, 0 }; // 40
	// M3 spatial reuse.  spatialNeighbors = k of the defensive pairwise MIS (SPEC 4.2), i.e. how many
	// neighbours one pixel merges per frame; spatialRadius is the pixel radius the offset table was
	// generated with (informational here, the table itself is pre-scaled on the CPU side);
	// spatialVisibility != 0 traces the x_v -> x_2 shadow ray required by SPEC V19 / A4.
	//
	// The struct default is 0, but the shipped config sets 4 (rendererInfo.xml, commit 939dbe6).  The
	// k-dependent bias this field used to carry (k=1 +5.2%, k=3 +13.6% tonemapped block median) was a
	// canonical MIS evaluation bug, fixed in 99d338d: after the fix k=1/2/3 measure <=0.2% on the
	// closed-form fixtures and the fingerprint E[m_c] = 1/C + q_c/C^2 matches (VERIFY_canonical_mis.md).
	// k = 0 stays available and costs only noise (cross seed sqrt(var) 16.75 vs 9.80 on veach-ajar); the
	// frozen 6-SHA baselines were recorded with k = 0, so a regression run must set it explicitly.
	int        spatialNeighbors  = 0;   // 48
	int        spatialRadius     = 20;  // 52
	int        spatialVisibility = 1;   // 56
	// M5a zero copy ping pong: which element of the two element PixelData descriptor array this pass
	// reads / writes.  0 = H (history), 1 = W (workspace).  The C++ side computes the indices once per
	// frame in preRender() and assigns the per pass values right before each dispatch (see
	// ReSTIR_GI2::render()): a shader entry point never derives them itself.
	int        inputBufferIndex  = 0;   // 60
	int        outputBufferIndex = 1;   // 64
	// M5b: 1 = bump lightHistogramBuffer in evalNEE (debug only, default 0 = no atomic at all).
	// Occupies the slot that used to be padding.
	int        lightHistogram    = 0;   // 68
	// M5b: M_cap, the only clamp of the reservoir confidence (SPEC 3.2).  It was the compile time
	// constant kGIReservoirMCap = 20 until the M_cap matrix experiment needed it at runtime.
	// Used in exactly two places, both in ReSTIR_GI2.slang:
	//   * FinalizeGIResampling(): res.M = min(res.M, mCap)          (the exit clamp, SPEC 3.2)
	//   * the temporal Talbot merge: c_prev = min(M_prev, mCap)     (SPEC 4.2)
	// Range [1, 512]: M is a float sample count / confidence, exact well past 512; the cap is also the
	// temporal memory length (~mCap frames), so 512 already spans the whole default <maxFrames> window
	// and larger values only add lag (the Talbot weight c/(1+c) is within 0.2% of 1 there anyway).
	int        mCap              = 20;  // 72
	// Phase C acceptance: 1 = shadeMain writes the per pixel (direct, reservoir) term statistics into
	// termStatsBuffer (env RESTIR_GI2_TERM_STATS, default 0 = one bool test, nothing written).  It
	// occupies the slot that used to be padding5, so no existing offset moved (the block grew to
	// 104 B only when Phase D appended neeAtX1 / zeroDeclaredEmitterHit after lightMask).
	// It is a measurement switch only: no weight, no sample and no random number depends on it.
	int        termStats         = 0;   // 76  (was padding5)
	// M5b: seed base for the paired-seed matrix experiment.  Every pass derives its random stream from
	// xxhash32(pixel, frameIndex + seedBase * 0x9E3779B1u); with the default 0 that term is exactly 0,
	// so the hash input -- and therefore every sample -- is unchanged.  Any other value shifts the
	// whole stochastic chain (initial + spatial are both fed from it), which is what makes
	// "same seedBase across the {20,40,80} x {J_t 0,1} cells" a paired comparison.
	int        seedBase          = 0;   // 80
	int        padding6          = 0;   // 84  keeps the block a multiple of 8 B
	// M5b debug switches (not estimator parameters; both default to the historical behaviour).
	//   directOnly : 1 = shadeMain drops the GI term (f(z)*W / f/p_source) and initialMain skips the
	//                second bounce, so the image is emissive + direct(NEE at x1) only.  It exists to
	//                isolate "the multi area light scene is too dark in direct light" from the GI side.
	//   lightMask  : bit i = let scene light i participate in the NEE light selection.  Implemented
	//                *unbiasedly*: choose uniformly among the allowed lights and normalise by
	//                1 / (allowedCount * pdf_light), never by masking after a full-range pick.
	//                The bit range is numLights (SceneInfo.numLights, at most LIGHT_COUNT).
	int        directOnly        = 0;   // 88
	uint       lightMask         = 0xFFFFFFFFu;  // 92  all lights allowed
	// Phase A of the BSDF-only direct light: the default is now 0, i.e. the shipped estimator samples
	// the direct light with the BSDF and drops the x1 NEE sample.  Source priority:
	// env RESTIR_GI2_NEE_X1 > xml <neeAtX1> > default 0.
	//   1 = initialMain runs evalNEE() at x1 and shadeMain adds the direct term (the pre-Phase-A
	//       behaviour; the Phase C / M6a baselines were produced with this value).
	//   0 = the direct term is DROPPED, not re-estimated: pixelData.directLight = 0 and initialMain
	//       rolls the random stream back to the state before evalNEE(), so x2 and every downstream
	//       pass draw exactly the same numbers as with 1 -- the two modes then differ by the direct
	//       term only.  The declared <light> emitters are then covered by the BSDF sample at x2
	//       (rule 1 is gated off with neeAtX1 == 0), which is what makes this a pure BSDF-sampled
	//       direct light estimator.
	int        neeAtX1           = 0;   // 96
	// Phase D: rule 1 switch (Phase C: "x2 on a declared emitter -> radiance 0").
	//   1 = the historical rule: the emitter -> x1 -> eye transport is what the NEE at x1 already
	//       estimated, so baking the emitter's radiance into the x2 BSDF sample would count it twice.
	//   0 = x2 takes the material emissive of the declared emitter instead.  Together with
	//       neeAtX1 = 0 this is a genuine BSDF-only estimator (unbiased, noisy): both arms estimate
	//       the same integral, so the two converged images must agree -- that agreement is the check.
	// Phase A: rule 1 is additionally gated on neeAtX1 -- with neeAtX1 = 0 the x1 NEE does not exist,
	// so "the NEE already covered this transport" is false and the BSDF sample must keep the emitter.
	// Rules 2/3/4 (unlisted emitter, environment miss, ordinary surface) are NOT affected by either
	// switch and stay exactly as Phase C defined them.
	int        zeroDeclaredEmitterHit = 1;  // 100
	// Phase D follow-up (measurement only): 1 = spatialMain writes the per pixel MIS statistics into
	// misStatsBuffer (env RESTIR_GI2_MIS_STATS, default 0 = one bool test, nothing written).  Two
	// float4 per pixel: (sumMSurviving, misSum, rejectedAfterMIS, C) and the rejection reason counts
	// (jacobian, cos/distance, visibility, environment).  No weight, sample or random number depends
	// on it.  It occupies the slot that used to be the tail padding of the 104 B block, so the block
	// grows to 112 B and no existing offset moves.
	int        misStats          = 0;   // 104 (was tail padding)
	// Phase E (measurement only): 1 = the dump's lr/lg/lb columns carry the *accumulated*
	// (converged) linear color instead of the single frame value (env RESTIR_GI2_DUMP_ACCUM,
	// default 0).  It only changes the debug readback, never the shaded image or the random stream.
	int        dumpAccum         = 0;   // 108 (was tail padding)
	// B1/B2/B3 bisection (diagnostic only, default 0; see build/logs/restir_gi2/VERIFY_bisect.md).
	int        diagSelfNeighbor     = 0;   // 112  1 = spatial candidate is the pixel itself
	int        diagForceJacobianOne = 0;   // 116  1 = shiftJacobian returns 1 after all rejections
	int        diagForceWOwn        = 0;   // 120  1 = w_j uses 1/p_source of the *current* pixel
	// B4 bisection (diagnostic only, default 0): every gathered candidate gets the canonical's
	// (1 / p_source, p_hat) pair, so m_j and w_j use one set of quantities and the only difference
	// left between a candidate and the canonical is the sample position.
	int        diagForcePairOwn     = 0;   // 124  1 = candidate uses the canonical's (1/p_source, p_hat)
	int        padding8             = 0;   // 128  keeps sizeof a multiple of 8 (now 136)
	// Temporal reuse switch (UI / <temporalReuse> / env RESTIR_GI2_TEMPORAL_REUSE, default 1).
	// 0 = the temporal pass must not merge the previous frame's reservoir at all: M is not
	// accumulated (stays 1), weightSum is the canonical sample's only, W = weightSum / p_hat as usual.
	// This is NOT <maxFrames> = 1 (that still merges one frame) and NOT mCap = 0 (that clamps M).
	int        temporalReuse        = 1;   // 132
};
CHECK_STRUCT_ALIGNMENT(ReSTIR_GI2Constant)

// The byte offsets above are the contract with Slang (scalar / std430 layout, GLSLForceScalarLayout).
// These compile time checks are the C++ half of the "write both sides in the same round" rule.
#ifdef __cplusplus
static_assert(sizeof(GIReservoir) == 64, "GIReservoir sizeof changed");
static_assert(offsetof(GIReservoir, position) == 0, "GIReservoir.position");
static_assert(offsetof(GIReservoir, normal) == 12, "GIReservoir.normal");
static_assert(offsetof(GIReservoir, radiance) == 24, "GIReservoir.radiance");
static_assert(offsetof(GIReservoir, weightSum) == 36, "GIReservoir.weightSum");
static_assert(offsetof(GIReservoir, W) == 40, "GIReservoir.W");
static_assert(offsetof(GIReservoir, M) == 44, "GIReservoir.M");
static_assert(offsetof(GIReservoir, age) == 48, "GIReservoir.age");
static_assert(offsetof(GIReservoir, RNGState) == 52, "GIReservoir.RNGState");
static_assert(offsetof(GIReservoir, pHat) == 56, "GIReservoir.pHat");
static_assert(offsetof(GIReservoir, isEnvironment) == 60, "GIReservoir.isEnvironment");

static_assert(sizeof(PixelData_ReSTIR_GI2) == 168, "PixelData_ReSTIR_GI2 sizeof changed");
static_assert(offsetof(PixelData_ReSTIR_GI2, hitPos) == 64, "PixelData.hitPos");
static_assert(offsetof(PixelData_ReSTIR_GI2, hitNormal) == 76, "PixelData.hitNormal");
static_assert(offsetof(PixelData_ReSTIR_GI2, outgoing) == 88, "PixelData.outgoing");
static_assert(offsetof(PixelData_ReSTIR_GI2, emissive) == 100, "PixelData.emissive");
static_assert(offsetof(PixelData_ReSTIR_GI2, directLight) == 112, "PixelData.directLight");
static_assert(offsetof(PixelData_ReSTIR_GI2, f) == 124, "PixelData.f");
static_assert(offsetof(PixelData_ReSTIR_GI2, sourcePdf) == 136, "PixelData.sourcePdf");
static_assert(offsetof(PixelData_ReSTIR_GI2, materialIndex) == 140, "PixelData.materialIndex");
static_assert(offsetof(PixelData_ReSTIR_GI2, accum) == 144, "PixelData.accum");
static_assert(offsetof(PixelData_ReSTIR_GI2, sampleCount) == 156, "PixelData.sampleCount");
static_assert(offsetof(PixelData_ReSTIR_GI2, texCoords) == 160, "PixelData.texCoords");

static_assert(sizeof(DebugPixel_ReSTIR_GI2) == 272, "DebugPixel_ReSTIR_GI2 sizeof changed");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, p_source) == 4, "DebugPixel.p_source");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, M) == 8, "DebugPixel.M");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, pHat) == 12, "DebugPixel.pHat");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, misWeightPrev) == 16, "DebugPixel.misWeightPrev");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, misWeightCur) == 20, "DebugPixel.misWeightCur");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, pHatCurPrev) == 24, "DebugPixel.pHatCurPrev");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, jacobianTemporal) == 28, "DebugPixel.jacobianTemporal");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, linearColor) == 32, "DebugPixel.linearColor");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, misWeightSpatial) == 44, "DebugPixel.misWeightSpatial");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, spatialCandidates) == 48, "DebugPixel.spatialCandidates");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, spatialMisSum) == 52, "DebugPixel.spatialMisSum");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, weightSum) == 56, "DebugPixel.weightSum");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, jacobianRejectReason) == 60, "DebugPixel.jacobianRejectReason");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, matIdx) == 64, "DebugPixel.matIdx");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, cosX1) == 68, "DebugPixel.cosX1");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, depthX1) == 72, "DebugPixel.depthX1");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, padding0) == 76, "DebugPixel.padding0");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, candA) == 80, "DebugPixel.candA");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, candB) == 128, "DebugPixel.candB");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, wCanonical) == 152, "DebugPixel.wCanonical");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, sumWj) == 156, "DebugPixel.sumWj");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, candPsrc) == 160, "DebugPixel.candPsrc");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, candM) == 176, "DebugPixel.candM");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, hitPosX1) == 192, "DebugPixel.hitPosX1");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, canonical) == 208, "DebugPixel.canonical");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, pLeftCanon) == 224, "DebugPixel.pLeftCanon");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, jacobianCanon) == 240, "DebugPixel.jacobianCanon");
static_assert(offsetof(DebugPixel_ReSTIR_GI2, canonMis) == 256, "DebugPixel.canonMis");

static_assert(sizeof(CreateGBufferPushConstant_ReSTIR_GI2) == 144, "GBuffer push constant sizeof changed");
static_assert(offsetof(CreateGBufferPushConstant_ReSTIR_GI2, tansfromMatrix_lastFrame) == 64, "GBuffer pc.tansfromMatrix_lastFrame");
static_assert(offsetof(CreateGBufferPushConstant_ReSTIR_GI2, instanceIndex) == 128, "GBuffer pc.instanceIndex");
static_assert(offsetof(CreateGBufferPushConstant_ReSTIR_GI2, sceneInfoAddress) == 136, "GBuffer pc.sceneInfoAddress");

static_assert(sizeof(ReSTIR_GI2Constant) == 136, "ReSTIR_GI2Constant sizeof changed");
static_assert(sizeof(ReSTIR_GI2Constant) <= 256, "push constant must stay <= 256 B");
static_assert(offsetof(ReSTIR_GI2Constant, maxFrameCount) == 8, "pc.maxFrameCount");
static_assert(offsetof(ReSTIR_GI2Constant, areaSampler) == 16, "pc.areaSampler");
static_assert(offsetof(ReSTIR_GI2Constant, debugDump) == 20, "pc.debugDump");
static_assert(offsetof(ReSTIR_GI2Constant, accumulate) == 24, "pc.accumulate");
static_assert(offsetof(ReSTIR_GI2Constant, temporalJacobian) == 28, "pc.temporalJacobian");
static_assert(offsetof(ReSTIR_GI2Constant, sceneInfoAddress) == 32, "pc.sceneInfoAddress");
static_assert(offsetof(ReSTIR_GI2Constant, screenSize) == 40, "pc.screenSize");
static_assert(offsetof(ReSTIR_GI2Constant, spatialNeighbors) == 48, "pc.spatialNeighbors");
static_assert(offsetof(ReSTIR_GI2Constant, spatialRadius) == 52, "pc.spatialRadius");
static_assert(offsetof(ReSTIR_GI2Constant, spatialVisibility) == 56, "pc.spatialVisibility");
static_assert(offsetof(ReSTIR_GI2Constant, inputBufferIndex) == 60, "pc.inputBufferIndex");
static_assert(offsetof(ReSTIR_GI2Constant, outputBufferIndex) == 64, "pc.outputBufferIndex");
static_assert(offsetof(ReSTIR_GI2Constant, lightHistogram) == 68, "pc.lightHistogram");
static_assert(offsetof(ReSTIR_GI2Constant, mCap) == 72, "pc.mCap");
static_assert(offsetof(ReSTIR_GI2Constant, termStats) == 76, "pc.termStats");
static_assert(offsetof(ReSTIR_GI2Constant, seedBase) == 80, "pc.seedBase");
static_assert(offsetof(ReSTIR_GI2Constant, directOnly) == 88, "pc.directOnly");
static_assert(offsetof(ReSTIR_GI2Constant, lightMask) == 92, "pc.lightMask");
static_assert(offsetof(ReSTIR_GI2Constant, neeAtX1) == 96, "pc.neeAtX1");
static_assert(offsetof(ReSTIR_GI2Constant, zeroDeclaredEmitterHit) == 100, "pc.zeroDeclaredEmitterHit");
static_assert(offsetof(ReSTIR_GI2Constant, misStats) == 104, "pc.misStats");
static_assert(offsetof(ReSTIR_GI2Constant, dumpAccum) == 108, "pc.dumpAccum");
static_assert(offsetof(ReSTIR_GI2Constant, diagSelfNeighbor) == 112, "pc.diagSelfNeighbor");
static_assert(offsetof(ReSTIR_GI2Constant, diagForceJacobianOne) == 116, "pc.diagForceJacobianOne");
static_assert(offsetof(ReSTIR_GI2Constant, diagForceWOwn) == 120, "pc.diagForceWOwn");
static_assert(offsetof(ReSTIR_GI2Constant, diagForcePairOwn) == 124, "pc.diagForcePairOwn");
static_assert(offsetof(ReSTIR_GI2Constant, padding8) == 128, "pc.padding8");
static_assert(offsetof(ReSTIR_GI2Constant, temporalReuse) == 132, "pc.temporalReuse");
#endif

NAMESPACE_SHADERIO_END()
#endif


