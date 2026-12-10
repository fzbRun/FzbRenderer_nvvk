#pragma once

#include <common/Shader/shaderStructType.h>

#ifdef __cplusplus
#include <cstddef>  // offsetof, only needed by the C++ half of this shared header
#endif

#ifndef FZBRENDERER_RESTIR_PT_SHADER_IO_H
#define FZBRENDERER_RESTIR_PT_SHADER_IO_H
NAMESPACE_SHADERIO_BEGIN()

// Compute tile size shared by all five ReSTIR_PT passes.
#define ReSTIR_PT_GroupSize 16
// Hard cap on <spatialNeighbors> (the spatial pass keeps its gathered candidates in a fixed array).
// M0 never uses it; the value is parsed and clamped on the C++ side already so the xml is stable.
#define ReSTIR_PT_MaxSpatialNeighbors 8
// M1-B: confidence cap of the temporal Talbot merge (same default as ReSTIR_GI2's <mCap> = 20).
// c = min(M_prev, mCap); on a static self-pixel scene m_prev -> mCap/(1+mCap) = 20/21 once saturated.
#define ReSTIR_PT_MCap 20
// S1b: maximum path length in segments (S0b clamps maxPathLength to [2, 8]); replayPath_PT's fixed
// vertex array is sized by it.
#define ReSTIR_PT_MaxPathLength 8
// depth3 (route A): pathFlags bits.  hasSecond = the sample is a 2-vertex path (x2 non-emissive, x3
// emissive); pathLen is the reservoir path length in *vertices after the camera* (2 = direct, 3 =
// indirect), the value dump col 19 (pathDepth) will report.
#define ReSTIR_PT_RcHasSecond 1u
#define ReSTIR_PT_RcPathLenShift 8u
// S1a pathFlags layout (uint, offset 28).  bit0 hasSecond is kept as a separate flag (temporal/spatial
// test it directly); tech = which lobe produced the suffix (0 = BSDF, reserved for NEE later); pathLen =
// path length in vertices after the camera (1 camera-direct, 2 direct, 3 indirect); rcId = index of the
// reconnection vertex (2 = x2) or ReSTIR_PT_RcIdNone when there is none.
#define ReSTIR_PT_RcTechShift 4u
#define ReSTIR_PT_RcIdShift 12u
#define ReSTIR_PT_RcIdNone 0xFFu
// route B (DEPTH3_CONTRACT §7.4): J magnitude rejection window.  J outside [Jmin, Jmax] => the
// candidate is INVALID (w_prev = 0), never clamped/scaled: clamping would bias, dropping does not.
// M2: neighbour offset table size.  Must equal ReSTIR_GI2_NeighborOffsetCount (8192) so the ported
// createNeighborOffsets() is a drop-in; checked at startup.
#define ReSTIR_PT_NeighborOffsetCount 8192
// Reconnection d_min (paper 5.3; contract C7: scene scale 1% ~ 0.02 for the analytic fixture).
#define ReSTIR_PT_DMin 0.02f
// alpha_min (paper 5.3): reject a reconnection whose two segments bend by more than this angle
// (cos threshold 0.5 = 60 deg); d_min only guards degenerate distance, not grazing bends.
#define ReSTIR_PT_AlphaMinCos 0.5f
#define ReSTIR_PT_JMin 0.5f
#define ReSTIR_PT_JMax 2.0f

// Set 1 bindings of the ReSTIR_PT passes.  binding 0 must stay the TLAS because
// feature/PathTracing/shaders/pathTracingCommon.slang hardcodes it
// (DynamicSetBindingPoints_PT::eTlas_PT), and initial/shade include that header for RayQuery.
// M1-B adds the ping-pong pair (cur / prev) and the debug channel used by the m_prev self check.
enum ReSTIR_PTSet1BindingPoints {
	eTlas_ReSTIR_PT          = 0,  // RaytracingAccelerationStructure (pathTracingCommon)
	eReservoir_ReSTIR_PT     = 1,  // RWStructuredBuffer<PTReservoir>, current frame (canonical -> final)
	eReservoirPrev_ReSTIR_PT = 2,  // RWStructuredBuffer<PTReservoir>, previous frame's final reservoir
	eDebug_ReSTIR_PT         = 3,  // RWStructuredBuffer<PTDebugPixel>, m_prev self check channel
	eNeighborOffsets         = 4,  // StructuredBuffer<uint>, M2 neighbour offsets (int8 pairs)
};

// ---------------------------------------------------------------------------------------------
// S1a reservoir: the 112 B paper table of VARIABLE_PATH_LENGTH_CONTRACT §2 plus a 16 B dump-only tail
// (matIdx + hitPos), 128 B total.  The reconnection vertex is stored as (instance, primitive, bary) and
// its derived pos/normal are reconstructed (reconstructVertex in ReSTIR_PT_common.slang); the suffix
// direction/radiance travel as rcWi / rcRadiance.  NEE fields are placeholders (rcCached, TODO).
// Scalar layout (GLSLForceScalarLayout = 1): float3 is 12 B / 4 B aligned, never 16 B.
//
// Dump column order: SINGLE SOURCE is build/logs/restir_pt/compare_energy.py (docstring + parser,
// 18 columns since M1-A: the M0 16 columns and the M1-B m_prev are append-only and col 17 adds the
// temporal candidate "accept" flag, which lives in PTDebugPixel.acceptSave below).  Do not repeat the
// column list here; this comment only names the reservoir fields that feed it (radiance -> cols 6-8,
// pHat -> 10, weightSum -> 9, hitCount -> 11, hitPos -> 2-4, matIdx -> 5, pSource -> 15; omega has no
// column of its own -- it is the sample the p_source column belongs to).
// ---------------------------------------------------------------------------------------------
struct PTReservoir {
	// --- S1a replay schema: the 112 B paper table of VARIABLE_PATH_LENGTH_CONTRACT §2 ---
	float3 radiance;        //   0  f(z): the canonical sample's contribution numerator (not / p_source)
	float  weightSum;       //  12  sum_i w_i (streaming lane, NOT W); mode1 divisor is pHat
	float  pHat;            //  16  target function value p_hat(y)
	float  pSource;         //  20  solid-angle pdf of the canonical sample (never an area pdf)
	float  M;               //  24  candidate count (in pass) / confidence (across frames)
	uint   pathFlags;       //  28  bit0 hasSecond | bits4-7 tech (lobe) | bits8-11 pathLen | bits12-19 rcId
	uint   initRandomSeed;  //  32  path root seed (sub-pixel jitter + first hop)
	uint   rcSeed;          //  36  RNG state at the reconnection vertex (suffix replay root)
	uint   rcInstanceID;    //  40  x2 TLAS instance (reconnection vertex)
	uint   rcPrimIndex;     //  44  x2 triangle index
	float2 rcBary;          //  48  x2 barycentrics (CommittedTriangleBarycentrics convention)
	float3 rcWi;            //  56  omega2: the direction sampled at x2 (toward x3)
	float3 rcRadiance;      //  68  Le(x3), the suffix radiance (x3 is never stored)
	float3 rcCached;        //  80  NEE placeholder (TODO: never written or read)
	float3 omega;           //  92  the receiver's reusable direction omega (p_source is its pdf)
	uint   rngState;        // 104  seed that reproduces the canonical sample (post-hop-1 state)
	// --- dump-only diagnostics, outside the 112 B paper table (the user's 128 B extension) ---
	int    matIdx;          // 108  x1 material (replaces the table's pad slot; compare_energy mask)
	float3 hitPos;          // 112  x1 world position; compare_energy.py rebuilds the closed form from it
	uint   hitCount;        // 124  emissive hits of this pixel (dump col 11, never imaged)
};                          // 128 B
CHECK_STRUCT_ALIGNMENT(PTReservoir)

// m_prev self-check channel + M1-A acceptance / reprojection counters, one entry per pixel (set 1
// binding 3).  The temporal pass writes it every frame; the dump reads the save frame and the run
// cumulative counters.  Not part of the reservoir: m_prev is a per-frame MIS bookkeeping value, not
// reservoir state (dump col 16 reads it), and the M1-A counters are diagnostics only.
//
// Two groups, never mixed:
//   * `*Save`      -- 0/1 for the frame being dumped (col 17 = acceptSave);
//   * `*Frames`    -- per-pixel count of frames with that event; summed on the host into the run totals.
// "attempted" = MA1's A: the reprojected previous pixel holds a reusable direction sample
// (M_prev>0 && pHat_prev>0 && pSource_prev>0 && |omega_prev| ~ 1).  "accept"/hit = MA1's H: A and the
// same world direction, re-traced from the current x1, hits an emissive body with f_cur>0.  The
// acceptance rate is H/A (never H/P) -- both are reported from these counters.
struct PTDebugPixel {
	uint  violations;               //  0  frames (per pixel) with |m_prev - c/(1+c)| > 1e-6 (self pixel only)
	uint  maxDiffBits;              //  4  asuint(max |m_prev - c/(1+c)|) over frames (floats monotone for >= 0)
	float mPrev;                    //  8  m_prev of the save frame (0 when no temporal candidate merged)
	float pHatCurPrev;              // 12  p_hat_cur(omega_prev) recomputed at the current receiver (save frame)
	float pPrevMapped;              // 16  stored previous p_hat (the pulled-back P_prev, save frame)
	uint  merged;                   // 20  1 when the save frame had a temporal candidate slot (mergeFrame)
	// M1-A save-frame flags (feed dump col 17 and the "m1a accept stats" log line).
	uint  acceptSave;               // 24  1 iff the save frame's temporal candidate was accepted (H) -> col 17
	uint  attemptSave;              // 28  1 iff the save frame attempted reuse (A)
	uint  reprojOkSave;             // 32  1 iff MA4 reprojection succeeded (in bounds + previous receiver)
	uint  receiverSave;             // 36  1 iff the save frame had a receiver x1 (P)
	uint  crossAttemptSave;         // 40  1 iff attemptSave and the reprojected pixel != current pixel
	uint  crossHitSave;             // 44  1 iff acceptSave and cross pixel
	// M1-A run-cumulative counters (per-pixel event counts, summed by the dump).
	uint  receiverFrames;                    // 48  P frames: temporal frame with a receiver x1
	uint  reprojOkFrames;                    // 52  reprojection geometry success (MA4 numerator)
	uint  reprojFailDegenerateFrames;        // 56  non-finite clip / w <= 0 / receiver re-trace failed
	uint  reprojFailBoundsFrames;            // 60  projected outside [0,w) x [0,h)
	uint  reprojFailNoPrevReceiverFrames;    // 64  previous pixel had no receiver (matIdx < 0)
	uint  attemptFrames;                     // 68  A frames
	uint  hitFrames;                         // 72  H frames
	uint  candidateInvalidFrames;            // 76  candidate slot but no reusable direction (e.g. no omega)
	uint  failBacksideFrames;                // 80  H rejected: cos(theta_x1) <= 0
	uint  failMissFrames;                    // 84  H rejected: re-traced ray missed the scene
	uint  failNonEmissiveFrames;             // 88  H rejected: re-traced ray hit a non-emissive body
	uint  selectedFrames;                    // 92  frames where Talbot resampling selected the temporal sample
	// depth3 (route A) support counters: does the second segment actually produce a light hit?
	uint  hit2Save;                          // 96  1 iff the save frame's canonical sample has a second segment
	uint  suffixAttemptFrames;               //100  canonical samples that reached a non-emissive x2 (suffix possible)
	uint  suffixHitFrames;                   //104  reused suffixes whose re-traced x3 was emissive
	uint  hit2Frames;                        //108  frames where the canonical sample has a second segment
	uint  jSaveBits;                         //112  asuint(J) of the save frame (dump col 19); 0 = no candidate
	uint  jEvalFrames;                       //116  route B frames where J was evaluated (rejection denominators)
	uint  jRejectFrames;                     //120  route B frames where J fell outside [Jmin, Jmax] (failJ)
	uint  fallbackFrames;                    //124  M1-A policy: frames where the cross-pixel source was empty and
	                                         //     the merge fell back to this pixel's own previous reservoir
	uint  crossGuardFrames;                  //128  GUARD: cross-pixel temporal candidates discarded
	uint  rSave;                             //132  M2: rejected neighbour slots of the save frame
	// M2 rejection classes (independent; never reuse the temporal counters as scratch)
	uint  rejDmin;                           //136  reconnection rejected: d < ReSTIR_PT_DMin
	uint  rejCos;                            //140  reconnection rejected: a signed cosine <= 0
	uint  rejJ;                              //144  reconnection rejected: J <= 0 / non-finite / out of window
	uint  rejVis;                            //148  reconnection rejected: visibility ray blocked
	uint  rejAlpha;                          //152  reconnection rejected: bend at x2 > alpha_min
	uint  rejNoSuffix;                       //156  candidate rejected: neighbour has no depth3 suffix
	// S0a (1) fixed-quota failures, cumulative over the run; both must stay 0.  Non-zero means
	// ReSTIR_PT_SampleQuota (3) is too small for some (type, delta) pair: raise it and re-measure.
	uint  rngOverflow;                       //160  hops where rngDrawCount could not resolve the count
	uint  quotaOverflow;                     //164  hops where the read-back count exceeded the quota
	// S1b-1 replay self-check (RESTIR_PT_REPLAY_CHECK; all 0 when the switch is off):
	uint  replayMaxErrBits;                  //168  asuint(max |replay - base| over all vertices) of the save frame
	uint  replayMismatch;                    //172  1 iff any vertex was invalid/mismatched or maxErr > 1e-6
	uint  replayR1Mismatch;                  //176  1 iff the two same-parameter replays differ bitwise (R1)
	uint  failReplay;                        //180  S1b-2: reconnection deferred to replay (d_min / delta lobe)
};
CHECK_STRUCT_ALIGNMENT(PTDebugPixel)

// Push constant of the five ReSTIR_PT compute passes.  The base class has its own
// PathTracingPushConstant for the ray tracing pipeline; this one is only for our passes.
struct ReSTIR_PTPushConstant {
	int screenWidth;       //  0
	int screenHeight;      //  4
	int frameIndex;        //  8
	int maxFrameCount;     // 12
	int spp;               // 16  (kept for the future per-frame spp loop; no shader reads it yet)
	int temporalReuse;     // 20
	int spatialNeighbors;  // 24
	int seedBase;          // 28
	int mode;              // 32  0 = f / p_source (no reservoir), 1 = f * W
	int mCap;              // 36  M1-B: M cap, c = min(M_prev, mCap); replaces the M0 pad (size unchanged)
	SceneInfo* sceneInfoAddress;  // 40  scene buffer address (same pattern as PathTracingPushConstant)
	int reprojOffset;      // 48  M1-A offset experiment: x shift (px) of the temporal source pixel; 0 = M1-A behavior
	int forceInvalid;      // 52  M1-A diagnostic: 1 = treat every temporal candidate as invalid (w_prev = 0)
	int forceEmptySrc;     // 56  M1-A diagnostic: 1 = treat every cross-pixel source reservoir as empty
	int visibility;        // 60  reuse visibility switch (1 = on, production; 0 = skip the shadow ray).
	                       //     GI2 negative control equivalent (ReSTIR_GI2 <spatialVisibility value="0"/>).
	int depth3;            // 64  1 = sample/merge the second segment (depth3 route A); 0 = depth2 only (test)
	float rcLeScale;       // 68  test-only negative control: scales Le(x3) (1.0 = production)
	int rcMode;            // 72  test-only (RESTIR_PT_RC_MODE): 0 = reuse omega2 (production),
	                       //     1 = E2: re-derive p2 at the CURRENT x2 and rescale the carried weight,
	                       //     2 = E3: re-sample omega2 fresh at x2 every frame (structural negative control)
	int rcJMode;           // 76  test-only (RESTIR_PT_RC_JMODE): 0 = production, 1 = J:=1,
	                       //     2 = |cos| on both sides, 3 = J sign flipped (three negative controls)
	int allowCrossPixel;   // 80  GUARD (default 0): the temporal merge must never take a sample from a pixel
	                       //     other than the one the camera reprojects to.  Only the test-only
	                       //     REPROJ_OFFSET probe may enable it (RESTIR_PT_ALLOW_CROSS_PIXEL=1).
	int maxPathLength;     // 84  S0b: path length in SEGMENTS, camera -> x1 being segment 1.  The initial
	                       //     loop runs maxPathLength - 1 BSDF hops; 2 = old depth2, 3 = old depth3.
	                       //     Clamped to [2, 8].  The derived `depth3` (offset 64) stays the route-A
	                       //     enable flag (maxPathLength >= 3) so temporal/spatial read no new switch.
	int spatialRadius;     // 88  M2: pixel radius of the neighbour offset table (1..127)
	int spatialMis;        // 92  test-only: 0 = Eq 38 defensive pairwise, 1 = temporal c/(1+c) (control)
	int replayCheck;       // 96  test-only (RESTIR_PT_REPLAY_CHECK, default 0): replay the base path from
	                       //     its own x1 and compare vertex-by-vertex (S1b-1 self-check, no RNG change)
	int misForce;          //100  test-only MIS extremes: 0 = production, 1 = m_prev=0, 2 = m_prev=1 (candidate hit only)
};                         //104 B -- CHECK_STRUCT_ALIGNMENT is static_assert(sizeof % 8 == 0),
                           //        defined in src/common/Shader/nvvk/io_gltf.h:26
CHECK_STRUCT_ALIGNMENT(ReSTIR_PTPushConstant)

// The byte offsets above are the contract with Slang (scalar layout).  These compile time checks
// are the C++ half of the "write both sides in the same round" rule.
#ifdef __cplusplus
static_assert(sizeof(PTReservoir) == 128, "PTReservoir sizeof changed");
static_assert(offsetof(PTReservoir, radiance) == 0, "PTReservoir.radiance");
static_assert(offsetof(PTReservoir, weightSum) == 12, "PTReservoir.weightSum");
static_assert(offsetof(PTReservoir, pHat) == 16, "PTReservoir.pHat");
static_assert(offsetof(PTReservoir, pSource) == 20, "PTReservoir.pSource");
static_assert(offsetof(PTReservoir, M) == 24, "PTReservoir.M");
static_assert(offsetof(PTReservoir, pathFlags) == 28, "PTReservoir.pathFlags");
static_assert(offsetof(PTReservoir, initRandomSeed) == 32, "PTReservoir.initRandomSeed");
static_assert(offsetof(PTReservoir, rcSeed) == 36, "PTReservoir.rcSeed");
static_assert(offsetof(PTReservoir, rcInstanceID) == 40, "PTReservoir.rcInstanceID");
static_assert(offsetof(PTReservoir, rcPrimIndex) == 44, "PTReservoir.rcPrimIndex");
static_assert(offsetof(PTReservoir, rcBary) == 48, "PTReservoir.rcBary");
static_assert(offsetof(PTReservoir, rcWi) == 56, "PTReservoir.rcWi");
static_assert(offsetof(PTReservoir, rcRadiance) == 68, "PTReservoir.rcRadiance");
static_assert(offsetof(PTReservoir, rcCached) == 80, "PTReservoir.rcCached");
static_assert(offsetof(PTReservoir, omega) == 92, "PTReservoir.omega");
static_assert(offsetof(PTReservoir, rngState) == 104, "PTReservoir.rngState");
static_assert(offsetof(PTReservoir, matIdx) == 108, "PTReservoir.matIdx");
static_assert(offsetof(PTReservoir, hitPos) == 112, "PTReservoir.hitPos");
static_assert(offsetof(PTReservoir, hitCount) == 124, "PTReservoir.hitCount");
static_assert(sizeof(PTDebugPixel) == 184, "PTDebugPixel sizeof changed");
static_assert(offsetof(PTDebugPixel, violations) == 0, "PTDebugPixel.violations");
static_assert(offsetof(PTDebugPixel, maxDiffBits) == 4, "PTDebugPixel.maxDiffBits");
static_assert(offsetof(PTDebugPixel, mPrev) == 8, "PTDebugPixel.mPrev");
static_assert(offsetof(PTDebugPixel, pHatCurPrev) == 12, "PTDebugPixel.pHatCurPrev");
static_assert(offsetof(PTDebugPixel, pPrevMapped) == 16, "PTDebugPixel.pPrevMapped");
static_assert(offsetof(PTDebugPixel, merged) == 20, "PTDebugPixel.merged");
static_assert(offsetof(PTDebugPixel, acceptSave) == 24, "PTDebugPixel.acceptSave");
static_assert(offsetof(PTDebugPixel, attemptSave) == 28, "PTDebugPixel.attemptSave");
static_assert(offsetof(PTDebugPixel, reprojOkSave) == 32, "PTDebugPixel.reprojOkSave");
static_assert(offsetof(PTDebugPixel, receiverSave) == 36, "PTDebugPixel.receiverSave");
static_assert(offsetof(PTDebugPixel, crossAttemptSave) == 40, "PTDebugPixel.crossAttemptSave");
static_assert(offsetof(PTDebugPixel, crossHitSave) == 44, "PTDebugPixel.crossHitSave");
static_assert(offsetof(PTDebugPixel, receiverFrames) == 48, "PTDebugPixel.receiverFrames");
static_assert(offsetof(PTDebugPixel, reprojOkFrames) == 52, "PTDebugPixel.reprojOkFrames");
static_assert(offsetof(PTDebugPixel, reprojFailDegenerateFrames) == 56, "PTDebugPixel.reprojFailDegenerateFrames");
static_assert(offsetof(PTDebugPixel, reprojFailBoundsFrames) == 60, "PTDebugPixel.reprojFailBoundsFrames");
static_assert(offsetof(PTDebugPixel, reprojFailNoPrevReceiverFrames) == 64,
              "PTDebugPixel.reprojFailNoPrevReceiverFrames");
static_assert(offsetof(PTDebugPixel, attemptFrames) == 68, "PTDebugPixel.attemptFrames");
static_assert(offsetof(PTDebugPixel, hitFrames) == 72, "PTDebugPixel.hitFrames");
static_assert(offsetof(PTDebugPixel, candidateInvalidFrames) == 76, "PTDebugPixel.candidateInvalidFrames");
static_assert(offsetof(PTDebugPixel, failBacksideFrames) == 80, "PTDebugPixel.failBacksideFrames");
static_assert(offsetof(PTDebugPixel, failMissFrames) == 84, "PTDebugPixel.failMissFrames");
static_assert(offsetof(PTDebugPixel, failNonEmissiveFrames) == 88, "PTDebugPixel.failNonEmissiveFrames");
static_assert(offsetof(PTDebugPixel, selectedFrames) == 92, "PTDebugPixel.selectedFrames");
static_assert(offsetof(PTDebugPixel, hit2Save) == 96, "PTDebugPixel.hit2Save");
static_assert(offsetof(PTDebugPixel, suffixAttemptFrames) == 100, "PTDebugPixel.suffixAttemptFrames");
static_assert(offsetof(PTDebugPixel, suffixHitFrames) == 104, "PTDebugPixel.suffixHitFrames");
static_assert(offsetof(PTDebugPixel, hit2Frames) == 108, "PTDebugPixel.hit2Frames");
static_assert(offsetof(PTDebugPixel, jSaveBits) == 112, "PTDebugPixel.jSaveBits");
static_assert(offsetof(PTDebugPixel, jEvalFrames) == 116, "PTDebugPixel.jEvalFrames");
static_assert(offsetof(PTDebugPixel, jRejectFrames) == 120, "PTDebugPixel.jRejectFrames");
static_assert(offsetof(PTDebugPixel, fallbackFrames) == 124, "PTDebugPixel.fallbackFrames");
static_assert(offsetof(PTDebugPixel, crossGuardFrames) == 128, "PTDebugPixel.crossGuardFrames");
static_assert(offsetof(PTDebugPixel, rSave) == 132, "PTDebugPixel.rSave");
static_assert(offsetof(PTDebugPixel, rejDmin) == 136, "PTDebugPixel.rejDmin");
static_assert(offsetof(PTDebugPixel, rejCos) == 140, "PTDebugPixel.rejCos");
static_assert(offsetof(PTDebugPixel, rejJ) == 144, "PTDebugPixel.rejJ");
static_assert(offsetof(PTDebugPixel, rejVis) == 148, "PTDebugPixel.rejVis");
static_assert(offsetof(PTDebugPixel, rejAlpha) == 152, "PTDebugPixel.rejAlpha");
static_assert(offsetof(PTDebugPixel, rejNoSuffix) == 156, "PTDebugPixel.rejNoSuffix");
static_assert(offsetof(PTDebugPixel, rngOverflow) == 160, "PTDebugPixel.rngOverflow");
static_assert(offsetof(PTDebugPixel, quotaOverflow) == 164, "PTDebugPixel.quotaOverflow");
static_assert(offsetof(PTDebugPixel, replayMaxErrBits) == 168, "PTDebugPixel.replayMaxErrBits");
static_assert(offsetof(PTDebugPixel, replayMismatch) == 172, "PTDebugPixel.replayMismatch");
static_assert(offsetof(PTDebugPixel, replayR1Mismatch) == 176, "PTDebugPixel.replayR1Mismatch");
static_assert(offsetof(PTDebugPixel, failReplay) == 180, "PTDebugPixel.failReplay");

static_assert(sizeof(ReSTIR_PTPushConstant) == 104, "ReSTIR_PTPushConstant sizeof changed");
static_assert(offsetof(ReSTIR_PTPushConstant, screenWidth) == 0, "ReSTIR_PTPushConstant.screenWidth");
static_assert(offsetof(ReSTIR_PTPushConstant, screenHeight) == 4, "ReSTIR_PTPushConstant.screenHeight");
static_assert(offsetof(ReSTIR_PTPushConstant, frameIndex) == 8, "ReSTIR_PTPushConstant.frameIndex");
static_assert(offsetof(ReSTIR_PTPushConstant, maxFrameCount) == 12, "ReSTIR_PTPushConstant.maxFrameCount");
static_assert(offsetof(ReSTIR_PTPushConstant, spp) == 16, "ReSTIR_PTPushConstant.spp");
static_assert(offsetof(ReSTIR_PTPushConstant, temporalReuse) == 20, "ReSTIR_PTPushConstant.temporalReuse");
static_assert(offsetof(ReSTIR_PTPushConstant, spatialNeighbors) == 24, "ReSTIR_PTPushConstant.spatialNeighbors");
static_assert(offsetof(ReSTIR_PTPushConstant, seedBase) == 28, "ReSTIR_PTPushConstant.seedBase");
static_assert(offsetof(ReSTIR_PTPushConstant, mode) == 32, "ReSTIR_PTPushConstant.mode");
static_assert(offsetof(ReSTIR_PTPushConstant, mCap) == 36, "ReSTIR_PTPushConstant.mCap");
static_assert(offsetof(ReSTIR_PTPushConstant, sceneInfoAddress) == 40, "ReSTIR_PTPushConstant.sceneInfoAddress");
static_assert(offsetof(ReSTIR_PTPushConstant, reprojOffset) == 48, "ReSTIR_PTPushConstant.reprojOffset");
static_assert(offsetof(ReSTIR_PTPushConstant, forceInvalid) == 52, "ReSTIR_PTPushConstant.forceInvalid");
static_assert(offsetof(ReSTIR_PTPushConstant, forceEmptySrc) == 56, "ReSTIR_PTPushConstant.forceEmptySrc");
static_assert(offsetof(ReSTIR_PTPushConstant, visibility) == 60, "ReSTIR_PTPushConstant.visibility");
static_assert(offsetof(ReSTIR_PTPushConstant, depth3) == 64, "ReSTIR_PTPushConstant.depth3");
static_assert(offsetof(ReSTIR_PTPushConstant, rcLeScale) == 68, "ReSTIR_PTPushConstant.rcLeScale");
static_assert(offsetof(ReSTIR_PTPushConstant, rcMode) == 72, "ReSTIR_PTPushConstant.rcMode");
static_assert(offsetof(ReSTIR_PTPushConstant, rcJMode) == 76, "ReSTIR_PTPushConstant.rcJMode");
static_assert(offsetof(ReSTIR_PTPushConstant, allowCrossPixel) == 80, "ReSTIR_PTPushConstant.allowCrossPixel");
static_assert(offsetof(ReSTIR_PTPushConstant, maxPathLength) == 84, "ReSTIR_PTPushConstant.maxPathLength");
static_assert(offsetof(ReSTIR_PTPushConstant, spatialRadius) == 88, "ReSTIR_PTPushConstant.spatialRadius");
static_assert(offsetof(ReSTIR_PTPushConstant, spatialMis) == 92, "ReSTIR_PTPushConstant.spatialMis");
static_assert(offsetof(ReSTIR_PTPushConstant, replayCheck) == 96, "ReSTIR_PTPushConstant.replayCheck");
static_assert(offsetof(ReSTIR_PTPushConstant, misForce) == 100, "ReSTIR_PTPushConstant.misForce");
// Vulkan guarantees at least 128 B of push constant; this renderer must stay below 256 B.
static_assert(sizeof(ReSTIR_PTPushConstant) <= 256, "push constant exceeds 256 B");
#endif

NAMESPACE_SHADERIO_END()
#endif
