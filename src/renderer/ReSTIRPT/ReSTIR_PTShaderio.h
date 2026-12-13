#pragma once

#include <common/Shader/shaderStructType.h>

#ifdef __cplusplus
#include <cstddef>  // offsetof, only needed by the C++ half of this shared header
#endif

#ifndef FZBRENDERER_RESTIR_PT_SHADER_IO_H
#define FZBRENDERER_RESTIR_PT_SHADER_IO_H
NAMESPACE_SHADERIO_BEGIN()

// =============================================================================================
// VISIBILITY REUSE (switch RESTIR_PT_VISIBILITY_REUSE / visReuse) -- two-valued visMode:
//   0 = off (default): no visibility ray is skipped, behavior is byte-for-byte the pre-switch
//       renderer (PNG SHA, dump, RNG stream);
//   1 = A arm: the TEMPORAL pass may SKIP the static connection visibility ray when the cached
//       PTReservoir.vis bit is 1 (reuses the same gate: sceneDynamic == 0 + pixel velocity ~0 +
//       same world point + representable geometry key).
// ANY visibility reuse introduces BIAS (Course Notes S8 p.47).  The switch is a
// PERFORMANCE/comparison option only -- never a correctness one.  See PTReservoir.vis and
// ReSTIR_PTPushConstant.visReuse for the exact write / read / refresh contract.  The former B arm
// (visMode 2) was removed from the renderer.
// =============================================================================================

// Compute tile size shared by all four ReSTIR_PT passes.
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
// test it directly); tech = which technique terminated the selected candidate (M3 semantics:
// 0 = BSDF hit the emitter, 1 = NEE light connection); pathLen = path length in vertices after the
// camera (1 camera-direct, 2 direct, 3 indirect, ... -- D = hop + 1 in initialMain); rcId = k, the
// index of the reconnection vertex (x_k, 0-based on the base path, k >= 2), D for the
// light-endpoint class (k = D, the light vertex itself) or ReSTIR_PT_RcIdNone when there is none.
// Three shift classes, dispatched on rcId by temporalMain / evalPathTargetStatic:
//   * rcId != 0xFF && rcId != D : BSDF-VERTEX reconnection (k = 2 today).  J = Eq 52.
//   * rcId == D                 : LIGHT-ENDPOINT reconnection (D = 2 always, D >= 3 when no BSDF
//                                 vertex is connectable).  x_k is in rcCached, n_k in rcNormal,
//                                 Le in rcRadiance.  J = Eq 52 with the light normal.
//   * rcId == 0xFF              : DIRECTION-IDENTITY fallback (J = 1).
// P0: every selected candidate of length D >= 3 with a connectable x2 writes rcId = 2 (k = 2 is the
// minimum k >= 2 on a single BSDF chain, so "no smaller connectable k'" is vacuous, GRIS §7.5);
// D = 2 writes rcId = D when its light point is representable (light[0]), else 0xFF.
// M3 wrote pathLen for every selected candidate and set hasSecond only for the D = 3 shape
// "camera -> x1 -> x2(non-emissive) -> x3(light)"; P0 sets hasSecond only for the BSDF-vertex class
// (rcId != 0xFF && rcId != D), because the light-endpoint class has no second BSDF vertex.  For D = 3
// rcId == 2 and hasSecond mean the same shape.  New code must test rcId, never hasSecond.
#define ReSTIR_PT_RcTechShift 4u
#define ReSTIR_PT_RcIdShift 12u
#define ReSTIR_PT_RcIdNone 0xFFu
// route B (DEPTH3_CONTRACT §7.4): J magnitude rejection window.  J outside [Jmin, Jmax] => the
// candidate is INVALID (w_prev = 0), never clamped/scaled: clamping would bias, dropping does not.
// M2: neighbour offset table size.  Must equal ReSTIR_GI2_NeighborOffsetCount (8192) so the ported
// createNeighborOffsets() is a drop-in; checked at startup.
#define ReSTIR_PT_NeighborOffsetCount 8192
// ---------------------------------------------------------------------------------------------
// M3 (GRIS path tree): FIXED per-hop RNG quotas of initialMain.  Every hop of the path tree
// consumes exactly the same number of rand() draws, no matter the material, the hit result or the
// light visibility -- this is the precondition of the future PSS replay (J = 1) and of the
// temporal pass's RNG contract.  The draw table (one hop = one BSDF vertex):
//   BSDF continuation : 1 lobe (sampleLobe_PT) + ReSTIR_PT_SampleQuota (3) (sampleBSDF_PT) = 4
//   NEE               : 1 reserved lobe/light selector + 2 light[0] area coordinates          = 3
//   ------------------------------------------------------------------------------------------
//   total per hop                                                                             = 7
// The tree RIS selection at the end of initialMain consumes exactly one further draw.
// NeeQuota 3 = documentation of the NEE block; HopQuota = the two blocks together.
#define ReSTIR_PT_NeeQuota 3u
#define ReSTIR_PT_HopQuota 7u
// Fixed-size tree candidate array: at most one NEE candidate and one BSDF-hit candidate per hop.
#define ReSTIR_PT_MaxCandidates (2 * (ReSTIR_PT_MaxPathLength - 1))
// pathFlags bits 4-7 ("tech", M3 semantics): which technique terminated the selected candidate.
#define ReSTIR_PT_TechBsdf 0u
#define ReSTIR_PT_TechNee 1u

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
// M1-B adds the ping-pong pair (cur / prev).  Binding 3 was the debug channel (PTDebugPixel); the
// debug buffer was removed, so 3 is intentionally unused and 4/5 keep their values.
enum ReSTIR_PTSet1BindingPoints {
	eTlas_ReSTIR_PT          = 0,  // RaytracingAccelerationStructure (pathTracingCommon)
	eReservoir_ReSTIR_PT     = 1,  // RWStructuredBuffer<PTReservoir>, current frame (canonical -> final)
	eReservoirPrev_ReSTIR_PT = 2,  // RWStructuredBuffer<PTReservoir>, previous frame's final reservoir
	eNeighborOffsets         = 4,  // StructuredBuffer<uint>, M2 neighbour offsets (int8 pairs)
	// Step 1: the raster velocity G-buffer written by createGBuffers.slang (vertexMain/fragmentMain)
	// and read ONLY by ReSTIR_PT_temporal.slang (reprojection).  It is a storage image so the same
	// binding can be read by the compute pass; the raster pass writes the same image as a colour
	// attachment, alternating GENERAL <-> COLOR_ATTACHMENT_OPTIMAL in createGBuffersPass().
	eVelocityImage           = 5,
	// First vertex (x1) geometry, ping-pong pair like the reservoirs: initial writes binding 6,
	// temporal reads binding 7 (the previous frame's current).  Set 0 = {6 = A, 7 = B},
	// set 1 = {6 = B, 7 = A}.
	eFirstVertex_ReSTIR_PT     = 6,  // RWStructuredBuffer<PTFirstVertex>, current frame
	eFirstVertexPrev_ReSTIR_PT = 7,  // RWStructuredBuffer<PTFirstVertex>, previous frame
};

// ---------------------------------------------------------------------------------------------
// S1a reservoir: the 112 B paper table of VARIABLE_PATH_LENGTH_CONTRACT §2 plus a 16 B dump-only tail
// (matIdx + hitPos), then the P0 hybrid-shift tail (40 B): 168 B total.  The reconnection vertex is
// stored as (instance, primitive, bary) + its geometric normal/material, and its derived pos is
// reconstructed (reconstructVertex in ReSTIR_PT_common.slang); the suffix is replayed from suffixSeed
// (P0.5 evalPathTarget), and rcWi/rcRadiance keep the old "last segment" copy for the D = 3 readers.
// rcCached is NO LONGER a placeholder: for the light-endpoint class (rcId == D) it holds x_k, the
// light vertex, as a WORLD POSITION (an NEE area sample has no triangle index to rebuild it from).
// Written by initialMain for every selected candidate (even when unread) and read only by
// evalPathTargetLightEndpoint / eq52StaticJLightEndpoint.
// Scalar layout (GLSLForceScalarLayout = 1): float3 is 12 B / 4 B aligned, never 16 B.
//
// Dump column order: SINGLE SOURCE is build/logs/restir_pt/compare_energy.py (docstring + parser,
// 49 columns since the candidate-oracle append (37-48), 37 since the J-forensics append, 33 since
// Step 1, 29 at Step 0; every column family is
// append-only: 0-15 are the M0 columns,
// 16-17 the M1-B m_prev / accept pair, 18-20 the depth3 hit2 / route-B J / |omega| diagnostics,
// 21-22 the D1 canonical MIS share m_c and the reverse-shifted target p_hat_prev(T^-1(y_c)), 23-28
// the per-frame spatial decomposition (wC / Sum w_j / the selected slot's J / w / candPj / candW),
// 29-32 the Step 1 spatial pull diagnostics (mCanonical / pullNonZero / accepted / pullSum), and
// 33-36 the static-hybrid J forensics (rcMatIdx / Jcode / Jeq52 / Jpss).
// Do not repeat the full column list here; this comment only names the reservoir fields that feed it
// (radiance -> cols 6-8, pHat -> 10, weightSum -> 9, hitCount -> 11, hitPos -> 2-4, matIdx -> 5,
// pSource -> 15; omega has no column of its own -- it is the sample the p_source column belongs to).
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
	uint   rcSeed;          //  36  RNG state at the reconnection vertex (= suffixSeed; kept so the D = 3
	                        //      readers of the old schema stay bit-compatible)
	uint   rcInstanceID;    //  40  x2 TLAS instance (reconnection vertex)
	uint   rcPrimIndex;     //  44  x2 triangle index
	float2 rcBary;          //  48  x2 barycentrics (CommittedTriangleBarycentrics convention)
	float3 rcWi;            //  56  direction x_k -> x_{k+1} at the reconnection vertex (P0; for D = 3
	                        //      this is x2 -> light, for D >= 4 it is x2 -> x3; never x_{k-1} -> x_k).
	                        //      LIGHT-ENDPOINT class (rcId == D): x_{k-1} -> x_k instead (rcWi is
	                        //      not read by that class, only stored for forensics/reconstruction).
	float3 rcRadiance;      //  68  Le(x3), the D = 3 suffix radiance (kept for temporal/spatial; 0 for
	                        //      D >= 4, whose suffix is replayed from suffixSeed instead).
	                        //      LIGHT-ENDPOINT class (rcId == D): Le(x_k), the light vertex radiance.
	float3 rcCached;        //  80  LIGHT-ENDPOINT vertex x_k as a WORLD POSITION (only meaningful when
	                        //      rcId == D; written by initialMain for every selected candidate even
	                        //      when rcId != D so the class can degrade to it).  Read only by
	                        //      evalPathTargetLightEndpoint / eq52StaticJLightEndpoint, and only when
	                        //      rcId == D && rcId == pathLen.
	float3 omega;           //  92  the receiver's reusable direction omega (p_source is its pdf)
	uint   rngState;        // 104  seed that reproduces the canonical sample (post-hop-1 state)
	// --- dump-only diagnostics, outside the 112 B paper table (the user's 128 B extension) ---
	int    matIdx;          // 108  x1 material (replaces the table's pad slot; compare_energy mask)
	float3 hitPos;          // 112  x1 world position; compare_energy.py rebuilds the closed form from it
	uint   hitCount;        // 124  emissive hits of this pixel (dump col 11, never imaged)
	// --- P0 hybrid shift tail (append-only; GRIS §7.4 / CN §6.6).  Every field here is "the base
	// side of the shift": what the base path precomputes once so that a later pass can replay the
	// prefix and the suffix instead of storing the whole path (constant storage per sample). ---
	float3 rcNormal;        // 128  geometric normal of the reconnection vertex x_k (traceSurfacePT's
	                        //      facing convention: already flipped toward the base's incoming dir).
	                        //      LIGHT-ENDPOINT class: the light's OUTWARD normal (light.direction,
	                        //      which points from the emitting quad into the scene).  Do not negate.
	int    rcMatIdx;        // 140  material index of x_k (-1 = no reconnection vertex stored / no
	                        //      material available: shaderio::Light carries no material index, so
	                        //      the light-endpoint class always writes -1)
	uint   rcLobeKm1;       // 144  lobe index sampled at x_{k-1} (0 = the only lobe, see sampleLobe_PT)
	uint   rcLobeK;         // 148  lobe index sampled at x_k (0xFF = none, light-endpoint class)
	float  rcJ;             // 152  base-side Eq 6.15 term, SIGNED:
	                        //        rcJ = cos(theta^x_k) / |x_k - x_{k-1}|^2
	                        //      with theta^x_k measured at x_k's normal against the base's incoming
	                        //      direction (cos = dot(n_k, -(x_k - x_{k-1}))/|...|).  The shift adds the
	                        //      offset side, so that
	                        //        J(Eq 6.15) = cos(theta^y_k) / (|x_k - y_{k-1}|^2 * rcJ).
	                        //      0 = not computed (no reconnection vertex).
	uint   suffixSeed;      // 156  RNG state at x_k: the suffix replay (hops k..D-1) starts here
	uint   vis;             // 160  Visibility of the sample's STORED connection segment (the segment the
	                        //      static hybrid shift re-tests with visibleSegmentPT): 1 = that segment
	                        //      was traced / verified unoccluded when the sample was stored; 0 =
	                        //      unknown or occluded (also the value for D = 1 / camera-direct hits,
	                        //      which have no connection segment).
	                        //      RESTIR_PT_VISIBILITY_REUSE (pushConst.visReuse, default 0) may SKIP
	                        //      the static connection visibility ray when this bit is 1 and the sample
	                        //      is unshifted (same pixel, static geometry).  It is a CACHE only: it
	                        //      never enters a weight, and ANY visibility reuse INTRODUCES BIAS
	                        //      (Course Notes S8 p.47) -- it is a performance option, never a
	                        //      correctness one.
	float  rcLightPdf;      // 164  solid-angle light[0] pdf of the COPIED segment x_k -> x_{k+1} when that
	                        //      segment ends on light[0] (D == k+1); 0 otherwise.  It is copied, not
	                        //      recomputed, for the same reason L_k is: the segment does not move, so
	                        //      its density does not move either -- and recovering the light point
	                        //      from the direction alone is ill-conditioned (t = d / dot(wi, n_light)
	                        //      loses ~1e-4 relative at grazing light planes, which the technical MIS
	                        //      weight then inherits; measured: 44 / 618850 self-check violations
	                        //      before this field existed).  Also keeps sizeof % 8 == 0 (164 -> 168).
};                          // 168 B
CHECK_STRUCT_ALIGNMENT(PTReservoir)

// First vertex x1 of the current/previous frame.  Stored per pixel so temporal can rebuild the
// receiver payload without tracing the source pixel's primary ray (needed for the full PSS J).
struct PTFirstVertex {
	float3 hitPos;     //   0
	float3 hitNormal;  //  12  shading/geometric normal at x1
	float3 tangent;    //  24  TBN column 0
	float3 bitangent;  //  36  TBN column 1
	float3 outgoing;   //  48  -primary ray direction
	int    matIdx;     //  60  -1 = miss / invalid
	uint   instanceID; //  64  0xFFFFFFFF = unknown (primary trace has no instance output)
	uint   primIndex;  //  68  0xFFFFFFFF = unknown
	float2 bary;       //  72
};                     //  80 B
CHECK_STRUCT_ALIGNMENT(PTFirstVertex)
#ifdef __cplusplus
static_assert(offsetof(PTFirstVertex, hitPos) == 0, "PTFirstVertex.hitPos");
static_assert(offsetof(PTFirstVertex, hitNormal) == 12, "PTFirstVertex.hitNormal");
static_assert(offsetof(PTFirstVertex, tangent) == 24, "PTFirstVertex.tangent");
static_assert(offsetof(PTFirstVertex, bitangent) == 36, "PTFirstVertex.bitangent");
static_assert(offsetof(PTFirstVertex, outgoing) == 48, "PTFirstVertex.outgoing");
static_assert(offsetof(PTFirstVertex, matIdx) == 60, "PTFirstVertex.matIdx");
static_assert(offsetof(PTFirstVertex, instanceID) == 64, "PTFirstVertex.instanceID");
static_assert(offsetof(PTFirstVertex, primIndex) == 68, "PTFirstVertex.primIndex");
static_assert(offsetof(PTFirstVertex, bary) == 72, "PTFirstVertex.bary");
static_assert(sizeof(PTFirstVertex) == 80, "PTFirstVertex sizeof changed");
#endif

// Push constant of the four ReSTIR_PT compute passes.  The base class has its own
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
	int mcReverse;         //104  D1 (RESTIR_PT_MC_REVERSE, default 0): 0 = m_c = 1 - m_prev (the old,
	                       //     byte-identical path), 1 = m_c = p_c / (p_c + c * pPc) with the
	                       //     reverse-shifted target pPc = p_hat_prev(T^-1(y_c))
	int emptySkip;         //108  M1.5 (RESTIR_PT_EMPTY_SKIP, default 0): 1 = a previous reservoir with
	                       //     no sample (weightSum <= 0 || pHat <= 0) does NOT enter the merge at
	                       //     all -- the frame is the canonical sample alone (M = 1, no carry, no
	                       //     M += M_prev).  Reuses the old pad0 slot so sizeof stays 112 B.
	int targetSelfcheck;   //112  P0.5 test-only (RESTIR_PT_TARGET_SELFCHECK, default 0).  RETAINED as a
	                       //     switch only: the debug-buffer self-check it armed (replay the selected
	                       //     sample and compare pHat) was removed with the debug channel, so the
	                       //     field is parsed, logged and pushed but no shader reads it.
	int padTarget;         //116  explicit padding: CHECK_STRUCT_ALIGNMENT requires sizeof % 8 == 0
	                       //     (112 + 4 would be 116).  Declared on both sides; never read.
	// --- M5 hybrid shift (GRIS §7.4 / CN §6.6): two run-level switches, appended so every existing
	// offset above is unchanged.  hybrid=0 must keep the legacy direction-identity (temporal) and
	// reconnection (spatial) paths bit-for-bit, which is why the whole legacy code is still there and
	// only a new branch is selected by these two fields. ---
	int hybridShift;       //120  RESTIR_PT_HYBRID, default 0: 0 = legacy path, 1 = hybrid shift
	                       //     (prefix replay + single reconnection + copied/replayed suffix).
	int hybridDynamic;     //124  RESTIR_PT_HYBRID_DYNAMIC, default 0: 1 = the TEMPORAL pass replays the
	                       //     suffix (allowSuffixReplay = true) because it can move between frames.
	                       //     Never read by spatial: a same-frame neighbour's suffix is static.
	                       // The J selector is no longer a switch: the STATIC branch uses Eq 52 when a
	                       // reconnection vertex exists and J = 1 for the direction-identity class
	                       // (rcId == 0xFF); the dynamic arm keeps rcJ + the [JMin, JMax] window.
	// --- Visibility reuse.  A BIASED option (A), NOT a correctness one.  FIELD NAME AND
	// OFFSET ARE KEPT (`visReuse`); the VALUE is the visMode 0/1 (see the header block above). ---
	int visReuse;          //128  RESTIR_PT_VISIBILITY_REUSE, default 0 = off.
	                       //     1 = A: the TEMPORAL pass may SKIP the static connection-segment
	                       //     visibleSegmentPT() ray when PTReservoir.vis == 1 AND the scene has NO
	                       //     animation (sceneDynamic == 0), the pixel's velocity is ~0, the receiver
	                       //     is the same world point and the geometry key is representable.  It is
	                       //     NEVER gated by hybridDynamic (that only selects suffix replay).  spatial
	                       //     NEVER skips.
	                       //     0 MUST keep the existing behavior byte-for-byte.
	int padVisReuse;       //132  explicit padding: CHECK_STRUCT_ALIGNMENT needs sizeof % 8 == 0.
	// --- Visibility reuse dynamic gate (this round).  hybridDynamic is NOT a static-scene flag: a
	// dynamic scene can run with hybridDynamic == 0.  sceneDynamic is the real "no animation anywhere"
	// signal, computed on the host every frame from the instance sets (see ReSTIR_PT.cpp).
	int sceneDynamic;      //136  1 = at least one instance moved between this frame and the last
	                       //     (transform_lastTime != transform) or the host could not prove the
	                       //     scene static => visibility reuse must NEVER skip a ray.  0 = static.
	int padSceneDynamic;   //140  explicit padding: CHECK_STRUCT_ALIGNMENT needs sizeof % 8 == 0.
	// --- T1 test-only technical-MIS switch (RESTIR_PT_SPATIAL_TECH_MIS, default 0) ---------------
	// 0 = legacy: the spatial reconnection target (candPhat) and the m_c pull target (phatPre) are
	//     the BARE target, exactly as before (byte-for-byte; the extra factor is exactly 1.0f).
	// 1 = also multiply BOTH by the last segment's technical MIS factor m_t, the same factor
	//     initialMain already baked into nb.pHat / candPj (so the candidate target is no longer
	//     overestimated by ~1/m_t).  Verification-only: it does NOT change the meaning of
	//     spatialMis (arms 1/5/6/7 keep their own negative-control semantics) and does not touch
	//     Eq 38 / J / m_j / m_c formulas.  Lives on the legacy reconnection branch only: the
	//     hybrid arm's evalPathTarget() already carries m_t.
	int spatialTechMis;    //144  RESTIR_PT_SPATIAL_TECH_MIS: 0 = bare target (default), 1 = target * m_t.
	int padSpatialTechMis; //148  explicit padding: CHECK_STRUCT_ALIGNMENT needs sizeof % 8 == 0.
};                         //152 B -- CHECK_STRUCT_ALIGNMENT is static_assert(sizeof % 8 == 0),
                           //        defined in src/common/Shader/nvvk/io_gltf.h:26
CHECK_STRUCT_ALIGNMENT(ReSTIR_PTPushConstant)

// Step 1: push constant of the raster velocity pass (createGBuffers.slang vertexMain/fragmentMain).
// Same 144 B shape as CreateGBufferPushConstant_ReSTIR_GI2 (float4x4 is 16 B aligned, NOT the scalar
// 12 B of float3): vpMatrix_lastFrame @0, tansfromMatrix_lastFrame @64, instanceIndex @128,
// padding0 @132, sceneInfoAddress @136.  The vertex shader reads the mesh through the SceneInfo
// device address, exactly like the GI2 pass, so the raster pipeline needs no descriptor at all.
struct CreateGBufferPushConstant_ReSTIR_PT {
	float4x4 vpMatrix_lastFrame;        //   0  prev-frame proj * view (world -> prev clip)
	float4x4 tansfromMatrix_lastFrame;  //  64  prev-frame local-to-world of this instance
	int      instanceIndex;             // 128
	int      padding0;                  // 132  explicit: matches GI2, scalar layout keeps the pointer @136
	SceneInfo* sceneInfoAddress;        // 136
};
CHECK_STRUCT_ALIGNMENT(CreateGBufferPushConstant_ReSTIR_PT)

// The byte offsets above are the contract with Slang (scalar layout).  These compile time checks
// are the C++ half of the "write both sides in the same round" rule.
#ifdef __cplusplus
static_assert(sizeof(PTReservoir) == 168, "PTReservoir sizeof changed");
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
static_assert(offsetof(PTReservoir, rcNormal) == 128, "PTReservoir.rcNormal");
static_assert(offsetof(PTReservoir, rcMatIdx) == 140, "PTReservoir.rcMatIdx");
static_assert(offsetof(PTReservoir, rcLobeKm1) == 144, "PTReservoir.rcLobeKm1");
static_assert(offsetof(PTReservoir, rcLobeK) == 148, "PTReservoir.rcLobeK");
static_assert(offsetof(PTReservoir, rcJ) == 152, "PTReservoir.rcJ");
static_assert(offsetof(PTReservoir, suffixSeed) == 156, "PTReservoir.suffixSeed");
static_assert(offsetof(PTReservoir, vis) == 160, "PTReservoir.vis");
static_assert(offsetof(PTReservoir, rcLightPdf) == 164, "PTReservoir.rcLightPdf");

static_assert(sizeof(ReSTIR_PTPushConstant) == 152, "ReSTIR_PTPushConstant sizeof changed");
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
static_assert(offsetof(ReSTIR_PTPushConstant, mcReverse) == 104, "ReSTIR_PTPushConstant.mcReverse");
static_assert(offsetof(ReSTIR_PTPushConstant, emptySkip) == 108, "ReSTIR_PTPushConstant.emptySkip");
static_assert(offsetof(ReSTIR_PTPushConstant, targetSelfcheck) == 112, "ReSTIR_PTPushConstant.targetSelfcheck");
static_assert(offsetof(ReSTIR_PTPushConstant, padTarget) == 116, "ReSTIR_PTPushConstant.padTarget");
static_assert(offsetof(ReSTIR_PTPushConstant, hybridShift) == 120, "ReSTIR_PTPushConstant.hybridShift");
static_assert(offsetof(ReSTIR_PTPushConstant, hybridDynamic) == 124, "ReSTIR_PTPushConstant.hybridDynamic");
static_assert(offsetof(ReSTIR_PTPushConstant, visReuse) == 128, "ReSTIR_PTPushConstant.visReuse");
static_assert(offsetof(ReSTIR_PTPushConstant, padVisReuse) == 132, "ReSTIR_PTPushConstant.padVisReuse");
static_assert(offsetof(ReSTIR_PTPushConstant, sceneDynamic) == 136, "ReSTIR_PTPushConstant.sceneDynamic");
static_assert(offsetof(ReSTIR_PTPushConstant, padSceneDynamic) == 140, "ReSTIR_PTPushConstant.padSceneDynamic");
static_assert(offsetof(ReSTIR_PTPushConstant, spatialTechMis) == 144, "ReSTIR_PTPushConstant.spatialTechMis");
static_assert(offsetof(ReSTIR_PTPushConstant, padSpatialTechMis) == 148,
              "ReSTIR_PTPushConstant.padSpatialTechMis");
// Vulkan guarantees at least 128 B of push constant; this renderer must stay below 256 B.
static_assert(sizeof(ReSTIR_PTPushConstant) <= 256, "push constant exceeds 256 B");

// Step 1 raster velocity push constant (same layout contract as the GI2 struct).
static_assert(sizeof(CreateGBufferPushConstant_ReSTIR_PT) == 144, "GBuffer push constant sizeof changed");
static_assert(offsetof(CreateGBufferPushConstant_ReSTIR_PT, vpMatrix_lastFrame) == 0, "GBuffer pc.vpMatrix_lastFrame");
static_assert(offsetof(CreateGBufferPushConstant_ReSTIR_PT, tansfromMatrix_lastFrame) == 64,
              "GBuffer pc.tansfromMatrix_lastFrame");
static_assert(offsetof(CreateGBufferPushConstant_ReSTIR_PT, instanceIndex) == 128, "GBuffer pc.instanceIndex");
static_assert(offsetof(CreateGBufferPushConstant_ReSTIR_PT, padding0) == 132, "GBuffer pc.padding0");
static_assert(offsetof(CreateGBufferPushConstant_ReSTIR_PT, sceneInfoAddress) == 136, "GBuffer pc.sceneInfoAddress");
#endif

NAMESPACE_SHADERIO_END()
#endif
