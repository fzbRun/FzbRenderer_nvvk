#pragma once

#ifndef FZB_RESTIR_GI2_H
#define FZB_RESTIR_GI2_H

#include "renderer/PathTracingRenderer/hard/PathTracingRenderer.h"
#include "common/Buffer/Buffer.h"
#include "./ReSTIR_GI2Shaderio.h"
#include <chrono>
#include <string>
#include <vector>

namespace FzbRenderer {
enum class GBuffers_ReSTIR_GI2 {
	eVelocity = 0,
	eImgRendered,
	eImgTonemapped,
};

// CPU side description of one analytic area light.  Phase B removed it: the NEE light list is the
// scene XML `<light>` array (SceneInfo.lights[0..numLights)), so there is no per renderer light
// buffer, no world space reload of the quads and no dynamic light refresh any more -- Scene::preRender()
// already refreshes SceneInfo.lights[] (Scene.cpp:453-456) every frame.

// M2: one canonical GI sample per pixel and frame plus *temporal* reuse of the previous frame's
// reservoir (velocity reprojection + G-buffer neighbour validity + generalized Talbot MIS with a
// confidence, SPEC 4.1/4.2).
// M3: plus *spatial* reuse of k = <spatialNeighbors> reservoirs of this frame (offsets from a
// precomputed R2 disk table, defensive pairwise MIS with the candidate count C = 1 + k, SPEC
// 4.1/4.2, and the optional x_v -> x_2 shadow ray of SPEC V19/A4).
// The estimator is f(z) * W with W = weightSum / p_hat(z) (SPEC 3.3), which for a single canonical
// candidate and no history degenerates to exactly f(z) / p_omega (SPEC 3.4).
class ReSTIR_GI2 : public PathTracingRenderer {
public:
	ReSTIR_GI2() = default;
	~ReSTIR_GI2() = default;

	ReSTIR_GI2(pugi::xml_node& rendererNode);

	void init() override;
	void clean() override;
	void uiRender() override;
	void resize(VkCommandBuffer cmd, const VkExtent2D& size) override;
	void preRender() override;
	void render(VkCommandBuffer* cmd) override;

private:
	void createSourceData();
	// M3: builds the int8 neighbour offset table (R2 sequence, disk clipped, scaled by spatialRadius)
	// once at init and uploads it.  Needs a restart when <spatialRadius> changes.
	void createNeighborOffsets();
	void createDescriptorSetLayout() override;
	void createDescriptorSet();
	void createPipelineLayout();
	void compileAndCreateShaders() override;
	void updateDataPerFrame(VkCommandBuffer cmd) override;

	// M4 hard gate (SPEC appendix G.5 / A1): start-up CPU check of the shift Jacobian invariants
	// (coincident receivers -> 1, the A1 configuration -> 1/4).  Logs, never aborts.
	void runJacobianSelfCheck();

	void createGBuffers(VkCommandBuffer cmd);
	void initialPass(VkCommandBuffer cmd);
	// Phase A: temporal reuse is a pass of its own now (ReSTIR_GI2_temporal.slang / temporalMain).
	// It sits between initialPass and spatialPass and rewrites W[this pixel] in place.
	void temporalPass(VkCommandBuffer cmd);
	void spatialPass(VkCommandBuffer cmd);
	void shadePass(VkCommandBuffer cmd);

	// M5a zero copy ping pong.  The two PixelData buffers live in one descriptor array (binding
	// ePixelData) and are addressed by the push constant indices; these two roles are the *only*
	// place the mapping index -> buffer is defined, and every pass gets its indices from here.
	static constexpr int kPixelDataHistory   = 0;  // H: previous frame's final result / this frame's spatial output
	static constexpr int kPixelDataWorkspace = 1;  // W: this frame's temporal (initialMain) result
	FzbRenderer::Buffer&       pixelDataBufferAt(int index) { return pixelDataBuffers[size_t(index == 0 ? 0 : 1)]; }
	const FzbRenderer::Buffer& pixelDataBufferAt(int index) const { return pixelDataBuffers[size_t(index == 0 ? 0 : 1)]; }
	// Assigns pushConstant.inputBufferIndex / outputBufferIndex immediately before a dispatch, so a
	// shader entry point never derives the index itself.
	void setPassBuffers(int inputIndex, int outputIndex);
	// Logs the per buffer / total allocation of the ping pong pair plus the VMA heap usage (M5a: the
	// number that says the removed third buffer really is gone).
	void logPixelDataMemory(VkExtent2D size);

	void createDebugBuffer(VkExtent2D size);
	// `tag` is "" for the historical single value names (restir_gi2_debug.txt / restir_gi2_snapshot.png)
	// and "_f<N>" when <saveFrame> is a list, so one run can write one file per requested frame.
	void writeDebugDump(int dataFrame, const std::string& tag);
	void writeSnapshot(int frameNumber, const std::string& tag);
	// M4: distribution of the temporal Jacobian (J_t) over the debug grid of the saved frame.  Reads the
	// same grid as writeDebugDump but writes no file, so it also runs when the debug dump is off.
	void logJacobianStatistics(int dataFrame);

	// M5b: light selection observability (<lightHistogram> / RESTIR_GI2_LIGHT_HISTOGRAM, default off).
	//   createLightHistogramBuffer(): one uint per *scene* light (SceneInfo.lights[0..numLights)),
	//     host visible and zeroed, called once from createSourceData() (numLights is fixed for the
	//     lifetime of the scene);
	//   writeLightHistogram(): on a <saveFrame> frame, logs the "light histogram (N lights): [...]"
	//     line and writes restir_gi2_lighthist<tag>.txt next to the exe (a separate file, so the
	//     17 column debug dump format is untouched).
	// The increments happen in evalNEE() (ReSTIR_GI2_common.slang) behind pushConstant.lightHistogram,
	// so a run with the switch off performs no atomic at all.  The bin index is the SceneInfo light
	// index (0..numLights-1); the log format is unchanged.
	void createLightHistogramBuffer();
	void writeLightHistogram(int dataFrame, const std::string& tag);

	// ---- Phase C acceptance: per frame direct / reservoir term statistics -------------------------
	// <termStats> / RESTIR_GI2_TERM_STATS, default 0 = off (no store, one bool test in shadeMain).
	// shadeMain writes one float2 per pixel (direct = emissive + NEE(x1), reservoir = f(z) * W); this
	// pair of helpers allocates / binds that buffer and turns it into exactly one log line per frame:
	//   ReSTIR_GI2: term stats (frame N): direct = X (P%), reservoir = Y (Q%)
	// The readback happens in preRender() of frame N + 1 (the frame N command buffer has completed
	// by then), which then clears the buffer for frame N + 1.  Measurement only: no weight, sample or
	// random number depends on it, so the image of a stats run is the image of a normal run.
	//   createTermStatsBuffer(): called from resize() (the buffer is per pixel); when the switch is
	//     off only one 8 byte element is allocated, because the shader still declares the binding.
	//   logTermStats(): maps the buffer, sums it in double, logs the fixed format line, zeroes it.
	void createTermStatsBuffer(VkExtent2D size);
	void logTermStats(int dataFrame);

	// ---- Phase D follow-up: spatial-pass MIS bookkeeping (diagnostic, default off) -----------------
	// <misStats> / RESTIR_GI2_MIS_STATS, 0 = off.  spatialMain writes three float4 per pixel (see the
	// record layout at the misStatsBuffer declaration); one "mis stats" line pair per frame turns that
	// into: sumMSurviving (mean / min / p1 / p5), the same mean bucketed by the pixel's rejected
	// candidate count (0 / 1 / 2 / >=3), and the total rejectedAfterMIS split by rejection reason.
	// Measurement only: the shader's weights, samples and random stream do not depend on it.
	//   createMisStatsBuffer(): called from resize(); a 48 B dummy element when the switch is off.
	//   logMisStats(): maps + aggregates + clears, called from preRender() of the next frame.
	void createMisStatsBuffer(VkExtent2D size);
	void logMisStats(int dataFrame);

	// True when <saveFrame> resolved to more than one frame, i.e. the snapshot names carry the frame.
	bool usesSaveFrameList() const { return saveFrames.size() > 1; }
	// UI path: the "Save Frame" widget is a single value editor, so it replaces whatever list the xml
	// or the env var produced (and re-arms it, which is what the user expects after a history reset).
	void applySingleSaveFrame(int frame);

	// Deferred history reset.  uiRender()/onUIRender() run after preRender() for the frame being
	// recorded, so they cannot restart the temporal history themselves; they only set this flag and
	// preRender() consumes it before pushConstant.frameIndex is assigned (see preRender()).
	void requestReset();

	// Test hook (M2 criterion "ghosting"): scripted camera pan, see applyCameraPan().
	void      applyCameraPan(Scene& scene);
	glm::mat4 cameraPanViewProj(int panFrameIndex);
	glm::vec3 cameraPanWorldOffset(int panFrameIndex);

	void pushConstants(VkCommandBuffer cmd, const void* data, uint32_t size);

	// ---- M5a-2: per pass GPU timing (performance harness, default OFF) -------------------------
	//   <gpuTiming value="0"/>   env: RESTIR_GI2_GPU_TIMING
	// VK_QUERY_TYPE_TIMESTAMP around the GI compute passes.  After kTimingWarmupFrames (not
	// measured) + kTimingSampleFrames (measured) recorded frames it logs ONE table of the per pass
	// *share* of the GI chain (median + min/max over the sample frames) and then stops: the whole
	// batch is one shot, so a run without the switch has no query pool, no query writes and only one
	// bool test per stamp.
	// Phase A: the schema stayed at 3 spans / 4 timestamps.  The new temporal pass is dispatched
	// between the "after initialMain" and "after spatialMain" stamps, so its cost is reported inside
	// the spatial span (see the pass names in collectTimingResults()).
	// If the device limit or the compute queue family reports 0 valid timestamp bits (or a zero
	// timestampPeriod) it falls back to CPU side (recording time) spans and says so in the log.
	static constexpr int kTimingWarmupFrames  = 8;
	static constexpr int kTimingSampleFrames  = 32;  // >= the required 16
	static constexpr int kTimingFrameCount    = kTimingWarmupFrames + kTimingSampleFrames;
	static constexpr int kTimingSlotsPerFrame = 4;   // t0 .. t3, three spans over four passes
	void createTimingQueryPool();
	void timingStamp(VkCommandBuffer cmd, int slot);
	void collectTimingResults();
	bool timingThisFrame() const { return timingActive && timingFrame < kTimingFrameCount; }
	int      gpuTiming         = 0;   // user switch, 0 = completely inert
	bool     timingActive      = false;
	bool     timingDone        = false;
	bool     timingDumpPending = false;
	bool     timingCpuFallback = false;
	VkQueryPool timingPool      = VK_NULL_HANDLE;
	int         timingFrame     = 0;      // index of the frame being recorded inside the batch
	double      timingPeriodNs  = 1.0;    // ns per timestamp tick (GPU mode only)
	std::vector<uint64_t> timingTicks;    // kTimingFrameCount * kTimingSlotsPerFrame
	std::vector<double>   timingCpuMs;    // CPU fallback spans, same layout
	std::chrono::steady_clock::time_point timingCpuPoint;

	// M5a test hook: scripted resize.  Application::onResize() always forwards <resolution>
	// (renderResolution), so a window resize cannot reach this renderer with a different size.  When
	// RESTIR_GI2_RESIZE_AT_FRAME == the current frame index, preRender() calls the normal resize()
	// path with RESTIR_GI2_RESIZE_SIZE ("640x360").  Unset = completely inert.
	void applyScriptedResize();

	shaderio::ReSTIR_GI2Constant                 pushConstant{};
	shaderio::CreateGBufferPushConstant_ReSTIR_GI2 createGBuffersPushConstant{};

	// M5b: M_cap of the reservoir (SPEC 3.2), the parameter of the {20,40,80} matrix experiment.
	// Source priority: env RESTIR_GI2_MCAP > xml <mCap value=".."/> > default 20; clamped to
	// [kGIReservoirMCapMin, kGIReservoirMCapMax] = [1, 512] (see the comment at the clamp).  It is
	// pushed as pushConstant.mCap and read in exactly two shader places (the exit clamp and c_prev).
	int mCap = 20;

	// M5b: seed base for the paired-seed matrix experiment (same seedBase in every cell of the matrix so
	// the cells are paired pixel by pixel).  Source priority: env RESTIR_GI2_SEED_BASE > xml <seedBase>
	// > default 0, clamped to [kSeedBaseMin, kSeedBaseMax] = [0, 1<<20].  It enters the push constant
	// as seedBase * 0x9E3779B1u added to the frame index before xxhash32, so 0 leaves every random
	// stream bit identical to the build that had no seed base at all.
	int seedBase = 0;

	// Spatial reuse checkbox: the last non-zero neighbour count, restored when the checkbox is
	// re-enabled.  Initialised from the xml / env value (or 4 when that is 0) after parsing.
	int spatialNeighborsBackup = 4;

	// M5b debug switches (not estimator parameters; both default to the historical behaviour).
	//   directOnly (env RESTIR_GI2_DIRECT_ONLY > xml <directOnly> > 0):
	//     1 = shadeMain skips the GI term and initialMain skips the second bounce, so the image is
	//     emissive + direct(NEE at x1) only.  Used to separate "the multi light scene is too dark in
	//     direct light" from the GI side.
	//   lightMask (env RESTIR_GI2_LIGHT_MASK, decimal or 0x hex > xml <lightMask> > 0xFFFFFFFF):
	//     bit i = scene light i participates in the NEE selection.  The shader selects uniformly among
	//     the allowed lights and normalises by 1 / (allowedCount * pdf_light), so the masked estimator
	//     stays unbiased; 0xFFFFFFFF makes the mapping the identity.
	int      directOnly = 0;
	uint32_t lightMask  = 0xFFFFFFFFu;

	// Phase B / B3: area light sampler self check (env RESTIR_GI2_AREA_SAMPLER > xml <areaSampler> >
	// default 0).  0 = follow the XML <SphericalRectangleSample>, 1 = force the uniform area sampler,
	// 2 = force the solid angle (spherical rectangle) sampler.  The two forced modes estimate the same
	// integral, so their converged means have to agree -- that is the pdf bookkeeping gate.
	int areaSampler = 0;

	// ---- scripted camera pan, a *test* hook for the temporal reprojection (not a product feature) ----
	//   <cameraPanPixels value="0"/>  pixels per frame along the camera right vector (0 = disabled)
	//                                 env: RESTIR_GI2_CAMERA_PAN
	//   <cameraPanFrames value="8"/>  how many frames the pan lasts (then the camera holds still)
	//                                 env: RESTIR_GI2_CAMERA_PAN_FRAMES
	// The pan is a pure function of the frame index, so it needs no state and the previous frame's
	// panned view projection can be rebuilt exactly for the velocity pass.
	int       cameraPanPixels = 0;
	int       cameraPanFrames = 8;
	glm::mat4 cameraPanBaseView{ 1.0f };  // unpanned camera of the current frame
	glm::mat4 cameraPanBaseProj{ 1.0f };
	glm::vec3 cameraPanBaseEye{ 0.0f };

	// Phase B: there is no per renderer analytic light list / buffer any more -- evalNEE() reads
	// SceneInfo.lights[0..min(numLights, LIGHT_COUNT)) (the scene XML <light> entries) directly.

	FzbRenderer::Buffer pixelDataBuffers[2];  // M5a: [kPixelDataHistory] = H, [kPixelDataWorkspace] = W
	// M5a: which role each buffer plays.  This is persistent per-frame state, recomputed once in
	// preRender(); the per pass push constant values are derived from it in render().  The roles are
	// fixed (no parity flip), because initialMain consumes the whole previous frame's H before
	// spatialMain rewrites H -- a flip is only needed if a pass ever read its own previous output.
	int historyBufferIndex   = kPixelDataHistory;
	int workspaceBufferIndex = kPixelDataWorkspace;
	// M5a: the buffer index shadeMain read on the frame the debug buffer describes, plus the VkBuffer
	// that index resolved to.  writeDebugDump() checks the dump against these: the dump must describe
	// exactly the buffer shadeMain shaded, never the workspace / the previous frame's buffer.
	int      debugShadeInputIndex  = -1;
	VkBuffer debugShadeInputBuffer = VK_NULL_HANDLE;
	// M5a: scripted resize hook state (see applyScriptedResize()).
	int        resizeTestFrame  = -1;  // env RESTIR_GI2_RESIZE_AT_FRAME, -1 = disabled
	VkExtent2D resizeTestExtent{};     // env RESTIR_GI2_RESIZE_SIZE ("<W>x<H>"), {0,0} = disabled
	bool       resizeTestDone   = false;
	// M3: the neighbour offset table, ReSTIR_GI2_NeighborOffsetCount int8 pairs packed 2 per word.
	FzbRenderer::Buffer neighborOffsetBuffer;
	nvvk::Buffer        debugBuffer;  // host visible + coherent, only touched when debugDump != 0

	// M5b: light selection histogram, one uint per scene light, host visible + coherent so the
	// readback needs no staging copy.  Allocated regardless of the switch (a few bytes); *written* only
	// when <lightHistogram> != 0.
	nvvk::Buffer lightHistogramBuffer;
	uint32_t     lightHistogramLightCount = 0;  // SceneInfo.numLights at creation
	int          lightHistogram           = 0;  // switch, 0 = no atomic in the shader
	uint32_t     lightHistogramCalls      = 0;  // sum of all counts, i.e. NEE calls since start-up

	// Phase C acceptance: per pixel term statistics (<termStats> / RESTIR_GI2_TERM_STATS, default
	// off).  Host visible + coherent like the light histogram, so the readback is map + memcpy.  With
	// the switch off only the 8 byte dummy element exists (the shader declares the binding, so it
	// must hold a valid buffer) and the shader never stores into it.
	nvvk::Buffer termStatsBuffer;
	int          termStats         = 0;  // switch, 0 = shadeMain never writes the buffer
	uint32_t     termStatsPixels   = 0;  // elements allocated (= pixel count when the switch is on)

	// Phase D follow-up: spatial-pass MIS statistics (env RESTIR_GI2_MIS_STATS, default 0 = off).
	// Host visible + coherent, three float4 per pixel (48 B); with the switch off only one dummy
	// element exists.  Measurement only.
	nvvk::Buffer misStatsBuffer;
	int          misStats       = 0;  // switch, 0 = spatialMain never writes the buffer
	uint32_t     misStatsPixels = 0;  // pixel count allocated (0 when the switch is off)

	VkShaderEXT vertexShader_createGBuffer{};
	VkShaderEXT fragmentShader_createGBuffer{};

	VkShaderEXT computeShader_initial{};
	VkShaderEXT computeShader_temporal{};
	VkShaderEXT computeShader_spatial{};
	VkShaderEXT computeShader_shade{};

	VkPushConstantsInfo pushInfo{};

	// <saveFrame> accepts a single frame index *or* a comma separated list ("32,64,128,256,512") so that
	// one run can snapshot several frames; see parseFrameList().  saveFrame keeps the single value the
	// UI edits (the first entry), saveFrames is the authoritative sorted / de-duplicated list and an
	// empty list means "disabled" (same as -1), pendingSaveFrames is the not-yet-written remainder.
	// env: RESTIR_GI2_SAVE_FRAME (same syntax, overrides the xml)
	int               saveFrame = -1;
	std::vector<int>  saveFrames;
	std::vector<int>  pendingSaveFrames;
	// <debugDumpStride>: sampling stride of the debug text dump.  32 (default) keeps the historical
	// ~900 point grid; 2 dumps 25% of the pixels and 1 dumps every pixel, which is what the linear
	// domain energy test of SPEC 3.6 needs (so a single firefly cannot move the mean).  The text file
	// becomes ~20 MB at stride 2 and ~83 MB at stride 1 on purpose.
	int debugDumpStride = 32;

	// M4: which frame the *content* of debugBuffer belongs to (-1 = unknown / not written).  The J_t
	// statistics of a <saveFrame> entry may only be read back when the debug channel really ran on the
	// saved frame, otherwise the numbers would silently describe a different frame.
	int  debugBufferFrame = -1;
	// M4 follow-up: the *user* setting of <debugDump> / RESTIR_GI2_DEBUG_DUMP.  Only this decides
	// whether a dump file is written.  pushConstant.debugDump is the value the shader sees, which
	// preRender() recomputes every frame as (debugDumpUser | this frame is a <saveFrame> entry), because
	// the J_t statistics need the debug buffer of the saved frame even when no dump file is wanted.
	// Keeping them apart is what stops the per frame arming from creating a dump file (M4 review item 4).
	int  debugDumpUser = 0;
// Phase E (measurement only): 1 = write the dump file on a <saveFrame> even when <debugDump> is
// off.  The shader side is already armed for that one frame by the existing per frame statsArm,
// so a long convergence run (4096 frames) pays the debug cost on the dumped frame only.  Default 0
// keeps every existing behaviour (env RESTIR_GI2_DUMP_AT_SAVE).
int  debugDumpAtSave = 0;
// Phase F: true when debugBuffer was allocated at full pixel resolution.  It is a 1 element dummy
// otherwise (no dump and no save frame armed), so the DUMP=0 run does not pay 140.6 MiB for a buffer
// nothing reads.  Recreated only in resize(); arming a dump at runtime therefore needs a restart.
bool debugBufferFullSize = false;
VkExtent2D debugBufferExtent{};

	// Set by requestReset() (UI edit, camera change, a dynamic scene closing the temporal window) and
	// consumed once in preRender(); see the comment there.
	bool pendingReset = false;
	// One-shot guard so the accumulate/temporal interlock does not spam the log every frame.
	bool accumulateInterlockWarned = false;
};
}

#endif
