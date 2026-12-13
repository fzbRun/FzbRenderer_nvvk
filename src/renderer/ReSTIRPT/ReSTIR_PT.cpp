#include "ReSTIR_PT.h"

#include <common/Application/Application.h>
#include <common/Shader/Shader.h>

#include <imgui.h>
#include <nvgui/property_editor.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <nvutils/file_operations.hpp>
#include <nvutils/logger.hpp>
#include <nvvk/barriers.hpp>
#include <nvvk/default_structs.hpp>
#include <nvvk/formats.hpp>
#include <nvvk/helpers.hpp>

namespace {

int readEnvInt(const char* name, int fallback) {
	const char* text = std::getenv(name);
	if (text == nullptr || text[0] == '\0')
		return fallback;
	return std::atoi(text);
}

int readXmlInt(const pugi::xml_node& node, const char* name, int fallback) {
	const pugi::xml_node child = node.child(name);
	if (!child)
		return fallback;
	return child.attribute("value").as_int(fallback);
}

// Runtime M_cap range (same [1, 512] as ReSTIR_GI2's <mCap>): 1 = trust one candidate, 512 already
// spans the default maxFrames window; larger values only add temporal lag.
constexpr int kPTMCapMin = 1;
constexpr int kPTMCapMax = 512;

// VISIBILITY REUSE dynamic gate: "this scene has NO instance animation at all".  Uses the SAME
// instance-index -> InstanceSet mapping as createGBuffersPass (period / static sets), and compares
// the CURRENT local-to-world against the value InstanceSet::getInstance() saved before recomputing
// it (transform_lastTime = transform) in the last Scene::preRender().  A pure instance motion is
// exactly what hybridDynamic does NOT describe, so this is the real static-scene signal.
// Conservative by construction: an instance the host cannot resolve (e.g. a random-motion set, which
// has no index map) is treated as ANIMATED, so the shader can never skip a ray on an unproven-static
// scene.  This runs once per frame (a few dozen matrices).
bool sceneHasAnimatedInstance() {
	const auto& scene = FzbRenderer::Application::sceneResource;
	for (size_t i = 0; i < scene.instances.size(); ++i) {
		const FzbRenderer::InstanceSet* instanceSet = nullptr;
		if (scene.periodInstanceIndexToInstanceSetIndex.count(i)) {
			instanceSet = &scene.periodInstanceSets[scene.periodInstanceIndexToInstanceSetIndex.at(i)];
		}
		else if (scene.staticInstanceIndexToInstanceSetIndex.count(i)) {
			instanceSet = &scene.staticInstanceSets[scene.staticInstanceIndexToInstanceSetIndex.at(i)];
		}
		else {
			return true;  // no transform history: cannot prove it static -> conservative "dynamic"
		}
		if (instanceSet->transform_lastTime != instanceSet->transform)
			return true;
	}
	return false;
}

}  // namespace

FzbRenderer::ReSTIR_PT::ReSTIR_PT(pugi::xml_node& rendererNode) : PathTracingRenderer(rendererNode) {
	const pugi::xml_node block = rendererNode.child("ReSTIR_PT");

	ptSaveFrame      = readXmlInt(block, "saveFrame", -1);
	debugDump        = readXmlInt(block, "debugDump", 0);
	temporalReuse    = readXmlInt(block, "temporalReuse", 0);
	mCap             = readXmlInt(block, "mCap", ReSTIR_PT_MCap);
	spatialNeighbors = readXmlInt(block, "spatialNeighbors", 0);
	seedBase         = readXmlInt(block, "seedBase", 0);
	spp              = readXmlInt(block, "spp", 1);
	mode             = readXmlInt(block, "mode", 1);
	frameCap         = readXmlInt(block, "maxFrames", 1);

	ptSaveFrame      = readEnvInt("RESTIR_PT_SAVE_FRAME", ptSaveFrame);
	debugDump        = readEnvInt("RESTIR_PT_DEBUG_DUMP", debugDump);
	temporalReuse    = readEnvInt("RESTIR_PT_TEMPORAL_REUSE", temporalReuse);
	mCap             = readEnvInt("RESTIR_PT_MCAP", mCap);
	spatialNeighbors = readEnvInt("RESTIR_PT_SPATIAL_NEIGHBORS", spatialNeighbors);
	// M1.5: seedBase feeds the RNG seed, so clamp the env override to >= 0 (a negative value would
	// wrap in the shader's uint conversion).  The 0 default is unchanged.
	seedBase         = std::max(0, readEnvInt("RESTIR_PT_SEED_BASE", seedBase));
	frameCap         = readEnvInt("RESTIR_PT_MAX_FRAMES", frameCap);
	exitAfterSave    = readEnvInt("RESTIR_PT_EXIT_AFTER_SAVE", exitAfterSave);
	verbose          = readEnvInt("RESTIR_PT_VERBOSE", verbose);
	// M1-A offset experiment: 0 = current (static self-pixel) behavior, >0 = reuse the previous-frame
	// reservoir of the reprojected pixel shifted by that many pixels in x (cross-pixel direction reuse).
	reprojOffset = readEnvInt("RESTIR_PT_REPROJ_OFFSET", reprojOffset);
	// An offset of the same order as the image is meaningless; clamp so prevPixel.x + offset cannot
	// overflow the int2 computation and the bounds counter stays the one explaining the skip.
	reprojOffset = std::clamp(reprojOffset, -8192, 8192);
	// M1-A diagnostic: force every temporal candidate invalid so the invalid-candidate merge path can
	// be measured in isolation (default 0 = production behavior).
	forceInvalid = readEnvInt("RESTIR_PT_FORCE_INVALID", forceInvalid) != 0 ? 1 : 0;
	// M1-A diagnostic: pretend every cross-pixel source reservoir is empty (pHat = weightSum = 0) so the
	// "source pixel has nothing to reuse" branch can be measured on its own (default 0 = production).
	forceEmptySrc = readEnvInt("RESTIR_PT_FORCE_EMPTY_SRC", forceEmptySrc) != 0 ? 1 : 0;
	// Reuse visibility switch: the ReSTIR_PT counterpart of GI2 <spatialVisibility value="0"/>.  No
	// consumer in M1-A yet (see ReSTIR_PT.h), so 0 and 1 are bit-identical until depth3/M2 call it.
	visibility = readEnvInt("RESTIR_PT_VISIBILITY", visibility) != 0 ? 1 : 0;
	// S0b: maxPathLength counts SEGMENTS (camera -> x1 is segment 1), so the initial loop runs
	// maxPathLength - 1 BSDF hops.  2 = old depth2, 3 = old depth3 (baseline).  The legacy
	// RESTIR_PT_DEPTH3 env still maps 0 -> 2 / 1 -> 3 so the old d2/d3 arms reproduce bit for bit.
	{
		const int legacyDepth3 = readEnvInt("RESTIR_PT_DEPTH3", -1);
		if (legacyDepth3 >= 0)
			maxPathLength = legacyDepth3 != 0 ? 3 : 2;
		maxPathLength = std::clamp(readEnvInt("RESTIR_PT_MAX_PATH_LENGTH", maxPathLength), 2, 8);
		depth3 = maxPathLength >= 3 ? 1 : 0;
	}
	// Test-only negative control for the depth3 difference gate: Le(x3) scaled by this percentage.
	rcLeScale = float(std::clamp(readEnvInt("RESTIR_PT_RC_LE_PCT", 100), 0, 10000)) / 100.0f;
	rcMode = std::clamp(readEnvInt("RESTIR_PT_RC_MODE", rcMode), 0, 2);
	rcJMode = std::clamp(readEnvInt("RESTIR_PT_RC_JMODE", rcJMode), 0, 3);
	allowCrossPixel = readEnvInt("RESTIR_PT_ALLOW_CROSS_PIXEL", allowCrossPixel) != 0 ? 1 : 0;
	// The offset probe is the only legitimate user of a cross-pixel temporal candidate.
	if (reprojOffset != 0 && allowCrossPixel == 0) {
		LOGW("ReSTIR_PT: reprojOffset != 0 but RESTIR_PT_ALLOW_CROSS_PIXEL is not set; the temporal"
		     " pass will discard every cross-pixel candidate (guard).\n");
	}

	// M0 skeleton: reuse is parsed so the xml/env contract is stable, but nothing consumes it yet.
	mCap = std::clamp(mCap, kPTMCapMin, kPTMCapMax);
	spatialNeighbors = std::clamp(spatialNeighbors, 0, ReSTIR_PT_MaxSpatialNeighbors);
	spatialNeighborsBackup = (spatialNeighbors > 0) ? spatialNeighbors : 4;
	// M2: pixel radius of the neighbour offset table (1..127, GI2 clamping) and the test-only MIS switch.
	spatialRadius = std::clamp(readEnvInt("RESTIR_PT_SPATIAL_RADIUS", spatialRadius), 1, 127);
	// Three-valued on purpose: 0 = Eq 38 defensive pairwise, 1 = temporal c/(1+c) control,
	// 2 = constant-weight control.  A "!= 0 ? 1 : 0" here silently collapsed 2 into 1 and made the
	// two controls the same configuration (2026-12-09: that is why "two MIS gave one image").
	// Additional test-only arms: 5 = J:=1, 6 = canonical-only, 7 = 1/J (the J-direction probe
	// symmetric to 5 = J:=1).
	spatialMis    = std::clamp(readEnvInt("RESTIR_PT_SPATIAL_MIS", spatialMis), 0, 7);
	// S1b-1 test-only replay self-check (default 0).  Off keeps the production path byte-identical.
	replayCheck = readEnvInt("RESTIR_PT_REPLAY_CHECK", replayCheck) != 0 ? 1 : 0;
	// P0.5 test-only target self-check (default 0): initialMain replays the selected sample through
	// evalPathTarget() from the same receiver and requires the same pHat (relative error <= 1e-5).
	// Report-only (counters + one log line); off keeps the production path byte-identical.
	targetSelfcheck = readEnvInt("RESTIR_PT_TARGET_SELFCHECK", targetSelfcheck) != 0 ? 1 : 0;
	misForce = std::clamp(readEnvInt("RESTIR_PT_MIS_FORCE", misForce), 0, 3);
	// D1: reverse-shifted canonical MIS share (m_c = p_c/(p_c + c*p_pc)).  Clamped to a 0/1 switch;
	// 0 is the production default and must stay byte-identical.
	mcReverse = readEnvInt("RESTIR_PT_MC_REVERSE", mcReverse) != 0 ? 1 : 0;
	// M1.5: 1 = an empty previous reservoir does not enter the merge at all (the frame is the
	// canonical sample alone, M = 1, no carry).  0 keeps the current merge-every-frame path.
	emptySkip = readEnvInt("RESTIR_PT_EMPTY_SKIP", emptySkip) != 0 ? 1 : 0;
	// M5 hybrid shift (RESTIR_PT_HYBRID, default 0): 0 = legacy paths (must stay bit-identical),
	// 1 = hybrid shift in temporal and spatial.  RESTIR_PT_HYBRID_DYNAMIC (default 0) only changes
	// whether the TEMPORAL suffix is replayed; spatial always copies the same-frame suffix.
	hybridShift   = readEnvInt("RESTIR_PT_HYBRID", hybridShift) != 0 ? 1 : 0;
	hybridDynamic = readEnvInt("RESTIR_PT_HYBRID_DYNAMIC", hybridDynamic) != 0 ? 1 : 0;
	// VISIBILITY REUSE / visMode (RESTIR_PT_VISIBILITY_REUSE), default 0: 0 = off, 1 = A arm (cache
	// bit: temporal may skip the static connection ray).  A is biased (Course Notes S8 p.47); 0 must
	// stay byte-identical to the pre-switch renderer.  The former B arm (visMode 2) was REMOVED (it
	// diverged to 1.1e36 at 4096 frames through the weightSum -> temporal carry feedback and was 45%
	// slower than A), so the value is two-valued now: 2 is reported and clamped to 1 (A).
	visReuse = readEnvInt("RESTIR_PT_VISIBILITY_REUSE", visReuse);
	if (visReuse == 2) {
		LOGE("RESTIR_PT_VISIBILITY_REUSE=2 (visibility "
		     "B arm) was removed: it diverges (1e36) and is slower than A; clamping to 1 (A arm)\n");
		visReuse = 1;
	}
	visReuse = std::clamp(visReuse, 0, 1);
	// T1 test-only (RESTIR_PT_SPATIAL_TECH_MIS, default 0): 1 = multiply the spatial reconnection
	// target and the m_c pull target by the last segment's technical MIS m_t.  0 keeps the legacy
	// bare target byte-identical; spatialMis's own arms (1/5/6/7) are untouched.
	spatialTechMis = readEnvInt("RESTIR_PT_SPATIAL_TECH_MIS", spatialTechMis) != 0 ? 1 : 0;
	frameCap         = std::max(frameCap, 1);
	// The base accumulates while maxFrameCount > 1 and replaces the image every frame at 1, which
	// is exactly the "1 spp" / "mean of N frames" switch the M0 gate needs.
	maxFrames = frameCap;

	// Automation: the logger keeps its log file buffered by default, so a run that has to be
	// killed before the snapshot leaves a 0-byte log.  Flush per line when a save frame is
	// requested so the log always shows how far the run got.
	if (ptSaveFrame >= 0)
		nvutils::Logger::getInstance().setFileFlush(true);
	LOGI("ReSTIR_PT: xml renderer type = \"%s\", scene = \"%s\"\n", rendererNode.attribute("type").value(),
	     Application::sceneResource.scenePath.string().c_str());

	LOGI("ReSTIR_PT: M1-A pass skeleton (temporal direction-identity reuse; spatial still empty). "
	     "maxFrames = %d, saveFrame = %d, debugDump = %d, temporalReuse = %d, spatialNeighbors = %d, "
	     "seedBase = %d\n",
	     frameCap, ptSaveFrame, debugDump, temporalReuse, spatialNeighbors, seedBase);
	LOGI("ReSTIR_PT: A reprojection = velocity G-buffer (Step 1, createGBuffers.slang) when "
	     "RESTIR_PT_HYBRID_DYNAMIC=1, else prevViewProj (SceneInfo.prevViewProjMatrix); the velocity "
	     "path is dynamic-instance preview only until the previous-frame AS lands (TODO(dynamic-as))\n");
	LOGI("ReSTIR_PT: env exitAfterSave = %d, verbose = %d (RESTIR_PT_VERBOSE)\n", exitAfterSave, verbose);
	// Test-only diagnostic: the offset shifts the temporal source pixel so the static fixture can
	// exercise cross-pixel direction reuse; 0 must keep the M1-A self-pixel behavior bit-for-bit.
	LOGI("ReSTIR_PT: env reprojOffset = %d px (RESTIR_PT_REPROJ_OFFSET; test-only diagnostic, 0 = the "
	     "M1-A self-pixel behavior, >0 shifts the temporal source pixel in x), forceInvalid = %d "
	     "(RESTIR_PT_FORCE_INVALID; test-only diagnostic, 1 = treat every temporal candidate as invalid), "
	     "forceEmptySrc = %d (RESTIR_PT_FORCE_EMPTY_SRC; test-only diagnostic, 1 = treat every cross-pixel "
	     "source reservoir as empty), visibility = %d (RESTIR_PT_VISIBILITY; 0 = skip visibleToSample on "
	     "reused samples = GI2 negative-control equivalent), maxPathLength = %d (RESTIR_PT_MAX_PATH_LENGTH, "
	     "segments; hops = maxPathLength - 1), depth3 = %d (derived: maxPathLength >= 3), rcLeScale = %.3f "
	     "(RESTIR_PT_RC_LE_PCT/100; test-only negative control), rcMode = %d "
	     "(RESTIR_PT_RC_MODE; 0 = reuse the stored omega2 (default), 1 = E2 re-derive/rescale p2, "
	     "2 = E3 resample omega2), "
	     "rcJMode = %d (RESTIR_PT_RC_JMODE; 1 = J:=1, 2 = |cos|, 3 = -J; test-only negative controls), "
	     "mcReverse = %d (RESTIR_PT_MC_REVERSE; 1 = pC/(pC+c*pPc) (default), 0 = 1-mPrev A/B arm), "
	     "emptySkip = %d (RESTIR_PT_EMPTY_SKIP; obsolete in M3: the temporal pass never merges an "
	     "empty source reservoir -- that policy is hard-coded, see ReSTIR_PT_temporal.slang)\n",
	     reprojOffset, forceInvalid, forceEmptySrc, visibility, maxPathLength, depth3, rcLeScale, rcMode, rcJMode,
	     mcReverse, emptySkip);
	// M5 hybrid shift: one line, the two switches that select the branch.  0/0 = legacy paths.
	// With hybridShift != 0 and hybridDynamic == 0 the static shift is dispatched per sample by rcId:
	// BSDF vertex (rcId != 0xFF && rcId != D, J = Eq 52) / light endpoint (rcId == D, J = Eq 52 with the
	// light normal) / direction identity (rcId == 0xFF fallback, J = 1).
	LOGI("hybridShift = %d (RESTIR_PT_HYBRID; 0 = legacy direction-identity/reconnection, 1 = hybrid "
	     "shift: BSDF-vertex / light-endpoint / direction-identity fallback), hybridDynamic = %d "
	     "(RESTIR_PT_HYBRID_DYNAMIC; temporal only)\n",
	     hybridShift, hybridDynamic);
	// Visibility reuse (A = cached bit in temporal): a BIASED option, default 0.  Visibility reuse
	// introduces bias (Course Notes S8 p.47); visMode == 0 must keep
	// the behavior byte-identical.  sceneDynamic is the real static-scene gate: it is 1 when ANY
	// instance moves (or cannot be proven static), independent of hybridDynamic.  At construction
	// time the previous-frame transform has not diverged yet (Scene::preRender writes it), so this is
	// the start-of-run value; render() re-derives it every frame and logs the one-shot DISABLED line
	// when it flips.
	sceneDynamic = sceneHasAnimatedInstance() ? 1 : 0;
	LOGI("visMode = %d (RESTIR_PT_VISIBILITY_REUSE; 0 = off, 1 = A cache bit [temporal skips the "
	     "static connection ray]), sceneDynamic = %d.  A is a BIASED performance option, default 0; "
	     "it skips only when sceneDynamic == 0, the pixel velocity is ~0 and the receiver is the same "
	     "world point.  Visibility reuse introduces bias (Course S8 p.47)\n",
	     visReuse, sceneDynamic);
	if (visReuse == 1 && sceneDynamic != 0)
		LOGI("visibility reuse DISABLED by sceneDynamic=1 (hitRate would be ~0)\n");
	// T1 test-only: one line, default 0 = legacy bare target (byte-identical).
	LOGI("spatialTechMis = %d (RESTIR_PT_SPATIAL_TECH_MIS; test-only T1 switch, 0 = legacy BARE "
	     "reconnection target/pull [default], 1 = target * m_t and m_c pull * m_t, m_t from "
	     "rcLightPdf + the re-evaluated pBsdf; spatialMis semantics unchanged)\n",
	     spatialTechMis);
}
//-----------------------------------------------------------------------------------------------------
void FzbRenderer::ReSTIR_PT::init() {
	LOGI("ReSTIR_PT::init: enter (ptSaveFrame = %d)\n", ptSaveFrame);

	// MODE: <mode> in rendererInfo.xml is the default (1 = f*W, the production path) and
	// RESTIR_PT_MODE overrides it; mode 0 (f/p_source) is an explicit A/B control only.
	mode = readEnvInt("RESTIR_PT_MODE", mode);
	if (mode != 0 && mode != 1) {
		LOGE("ReSTIR_PT: RESTIR_PT_MODE = %d is out of range [0, 1], using mode = 1\n", mode);
		mode = 1;
	}
	LOGI("ReSTIR_PT::init: mode = %d (0 = f/p_source, 1 = f*W), spp = %d\n", mode, spp);

	PathTracingRenderer::init();
	LOGI("ReSTIR_PT::init: base PathTracingRenderer::init done\n");

	// M-1 gate evidence: the scene must have exactly one active light so that PT's
	// NEE_MAX_SAMPLE_NUM = 1 cannot drop one.
	LOGI("ReSTIR_PT: renderer = ReSTIR_PT, numLights = %d\n", Application::sceneResource.sceneInfo.numLights);

	// Startup observability for the closed form in gate1 / compare_energy.py: the parser needs the
	// scene's own light[0] geometry (pos/edge1/edge2/color/intensity), not a hand-copied constant.
	const int lightCount = std::clamp<int>(Application::sceneResource.sceneInfo.numLights, 0, LIGHT_COUNT);
	for (int i = 0; i < lightCount; ++i) {
		const shaderio::Light& light = Application::sceneResource.sceneInfo.lights[i];
		LOGI("ReSTIR_PT: light[%d] type = %d pos = (%.6f, %.6f, %.6f) edge1 = (%.6f, %.6f, %.6f) "
		     "edge2 = (%.6f, %.6f, %.6f) direction = (%.6f, %.6f, %.6f) color = (%.6f, %.6f, %.6f) "
		     "intensity = %.6f SphericalRectangleSample = %d\n",
		     i, int(light.type), light.pos.x, light.pos.y, light.pos.z, light.edge1.x, light.edge1.y,
		     light.edge1.z, light.edge2.x, light.edge2.y, light.edge2.z, light.direction.x, light.direction.y,
		     light.direction.z, light.color.x, light.color.y, light.color.z, light.intensity,
		     int(light.SphericalRectangleSample));
	}

	LOGI("ReSTIR_PT::init: entering compilePasses\n");
	compileAndCreateShaders();
	LOGI("ReSTIR_PT::init: exit (passesReady = %d, passPipelines[1] = %s, [4] = %s)\n", int(passesReady),
	     passPipelines[1] != VK_NULL_HANDLE ? "ok" : "null", passPipelines[4] != VK_NULL_HANDLE ? "ok" : "null");
}
void FzbRenderer::ReSTIR_PT::clean() {
	destroyPasses();
	PathTracingRenderer::clean();
}
void FzbRenderer::ReSTIR_PT::resize(VkCommandBuffer cmd, const VkExtent2D& size) {
	// Base: gBuffers.update + rewrite the set0 outImage descriptor at eImgRendered.  Step 1 then
	// (re)creates the renderer-owned velocity/depth images at the real resolution and refreshes the
	// set1 velocity descriptor.  The PT base class image indices stay untouched.
	PathTracingRenderer::resize(cmd, size);
	createVelocityResources(cmd, gBuffers.getSize());
}
void FzbRenderer::ReSTIR_PT::preRender() {
	PathTracingRenderer::preRender();

	// Same hook as ReSTIR_GI2: path tracing counts frameIndex from 0, so the frame that completes
	// the requested number of samples is saveFrame + 1.
	if (ptSaveFrame >= 0 && Application::frameIndex == ptSaveFrame + 1) {
		// debugDump is kept as a config switch only: the 49-column dump and the debug-buffer readback
		// were removed, so the save hook now only writes the snapshot.
		LOGI("ReSTIR_PT: save hook at frameIndex = %d (ptSaveFrame = %d, debugDump = %d [no-op: dump "
		     "removed])\n",
		     Application::frameIndex, ptSaveFrame, debugDump);
		writeSnapshot(Application::frameIndex - 1);
		LOGI("ReSTIR_PT: snapshot step finished (exitAfterSave = %d)\n", exitAfterSave);
		ptSaveFrame = -1;
		if (exitAfterSave != 0) {
			LOGI("ReSTIR_PT: RESTIR_PT_EXIT_AFTER_SAVE=1 -> Application::app->close()\n");
			Application::app->close();
		}
	}
}
void FzbRenderer::ReSTIR_PT::render(VkCommandBuffer* cmdPtr) {
	VkCommandBuffer cmd = cmdPtr[0];
	if (verbose != 0)
		LOGI("ReSTIR_PT::render: frameIndex = %d, size = %ux%u, reservoirBytes = %llu, passesReady = %d\n",
			Application::frameIndex, gBuffers.getSize().width, gBuffers.getSize().height,
			(unsigned long long)reservoirBytes, int(passesReady));

	// The pass resources are created in init() while gBuffers is still 1x1; recreate them on the
	// first render, when the real resolution is known.
	{
		const VkExtent2D s = gBuffers.getSize();
		const VkDeviceSize need = VkDeviceSize(s.width) * s.height * sizeof(shaderio::PTReservoir);
		if (need != reservoirBytes) {
			destroyPassResources();
			createPassResources();
		}
	}

	// Step 1: raster the velocity G-buffer of THIS frame *before* the initial pass.  The pass ends
	// with a COLOR_ATTACHMENT_OUTPUT -> COMPUTE barrier on the velocity image, so the temporal pass
	// (which reads it as a storage image) is ordered after the raster write.
	if (velocityPassReady) createGBuffersPass(cmd);

	// M0/M1-B: initial writes the canonical sample into the reservoir, temporal merges the previous
	// final reservoir, shade turns the final reservoir into outImage.  set 0 (textures + outImage) and
	// set 1 (TLAS + cur/prev) are the descriptor chain the passes need.
	if (passesReady && passPipelines[1] != VK_NULL_HANDLE && passPipelines[4] != VK_NULL_HANDLE
		&& (temporalReuse == 0 || passPipelines[2] != VK_NULL_HANDLE) && passDescPack.getSets().size() >= 2) {
		const VkExtent2D size = gBuffers.getSize();
		// VISIBILITY REUSE dynamic gate, re-derived EVERY frame: 1 = an instance moved since the last
		// frame (or the host could not prove it static) => the temporal pass must never skip a cached
		// visibility ray.  hybridDynamic stays a suffix-replay switch and is not consulted here.
		sceneDynamic = sceneHasAnimatedInstance() ? 1 : 0;
		if (visReuse == 1 && sceneDynamic != 0 && !sceneDynamicLogged) {
			LOGI("visibility reuse DISABLED by sceneDynamic=1 (frame %d; hitRate would be ~0)\n",
				Application::frameIndex);
			sceneDynamicLogged = true;
		}
		// X4: the pass shaders early-return when screenWidth / screenHeight are 0, and push constants
		// are zero unless pushed.  Every dispatch therefore pushes the full push-constant struct first.
		shaderio::ReSTIR_PTPushConstant pc{};
		{
			pc.screenWidth = int(size.width);
			pc.screenHeight = int(size.height);
			pc.frameIndex = Application::frameIndex;
			pc.maxFrameCount = maxFrames;
			pc.spp = spp;
			pc.temporalReuse = temporalReuse;
			pc.spatialNeighbors = spatialNeighbors;
			pc.seedBase = seedBase;
			pc.mode = mode;
			pc.mCap = mCap;
			pc.reprojOffset = reprojOffset;
			pc.forceInvalid = forceInvalid;
			pc.forceEmptySrc = forceEmptySrc;
			pc.visibility = visibility;
			pc.depth3 = depth3;
			pc.maxPathLength = maxPathLength;
			pc.rcLeScale = rcLeScale;
			pc.rcMode = rcMode;
			pc.rcJMode = rcJMode;
			pc.allowCrossPixel = allowCrossPixel;
			pc.spatialRadius = spatialRadius;
			pc.spatialMis = spatialMis;
			pc.replayCheck = replayCheck;
			pc.misForce = misForce;
			pc.mcReverse = mcReverse;
			pc.emptySkip = emptySkip;
			pc.targetSelfcheck = targetSelfcheck;
			pc.padTarget = 0;
			pc.hybridShift = hybridShift;
			pc.hybridDynamic = hybridDynamic;
			pc.visReuse = visReuse;
			pc.padVisReuse = 0;
			pc.sceneDynamic = sceneDynamic;
			pc.padSceneDynamic = 0;
			pc.spatialTechMis = spatialTechMis;
			pc.padSpatialTechMis = 0;
			pc.sceneInfoAddress = (shaderio::SceneInfo*)Application::sceneResource.bSceneInfo.address;
		}
		if (verbose != 0)
			LOGI("ReSTIR_PT: push constant (%zu B): mode = %d, screenWidth = %d, screenHeight = %d, "
				"frameIndex = %d, maxFrameCount = %d, seedBase = %d, spp = %d, temporalReuse = %d, "
				"spatialNeighbors = %d, mCap = %d, reprojOffset = %d, forceInvalid = %d, "
				"forceEmptySrc = %d, visibility = %d, depth3 = %d, maxPathLength = %d, rcLeScale = %.3f, "
				"rcMode = %d, sceneInfoAddress = %p\n",
				sizeof(pc), pc.mode, pc.screenWidth, pc.screenHeight, pc.frameIndex, pc.maxFrameCount,
				pc.seedBase, pc.spp, pc.temporalReuse, pc.spatialNeighbors, pc.mCap, pc.reprojOffset,
				pc.forceInvalid, pc.forceEmptySrc, pc.visibility, pc.depth3, pc.maxPathLength, pc.rcLeScale,
				pc.rcMode, (void*)pc.sceneInfoAddress);

		// F-3: set 1 is written once in createPassResources(); only the ping-pong parity selects which
		// physical reservoir buffer is bound as cur (even frames: set 0 A/B, odd frames: set 1 B/A).
		const uint32_t parity = uint32_t(Application::frameIndex) & 1u;
		VkDescriptorSet sets[2] = { staticDescPack.getSet(0), passDescPack.getSet(parity) };
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passLayout, 0, 2, sets, 0, nullptr);
		const uint32_t gx = (size.width + 15) / 16, gy = (size.height + 15) / 16;
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passPipelines[1]);  // initial
		vkCmdPushConstants(cmd, passLayout, VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
		vkCmdDispatch(cmd, gx, gy, 1);
		if (verbose != 0)
			LOGI("ReSTIR_PT: initial dispatched, pixel=%ux%u (groups %ux%u), frameIndex = %d\n", size.width,
				size.height, gx, gy, Application::frameIndex);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

		// M1-B temporal merge: cur (canonical) + prev (last frame's final reservoir) -> cur, in place.
		// No dispatch at all when temporalReuse == 0, so the M0 output stays byte identical.
		if (temporalReuse != 0 && passPipelines[2] != VK_NULL_HANDLE) {
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passPipelines[2]);  // temporal
			vkCmdPushConstants(cmd, passLayout, VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
			vkCmdDispatch(cmd, gx, gy, 1);
			if (verbose != 0)
				LOGI("ReSTIR_PT: temporal dispatched, pixel=%ux%u (groups %ux%u), mCap = %d\n", size.width,
					size.height, gx, gy, mCap);
			nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		}

		// M2 spatial: reads this frame's temporal output (slot parity) and writes the OTHER slot
		// (parity ^ 1), so the temporal pass never has to share a buffer with the spatial gather and no
		// third reservoir buffer is needed.  Binding the mirrored parity set makes the spatial shader's
		// "cur" binding the destination and its "prev" binding this frame's temporal result.
		const bool spatialOn = spatialNeighbors > 0 && passPipelines[3] != VK_NULL_HANDLE;
		if (spatialOn) {
			VkDescriptorSet spatialSets[2] = { staticDescPack.getSet(0), passDescPack.getSet(parity ^ 1u) };
			vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passLayout, 0, 2, spatialSets, 0, nullptr);
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passPipelines[3]);  // spatial
			vkCmdPushConstants(cmd, passLayout, VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
			vkCmdDispatch(cmd, gx, gy, 1);
			if (verbose != 0)
				LOGI("ReSTIR_PT: spatial dispatched, pixel=%ux%u (groups %ux%u), k = %d, radius = %d, mis = %d\n",
					size.width, size.height, gx, gy, spatialNeighbors, spatialRadius, spatialMis);
			nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		}
		// Shade must read the frame's FINAL reservoir: the spatial output slot when spatial ran (it wrote
		// parity ^ 1), otherwise the temporal/initial slot.  This is the "final buffer index" the switch
		// combinations depend on (temporalReuse=0 / spatialNeighbors=0 must still read the right one).
		const uint32_t shadeParity = spatialOn ? (parity ^ 1u) : parity;

		VkDescriptorSet shadeSets[2] = { staticDescPack.getSet(0), passDescPack.getSet(shadeParity) };
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passLayout, 0, 2, shadeSets, 0, nullptr);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passPipelines[4]);  // shade
		vkCmdPushConstants(cmd, passLayout, VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
		vkCmdDispatch(cmd, gx, gy, 1);
		if (verbose != 0)
			LOGI("ReSTIR_PT: shade dispatched, pixel=%ux%u (groups %ux%u)\n", size.width, size.height, gx, gy);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}

	// Once-per-run unconditional summary: the per-frame dispatch / push-constant lines are behind
	// RESTIR_PT_VERBOSE, but the first frame still shows the configuration that is actually used.
	if (Application::frameIndex == 0) {
		const VkExtent2D size = gBuffers.getSize();
		LOGI("ReSTIR_PT: first frame dispatched, pixel=%ux%u, mode = %d, pushConstant = %zu B, temporalReuse = %d, "
			"mCap = %d, reprojOffset = %d px, forceInvalid = %d, visMode = %d\n",
			size.width, size.height, mode, sizeof(shaderio::ReSTIR_PTPushConstant), temporalReuse,
			mCap, reprojOffset, forceInvalid, visReuse);
		if (temporalReuse == 0)
			LOGI("ReSTIR_PT: temporal pass skipped (temporalReuse=0); spatial pass %s (spatialNeighbors = %d, "
				"pipeline = %s)\n",
				spatialNeighbors > 0 ? "enabled" : "skipped", spatialNeighbors,
				passPipelines[3] != VK_NULL_HANDLE ? "ok" : "null");
		else
			LOGI("ReSTIR_PT: temporal pass enabled (hybrid shift classes: BSDF-vertex / light-endpoint / "
				"direction-identity fallback; legacy arm = direction identity, J=1; prevViewProj "
				"reprojection, mCap = %d, reprojOffset = %d px); spatial pass %s (spatialNeighbors = %d, "
				"pipeline = %s)\n",
				mCap, reprojOffset, spatialNeighbors > 0 ? "enabled" : "skipped", spatialNeighbors,
				passPipelines[3] != VK_NULL_HANDLE ? "ok" : "null");
	}

	Renderer::postProcess(cmd);
}
//-----------------------------------------------------------------------------------------------------
void FzbRenderer::ReSTIR_PT::compileAndCreateShaders() {
	if (passesReady)
		return;

	LOGI("ReSTIR_PT: compilePasses enter\n");
	const VkDevice device = Application::app->getDevice();

	createPassResources();
	LOGI("ReSTIR_PT: compilePasses: set1 resources ready (layout = %p, sets = %zu)\n",
		(void*)passDescPack.getLayout(), passDescPack.getSets().size());

	VkPushConstantRange range{};
	// Step 1: stageFlags is ALL and the range must contain BOTH structs that share this layout --
	// the compute passes (sizeof(ReSTIR_PTPushConstant), now 152 B with sceneDynamic + spatialTechMis)
	// and the raster velocity pass (sizeof(CreateGBufferPushConstant_ReSTIR_PT), 144 B).  Using the
	// raster struct alone left the layout at 144 B and triggered
	// VUID-VkComputePipelineCreateInfo-layout-10069 for the 152 B compute block.
	range.stageFlags = VK_SHADER_STAGE_ALL;
	range.offset = 0;
	range.size = std::max(sizeof(shaderio::ReSTIR_PTPushConstant),
		sizeof(shaderio::CreateGBufferPushConstant_ReSTIR_PT));

	VkDescriptorSetLayout setLayouts[2] = { staticDescPack.getLayout(), passDescPack.getLayout() };
	VkPipelineLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	layoutInfo.setLayoutCount = 2;
	layoutInfo.pSetLayouts = setLayouts;
	layoutInfo.pushConstantRangeCount = 1;
	layoutInfo.pPushConstantRanges = &range;
	if (vkCreatePipelineLayout(device, &layoutInfo, nullptr, &passLayout) != VK_SUCCESS) {
		LOGE("ReSTIR_PT: vkCreatePipelineLayout failed\n");
		return;
	}

	struct PassDesc {
		const char* file;
		const char* entry;
	};
	// Step 1 moved createGBuffers.slang to a *graphics* pass (vertexMain/fragmentMain, created in
	// createVelocityPipeline()); it is no longer a compute pass.  The four compute passes keep their
	// slot numbers 1..4 so every passPipelines[] use in render() is unchanged.
	const PassDesc passes[4] = {
		{ "ReSTIR_PT_initial.slang",  "initialMain" },
		{ "ReSTIR_PT_temporal.slang", "temporalMain" },
		{ "ReSTIR_PT_spatial.slang",  "spatialMain" },
		{ "ReSTIR_PT_shade.slang",    "shadeMain" },
	};

	const std::filesystem::path shaderDir = std::filesystem::path(__FILE__).parent_path() / "shaders";
	for (int i = 0; i < 4; ++i) {
		const std::filesystem::path path = shaderDir / passes[i].file;
		LOGI("ReSTIR_PT: compiling pass %d/4: %s (%s)\n", i + 1, passes[i].file, passes[i].entry);
		VkShaderModuleCreateInfo    code = FzbRenderer::compileSlangShader(path, {});
		if (code.pCode == nullptr || code.codeSize == 0) {
			LOGE("ReSTIR_PT: %s did not compile (see the Slang diagnostics above)\n", path.string().c_str());
			continue;
		}

		VkShaderModule module = VK_NULL_HANDLE;
		if (vkCreateShaderModule(device, &code, nullptr, &module) != VK_SUCCESS) {
			LOGE("ReSTIR_PT: vkCreateShaderModule failed for %s\n", path.string().c_str());
			continue;
		}

		VkComputePipelineCreateInfo info{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
		info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
		info.stage.module = module;
		info.stage.pName = passes[i].entry;
		// S1d: every pass uses the two-set layout (set 0 = base pack, set 1 = reservoir).
		info.layout = passLayout;
		const VkResult result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &passPipelines[i + 1]);
		if (result == VK_SUCCESS)
			LOGI("ReSTIR_PT: pass %d/4 compiled: %s (%s)\n", i + 1, passes[i].file, passes[i].entry);
		else
			LOGE("ReSTIR_PT: vkCreateComputePipelines failed (%d) for %s\n", int(result), passes[i].file);

		vkDestroyShaderModule(device, module, nullptr);
	}

	// Step 1: raster velocity pass shaders (shader objects, VK_EXT_shader_object).
	createVelocityPipeline();

	// F-7: a failed pass must not be dispatched later, so passesReady is only true when every pipeline
	// exists (the render guard binds [1] and [4], plus [2]/[3] for the temporal/spatial slots).  Slot 0
	// is unused.
	int readyCount = 0;
	for (int i = 1; i < int(passPipelines.size()); ++i)
		if (passPipelines[i] != VK_NULL_HANDLE)
			++readyCount;
	passesReady = (readyCount == 4);
	LOGI("ReSTIR_PT: compilePasses done (passesReady = %d, compute pipelines = %d/4, velocityPassReady = %d)\n",
		int(passesReady), readyCount, int(velocityPassReady));
}
//-----------------------------------------------------------------------------------------------------
void FzbRenderer::ReSTIR_PT::createNeighborOffsets() {
	// M2 neighbour table: a drop-in port of ReSTIR_GI2::createNeighborOffsets (R2 / plastic-number sequence,
	// disk-clipped, scaled by <spatialRadius>, packed as int8 pairs, two per uint32).  The shader unpacks it in
	// getNeighborOffset() (ReSTIR_PT_spatial.slang).  Duplicates are possible for small radii (a radius-20 disk
	// has ~1250 integer positions), which only re-weights the selection, it does not bias it.

	constexpr uint32_t kOffsetCount = ReSTIR_PT_NeighborOffsetCount;
	static_assert(kOffsetCount % 2 == 0, "two int8 offsets are packed per 32 bit word");
	static_assert(kOffsetCount == 8192, "must match ReSTIR_GI2_NeighborOffsetCount (8192)");

	const double radius = double(std::clamp(spatialRadius, 1, 127));
	std::vector<uint8_t> offsets(2 * kOffsetCount);
	uint32_t written = 0;
	uint32_t skippedSelf = 0;
	uint32_t index = 0;
	const uint32_t kMaxIterations = 64 * kOffsetCount;
	while (written < kOffsetCount && index < kMaxIterations) {
		const double u = std::fmod(0.5 + double(index) * 0.7548776662466927, 1.0);
		const double v = std::fmod(0.5 + double(index) * 0.5698402909980532, 1.0);
		++index;
		const double x = 2.0 * u - 1.0;
		const double y = 2.0 * v - 1.0;
		if (x * x + y * y > 1.0) continue;  // disk clip
		const int dx = std::clamp(int(std::lround(x * radius)), -127, 127);
		const int dy = std::clamp(int(std::lround(y * radius)), -127, 127);
		if (dx == 0 && dy == 0) { ++skippedSelf; continue; }  // never the pixel itself
		offsets[2 * written + 0] = uint8_t(int8_t(dx));
		offsets[2 * written + 1] = uint8_t(int8_t(dy));
		++written;
	}
	if (written < kOffsetCount) {
		LOGW("ReSTIR_PT: neighbour offset table filled only %u / %u entries (radius %d), padding with (0,0)\n",
		     written, kOffsetCount, spatialRadius);
		for (; written < kOffsetCount; ++written) {
			offsets[2 * written + 0] = 0;
			offsets[2 * written + 1] = 0;
		}
	}
	std::vector<uint32_t> words(kOffsetCount / 2, 0u);
	for (uint32_t i = 0; i < kOffsetCount / 2; ++i)
		words[i] = uint32_t(offsets[4 * i + 0]) | (uint32_t(offsets[4 * i + 1]) << 8)
		           | (uint32_t(offsets[4 * i + 2]) << 16) | (uint32_t(offsets[4 * i + 3]) << 24);

	const VkDeviceSize tableBytes = VkDeviceSize(sizeof(uint32_t)) * words.size();
	if (neighborOffsetBuf.buffer != VK_NULL_HANDLE)
		Application::allocator.destroyBuffer(neighborOffsetBuf);
	if (Application::allocator.createBuffer(neighborOffsetBuf, tableBytes, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT,
	        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
	        VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT)
	    != VK_SUCCESS) {
		LOGE("ReSTIR_PT: neighbour offset buffer creation failed\n");
		return;
	}
	if (neighborOffsetBuf.mapping == nullptr) {
		LOGE("ReSTIR_PT: neighbour offset buffer is not mapped; spatial reuse would read garbage\n");
		return;
	}
	std::memcpy(neighborOffsetBuf.mapping, words.data(), size_t(tableBytes));
	Application::allocator.flushBuffer(neighborOffsetBuf);
	// First 8 offsets + the radius -> world scale, so a mistyped radius is visible without a dump.
	const float mPerPx = 2.0f * std::tan(0.392699f) / 720.0f * 6.0f;  // 45 deg fov, 720p, 6 m
	LOGI("ReSTIR_PT: neighbour offset table = %u offsets (R2 + disk clip), radius %d px, int8 pairs in %u "
	     "words (%llu B), skipped self = %u; first 8: (%d,%d) (%d,%d) (%d,%d) (%d,%d); 1 px ~ %.4f m at 6 m, "
	     "radius %d px ~ %.3f m\n",
	     kOffsetCount, spatialRadius, (unsigned)words.size(),
	     (unsigned long long)tableBytes, skippedSelf,
	     int(int8_t(offsets[0])), int(int8_t(offsets[1])), int(int8_t(offsets[2])), int(int8_t(offsets[3])),
	     int(int8_t(offsets[4])), int(int8_t(offsets[5])), int(int8_t(offsets[6])), int(int8_t(offsets[7])),
	     mPerPx, spatialRadius, mPerPx * float(spatialRadius));
}
void FzbRenderer::ReSTIR_PT::createPassResources() {
	if (reservoirBufs[0].buffer != VK_NULL_HANDLE) return;
	const VkDevice device = Application::app->getDevice();
	const VkExtent2D size = gBuffers.getSize();
	LOGI("ReSTIR_PT: createPassResources enter (gBuffers = %ux%u)\n", size.width, size.height);
	reservoirBytes = VkDeviceSize(size.width) * VkDeviceSize(size.height) * sizeof(shaderio::PTReservoir);
	LOGI("ReSTIR_PT: createPassResources: reservoir pair (%llu B each, PTReservoir = %zu B, M1-B mCap = %d) + "
	     "staging\n",
	     (unsigned long long)reservoirBytes, sizeof(shaderio::PTReservoir), mCap);
	for (int i = 0; i < 2; ++i) {
		if (Application::allocator.createBuffer(reservoirBufs[i], reservoirBytes,
		        VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT,
		        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0) != VK_SUCCESS) {
			LOGE("ReSTIR_PT: reservoir buffer %d creation failed\n", i);
			return;
		}
	}
	if (Application::allocator.createBuffer(stagingBuf, reservoirBytes, VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
	        VMA_MEMORY_USAGE_AUTO_PREFER_HOST, VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT) != VK_SUCCESS) {
		LOGE("ReSTIR_PT: staging buffer creation failed\n");
		return;
	}
	if (stagingBuf.mapping) std::memset(stagingBuf.mapping, 0, size_t(reservoirBytes));
	firstVertexBytes = VkDeviceSize(size.width) * VkDeviceSize(size.height) * sizeof(shaderio::PTFirstVertex);
	LOGI("ReSTIR_PT: createPassResources: first-vertex pair (%llu B each, PTFirstVertex = %zu B)\n",
	     (unsigned long long)firstVertexBytes, sizeof(shaderio::PTFirstVertex));
	for (int i = 0; i < 2; ++i) {
		if (Application::allocator.createBuffer(firstVertexBufs[i], firstVertexBytes,
		        VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0)
		    != VK_SUCCESS) {
			LOGE("ReSTIR_PT: first-vertex buffer %d creation failed\n", i);
			return;
		}
	}
	LOGI("ReSTIR_PT: createPassResources: buffers created (staging mapping = %s)\n",
	     stagingBuf.mapping != nullptr ? "ok" : "null");

	nvvk::DescriptorBindings bindings;
	// set 1: binding 0 stays the TLAS (pathTracingCommon.slang hardcodes it); 1/2 are the M1-B ping-pong
	// pair (cur / prev).  Binding 3 was the removed debug channel and is intentionally absent.
	bindings.addBinding({ .binding = shaderio::ReSTIR_PTSet1BindingPoints::eTlas_ReSTIR_PT,
	                      .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
	                      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT });
	bindings.addBinding({ .binding = shaderio::ReSTIR_PTSet1BindingPoints::eReservoir_ReSTIR_PT,
	                      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	                      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT });
	bindings.addBinding({ .binding = shaderio::ReSTIR_PTSet1BindingPoints::eReservoirPrev_ReSTIR_PT,
	                      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	                      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT });
	bindings.addBinding({ .binding = shaderio::ReSTIR_PTSet1BindingPoints::eNeighborOffsets,
	                      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	                      .descriptorCount = 1,
	                      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT });
	// Step 1: the velocity G-buffer (RWTexture2D<float4> in temporal.slang).  It lives in set 1 on
	// purpose: set 0 is the PT base class' {textures, outImage} pack, which only the five compute
	// passes are allowed to reshape, and the velocity binding is declared by temporal.slang only.
	bindings.addBinding({ .binding = shaderio::ReSTIR_PTSet1BindingPoints::eVelocityImage,
	                      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
	                      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT });
	bindings.addBinding({ .binding = shaderio::ReSTIR_PTSet1BindingPoints::eFirstVertex_ReSTIR_PT,
	                      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	                      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT });
	bindings.addBinding({ .binding = shaderio::ReSTIR_PTSet1BindingPoints::eFirstVertexPrev_ReSTIR_PT,
	                      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	                      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT });
	// NOTE: getSet(0) on a default-constructed pack indexes an empty vector (UB -> access violation),
	// so the "not initialized yet" test must be getLayout().
	if (passDescPack.getLayout() == VK_NULL_HANDLE) {
		// Two parity sets of the same layout: set 0 = {cur A, prev B}, set 1 = {cur B, prev A}.
		const VkResult packResult = passDescPack.init(bindings, device, 2, 0, 0);
		LOGI("ReSTIR_PT: createPassResources: passDescPack.init = %d, layout = %p, sets = %zu\n",
		     int(packResult), (void*)passDescPack.getLayout(), passDescPack.getSets().size());
	}
	// F-3: the descriptors are written here, once.  asManager.asBuilder.tlas is final after the base
	// init() (updateTopLevelAS_nvvk early-returns while the scene has no dynamic instances), so no
	// per-frame descriptor update is needed.  TODO: if a dynamic AS rebuild is added, call
	// updatePassDescriptors() again after the rebuild (or ring-buffer the set).
	createNeighborOffsets();  // M2 table must exist before the descriptors reference it
	updatePassDescriptors();
	LOGI("ReSTIR_PT: reservoir pair %llu B each, first-vertex pair %llu B each, set1 = {0 = TLAS, 1 = cur, "
	     "2 = prev, 4 = neighbour offsets, 5 = velocity, 6 = first-vertex cur, 7 = first-vertex prev} x 2 "
	     "parity sets (written once, not per frame)\n",
	     (unsigned long long)reservoirBytes, (unsigned long long)firstVertexBytes);
}
void FzbRenderer::ReSTIR_PT::updatePassDescriptors() {
	// Called once from createPassResources() (init and the resize rebuild).  There is deliberately no
	// per-frame update: asManager.asBuilder.tlas is final after the base init() and the ping-pong pair
	// only flips which physical buffer is bound at set index 0 / 1.
	// TODO (dynamic AS rebuild): AccelerationStructure.cpp:281 (updateTopLevelAS_nvvk) early-returns for
	// scenes without dynamic instances, so the TLAS handle is stable today and one write is enough.
	// After a real TLAS rebuild both parity sets would hold a stale handle: this function must run
	// again (or the sets must be ring-buffered).
	if (passDescPack.getSets().size() < 2)
		return;
	const VkDevice device = Application::app->getDevice();
	nvvk::WriteSetContainer write{};
	for (uint32_t setIndex = 0; setIndex < 2; ++setIndex) {
		const uint32_t curIndex  = setIndex;        // even frames use set 0 (cur = A), odd frames set 1 (cur = B)
		const uint32_t prevIndex = 1u - setIndex;
		write.append(passDescPack.makeWrite(shaderio::ReSTIR_PTSet1BindingPoints::eTlas_ReSTIR_PT, setIndex, 0, 1),
		             asManager.asBuilder.tlas);
		const VkDescriptorBufferInfo curInfo{ reservoirBufs[curIndex].buffer, 0, VK_WHOLE_SIZE };
		write.append(
		    passDescPack.makeWrite(shaderio::ReSTIR_PTSet1BindingPoints::eReservoir_ReSTIR_PT, setIndex, 0, 1),
		    curInfo);
		const VkDescriptorBufferInfo prevInfo{ reservoirBufs[prevIndex].buffer, 0, VK_WHOLE_SIZE };
		write.append(
		    passDescPack.makeWrite(shaderio::ReSTIR_PTSet1BindingPoints::eReservoirPrev_ReSTIR_PT, setIndex, 0, 1),
		    prevInfo);
		const VkDescriptorBufferInfo fvCurInfo{ firstVertexBufs[curIndex].buffer, 0, VK_WHOLE_SIZE };
		write.append(
		    passDescPack.makeWrite(shaderio::ReSTIR_PTSet1BindingPoints::eFirstVertex_ReSTIR_PT, setIndex, 0, 1),
		    fvCurInfo);
		const VkDescriptorBufferInfo fvPrevInfo{ firstVertexBufs[prevIndex].buffer, 0, VK_WHOLE_SIZE };
		write.append(
		    passDescPack.makeWrite(shaderio::ReSTIR_PTSet1BindingPoints::eFirstVertexPrev_ReSTIR_PT, setIndex, 0, 1),
		    fvPrevInfo);
		const VkDescriptorBufferInfo nbInfo{ neighborOffsetBuf.buffer, 0, VK_WHOLE_SIZE };
		write.append(passDescPack.makeWrite(shaderio::ReSTIR_PTSet1BindingPoints::eNeighborOffsets, setIndex, 0, 1),
		             nbInfo);
		// Step 1: only valid once resize() has created the real-resolution velocity image.  At init
		// the image does not exist yet and the descriptor is left unwritten; resize() calls
		// updateVelocityDescriptor() which fills exactly this binding.
		if (velocityImage.descriptor.imageView != VK_NULL_HANDLE) {
			const VkDescriptorImageInfo velInfo{ VK_NULL_HANDLE, velocityImage.descriptor.imageView,
			                                     VK_IMAGE_LAYOUT_GENERAL };
			write.append(passDescPack.makeWrite(shaderio::ReSTIR_PTSet1BindingPoints::eVelocityImage, setIndex, 0, 1),
			             velInfo);
		}
	}
	vkUpdateDescriptorSets(device, write.size(), write.data(), 0, nullptr);
}
void FzbRenderer::ReSTIR_PT::updateVelocityDescriptor() {
	// Called from resize() right after the velocity image was (re)created: the pass descriptor sets
	// were written at init with the 1x1 image (or not at all), so only this binding is refreshed.
	if (passDescPack.getSets().size() < 2 || velocityImage.descriptor.imageView == VK_NULL_HANDLE)
		return;
	const VkDevice device = Application::app->getDevice();
	nvvk::WriteSetContainer write{};
	const VkDescriptorImageInfo velInfo{ VK_NULL_HANDLE, velocityImage.descriptor.imageView, VK_IMAGE_LAYOUT_GENERAL };
	for (uint32_t setIndex = 0; setIndex < 2; ++setIndex)
		write.append(passDescPack.makeWrite(shaderio::ReSTIR_PTSet1BindingPoints::eVelocityImage, setIndex, 0, 1),
		             velInfo);
	vkUpdateDescriptorSets(device, write.size(), write.data(), 0, nullptr);
}
void FzbRenderer::ReSTIR_PT::createVelocityResources(VkCommandBuffer cmd, VkExtent2D size) {
	if (size.width == 0 || size.height == 0)
		return;
	if (velocityImage.image != VK_NULL_HANDLE && velocityExtent.width == size.width
	    && velocityExtent.height == size.height)
		return;
	destroyVelocityResources();

	const VkImageViewCreateInfo viewInfo{ .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
	                                      .viewType = VK_IMAGE_VIEW_TYPE_2D,
	                                      .format = VK_FORMAT_R32G32B32A32_SFLOAT,
	                                      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
	VkImageCreateInfo imageInfo{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	imageInfo.imageType     = VK_IMAGE_TYPE_2D;
	imageInfo.format        = VK_FORMAT_R32G32B32A32_SFLOAT;
	imageInfo.extent        = { size.width, size.height, 1 };
	imageInfo.mipLevels     = 1;
	imageInfo.arrayLayers   = 1;
	imageInfo.samples       = VK_SAMPLE_COUNT_1_BIT;
	imageInfo.tiling        = VK_IMAGE_TILING_OPTIMAL;
	imageInfo.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	imageInfo.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
	imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	VkResult result = Application::allocator.createImage(velocityImage, imageInfo, viewInfo);
	if (result != VK_SUCCESS) {
		LOGE("ReSTIR_PT: velocity image creation failed (%d)\n", int(result));
		destroyVelocityResources();
		return;
	}

	VkImageViewCreateInfo depthViewInfo = viewInfo;
	depthViewInfo.format                = nvvk::findDepthFormat(Application::app->getPhysicalDevice());
	depthViewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
	VkImageCreateInfo depthInfo{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	depthInfo.imageType     = VK_IMAGE_TYPE_2D;
	depthInfo.format        = depthViewInfo.format;
	depthInfo.extent        = { size.width, size.height, 1 };
	depthInfo.mipLevels     = 1;
	depthInfo.arrayLayers   = 1;
	depthInfo.samples       = VK_SAMPLE_COUNT_1_BIT;
	depthInfo.tiling        = VK_IMAGE_TILING_OPTIMAL;
	depthInfo.usage         = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	depthInfo.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
	depthInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	result                  = Application::allocator.createImage(velocityDepthImage, depthInfo, depthViewInfo);
	if (result != VK_SUCCESS) {
		LOGE("ReSTIR_PT: velocity depth image creation failed (%d)\n", int(result));
		destroyVelocityResources();
		return;
	}

	// The velocity image alternates GENERAL (temporal storage read) <-> COLOR_ATTACHMENT_OPTIMAL
	// (raster write) every frame; start it in GENERAL.  The depth image stays a depth attachment for
	// the whole run (the raster pass clears it via VkRenderingAttachmentInfo loadOp = CLEAR).
	nvvk::cmdImageMemoryBarrier(cmd, { velocityImage.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL });
	nvvk::cmdImageMemoryBarrier(cmd, { velocityDepthImage.image, VK_IMAGE_LAYOUT_UNDEFINED,
	                                   VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
	                                   { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 } });
	velocityImage.descriptor.imageLayout      = VK_IMAGE_LAYOUT_GENERAL;
	velocityDepthImage.descriptor.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
	velocityExtent                            = size;
	LOGI("ReSTIR_PT: velocity G-buffer created %ux%u (RGBA32F storage+attachment, depth %d), "
	     "view = %p; descriptor refreshed after the pass sets exist\n",
	     size.width, size.height, int(depthViewInfo.format), (void*)velocityImage.descriptor.imageView);
	updateVelocityDescriptor();
}
void FzbRenderer::ReSTIR_PT::destroyVelocityResources() {
	if (velocityImage.image != VK_NULL_HANDLE) {
		LOGI("ReSTIR_PT: velocity G-buffer destroyed\n");
		Application::allocator.destroyImage(velocityImage);
	}
	if (velocityDepthImage.image != VK_NULL_HANDLE)
		Application::allocator.destroyImage(velocityDepthImage);
	velocityExtent = {};
}
void FzbRenderer::ReSTIR_PT::createVelocityPipeline() {
	const VkDevice device = Application::app->getDevice();
	if (staticDescPack.getLayout() == VK_NULL_HANDLE || passDescPack.getLayout() == VK_NULL_HANDLE) {
		LOGE("ReSTIR_PT: velocity pipeline skipped (set0 = %p, set1 = %p)\n", (void*)staticDescPack.getLayout(),
		     (void*)passDescPack.getLayout());
		velocityPassReady = false;
		return;
	}
	// Same shader-object route as ReSTIR_GI2::compileAndCreateShaders (:1591-1610): one Slang module
	// with vertexMain + fragmentMain, two VkShaderEXT objects linked by nextStage.
	const VkPushConstantRange pushRange{ VK_SHADER_STAGE_ALL, 0,
	                                     sizeof(shaderio::CreateGBufferPushConstant_ReSTIR_PT) };
	VkDescriptorSetLayout setLayouts[2] = { staticDescPack.getLayout(), passDescPack.getLayout() };
	VkShaderCreateInfoEXT shaderInfo{ VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT };
	shaderInfo.codeType              = VK_SHADER_CODE_TYPE_SPIRV_EXT;
	shaderInfo.setLayoutCount        = 2;
	shaderInfo.pSetLayouts           = setLayouts;
	shaderInfo.pushConstantRangeCount = 1;
	shaderInfo.pPushConstantRanges   = &pushRange;

	const std::filesystem::path path = std::filesystem::path(__FILE__).parent_path() / "shaders"
	                                   / "createGBuffers.slang";
	VkShaderModuleCreateInfo code = FzbRenderer::compileSlangShader(path, {});
	if (code.pCode == nullptr || code.codeSize == 0) {
		LOGE("ReSTIR_PT: createGBuffers.slang did not compile (see the Slang diagnostics above)\n");
		velocityPassReady = false;
		return;
	}

	vkDestroyShaderEXT(device, vertexShader_createGBuffer, nullptr);
	vertexShader_createGBuffer     = VK_NULL_HANDLE;
	shaderInfo.stage               = VK_SHADER_STAGE_VERTEX_BIT;
	shaderInfo.nextStage           = VK_SHADER_STAGE_FRAGMENT_BIT;
	shaderInfo.pName               = "vertexMain";
	shaderInfo.codeSize            = code.codeSize;
	shaderInfo.pCode               = code.pCode;
	VkResult result = vkCreateShadersEXT(device, 1U, &shaderInfo, nullptr, &vertexShader_createGBuffer);
	if (result != VK_SUCCESS) {
		LOGE("ReSTIR_PT: vkCreateShadersEXT(vertexMain) failed (%d)\n", int(result));
		vertexShader_createGBuffer = VK_NULL_HANDLE;
	}

	vkDestroyShaderEXT(device, fragmentShader_createGBuffer, nullptr);
	fragmentShader_createGBuffer = VK_NULL_HANDLE;
	shaderInfo.stage             = VK_SHADER_STAGE_FRAGMENT_BIT;
	shaderInfo.nextStage         = 0;
	shaderInfo.pName             = "fragmentMain";
	result                       = vkCreateShadersEXT(device, 1U, &shaderInfo, nullptr, &fragmentShader_createGBuffer);
	if (result != VK_SUCCESS) {
		LOGE("ReSTIR_PT: vkCreateShadersEXT(fragmentMain) failed (%d)\n", int(result));
		fragmentShader_createGBuffer = VK_NULL_HANDLE;
	}

	velocityPassReady = vertexShader_createGBuffer != VK_NULL_HANDLE && fragmentShader_createGBuffer != VK_NULL_HANDLE;
	LOGI("ReSTIR_PT: velocity raster shaders created (vertex = %p, fragment = %p, pushConstant = %zu B, "
	     "velocityPassReady = %d)\n",
	     (void*)vertexShader_createGBuffer, (void*)fragmentShader_createGBuffer,
	     sizeof(shaderio::CreateGBufferPushConstant_ReSTIR_PT), int(velocityPassReady));
}
void FzbRenderer::ReSTIR_PT::createGBuffersPass(VkCommandBuffer cmd) {
	if (!velocityPassReady || velocityImage.image == VK_NULL_HANDLE || velocityDepthImage.image == VK_NULL_HANDLE)
		return;
	const VkExtent2D extent = gBuffers.getSize();
	if (extent.width != velocityExtent.width || extent.height != velocityExtent.height)
		return;

	// GENERAL -> COLOR_ATTACHMENT_OPTIMAL (the previous frame's compute read is done: the barrier's
	// src stage covers COMPUTE/ALL_COMMANDS).  The raster pass then clears both attachments.
	nvvk::cmdImageMemoryBarrier(cmd, { velocityImage.image, VK_IMAGE_LAYOUT_GENERAL,
	                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL });

	VkRenderingAttachmentInfo colorAttachment = DEFAULT_VkRenderingAttachmentInfo;
	colorAttachment.clearValue                = { .color = { 0.0f, 0.0f, 0.0f, 1.0f } };
	colorAttachment.imageView                 = velocityImage.descriptor.imageView;
	VkRenderingAttachmentInfo depthAttachment = DEFAULT_VkRenderingAttachmentInfo;
	depthAttachment.imageView                 = velocityDepthImage.descriptor.imageView;
	depthAttachment.clearValue                = { .depthStencil = DEFAULT_VkClearDepthStencilValue };

	VkRenderingInfo renderingInfo = DEFAULT_VkRenderingInfo;
	renderingInfo.renderArea      = DEFAULT_VkRect2D(extent);
	renderingInfo.colorAttachmentCount = 1;
	renderingInfo.pColorAttachments    = &colorAttachment;
	renderingInfo.pDepthAttachment     = &depthAttachment;

	vkCmdBeginRendering(cmd, &renderingInfo);

	graphicsDynamicPipeline                       = nvvk::GraphicsPipelineState();
	graphicsDynamicPipeline.rasterizationState.cullMode          = VK_CULL_MODE_BACK_BIT;
	graphicsDynamicPipeline.depthStencilState.stencilTestEnable  = VK_FALSE;
	graphicsDynamicPipeline.cmdApplyAllStates(cmd);
	graphicsDynamicPipeline.cmdSetViewportAndScissor(cmd, extent);

	VkColorComponentFlags writeMask     = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT
	                                      | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
	VkBool32 blendEnable                = VK_FALSE;
	vkCmdSetColorWriteMaskEXT(cmd, 0, 1, &writeMask);
	vkCmdSetColorBlendEnableEXT(cmd, 0, 1, &blendEnable);
	vkCmdSetDepthTestEnable(cmd, VK_TRUE);
	graphicsDynamicPipeline.cmdBindShaders(cmd, { .vertex = vertexShader_createGBuffer,
	                                             .fragment = fragmentShader_createGBuffer });
	vkCmdSetVertexInputEXT(cmd, 0, nullptr, 0, nullptr);

	// vpMatrix_lastFrame = prev proj * prev view; per-instance prev local-to-world.  Same filling as
	// ReSTIR_GI2.cpp:2779-2803 (cameraInfo_lastFrame is refreshed by Scene::preRender()).
	shaderio::CreateGBufferPushConstant_ReSTIR_PT pc{};
	pc.vpMatrix_lastFrame = Application::sceneResource.cameraInfo_lastFrame.projMatrix
	                        * Application::sceneResource.cameraInfo_lastFrame.viewMatrix;
	pc.sceneInfoAddress = (shaderio::SceneInfo*)Application::sceneResource.bSceneInfo.address;
	for (size_t i = 0; i < Application::sceneResource.instances.size(); ++i) {
		pc.instanceIndex = int(i);

		const FzbRenderer::InstanceSet* instanceSet = nullptr;
		if (Application::sceneResource.periodInstanceIndexToInstanceSetIndex.count(i)) {
			const uint32_t instanceSetIndex =
			    Application::sceneResource.periodInstanceIndexToInstanceSetIndex.at(i);
			instanceSet = &Application::sceneResource.periodInstanceSets[instanceSetIndex];
		}
		else if (Application::sceneResource.staticInstanceIndexToInstanceSetIndex.count(i)) {
			const uint32_t instanceSetIndex =
			    Application::sceneResource.staticInstanceIndexToInstanceSetIndex.at(i);
			instanceSet = &Application::sceneResource.staticInstanceSets[instanceSetIndex];
		}
		pc.tansfromMatrix_lastFrame = instanceSet ? instanceSet->transform_lastTime
		                                          : Application::sceneResource.instances[i].transform;
		vkCmdPushConstants(cmd, passLayout, VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);

		const uint32_t meshIndex = Application::sceneResource.instances[i].meshIndex;
		const shaderio::Mesh& mesh = Application::sceneResource.meshes[meshIndex];
		const uint32_t bufferIndex = Application::sceneResource.getMeshBufferIndex(meshIndex);
		const nvvk::Buffer& v      = Application::sceneResource.bDatas[bufferIndex];
		vkCmdBindIndexBuffer(cmd, v.buffer, mesh.triMesh.indices.offset, VkIndexType(mesh.indexType));
		vkCmdDrawIndexed(cmd, mesh.triMesh.indices.count, 1, 0, 0, 0);
	}
	vkCmdEndRendering(cmd);

	// COLOR_ATTACHMENT_OUTPUT -> COMPUTE: the temporal pass reads the fresh velocity as a storage
	// image (barrier inferred from COLOR_ATTACHMENT_OPTIMAL -> GENERAL).
	nvvk::cmdImageMemoryBarrier(cmd, { velocityImage.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
	                                   VK_IMAGE_LAYOUT_GENERAL });
}
void FzbRenderer::ReSTIR_PT::destroyPassResources() {
	// Idempotent: clean() / destroyPasses() and the resize rebuild in render() all call this, and
	// nvvk::ResourceAllocator::destroyBuffer already resets the nvvk::Buffer it is given.
	for (int i = 0; i < 2; ++i) {
		if (reservoirBufs[i].buffer != VK_NULL_HANDLE) {
			LOGI("ReSTIR_PT: destroyPassResources: free reservoir[%d] (%llu B)\n", i,
			     (unsigned long long)reservoirBytes);
			Application::allocator.destroyBuffer(reservoirBufs[i]);
		}
	}
	for (int i = 0; i < 2; ++i) {
		if (firstVertexBufs[i].buffer != VK_NULL_HANDLE) {
			LOGI("ReSTIR_PT: destroyPassResources: free first-vertex[%d] (%llu B)\n", i,
			     (unsigned long long)firstVertexBytes);
			Application::allocator.destroyBuffer(firstVertexBufs[i]);
		}
	}
	if (stagingBuf.buffer != VK_NULL_HANDLE) {
		LOGI("ReSTIR_PT: destroyPassResources: free staging (%llu B)\n", (unsigned long long)reservoirBytes);
		Application::allocator.destroyBuffer(stagingBuf);
	}
	if (neighborOffsetBuf.buffer != VK_NULL_HANDLE) {
		LOGI("ReSTIR_PT: destroyPassResources: free neighbour offsets\n");
		Application::allocator.destroyBuffer(neighborOffsetBuf);
	}
	reservoirBytes = 0;
	firstVertexBytes = 0;
}
void FzbRenderer::ReSTIR_PT::destroyPasses() {
	const VkDevice device = Application::app->getDevice();
	// Step 1: the raster velocity pass owns two shader objects and its G-buffer images.
	if (vertexShader_createGBuffer != VK_NULL_HANDLE) {
		vkDestroyShaderEXT(device, vertexShader_createGBuffer, nullptr);
		vertexShader_createGBuffer = VK_NULL_HANDLE;
	}
	if (fragmentShader_createGBuffer != VK_NULL_HANDLE) {
		vkDestroyShaderEXT(device, fragmentShader_createGBuffer, nullptr);
		fragmentShader_createGBuffer = VK_NULL_HANDLE;
	}
	velocityPassReady = false;
	destroyVelocityResources();
	for (VkPipeline& pipeline : passPipelines) {
		if (pipeline != VK_NULL_HANDLE) {
			vkDestroyPipeline(device, pipeline, nullptr);
			pipeline = VK_NULL_HANDLE;
		}
	}
	if (passLayout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(device, passLayout, nullptr);
		passLayout = VK_NULL_HANDLE;
	}
	// Leak fix: reservoir/staging are VMA allocations that outlive the pipelines, and passDescPack
	// owns its own set1 layout/pool/set.  Free both here so allocator.deinit() has nothing to report.
	destroyPassResources();
	const bool hadPack = passDescPack.getLayout() != VK_NULL_HANDLE;
	passDescPack.deinit();
	passesReady = false;
	LOGI("ReSTIR_PT: destroyPasses done (passDescPack freed = %d, reservoirBytes = %llu)\n", int(hadPack),
		(unsigned long long)reservoirBytes);
}
//-----------------------------------------------------------------------------------------------------
void FzbRenderer::ReSTIR_PT::writeSnapshot(int frameNumber) {
	std::filesystem::path path =
		std::filesystem::path(nvutils::getExecutablePath()).replace_filename("restir_pt_snapshot.png");
	// X8: the save hook runs in preRender(), which is called before Application::onRender()'s
	// previous-frame wait (src/common/Application/Application.cpp:366-376), so the save frame's shade
	// and tonemap writes may still be in flight on the GPU.  A full idle is cheap here: the snapshot
	// is only produced on the single save frame.
	vkDeviceWaitIdle(Application::app->getDevice());
	LOGI("ReSTIR_PT: writeSnapshot begin %s (frame %d, %dx%d, gpu idle)\n", path.string().c_str(), frameNumber,
	     gBuffers.getSize().width, gBuffers.getSize().height);
	Application::app->saveImageToFile(gBuffers.getColorImage(eImgTonemapped), gBuffers.getSize(), path.string());
	std::error_code pngEc;
	const bool      pngExists = std::filesystem::exists(path, pngEc);
	const auto      pngBytes  = pngExists ? std::filesystem::file_size(path, pngEc) : 0ull;
	LOGI("ReSTIR_PT: writeSnapshot done %s (frame %d, %dx%d, exists = %d, %llu B)\n", path.string().c_str(),
	     frameNumber, gBuffers.getSize().width, gBuffers.getSize().height, int(pngExists),
	     (unsigned long long)pngBytes);
}
//-----------------------------------------------------------------------------------------------------
void FzbRenderer::ReSTIR_PT::uiRender() {
	PathTracingRenderer::uiRender();

	bool& UIModified = Application::UIModified;
	namespace PE = nvgui::PropertyEditor;

	if (ImGui::Begin("ReSTIR_PT")) {
		ImGui::TextDisabled("Frame: %d   temporalReuse = %d   spatialNeighbors = %d   mCap = %d",
							Application::frameIndex, temporalReuse, spatialNeighbors, mCap);

		if (ImGui::CollapsingHeader("Estimator", ImGuiTreeNodeFlags_DefaultOpen)) {
			UIModified |= ImGui::Combo("Mode", &mode, "0: f / p_source (no reservoir)\0" "1: f * W (reservoir)\0");
			PE::begin();
			UIModified |= PE::DragInt("SPP (PT)", &spp, 1, 1, 16);
			UIModified |= PE::DragInt("Seed Base", &seedBase, 1, 0, 1 << 20);
			UIModified |= PE::DragInt("Max Path Length", &maxPathLength, 1, 2, 8);
			PE::end();
			ImGui::TextDisabled("maxPathLength = segments (camera->x1 = 1); hops = %d, depth3 = %d",
								maxPathLength - 1, maxPathLength >= 3 ? 1 : 0);
		}

		if (ImGui::CollapsingHeader("Temporal Reuse", ImGuiTreeNodeFlags_DefaultOpen)) {
			bool temporalOn = temporalReuse != 0;
			if (ImGui::Checkbox("Temporal reuse", &temporalOn)) {
				temporalReuse = temporalOn ? 1 : 0;
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("OFF: the temporal pass does not merge the previous reservoir at all; "
								  "M stays 1 and weightSum is the canonical sample's only.");
			ImGui::BeginDisabled(temporalReuse == 0);
			PE::begin();
			UIModified |= PE::DragInt("M Cap", &mCap, 1, kPTMCapMin, kPTMCapMax);
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("M cap %d: M = min(1 + M_prev, mCap); temporal c = min(M_prev, mCap). "
								  "Changing it resets the temporal history.", mCap);
			PE::end();
			ImGui::EndDisabled();
		}

		if (ImGui::CollapsingHeader("Spatial Reuse", ImGuiTreeNodeFlags_DefaultOpen)) {
			bool spatialOn = spatialNeighbors > 0;
			if (ImGui::Checkbox("Spatial reuse", &spatialOn)) {
				if (spatialOn) {
					spatialNeighbors = std::clamp(spatialNeighborsBackup, 1, ReSTIR_PT_MaxSpatialNeighbors);
				} else {
					spatialNeighborsBackup = std::max(1, spatialNeighbors);
					spatialNeighbors = 0;
				}
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("OFF: spatialNeighbors = 0; the last non-zero count (%d) is restored on re-enable.",
								  spatialNeighborsBackup);
			ImGui::BeginDisabled(spatialNeighbors == 0);
			PE::begin();
			int neighbors = spatialNeighbors;
			if (PE::DragInt("Spatial Neighbors", &neighbors, 1, 0, ReSTIR_PT_MaxSpatialNeighbors)) {
				spatialNeighbors = std::clamp(neighbors, 0, ReSTIR_PT_MaxSpatialNeighbors);
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("k = number of neighbours in the defensive pairwise MIS (Eq 38).");
			int radius = spatialRadius;
			if (PE::DragInt("Spatial Radius (restart)", &radius, 1, 1, 127)) {
				spatialRadius = std::clamp(radius, 1, 127);
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("radius %d px; the neighbour offset table is baked at start-up, so a new "
								  "radius needs a restart.", spatialRadius);
			PE::end();
			bool visRay = visibility != 0;
			if (ImGui::Checkbox("Visibility ray (connection)", &visRay)) {
				visibility = visRay ? 1 : 0;
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("OFF = BIASED: the omitted connection shadow ray keeps f and p_hat positive on "
								  "occluded connections. Diagnostic only.");
			ImGui::EndDisabled();
		}

		if (ImGui::CollapsingHeader("Hybrid Shift / Visibility Reuse")) {
			bool hybrid = hybridShift != 0;
			if (ImGui::Checkbox("Hybrid shift (prefix replay + single reconnection)", &hybrid)) {
				hybridShift = hybrid ? 1 : 0;
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("OFF = legacy direction-identity (temporal) / reconnection (spatial).");
			ImGui::BeginDisabled(hybridShift == 0);
			bool dynamic = hybridDynamic != 0;
			if (ImGui::Checkbox("Dynamic suffix replay (temporal only)", &dynamic)) {
				hybridDynamic = dynamic ? 1 : 0;
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("Only the temporal pass replays the suffix; the spatial pass always reuses the "
								  "static suffix.");
			ImGui::EndDisabled();

			bool visReuseOn = visReuse != 0;
			if (ImGui::Checkbox("Visibility reuse A (biased)", &visReuseOn)) {
				visReuse = visReuseOn ? 1 : 0;
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("BIASED (Course Notes S8): reuses the temporal connection visibility bit. "
								  "The temporal pass refreshes it when the scene is dynamic.");
			ImGui::TextDisabled("sceneDynamic = %d (1 disables visibility reuse)", sceneDynamic);
		}

		if (ImGui::CollapsingHeader("Debug")) {
			PE::begin();
			UIModified |= PE::DragInt("Save Frame", &ptSaveFrame, 1, -1, 100000);
			PE::end();
			// No "Debug dump" checkbox: the 49-column dump was removed, so the only debugDump values
			// left are the ones read from xml/env (the field is kept for config compatibility).
			bool verboseOn = verbose != 0;
			if (ImGui::Checkbox("Verbose logging", &verboseOn)) {
				verbose = verboseOn ? 1 : 0;
				UIModified = true;
			}
			ImGui::TextDisabled("snapshot is written after 'Save Frame' (dump removed).");
		}

		// Unconditional clamps: they must run even when the owning header is collapsed.
		temporalReuse  = temporalReuse ? 1 : 0;
		spatialNeighbors = std::clamp(spatialNeighbors, 0, ReSTIR_PT_MaxSpatialNeighbors);
		spatialRadius  = std::clamp(spatialRadius, 1, 127);
		mCap           = std::clamp(mCap, kPTMCapMin, kPTMCapMax);
		maxPathLength  = std::clamp(maxPathLength, 2, 8);
		depth3         = maxPathLength >= 3 ? 1 : 0;
		seedBase       = std::clamp(seedBase, 0, 1 << 20);
		spp            = std::clamp(spp, 1, 16);
		mode           = std::clamp(mode, 0, 1);
		visReuse       = visReuse ? 1 : 0;
		hybridShift    = hybridShift ? 1 : 0;
		hybridDynamic  = hybridDynamic ? 1 : 0;
	}
	ImGui::End();

	if (UIModified)
		resetFrame();
}
