#include "ReSTIR_PT.h"

#include <common/Application/Application.h>
#include <common/Shader/Shader.h>

#include <imgui.h>
#include <nvgui/property_editor.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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
	// P0.5: the unified target helper's acceptance switch (report-only; the counters are logged at the
	// save frame by logM1AStats and are NOT a dump column -- the dump stays 49 columns wide).
	LOGI("ReSTIR_PT: env targetSelfcheck = %d (RESTIR_PT_TARGET_SELFCHECK; 1 = replay the selected sample "
	     "through evalPathTarget() and compare pHat, report-only)\n",
	     targetSelfcheck);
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
	compilePasses();
	LOGI("ReSTIR_PT::init: exit (passesReady = %d, passPipelines[1] = %s, [4] = %s)\n", int(passesReady),
	     passPipelines[1] != VK_NULL_HANDLE ? "ok" : "null", passPipelines[4] != VK_NULL_HANDLE ? "ok" : "null");
}

void FzbRenderer::ReSTIR_PT::clean() {
	destroyPasses();
	PathTracingRenderer::clean();
}

void FzbRenderer::ReSTIR_PT::compileAndCreateShaders() {
	PathTracingRenderer::compileAndCreateShaders();
	compilePasses();
}

// M2 neighbour table: a drop-in port of ReSTIR_GI2::createNeighborOffsets (R2 / plastic-number sequence,
// disk-clipped, scaled by <spatialRadius>, packed as int8 pairs, two per uint32).  The shader unpacks it in
// getNeighborOffset() (ReSTIR_PT_spatial.slang).  Duplicates are possible for small radii (a radius-20 disk
// has ~1250 integer positions), which only re-weights the selection, it does not bias it.
void FzbRenderer::ReSTIR_PT::createNeighborOffsets() {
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
	if (reservoirBufs[0].buffer != VK_NULL_HANDLE)
		return;
	const VkDevice device = Application::app->getDevice();
	const VkExtent2D size = gBuffers.getSize();
	LOGI("ReSTIR_PT: createPassResources enter (gBuffers = %ux%u)\n", size.width, size.height);
	reservoirBytes = VkDeviceSize(size.width) * VkDeviceSize(size.height) * sizeof(shaderio::PTReservoir);
	debugBytes     = VkDeviceSize(size.width) * VkDeviceSize(size.height) * sizeof(shaderio::PTDebugPixel);
	LOGI("ReSTIR_PT: createPassResources: reservoir pair (%llu B each, PTReservoir = %zu B, M1-B mCap = %d) + "
	     "staging + debug (%llu B)\n",
	     (unsigned long long)reservoirBytes, sizeof(shaderio::PTReservoir), mCap,
	     (unsigned long long)debugBytes);
	for (int i = 0; i < 2; ++i) {
		if (Application::allocator.createBuffer(reservoirBufs[i], reservoirBytes,
		        VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT,
		        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0) != VK_SUCCESS) {
			LOGE("ReSTIR_PT: reservoir buffer %d creation failed\n", i);
			return;
		}
	}
	if (Application::allocator.createBuffer(stagingBuf, reservoirBytes, VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
	        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
	        VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT) != VK_SUCCESS) {
		LOGE("ReSTIR_PT: staging buffer creation failed\n");
		return;
	}
	if (Application::allocator.createBuffer(debugBuf, debugBytes,
	        VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT,
	        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0) != VK_SUCCESS) {
		LOGE("ReSTIR_PT: debug buffer creation failed\n");
		return;
	}
	if (Application::allocator.createBuffer(debugStagingBuf, debugBytes, VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
	        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
	        VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT) != VK_SUCCESS) {
		LOGE("ReSTIR_PT: debug staging buffer creation failed\n");
		return;
	}
	if (stagingBuf.mapping)
		std::memset(stagingBuf.mapping, 0, size_t(reservoirBytes));
	if (debugStagingBuf.mapping)
		std::memset(debugStagingBuf.mapping, 0, size_t(debugBytes));
	LOGI("ReSTIR_PT: createPassResources: buffers created (staging mapping = %s, debug staging mapping = %s)\n",
	     stagingBuf.mapping != nullptr ? "ok" : "null", debugStagingBuf.mapping != nullptr ? "ok" : "null");

	nvvk::DescriptorBindings bindings;
	// set 1: binding 0 stays the TLAS (pathTracingCommon.slang hardcodes it); 1/2 are the M1-B ping-pong
	// pair (cur / prev) and 3 is the m_prev self-check channel.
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
	bindings.addBinding({ .binding = shaderio::ReSTIR_PTSet1BindingPoints::eDebug_ReSTIR_PT,
	                      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	                      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT });
	// Step 1: the velocity G-buffer (RWTexture2D<float4> in temporal.slang).  It lives in set 1 on
	// purpose: set 0 is the PT base class' {textures, outImage} pack, which only the five compute
	// passes are allowed to reshape, and the velocity binding is declared by temporal.slang only.
	bindings.addBinding({ .binding = shaderio::ReSTIR_PTSet1BindingPoints::eVelocityImage,
	                      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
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
	LOGI("ReSTIR_PT: reservoir pair %llu B each, set1 = {0 = TLAS, 1 = cur, 2 = prev, 3 = debug} x 2 parity "
	     "sets (written once, not per frame)\n",
	     (unsigned long long)reservoirBytes);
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
		const VkDescriptorBufferInfo nbInfo{ neighborOffsetBuf.buffer, 0, VK_WHOLE_SIZE };
		write.append(passDescPack.makeWrite(shaderio::ReSTIR_PTSet1BindingPoints::eNeighborOffsets, setIndex, 0, 1),
		             nbInfo);
		const VkDescriptorBufferInfo debugInfo{ debugBuf.buffer, 0, VK_WHOLE_SIZE };
		write.append(passDescPack.makeWrite(shaderio::ReSTIR_PTSet1BindingPoints::eDebug_ReSTIR_PT, setIndex, 0, 1),
		             debugInfo);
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
	if (stagingBuf.buffer != VK_NULL_HANDLE) {
		LOGI("ReSTIR_PT: destroyPassResources: free staging (%llu B)\n", (unsigned long long)reservoirBytes);
		Application::allocator.destroyBuffer(stagingBuf);
	}
	if (debugBuf.buffer != VK_NULL_HANDLE) {
		LOGI("ReSTIR_PT: destroyPassResources: free debug (%llu B)\n", (unsigned long long)debugBytes);
		Application::allocator.destroyBuffer(debugBuf);
	}
	if (debugStagingBuf.buffer != VK_NULL_HANDLE) {
		LOGI("ReSTIR_PT: destroyPassResources: free debug staging (%llu B)\n", (unsigned long long)debugBytes);
		Application::allocator.destroyBuffer(debugStagingBuf);
	}
	if (neighborOffsetBuf.buffer != VK_NULL_HANDLE) {
		LOGI("ReSTIR_PT: destroyPassResources: free neighbour offsets\n");
		Application::allocator.destroyBuffer(neighborOffsetBuf);
	}
	reservoirBytes = 0;
	debugBytes     = 0;
}

void FzbRenderer::ReSTIR_PT::writeDump(int frameNumber) {
	const VkDevice device = Application::app->getDevice();
	// The save frame dispatched into the parity buffer of that frameIndex (frameNumber here).
	const uint32_t parity = uint32_t(frameNumber) & 1u;
	// The dump must read the slot shade reads: the spatial output slot when the spatial pass ran,
	// otherwise the temporal slot.  Reading reservoirBufs[parity] unconditionally made every k-gate
	// number before 2026-12-09 measure the PRE-spatial reservoir (E-A: the image scales with the
	// spatial gain while the dump weightSum did not move at all).
	const uint32_t finalSlot = (spatialNeighbors > 0) ? (parity ^ 1u) : parity;
	const nvvk::Buffer& currentReservoir = reservoirBufs[finalSlot];
	if (currentReservoir.buffer == VK_NULL_HANDLE || stagingBuf.buffer == VK_NULL_HANDLE
	    || stagingBuf.mapping == nullptr || debugBuf.buffer == VK_NULL_HANDLE
	    || debugStagingBuf.mapping == nullptr || reservoirBytes == 0) {
		LOGE("ReSTIR_PT: writeDump skipped (reservoir = %d, staging = %d, mapping = %d, debug = %d, bytes = %llu)\n",
		     int(currentReservoir.buffer != VK_NULL_HANDLE), int(stagingBuf.buffer != VK_NULL_HANDLE),
		     int(stagingBuf.mapping != nullptr), int(debugBuf.buffer != VK_NULL_HANDLE),
		     (unsigned long long)reservoirBytes);
		return;
	}
	const VkExtent2D size = gBuffers.getSize();

	// Open the file before touching the GPU so every failure below has nothing to clean up.
	std::filesystem::path path =
		std::filesystem::path(nvutils::getExecutablePath()).replace_filename("restir_pt_debug.txt");
	std::ofstream file(path, std::ios::binary);
	if (!file.is_open()) {
		LOGE("ReSTIR_PT: could not open %s\n", path.string().c_str());
		return;
	}

	VkCommandBuffer cmd = Application::app->createTempCmdBuffer();
	// X6: the reservoir (initial) and the linear image (shade) were written by the save frame's compute
	// passes.  The previous submission's queue order is not an access/visibility guarantee, so this
	// temp command buffer starts with an explicit shader-write -> transfer-read barrier.
	const VkMemoryBarrier shaderToTransfer{ VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
	                                        VK_ACCESS_TRANSFER_READ_BIT };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
	                     &shaderToTransfer, 0, nullptr, 0, nullptr);
	const VkBufferMemoryBarrier reservoirBarrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
	                                              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
	                                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
	                                              currentReservoir.buffer, 0, VK_WHOLE_SIZE };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1,
	                     &reservoirBarrier, 0, nullptr);
	VkBufferCopy region{ 0, 0, reservoirBytes };
	vkCmdCopyBuffer(cmd, currentReservoir.buffer, stagingBuf.buffer, 1, &region);
	const VkBufferMemoryBarrier transferToHost{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
	                                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
	                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
	                                            stagingBuf.buffer, 0, VK_WHOLE_SIZE };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
	                     &transferToHost, 0, nullptr);
	// The debug channel is device-local (written by the save frame's temporal pass): copy it into its
	// host staging buffer with the same compute -> transfer -> host pattern as the reservoir.
	const VkBufferMemoryBarrier debugToTransfer{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
	                                             VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
	                                             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, debugBuf.buffer, 0,
	                                             VK_WHOLE_SIZE };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1,
	                     &debugToTransfer, 0, nullptr);
	const VkBufferCopy debugRegion{ 0, 0, debugBytes };
	vkCmdCopyBuffer(cmd, debugBuf.buffer, debugStagingBuf.buffer, 1, &debugRegion);
	const VkBufferMemoryBarrier debugToHost{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
	                                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
	                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
	                                         debugStagingBuf.buffer, 0, VK_WHOLE_SIZE };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
	                     &debugToHost, 0, nullptr);
	// Columns 12-14 must be the save frame's accumulated *linear* image (eImgRendered), not a single
	// sample's f*W: the M0 gate compares the 4096-frame mean against the closed form.  Same helper the
	// base PT_SAVE_LINEAR path uses (PathTracingRenderer.cpp:493-530).
	VkImage        linearImage       = VK_NULL_HANDLE;
	VkDeviceMemory linearImageMemory = VK_NULL_HANDLE;
	const VkResult linearResult      = nvvk::imageToLinear(cmd, device, Application::app->getPhysicalDevice(),
	                                                       gBuffers.getColorImage(eImgRendered), size, linearImage,
	                                                       linearImageMemory, VK_FORMAT_R32G32B32A32_SFLOAT);
	if (linearResult != VK_SUCCESS) {
		// F-6: imageToLinear can leave a created image behind when its own memory allocation fails;
		// the cleanup block below destroys whatever handle it did produce.
		LOGE("ReSTIR_PT: imageToLinear(eImgRendered) failed (%d); linear columns 12-14 will be 0\n",
		     int(linearResult));
	}
	Application::app->submitAndWaitTempCmdBuffer(cmd);

	// The debug staging copy is host visible but VMA may have picked non-coherent memory: after the GPU
	// has finished writing it, invalidate the mapped range before the host reads it.
	const VkResult invalidateResult = Application::allocator.invalidateBuffer(debugStagingBuf);
	if (invalidateResult != VK_SUCCESS)
		LOGE("ReSTIR_PT: invalidateBuffer(debug) failed (%d)\n", int(invalidateResult));

	const shaderio::PTReservoir* res = reinterpret_cast<const shaderio::PTReservoir*>(stagingBuf.mapping);

	const char* linearBase     = nullptr;
	size_t      linearRowPitch = 0;
	bool        linearMapped   = false;
	if (linearResult == VK_SUCCESS && linearImage != VK_NULL_HANDLE && linearImageMemory != VK_NULL_HANDLE) {
		VkImageSubresource  subResource{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
		VkSubresourceLayout layout{};
		vkGetImageSubresourceLayout(device, linearImage, &subResource, &layout);
		void* mapped = nullptr;
		if (vkMapMemory(device, linearImageMemory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS && mapped != nullptr) {
			linearBase     = reinterpret_cast<const char*>(mapped) + layout.offset;
			linearRowPitch = layout.rowPitch;
			linearMapped   = true;
		}
	}
	LOGI("ReSTIR_PT: dump linear readback (result = %d, mapped = %d, rowPitch = %zu)\n", int(linearResult),
	     int(linearMapped), linearRowPitch);

	file << frameNumber << ' ' << seedBase << ' ' << size.width << ' ' << size.height << " 49\n";
	// M1-B self check channel + M1-A acceptance/reprojection counters (see PTDebugPixel).
	const shaderio::PTDebugPixel* dbgPixels =
	    reinterpret_cast<const shaderio::PTDebugPixel*>(debugStagingBuf.mapping);
	uint64_t violations = 0;
	uint32_t maxDiffBits = 0;
	uint32_t mergedPixels = 0;
	uint32_t premiseMismatch = 0;
	uint32_t rcFlagsPixels = 0;   // S1a: pixels with pathFlags & hasSecond
	uint32_t rcVertexPixels = 0;  // S1a: pixels with a stored reconnection vertex
	float    mPrevMin = 3.0e38f;
	float    mPrevMax = 0.0f;
	std::vector<float> mPrevMerged;
	mPrevMerged.reserve(size_t(size.width) * size.height / 4);
	const float capExpected = float(mCap) / float(mCap + 1);
	char line[1536];  // 49 columns, worst case ~18 chars each + newline (883): 1024 was tight at 49
	for (uint32_t y = 0; y < size.height; ++y) {
		for (uint32_t x = 0; x < size.width; ++x) {
			const size_t pixelIndex = size_t(y) * size.width + x;
			const shaderio::PTReservoir& r = res[pixelIndex];
			const shaderio::PTDebugPixel& d = dbgPixels[pixelIndex];
			// S1a: the rc* block must only be non-zero for the "segment 3 hit the light" shape.
			if ((r.pathFlags & ReSTIR_PT_RcHasSecond) != 0u)
				++rcFlagsPixels;
			if (r.rcInstanceID != 0xFFFFFFFFu)
				++rcVertexPixels;
			// Columns: single source is build/logs/restir_pt/compare_energy.py (0-based, append only).
			// 0-1 x/y, 2-4 hitPos(x1), 5 matIdx(x1), 6-8 f(z), 9 W, 10 pHat, 11 hitCount,
			// 12-14 linearColor (save frame's accumulated linear image), 15 p_source, 16 m_prev,
			// 17 accept (M1-A: 1 iff the previous direction, re-traced from the current x1, hit an
			// emissive body with f_cur > 0; 0 when not attempted or the retrace failed).
			// 18 hit2 (depth3: 1 iff the save frame's canonical sample reached the second segment)
			// 19 J    (route B: the accepted candidate's shift Jacobian of the save frame; 0 = none)
			// 20 |omega| (length of the stored reused direction; must be 1 +- 1e-3 -- S4 check)
			// 21 m_c  (D1: canonical MIS share of the save frame; 1 = canonical full share, no merge)
			// 22 p_pc (D1: p_hat_prev(T^-1(y_c)), the previous-domain target of the canonical sample;
			//          0 = no merge / reverse shift undefined)
			// 23 wC    (Step 0 spatial: mCanonical * canonical.weightSum, the canonical term of the
			//          dumped spatial weightSum; 0 when the canonical reservoir is empty)
			// 24 sumWj (Step 0 spatial: sum of the candidate terms w_j of the same weightSum)
			// 25 Jsel  (Step 0 spatial: candJ of the selected candidate; 0 = canonical kept)
			// 26 wSel  (Step 0 spatial: w of the selected candidate; 0 = canonical kept)
			// 27 candPjSel (Step 0 spatial: candPj of the selection = neighbour pHat; 0 = canonical)
			// 28 candWSel  (Step 0 spatial: candW of the selection = nb.weightSum/nb.pHat; 0 = canonical)
			// 29 mC_spatial (Step 1: the SPATIAL pass's own mCanonical of the save frame; 1 = canonical
			//               full share -- 1 on the traceSurfacePT passthrough; NOT the temporal m_c above)
			// 30 pullNonZero (Step 1: accepted candidates whose p_hat_{<-j}(y_c) pull was > 0)
			// 31 accepted    (Step 1: accepted candidate count of the pixel, 0..k)
			// 32 pullSum     (Step 1: the m_c loop's pullSum, incl. the rejected slots' term 1)
			// 33 rcMatIdxDbg (J-forensics: previous.rcMatIdx of the static hybrid candidate; -1 = none)
			// 34 JcodeDbg    (the J the code actually used: Eq 52 for a connectable vertex, J = 1 for
			//                 the direction-identity class (rcId == 0xFF); rcJ only on the dynamic arm)
			// 35 Jeq52Dbg    (Eq 52 geometric J; 0 = degenerate / signed cosine <= 0 / no x_k)
			// 36 JpssDbg     (PSS pdf-ratio product; -1 = NOT AVAILABLE, the reservoir stores no
			//                 per-hop pdf product -- never a fabricated value)
			// ORACLE APPEND (37-48, 49-column writer): a self-contained record of the SELECTED
			// spatial candidate, all zero when Jsel == 0 (canonical kept):
			// 37 candPhatSel  the candPhat in mJ's denominator
			// 38 pjPullSel    = candPj/candJ, the pull-back the Eq 38 term uses
			// 39 candPjDump   = nb.pHat of the selection (the pulled-back target at its own sample)
			// 40 candWDump    = nb.weightSum/nb.pHat of the selection
			// 41 JselDump     = candJ of the selection (duplicate of col 25)
			// 42 mJSel        = m_j of the selection (Eq 38 pairwise share)
			// 43 wSelDump     = w of the selection (duplicate of col 26)
			// 44 techSel      = (nb.pathFlags >> 4) & 0xF: 0 = BSDF hit, 1 = NEE
			// 45 nbPHatSel    = nb.pHat (same quantity as col 39)
			// 46 nbPSourceSel = nb.pSource (temporal=0 => candW == 1/nbPSource)
			// 47 techMtSel    = candMt of the selection: the m_t the target used (1 = switch off)
			// 48 rcLightPdfSel= nb.rcLightPdf of the selection (copied light[0] pdf of the segment)
			// Cols 23-48 are per-frame diagnostics, not cumulative, and never enter any weight formula.
			// Cols 33-36 are written only by the STATIC temporal hybrid branch (hybridShift != 0 and
			// hybridDynamic == 0); every other run reports 0 there.
			const float W = r.pHat > 0.0f ? r.weightSum / r.pHat : 0.0f;
			float       linearR = 0.0f, linearG = 0.0f, linearB = 0.0f;
			if (linearBase != nullptr) {
				const float* linearPix =
				    reinterpret_cast<const float*>(linearBase + size_t(y) * linearRowPitch + size_t(x) * 16);
				linearR = linearPix[0];
				linearG = linearPix[1];
				linearB = linearPix[2];
			}
			violations += d.violations;
			maxDiffBits = std::max(maxDiffBits, d.maxDiffBits);
			mPrevMin    = std::min(mPrevMin, d.mPrev);
			mPrevMax    = std::max(mPrevMax, d.mPrev);
			if (d.merged != 0) {
				++mergedPixels;
				mPrevMerged.push_back(d.mPrev);
				const float stored = d.pPrevMapped;
				if (std::fabs(d.pHatCurPrev - stored) > 1e-6f * std::max(1.0f, std::fabs(stored)))
					++premiseMismatch;
			}
			std::snprintf(line, sizeof(line),
			              "%u %u %.9g %.9g %.9g %d %.9g %.9g %.9g %.9g %.9g %u %.9g %.9g %.9g %.9g %.9g %u %u %.9g %.9g "
			              "%.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g "
			              "%.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n", x, y,
			              r.hitPos.x, r.hitPos.y, r.hitPos.z, r.matIdx, r.radiance.x, r.radiance.y,
			              r.radiance.z, W, r.pHat, r.hitCount, linearR, linearG, linearB, r.pSource, d.mPrev,
			              d.acceptSave, d.hit2Save, __builtin_bit_cast(float, d.jSaveBits),
			              std::sqrt(double(r.omega.x * r.omega.x + r.omega.y * r.omega.y + r.omega.z * r.omega.z)),
			              d.mC, d.pPc, d.wC, d.sumWj, d.Jsel, d.wSel, d.candPjSel, d.candWSel,
			              d.mC_spatial, d.pullNonZero, d.acceptedCnt, d.pullSumDbg,
			              d.rcMatIdxDbg, d.JcodeDbg, d.Jeq52Dbg, d.JpssDbg,
			              d.candPhatSel, d.pjPullSel, d.candPjDump, d.candWDump, d.JselDump, d.mJSel,
			              d.wSelDump, d.techSel, d.nbPHatSel, d.nbPSourceSel, d.techMtSel,
			              d.rcLightPdfSel);
			file << line;
		}
	}
	file.close();
	if (linearMapped)
		vkUnmapMemory(device, linearImageMemory);
	if (linearImageMemory != VK_NULL_HANDLE)
		vkFreeMemory(device, linearImageMemory, nullptr);
	if (linearImage != VK_NULL_HANDLE)
		vkDestroyImage(device, linearImage, nullptr);
	float maxDiff = 0.0f;
	std::memcpy(&maxDiff, &maxDiffBits, sizeof(float));
	float    mPrevMedian = 0.0f;
	uint32_t atCap       = 0;
	if (!mPrevMerged.empty()) {
		const size_t mid = mPrevMerged.size() / 2;
		std::nth_element(mPrevMerged.begin(), mPrevMerged.begin() + mid, mPrevMerged.end());
		mPrevMedian = mPrevMerged[mid];
		for (float value : mPrevMerged)
			if (std::fabs(value - capExpected) < 1e-4f)
				++atCap;
	}
	// Under the test-only MIS_FORCE probe m_prev is overwritten after the check (:642-644), so the
	// self-check is off by design: print a DISABLED line instead of a summary that would grep as PASS.
	if (misForce != 0)
	{
		LOGI("ReSTIR_PT: m_prev selfcheck: DISABLED (RESTIR_PT_MIS_FORCE = %d)\n", misForce);
	}
	else
	{
		LOGI("ReSTIR_PT: m_prev selfcheck: violations = %llu, max|diff| = %.9g, pixels = %u, premise mismatches = "
		     "%u, mCap = %d\n",
		     (unsigned long long)violations, maxDiff, mergedPixels, premiseMismatch, mCap);
	}
	LOGI("ReSTIR_PT: m_prev distribution: median = %.9g, min = %.9g, max = %.9g, at cap = %.2f%%, c = "
	     "min(M_prev, %d)\n",
	     mPrevMedian, mPrevMin > 1.0e38f ? 0.0f : mPrevMin, mPrevMax,
	     mergedPixels ? 100.0f * float(atCap) / float(mergedPixels) : 0.0f, mCap);
	// MA1/MA4 lines: attempted (A) is the acceptance-rate denominator, never P.
	logM1AStats(dbgPixels, size.width, size.height);
	std::error_code dumpEc;
	const auto      dumpBytes = std::filesystem::file_size(path, dumpEc);
	LOGI("ReSTIR_PT: wrote %s (frame %d, %ux%u, cols = 49, %llu B on disk, linear = %d, ec=%d)\n",
	     path.string().c_str(), frameNumber, size.width, size.height, (unsigned long long)dumpBytes,
	     int(linearMapped), int(dumpEc.value()));
	// S1a schema write check: rcFlags/rcVertex may only be set on the "segment 3 hit the light" shape.
	LOGI("ReSTIR_PT: s1a rc write check: pathFlags_hasSecond=%u px, rcInstanceID_set=%u px\n", rcFlagsPixels,
	     rcVertexPixels);
}

// MA1 (acceptance) / MA4 (reprojection) counters, summed over the debug channel.  The "accept stats"
// line is machine readable on purpose (the verifier's M1-A gate parses its four integers) and is not
// gated by RESTIR_PT_VERBOSE: it is emitted once at the save frame by the dump or, with debugDump=0,
// by logM1AStatsOnly().  attempted (A) -- not receiver (P) -- is the acceptance-rate denominator.
void FzbRenderer::ReSTIR_PT::logM1AStats(const shaderio::PTDebugPixel* dbgPixels, uint32_t width,
                                         uint32_t height) {
	if (dbgPixels == nullptr) {
		LOGE("ReSTIR_PT: m1a stats skipped (debug channel not mapped)\n");
		return;
	}
	uint64_t receiverPixels = 0;  // P
	uint64_t reprojOkPixels = 0;  // R
	uint64_t attemptPixels = 0;   // A
	uint64_t hitPixels = 0;       // H
	uint64_t crossAttemptPixels = 0;
	uint64_t crossHitPixels = 0;
	uint64_t mergedPixels = 0;
	uint64_t receiverFrames = 0;
	uint64_t reprojOkFrames = 0;
	uint64_t reprojDegenerateFrames = 0;
	uint64_t reprojBoundsFrames = 0;
	uint64_t reprojNoPrevReceiverFrames = 0;
	uint64_t attemptFrames = 0;
	uint64_t hitFrames = 0;
	uint64_t candidateInvalidFrames = 0;
	uint64_t failBacksideFrames = 0;
	uint64_t failMissFrames = 0;
	uint64_t failNonEmissiveFrames = 0;
	uint64_t selectedFrames = 0;
	uint64_t hit2Pixels = 0;           // save-frame pixels whose canonical sample has a second segment
	uint64_t suffixAttemptFrames = 0;  // depth3: reused suffixes re-traced
	uint64_t suffixHitFrames = 0;      // depth3: reused suffixes whose new x3 was emissive
	uint64_t jEvalFrames = 0;          // route B: frames where J was evaluated
	uint64_t jRejectFrames = 0;        // route B: frames rejected by the [Jmin, Jmax] window (failJ)
	uint64_t fallbackFrames = 0;       // M1-A policy: empty cross source -> own history fallback
	uint64_t crossGuardFrames = 0;     // GUARD: cross-pixel temporal candidates discarded
	uint64_t rejDmin = 0, rejCos = 0, rejJ = 0, rejVis = 0, rejAlpha = 0, rejNoSuffix = 0;
	uint64_t rngOverflow = 0, quotaOverflow = 0;  // S0a (1): fixed-quota closed-loop failures
	uint64_t replayMismatch = 0, replayR1Mismatch = 0;  // S1b-1 self-check: mismatched pixels
	uint64_t failReplay = 0;                           // S1b-2: reconnection deferred to replay
	// P0.5 target self-check (RESTIR_PT_TARGET_SELFCHECK): replays and violations over the run.
	uint64_t targetChecks = 0;
	uint64_t targetFailures = 0;
	uint64_t conserveD3Checks = 0, conserveD3Failures = 0;  // static (w_k,L_k) reuse == replay, D = 3
	uint64_t conserveD4Checks = 0, conserveD4Failures = 0;  // ... D >= 4
	// RESTIR_PT_VISIBILITY_REUSE hit rate: run-cumulative per-pixel counts reduced here (no dump
	// column).  hits = static connection visibility rays SKIPPED, refreshes = the same ray traced.
	uint64_t visHits = 0, visRefreshes = 0;
	float    replayMaxErr = 0.0f;                       // S1b-1 self-check: max |replay - base|
	const size_t pixelCount = size_t(width) * size_t(height);
	for (size_t i = 0; i < pixelCount; ++i) {
		const shaderio::PTDebugPixel& d = dbgPixels[i];
		receiverPixels += d.receiverSave != 0 ? 1u : 0u;
		reprojOkPixels += d.reprojOkSave != 0 ? 1u : 0u;
		attemptPixels += d.attemptSave != 0 ? 1u : 0u;
		hitPixels += d.acceptSave != 0 ? 1u : 0u;
		crossAttemptPixels += d.crossAttemptSave != 0 ? 1u : 0u;
		crossHitPixels += d.crossHitSave != 0 ? 1u : 0u;
		mergedPixels += d.merged != 0 ? 1u : 0u;
		receiverFrames += d.receiverFrames;
		reprojOkFrames += d.reprojOkFrames;
		reprojDegenerateFrames += d.reprojFailDegenerateFrames;
		reprojBoundsFrames += d.reprojFailBoundsFrames;
		reprojNoPrevReceiverFrames += d.reprojFailNoPrevReceiverFrames;
		attemptFrames += d.attemptFrames;
		hitFrames += d.hitFrames;
		candidateInvalidFrames += d.candidateInvalidFrames;
		failBacksideFrames += d.failBacksideFrames;
		failMissFrames += d.failMissFrames;
		failNonEmissiveFrames += d.failNonEmissiveFrames;
		selectedFrames += d.selectedFrames;
		hit2Pixels += d.hit2Save != 0 ? 1u : 0u;
		suffixAttemptFrames += d.suffixAttemptFrames;
		suffixHitFrames += d.suffixHitFrames;
		jEvalFrames += d.jEvalFrames;
		jRejectFrames += d.jRejectFrames;
		fallbackFrames += d.fallbackFrames;
		crossGuardFrames += d.crossGuardFrames;
		rejDmin += d.rejDmin; rejCos += d.rejCos; rejJ += d.rejJ;
		rejVis += d.rejVis; rejAlpha += d.rejAlpha; rejNoSuffix += d.rejNoSuffix;
		rngOverflow += d.rngOverflow;
		quotaOverflow += d.quotaOverflow;
		replayMismatch += d.replayMismatch != 0 ? 1u : 0u;
		replayR1Mismatch += d.replayR1Mismatch != 0 ? 1u : 0u;
		failReplay += d.failReplay;
		targetChecks += d.targetCheckFrames;
		targetFailures += d.targetCheckFailFrames;
		conserveD3Checks += d.conserveD3Frames;
		conserveD3Failures += d.conserveD3FailFrames;
		conserveD4Checks += d.conserveD4Frames;
		conserveD4Failures += d.conserveD4FailFrames;
		visHits += uint64_t(d.visHits);          // floats: exact for any plausible per-pixel count
		visRefreshes += uint64_t(d.visMisses);
		{
			const uint32_t bits = d.replayMaxErrBits;
			float          err  = 0.0f;
			std::memcpy(&err, &bits, sizeof(float));
			replayMaxErr = std::max(replayMaxErr, err);
		}
	}
	const auto rate = [](uint64_t numerator, uint64_t denominator) {
		return denominator != 0 ? double(numerator) / double(denominator) : 0.0;
	};
	LOGI("ReSTIR_PT: m1a accept stats: attempted=%llu hit=%llu reproj_inbounds=%llu receiver=%llu\n",
	     (unsigned long long)attemptPixels, (unsigned long long)hitPixels, (unsigned long long)reprojOkPixels,
	     (unsigned long long)receiverPixels);
	LOGI("ReSTIR_PT: m1a accept split: self_attempted=%llu cross_attempted=%llu self_hit=%llu cross_hit=%llu "
	     "merged=%llu candidate_invalid=%llu fail_backside=%llu fail_miss=%llu fail_nonemissive=%llu "
	     "selected=%llu\n",
	     (unsigned long long)(attemptPixels - crossAttemptPixels), (unsigned long long)crossAttemptPixels,
	     (unsigned long long)(hitPixels - crossHitPixels), (unsigned long long)crossHitPixels,
	     (unsigned long long)mergedPixels, (unsigned long long)candidateInvalidFrames,
	     (unsigned long long)failBacksideFrames, (unsigned long long)failMissFrames,
	     (unsigned long long)failNonEmissiveFrames, (unsigned long long)selectedFrames);
	LOGI("ReSTIR_PT: m1a reprojection+acceptance run totals: receiver_frames=%llu "
	     "reproj_inbounds_frames=%llu fail_degenerate=%llu fail_bounds=%llu fail_no_prev_receiver=%llu "
	     "attempted_frames=%llu hit_frames=%llu acceptance=%.6f reprojection_success=%.6f\n",
	     (unsigned long long)receiverFrames, (unsigned long long)reprojOkFrames,
	     (unsigned long long)reprojDegenerateFrames, (unsigned long long)reprojBoundsFrames,
	     (unsigned long long)reprojNoPrevReceiverFrames, (unsigned long long)attemptFrames,
	     (unsigned long long)hitFrames, rate(hitFrames, attemptFrames), rate(reprojOkFrames, receiverFrames));
	// depth3 route A support observability: hit2 = the canonical sample reached a second segment (dump
	// col 18).  hit2 == 0 on a depth3 run means the second segment never fires -- fix the plumbing
	// before looking at any energy number (DEPTH3_CONTRACT §5.3).
	LOGI("ReSTIR_PT: save frame rates: acceptance=%.6f (hit/attempted), reprojection_success=%.6f "
	     "(inbounds/receiver), hit2=%.6f (second segment / receiver), suffix_hit2=%.6f (suffix re-trace "
	     "hit / suffix attempt), J_eval=%llu J_rejected=%llu J_reject_rate=%.6f, fallback=%llu "
	     "fallback_rate=%.6f (of receiver frames), cross_guard=%llu cross_guard_rate=%.6f\n",
	     rate(hitPixels, attemptPixels), rate(reprojOkPixels, receiverPixels), rate(hit2Pixels, receiverPixels),
	     rate(suffixHitFrames, suffixAttemptFrames), (unsigned long long)jEvalFrames,
	     (unsigned long long)jRejectFrames, rate(jRejectFrames, jEvalFrames),
	     (unsigned long long)fallbackFrames, rate(fallbackFrames, receiverFrames),
	     (unsigned long long)crossGuardFrames, rate(crossGuardFrames, receiverFrames));
	LOGI("ReSTIR_PT: spatial rejects (of %llu scored slots): dmin=%llu cos=%llu J=%llu vis=%llu "
	     "alpha=%llu noSuffix=%llu\n", (unsigned long long)jEvalFrames, (unsigned long long)rejDmin,
	     (unsigned long long)rejCos, (unsigned long long)rejJ, (unsigned long long)rejVis,
	     (unsigned long long)rejAlpha, (unsigned long long)rejNoSuffix);
	// S0a (1) gate: the fixed-quota closed loop must never fail.  rngOverflow = the read-back count
	// could not be resolved (> 8 draws); quotaOverflow = it exceeded ReSTIR_PT_SampleQuota (3).  Both
	// mean the hop's consumption is no longer fixed, i.e. replay is silently broken.
	LOGI("ReSTIR_PT: s0a quota fails: rngOverflow=%llu quotaOverflow=%llu (both must be 0)\n",
	     (unsigned long long)rngOverflow, (unsigned long long)quotaOverflow);
	// S1b-1 self-check: R2 (replay == base path) and R1 (two identical replays are bitwise equal).
	// All zeros when RESTIR_PT_REPLAY_CHECK=0 (the fields are initialised to 0 at frame 0).
	LOGI("ReSTIR_PT: s1b replay check: maxErr=%.6g mismatchedPixels=%llu r1MismatchPixels=%llu\n",
	     replayMaxErr, (unsigned long long)replayMismatch, (unsigned long long)replayR1Mismatch);
	// S1b-2: how often the k=2 reconnection was deferred to the replay fallback (d_min / delta lobe).
	LOGI("ReSTIR_PT: s1b reconnection: failReplay=%llu\n", (unsigned long long)failReplay);
	// P0.5 acceptance: the unified target helper must reproduce initialMain's own contribution from the
	// same receiver (identity shift), and the static (omega_k, L_k) reuse must equal a whole-path
	// replay (conservation).  All counts are run-cumulative and 0 when the switch is off.
	LOGI("ReSTIR_PT: target selfcheck: checks=%llu violations=%llu (RESTIR_PT_TARGET_SELFCHECK=%d, must be "
	     "0 violations; rel. tolerance 1e-5 on the contribution f/p_source)\n",
	     (unsigned long long)targetChecks, (unsigned long long)targetFailures, targetSelfcheck);
	LOGI("ReSTIR_PT: target conservation: D3 checks=%llu violations=%llu | D4 checks=%llu violations=%llu "	     "(static (omega_k,L_k) reuse vs whole-path replay; rel. tolerance 1e-5)\n",
	     (unsigned long long)conserveD3Checks, (unsigned long long)conserveD3Failures,
	     (unsigned long long)conserveD4Checks, (unsigned long long)conserveD4Failures);
	// RESTIR_PT_VISIBILITY_REUSE: one line, printed only when the (biased) option is on.  The counters
	// are run-cumulative and reduced at the save frame -- the same cadence as every other run-total
	// counter here; the debug channel is NOT read back every frame (that cost ~90 GB of PCIe traffic
	// over a 4096-frame run and is why this whole function runs once).
	if (visReuse == 1) {
		const double visHitRate = (visHits + visRefreshes) != 0
		                              ? double(visHits) / double(visHits + visRefreshes)
		                              : 0.0;
		LOGI("ReSTIR_PT: visibility reuse: hits = %llu, refreshes = %llu, hitRate = %.4f, sceneDynamic = %d\n",
		     (unsigned long long)visHits, (unsigned long long)visRefreshes, visHitRate, sceneDynamic);
	}
}

// debugDump=0 keeps the no-dump-file rule (SPEC X7) but the M1-A acceptance/reprojection counters are
// still reported once at the save frame of a temporal run, so the stats do not depend on the dump switch.
void FzbRenderer::ReSTIR_PT::logM1AStatsOnly(int frameNumber) {
	if (temporalReuse == 0 && targetSelfcheck == 0)
		return;  // no temporal dispatch and no target self-check: the counters are identically zero
	const VkDevice device = Application::app->getDevice();
	if (debugBuf.buffer == VK_NULL_HANDLE || debugStagingBuf.buffer == VK_NULL_HANDLE
	    || debugStagingBuf.mapping == nullptr || debugBytes == 0) {
		LOGE("ReSTIR_PT: m1a stats-only skipped (debug = %d, staging = %d, mapping = %d, bytes = %llu)\n",
		     int(debugBuf.buffer != VK_NULL_HANDLE), int(debugStagingBuf.buffer != VK_NULL_HANDLE),
		     int(debugStagingBuf.mapping != nullptr), (unsigned long long)debugBytes);
		return;
	}
	VkCommandBuffer cmd = Application::app->createTempCmdBuffer();
	const VkBufferMemoryBarrier toTransfer{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
	                                        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
	                                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, debugBuf.buffer,
	                                        0, VK_WHOLE_SIZE };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
	                     1, &toTransfer, 0, nullptr);
	const VkBufferCopy debugRegion{ 0, 0, debugBytes };
	vkCmdCopyBuffer(cmd, debugBuf.buffer, debugStagingBuf.buffer, 1, &debugRegion);
	const VkBufferMemoryBarrier toHost{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
	                                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
	                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
	                                    debugStagingBuf.buffer, 0, VK_WHOLE_SIZE };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &toHost,
	                     0, nullptr);
	Application::app->submitAndWaitTempCmdBuffer(cmd);
	const VkResult invalidateResult = Application::allocator.invalidateBuffer(debugStagingBuf);
	if (invalidateResult != VK_SUCCESS)
		LOGE("ReSTIR_PT: invalidateBuffer(debug, stats-only) failed (%d)\n", int(invalidateResult));
	LOGI("ReSTIR_PT: m1a stats only (debugDump=0, frame %d, no dump file written)\n", frameNumber);
	logM1AStats(reinterpret_cast<const shaderio::PTDebugPixel*>(debugStagingBuf.mapping),
	            gBuffers.getSize().width, gBuffers.getSize().height);
}

void FzbRenderer::ReSTIR_PT::compilePasses() {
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
	range.offset     = 0;
	range.size       = std::max(sizeof(shaderio::ReSTIR_PTPushConstant),
	                            sizeof(shaderio::CreateGBufferPushConstant_ReSTIR_PT));

	VkDescriptorSetLayout setLayouts[2] = { staticDescPack.getLayout(), passDescPack.getLayout() };
	VkPipelineLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	layoutInfo.setLayoutCount         = 2;
	layoutInfo.pSetLayouts            = setLayouts;
	layoutInfo.pushConstantRangeCount = 1;
	layoutInfo.pPushConstantRanges    = &range;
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
		info.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		info.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
		info.stage.module = module;
		info.stage.pName  = passes[i].entry;
		// S1d: every pass uses the two-set layout (set 0 = base pack, set 1 = reservoir).
		info.layout       = passLayout;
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
		LOGI("ReSTIR_PT: save hook at frameIndex = %d (ptSaveFrame = %d, debugDump = %d)\n",
		     Application::frameIndex, ptSaveFrame, debugDump);
		// X7: debugDump == 0 (the default) must have no dump side effect.  The "an all-zero dump is
		// still written" rule only applies to a run that explicitly sets DEBUG_DUMP=1.
		if (debugDump != 0) {
			writeDump(Application::frameIndex - 1);
			LOGI("ReSTIR_PT: dump step finished, snapshot next\n");
		}
		else {
			LOGI("ReSTIR_PT: dump skipped (debugDump=0)\n");
			logM1AStatsOnly(Application::frameIndex - 1);
		}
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
		const VkDeviceSize debugNeed = VkDeviceSize(s.width) * s.height * sizeof(shaderio::PTDebugPixel);
		if (need != reservoirBytes || debugNeed != debugBytes) {
			destroyPassResources();
			createPassResources();
		}
	}

	// Step 1: raster the velocity G-buffer of THIS frame *before* the initial pass.  The pass ends
	// with a COLOR_ATTACHMENT_OUTPUT -> COMPUTE barrier on the velocity image, so the temporal pass
	// (which reads it as a storage image) is ordered after the raster write.
	if (velocityPassReady)
		createGBuffersPass(cmd);

	// M0/M1-B: initial writes the canonical sample into the reservoir, temporal merges the previous
	// final reservoir, shade turns the final reservoir into outImage.  set 0 (textures + outImage) and
	// set 1 (TLAS + cur/prev/debug) are the descriptor chain the passes need.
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
		pc.screenWidth      = int(size.width);
		pc.screenHeight     = int(size.height);
		pc.frameIndex       = Application::frameIndex;
		pc.maxFrameCount    = maxFrames;
		pc.spp              = spp;
		pc.temporalReuse    = temporalReuse;
		pc.spatialNeighbors = spatialNeighbors;
		pc.seedBase         = seedBase;
		pc.mode             = mode;
		pc.mCap             = mCap;
		pc.reprojOffset     = reprojOffset;
		pc.forceInvalid     = forceInvalid;
		pc.forceEmptySrc    = forceEmptySrc;
		pc.visibility       = visibility;
		pc.depth3           = depth3;
		pc.maxPathLength    = maxPathLength;
		pc.rcLeScale        = rcLeScale;
		pc.rcMode           = rcMode;
		pc.rcJMode          = rcJMode;
		pc.allowCrossPixel  = allowCrossPixel;
		pc.spatialRadius    = spatialRadius;
		pc.spatialMis       = spatialMis;
		pc.replayCheck      = replayCheck;
		pc.misForce         = misForce;
		pc.mcReverse        = mcReverse;
		pc.emptySkip        = emptySkip;
		pc.targetSelfcheck  = targetSelfcheck;
		pc.padTarget        = 0;
		pc.hybridShift      = hybridShift;
		pc.hybridDynamic    = hybridDynamic;
		pc.visReuse         = visReuse;
		pc.padVisReuse      = 0;
		pc.sceneDynamic     = sceneDynamic;
		pc.padSceneDynamic  = 0;
		pc.spatialTechMis    = spatialTechMis;
		pc.padSpatialTechMis = 0;
		pc.sceneInfoAddress = (shaderio::SceneInfo*)Application::sceneResource.bSceneInfo.address;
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

		// M1-B self-check channel: the cumulative counters must start from 0.  The buffer is
		// device-local (a mapped host buffer written by every temporal frame cost ~90 GB of PCIe
		// traffic over a 4096-frame run), so clear it on the command buffer instead.
		if (Application::frameIndex == 0 && debugBuf.buffer != VK_NULL_HANDLE) {
			vkCmdFillBuffer(cmd, debugBuf.buffer, 0, debugBytes, 0u);
			const VkBufferMemoryBarrier fillToCompute{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
			                                           VK_ACCESS_TRANSFER_WRITE_BIT,
			                                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
			                                           VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
			                                           debugBuf.buffer, 0, VK_WHOLE_SIZE };
			vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
			                     nullptr, 1, &fillToCompute, 0, nullptr);
		}

		// F-3: set 1 is written once in createPassResources(); only the ping-pong parity selects which
		// physical reservoir buffer is bound as cur (even frames: set 0 A/B, odd frames: set 1 B/A).
		const uint32_t parity = uint32_t(Application::frameIndex) & 1u;
		VkDescriptorSet sets[2] = { staticDescPack.getSet(0), passDescPack.getSet(parity) };
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passLayout, 0, 2, sets, 0, nullptr);
		const uint32_t gx = (size.width + 15) / 16, gy = (size.height + 15) / 16;
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passPipelines[1]);  // initial
		vkCmdPushConstants(cmd, passLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
		vkCmdDispatch(cmd, gx, gy, 1);
		if (verbose != 0)
			LOGI("ReSTIR_PT: initial dispatched, pixel=%ux%u (groups %ux%u), frameIndex = %d\n", size.width,
			     size.height, gx, gy, Application::frameIndex);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

		// M1-B temporal merge: cur (canonical) + prev (last frame's final reservoir) -> cur, in place.
		// No dispatch at all when temporalReuse == 0, so the M0 output stays byte identical.
		if (temporalReuse != 0 && passPipelines[2] != VK_NULL_HANDLE) {
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passPipelines[2]);  // temporal
			vkCmdPushConstants(cmd, passLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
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
			vkCmdPushConstants(cmd, passLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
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
		vkCmdPushConstants(cmd, passLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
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

void FzbRenderer::ReSTIR_PT::writeSnapshot(int frameNumber) {
	std::filesystem::path path =
		std::filesystem::path(nvutils::getExecutablePath()).replace_filename("restir_pt_snapshot.png");
	// X8: the save hook runs in preRender(), which is called before Application::onRender()'s
	// previous-frame wait (src/common/Application/Application.cpp:366-376), so the save frame's shade
	// and tonemap writes may still be in flight on the GPU.  A full idle is cheap here: the dump and
	// the snapshot are only produced on the single save frame.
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
			bool dump = debugDump != 0;
			if (ImGui::Checkbox("Debug dump", &dump)) {
				debugDump = dump ? 1 : 0;
				UIModified = true;
			}
			bool verboseOn = verbose != 0;
			if (ImGui::Checkbox("Verbose logging", &verboseOn)) {
				verbose = verboseOn ? 1 : 0;
				UIModified = true;
			}
			ImGui::TextDisabled("snapshot / debug dump are written after 'Save Frame'.");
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
