#include "./ReSTIR_GI2.h"
#include <common/Application/Application.h>
#include <common/Shader/Shader.h>
#include <nvgui/property_editor.hpp>
#include <nvvk/compute_pipeline.hpp>
#include <nvvk/default_structs.hpp>
#include <nvvk/barriers.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <glm/glm.hpp>
#include <limits>
#include <vector>

using namespace FzbRenderer;

namespace {
// Default M_cap of the reservoir (SPEC 3.2 / GRIS 8.3).  M5b: M_cap is a runtime push constant now
// (pushConstant.mCap, <mCap> / RESTIR_GI2_MCAP); this is only the default, and it is also the value
// the debug self-check log expects when the user did not override it.
constexpr float kGIReservoirMCapDefault = 20.0f;
// M5b: allowed range of <mCap>.  M is a float sample count / confidence (exact far beyond 512) and the
// cap is at the same time the temporal memory length (~mCap frames), so 512 already spans the whole
// default <maxFrames> window; larger values would only add lag without changing the Talbot weight
// c/(1+c) by more than 0.2%.  1 is the smallest value that still means "trust one candidate".
constexpr int kGIReservoirMCapMin = 1;
constexpr int kGIReservoirMCapMax = 512;

// M5b: range of <seedBase> (paired-seed matrix experiment).  0 = the historical seed stream (every
// hash input exactly as before this parameter existed); 1<<20 keeps the multiply by the golden-ratio
// constant 0x9E3779B1u inside uint32 arithmetic without ever colliding with a neighbouring base for
// any realistic frame count (a run is a few thousand frames at most).
constexpr int kSeedBaseMin = 0;
constexpr int kSeedBaseMax = 1 << 20;

// M5b: parse a uint32 written either in decimal ("123") or in hex ("0x0000007B").  Returns false when
// the text holds no number at all (the caller then keeps its default); values that overflow 32 bits are
// saturated to 0xFFFFFFFF instead of wrapping, so a typo cannot silently enable a random subset.
bool parseUint32(const char* text, uint32_t& value) {
	if (text == nullptr)
		return false;
	char*        end = nullptr;
	const unsigned long long parsed = std::strtoull(text, &end, 0);
	if (end == text)
		return false;
	while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n')
		++end;
	if (*end != '\0')
		return false;
	value = (parsed > 0xFFFFFFFFull) ? 0xFFFFFFFFu : uint32_t(parsed);
	return true;
}

// Number of set bits of `mask` restricted to the lights that actually exist (bit i = scene light i).
// Phase B: the light count is SceneInfo.numLights, which Scene.cpp clamps to LIGHT_COUNT (2), so the
// shift below can never see a value >= 32; the guard is kept because the function is also called with
// the raw numLights from the log path.
int countAllowedLights(uint32_t mask, int lightCount) {
	if (lightCount <= 0)
		return 0;
	const uint32_t validBits = (lightCount >= 32) ? 0xFFFFFFFFu : ((1u << uint32_t(lightCount)) - 1u);
	uint32_t       bits = mask & validBits;
	int            count = 0;
	while (bits != 0u) {
		count += int(bits & 1u);
		bits >>= 1;
	}
	return count;
}

// Same parsing convention as the other renderers: <name value="..."/>, clamped to a legal range.
int readXmlInt(pugi::xml_node parent, const char* name, int fallback, int minimum, int maximum) {
	pugi::xml_node node = parent.child(name);
	if (!node)
		return fallback;
	const std::string text = node.attribute("value").value();
	if (text.empty())
		return fallback;
	return std::clamp(std::atoi(text.c_str()), minimum, maximum);
}

// Debug / automation hook. Empty values are ignored so exporting "" cannot silently change a setting.
void readEnvInt(const char* name, int& value, int minimum, int maximum) {
	const char* text = std::getenv(name);
	if (text == nullptr || text[0] == '\0')
		return;
	value = std::clamp(std::atoi(text), minimum, maximum);
}

// <saveFrame> / RESTIR_GI2_SAVE_FRAME accept either one frame index ("30", the historical form) or a
// comma separated list ("32,64,128,256,512") so that a single run can snapshot several frames of the
// same trajectory.  Semantics:
//   * tokens may be separated by commas and surrounded by whitespace, in any order, and may repeat;
//   * a token that is not a plain decimal integer is dropped, and all dropped tokens are reported by
//     one LOGW (never one line per token);
//   * every value is clamped to [-1, MAX_FRAME] and the -1 sentinel ("off", the historical default)
//     is dropped, so "30,-1" means "save frame 30";
//   * the result is sorted ascending and de-duplicated;
//   * an empty result (empty string, only "off", only invalid tokens) disables the hook, exactly like
//     the historical saveFrame == -1.
void parseFrameList(const std::string& text, std::vector<int>& out) {
	out.clear();
	if (text.empty())
		return;

	std::string invalid;
	std::size_t begin = 0;
	while (begin <= text.size()) {
		std::size_t end = text.find(',', begin);
		if (end == std::string::npos)
			end = text.size();
		std::string token = text.substr(begin, end - begin);
		begin = end + 1;

		const std::size_t firstNonSpace = token.find_first_not_of(" \t\r\n");
		if (firstNonSpace == std::string::npos)
			continue;  // empty token (leading / trailing / doubled comma): nothing to report
		const std::size_t lastNonSpace = token.find_last_not_of(" \t\r\n");
		token = token.substr(firstNonSpace, lastNonSpace - firstNonSpace + 1);

		char* parseEnd = nullptr;
		const long value = std::strtol(token.c_str(), &parseEnd, 10);
		if (parseEnd == token.c_str() || *parseEnd != '\0') {
			if (!invalid.empty())
				invalid += ", ";
			invalid += token;
			continue;
		}

		const int frame = int(std::clamp<long>(value, -1, MAX_FRAME));
		if (frame < 0)
			continue;  // -1 (or below, already clamped) is the "off" sentinel, not a frame to save
		out.push_back(frame);
	}

	if (!invalid.empty())
		LOGW("ReSTIR_GI2: <saveFrame> ignored invalid item(s): %s\n", invalid.c_str());

	std::sort(out.begin(), out.end());
	out.erase(std::unique(out.begin(), out.end()), out.end());
}

// M5a test hook: "<W>x<H>" (an "X" and a comma are accepted as well).  Returns false for anything the
// caller should report instead of silently using a wrong size.
bool parseExtent(const char* text, VkExtent2D& extent) {
	extent = { 0, 0 };
	if (text == nullptr)
		return false;
	char separator = '\0';
	int  width = 0;
	int  height = 0;
	if (std::sscanf(text, "%d%c%d", &width, &separator, &height) != 3)
		return false;
	if (separator != 'x' && separator != 'X' && separator != ',')
		return false;
	if (width <= 0 || height <= 0)
		return false;
	extent = { uint32_t(std::min(width, 16384)), uint32_t(std::min(height, 16384)) };
	return true;
}

// M4: CPU mirror of shiftJacobian() in shaders/ReSTIR_GI2.slang, used only by the start-up self check
// of the SPEC 5.4 decision order and of the SPEC 5.2 receiver roles.  It must stay line-by-line
// identical to the shader (same order, same thresholds, same sign convention); if the shader is
// changed, this copy has to follow, otherwise the self check silently certifies a different formula.
//   receiverTarget : x1^r, the *new* receiver (this pixel)
//   receiverSource : x1^q, the receiver the sample belongs to (neighbour / previous frame)
//   samplePos      : x2, the reservoir's sample point
//   sampleNormal   : n2, the reservoir's sample normal (the only normal used, SPEC V21)
float calculateJacobian(const glm::vec3& receiverTarget, const glm::vec3& receiverSource,
						const glm::vec3& samplePos, const glm::vec3& sampleNormal) {
	// 1) identity shift (SPEC 5.4 / F1): same world point -> exactly 1, before every degenerate guard.
	if (glm::distance(receiverTarget, receiverSource) <= 1e-5f) return 1.0f;

	const glm::vec3 vecTarget = receiverTarget - samplePos;
	const glm::vec3 vecSource = receiverSource - samplePos;
	const float     distTarget = glm::length(vecTarget);
	const float     distSource = glm::length(vecSource);

	// 2) degenerate distances.
	constexpr float kMinDistance = 1e-4f;
	if (!(distTarget > kMinDistance) || !(distSource > kMinDistance)) return 0.0f;

	// 3) the *signed* cosine rejects (SPEC 5.4: a back side connection gives p_hat = 0 => w = 0).
	const float cosTargetSigned = glm::dot(sampleNormal, vecTarget / distTarget);
	const float cosSourceSigned = glm::dot(sampleNormal, vecSource / distSource);
	if (!(cosTargetSigned > 1e-4f) || !(cosSourceSigned > 1e-4f)) return 0.0f;

	// 4) the ratio, with |cos| (SPEC 5.1/5.2; a no-op after step 3).
	const float cosTarget = std::fabs(cosTargetSigned);
	const float cosSource = std::fabs(cosSourceSigned);
	const float jacobian = (cosTarget * distSource * distSource) / (cosSource * distTarget * distTarget);
	if (!std::isfinite(jacobian) || !(jacobian > 0.0f)) return 0.0f;

	return jacobian;
}
}  // namespace

ReSTIR_GI2::ReSTIR_GI2(pugi::xml_node& rendererNode) {
	ptContext.setContextInfo();

	// The parameter block may come either wrapped in <ReSTIR_GI2> or flat inside <renderer>.
	pugi::xml_node block = rendererNode.child("ReSTIR_GI2");
	if (!block) block = rendererNode;

	// Defaults are valid without any xml node at all.
	pushConstant.spp        = readXmlInt(block, "spp", 1, 1, 16);
	maxFrames               = readXmlInt(block, "maxFrames", 512, 1, MAX_FRAME);
	pushConstant.mode       = readXmlInt(block, "mode", 1, 0, 1);
	// <saveFrame> may be a single value or a comma separated list; parsed below with the env override.
	// M4 follow-up: two *different* things share this name and must not share a flag.
	//   debugDumpUser  : what the user asked for (<debugDump> / RESTIR_GI2_DEBUG_DUMP).  Only this
	//                    decides whether a dump *file* is written.
	//   pushConstant.debugDump : the value the shader sees, i.e. debugDumpUser *or* "this frame is a
	//                    <saveFrame> entry whose J_t statistics need the buffer".  See preRender().
	debugDumpUser = readXmlInt(block, "debugDump", 0, 0, 1);
	// M1 only: image space frame accumulation.  M2 defaults to 0 because the reservoir itself is
	// reused across frames now, so a sliding average on top of it would count history twice (V8).
	pushConstant.accumulate = readXmlInt(block, "accumulate", 0, 0, 1);
	// Temporal reuse switch (default 1).  0 = the temporal pass does not merge the previous frame's
	// reservoir at all: M stays 1 and weightSum is the canonical sample's only.  Unlike
	// <maxFrames> = 1 this keeps the frame budget, and unlike mCap = 0 it does not touch M's semantics.
	pushConstant.temporalReuse = readXmlInt(block, "temporalReuse", 1, 0, 1);
	// 1 (M4 default) = the real shift Jacobian computed from the previous frame's G-buffer (SPEC
	// section 5); 0 = J_t = 1, the ReSTIR GI 2021 temporal stage of SPEC appendix A3.  M4 flips the
	// default (A3: "M4 翻成默认 1"), xml / RESTIR_GI2_TEMPORAL_JACOBIAN can still force 0 for the A/B.
	pushConstant.temporalJacobian = readXmlInt(block, "temporalJacobian", 1, 0, 1);

	// M3 spatial reuse (SPEC 4.1/4.2).  spatialNeighbors = k of the defensive pairwise MIS, i.e. how
	// many neighbour reservoirs one pixel merges per frame; spatialRadius is the pixel radius of the
	// offset table (it is baked into the table at init, so a change needs a restart);
	// spatialVisibility != 0 traces the x_v -> x_2 shadow ray (SPEC V19 / A4).
	// Default 0: correctness first (see the note on the push constant default in ReSTIR_GI2Shaderio.h
	// and "已知限制" #6 in README.md -- every k > 0 carries the known k-dependent bias).
	pushConstant.spatialNeighbors  = readXmlInt(block, "spatialNeighbors", 0, 0, ReSTIR_GI2_MaxSpatialNeighbors);
	pushConstant.spatialRadius     = readXmlInt(block, "spatialRadius", 20, 1, 127);
	pushConstant.spatialVisibility = readXmlInt(block, "spatialVisibility", 1, 0, 1);

	// Debug dump sampling stride: 32 = the historical ~900 point grid, 2 = 25% of the pixels,
	// 1 = every pixel (SPEC 3.6 wants the linear mean over >= 25% of the image).
	debugDumpStride = readXmlInt(block, "debugDumpStride", 32, 1, 64);

	// Scripted camera pan, a *test* hook for the temporal reprojection (not a product feature).
	// Default 0 = completely inert (no state is touched, not even the camera matrices).
	cameraPanPixels = readXmlInt(block, "cameraPanPixels", 0, 0, 4096);
	cameraPanFrames = readXmlInt(block, "cameraPanFrames", 8, 0, 4096);

	// M5a-2: per pass GPU timing (performance harness, default OFF -> no query pool, no query writes,
	// no per frame allocation).
	gpuTiming = readXmlInt(block, "gpuTiming", 0, 0, 1);

	// M5b: light selection histogram (observability, default OFF -> no atomic in evalNEE).  Read back
	// on every <saveFrame> frame.
	lightHistogram = readXmlInt(block, "lightHistogram", 0, 0, 1);

	// M5b: M_cap of the reservoir (SPEC 3.2).  Source priority: env RESTIR_GI2_MCAP > xml <mCap> >
	// default 20.  This is what the {20,40,80} matrix experiment varies; the value is only clamped, it
	// never changes any estimator formula.
	mCap = readXmlInt(block, "mCap", 20, kGIReservoirMCapMin, kGIReservoirMCapMax);
	readEnvInt("RESTIR_GI2_MCAP", mCap, kGIReservoirMCapMin, kGIReservoirMCapMax);
	mCap = std::clamp(mCap, kGIReservoirMCapMin, kGIReservoirMCapMax);

	// M5b: seed base of the paired-seed matrix experiment.  Source priority: env RESTIR_GI2_SEED_BASE
	// > xml <seedBase> > default 0.  It only shifts the xxhash32 input of initialMain and spatialMain
	// (see the two "M5b seed base" sites in ReSTIR_GI2.slang); 0 keeps the historical stream exactly.
	seedBase = readXmlInt(block, "seedBase", 0, kSeedBaseMin, kSeedBaseMax);
	readEnvInt("RESTIR_GI2_SEED_BASE", seedBase, kSeedBaseMin, kSeedBaseMax);
	seedBase = std::clamp(seedBase, kSeedBaseMin, kSeedBaseMax);

	// M5b debug switch: directOnly (skip the GI term, keep emissive + direct).  Default 0.
	directOnly = readXmlInt(block, "directOnly", 0, 0, 1);
	readEnvInt("RESTIR_GI2_DIRECT_ONLY", directOnly, 0, 1);

	// Phase A: x1 NEE switch, default 0.  Source priority: env RESTIR_GI2_NEE_X1 > xml <neeAtX1> >
	// default 0.  0 = the shipped BSDF-only direct light: the direct term is dropped (directLight = 0)
	// and the RNG is rolled back, while rule 1 is gated off so the BSDF sample at x2 covers the
	// declared lights.  1 = the pre-Phase-A behaviour (evalNEE at x1, rule 1 active).
	pushConstant.neeAtX1 = readXmlInt(block, "neeAtX1", 0, 0, 1);
	readEnvInt("RESTIR_GI2_NEE_X1", pushConstant.neeAtX1, 0, 1);
	// Phase D: rule 1 switch (Phase C: "x2 on a declared emitter -> radiance 0").  Source priority:
	// env RESTIR_GI2_ZERO_DECLARED_EMITTER_HIT > xml <zeroDeclaredEmitterHit> > default 1.  0 = x2
	// takes the material emissive of the declared emitter; paired with neeAtX1 = 0 that is the
	// genuine (unbiased, noisy) BSDF-only estimator.  Rules 2/3/4 are not affected.
	pushConstant.zeroDeclaredEmitterHit = readXmlInt(block, "zeroDeclaredEmitterHit", 1, 0, 1);
	readEnvInt("RESTIR_GI2_ZERO_DECLARED_EMITTER_HIT", pushConstant.zeroDeclaredEmitterHit, 0, 1);

	// Phase D follow-up (measurement only): per pixel spatial-pass MIS statistics.  Source priority:
	// env RESTIR_GI2_MIS_STATS > xml <misStats> > default 0.  It never changes a weight, a sample or
	// the random stream; it only makes spatialMain store its m_j / rejection bookkeeping.
	misStats = readXmlInt(block, "misStats", 0, 0, 1);
	readEnvInt("RESTIR_GI2_MIS_STATS", misStats, 0, 1);
	// Phase E (measurement only): 1 = the dump's lr/lg/lb columns carry the accumulated (converged)
	// linear color instead of the single frame value.  It changes the debug readback only.
	{
		int dumpAccum = 0;
		readEnvInt("RESTIR_GI2_DUMP_ACCUM", dumpAccum, 0, 1);
		pushConstant.dumpAccum = dumpAccum;
		if (dumpAccum != 0)
			LOGI("ReSTIR_GI2: dump lr/lg/lb = accumulated (converged) linear color (RESTIR_GI2_DUMP_ACCUM=1)\n");
	}

	// Phase B / B3: area light sampler self check.  Source priority: env RESTIR_GI2_AREA_SAMPLER >
	// xml <areaSampler> > 0.  0 = follow each light's XML <SphericalRectangleSample> attribute,
	// 1 = force the uniform area sampler, 2 = force the solid angle (spherical rectangle) sampler.
	// The two forced modes are the same estimator, so their converged means must agree.
	areaSampler = readXmlInt(block, "areaSampler", 0, 0, 2);
	readEnvInt("RESTIR_GI2_AREA_SAMPLER", areaSampler, 0, 2);
	areaSampler = std::clamp(areaSampler, 0, 2);

	// M5b debug switch: lightMask, bit i = let area light i take part in the NEE light selection.
	// Default 0xFFFFFFFF (every light), which makes the masked selection collapse to the identity.
	// Accepts decimal or "0x..." in the xml attribute and in RESTIR_GI2_LIGHT_MASK; an unparsable value
	// keeps the default and says so.
	lightMask = 0xFFFFFFFFu;
	if (pugi::xml_node node = block.child("lightMask")) {
		const std::string text = node.attribute("value").value();
		if (!text.empty() && !parseUint32(text.c_str(), lightMask))
			LOGW("ReSTIR_GI2: <lightMask value=\"%s\"> is not a number (decimal or 0x hex), using 0xFFFFFFFF\n",
				text.c_str());
	}
	if (const char* text = std::getenv("RESTIR_GI2_LIGHT_MASK"); text != nullptr && text[0] != '\0') {
		uint32_t parsed = lightMask;
		if (parseUint32(text, parsed))
			lightMask = parsed;
		else
			LOGW("ReSTIR_GI2: RESTIR_GI2_LIGHT_MASK = \"%s\" is not a number (decimal or 0x hex), using 0x%08X\n",
				text, lightMask);
	}

	// <saveFrame> / RESTIR_GI2_SAVE_FRAME: one frame index or a comma separated list (parseFrameList).
	// The env var wins over the xml and accepts the same syntax; it is the channel the multi frame
	// snapshot experiment uses.
	{
		std::vector<int> parsedSaveFrames;
		if (pugi::xml_node node = block.child("saveFrame")) {
			const std::string text = node.attribute("value").value();
			parseFrameList(text, parsedSaveFrames);
		}
		if (const char* text = std::getenv("RESTIR_GI2_SAVE_FRAME"); text != nullptr && text[0] != '\0')
			parseFrameList(text, parsedSaveFrames);

		saveFrames = parsedSaveFrames;
		saveFrame = saveFrames.empty() ? -1 : saveFrames.front();  // single value the UI shows
		pendingSaveFrames = saveFrames;
	}

	readEnvInt("RESTIR_GI2_DEBUG_DUMP", debugDumpUser, 0, 1);
	// Phase E (measurement only): write the dump file on a <saveFrame> even when <debugDump> is off.
	// The shader debug writes are already armed for that single frame by `statsArm`, so a 4096 frame
	// convergence run pays the debug cost on the dumped frame instead of every frame.
	readEnvInt("RESTIR_GI2_DUMP_AT_SAVE", debugDumpAtSave, 0, 1);
	readEnvInt("RESTIR_GI2_ACCUMULATE", pushConstant.accumulate, 0, 1);
	readEnvInt("RESTIR_GI2_TEMPORAL_JACOBIAN", pushConstant.temporalJacobian, 0, 1);
	readEnvInt("RESTIR_GI2_TEMPORAL_REUSE", pushConstant.temporalReuse, 0, 1);
	readEnvInt("RESTIR_GI2_CAMERA_PAN", cameraPanPixels, 0, 4096);
	readEnvInt("RESTIR_GI2_CAMERA_PAN_FRAMES", cameraPanFrames, 0, 4096);
	readEnvInt("RESTIR_GI2_DEBUG_DUMP_STRIDE", debugDumpStride, 1, 64);
	readEnvInt("RESTIR_GI2_SPATIAL_NEIGHBORS", pushConstant.spatialNeighbors, 0, ReSTIR_GI2_MaxSpatialNeighbors);
	// Restore point of the "Spatial reuse" checkbox: the parsed non-zero count, else 4.
	spatialNeighborsBackup = (pushConstant.spatialNeighbors > 0) ? pushConstant.spatialNeighbors : 4;
	// The radius is baked into the offset table at init(), so this only takes effect on a fresh run.
	readEnvInt("RESTIR_GI2_SPATIAL_RADIUS", pushConstant.spatialRadius, 1, 127);
	readEnvInt("RESTIR_GI2_SPATIAL_VISIBILITY", pushConstant.spatialVisibility, 0, 1);
	// B1/B2/B3 bisection (diagnostic only, default 0; see build/logs/restir_gi2/VERIFY_bisect.md).
	readEnvInt("RESTIR_GI2_DIAG_SELF_NEIGHBOR", pushConstant.diagSelfNeighbor, 0, 1);
	readEnvInt("RESTIR_GI2_DIAG_FORCE_JACOBIAN_ONE", pushConstant.diagForceJacobianOne, 0, 1);
	readEnvInt("RESTIR_GI2_DIAG_FORCE_W_OWN", pushConstant.diagForceWOwn, 0, 1);
	// B4 bisection (diagnostic only, default 0): candidate uses the canonical's (1/p_source, p_hat) pair.
	readEnvInt("RESTIR_GI2_DIAG_FORCE_PAIR_OWN", pushConstant.diagForcePairOwn, 0, 1);
	// M5a-2: per pass timing switch (default 0 = off).
	readEnvInt("RESTIR_GI2_GPU_TIMING", gpuTiming, 0, 1);
	// M5b: light selection histogram switch (default 0 = off).
	readEnvInt("RESTIR_GI2_LIGHT_HISTOGRAM", lightHistogram, 0, 1);
	// Phase C acceptance: per frame direct / reservoir term statistics (default 0 = off).  It only
	// makes shadeMain store one float2 per pixel and the CPU sum it into one log line per frame; the
	// estimator, the samples and the random stream are untouched.
	readEnvInt("RESTIR_GI2_TERM_STATS", termStats, 0, 1);

	// M5a test hook: scripted resize (see applyScriptedResize()).  Both variables unset => the hook is
	// completely inert; a frame without a valid size is reported instead of doing something arbitrary.
	readEnvInt("RESTIR_GI2_RESIZE_AT_FRAME", resizeTestFrame, 0, MAX_FRAME);
	if (const char* text = std::getenv("RESTIR_GI2_RESIZE_SIZE"); text != nullptr && text[0] != '\0') {
		if (!parseExtent(text, resizeTestExtent))
			LOGW("ReSTIR_GI2: RESTIR_GI2_RESIZE_SIZE = \"%s\" is not <W>x<H>, the scripted resize stays off\n", text);
	}
	if (resizeTestFrame >= 0 && resizeTestExtent.width != 0)
		LOGI("ReSTIR_GI2: scripted resize armed: frame %d -> %ux%u (test hook, RESTIR_GI2_RESIZE_AT_FRAME / "
			 "RESTIR_GI2_RESIZE_SIZE)\n",
			resizeTestFrame, resizeTestExtent.width, resizeTestExtent.height);
	else if (resizeTestFrame >= 0)
		LOGW("ReSTIR_GI2: RESTIR_GI2_RESIZE_AT_FRAME = %d but RESTIR_GI2_RESIZE_SIZE is missing/invalid, "
			 "no scripted resize will happen\n",
			resizeTestFrame);

	pushConstant.maxFrameCount = maxFrames;
	// The shader value is recomputed every frame in preRender() (user setting | save frame arming).
	pushConstant.debugDump = debugDumpUser;

	LOGI("ReSTIR_GI2: spp = %d, maxFrames = %d, mode = %d, saveFrame = %d, debugDump = %d, accumulate = %d, temporalJacobian = %d\n",
		pushConstant.spp, maxFrames, pushConstant.mode, saveFrame, pushConstant.debugDump, pushConstant.accumulate,
		pushConstant.temporalJacobian);
	// M5b: the M_cap matrix experiment reads this line to prove which cap a run used.
	LOGI("ReSTIR_GI2: M cap = %d (range [%d, %d], env RESTIR_GI2_MCAP > xml <mCap> > default %g)\n", mCap,
		kGIReservoirMCapMin, kGIReservoirMCapMax, double(kGIReservoirMCapDefault));
	// M5b: the paired-seed matrix experiment reads this line to prove which seed base a run used.  A
	// non-zero value is a normal experimental setting, not a warning.
	LOGI("ReSTIR_GI2: seedBase = %d (range [%d, %d], env RESTIR_GI2_SEED_BASE > xml <seedBase> > default 0; "
		 "0 = the historical random stream)\n",
		seedBase, kSeedBaseMin, kSeedBaseMax);
	// M5b debug switches, parsed here; the required "allowed lights = a / n" part of the line needs the
	// light list, so it is completed once in createSourceData() (still start-up, before frame 0).
	LOGI("ReSTIR_GI2: directOnly = %d, lightMask = 0x%08X (env RESTIR_GI2_DIRECT_ONLY / RESTIR_GI2_LIGHT_MASK; "
		 "the allowed light count follows once the light list is built)\n",
		directOnly, lightMask);
	// Phase D: the two diagnostic switches.  Both default to 1, i.e. the certified Phase C behaviour.
	// Phase A: the shipped default is 0 (pure BSDF-sampled direct light, rule 1 gated off).
	// The wording is deliberately blunt: 0 drops the x1 direct term, the direct light is then carried
	// by the BSDF sample at x2.
	LOGI("ReSTIR_GI2: neeAtX1 = %d (env RESTIR_GI2_NEE_X1 > xml <neeAtX1> > default 0; 0 = the x1 NEE direct "
		 "term is dropped AND rule 1 is gated off, so the BSDF sample at x2 carries the direct light; "
		 "1 = pre-Phase-A behaviour)\n",
		pushConstant.neeAtX1);
	LOGI("ReSTIR_GI2: zeroDeclaredEmitterHit = %d (env RESTIR_GI2_ZERO_DECLARED_EMITTER_HIT > xml "
		 "<zeroDeclaredEmitterHit> > default 1; only active while neeAtX1 = 1)\n",
		pushConstant.zeroDeclaredEmitterHit);
	// B1/B2/B3/B4 bisection provenance: which diagnostic switch (at most one) this run used.
	LOGI("ReSTIR_GI2: diag switches: selfNeighbor=%d forceJ1=%d forceWOwn=%d forcePair=%d\n",
		 pushConstant.diagSelfNeighbor, pushConstant.diagForceJacobianOne, pushConstant.diagForceWOwn,
		 pushConstant.diagForcePairOwn);
	if (misStats != 0)
		LOGI("ReSTIR_GI2: MIS stats armed (RESTIR_GI2_MIS_STATS = 1): spatialMain stores m_j / rejection "
			 "bookkeeping per pixel and six 'mis stats' lines are logged per frame; the estimator and "
			 "the random stream are unchanged\n");
	if (mCap != int(kGIReservoirMCapDefault))
		LOGW("ReSTIR_GI2: M cap = %d differs from the certified default %g; the M2-M4 baselines were produced "
			 "with %g, so only compare runs that use the same cap\n",
			mCap, double(kGIReservoirMCapDefault), double(kGIReservoirMCapDefault));
	{
		// One line that states exactly what the multi frame hook is armed with, e.g.
		//   saveFrames = [32, 64, 128, 256, 512] (multi frame: snapshot / dump names get _f<N>)
		std::string joined;
		for (size_t i = 0; i < saveFrames.size(); ++i) {
			if (i != 0)
				joined += ", ";
			joined += std::to_string(saveFrames[i]);
		}
		LOGI("ReSTIR_GI2: saveFrames = [%s]%s\n", joined.c_str(),
			usesSaveFrameList() ? " (multi frame: snapshot / dump names get _f<N>)" : "");
	}
	LOGI("ReSTIR_GI2: spatial reuse = %d neighbours, radius = %d px, visibility ray = %d (%u offsets, int8 pairs)\n",
		pushConstant.spatialNeighbors, pushConstant.spatialRadius, pushConstant.spatialVisibility,
		(unsigned)ReSTIR_GI2_NeighborOffsetCount);
	if (gpuTiming != 0)
		LOGI("ReSTIR_GI2: M5a-2 per pass timing armed (%d warmup + %d measured frames, one shot; switch off by "
			 "default, <gpuTiming> / RESTIR_GI2_GPU_TIMING)\n",
			kTimingWarmupFrames, kTimingSampleFrames);
	if (termStats != 0)
		LOGI("ReSTIR_GI2: Phase C term stats armed (RESTIR_GI2_TERM_STATS = 1): shadeMain stores one float2 "
			 "per pixel (direct = emissive + NEE(x1), reservoir = f(z)*W) and one 'term stats' line is logged "
			 "per frame; the estimator and the random stream are unchanged\n");
	if (pushConstant.spatialVisibility == 0) {
		// SPEC V19 / appendix A4 (revised ruling): this mode is BIASED, not "unbiased with higher
		// variance".  Dropping the x_v -> x_2 ray drops the "blocked => f = 0 and p_hat = 0" pair, so an
		// occluded connection enters the merge with a positive weight: the estimate is too bright in
		// shadow (light leaks across shadow boundaries), i.e. V is systematically overestimated.
		// The target function p_hat is allowed to omit V; the integrand f is not.  In this renderer f
		// and p_hat share one BSDF evaluation behind the same visibleToSample() gate (initialMain and
		// spatialMain), so omitting the ray removes V from f as well -- that is the bias.
		// Do NOT judge this mode with MSE: vis = 0 often *lowers* the MSE (less variance, and the
		// missing visibility error can cancel the other approximations), which is not "closer to the
		// ground truth".  Use it as an A/B diagnostic only, never as an unbiased baseline.
		LOGW("ReSTIR_GI2: <spatialVisibility> = 0 -- the x_v -> x_2 shadow ray is OMITTED, this is BIASED: "
			 "an occluded connection keeps a positive f and p_hat (V is dropped from f too), so shadowed "
			 "regions get too bright (light leaks across shadow boundaries). f must not omit V; p_hat may. "
			 "A/B diagnostic only -- do not judge it with MSE, a lower MSE here is not a better image\n");
	}
	if (cameraPanPixels != 0)
		LOGI("ReSTIR_GI2: scripted camera pan = %d px/frame for %d frames (test hook, worldPerPixel at the orbit pivot)\n",
			cameraPanPixels, cameraPanFrames);
	if (pushConstant.spp != 1)
		LOGW("ReSTIR_GI2: spp = %d ignored, M1 always feeds 1 canonical sample per pixel\n", pushConstant.spp);
	// The warning keeps the M1 wording; a list warns about the last (largest) frame that falls outside
	// the window, because saveFrames is sorted ascending.
	if (maxFrames > 1 && !saveFrames.empty() && saveFrames.back() >= maxFrames)
		LOGW("ReSTIR_GI2: saveFrame = %d is beyond the <maxFrames> window (%d), the image is frozen after frame %d\n",
			saveFrames.back(), maxFrames, maxFrames - 1);
}
//--------------------------------------------------------------------------------------------
void ReSTIR_GI2::init() {
	runJacobianSelfCheck();

	createSourceData();
	createDescriptorSetLayout();
	createDescriptorSet();
	createPipelineLayout();
	compileAndCreateShaders();
	// M5a-2: the query pool only exists when the timing hook was switched on (<gpuTiming> /
	// RESTIR_GI2_GPU_TIMING); with the default 0 this call returns immediately.
	createTimingQueryPool();

	Renderer::init();
}
void ReSTIR_GI2::clean() {
	// Phase B: no areaLightsBuffer any more (the NEE light list lives in SceneInfo.lights[]).
	neighborOffsetBuffer.clean();
	// M5a: the ping pong pair (there is no third "spatial" buffer and no "_lastFrame" copy target).
	pixelDataBuffers[kPixelDataHistory].clean();
	pixelDataBuffers[kPixelDataWorkspace].clean();
	Application::allocator.destroyBuffer(debugBuffer);
	// M5b: the light selection histogram (created in createSourceData()).
	Application::allocator.destroyBuffer(lightHistogramBuffer);
	// Phase C: the per pixel term statistics buffer (created in resize()).
	Application::allocator.destroyBuffer(termStatsBuffer);
	// Phase D follow-up: the per pixel spatial MIS statistics buffer (created in resize()).
	Application::allocator.destroyBuffer(misStatsBuffer);
	// M5a-2: the timing query pool (VK_NULL_HANDLE when the hook is off).
	if (timingPool != VK_NULL_HANDLE) {
		vkDestroyQueryPool(Application::app->getDevice(), timingPool, nullptr);
		timingPool = VK_NULL_HANDLE;
	}

	VkDevice device = Application::app->getDevice();
	vkDestroyShaderEXT(device, vertexShader_createGBuffer, nullptr);
	vkDestroyShaderEXT(device, fragmentShader_createGBuffer, nullptr);
	vkDestroyShaderEXT(device, computeShader_initial, nullptr);
	vkDestroyShaderEXT(device, computeShader_temporal, nullptr);
	vkDestroyShaderEXT(device, computeShader_spatial, nullptr);
	vkDestroyShaderEXT(device, computeShader_shade, nullptr);

	PathTracingRenderer::clean();
}
void ReSTIR_GI2::uiRender() {
	bool& UIModified = Application::UIModified;

	namespace PE = nvgui::PropertyEditor;
	Application::viewportImage = gBuffers.getDescriptorSet((uint32_t)GBuffers_ReSTIR_GI2::eImgTonemapped);

	if (ImGui::Begin("ReSTIR_GI2")) {
		// M5b parameter panel.  The UI only *overrides* what the xml / env produced (every default below
		// is the same value the constructor reads), and every edit sets UIModified so it goes through the
		// existing requestReset() path: changing M_cap, the neighbourhood or the estimator invalidates
		// the temporal history (the stored M values were clamped with the old cap).
		//
		// Deliberately NOT exposed: d_min, alpha_min and biasCorrection.  Those are ReSTIR *PT* stage
		// parameters -- this renderer has no hybrid shift (so no d_min / alpha_min) and implements no
		// bias correction (the pairwise MIS of SPEC 4.2 already gives the partition of unity), so a
		// widget for them would be a lie.  They arrive with the PT stage.
		//
		// The CollapsingHeaders below are *grouping only*: they do NOT correspond to pass boundaries
		// (initial / temporal / spatial / shade all run every frame).  Collapsing one hides widgets,
		// never a pass.  Each PE::begin()/PE::end() pair stays inside one header so the two-column
		// PropertyEditor table never spans a header boundary.
		ImGui::TextDisabled("Frame: %d", pushConstant.frameIndex);
		PE::begin();
		UIModified |= PE::DragInt("spp", &pushConstant.spp, 1, 1, 16);
		PE::end();
		if (pushConstant.spp != 1)
			ImGui::TextDisabled("spp > 1 is ignored: this renderer always feeds 1 canonical sample per pixel");

		if (ImGui::CollapsingHeader("Estimator", ImGuiTreeNodeFlags_DefaultOpen)) {
			UIModified |= ImGui::Combo("Mode", &pushConstant.mode, "0: f / p_source (no reservoir)\0" "1: f * W (reservoir)\0");
			PE::begin();
			UIModified |= PE::DragInt("Seed Base", &seedBase, 1, kSeedBaseMin, kSeedBaseMax);
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("seed base %d: shifts xxhash32(pixel, frame) in initialMain + spatialMain; "
								  "changing it restarts the temporal history", seedBase);
			PE::end();
			// Phase A: the x1 NEE switch, default OFF.  "NEE at x1" OFF drops the directLight term and
			// gates rule 1 off, so the BSDF sample at x2 carries the direct light: this is the shipped
			// pure-BSDF-sampled direct light estimator.  ON restores the pre-Phase-A behaviour (x1 NEE
			// direct light + rule 1, i.e. the BSDF sample must not repeat the emitter).
			bool neeAtX1 = pushConstant.neeAtX1 != 0;
			if (ImGui::Checkbox("NEE at x1 (direct light)", &neeAtX1)) {
				pushConstant.neeAtX1 = neeAtX1 ? 1 : 0;
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("OFF (default): directLight = 0 and rule 1 is gated off -- the BSDF sample at x2 "
								  "carries the direct light (noisier, unbiased). ON: x1 NEE direct light + rule 1 zeroes "
								  "declared-emitter hits at x2 (pre-Phase-A behaviour).");
			bool zeroDeclaredEmitterHit = pushConstant.zeroDeclaredEmitterHit != 0;
			if (ImGui::Checkbox("Zero declared emitter hit at x2", &zeroDeclaredEmitterHit)) {
				pushConstant.zeroDeclaredEmitterHit = zeroDeclaredEmitterHit ? 1 : 0;
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("Only active while NEE at x1 is ON: OFF + NEE at x1 OFF = BSDF-only estimator "
								  "(unbiased, noisy); it must converge to the neeAtX1 = 1 image.");
			// Phase B: the NEE light list is the scene XML <light> array (SceneInfo.lights[]).
			const int sceneLightCount = int(std::min(Application::sceneResource.sceneInfo.numLights, LIGHT_COUNT));
			ImGui::TextDisabled("numLights: %d (LIGHT_COUNT = %d) / areaSampler: %d (0 = XML, 1 = area, 2 = solid angle)",
								sceneLightCount, LIGHT_COUNT, areaSampler);
		}

		if (ImGui::CollapsingHeader("Temporal Result", ImGuiTreeNodeFlags_DefaultOpen)) {
			bool temporalReuse = pushConstant.temporalReuse != 0;
			if (ImGui::Checkbox("Temporal reuse", &temporalReuse)) {
				pushConstant.temporalReuse = temporalReuse ? 1 : 0;
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("OFF: the temporal pass does not merge the previous frame's reservoir at all -- "
								  "M stays 1 and weightSum is the canonical sample's only.  This is NOT maxFrames = 1 "
								  "(that still merges one frame) and NOT mCap = 0 (that clamps M).");
			ImGui::BeginDisabled(pushConstant.temporalReuse == 0);
			PE::begin();
			UIModified |= PE::DragInt("Max Frames", &maxFrames);
			UIModified |= PE::DragInt("M Cap", &mCap, 1, kGIReservoirMCapMin, kGIReservoirMCapMax);
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("M cap %d: exit clamp M = min(M, mCap) + temporal c_prev = min(M_prev, mCap)", mCap);
			PE::end();
			bool temporalJacobian = pushConstant.temporalJacobian != 0;
			if (ImGui::Checkbox("Temporal Jacobian (J_t)", &temporalJacobian)) {
				pushConstant.temporalJacobian = temporalJacobian ? 1 : 0;
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("off: J_t = 1 (ReSTIR GI 2021 temporal stage); on: real shift Jacobian");
			bool accumulate = pushConstant.accumulate != 0;
			if (ImGui::Checkbox("Accumulate (M1 sliding average)", &accumulate)) {
				pushConstant.accumulate = accumulate ? 1 : 0;
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("interlocked with temporal reuse: preRender() forces it back to 0 while temporal "
								  "reuse is ON and maxFrames > 1 (V8: a sliding average on top of reservoir reuse "
								  "counts history twice).  With temporal reuse OFF it stays on; accumulate now: %d",
								  pushConstant.accumulate);
			ImGui::EndDisabled();
		}

		if (ImGui::CollapsingHeader("Spatial Reuse", ImGuiTreeNodeFlags_DefaultOpen)) {
			bool spatialEnabled = pushConstant.spatialNeighbors > 0;
			if (ImGui::Checkbox("Spatial reuse", &spatialEnabled)) {
				if (spatialEnabled) {
					pushConstant.spatialNeighbors = std::clamp(spatialNeighborsBackup, 1, ReSTIR_GI2_MaxSpatialNeighbors);
				} else {
					spatialNeighborsBackup = std::max(1, pushConstant.spatialNeighbors);
					pushConstant.spatialNeighbors = 0;
				}
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("OFF: spatialNeighbors = 0.  The last non-zero count (%d) is restored on re-enable.",
								  spatialNeighborsBackup);
			ImGui::BeginDisabled(pushConstant.spatialNeighbors == 0);
			PE::begin();
			// Spatial reuse: the neighbour count is a push constant, so it can be edited at runtime; the
			// offset table itself was baked with <spatialRadius> at start-up (restart to change it).
			int spatialNeighbors = pushConstant.spatialNeighbors;
			if (PE::DragInt("Spatial Neighbors", &spatialNeighbors, 1, 0, ReSTIR_GI2_MaxSpatialNeighbors)) {
				pushConstant.spatialNeighbors = std::clamp(spatialNeighbors, 0, ReSTIR_GI2_MaxSpatialNeighbors);
				UIModified = true;
			}
			int spatialRadius = pushConstant.spatialRadius;
			if (PE::DragInt("Spatial Radius (restart)", &spatialRadius, 1, 1, 127)) {
				// Informational only: the int8 offset table was generated with the start-up radius
				// (createNeighborOffsets), so the pixel radius only really changes after a restart.
				pushConstant.spatialRadius = std::clamp(spatialRadius, 1, 127);
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("radius %d px (the offset table is baked at start-up: a new radius needs a "
								  "restart), %u offsets", pushConstant.spatialRadius, (unsigned)ReSTIR_GI2_NeighborOffsetCount);
			PE::end();
			bool spatialVisibility = pushConstant.spatialVisibility != 0;
			if (ImGui::Checkbox("Spatial visibility ray (x_v -> x_2)", &spatialVisibility)) {
				pushConstant.spatialVisibility = spatialVisibility ? 1 : 0;
				UIModified = true;
			}
			if (ImGui::IsItemHovered())
				ImGui::SetTooltip("visibility OFF = BIASED: the omitted shadow ray keeps f and p_hat positive on "
								  "occluded connections => light leaks, too bright in shadow.  A/B diagnostic only, "
								  "do not judge with MSE.  visibility now: %d", pushConstant.spatialVisibility);
			ImGui::EndDisabled();
		}

		if (ImGui::CollapsingHeader("Debug")) {
			PE::begin();
			UIModified |= PE::DragInt("Debug Dump Stride", &debugDumpStride, 1, 1, 64);
			// The widget stays a single value editor; editing it replaces whatever <saveFrame> list the xml
			// or RESTIR_GI2_SAVE_FRAME produced (see applySingleSaveFrame).
			const bool saveFrameEdited = PE::DragInt("Save Frame", &saveFrame, 1, -1, MAX_FRAME);
			PE::end();
			if (saveFrameEdited) {
				UIModified = true;
				applySingleSaveFrame(saveFrame);
			}
			bool debugDump = debugDumpUser != 0;
			if (ImGui::Checkbox("Debug dump (W, p_source, M, pHat, m_i, linear color)", &debugDump)) {
				// The user setting owns the dump file; the shader flag is recomputed in preRender().
				debugDumpUser = debugDump ? 1 : 0;
				pushConstant.debugDump = debugDumpUser;
				UIModified = true;
			}
			ImGui::TextDisabled("snapshot / debug text are written after frame 'Save Frame'");
			if (usesSaveFrameList())
				ImGui::TextDisabled("multi frame list: %u frames left, names get _f<N>", (unsigned)pendingSaveFrames.size());
		}

		// Unconditional clamps: they must run even when the owning header is collapsed (DraggedInt alone
		// lets a value leave the range the xml parser enforces).
		maxFrames = std::clamp(maxFrames, 1, MAX_FRAME);
		mCap = std::clamp(mCap, kGIReservoirMCapMin, kGIReservoirMCapMax);
		seedBase = std::clamp(seedBase, kSeedBaseMin, kSeedBaseMax);
		pushConstant.spp = std::clamp(pushConstant.spp, 1, 16);
		debugDumpStride = std::clamp(debugDumpStride, 1, 64);
	}
	ImGui::End();

	// uiRender() runs *after* preRender() for the frame being recorded (nvapp order is
	// onPreRender -> onUIRender -> onRender), so calling resetFrame() here would zero
	// Application::frameIndex for the *next* frame while the current frame's pushConstant keeps the
	// old frameIndex and still merges the stale history.  Only set the flag: preRender() consumes it
	// before it assigns pushConstant.frameIndex, which is what actually drops the history.
	if (UIModified)
		requestReset();
}
void ReSTIR_GI2::resize(VkCommandBuffer cmd, const VkExtent2D& size) {
	NVVK_CHECK(gBuffers.update(cmd, size));
	// Every size below comes from the actual G-buffer size, never from a hard coded resolution.
	const VkExtent2D extent = gBuffers.getSize();

	// Clear the depth buffer the raster velocity pass renders into.
	{
		VkSamplerCreateInfo samplerInfo = DEFAULT_VkSamplerCreateInfo;
		samplerInfo.magFilter = VK_FILTER_NEAREST;
		samplerInfo.minFilter = VK_FILTER_NEAREST;
		samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
		Application::samplerPool.acquireSampler(gBuffers.m_res.gBufferDepth.descriptor.sampler, samplerInfo);

		const VkImageLayout layout{ VK_IMAGE_LAYOUT_GENERAL };
		VkImageMemoryBarrier2 barrier = nvvk::makeImageMemoryBarrier({ .image = gBuffers.m_res.gBufferDepth.image,
														.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
														.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
														.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS} });
		const VkDependencyInfo depInfo{ .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
									   .imageMemoryBarrierCount = 1,
									   .pImageMemoryBarriers = &barrier };

		vkCmdPipelineBarrier2(cmd, &depInfo);

		VkClearDepthStencilValue clearDepth = { 1.0f, 0 };
		VkImageSubresourceRange range = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
		vkCmdClearDepthStencilImage(cmd, gBuffers.m_res.gBufferDepth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			&clearDepth, 1, &range);

		barrier = nvvk::makeImageMemoryBarrier(
			{ .image = gBuffers.m_res.gBufferDepth.image, .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.newLayout = layout, .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS} });
		gBuffers.m_res.gBufferDepth.descriptor.imageLayout = layout;
		vkCmdPipelineBarrier2(cmd, &depInfo);
	}

	const VkDeviceSize pixelCount = VkDeviceSize(extent.width) * VkDeviceSize(extent.height);

	// M5a: two buffers instead of three.  Frame picture (Phase A, one pass per line):
	//   initialMain  : H -> W                 (this frame's canonical candidate only)
	//   temporalMain : W[own] + H -> W[own]   (temporal merge, in place on the own pixel)
	//   spatialMain  : W -> H                 (final reservoir; also what shadeMain reads)
	//   shadeMain    : H
	// The old third buffer (pixelDataBuffer_spatial) and the end of frame copy that published it are
	// gone: H *is* the published history, because nothing writes it after shadeMain read it and
	// before the next frame.
	pixelDataBuffers[kPixelDataHistory].clean();
	pixelDataBuffers[kPixelDataHistory].init({
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = sizeof(shaderio::PixelData_ReSTIR_GI2) * pixelCount,
		.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		});

	pixelDataBuffers[kPixelDataWorkspace].clean();
	pixelDataBuffers[kPixelDataWorkspace].init({
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = sizeof(shaderio::PixelData_ReSTIR_GI2) * pixelCount,
		.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		});

	// The M1 frame accumulation lives in PixelData.accum / sampleCount, so a freshly allocated
	// buffer would otherwise accumulate into undefined memory (resize also calls resetFrame()).
	// Both buffers are zeroed, which is also what makes the first frame after a resize safe: the
	// temporal merge is gated by frameIndex > 0, and even when it does run the history holds a
	// defined all zero PixelData (materialIndex 0 but normal 0 => rejected by IsValidNeighbor).
	{
		const VkDeviceSize pixelBytes = VkDeviceSize(sizeof(shaderio::PixelData_ReSTIR_GI2)) * pixelCount;
		vkCmdFillBuffer(cmd, pixelDataBuffers[kPixelDataHistory].buffer.buffer, 0, pixelBytes, 0);
		vkCmdFillBuffer(cmd, pixelDataBuffers[kPixelDataWorkspace].buffer.buffer, 0, pixelBytes, 0);
		nvvk::cmdBufferMemoryBarrier(cmd, { pixelDataBuffers[kPixelDataHistory].buffer.buffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
											VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT });
		nvvk::cmdBufferMemoryBarrier(cmd, { pixelDataBuffers[kPixelDataWorkspace].buffer.buffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
											VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT });
	}

	// M5a: the roles are fixed and the history buffer was just zeroed, so the per-frame index state is
	// reset here (a parity scheme would flip it instead) and the debug tracking is invalidated.
	historyBufferIndex   = kPixelDataHistory;
	workspaceBufferIndex = kPixelDataWorkspace;
	debugShadeInputIndex  = -1;
	debugShadeInputBuffer = VK_NULL_HANDLE;

	createDebugBuffer(extent);
	// Phase C: the per pixel term statistics buffer (one 8 byte dummy element when the switch is off).
	createTermStatsBuffer(extent);
	// Phase D follow-up: the per pixel spatial MIS statistics buffer (one 48 byte dummy when off).
	createMisStatsBuffer(extent);

	nvvk::WriteSetContainer write{};
	write.append(staticDescPack.makeWrite(shaderio::StaticSetBindingPoints_PT::eOutImage_PT, 0, 0, 1),
		gBuffers.getColorImageView((uint32_t)GBuffers_ReSTIR_GI2::eImgRendered), VK_IMAGE_LAYOUT_GENERAL);
	// M5a: one descriptor array of two storage buffers, element 0 = H, element 1 = W.  The shader
	// indexes it with the push constant, so both elements always have to be bound.
	write.append(staticDescPack.makeWrite((uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::ePixelData, 0, 0, 1),
		pixelDataBuffers[kPixelDataHistory].buffer);
	write.append(staticDescPack.makeWrite((uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::ePixelData, 0, 1, 1),
		pixelDataBuffers[kPixelDataWorkspace].buffer);
	write.append(staticDescPack.makeWrite((uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::eVelocityImage, 0, 0, 1),
		gBuffers.getColorImageView((uint32_t)GBuffers_ReSTIR_GI2::eVelocity), VK_IMAGE_LAYOUT_GENERAL);
	if (debugBuffer.buffer != VK_NULL_HANDLE) {
		write.append(staticDescPack.makeWrite((uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::eDebugBuffer, 0, 0, 1),
			debugBuffer);
	}
	// Phase C: term statistics buffer.  Resolution dependent, so it is bound here; it always holds a
	// valid buffer (the dummy when the switch is off) because the shader declares the binding.
	if (termStatsBuffer.buffer != VK_NULL_HANDLE) {
		write.append(staticDescPack.makeWrite((uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::eTermStats, 0, 0, 1),
			termStatsBuffer);
	}
	// Phase D follow-up: the per pixel spatial MIS statistics buffer (same rule: always bound).
	if (misStatsBuffer.buffer != VK_NULL_HANDLE) {
		write.append(staticDescPack.makeWrite(
			(uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::eMisStats, 0, 0, 1), misStatsBuffer);
	}

	vkUpdateDescriptorSets(Application::app->getDevice(), write.size(), write.data(), 0, nullptr);

	pushConstant.screenSize = { extent.width, extent.height };
	pushConstant.inputBufferIndex  = historyBufferIndex;
	pushConstant.outputBufferIndex = workspaceBufferIndex;

	logPixelDataMemory(extent);

	resetFrame();
}
void ReSTIR_GI2::preRender() {
	Scene& scene = Application::sceneResource;
	if (scene.cameraChange) requestReset();

	// A dynamic scene closes the temporal window.  The transition (window open -> closed) is the only
	// frame where a stale history could still be merged, so it goes through the same reset flag.
	// Deliberately NOT every frame: maxFrameCount == 1 already makes the shader skip the merge, and
	// resetting Application::frameIndex every frame would break the <saveFrame> hook
	// (Application::frameIndex == saveFrame + 1), which the dynamic-scene verification relies on.
	const bool dynamicScene = scene.periodInstanceCount + scene.randomInstanceCount > 0 || scene.hasDynamicLight;
	if (dynamicScene) {
		if (maxFrames > 1) requestReset();
		maxFrames = 1;
	}

	// Consume the reset request *before* pushConstant.frameIndex is assigned.  With frameIndex == 0
	// the shader skips the temporal merge, so the stale history buffer H is never read, and H keeps
	// receiving this frame's spatial output (there is no end-of-frame copy to republish it any more,
	// see render()).  This is the only place where a reset actually takes effect;
	// uiRender()/onUIRender() run too late for the frame being recorded.
	if (pendingReset) {
		pendingReset = false;
		const int previousFrameIndex = Application::frameIndex;
		resetFrame();
		// Only log a *real* reset: on the very first frame after start-up Scene::preRender() reports
		// cameraChange (its reference matrix is empty), and frameIndex is already 0 there.
		if (previousFrameIndex != 0)
			LOGI("ReSTIR_GI2: history reset consumed (frameIndex %d -> 0), this frame re-seeds the temporal history\n", previousFrameIndex);
	}

	// Test hook, after the reset so the pan offset follows the restarted frame index.
	// Scene::preRender() already ran (Application::onPreRender), and Application::onRender() uploads
	// sceneInfo afterwards, so the panned camera is what both the velocity pass and initialMain see.
	applyCameraPan(scene);

	// M5a test hook: scripted resize (env RESTIR_GI2_RESIZE_AT_FRAME / RESTIR_GI2_RESIZE_SIZE).  It
	// runs before pushConstant.frameIndex is assigned below, because resize() ends in resetFrame():
	// the frame recorded right after the resize is the first frame at the new size and, exactly like
	// the first frame after a real resize, it starts a fresh history (frameIndex 0 => initialMain
	// skips the temporal merge, and H/W were just re-allocated and zeroed).  Default: inert.
	applyScriptedResize();

	// M5a: the ping pong roles are persistent state, computed once per frame, right here.  They are
	// fixed (H = the previous frame's final reservoir, W = this frame's temporal result) and therefore
	// need no parity flip: initialMain consumes the whole previous frame's H before spatialMain
	// rewrites it.  render() derives the per pass inputBufferIndex / outputBufferIndex from these two.
	historyBufferIndex   = kPixelDataHistory;
	workspaceBufferIndex = kPixelDataWorkspace;

	pushConstant.frameIndex    = Application::frameIndex;
	pushConstant.maxFrameCount  = maxFrames;
	// Phase B: the light count is no longer pushed -- the shader reads SceneInfo.numLights (clamped to
	// LIGHT_COUNT), which is the same list the scene XML filled.  areaSampler is the B3 self check.
	pushConstant.areaSampler    = std::clamp(areaSampler, 0, 2);
	pushConstant.sceneInfoAddress = (shaderio::SceneInfo*)Application::sceneResource.bSceneInfo.address;
	// M5b: the shader only bumps the histogram when this is 1 (default 0 -> no atomic in evalNEE).
	pushConstant.lightHistogram = lightHistogram;
	// Phase C: shadeMain only stores the per pixel term statistics when this is 1 (default 0 -> no
	// store at all; the estimator and the random stream do not depend on it).
	pushConstant.termStats = termStats;
	// Phase D follow-up: spatialMain only stores the per pixel MIS statistics when this is 1.
	pushConstant.misStats = (misStats != 0) ? 1 : 0;
	// M5b: M_cap (SPEC 3.2), read by FinalizeGIResampling() and by the temporal Talbot c_prev.
	// Clamped again here because the UI / a stale xml can leave it out of range.
	mCap = std::clamp(mCap, kGIReservoirMCapMin, kGIReservoirMCapMax);
	pushConstant.mCap = mCap;
	// M5b: seed base (adds seedBase * 0x9E3779B1u to the frame index before xxhash32 in initialMain
	// and spatialMain).  0 leaves the hash inputs -- and therefore every sample -- untouched.
	seedBase = std::clamp(seedBase, kSeedBaseMin, kSeedBaseMax);
	pushConstant.seedBase = seedBase;
	// M5b debug switches: directOnly (0/1) and lightMask (bit i = light i allowed in NEE).
	pushConstant.directOnly = (directOnly != 0) ? 1 : 0;
	pushConstant.lightMask  = lightMask;
	// Phase D: x1 NEE / rule 1 switches.  Normalised to 0/1 here because the UI checkbox writes the
	// push constant directly (and a stale xml / env value could be out of range).
	pushConstant.neeAtX1 = (pushConstant.neeAtX1 != 0) ? 1 : 0;
	pushConstant.zeroDeclaredEmitterHit = (pushConstant.zeroDeclaredEmitterHit != 0) ? 1 : 0;

	// M4 (SPEC G.5 / the "non trivial J_t" observability the M3 review asked for): the J_t statistics of
	// a saved frame are read back from the debug buffer, so the debug channel has to run on exactly the
	// frames a <saveFrame> entry will report on.
	//
	// M4 follow-up (bug fix): "arm the debug *buffer* so the statistics can be read back" and "the user
	// wants a debug dump *file*" are two different things and must not share a flag.  They used to, so
	// with <debugDump> = 0 and two consecutive save frames (SAVE_FRAME = 31,32) the arming of frame 32
	// had already set the shader flag to 1 when the hook of frame 31 ran, and a dump file was written
	// for frame 31 although the user never asked for one.  Now:
	//   * debugDumpUser    decides the file (only the hook below reads it for that purpose);
	//   * statsArm         arms the shader writes of one frame, read back into the log line only;
	//   * pushConstant.debugDump is the union, i.e. the value the shader sees this frame.
	// `statsArm` is recomputed from scratch every frame, so there is no transient state to restore.
	bool statsArm = false;
	if (debugDumpUser == 0) {
		for (const int frame : pendingSaveFrames) {
			if (Application::frameIndex == frame) {
				statsArm = true;
				break;
			}
		}
	}
	pushConstant.debugDump = (debugDumpUser != 0 || statsArm) ? 1 : 0;
	// Captured *before* debugBufferFrame is advanced below: it describes the frame that was recorded
	// before this preRender, which is exactly what the save hook further down reports on, while
	// debugBufferFrame is already about the frame that is being recorded now.  With two consecutive
	// save frames (31, 32) the two differ, hence the local copy.
	const int debugBufferFrameBeforeArming = debugBufferFrame;
	// Remember which frame the debug buffer will describe.  Only a frame that render() does not skip
	// (the window is frozen after <maxFrames>) really writes it.
	if (pushConstant.debugDump != 0) {
		const bool frameWillRender = (maxFrames <= 1) || (pushConstant.frameIndex < maxFrames);
		debugBufferFrame = frameWillRender ? pushConstant.frameIndex : -1;
	}

	// SPEC V8 / old ReSTIRGI D6 interlock.  Temporal reservoir reuse and the M1 image space sliding
	// average both consume the frame history, so enabling them together counts it twice.  The window
	// condition is frame independent on purpose: a single accumulated frame 0 is already enough to
	// double count from frame 1 on.  Warned once, not per frame.
	// V8/D6: the sliding average and the temporal reservoir reuse both consume history, so they are
	// mutually exclusive -- but only while temporal reuse is actually on.  With temporalReuse == 0
	// there is no history to double count, and "no temporal reuse + accumulate" is a valid config.
	const bool temporalWindow = (pushConstant.mode != 0) && (pushConstant.temporalReuse != 0) && (maxFrames > 1);
	if (temporalWindow && pushConstant.accumulate != 0) {
		pushConstant.accumulate = 0;
		if (!accumulateInterlockWarned) {
			accumulateInterlockWarned = true;
			LOGW("ReSTIR_GI2: <accumulate> forced to 0 because temporal reuse is on (V8/D6: a sliding "
				 "average on top of reservoir reuse counts history twice); unset RESTIR_GI2_ACCUMULATE\n");
		}
	}

	// One line per (re)start so the log always states whether the temporal window is open.
	if (pushConstant.frameIndex == 0) {
		LOGI("ReSTIR_GI2: temporal reuse %s (temporalReuse = %d, maxFrames = %d, mode = %d, temporalJacobian = %d, accumulate = %d)\n",
			temporalWindow ? "ON" : "OFF", pushConstant.temporalReuse, maxFrames, pushConstant.mode, pushConstant.temporalJacobian,
			pushConstant.accumulate);
	}

	VkCommandBuffer cmd = Application::app->createTempCmdBuffer();
	asManager.updateToplevelAS(cmd);
	// Phase B: no analytic light upload any more.  Scene::preRender() already refreshed
	// SceneInfo.lights[] from the LightInstance list (Scene.cpp:453-456), including the periodMotion
	// area lights, and evalNEE() reads that array directly -- so there is nothing to copy here.
	Application::app->submitAndWaitTempCmdBuffer(cmd);

	// M5a-2: per pass timing readback.  This preRender runs one frame after the last sampled frame, so
	// waiting here is enough to make every timestamp query available; collectTimingResults() logs one
	// table and disables the hook (one shot).
	if (timingDumpPending) {
		timingDumpPending = false;
		vkDeviceWaitIdle(Application::app->getDevice());
		collectTimingResults();
	}

	// Phase C acceptance: the previous frame's direct / reservoir term statistics, one line per frame.
	// Same timing convention as the <saveFrame> hook below: this preRender runs after the GPU finished
	// frame (frameIndex - 1), which is the frame the buffer content belongs to.  The wait is only paid
	// when the switch is on, and the buffer is cleared for the frame recorded right after this.
	if (termStats != 0 && pushConstant.frameIndex > 0) {
		vkDeviceWaitIdle(Application::app->getDevice());
		logTermStats(pushConstant.frameIndex - 1);
	}
	// Phase D follow-up: same convention for the spatial MIS statistics (frame N's buffer is read
	// back in preRender() of frame N + 1, then cleared).
	if (misStats != 0 && pushConstant.frameIndex > 0) {
		vkDeviceWaitIdle(Application::app->getDevice());
		logMisStats(pushConstant.frameIndex - 1);
	}

	// Debug / automation hook: <saveFrame> (a single frame or a comma separated list) plus the
	// RESTIR_GI2_SAVE_FRAME override.
	// preRender runs before the current frame is recorded, so at frameIndex == f + 1 the GPU has just
	// finished frame f: image and debug buffer both belong to that frame.  A list is consumed entry by
	// entry (the list stays armed for the whole run instead of switching itself off after the first
	// frame), one snapshot and - if it is enabled - one debug dump per requested frame.
	if (!pendingSaveFrames.empty()) {
		// The vector is sorted and de-duplicated, and frameIndex matches at most one entry, so this is
		// a single erase per saved frame instead of a scan over the whole list.
		for (std::vector<int>::iterator it = pendingSaveFrames.begin(); it != pendingSaveFrames.end(); ++it) {
			if (Application::frameIndex != *it + 1) continue;

			const int savedFrame = *it;
			pendingSaveFrames.erase(it);
			// A single value keeps the historical file names (existing scripts depend on them); only a
			// list appends the frame index.
			char tagBuffer[16] = "";
			if (usesSaveFrameList()) std::snprintf(tagBuffer, sizeof(tagBuffer), "_f%d", savedFrame);
			const std::string tag = tagBuffer;

			vkDeviceWaitIdle(Application::app->getDevice());
			// M5a: state which ping pong element shadeMain read on the saved frame, so "the dump /
			// the statistics describe the shaded reservoir, not the workspace or the previous frame"
			// is checkable from the log of every run (writeDebugDump() additionally *refuses* a dump
			// whose buffer does not match this index).
			if (debugShadeInputIndex >= 0) {
				LOGI("ReSTIR_GI2: frame %d: dump buffer == shade input (idx %d, %s), VkBuffer %p\n", savedFrame,
					debugShadeInputIndex,
					debugShadeInputIndex == kPixelDataHistory ? "history H" : "workspace W",
					(void*)debugShadeInputBuffer);
			} else {
				LOGW("ReSTIR_GI2: frame %d: no shade input buffer recorded (the frame was not rendered), the "
					 "debug dump is skipped\n",
					savedFrame);
			}
			// M4 follow-up: the dump file depends on the *user* setting only, never on the per frame
			// arming that exists for the J_t statistics (see preRender()).  Phase E adds the explicit
			// RESTIR_GI2_DUMP_AT_SAVE opt in, which uses exactly that per frame arming so a long run
			// pays the debug cost on the dumped frame only; default 0 keeps the old rule.
			if (debugDumpUser != 0 || debugDumpAtSave != 0)
				writeDebugDump(savedFrame, tag);
			// M5b: light selection histogram.  Read on every saved frame (independent of <debugDump>),
			// because "are all N lights really being sampled" is exactly what a save frame is for.
			if (lightHistogram != 0)
				writeLightHistogram(savedFrame, tag);
			// M4: the J_t distribution of the saved frame.  It reads the debug buffer content of *that*
			// frame, which was armed one preRender earlier, so it is available with or without
			// <debugDump> (the dump file itself is only written when the user enabled it).
			if (debugBufferFrameBeforeArming == savedFrame)
				logJacobianStatistics(savedFrame);
			else
				LOGW("ReSTIR_GI2: frame %d: no J_t statistics, the debug buffer holds no data for that frame "
					 "(<saveFrame> beyond the <maxFrames> window?)\n",
					savedFrame);
			writeSnapshot(savedFrame, tag);
			// Single value: consume the hook exactly like before (saveFrame = -1, nothing armed), so
			// the widget goes back to -1 and the state matches the historical behaviour bit for bit.
			// A list stays armed for its remaining frames.
			if (!usesSaveFrameList()) {
				saveFrame = -1;
				saveFrames.clear();
			}
			break;
		}
	}
}
void ReSTIR_GI2::updateDataPerFrame(VkCommandBuffer cmd) {}
void ReSTIR_GI2::render(VkCommandBuffer* cmdPtr) {
	VkCommandBuffer cmd = cmdPtr[0];
	NVVK_DBG_SCOPE(cmd);

	if (pixelDataBuffers[kPixelDataHistory].buffer.buffer == VK_NULL_HANDLE || pixelDataBuffers[kPixelDataWorkspace].buffer.buffer == VK_NULL_HANDLE) return;

	// M1 leftover F: <maxFrames> now really is a frame budget, exactly like PathTracingRenderer
	// (PathTracingRenderer.cpp:485) and the reference ReSTIR_GI (ReSTIR_GI.cpp:153).  At the end of
	// the window the last shaded frame stays on screen instead of accumulating forever, so
	// SAVE_FRAME must be <= maxFrames - 1 (the constructor warns when it is not).  maxFrames <= 1
	// means "no window" and keeps rendering (a dynamic scene renders every frame independently).
	if (pushConstant.frameIndex >= maxFrames && maxFrames > 1) return;

	updateDataPerFrame(cmd);

	pushInfo = {
		.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
		.layout = pipelineLayout,
		.stageFlags = VK_SHADER_STAGE_ALL,
		.offset = 0,
		.size = sizeof(shaderio::ReSTIR_GI2Constant),
		.pValues = &pushConstant,
	};

	// Pass 0: raster velocity (the motion vectors of *this* frame, consumed by initialMain).
	createGBuffers(cmd);
	// COLOR_ATTACHMENT_OUTPUT -> COMPUTE for the fresh velocity image.  M5a: there is no end of frame
	// buffer copy any more, so no TRANSFER -> COMPUTE dependency is needed here; the previous frame's
	// final reservoir lives in H and was published by the explicit barrier at the end of render().
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT);

	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, staticDescPack.getSetPtr(), 0, nullptr);

	nvvk::WriteSetContainer write{};
	write.append(dynamicDescPack.makeWrite(shaderio::DynamicSetBindingPoints_PT::eTlas_PT), asManager.asBuilder.tlas);
	vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 1, write.size(), write.data());

	// M5a zero copy ping pong: H and W are fixed roles (no parity flip), and the mapping index ->
	// buffer is applied here, once per pass, on the CPU.  The shader only reads
	// pushConst.inputBufferIndex / outputBufferIndex, it never derives an index itself:
	//   initialMain  : H -> W  (reads H only for the M1 accumulate carry; writes this frame's canonical candidate)
	//   temporalMain : W[own] + H -> W[own]  (Phase A: in place on the own pixel, H is the reprojection source)
	//   spatialMain  : W -> H  (read this frame's temporal reservoir + the neighbours, write the final one)
	//   shadeMain    : H       (read the final reservoir; it is also what the next frame's initialMain reads)
	// The order matters: initialMain has finished reading H before spatialMain starts writing it, which
	// is what the COMPUTE -> COMPUTE barriers after initialPass() / temporalPass() guarantee.
	// temporalMain reads its own pixel of W through outputBufferIndex and never touches another
	// pixel's W, so the in place read-modify-write is race free; the barrier after it is what
	// publishes the temporally merged W to spatialMain (which does read the neighbours).

	// M5a-2: per pass timing (off by default).  Slot k sits at the pass boundary k: 0 before
	// initialMain, 1 after it, 2 after spatialMain, 3 after shadeMain.  When the hook is off this is
	// one bool test per boundary and no query is ever written.
	const bool timingNow = timingThisFrame();

	// Pass 1: canonical GI sample (primary hit, NEE at x1, uniform hemisphere sample, NEE at x2).
	//         Phase A: it only builds the canonical candidate now; the temporal merge moved to Pass 1b.
	setPassBuffers(historyBufferIndex, workspaceBufferIndex);
	if (timingNow) timingStamp(cmd, 0);
	initialPass(cmd);
	if (timingNow) timingStamp(cmd, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	// Pass 1b (Phase A): temporal reuse (M2).  Merges this frame's canonical candidate (W, written by
	// initialPass) with the reprojected reservoir of the previous frame (H) and writes the result back
	// to W in place -- only the own pixel of W is read / written, so no cross thread hazard exists.
	// inputBufferIndex = H (the reprojection source), outputBufferIndex = W (read-modify-write).
	setPassBuffers(historyBufferIndex, workspaceBufferIndex);
	temporalPass(cmd);
	// Publish the temporally merged W to spatialMain, which reads its neighbourhood out of W.
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	// Pass 2: spatial reuse (M3).  Reads the temporally merged reservoirs of W (through the groupshared
	// tile) and writes the final reservoirs to H.  It must be ordered after initialPass: the barrier
	// above publishes every neighbour's temporally merged reservoir, otherwise a pixel can read a
	// neighbour that has not been written yet this frame (the symptom is "occasionally the previous
	// frame's data").  The same barrier is the WAR fence for H: initialMain / temporalMain read H
	// above, spatialMain overwrites it only afterwards.
	setPassBuffers(workspaceBufferIndex, historyBufferIndex);
	spatialPass(cmd);
	if (timingNow) timingStamp(cmd, 2);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	// Pass 3: shading, out = emissive + direct(x1) + f(z) * W (or f(z) / p_source when mode == 0).
	// outputBufferIndex == inputBufferIndex: the only write shadeMain can do is the M1 accumulate sum,
	// which belongs into the same buffer initialMain reads back next frame.
	setPassBuffers(historyBufferIndex, historyBufferIndex);
	shadePass(cmd);
	if (timingNow) timingStamp(cmd, 3);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	// M5a: publish this frame's final reservoir (H: temporal + spatial merge, its M and its pHat) for
	// the next frame's initialMain.  The deleted vkCmdCopyBuffer2 used to provide this dependency as a
	// side effect (TRANSFER_WRITE -> SHADER_READ); it is now explicit and points at H itself, which is
	// written by spatialMain (and by shadeMain only in <accumulate> mode).
	if (pixelDataBuffers[historyBufferIndex].buffer.buffer != VK_NULL_HANDLE) {
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT);
	}

	// Only when the debug dump is on: make the debug buffer writes visible to the host readback.
	// Phase C: the term statistics buffer needs the very same COMPUTE -> HOST dependency.
	if (pushConstant.debugDump != 0 || pushConstant.termStats != 0) {
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
			VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_HOST_READ_BIT);
	}

	Application::tonemapper.runCompute(cmd, gBuffers.getSize(), Application::tonemapperData,
		gBuffers.getDescriptorImageInfo((uint32_t)GBuffers_ReSTIR_GI2::eImgRendered),
		gBuffers.getDescriptorImageInfo((uint32_t)GBuffers_ReSTIR_GI2::eImgTonemapped));
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	// M5a-2: the four timestamps of this frame are recorded; advance the batch.  Once the last sampled
	// frame has been recorded the readback is armed for the *next* preRender (by then this frame's
	// command buffer has been submitted and the previous one has completed).
	if (timingNow) {
		++timingFrame;
		if (timingFrame >= kTimingFrameCount)
			timingDumpPending = true;
	}
}
//--------------------------------------------------------------------------------------------
/*
// M4 hard gate (SPEC appendix G.5, appendix A1): three scene independent invariants of the shift
// Jacobian, checked on the CPU mirror of the shader formula at start-up.
//   (a) coincident receivers: x1^r == x1^q -> J must be exactly 1 (SPEC 5.3 Tip 5.1 / 5.4 F1).  It is
//       the only invariant that can be checked on a single receiver pair, and it fails immediately if
//       the two cosines use different normals or the two distances different points.
//   (b) A1 discriminating configuration: two coplanar receivers on the same ray from x2 (equal
//       cosine) with d_r = 2 d_q -> J = (d_q/d_r)^2 = 1/4.  A swapped numerator/denominator (the
//       "J vs 1/J" trap of SPEC 5.3) or a swapped receiver role shows up as 4 (or 16 for the J^2
//       misplacement), so this pins the four factors of SPEC 5.2 that no image statistic can pin.
//   (c) asymmetric configuration: the only one that pins *which receiver each cosine belongs to*.
//       In (a) the cosines are never evaluated, and in (b) both sides have the same cosine, so a
//       receiver-role swap is invisible there.  Here the two cosines differ (0.70711 vs 0.5) while
//       both distances are 1 (the distance ratio cancels), so the correct J is 0.70711 and a swapped
//       receiver pair gives its reciprocal 1.41421 -- a 2x difference, far outside the tolerance.
// A failure is a LOGE with the measured value; it never asserts, M4 must not kill the process.
*/
void ReSTIR_GI2::runJacobianSelfCheck() {
	constexpr float kTolerance = 1e-4f;

	// (a) x1^r == x1^q at an arbitrary off axis point: distances to x2 and both cosines are non
	//     trivial, so returning 1 cannot come from a lucky ratio.
	const glm::vec3 samplePos(0.35f, -0.10f, 2.00f);
	const glm::vec3 sampleNormal = glm::normalize(glm::vec3(0.20f, 0.10f, -1.0f));
	const glm::vec3 receiver(0.10f, 0.25f, 0.60f);
	const float     jacobianIdentity = calculateJacobian(receiver, receiver, samplePos, sampleNormal);

	// (b) x2 at the origin with n2 = +Z; x1^q = (0.30, 0, 0.40) => d_q = 0.5 and cos = 0.8;
	//     x1^r = 2 x1^q => d_r = 1.0 with the *same* cos, hence J = 0.8 * 0.25 / (0.8 * 1.0) = 0.25.
	const glm::vec3 samplePosA1(0.0f, 0.0f, 0.0f);
	const glm::vec3 sampleNormalA1(0.0f, 0.0f, 1.0f);
	const glm::vec3 receiverSourceA1(0.30f, 0.0f, 0.40f);
	const glm::vec3 receiverTargetA1 = 2.0f * receiverSourceA1;
	const float jacobianA1 = calculateJacobian(receiverTargetA1, receiverSourceA1, samplePosA1, sampleNormalA1);

	// (c) x2 at the origin with n2 = +Z, both receivers at distance 1 (so d_q = d_r and the distance
	//     factors cancel) but at different angles from n2: x1^q at 45 deg (cos_q = 0.70711), x1^r at
	//     60 deg (cos_r = 0.5).  Correct J = cos_r / cos_q = 0.5 / 0.70711 = 0.70711.
	//     Swapping the two receivers (the classic role mix-up of SPEC 5.2 / V6) gives 1.41421, using
	//     cos_q twice gives 1, using cos_r twice gives 1, so only this shape detects the swap.
	const glm::vec3 samplePosAsym(0.0f, 0.0f, 0.0f);
	const glm::vec3 sampleNormalAsym(0.0f, 0.0f, 1.0f);
	const float     angleSource = 0.78539816339744831f;  // 45 deg
	const float     angleTarget = 1.04719755119659775f;  // 60 deg
	const glm::vec3 receiverSourceAsym(std::sin(angleSource), 0.0f, std::cos(angleSource));
	const glm::vec3 receiverTargetAsym(std::sin(angleTarget), 0.0f, std::cos(angleTarget));
	const float jacobianAsym = calculateJacobian(receiverTargetAsym, receiverSourceAsym, samplePosAsym,
		sampleNormalAsym);

	const float identityError = std::fabs(jacobianIdentity - 1.0f);
	const float a1Error = std::fabs(jacobianA1 - 0.25f);
	const float asymError = std::fabs(jacobianAsym - 0.70710678f);

	bool allPass = true;
	const auto report = [&allPass](const char* label, const char* spec, float measured, float expected,
		float error, float tolerance) {
			LOGI("ReSTIR_GI2: J self check %s: J = %.9g, expected %.9g, |error| = %.3e (tolerance %.0e) -- %s (%s)\n",
				label, measured, expected, error, tolerance, (error < tolerance) ? "PASS" : "FAIL", spec);
			if (!(error < tolerance)) {
				allPass = false;
				LOGE("ReSTIR_GI2: J self check %s FAILED: measured J = %.9g vs expected %.9g (|error| = %.3e >= %.0e). "
					"Not fatal, but the shift Jacobian of SPEC 5.1/5.2 (receiver roles) or the decision order of "
					"SPEC 5.4/5.3 does not hold -- do not trust any J_t number before this is fixed.\n",
					label, measured, expected, error, tolerance);
			}
		};
	report("(a) coincident receivers", "SPEC 5.3 Tip 5.1 / 5.4 F1", jacobianIdentity, 1.0f, identityError, kTolerance);
	report("(b) A1 config: coplanar, d_r = 2 d_q, same cosine", "SPEC appendix A1", jacobianA1, 0.25f, a1Error,
		kTolerance);
	// 0.70710678 = cos(60 deg) / cos(45 deg); a swapped (source, target) pair yields 1.41421356.
	report("(c) asymmetric: cos_r 0.5 / cos_q 0.70711, d_r = d_q", "receiver role / SPEC 5.2", jacobianAsym,
		0.70710678f, asymError, kTolerance);
	if (allPass)
		LOGI("ReSTIR_GI2: J self check: all 3 configurations PASS\n");
	else
		LOGE("ReSTIR_GI2: J self check: FAILED (see the FAIL line(s) above), the start-up Jacobian gate is not met\n");
}

//--------------------------------------------------------------------------------------------------
// M5b: light selection observability (<lightHistogram> / RESTIR_GI2_LIGHT_HISTOGRAM, default off).
//
// One uint per *scene* light; evalNEE() bumps entry `lightIndex` right after the uniform light
// selection (ReSTIR_GI2_common.slang evalNEE), so the counts say "how often was light i chosen" --
// independent of whether that sample was later occluded.  Phase B: the bin index is the SceneInfo
// light index (0..numLights-1), i.e. the position in the scene XML <lights> list, and the selection is
// uniform over those (not area weighted), so a healthy scene has every count within sampling noise of
// total / numLights, and a light that is never picked shows up as a 0.  The log / file format is
// unchanged.
//
// The buffer is host visible + coherent (a few bytes), so the readback at a <saveFrame> frame is a map
// plus a memcpy, exactly like the debug buffer.  It is created regardless of the switch and *written*
// only when the switch is on, so a normal run performs no atomic at all.
//--------------------------------------------------------------------------------------------------
void ReSTIR_GI2::createLightHistogramBuffer() {
	Application::allocator.destroyBuffer(lightHistogramBuffer);
	// Phase B: the histogram covers the SceneInfo light list (Scene.cpp drops everything past
	// LIGHT_COUNT, so numLights is already the effective count).
	const uint32_t lightCount = uint32_t(std::clamp<int>(Application::sceneResource.sceneInfo.numLights, 0, LIGHT_COUNT));
	lightHistogramLightCount = lightCount;
	lightHistogramCalls = 0;

	// A zero sized storage buffer is invalid, so always reserve one element.
	const VkDeviceSize bufferSize = VkDeviceSize(sizeof(uint32_t)) * VkDeviceSize(std::max<uint32_t>(lightCount, 1u));

	VkBufferCreateInfo bufferInfo{ .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
								   .size = bufferSize,
								   .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT };
	VmaAllocationCreateInfo vmaInfo{};
	vmaInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
	vmaInfo.usage = VMA_MEMORY_USAGE_AUTO;
	vmaInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	NVVK_CHECK(Application::allocator.createBuffer(lightHistogramBuffer, bufferInfo, vmaInfo));
	NVVK_DBG_NAME(lightHistogramBuffer.buffer);

	// Zero it once so the first readback cannot report uninitialised counters.
	void* mapped = nullptr;
	if (vmaMapMemory(Application::allocator, lightHistogramBuffer.allocation, &mapped) == VK_SUCCESS && mapped != nullptr) {
		std::memset(mapped, 0, size_t(bufferSize));
		vmaUnmapMemory(Application::allocator, lightHistogramBuffer.allocation);
	}

	LOGI("ReSTIR_GI2: M5b light histogram buffer: %u lights (%llu B, host visible, atomics only when "
		"<lightHistogram> / RESTIR_GI2_LIGHT_HISTOGRAM is 1)\n",
		lightHistogramLightCount, (unsigned long long)bufferSize);
}
// M3: the neighbour offset table consumed by spatialMain.
//
// Generation: the R2 low discrepancy sequence
//     R2(i) = (frac(0.5 + i * 0.7548776662), frac(0.5 + i * 0.5698402910))
// (g = plastic number, alpha_k = 1 / g^k), mapped from [0,1) to [-1,1) and clipped to the unit disk,
// exactly the construction of SIByL's FillNeighborOffsetBuffer with the difference that this table is
// scaled by <spatialRadius> instead of a hard coded R = 250 (SPEC/task: the offsets must stay inside
// the requested pixel radius).  It stops as soon as <count> in-disk samples exist.
//
// Storage: int8 pairs, i.e. 2 bytes per offset, and two offsets are packed into one 32 bit word, so
// the whole 8192 entry table is 16 KiB.  The shader unpacks it in getNeighborOffset()
// (ReSTIR_GI2.slang).  Duplicates are possible when radius is small (a disk of radius 20 only has
// ~1250 integer positions), which only re-weights the selection, it does not bias it.
void ReSTIR_GI2::createNeighborOffsets() {
	constexpr uint32_t kOffsetCount = ReSTIR_GI2_NeighborOffsetCount;
	static_assert(kOffsetCount % 2 == 0, "two int8 offsets are packed per 32 bit word");

	const double radius = double(std::clamp(pushConstant.spatialRadius, 1, 127));
	std::vector<uint8_t> offsets(2 * kOffsetCount);

	uint32_t written = 0;
	uint32_t skippedSelf = 0;
	uint32_t index = 0;
	// Hard stop so a degenerate radius (or an unexpected numerical pathology) can never loop forever.
	const uint32_t kMaxIterations = 64 * kOffsetCount;
	while (written < kOffsetCount && index < kMaxIterations) {
		// double, not float: i * alpha exceeds 6000 for the tail of the sequence and float's 24 bit
		// mantissa would turn frac() into a coarse quantisation.
		const double u = std::fmod(0.5 + double(index) * 0.7548776662466927, 1.0);
		const double v = std::fmod(0.5 + double(index) * 0.5698402909980532, 1.0);
		++index;

		const double x = 2.0 * u - 1.0;
		const double y = 2.0 * v - 1.0;
		if (x * x + y * y > 1.0) continue;  // disk clip

		const int dx = std::clamp(int(std::lround(x * radius)), -127, 127);
		const int dy = std::clamp(int(std::lround(y * radius)), -127, 127);
		// "邻居"必须是别的像素：圆盘含圆心，R2 的第一项就是 (0,0)；半径很小时邻近点也会四舍五入到
		// (0,0)。跳过它，继续取序列的下一个点，直到凑满 kOffsetCount 个非自身偏移。
		if (dx == 0 && dy == 0) { ++skippedSelf; continue; }
		offsets[2 * written + 0] = uint8_t(int8_t(dx));
		offsets[2 * written + 1] = uint8_t(int8_t(dy));
		++written;
	}

	if (written < kOffsetCount) {
		// Cannot happen for radius >= 1 (the disk contains the 4 axis neighbours plus the origin),
		// but the buffer must never be uploaded half initialised.
		LOGW("ReSTIR_GI2: neighbour offset table filled only %u / %u entries (radius %d), padding with (0,0)\n",
			written, kOffsetCount, pushConstant.spatialRadius);
		for (; written < kOffsetCount; ++written) {
			offsets[2 * written + 0] = 0;
			offsets[2 * written + 1] = 0;
		}
	}

	std::vector<uint16_t> distinctKeys;
	distinctKeys.reserve(kOffsetCount);
	for (uint32_t i = 0; i < kOffsetCount; ++i)
		distinctKeys.push_back(uint16_t(uint8_t(offsets[2 * i + 0]) | (uint16_t(uint8_t(offsets[2 * i + 1])) << 8)));
	std::sort(distinctKeys.begin(), distinctKeys.end());
	const uint32_t distinctPositions = uint32_t(std::unique(distinctKeys.begin(), distinctKeys.end()) - distinctKeys.begin());

	std::vector<uint32_t> words(kOffsetCount / 2, 0u);
	for (uint32_t i = 0; i < kOffsetCount / 2; ++i) {
		// little endian on purpose, the shader reads bits 0..7 = dx of entry 2i, 8..15 = dy of 2i,
		// 16..23 = dx of 2i+1, 24..31 = dy of 2i+1.
		words[i] = uint32_t(offsets[4 * i + 0]) | (uint32_t(offsets[4 * i + 1]) << 8) |
			(uint32_t(offsets[4 * i + 2]) << 16) | (uint32_t(offsets[4 * i + 3]) << 24);
	}

	neighborOffsetBuffer = FzbRenderer::Buffer("neighborOffsetBuffer_ReSTIR_GI2", false);
	neighborOffsetBuffer.init({
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = VkDeviceSize(sizeof(uint32_t)) * words.size(),
		.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		});
	NVVK_CHECK(Application::stagingUploader.appendBuffer(neighborOffsetBuffer.buffer, 0,
		std::span<const uint32_t>(words)));

	// Log the extent so a mistyped radius is visible without dumping the table.
	int maxAbsX = 0;
	int maxAbsY = 0;
	for (uint32_t i = 0; i < kOffsetCount; ++i) {
		maxAbsX = std::max(maxAbsX, std::abs(int(int8_t(offsets[2 * i + 0]))));
		maxAbsY = std::max(maxAbsY, std::abs(int(int8_t(offsets[2 * i + 1]))));
	}
	LOGI("ReSTIR_GI2: neighbour offset table = %u offsets (R2 + disk clip), radius %d px, "
		"int8 pairs in %u words (%llu B), |dx| <= %d, |dy| <= %d, skipped self (0,0) = %u, distinct positions = %u\n",
		kOffsetCount, pushConstant.spatialRadius, (unsigned)words.size(),
		(unsigned long long)neighborOffsetBuffer.buffer.bufferSize, maxAbsX, maxAbsY,
		skippedSelf, distinctPositions);
}
void ReSTIR_GI2::createSourceData() {
	Feature::createGBuffer(true, true, (uint32_t)GBuffers_ReSTIR_GI2::eImgTonemapped);

	Scene& mainScene = Application::sceneResource;

	//------------------------------------------------------------------------------------------
	// Phase B: the NEE light list is the scene XML <light> array.
	//
	// This used to be built from the emissive *instances* (walk all three instance containers, take the
	// AABB of the mesh, guess the thin axis, take the mesh triangle winding as the normal) and uploaded
	// into an areaLightsBuffer.  All of that is gone:
	//   * Scene.cpp:325-334 already turns every <light type="area"> into pos / edge1 / edge2 /
	//     direction with exactly the convention evalNEE() wants (pos = corner v0, edge1 = v1 - v0,
	//     edge2 = v3 - v0, direction = normalize(cross(edge1, edge2))),
	//   * Scene::preRender() (Scene.cpp:453-456) refreshes SceneInfo.lights[] every frame and
	//     Scene::updateDataPerFrame() re-uploads the whole SceneInfo, so even a periodMotion area light
	//     is current without any CPU side re-upload in this renderer,
	//   * the *radiance* is light.color * light.intensity, not the material emissive (see evalNEE).
	// The material emissive is a different quantity: it is what the emitter geometry itself shows, and
	// only Phase C's x2 self-emission test uses it.
	//
	// Required start-up observability: one line per light the shader can see, so a wrong normal or a
	// light that Scene.cpp silently dropped can be checked by hand.
	//------------------------------------------------------------------------------------------
	const int lightCount = std::clamp<int>(mainScene.sceneInfo.numLights, 0, LIGHT_COUNT);
	LOGI("ReSTIR_GI2: scene = '%s', numLights = %d (LIGHT_COUNT = %d, Scene.cpp drops every <light> past "
		 "it), lightMask = 0x%08X allows %d\n",
		mainScene.scenePath.string().c_str(), mainScene.sceneInfo.numLights, LIGHT_COUNT, lightMask,
		countAllowedLights(lightMask, lightCount));
	for (int i = 0; i < lightCount; ++i) {
		const shaderio::Light& light = mainScene.sceneInfo.lights[i];
		LOGI("ReSTIR_GI2: light[%d] type = %d pos = (%.6f, %.6f, %.6f) edge1 = (%.6f, %.6f, %.6f) "
			 "edge2 = (%.6f, %.6f, %.6f) direction = (%.6f, %.6f, %.6f) color = (%.6f, %.6f, %.6f) "
			 "intensity = %.6f SphericalRectangleSample = %d\n",
			i, int(light.type), light.pos.x, light.pos.y, light.pos.z, light.edge1.x, light.edge1.y,
			light.edge1.z, light.edge2.x, light.edge2.y, light.edge2.z, light.direction.x,
			light.direction.y, light.direction.z, light.color.x, light.color.y, light.color.z,
			light.intensity, int(light.SphericalRectangleSample));
	}
	if (lightCount == 0)
		LOGW("ReSTIR_GI2: the scene has no <light> entry in the first LIGHT_COUNT slots: NEE contributes 0 "
			 "everywhere (emissive *instances* are no longer used as area lights)\n");

	// M5b: the light selection histogram has one entry per scene light, so it is created here, right
	// after the light list is final (numLights never changes for a given scene).
	createLightHistogramBuffer();

	// M5b debug switches: the required start-up line, with the allowed light count filled in now that
	// the light list is final (createSourceData runs from init(), before the first frame).
	{
		const int allowed = countAllowedLights(lightMask, lightCount);
		LOGI("ReSTIR_GI2: directOnly = %d, lightMask = 0x%08X (allowed lights = %d / %d)\n", directOnly, lightMask,
			allowed, lightCount);
		if (directOnly != 0)
			LOGI("ReSTIR_GI2: directOnly = 1: shadeMain drops the GI term and initialMain skips the second bounce; "
				 "the image is emissive + direct(NEE at x1) only (debug view, not an estimator)\n");
		if (allowed == 0 && lightCount > 0)
			LOGW("ReSTIR_GI2: lightMask 0x%08X allows none of the %d lights: NEE contributes 0 everywhere (the "
				 "shader returns 0 instead of dividing by zero)\n",
				lightMask, lightCount);
	}
	// Phase B / B3: state which area light sampler this run uses (0 = follow the XML attribute).
	LOGI("ReSTIR_GI2: area light sampler = %d (0 = per XML <SphericalRectangleSample>, 1 = forced uniform "
		 "area, 2 = forced solid angle; env RESTIR_GI2_AREA_SAMPLER / <areaSampler>)\n",
		areaSampler);
	// M5a: the zero copy ping pong pair.  Index 0 = H (history), index 1 = W (workspace); the actual
	// allocation happens in resize(), this only names them before the first resize() call.
	pixelDataBuffers[kPixelDataHistory]   = FzbRenderer::Buffer("pixelDataBuffer_history_ReSTIR_GI2", false);
	pixelDataBuffers[kPixelDataWorkspace] = FzbRenderer::Buffer("pixelDataBuffer_workspace_ReSTIR_GI2", false);

	// M3: the neighbour offset table is frame and resolution independent, so it is built and uploaded
	// exactly once here (before createDescriptorSet() binds it).
	createNeighborOffsets();

	ptContext.getRayTracingPropertiesAndFeature();
	asManager.init();
	sbtGenerator.init(Application::app->getDevice(), ptContext.rtProperties);
}

void ReSTIR_GI2::createDescriptorSetLayout() {
	SCOPED_TIMER(__FUNCTION__);
	nvvk::DescriptorBindings bindings;
	bindings.addBinding({ .binding = shaderio::StaticSetBindingPoints_PT::eTextures_PT,
						 .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
						 .descriptorCount = std::max(uint32_t(Application::sceneResource.textures.size()), 1u),
						 .stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = shaderio::StaticSetBindingPoints_PT::eOutImage_PT,
						 .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
						 .descriptorCount = 1,
						 .stageFlags = VK_SHADER_STAGE_ALL });

	// Phase B: binding 2 (the analytic area light buffer) is gone; see StaticBindingPoints_ReSTIR_GI2.
	bindings.addBinding({ .binding = (uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::ePixelData,
						 .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		// M5a: H and W in one descriptor array, indexed by the push constant.
		.descriptorCount = 2,
		.stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = (uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::eVelocityImage,
						 .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
						 .descriptorCount = 1,
						 .stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = (uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::eDebugBuffer,
						 .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
						 .descriptorCount = 1,
						 .stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = (uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::eNeighborOffsets,
						 .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
						 .descriptorCount = 1,
						 .stageFlags = VK_SHADER_STAGE_ALL });
	// M5b: light selection histogram (debug only, one uint per analytic area light).
	bindings.addBinding({ .binding = (uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::eLightHistogram,
						 .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
						 .descriptorCount = 1,
						 .stageFlags = VK_SHADER_STAGE_ALL });
	// Phase C: per pixel term statistics (one float2 per pixel, only written with RESTIR_GI2_TERM_STATS).
	bindings.addBinding({ .binding = (uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::eTermStats,
						 .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
						 .descriptorCount = 1,
						 .stageFlags = VK_SHADER_STAGE_ALL });
	// Phase D follow-up: per pixel spatial MIS statistics (three float4 per pixel, RESTIR_GI2_MIS_STATS).
	bindings.addBinding({ .binding = (uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::eMisStats,
						 .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
						 .descriptorCount = 1,
						 .stageFlags = VK_SHADER_STAGE_ALL });

	staticDescPack.init(bindings, Application::app->getDevice(), 1, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
		VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT);

	LOGI("ReSTIR_GI2: static descriptor layout created\n");
	NVVK_DBG_NAME(staticDescPack.getLayout());
	NVVK_DBG_NAME(staticDescPack.getPool());
	NVVK_DBG_NAME(staticDescPack.getSet(0));

	bindings.clear();
	bindings.addBinding({ .binding = shaderio::DynamicSetBindingPoints_PT::eTlas_PT,
						 .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
						 .descriptorCount = 1,
						 .stageFlags = VK_SHADER_STAGE_ALL });
	dynamicDescPack.init(bindings, Application::app->getDevice(), 0, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT);

	LOGI("ReSTIR_GI2: dynamic descriptor layout created\n");
}
void ReSTIR_GI2::createDescriptorSet() {
	nvvk::WriteSetContainer write{};
	if (!Application::sceneResource.textures.empty()) {
		VkWriteDescriptorSet allTextures = staticDescPack.makeWrite(shaderio::StaticSetBindingPoints_PT::eTextures_PT, 0, 0,
			uint32_t(Application::sceneResource.textures.size()));
		nvvk::Image* allImages = Application::sceneResource.textures.data();
		write.append(allTextures, allImages);
	}

	// Phase B: nothing to bind for the lights (SceneInfo.lights[] travels inside the scene buffer).
	// M3: the offset table is resolution independent and lives as long as the renderer, so it is
	// bound here (the M5a ping pong pair is size dependent and therefore bound in resize()).
	write.append(staticDescPack.makeWrite((uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::eNeighborOffsets, 0, 0, 1),
		neighborOffsetBuffer.buffer);
	// M5b: the light histogram is resolution independent too, and it is bound even when the switch is
	// off (the shader declares the binding, so it must hold a valid buffer; it is just never written).
	if (lightHistogramBuffer.buffer != VK_NULL_HANDLE) {
		write.append(staticDescPack.makeWrite((uint32_t)shaderio::StaticBindingPoints_ReSTIR_GI2::eLightHistogram, 0, 0, 1),
			lightHistogramBuffer);
	}

	vkUpdateDescriptorSets(Application::app->getDevice(), write.size(), write.data(), 0, nullptr);
}
void ReSTIR_GI2::createPipelineLayout() {
	const VkPushConstantRange pushConstantRange{
		.stageFlags = VK_SHADER_STAGE_ALL,
		.offset = 0,
		.size = 256
	};

	std::array<VkDescriptorSetLayout, 2> layouts = { {staticDescPack.getLayout(), dynamicDescPack.getLayout()} };
	const VkPipelineLayoutCreateInfo pipelineLayoutInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = layouts.size(),
		.pSetLayouts = layouts.data(),
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &pushConstantRange,
	};
	NVVK_CHECK(vkCreatePipelineLayout(Application::app->getDevice(), &pipelineLayoutInfo, nullptr, &pipelineLayout));
	NVVK_DBG_NAME(pipelineLayout);
}
void ReSTIR_GI2::compileAndCreateShaders() {
	SCOPED_TIMER(__FUNCTION__);

	std::filesystem::path shaderPath = std::filesystem::path(__FILE__).parent_path() / "shaders";
	std::filesystem::path shaderSource;
	VkShaderModuleCreateInfo shaderCode;

	const VkPushConstantRange pushConstantRange{
		.stageFlags = VK_SHADER_STAGE_ALL,
		.offset = 0,
		.size = 256,
	};

	std::array<VkDescriptorSetLayout, 2> layouts = { {staticDescPack.getLayout(), dynamicDescPack.getLayout()} };
	VkShaderCreateInfoEXT shaderInfo{
		.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
		.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
		.pName = "main",
		.setLayoutCount = layouts.size(),
		.pSetLayouts = layouts.data(),
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &pushConstantRange,
	};
	VkDevice device = Application::app->getDevice();
	//--------------------------------------------------------------------------------------
	{
		shaderSource = shaderPath / "createGBuffers.slang";
		shaderCode = FzbRenderer::compileSlangShader(shaderSource, {});

		vkDestroyShaderEXT(device, vertexShader_createGBuffer, nullptr);
		shaderInfo.stage = VK_SHADER_STAGE_VERTEX_BIT;
		shaderInfo.nextStage = VK_SHADER_STAGE_FRAGMENT_BIT;
		shaderInfo.pName = "vertexMain";
		shaderInfo.codeSize = shaderCode.codeSize;
		shaderInfo.pCode = shaderCode.pCode;
		vkCreateShadersEXT(device, 1U, &shaderInfo, nullptr, &vertexShader_createGBuffer);
		NVVK_DBG_NAME(vertexShader_createGBuffer);

		vkDestroyShaderEXT(device, fragmentShader_createGBuffer, nullptr);
		shaderInfo.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
		shaderInfo.nextStage = 0;
		shaderInfo.pName = "fragmentMain";
		shaderInfo.codeSize = shaderCode.codeSize;
		shaderInfo.pCode = shaderCode.pCode;
		vkCreateShadersEXT(device, 1U, &shaderInfo, nullptr, &fragmentShader_createGBuffer);
		NVVK_DBG_NAME(fragmentShader_createGBuffer);
	}
	//--------------------------------------------------------------------------------------
	{
		shaderSource = shaderPath / "ReSTIR_GI2_initial.slang";
		shaderCode = FzbRenderer::compileSlangShader(shaderSource, {});

		vkDestroyShaderEXT(device, computeShader_initial, nullptr);
		shaderInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
		shaderInfo.nextStage = 0;
		shaderInfo.pName = "initialMain";
		shaderInfo.codeSize = shaderCode.codeSize;
		shaderInfo.pCode = shaderCode.pCode;
		vkCreateShadersEXT(device, 1U, &shaderInfo, nullptr, &computeShader_initial);
		NVVK_DBG_NAME(computeShader_initial);
	}
	{
		// Phase A: temporal reuse, a compilation unit of its own (one entry point per file).  It sits
		// between initialMain and spatialMain and rewrites W[this pixel] in place.
		shaderSource = shaderPath / "ReSTIR_GI2_temporal.slang";
		shaderCode = FzbRenderer::compileSlangShader(shaderSource, {});

		vkDestroyShaderEXT(device, computeShader_temporal, nullptr);
		shaderInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
		shaderInfo.nextStage = 0;
		shaderInfo.pName = "temporalMain";
		shaderInfo.codeSize = shaderCode.codeSize;
		shaderInfo.pCode = shaderCode.pCode;
		vkCreateShadersEXT(device, 1U, &shaderInfo, nullptr, &computeShader_temporal);
		NVVK_DBG_NAME(computeShader_temporal);
	}
	{
		// M3: spatial reuse, now a compilation unit of its own (one entry point per file).
		shaderSource = shaderPath / "ReSTIR_GI2_spatial.slang";
		shaderCode = FzbRenderer::compileSlangShader(shaderSource, {});

		vkDestroyShaderEXT(device, computeShader_spatial, nullptr);
		shaderInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
		shaderInfo.nextStage = 0;
		shaderInfo.pName = "spatialMain";
		shaderInfo.codeSize = shaderCode.codeSize;
		shaderInfo.pCode = shaderCode.pCode;
		vkCreateShadersEXT(device, 1U, &shaderInfo, nullptr, &computeShader_spatial);
		NVVK_DBG_NAME(computeShader_spatial);
	}
	{
		shaderSource = shaderPath / "ReSTIR_GI2_shade.slang";
		shaderCode = FzbRenderer::compileSlangShader(shaderSource, {});

		vkDestroyShaderEXT(device, computeShader_shade, nullptr);
		shaderInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
		shaderInfo.nextStage = 0;
		shaderInfo.pName = "shadeMain";
		shaderInfo.codeSize = shaderCode.codeSize;
		shaderInfo.pCode = shaderCode.pCode;
		vkCreateShadersEXT(device, 1U, &shaderInfo, nullptr, &computeShader_shade);
		NVVK_DBG_NAME(computeShader_shade);
	}
}

//--------------------------------------------------------------------------------------------------
// M5a-2: per pass timing (performance harness, default off -- see ReSTIR_GI2.h).
//
// Shape: 4 timestamps per recorded frame, written around the four GI compute dispatches:
//   slot 0 before initialMain, 1 after it, 2 after spatialMain, 3 after shadeMain.
//   initial = t1-t0, spatial = t2-t1 (temporalMain + the barriers between the passes), shade = t3-t2,
//   total   = t3-t0 = the sum of the three (so the reported shares add up to 100%).
// The batch is one shot: kTimingWarmupFrames frames are recorded but not measured (P-state / cache
// warm up), the next kTimingSampleFrames are measured, then preRender() reads the pool back, logs one
// table and the pool is destroyed.  With <gpuTiming> = 0 (default) nothing is ever created and each
// stamp is one bool test.
//--------------------------------------------------------------------------------------------------
void ReSTIR_GI2::createTimingQueryPool() {
	if (gpuTiming == 0 || timingDone || timingPool != VK_NULL_HANDLE || timingActive) return;

	// M5a-2 requirement: check the timestamp support *before* creating anything.  Note that Vulkan has
	// no `limits.timestampValidBits` field: device side it is `limits.timestampComputeAndGraphics`
	// (+ a nonzero `limits.timestampPeriod`), and the valid bit count is per queue family
	// (`VkQueueFamilyProperties::timestampValidBits`) -- both are checked here.  0 valid bits on the
	// device or on the compute queue family we actually submit to, or a 0 timestampPeriod, means
	// timestamps are unusable; then fall back to CPU (recording side) spans and say so in the log.
	VkPhysicalDeviceProperties props{};
	vkGetPhysicalDeviceProperties(Application::app->getPhysicalDevice(), &props);

	const uint32_t queueFamily = Application::app->getQueue(0).familyIndex;
	uint32_t       familyValidBits = 0;
	{
		uint32_t familyCount = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(Application::app->getPhysicalDevice(), &familyCount, nullptr);
		std::vector<VkQueueFamilyProperties> families(familyCount);
		vkGetPhysicalDeviceQueueFamilyProperties(Application::app->getPhysicalDevice(), &familyCount, families.data());
		if (queueFamily < familyCount) familyValidBits = families[queueFamily].timestampValidBits;
	}

	timingPeriodNs = double(props.limits.timestampPeriod);
	const bool timestampsUsable = (props.limits.timestampComputeAndGraphics != VK_FALSE) && familyValidBits > 0 && timingPeriodNs > 0.0;
	timingCpuFallback = !timestampsUsable;
	timingActive = true;
	timingFrame = 0;
	timingTicks.assign(size_t(kTimingFrameCount) * kTimingSlotsPerFrame, 0);
	timingCpuMs.assign(size_t(kTimingFrameCount) * kTimingSlotsPerFrame, 0.0);

	LOGI("ReSTIR_GI2: M5a-2 timing: timestampComputeAndGraphics = %u, timestampPeriod = %.3f ns, "
		"compute queue family %u timestampValidBits = %u -> %s\n",
		uint32_t(props.limits.timestampComputeAndGraphics), timingPeriodNs, queueFamily, familyValidBits,
		timingCpuFallback ? "CPU fallback (recording time, NOT GPU time)" : "VK_QUERY_TYPE_TIMESTAMP");

	if (timingCpuFallback) return;

	VkQueryPoolCreateInfo poolInfo{
		.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
		.queryType = VK_QUERY_TYPE_TIMESTAMP,
		.queryCount = uint32_t(size_t(kTimingFrameCount) * kTimingSlotsPerFrame),
	};
	NVVK_CHECK(vkCreateQueryPool(Application::app->getDevice(), &poolInfo, nullptr, &timingPool));
	NVVK_DBG_NAME(timingPool);
	LOGI("ReSTIR_GI2: M5a-2 timing: %d warmup + %d measured frames, 4 timestamps/frame (%zu queries)\n",
		kTimingWarmupFrames, kTimingSampleFrames, size_t(kTimingFrameCount) * kTimingSlotsPerFrame);
}
//--------------------------------------------------------------------------------------------
void ReSTIR_GI2::createDebugBuffer(VkExtent2D size) {
	Application::allocator.destroyBuffer(debugBuffer);
	// M4: the fresh memory is undefined, so it belongs to no frame until a compute pass writes it.
	debugBufferFrame = -1;

	debugBufferExtent = size;
	// Phase F: allocate the full per pixel buffer only when this run can actually read it back -- a
	// dump was requested, RESTIR_GI2_DUMP_AT_SAVE is on, or a <saveFrame> is armed (the J_t statistics
	// read the buffer even with <debugDump> off).  Otherwise a single element dummy keeps the
	// descriptor valid and the default run pays ~160 B instead of 140.6 MiB.
	const bool needFullSize = (debugDumpUser != 0) || (debugDumpAtSave != 0) || (saveFrame >= 0) ||
	                          (!pendingSaveFrames.empty());
	debugBufferFullSize = needFullSize;
	const VkDeviceSize elementCount =
		needFullSize ? VkDeviceSize(size.width) * VkDeviceSize(size.height) : VkDeviceSize(1);
	const VkDeviceSize bufferSize = elementCount * VkDeviceSize(sizeof(shaderio::DebugPixel_ReSTIR_GI2));
	if (bufferSize == 0)
		return;

	VkBufferCreateInfo bufferInfo{ .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
								   .size = bufferSize,
								   .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT };
	VmaAllocationCreateInfo vmaInfo{};
	vmaInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
	vmaInfo.usage = VMA_MEMORY_USAGE_AUTO;
	vmaInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	NVVK_CHECK(Application::allocator.createBuffer(debugBuffer, bufferInfo, vmaInfo));
	NVVK_DBG_NAME(debugBuffer.buffer);
	LOGI("ReSTIR_GI2: debug buffer = %.2f MiB (%llu elements x %u B), %s\n",
		double(bufferSize) / (1024.0 * 1024.0), (unsigned long long)elementCount,
		(unsigned)sizeof(shaderio::DebugPixel_ReSTIR_GI2),
		needFullSize ? "full size (debug readback armed)" :
                       "1 element dummy (<debugDump> off and no save frame)");
}
//--------------------------------------------------------------------------------------------------
// Phase C acceptance: per pixel term statistics (<termStats> / RESTIR_GI2_TERM_STATS, default off).
//
// shadeMain stores one float2 per pixel, (direct, reservoir), where direct = emissive + NEE(x1) and
// reservoir = f(z)*W (or f(z)/p_source in mode 0), i.e. the two halves of the shaded result.  A float2
// per pixel rather than two atomic counters because atomicAdd on float needs VK_EXT_shader_atomic_float
// and a uint fixed point sum would overflow (1280x720 HDR luminances are far past 2^32).  The buffer
// is host visible + coherent, so logTermStats() is one map + one double sum + one memset.
//
// With the switch off only the 8 byte dummy element is allocated: the shader still declares the
// binding, so it has to be a valid buffer, but nothing is ever stored into it (pushConst.termStats is
// 0).  This keeps a shipping configuration at zero extra memory and zero extra traffic.
//--------------------------------------------------------------------------------------------------
void ReSTIR_GI2::createTermStatsBuffer(VkExtent2D size) {
	Application::allocator.destroyBuffer(termStatsBuffer);
	termStatsPixels = 0;

	const bool fullSize = (termStats != 0) && size.width != 0 && size.height != 0;
	const uint32_t elementCount = fullSize ? (size.width * size.height) : 1u;
	const VkDeviceSize bufferSize = VkDeviceSize(sizeof(float)) * 2 * VkDeviceSize(elementCount);

	VkBufferCreateInfo bufferInfo{ .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
								   .size = bufferSize,
								   .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT };
	VmaAllocationCreateInfo vmaInfo{};
	vmaInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
	vmaInfo.usage = VMA_MEMORY_USAGE_AUTO;
	vmaInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	NVVK_CHECK(Application::allocator.createBuffer(termStatsBuffer, bufferInfo, vmaInfo));
	NVVK_DBG_NAME(termStatsBuffer.buffer);

	// Zero it once: the first readback must not report uninitialised counters.
	void* mapped = nullptr;
	if (vmaMapMemory(Application::allocator, termStatsBuffer.allocation, &mapped) == VK_SUCCESS && mapped != nullptr) {
		std::memset(mapped, 0, size_t(bufferSize));
		vmaUnmapMemory(Application::allocator, termStatsBuffer.allocation);
	}
	termStatsPixels = fullSize ? elementCount : 0;

	if (termStats != 0) {
		LOGI("ReSTIR_GI2: term stats buffer: %u pixels x 8 B (%llu B, host visible), one line per frame\n",
			termStatsPixels, (unsigned long long)bufferSize);
	} else {
		LOGI("ReSTIR_GI2: term stats OFF (RESTIR_GI2_TERM_STATS unset): an 8 B dummy is bound, shadeMain "
			 "never stores into it\n");
	}
}
//--------------------------------------------------------------------------------------------------
// One "term stats" line per frame.  Called from preRender() of frame N + 1 after vkDeviceWaitIdle, so
// the buffer content belongs to frame N (exactly the <saveFrame> convention: Application::frameIndex
// == savedFrame + 1).  The buffer is cleared afterwards, so frame N + 1 starts from zero again.
//
// Both numbers are the *image mean* of the per pixel luminance (0..inf, linear HDR, no tonemap), and
// the two percentages are their shares of (direct + reservoir) = the mean shaded result, so they add
// up to 100%.  A NaN / inf pixel is reported instead of silently dropped.
//--------------------------------------------------------------------------------------------------
void ReSTIR_GI2::logTermStats(int dataFrame) {
	if (termStats == 0 || termStatsPixels == 0)
		return;
	if (termStatsBuffer.buffer == VK_NULL_HANDLE || termStatsBuffer.allocation == VK_NULL_HANDLE) {
		LOGW("ReSTIR_GI2: term stats requested but the buffer is not available\n");
		return;
	}

	void* mapped = nullptr;
	if (vmaMapMemory(Application::allocator, termStatsBuffer.allocation, &mapped) != VK_SUCCESS || mapped == nullptr) {
		LOGE("ReSTIR_GI2: vkMapMemory on the term stats buffer failed, no line written\n");
		return;
	}
	(void)Application::allocator.autoInvalidateBuffer(termStatsBuffer);

	const float* values = reinterpret_cast<const float*>(mapped);
	double directSum = 0.0;
	double reservoirSum = 0.0;
	uint32_t nonFinite = 0;
	for (uint32_t i = 0; i < termStatsPixels; ++i) {
		const float direct = values[2u * size_t(i) + 0u];
		const float reservoir = values[2u * size_t(i) + 1u];
		if (!std::isfinite(direct) || !std::isfinite(reservoir)) {
			++nonFinite;
			continue;
		}
		directSum += double(direct);
		reservoirSum += double(reservoir);
	}
	// Clear in place while the mapping is still open: the next frame accumulates from 0 again.
	std::memset(mapped, 0, size_t(sizeof(float)) * 2 * size_t(termStatsPixels));
	vmaUnmapMemory(Application::allocator, termStatsBuffer.allocation);

	const double pixels = double(termStatsPixels);
	const double directMean = directSum / pixels;
	const double reservoirMean = reservoirSum / pixels;
	const double total = directMean + reservoirMean;
	const double directPercent = (total > 0.0) ? (100.0 * directMean / total) : 0.0;
	const double reservoirPercent = (total > 0.0) ? (100.0 * reservoirMean / total) : 0.0;

	// The fixed acceptance format.  Do not change the field names / order: the Phase C acceptance
	// reads 'direct = X (P%), reservoir = Y (Q%)' straight out of the log.
	LOGI("ReSTIR_GI2: term stats (frame %d): direct = %.6f (%.2f%%), reservoir = %.6f (%.2f%%)\n", dataFrame,
		directMean, directPercent, reservoirMean, reservoirPercent);
	if (nonFinite != 0)
		LOGW("ReSTIR_GI2: term stats (frame %d): %u of %u pixels had a non finite term and were skipped\n",
			dataFrame, nonFinite, termStatsPixels);
}
//--------------------------------------------------------------------------------------------------
// Phase D follow-up: per pixel spatial-pass MIS statistics (<misStats> / RESTIR_GI2_MIS_STATS, off by
// default).  spatialMain stores three float4 per pixel; see the record layout at the misStatsBuffer
// declaration in ReSTIR_GI2_common.slang.  Host visible + coherent, exactly like the term statistics
// buffer; with the switch off only one 48 B dummy element exists, because the shader always declares
// the binding.  Measurement only: no weight, sample or random number depends on it.
//--------------------------------------------------------------------------------------------------
void ReSTIR_GI2::createMisStatsBuffer(VkExtent2D size) {
	Application::allocator.destroyBuffer(misStatsBuffer);
	misStatsPixels = 0;

	const bool fullSize = (misStats != 0) && size.width != 0 && size.height != 0;
	const uint32_t elementCount = fullSize ? (size.width * size.height) : 1u;
	const VkDeviceSize bufferSize = VkDeviceSize(sizeof(float)) * 16 * VkDeviceSize(elementCount);

	VkBufferCreateInfo bufferInfo{ .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
								   .size = bufferSize,
								   .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT };
	VmaAllocationCreateInfo vmaInfo{};
	vmaInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
	vmaInfo.usage = VMA_MEMORY_USAGE_AUTO;
	vmaInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	NVVK_CHECK(Application::allocator.createBuffer(misStatsBuffer, bufferInfo, vmaInfo));
	NVVK_DBG_NAME(misStatsBuffer.buffer);

	// Zero it once: the first readback must not report uninitialised counters.
	void* mapped = nullptr;
	if (vmaMapMemory(Application::allocator, misStatsBuffer.allocation, &mapped) == VK_SUCCESS && mapped != nullptr) {
		std::memset(mapped, 0, size_t(bufferSize));
		vmaUnmapMemory(Application::allocator, misStatsBuffer.allocation);
	}
	misStatsPixels = fullSize ? elementCount : 0;

	if (misStats != 0) {
		LOGI("ReSTIR_GI2: MIS stats buffer: %u pixels x 64 B (%llu B, host visible), six lines per frame\n",
			misStatsPixels, (unsigned long long)bufferSize);
	} else {
		LOGI("ReSTIR_GI2: MIS stats OFF (RESTIR_GI2_MIS_STATS unset): a 64 B dummy is bound, spatialMain "
			 "never stores into it\n");
	}
}
//--------------------------------------------------------------------------------------------------
// Six "mis stats" lines per frame, called from preRender() of frame N + 1 (the buffer belongs to frame
// N, same convention as logTermStats()).  Only pixels that actually ran the spatial merge are counted
// (C >= 1; the pass leaves C = 0 everywhere it takes the pass-through early out).  The four lines are:
//   1. sumMSurviving (mean / min / p1 / p5) + the merged pixel count
//   2. rejectedAfterMIS total + the per reason split + the mean per merged pixel
//   3. sumMSurviving bucketed by the pixel's rejected candidate count (0 / 1 / 2 / >=3)
//   4. C_used / C_valid (mean / min / p1 / p5 / p50 / p95) + the same ratio bucketed by C = 2 / 3 / 4
//   5. the weight bookkeeping: mean misSum, mean m_c, mean zero-weight candidate count, the share of
//      pixels where a neighbour replaced the canonical sample, and the mean C
//--------------------------------------------------------------------------------------------------
void ReSTIR_GI2::logMisStats(int dataFrame) {
	if (misStats == 0 || misStatsPixels == 0)
		return;
	if (misStatsBuffer.buffer == VK_NULL_HANDLE || misStatsBuffer.allocation == VK_NULL_HANDLE) {
		LOGW("ReSTIR_GI2: MIS stats requested but the buffer is not available\n");
		return;
	}

	void* mapped = nullptr;
	if (vmaMapMemory(Application::allocator, misStatsBuffer.allocation, &mapped) != VK_SUCCESS || mapped == nullptr) {
		LOGE("ReSTIR_GI2: vkMapMemory on the MIS stats buffer failed, no line written\n");
		return;
	}
	(void)Application::allocator.autoInvalidateBuffer(misStatsBuffer);
	const float* values = reinterpret_cast<const float*>(mapped);

	std::vector<float> sumSurviving;
	sumSurviving.reserve(misStatsPixels);
	double   sumSum = 0.0;
	float    minSum = std::numeric_limits<float>::infinity();
	double   bucketSum[4] = { 0.0, 0.0, 0.0, 0.0 };
	uint32_t bucketCount[4] = { 0, 0, 0, 0 };
	double   rejectedTotal = 0.0;
	double   reasonTotal[4] = { 0.0, 0.0, 0.0, 0.0 };
	double   misSumTotal = 0.0;
	double   misWeightCurTotal = 0.0;
	double   zeroWeightTotal = 0.0;
	double   selectedTotal = 0.0;
	double   cTotal = 0.0;
	uint32_t merged = 0;
	// Phase D follow-up #2: the C_used / C_valid ledger (see the C_valid record at the declaration).
	std::vector<float> ratios;
	ratios.reserve(misStatsPixels);
	double   ratioSum = 0.0;
	float    ratioMin = std::numeric_limits<float>::infinity();
	double   ratioSumByC[5] = { 0.0, 0.0, 0.0, 0.0, 0.0 };
	uint32_t ratioCountByC[5] = { 0, 0, 0, 0, 0 };
	double   cValidSum = 0.0;
	double   nearSpecularTotal = 0.0;   // Phase B guard counter (rec3.w)

	for (uint32_t i = 0; i < misStatsPixels; ++i) {
		const float* r0 = values + 16u * size_t(i);
		const float  C = r0[3];
		if (!(C >= 1.0f))
			continue;   // pass-through pixel: the pass wrote no record (C stays 0)
		const float sumSurv = r0[0];
		const float rejected = r0[2];
		if (!std::isfinite(sumSurv) || !std::isfinite(rejected))
			continue;

		++merged;
		sumSurviving.push_back(sumSurv);
		sumSum += double(sumSurv);
		minSum = std::min(minSum, sumSurv);
		const int bucket = int(std::clamp(rejected, 0.0f, 3.0f));
		bucketSum[bucket] += double(sumSurv);
		++bucketCount[bucket];
		const float ratio = r0[13];
		if (std::isfinite(ratio)) {
			ratios.push_back(ratio);
			ratioSum += double(ratio);
			ratioMin = std::min(ratioMin, ratio);
			const int cBucket = int(std::clamp(C, 0.0f, 4.0f));
			ratioSumByC[cBucket] += double(ratio);
			++ratioCountByC[cBucket];
			cValidSum += double(r0[12]);
			nearSpecularTotal += double(r0[15]);
		}
		rejectedTotal += double(rejected);
		for (int r = 0; r < 4; ++r)
			reasonTotal[r] += double(r0[4 + r]);
		misSumTotal += double(r0[1]);
		misWeightCurTotal += double(r0[8]);
		zeroWeightTotal += double(r0[9]);
		selectedTotal += double(r0[10]);
		cTotal += double(C);
	}

	// Clear in place while the mapping is still open: the next frame starts from 0 again.
	std::memset(mapped, 0, size_t(sizeof(float)) * 16 * size_t(misStatsPixels));
	vmaUnmapMemory(Application::allocator, misStatsBuffer.allocation);

	if (merged == 0) {
		LOGW("ReSTIR_GI2: mis stats (frame %d): no pixel wrote a record (mode 0, or no canonical sample)\n",
			dataFrame);
		return;
	}

	// Quantiles without a full sort (one float per merged pixel).
	std::vector<float> scratch = sumSurviving;
	auto quantile = [&scratch](double q) {
		if (scratch.empty())
			return 0.0f;
		const size_t k = size_t(q * double(scratch.size() - 1));
		std::nth_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(k), scratch.end());
		return scratch[k];
	};
	const double mean = sumSum / double(merged);
	const double share = 100.0 * double(merged) / double(misStatsPixels);

	// The fixed acceptance format (do not reorder the fields; the Phase D follow-up parses them).
	LOGI("ReSTIR_GI2: mis stats (frame %d): sumMSurviving mean = %.9f  min = %.9f  p1 = %.9f  p5 = %.9f  "
		 "(over %u merged px of %u = %.2f%% of the image)\n",
		dataFrame, mean, double(minSum), double(quantile(0.01)), double(quantile(0.05)), merged, misStatsPixels,
		share);
	// The C_used / C_valid diagnostic: the MIS denominator uses the constant proxy (C - 1) while
	// C_valid counts only the sources that could actually produce y (canonical + J > 0 && visible && cos > 0).
	if (!ratios.empty()) {
		std::vector<float> ratioScratch = ratios;
		auto ratioQuantile = [&ratioScratch](double q) {
			const size_t k = size_t(q * double(ratioScratch.size() - 1));
			std::nth_element(ratioScratch.begin(), ratioScratch.begin() + static_cast<std::ptrdiff_t>(k),
							 ratioScratch.end());
			return ratioScratch[k];
		};
		LOGI("ReSTIR_GI2: mis stats (frame %d): C_used/C_valid mean = %.6f  min = %.6f  p1 = %.6f  p5 = %.6f  "
			 "p50 = %.6f  p95 = %.6f  (mean C_used %.3f, mean C_valid %.3f)\n",
			dataFrame, ratioSum / double(ratios.size()), double(ratioMin), double(ratioQuantile(0.01)),
			double(ratioQuantile(0.05)), double(ratioQuantile(0.50)), double(ratioQuantile(0.95)),
			cTotal / double(merged), cValidSum / double(merged));
		LOGI("ReSTIR_GI2: mis stats (frame %d): C_used/C_valid by C: C=2 %.6f (n %u)  C=3 %.6f (n %u)  "
			 "C=4 %.6f (n %u)\n",
			dataFrame,
			ratioCountByC[2] ? ratioSumByC[2] / double(ratioCountByC[2]) : 0.0, ratioCountByC[2],
			ratioCountByC[3] ? ratioSumByC[3] / double(ratioCountByC[3]) : 0.0, ratioCountByC[3],
			ratioCountByC[4] ? ratioSumByC[4] / double(ratioCountByC[4]) : 0.0, ratioCountByC[4]);
	}
	LOGI("ReSTIR_GI2: mis stats (frame %d): rejectedAfterMIS total = %.0f (jacobian %.0f, cos/dist %.0f, "
		 "visibility %.0f, environment %.0f); mean per merged px = %.4f; Phase B near-specular guard = %.0f\n",
		dataFrame, rejectedTotal, reasonTotal[0], reasonTotal[1], reasonTotal[2], reasonTotal[3],
		rejectedTotal / double(merged), nearSpecularTotal);
	LOGI("ReSTIR_GI2: mis stats (frame %d): sumMSurviving by rejected count: k=0 %.9f (n %u)  k=1 %.9f (n %u)  "
		 "k=2 %.9f (n %u)  k>=3 %.9f (n %u)\n",
		dataFrame, bucketCount[0] ? bucketSum[0] / double(bucketCount[0]) : 0.0, bucketCount[0],
		bucketCount[1] ? bucketSum[1] / double(bucketCount[1]) : 0.0, bucketCount[1],
		bucketCount[2] ? bucketSum[2] / double(bucketCount[2]) : 0.0, bucketCount[2],
		bucketCount[3] ? bucketSum[3] / double(bucketCount[3]) : 0.0, bucketCount[3]);
	LOGI("ReSTIR_GI2: mis stats (frame %d): misSum mean = %.9f  m_c mean = %.9f  zero-weight candidates "
		 "mean = %.3f  neighbour selected on %.2f%% of the merged px  C mean = %.3f\n",
		dataFrame, misSumTotal / double(merged), misWeightCurTotal / double(merged),
		zeroWeightTotal / double(merged), 100.0 * selectedTotal / double(merged), cTotal / double(merged));
}
// M5a: one line that makes the "the third 147 MB buffer is really gone" claim checkable from the log.
// It reports what VMA actually handed out for the two live buffers (Buffer::allocMemSize /
// allocMemTotalSize, i.e. allocation and block size) and the VMA heap usage at this point, and derives
// the counterfactual three buffer total from the same measured per buffer number.
void ReSTIR_GI2::logPixelDataMemory(VkExtent2D size) {
	const VkDeviceSize requested = VkDeviceSize(sizeof(shaderio::PixelData_ReSTIR_GI2)) * VkDeviceSize(size.width) * VkDeviceSize(size.height);
	const VkDeviceSize historyBytes = pixelDataBuffers[kPixelDataHistory].allocMemSize;
	const VkDeviceSize workspaceBytes = pixelDataBuffers[kPixelDataWorkspace].allocMemSize;
	const VkDeviceSize liveBytes = historyBytes + workspaceBytes;
	const double       mib = 1.0 / (1024.0 * 1024.0);

	VmaBudget budgets[VK_MAX_MEMORY_HEAPS]{};
	vmaGetHeapBudgets(Application::allocator, budgets);

	// Report the (single, real) device local heap the two buffers live in; on multi heap systems the
	// largest usage is the one that matters for this renderer.
	VkDeviceSize heapUsage = 0;
	VkDeviceSize heapBudget = 0;
	for (uint32_t i = 0; i < VK_MAX_MEMORY_HEAPS; ++i) {
		if (budgets[i].usage > heapUsage) {
			heapUsage = budgets[i].usage;
			heapBudget = budgets[i].budget;
		}
	}

	LOGI("ReSTIR_GI2: M5a pixel data memory at %ux%u: PixelData = %llu B x %llu pixels = %.2f MiB per buffer; "
		"live ping pong = 2 buffers (H %llu B + W %llu B = %.2f MiB); pre-M5a layout was 3 buffers = %.2f MiB, "
		"so the removed spatial buffer frees %.2f MiB; VMA device heap usage %.2f / %.2f MiB\n",
		size.width, size.height, (unsigned long long)sizeof(shaderio::PixelData_ReSTIR_GI2),
		(unsigned long long)(VkDeviceSize(size.width) * VkDeviceSize(size.height)), double(requested) * mib,
		(unsigned long long)historyBytes, (unsigned long long)workspaceBytes, double(liveBytes) * mib,
		double(liveBytes) * 1.5 * mib, double(liveBytes) * 0.5 * mib,
		double(heapUsage) * mib, double(heapBudget) * mib);
}
//--------------------------------------------------------------------------------------------
void ReSTIR_GI2::requestReset() {
	pendingReset = true;
}
//--------------------------------------------------------------------------------------------------
// Test hook: scripted camera pan (M2 criterion "ghosting", reused by M4).
//
// This is NOT a product feature, it only exists so the temporal reprojection can be driven by a
// fixed, scriptable camera trajectory: the camera slides `cameraPanPixels` pixels per frame along
// its right vector for the first `cameraPanFrames` frames and then holds still.
//
// The offset is a *pure function of the frame index* (no accumulated state), which is what lets
// createGBuffers() rebuild the previous frame's panned view projection exactly for the velocity
// pass.  `cameraPanPixels == 0` (the default) returns the zero vector and touches nothing.
//
// Conversion pixels -> world: at the focus distance d (the orbit pivot the user rotates around) the
// view plane is 2 * d * tan(fovY / 2) world units high and spans the whole frame height, so
//   worldPerPixel = 2 * d * tan(fovY / 2) / screenHeight   [m / px]
// with fovY the *vertical* field of view in radians (nvutils::CameraManipulator::getRadFov()).
//--------------------------------------------------------------------------------------------------
glm::vec3 ReSTIR_GI2::cameraPanWorldOffset(int panFrameIndex) {
	if (cameraPanPixels == 0 || cameraPanFrames <= 0 || panFrameIndex <= 0) return glm::vec3(0.0f);

	const int panFrame = std::min(panFrameIndex, cameraPanFrames);

	// Camera right in world space: the view matrix is a rigid transform, so the first row/column of
	// its inverse is the right axis.
	const glm::vec3 right = glm::normalize(glm::vec3(glm::inverse(cameraPanBaseView)[0]));

	const VkExtent2D extent = gBuffers.getSize();
	const float screenHeight = float(extent.height != 0 ? extent.height : pushConstant.screenSize.y);
	if (!(screenHeight > 0.0f))
		return glm::vec3(0.0f);

	const Scene& scene = Application::sceneResource;
	const float focusDistance = glm::length(scene.cameraManip->getCenter() - cameraPanBaseEye);
	const float fovY = scene.cameraManip->getRadFov();
	if (!(focusDistance > 1e-6f) || !(fovY > 1e-6f))
		return glm::vec3(0.0f);

	const float worldPerPixel = 2.0f * focusDistance * glm::tan(0.5f * fovY) / screenHeight;
	if (!(worldPerPixel > 0.0f) || !std::isfinite(worldPerPixel))
		return glm::vec3(0.0f);

	return right * (float(cameraPanPixels * panFrame) * worldPerPixel);
}
glm::mat4 ReSTIR_GI2::cameraPanViewProj(int panFrameIndex) {
	const glm::vec3 offset = cameraPanWorldOffset(panFrameIndex);
	// Translating the camera by +offset in world space gives view_new = view_old * T(-offset).
	const glm::mat4 view = cameraPanBaseView * glm::translate(glm::mat4(1.0f), -offset);
	return cameraPanBaseProj * view;
}
void ReSTIR_GI2::applyCameraPan(Scene& scene) {
	// Default: completely inert, not even the base matrices are touched.
	if (cameraPanPixels == 0) return;

	// Scene::preRender() has just rebuilt sceneInfo from the camera manipulator; that is the
	// unpanned camera of *this* frame and it is also the base the previous frame's pan is
	// reconstructed from (see cameraPanViewProj()).
	cameraPanBaseView = scene.sceneInfo.viewMatrix;
	cameraPanBaseProj = scene.sceneInfo.projMatrix;
	cameraPanBaseEye = scene.sceneInfo.cameraPosition;

	const glm::vec3 offset = cameraPanWorldOffset(Application::frameIndex);
	if (offset == glm::vec3(0.0f)) return;

	const glm::mat4 view = cameraPanBaseView * glm::translate(glm::mat4(1.0f), -offset);
	scene.sceneInfo.viewMatrix = view;
	scene.sceneInfo.viewInvMatrix = glm::inverse(view);
	scene.sceneInfo.viewProjMatrix = cameraPanBaseProj * view;
	scene.sceneInfo.cameraPosition = cameraPanBaseEye + offset;

	// IMPORTANT: Application::sceneResource.cameraManip is deliberately left untouched.
	// Scene::preRender() derives scene.cameraChange (-> ReSTIR_GI2::resetFrame(), which restarts the
	// temporal history) by comparing the *manipulator's* view matrix against the previous frame's,
	// so a programmatic pan must not write it.  The pan is therefore invisible to the change
	// detector and does not reset frameIndex / the ping pong history buffer / M.
}
// M5a test hook: scripted resize.  Application::onResize() always forwards <resolution>
// (renderResolution), so no window / xml action can drive the renderer to a *different* render size,
// which left the resize path (buffer re-allocation, dispatch extent, history reset) untested.  This
// hook calls the very same resize() the application calls, once, on the frame named by
// RESTIR_GI2_RESIZE_AT_FRAME, with the size from RESTIR_GI2_RESIZE_SIZE.  Both unset = no effect at all.
void ReSTIR_GI2::applyScriptedResize() {
	if (resizeTestDone || resizeTestFrame < 0 || resizeTestExtent.width == 0 || resizeTestExtent.height == 0) return;
	if (Application::frameIndex != resizeTestFrame) return;

	resizeTestDone = true;
	// resize() destroys and recreates the G-buffers, the M5a ping pong pair and the debug buffer, so
	// the GPU has to be idle: preRender() runs after Application::onPreRender(), but the previous
	// frame's command buffer may still be executing.
	vkDeviceWaitIdle(Application::app->getDevice());

	VkCommandBuffer cmd = Application::app->createTempCmdBuffer();
	resize(cmd, resizeTestExtent);
	Application::app->submitAndWaitTempCmdBuffer(cmd);

	LOGI("ReSTIR_GI2: scripted resize to %ux%u at frame %d (resize() calls resetFrame(): the frame "
		"recorded now is frameIndex %d, the first frame at the new size; it is snapshotted as "
		"SAVE_FRAME=%d if that entry is still pending)\n",
		resizeTestExtent.width, resizeTestExtent.height, resizeTestFrame, Application::frameIndex,
		Application::frameIndex);
}
void ReSTIR_GI2::collectTimingResults() {
	constexpr int kPasses = 3;
	const char* passName[kPasses] = {
		"initial (canonical sample)",
		"spatial (temporal merge + k neighbours + pairwise MIS)",
		"shade (f(z) * W -> outImage)",
	};

	std::vector<double> passNs[kPasses];
	for (int p = 0; p < kPasses; ++p)
		passNs[p].reserve(kTimingSampleFrames);

	if (!timingCpuFallback) {
		const VkDeviceSize byteCount = VkDeviceSize(timingTicks.size()) * sizeof(uint64_t);
		const VkResult result = vkGetQueryPoolResults(Application::app->getDevice(), timingPool, 0,
			uint32_t(timingTicks.size()), size_t(byteCount), timingTicks.data(), sizeof(uint64_t),
			VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
		if (result != VK_SUCCESS) {
			LOGE("ReSTIR_GI2: M5a-2 timing: vkGetQueryPoolResults failed (%d), no timing table\n", int(result));
			timingActive = false;
			timingDone = true;
			if (timingPool != VK_NULL_HANDLE) {
				vkDestroyQueryPool(Application::app->getDevice(), timingPool, nullptr);
				timingPool = VK_NULL_HANDLE;
			}
			return;
		}
		for (int f = 0; f < kTimingSampleFrames; ++f) {
			const size_t base = size_t(kTimingWarmupFrames + f) * kTimingSlotsPerFrame;
			for (int p = 0; p < kPasses; ++p) {
				const uint64_t begin = timingTicks[base + size_t(p)];
				const uint64_t end = timingTicks[base + size_t(p) + 1];
				passNs[p].push_back(double(end > begin ? end - begin : 0u) * timingPeriodNs);
			}
		}
	}
	else {
		for (int f = 0; f < kTimingSampleFrames; ++f) {
			const size_t base = size_t(kTimingWarmupFrames + f) * kTimingSlotsPerFrame;
			for (int p = 0; p < kPasses; ++p)
				passNs[p].push_back(timingCpuMs[base + size_t(p)] * 1.0e6);  // ms -> ns
		}
	}

	auto median = [](const std::vector<double>& values) {
		if (values.empty())
			return 0.0;
		std::vector<double> sorted = values;
		std::sort(sorted.begin(), sorted.end());
		const size_t n = sorted.size();
		return (n % 2u != 0u) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
		};

	// Per frame total and per frame share, so the reported numbers are shares (comparable across
	// sessions) rather than absolute ms (the GPU clock is not locked during a run).
	std::vector<double>   totals;
	std::vector<double>   share[kPasses];
	std::vector<double>   shareMin(kPasses, 1.0e30), shareMax(kPasses, -1.0e30);
	std::vector<double>   shareMedian(kPasses, 0.0), nsMedian(kPasses, 0.0);
	totals.reserve(kTimingSampleFrames);
	for (int p = 0; p < kPasses; ++p)
		share[p].reserve(kTimingSampleFrames);

	for (int f = 0; f < kTimingSampleFrames; ++f) {
		const double total = passNs[0][f] + passNs[1][f] + passNs[2][f];
		totals.push_back(total);
		for (int p = 0; p < kPasses; ++p) {
			const double value = (total > 0.0) ? 100.0 * passNs[p][f] / total : 0.0;
			share[p].push_back(value);
			shareMin[p] = std::min(shareMin[p], value);
			shareMax[p] = std::max(shareMax[p], value);
		}
	}
	for (int p = 0; p < kPasses; ++p) {
		shareMedian[p] = median(share[p]);
		nsMedian[p] = median(passNs[p]);
	}
	const double totalMedian = median(totals);

	const char* mode = timingCpuFallback ? "CPU fallback: recording time, not GPU time"
		: "GPU timestamps, share of the GI compute chain";
	LOGI("ReSTIR_GI2: M5a-2 per pass timing over %d frames (%s; warmup %d frames dropped):\n",
		kTimingSampleFrames, mode, kTimingWarmupFrames);
	for (int p = 0; p < kPasses; ++p) {
		LOGI("ReSTIR_GI2: M5a-2   %-38s share median %5.1f%%   min %5.1f%%   max %5.1f%%   (median %.0f us, indicative only)\n",
			passName[p], shareMedian[p], shareMin[p], shareMax[p], nsMedian[p] / 1000.0);
	}
	LOGI("ReSTIR_GI2: M5a-2   %-38s %5.1f%% (the three shares sum to 100%%)   median total %.0f us\n",
		"total = sum of the 3 passes", 100.0, totalMedian / 1000.0);
	LOGI("ReSTIR_GI2: M5a-2 note: compare the *shares*, not the us column (the GPU clock is not locked "
		"between runs); the timing hook ran once and is now off\n");

	timingActive = false;
	timingDone = true;
	if (timingPool != VK_NULL_HANDLE) {
		vkDestroyQueryPool(Application::app->getDevice(), timingPool, nullptr);
		timingPool = VK_NULL_HANDLE;
	}
}

void ReSTIR_GI2::writeLightHistogram(int dataFrame, const std::string& tag) {
	if (lightHistogram == 0)
		return;
	if (lightHistogramBuffer.buffer == VK_NULL_HANDLE || lightHistogramBuffer.allocation == VK_NULL_HANDLE ||
		lightHistogramLightCount == 0) {
		LOGW("ReSTIR_GI2: light histogram requested but there is nothing to report (lights %u); the scene has no "
			"<light> entry in the first LIGHT_COUNT slots, so NEE never runs\n",
			lightHistogramLightCount);
		return;
	}

	void* mapped = nullptr;
	if (vmaMapMemory(Application::allocator, lightHistogramBuffer.allocation, &mapped) != VK_SUCCESS || mapped == nullptr) {
		LOGE("ReSTIR_GI2: vkMapMemory on the light histogram buffer failed, no histogram written\n");
		return;
	}
	(void)Application::allocator.autoInvalidateBuffer(lightHistogramBuffer);

	const uint32_t* counts = reinterpret_cast<const uint32_t*>(mapped);
	std::vector<uint32_t> values(counts, counts + lightHistogramLightCount);
	vmaUnmapMemory(Application::allocator, lightHistogramBuffer.allocation);

	uint64_t sum = 0;
	uint32_t minCount = UINT32_MAX;
	uint32_t maxCount = 0;
	for (const uint32_t value : values) {
		sum += value;
		minCount = std::min(minCount, value);
		maxCount = std::max(maxCount, value);
	}
	lightHistogramCalls = uint32_t(std::min<uint64_t>(sum, UINT32_MAX));

	// The required one line: light histogram (N lights): [c0 c1 ...]  min=.. max=.. max/min=..
	std::string list;
	list.reserve(size_t(lightHistogramLightCount) * 8);
	for (uint32_t i = 0; i < values.size(); ++i) {
		if (i != 0)
			list += ' ';
		list += std::to_string(values[i]);
	}
	const double maxOverMin = (minCount > 0) ? double(maxCount) / double(minCount) : 0.0;
	if (minCount == 0) {
		LOGW("ReSTIR_GI2: light histogram (frame %d): %u of %u lights were NEVER selected -> uniform light "
			"selection is broken (or the light list did not load)\n",
			dataFrame, (uint32_t)std::count(values.begin(), values.end(), 0u), lightHistogramLightCount);
		LOGI("ReSTIR_GI2: light histogram (%u lights): [%s]  min=%u  max=%u  max/min=inf  (frame %d, "
			"cumulative over %d NEE calls)\n",
			lightHistogramLightCount, list.c_str(), minCount, maxCount, dataFrame, lightHistogramCalls);
	}
	else {
		LOGI("ReSTIR_GI2: light histogram (%u lights): [%s]  min=%u  max=%u  max/min=%.3f  (frame %d, "
			"cumulative over %d NEE calls)\n",
			lightHistogramLightCount, list.c_str(), minCount, maxCount, maxOverMin, dataFrame, lightHistogramCalls);
	}

	// A separate file on purpose: the 17 column debug dump format must not change.
	const std::filesystem::path path = std::filesystem::path(nvutils::getExecutablePath())
		.replace_filename("restir_gi2_lighthist" + tag + ".txt");
	std::ofstream file(path);
	if (!file.is_open()) {
		LOGE("ReSTIR_GI2: could not open %s\n", path.string().c_str());
		return;
	}
	file << "# ReSTIR_GI2 light selection histogram (uniform light selection, counted at the selection\n"
		<< "# point of evalNEE, so this is not visibility weighted)\n";
	file << "# frame " << dataFrame << "  lights " << lightHistogramLightCount << "  NEE calls "
		<< lightHistogramCalls << "  min " << minCount << "  max " << maxCount << "  max/min "
		<< (minCount > 0 ? std::to_string(maxOverMin) : std::string("inf")) << '\n';
	file << "# index count share\n";
	for (uint32_t i = 0; i < values.size(); ++i) {
		const double share = (sum > 0) ? double(values[i]) / double(sum) : 0.0;
		file << i << ' ' << values[i] << ' ' << share << '\n';
	}
	file.close();
	LOGI("ReSTIR_GI2: wrote %s (%u lights, frame %d)\n", path.string().c_str(), lightHistogramLightCount, dataFrame);
}
void ReSTIR_GI2::writeDebugDump(int dataFrame, const std::string& tag) {
	if (!debugBufferFullSize) {
		LOGW("ReSTIR_GI2: debug buffer is a 1 element dummy (it was created before a dump / save frame was "
		     "armed); restart with <debugDump> / RESTIR_GI2_DEBUG_DUMP or SAVE_FRAME set\n");
		return;
	}
	const VkExtent2D extent = gBuffers.getSize();
	if (debugBuffer.buffer == VK_NULL_HANDLE || debugBuffer.allocation == VK_NULL_HANDLE) {
		LOGE("ReSTIR_GI2: debug buffer is not available, no debug dump written\n");
		return;
	}

	// M5a: the dump has to describe the state of exactly the buffer shadeMain shaded on the saved
	// frame, i.e. H (the history element of the ping pong pair).  The reservoir columns (W, M, pHat,
	// weightSum) are written by initialMain + spatialMain into that buffer and linearColor by shadeMain
	// *while reading it*, so the dump is only meaningful for that buffer.  shadePass() recorded both the
	// index and the VkBuffer it resolved to; a mismatch (a stale index, or a resize that re-created the
	// buffers between the write and this dump) would silently describe the workspace buffer or the
	// previous frame's data, so the dump is refused instead of written.
	const int      shadeInputIndex = debugShadeInputIndex;
	const VkBuffer shadeInputBuffer = (shadeInputIndex == kPixelDataHistory || shadeInputIndex == kPixelDataWorkspace)
		? pixelDataBufferAt(shadeInputIndex).buffer.buffer
		: VK_NULL_HANDLE;
	if (debugShadeInputBuffer == VK_NULL_HANDLE || shadeInputBuffer != debugShadeInputBuffer) {
		LOGE("ReSTIR_GI2: refusing the debug dump of frame %d: dump buffer (%s) does not match the shade "
			"input (idx %d); the debug buffer describes a different ping pong buffer than shadeMain read\n",
			dataFrame,
			debugShadeInputBuffer == pixelDataBuffers[kPixelDataWorkspace].buffer.buffer ? "workspace W" : "unknown",
			shadeInputIndex);
		return;
	}
	LOGI("ReSTIR_GI2: dump buffer == shade input (idx %d, %s), frame %d, VkBuffer %p\n",
		shadeInputIndex, shadeInputIndex == kPixelDataHistory ? "history H" : "workspace W", dataFrame,
		(void*)debugShadeInputBuffer);

	void* mapped = nullptr;
	if (vmaMapMemory(Application::allocator, debugBuffer.allocation, &mapped) != VK_SUCCESS || mapped == nullptr) {
		LOGE("ReSTIR_GI2: vkMapMemory on the debug buffer failed, no debug dump written\n");
		return;
	}
	// No-op on the coherent memory we asked for, kept for correctness if that ever changes.
	(void)Application::allocator.autoInvalidateBuffer(debugBuffer);

	const shaderio::DebugPixel_ReSTIR_GI2* pixels =
		reinterpret_cast<const shaderio::DebugPixel_ReSTIR_GI2*>(mapped);

	// `tag` is empty for the historical single value name; a <saveFrame> list adds _f<N>.
	std::filesystem::path path = std::filesystem::path(nvutils::getExecutablePath())
		.replace_filename("restir_gi2_debug" + tag + ".txt");
	std::ofstream file(path);
	if (!file.is_open()) {
		LOGE("ReSTIR_GI2: could not open %s\n", path.string().c_str());
		vmaUnmapMemory(Application::allocator, debugBuffer.allocation);
		return;
	}

	file << extent.width << ' ' << extent.height << ' ' << pushConstant.mode << ' ' << dataFrame << '\n';

	// Only a strided grid of pixels is dumped (~900 lines at the default stride 32, 25% of the image
	// at stride 2, every pixel at stride 1), never a subsample of the image data itself.
	// Columns (60): x y W p_source M pHat m_prev m_c pHatCurPrev J_t lr lg lb
	//          m_c_spatial C sumM_j weightSum matIdx cosX1 depthX1
	//          c0W c0J c0Pcur c0Pleft c0M c0Vis  c1W c1J c1Pcur c1Pleft c1M c1Vis
	//          c2W c2J c2Pcur c2Pleft c2M c2Vis  w_c sumWj  pHatCanonical
	//          c0Psrc c1Psrc c2Psrc c0M_j c1M_j c2M_j  c0x1x c0x1y c0x1z
	//          c0PleftC c1PleftC c2PleftC sumPleftC  c0J* c1J* c2J*
	//          misSumAtYc canonSkipped canonRejected
	//   (the first six are the M1 layout, m_prev/m_c/pHatCurPrev/J_t are the M2 temporal MIS self
	//    check, lr/lg/lb are the SPEC 3.6 linear HDR radiance that the unbiased energy test has to
	//    use instead of the tonemapped 8-bit image -- with RESTIR_GI2_DUMP_ACCUM=1 these three hold
	//    the accumulated/converged color instead -- the next four are the M3 spatial merge:
	//    m_c = m_c(Y_c) of Eq 38 branch (2), C = 1 + k candidate count, sum_j m_j(Y_j), and the final
	//    sum_i w_i which must satisfy W * pHat == weightSum exactly, SPEC 1 / 3.1).
	//    m_c(Y_c) and sum_j m_j(Y_j) are evaluated on *different* samples, so their sum is NOT 1 any
	//    more (sum_i m_i = 1 is a same-y identity, and Eq 7 asks every candidate on its own Y_i).
	//    matIdx/cosX1/depthX1 (Phase D) = x1 material index (-1 = no surface), dot(wi_canonical, n1)
	//    (0 = no canonical direction), |x1 - cameraPosition| in m.
	//    The next 20 columns are Phase E: three per-candidate slots (W_j, J_j, p_hat_cur, p_hat_<-j,
	//    m_j, visibility; an unused slot has J = 0) followed by w_c = m_c * weightSum_t and
	//    sum_j w_j.  p_hat_sel is not duplicated: column 5 (pHat) already is it.
	//    The next 6 columns (Step 2 attribution, dump only) are p_source_j of slots 0/1/2 followed
	//    by M_j of slots 0/1/2, so W_j * p_source_j == 1 and rho_j = p_source_c / p_source_j can be
	//    checked offline.  Columns 0..39 are byte for byte what they always were.
	//    The next 3 columns (anchor, dump only) are the world space x1 the pixel shaded
	//    (hitPosX1.x/y/z), so an analytic fixture is evaluated at the measured geometry instead of a
	//    camera reprojection.  Columns 0..45 are byte for byte what they were before this append.
	//    The appended 10 columns are the canonical MIS round (dump only): p_hat_{<-j}(Y_c) of slots
	//    0/1/2 and their sum, J* of slots 0/1/2, then the step ③ sum misSumAtYc, the step ④ early out
	//    flag (1 = p_hat(Y_c) == 0, so m_c = 1/C and no canonical term was evaluated) and the number of
	//    rejected canonical terms.  Columns 0..49 are byte for byte what they were before this append.
	//    DEBUG_DUMP = 0 means none of the appended columns is ever written.)
	const uint32_t gridStep = uint32_t(std::clamp(debugDumpStride, 1, 64));
	const uint32_t gridWidth = (extent.width + gridStep - 1) / gridStep;
	const uint32_t gridHeight = (extent.height + gridStep - 1) / gridStep;
	char line[2048];   // 61 columns, Phase E + Step 2 attribution + anchor x1 + canonical pHat + canonical MIS
	uint32_t gridPointCount = 0;
	// Statistics for the temporal MIS self check (SPEC 4.2): on a static scene every pixel that did
	// merge a temporal candidate must report m_prev == c / (1 + c), i.e. 20/21 once c = min(M,20) = 20.
	uint32_t mergedCount = 0;
	bool     mergedAtCap = false;
	double   misWeightSum = 0.0;
	float    misWeightMin = 1.0f;
	float    misWeightMax = 0.0f;
	// Statistics for the spatial merge self check (SPEC 4.2/4.3).
	uint32_t spatialMergedCount = 0;
	double   spatialMisWeightSum = 0.0;
	float    spatialMisWeightMin = 1.0f;
	float    spatialMisWeightMax = 0.0f;
	// Canonical round (step ②/③/④): the share of merged grid points whose p_hat(Y_c) is 0 (those take
	// the m_c = 1/C early out and evaluate no canonical term at all) and the total of rejected
	// canonical terms.  There is deliberately no "m_c + sum m_j == 1" error any more: the two sums are
	// evaluated on different samples, so that identity does not hold by design.
	uint32_t canonicalSkippedCount = 0;
	double   canonicalRejectedTotal = 0.0;
	float    weightSumErrorMax = 0.0f;     // max |W * pHat - weightSum| / max(weightSum, 1)
	float    candidateCountMax = 0.0f;
	for (uint32_t y = 0; y < extent.height; y += gridStep) {
		for (uint32_t x = 0; x < extent.width; x += gridStep) {
			const shaderio::DebugPixel_ReSTIR_GI2& debugPixel = pixels[size_t(y) * extent.width + x];
			if (debugPixel.misWeightPrev > 0.0f) {
				++mergedCount;
				misWeightSum += double(debugPixel.misWeightPrev);
				misWeightMin = std::min(misWeightMin, debugPixel.misWeightPrev);
				misWeightMax = std::max(misWeightMax, debugPixel.misWeightPrev);
				mergedAtCap |= debugPixel.M >= float(mCap);
			}
			if (debugPixel.spatialCandidates > 1.0f) {
				++spatialMergedCount;
				spatialMisWeightSum += double(debugPixel.misWeightSpatial);
				spatialMisWeightMin = std::min(spatialMisWeightMin, debugPixel.misWeightSpatial);
				spatialMisWeightMax = std::max(spatialMisWeightMax, debugPixel.misWeightSpatial);
				if (debugPixel.canonMis.y > 0.5f) ++canonicalSkippedCount;
				canonicalRejectedTotal += double(debugPixel.canonMis.z);
			}
			// Exact identity of SPEC 1 / 3.1: W = weightSum / pHat, so W * pHat == weightSum.  It is
			// only meaningful where the reservoir is not empty.
			if (debugPixel.weightSum > 0.0f) {
				weightSumErrorMax = std::max(weightSumErrorMax,
					std::fabs(debugPixel.W * debugPixel.pHat - debugPixel.weightSum) / debugPixel.weightSum);
			}
			candidateCountMax = std::max(candidateCountMax, debugPixel.spatialCandidates);
			std::snprintf(line, sizeof(line),
				"%u %u %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g "
				"%.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g "
				"%.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g "
				"%.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n",
				x, y, debugPixel.W, debugPixel.p_source, debugPixel.M, debugPixel.pHat,
				debugPixel.misWeightPrev, debugPixel.misWeightCur, debugPixel.pHatCurPrev,
				debugPixel.jacobianTemporal, debugPixel.linearColor.x, debugPixel.linearColor.y,
				debugPixel.linearColor.z, debugPixel.misWeightSpatial, debugPixel.spatialCandidates,
				debugPixel.spatialMisSum, debugPixel.weightSum, debugPixel.matIdx, debugPixel.cosX1,
				debugPixel.depthX1,
				debugPixel.candA[0].x, debugPixel.candA[0].y, debugPixel.candA[0].z, debugPixel.candA[0].w,
				debugPixel.candB[0].x, debugPixel.candB[0].y,
				debugPixel.candA[1].x, debugPixel.candA[1].y, debugPixel.candA[1].z, debugPixel.candA[1].w,
				debugPixel.candB[1].x, debugPixel.candB[1].y,
				debugPixel.candA[2].x, debugPixel.candA[2].y, debugPixel.candA[2].z, debugPixel.candA[2].w,
				debugPixel.candB[2].x, debugPixel.candB[2].y,
				debugPixel.wCanonical, debugPixel.sumWj,
				debugPixel.candPsrc.x, debugPixel.candPsrc.y, debugPixel.candPsrc.z,
				debugPixel.candM.x, debugPixel.candM.y, debugPixel.candM.z,
				debugPixel.hitPosX1.x, debugPixel.hitPosX1.y, debugPixel.hitPosX1.z, debugPixel.canonical.x,
				debugPixel.pLeftCanon.x, debugPixel.pLeftCanon.y, debugPixel.pLeftCanon.z,
				debugPixel.pLeftCanon.w,
				debugPixel.jacobianCanon.x, debugPixel.jacobianCanon.y, debugPixel.jacobianCanon.z,
				debugPixel.canonMis.x, debugPixel.canonMis.y, debugPixel.canonMis.z, debugPixel.canonMis.w);
			file << line;
			++gridPointCount;
		}
	}
	file.close();
	vmaUnmapMemory(Application::allocator, debugBuffer.allocation);
	LOGI("ReSTIR_GI2: wrote %s (%u grid points, debugDumpStride = %u (grid %u x %u points), frame %d, mode %d)\n",
		path.string().c_str(), gridPointCount, gridStep, gridWidth, gridHeight, dataFrame, pushConstant.mode);
	// Temporal Talbot self check (SPEC 4.2).  The mCap/(1+mCap) expectation only holds once the
	// confidence has saturated (c = min(M_prev, mCap) == mCap), so it is only stated when a merged grid
	// point really reached the cap; and nothing is printed at all when no grid point merged a temporal
	// candidate (frame 0, mode 0, maxFrames <= 1), so a run without temporal reuse cannot claim the
	// identity.  M5b: the expected value follows <mCap> instead of the old hard coded 20.
	if (mergedCount > 0) {
		LOGI("ReSTIR_GI2: m_prev over %u/%u merged grid points: min %.9g  mean %.9g  max %.9g\n",
			mergedCount, gridPointCount, misWeightMin, misWeightSum / double(mergedCount), misWeightMax);
		// M4 follow-up: m_prev == c/(1+c) is a *static scene* identity.  With J_t != 1 the two p_hat
		// terms are no longer evaluated on the same geometry, so m_prev is expected to vary and this
		// line would report a normal run as a failure.  Only state it when the shift really is the
		// identity: no scripted pan and J_t switched off (both make J_t == 1 bit exactly).
		const bool staticIdentityShift = (cameraPanPixels == 0) && (pushConstant.temporalJacobian == 0);
		if (mergedAtCap && staticIdentityShift) {
			const double expected = double(mCap) / double(mCap + 1);
			LOGI("ReSTIR_GI2: m_prev self check (M at the cap %d, static camera, J_t off): expected %.9g, m_c %.9g\n",
				mCap, expected, 1.0 - expected);
		}
	}
	else if (dataFrame > 0 && pushConstant.mode != 0 && pushConstant.maxFrameCount > 1 && pushConstant.directOnly == 0) {
		// Phase C: an empty previous sample is now the *normal* result for every pixel whose x2 is a
		// declared light or an ordinary surface (its baked radiance is 0 by the Phase C radiance rule),
		// so "nothing merged" is only a reprojection bug when the scene still has a sample that can
		// carry radiance at all (an emitter outside the <light> list, or a non black environment).
		LOGW("ReSTIR_GI2: frame %d: not a single grid point merged a temporal candidate. Either the "
			 "reprojection failed everywhere (check the velocity image / the previous frame buffer), or "
			 "no x2 carried radiance at all -- which is expected after Phase C in a scene whose only "
			 "emitters are the declared <light> entries and whose background is black\n",
			dataFrame);
	}

	// Spatial merge self check (SPEC 4.2/4.3).  C is a *candidate count* (1 + k), m_c = m_c(Y_c) of
	// Eq 38 branch (2), and W * pHat == weightSum is the exact identity W = weightSum / pHat.  Printed
	// only when the dump actually contains a spatial merge, so a run with <spatialNeighbors value="0"/>
	// cannot claim anything about the pairwise MIS.
	// "m_c + sum m_j == 1" is deliberately NOT checked any more: m_c is evaluated on the canonical
	// sample Y_c and each m_j on its own Y_j, and sum_i m_i(y) = 1 is an identity at a single y only.
	// Requiring the two dumped sums to add up to 1 would demand exactly the pre-fix behaviour back.
	if (spatialMergedCount > 0) {
		LOGI("ReSTIR_GI2: spatial merge over %u/%u grid points (max C = %.0f): m_c(Y_c) min %.9g  mean %.9g  max %.9g\n",
			spatialMergedCount, gridPointCount, candidateCountMax, spatialMisWeightMin,
			double(spatialMisWeightSum / double(spatialMergedCount)), spatialMisWeightMax);
		LOGI("ReSTIR_GI2: canonical MIS (step 2/3/4): p_hat(Y_c) == 0 on %u/%u merged grid points (%.2f%%, "
			"m_c = 1/C early out), rejected canonical terms %u total; max |W*pHat - weightSum| / weightSum = %.3e\n",
			canonicalSkippedCount, spatialMergedCount,
			100.0 * double(canonicalSkippedCount) / double(spatialMergedCount),
			unsigned(canonicalRejectedTotal), double(weightSumErrorMax));
	}
	else if (pushConstant.spatialNeighbors > 0 && pushConstant.mode != 0 && pushConstant.directOnly == 0) {
		LOGW("ReSTIR_GI2: frame %d: not a single grid point merged a spatial neighbour (spatialNeighbors = %d, "
			"radius = %d); check the G-buffer validity thresholds / the offset table\n",
			dataFrame, pushConstant.spatialNeighbors, pushConstant.spatialRadius);
	}
}
// M4 (SPEC G.5 / 5.5): distribution of the temporal shift Jacobian over the debug grid of the saved
// frame.  A static camera and a static scene make J_t == 1 on every pixel (the reprojected receiver is
// the same world point, so shiftJacobian() takes its identity early out), which means the M4
// regression gate can be "legally passed without measuring anything".  This line is the evidence that
// the non trivial path really ran: with a panning camera (<cameraPanPixels> / RESTIR_GI2_CAMERA_PAN)
// the share of |J_t - 1| > 1e-3 has to be > 0 on a saved frame that still lies inside the pan window
// (<cameraPanFrames> / RESTIR_GI2_CAMERA_PAN_FRAMES >= saveFrame + 1; after the pan the camera holds
// still, the reprojection is the identity again and J_t returns to exactly 1).
// A stored J_t of 1 also means "no temporal candidate this frame" or "<temporalJacobian> = 0", so the
// switch and the pan state are printed in the same line to keep the number interpretable.  J_t <= 0 is
// the SPEC 5.4 rejection (back side / degenerate distance / non finite); it is counted separately
// because those pixels hand a 0 weight to the merge, they are not an error by themselves.
void ReSTIR_GI2::logJacobianStatistics(int dataFrame) {
	if (!debugBufferFullSize) {
		LOGW("ReSTIR_GI2: debug buffer is a 1 element dummy (it was created before a dump / save frame was "
		     "armed); restart with <debugDump> / RESTIR_GI2_DEBUG_DUMP or SAVE_FRAME set\n");
		return;
	}
	const VkExtent2D extent = gBuffers.getSize();
	if (debugBuffer.buffer == VK_NULL_HANDLE || debugBuffer.allocation == VK_NULL_HANDLE) {
		LOGW("ReSTIR_GI2: frame %d: no J_t statistics, the debug buffer is not available\n", dataFrame);
		return;
	}

	void* mapped = nullptr;
	if (vmaMapMemory(Application::allocator, debugBuffer.allocation, &mapped) != VK_SUCCESS || mapped == nullptr) {
		LOGW("ReSTIR_GI2: frame %d: no J_t statistics, vkMapMemory on the debug buffer failed\n", dataFrame);
		return;
	}
	(void)Application::allocator.autoInvalidateBuffer(debugBuffer);

	const shaderio::DebugPixel_ReSTIR_GI2* pixels =
		reinterpret_cast<const shaderio::DebugPixel_ReSTIR_GI2*>(mapped);

	// Same grid as writeDebugDump (a strided grid of pixels, never a subsample of the image data).
	const uint32_t gridStep = uint32_t(std::clamp(debugDumpStride, 1, 64));
	uint32_t gridPointCount = 0;
	uint32_t offUnityCount = 0;   // |J_t - 1| > 1e-3
	uint32_t nonPositiveCount = 0;  // J_t <= 0 (SPEC 5.4 rejection), total
	// M4 follow-up: the total above broken down by cause (kJacobianReject* in ReSTIR_GI2.slang).  A
	// single sum hides the difference between "the previous reservoir was empty" (benign, the pixel
	// simply had no history) and "the connection lands on the back side / is degenerate" (geometric).
	uint32_t rejectEmptyPrev = 0;    // 1: previous reservoir empty (position / normal zeroed by Finalize)
	uint32_t rejectBackside = 0;     // 2: signed cosine <= 0 / < 1e-4
	uint32_t rejectDistance = 0;     // 3: a receiver -> sample distance below 1e-4
	uint32_t rejectNonFinite = 0;    // 4: ratio non finite or <= 0
	uint32_t rejectUnclassified = 0; // J_t <= 0 without a code: must stay 0, otherwise the shader and
	// this reader disagree about the struct layout
	uint32_t nonFiniteCount = 0;     // J_t itself non finite (only from a stale / uninitialised buffer)
	double   jacobianSum = 0.0;
	float    jacobianMin = 1e30f;
	float    jacobianMax = -1e30f;
	for (uint32_t y = 0; y < extent.height; y += gridStep) {
		for (uint32_t x = 0; x < extent.width; x += gridStep) {
			const shaderio::DebugPixel_ReSTIR_GI2& debugPixel = pixels[size_t(y) * extent.width + x];
			const float jacobian = debugPixel.jacobianTemporal;
			++gridPointCount;
			if (!std::isfinite(jacobian)) {
				++nonFiniteCount;
				continue;
			}
			jacobianSum += double(jacobian);
			jacobianMin = std::min(jacobianMin, jacobian);
			jacobianMax = std::max(jacobianMax, jacobian);
			if (std::fabs(jacobian - 1.0f) > 1e-3f)
				++offUnityCount;
			if (!(jacobian > 0.0f)) {
				++nonPositiveCount;
				switch (int(debugPixel.jacobianRejectReason + 0.5f)) {
				case 1: ++rejectEmptyPrev; break;
				case 2: ++rejectBackside; break;
				case 3: ++rejectDistance; break;
				case 4: ++rejectNonFinite; break;
				default: ++rejectUnclassified; break;
				}
			}
		}
	}
	vmaUnmapMemory(Application::allocator, debugBuffer.allocation);

	if (gridPointCount == 0)
		return;
	const double offUnityPercent = 100.0 * double(offUnityCount) / double(gridPointCount);
	LOGI("ReSTIR_GI2: J_t at frame %d over %u grid points: min %.9g  mean %.9g  max %.9g  "
		"|J_t - 1| > 1e-3: %u (%.2f%%)  J_t <= 0: %u [empty previous sample %u, back side %u, "
		"degenerate distance %u, non finite ratio %u, unclassified %u]  non finite J_t: %u  "
		"[temporalJacobian = %d, pan %d px/frame for %d frames]\n",
		dataFrame, gridPointCount, double(jacobianMin), jacobianSum / double(gridPointCount),
		double(jacobianMax), offUnityCount, offUnityPercent, nonPositiveCount, rejectEmptyPrev, rejectBackside,
		rejectDistance, rejectNonFinite, rejectUnclassified, nonFiniteCount, pushConstant.temporalJacobian,
		cameraPanPixels, cameraPanFrames);
	if (pushConstant.temporalJacobian != 0 && offUnityCount == 0 && dataFrame > 0 && pushConstant.mode != 0 &&
		pushConstant.maxFrameCount > 1) {
		// Not an error: a static camera really is the identity shift.  Stated explicitly so this line
		// cannot be read as "J_t was exercised" when it was not.  Phase C adds a second cause: a
		// previous sample whose radiance is 0 never reaches the shift Jacobian any more (its weight is
		// 0 whatever J_t is), so its J_t stays at the pass through 1.
		LOGW("ReSTIR_GI2: frame %d: J_t == 1 on every grid point -- the temporal shift was the identity "
			"(static camera / the camera pan is over), or every previous sample had radiance 0 (Phase C "
			"skips the shift Jacobian for those: their weight is 0). Run with a panning camera on a scene "
			"with emitters outside the <light> list to exercise the real Jacobian\n",
			dataFrame);
	}
}
void ReSTIR_GI2::writeSnapshot(int frameNumber, const std::string& tag) {
	// `tag` is empty for the historical single value name restir_gi2_snapshot.png; a <saveFrame> list
	// appends _f<N> so several frames of one run do not overwrite each other.
	std::filesystem::path path = std::filesystem::path(nvutils::getExecutablePath())
		.replace_filename("restir_gi2_snapshot" + tag + ".png");
	Application::app->saveImageToFile(gBuffers.getColorImage((uint32_t)GBuffers_ReSTIR_GI2::eImgTonemapped),
		gBuffers.getSize(), path.string());
	LOGI("ReSTIR_GI2: wrote %s (frame %d)\n", path.string().c_str(), frameNumber);
}
//--------------------------------------------------------------------------------------------
// UI path: the "Save Frame" widget is a single value editor, so editing it replaces the list that
// <saveFrame> / RESTIR_GI2_SAVE_FRAME may have produced and re-arms the hook (the UI edit also
// requests a history reset, so the frame indices start over).
void ReSTIR_GI2::applySingleSaveFrame(int frame) {
	saveFrame = std::clamp(frame, -1, MAX_FRAME);
	saveFrames.clear();
	if (saveFrame >= 0)
		saveFrames.push_back(saveFrame);
	pendingSaveFrames = saveFrames;
}
//--------------------------------------------------------------------------------------------
void ReSTIR_GI2::pushConstants(VkCommandBuffer cmd, const void* data, uint32_t size) {
	pushInfo.pValues = data;
	pushInfo.size = size;
	vkCmdPushConstants2(cmd, &pushInfo);
}
void ReSTIR_GI2::createGBuffers(VkCommandBuffer cmd) {
	NVVK_DBG_SCOPE(cmd);

	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1, staticDescPack.getSetPtr(), 0, nullptr);

	uint32_t numColorAttachments = (uint32_t)GBuffers_ReSTIR_GI2::eImgRendered;
	std::vector<VkRenderingAttachmentInfo> colorAttachments(numColorAttachments);
	for (uint32_t i = 0; i < numColorAttachments; ++i) {
		nvvk::cmdImageMemoryBarrier(cmd, { gBuffers.getColorImage(i), VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL });

		colorAttachments[i] = DEFAULT_VkRenderingAttachmentInfo;
		colorAttachments[i].clearValue = { .color = {0, 0, 0, 1.0f} };
		colorAttachments[i].imageView = gBuffers.getColorImageView(i);
	}

	nvvk::cmdImageMemoryBarrier(cmd, { gBuffers.getDepthImage(), VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS} });
	VkRenderingAttachmentInfo depthAttachment = DEFAULT_VkRenderingAttachmentInfo;
	depthAttachment.imageView = gBuffers.getDepthImageView();
	depthAttachment.clearValue = { .depthStencil = DEFAULT_VkClearDepthStencilValue };

	VkRenderingInfo renderingInfo = DEFAULT_VkRenderingInfo;
	renderingInfo.renderArea = DEFAULT_VkRect2D(gBuffers.getSize());
	renderingInfo.colorAttachmentCount = colorAttachments.size();
	renderingInfo.pColorAttachments = colorAttachments.data();
	renderingInfo.pDepthAttachment = &depthAttachment;

	vkCmdBeginRendering(cmd, &renderingInfo);

	graphicsDynamicPipeline = nvvk::GraphicsPipelineState();
	graphicsDynamicPipeline.rasterizationState.cullMode = VK_CULL_MODE_BACK_BIT;
	graphicsDynamicPipeline.depthStencilState.stencilTestEnable = VK_FALSE;
	graphicsDynamicPipeline.cmdApplyAllStates(cmd);
	graphicsDynamicPipeline.cmdSetViewportAndScissor(cmd, Application::app->getViewportSize());

	VkColorComponentFlags writeMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
	VkBool32 blendEnable = VK_FALSE;
	for (uint32_t i = 0; i < numColorAttachments; ++i) {
		vkCmdSetColorWriteMaskEXT(cmd, i, 1, &writeMask);
		vkCmdSetColorBlendEnableEXT(cmd, i, 1, &blendEnable);
	}

	vkCmdSetDepthTestEnable(cmd, VK_TRUE);
	graphicsDynamicPipeline.cmdBindShaders(cmd, { .vertex = vertexShader_createGBuffer, .fragment = fragmentShader_createGBuffer });

	vkCmdSetVertexInputEXT(cmd, 0, nullptr, 0, nullptr);

	createGBuffersPushConstant.vpMatrix_lastFrame =
		Application::sceneResource.cameraInfo_lastFrame.projMatrix * Application::sceneResource.cameraInfo_lastFrame.viewMatrix;
	// The scripted camera pan (test hook) never writes cameraManip, so the manipulator's own
	// last-frame matrices are the *unpanned* camera.  Scene::preRender() copies sceneInfo (which
	// still carries the pan of the previous frame) into cameraInfo_lastFrame, so the line above is in
	// fact already right in the steady state; rebuilding it from the frame index anyway keeps the
	// velocity pass independent of that implicit behaviour, and makes it right on the first frame
	// after a history reset (there Scene copies the un-panned manipulator camera instead).
	if (cameraPanPixels != 0) createGBuffersPushConstant.vpMatrix_lastFrame = cameraPanViewProj(Application::frameIndex - 1);
	createGBuffersPushConstant.sceneInfoAddress = (shaderio::SceneInfo*)Application::sceneResource.bSceneInfo.address;
	for (size_t i = 0; i < Application::sceneResource.instances.size(); ++i) {
		createGBuffersPushConstant.instanceIndex = int(i);

		const FzbRenderer::InstanceSet* instanceSet = nullptr;
		if (Application::sceneResource.periodInstanceIndexToInstanceSetIndex.count(i)) {
			uint32_t instanceSetIndex = Application::sceneResource.periodInstanceIndexToInstanceSetIndex[i];
			instanceSet = &Application::sceneResource.periodInstanceSets[instanceSetIndex];
		}
		else if (Application::sceneResource.staticInstanceIndexToInstanceSetIndex.count(i)) {
			uint32_t instanceSetIndex = Application::sceneResource.staticInstanceIndexToInstanceSetIndex[i];
			instanceSet = &Application::sceneResource.staticInstanceSets[instanceSetIndex];
		}
		createGBuffersPushConstant.tansfromMatrix_lastFrame =
			instanceSet ? instanceSet->transform_lastTime : Application::sceneResource.instances[i].transform;
		pushConstants(cmd, &createGBuffersPushConstant, sizeof(shaderio::CreateGBufferPushConstant_ReSTIR_GI2));

		uint32_t meshIndex = Application::sceneResource.instances[i].meshIndex;
		const shaderio::Mesh& mesh = Application::sceneResource.meshes[meshIndex];
		const shaderio::TriangleMesh& triMesh = mesh.triMesh;

		uint32_t bufferIndex = Application::sceneResource.getMeshBufferIndex(meshIndex);
		const nvvk::Buffer& v = Application::sceneResource.bDatas[bufferIndex];

		vkCmdBindIndexBuffer(cmd, v.buffer, triMesh.indices.offset, VkIndexType(mesh.indexType));
		vkCmdDrawIndexed(cmd, triMesh.indices.count, 1, 0, 0, 0);
	}
	vkCmdEndRendering(cmd);

	for (uint32_t i = 0; i < numColorAttachments; ++i)
		nvvk::cmdImageMemoryBarrier(cmd, { gBuffers.getColorImage(i), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL });
	nvvk::cmdImageMemoryBarrier(cmd, { gBuffers.getDepthImage(), VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS} });
}
// M5a: the single place where a pass learns which ping pong element it reads / writes.  Called right
// before each dispatch in render(); the values come from the per-frame roles (historyBufferIndex /
// workspaceBufferIndex), never from a shader side derivation and never from the frame parity.
void ReSTIR_GI2::setPassBuffers(int inputIndex, int outputIndex) {
	// Both indices address the two element descriptor array of ePixelData (see resize()); anything else
	// would be an out of bounds descriptor access.
	if (inputIndex != kPixelDataHistory && inputIndex != kPixelDataWorkspace)
		inputIndex = kPixelDataHistory;
	if (outputIndex != kPixelDataHistory && outputIndex != kPixelDataWorkspace)
		outputIndex = kPixelDataHistory;
	pushConstant.inputBufferIndex  = inputIndex;
	pushConstant.outputBufferIndex = outputIndex;
}
// Called from render() at the four pass boundaries.  GPU mode: vkCmdWriteTimestamp2 (the reported
// span ends when the preceding compute work reached the end of the compute stage).  CPU fallback:
// the span measures the *recording* cost of the pass, which is why the log says so explicitly.
void ReSTIR_GI2::timingStamp(VkCommandBuffer cmd, int slot) {
	if (timingCpuFallback) {
		const auto now = std::chrono::steady_clock::now();
		if (slot > 0) {
			timingCpuMs[size_t(timingFrame) * kTimingSlotsPerFrame + size_t(slot - 1)] =
				std::chrono::duration<double, std::milli>(now - timingCpuPoint).count();
		}
		timingCpuPoint = now;
		return;
	}
	vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, timingPool,
		uint32_t(size_t(timingFrame) * kTimingSlotsPerFrame + size_t(slot)));
}
void ReSTIR_GI2::initialPass(VkCommandBuffer cmd) {
	NVVK_DBG_SCOPE(cmd);

	VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
	vkCmdBindShadersEXT(cmd, 1, &stage, &computeShader_initial);
	pushConstants(cmd, &pushConstant, sizeof(shaderio::ReSTIR_GI2Constant));

	VkExtent2D groupSize = nvvk::getGroupCounts(gBuffers.getSize(), VkExtent2D{ ReSTIR_GI2_GroupSize, ReSTIR_GI2_GroupSize });
	vkCmdDispatch(cmd, groupSize.width, groupSize.height, 1);
}
void ReSTIR_GI2::temporalPass(VkCommandBuffer cmd) {
	NVVK_DBG_SCOPE(cmd);

	// Phase A: same 16x16 tiling as initialMain.  inputBufferIndex = H (the reprojected / neighbour
	// reservoirs), outputBufferIndex = W (own pixel, read-modify-write in place).
	VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
	vkCmdBindShadersEXT(cmd, 1, &stage, &computeShader_temporal);
	pushConstants(cmd, &pushConstant, sizeof(shaderio::ReSTIR_GI2Constant));

	VkExtent2D groupSize = nvvk::getGroupCounts(gBuffers.getSize(), VkExtent2D{ ReSTIR_GI2_GroupSize, ReSTIR_GI2_GroupSize });
	vkCmdDispatch(cmd, groupSize.width, groupSize.height, 1);
}
void ReSTIR_GI2::spatialPass(VkCommandBuffer cmd) {
	NVVK_DBG_SCOPE(cmd);

	VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
	vkCmdBindShadersEXT(cmd, 1, &stage, &computeShader_spatial);
	pushConstants(cmd, &pushConstant, sizeof(shaderio::ReSTIR_GI2Constant));

	// Same 16x16 tiling as initialMain: it is what makes the groupshared neighbour tile of
	// spatialMain line up with the thread group.
	VkExtent2D groupSize = nvvk::getGroupCounts(gBuffers.getSize(), VkExtent2D{ ReSTIR_GI2_GroupSize, ReSTIR_GI2_GroupSize });
	vkCmdDispatch(cmd, groupSize.width, groupSize.height, 1);
}
void ReSTIR_GI2::shadePass(VkCommandBuffer cmd) {
	NVVK_DBG_SCOPE(cmd);

	// M5a: remember exactly which buffer shadeMain is about to shade.  The debug dump (written one
	// frame later, when the hook fires) has to describe *this* buffer; writeDebugDump() checks it, so
	// a dump can never silently report the workspace / the previous frame's buffer.
	debugShadeInputIndex  = pushConstant.inputBufferIndex;
	debugShadeInputBuffer = pixelDataBufferAt(debugShadeInputIndex).buffer.buffer;

	VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
	vkCmdBindShadersEXT(cmd, 1, &stage, &computeShader_shade);
	pushConstants(cmd, &pushConstant, sizeof(shaderio::ReSTIR_GI2Constant));

	VkExtent2D groupSize = nvvk::getGroupCounts(gBuffers.getSize(), VkExtent2D{ ReSTIR_GI2_GroupSize, ReSTIR_GI2_GroupSize });
	vkCmdDispatch(cmd, groupSize.width, groupSize.height, 1);
}
