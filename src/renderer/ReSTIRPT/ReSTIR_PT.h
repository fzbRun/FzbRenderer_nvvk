#pragma once

#include "renderer/PathTracingRenderer/hard/PathTracingRenderer.h"
#include "ReSTIR_PTShaderio.h"

#include <array>

#ifndef FZB_RENDERER_RESTIR_PT_H
#define FZB_RENDERER_RESTIR_PT_H

namespace FzbRenderer {

// ReSTIR_PT, M0: one canonical path sample per pixel through a PTReservoir (initial), shaded as
// f*W (mode 1) or f/p_source (mode 0); temporal/spatial reuse are still empty (M1/M2).  The base
// class' ray tracing pipeline is not traced any more: the five compute passes replace it, with
// set 0 = base textures+outImage and set 1 = TLAS (hardcoded by pathTracingCommon) + reservoir.
class ReSTIR_PT : public PathTracingRenderer {
public:
	explicit ReSTIR_PT(pugi::xml_node& rendererNode);
	~ReSTIR_PT() override = default;

	void init() override;
	void clean() override;
	void preRender() override;
	void render(VkCommandBuffer* cmdPtr) override;
	void uiRender() override;
	void compileAndCreateShaders() override;

private:
	void compilePasses();
	void createNeighborOffsets();  // M2: R2/int8-packed neighbour table (GI2 port)
	void createPassResources();
	void updatePassDescriptors();
	void destroyPassResources();
	void writeDump(int frameNumber);
	void logM1AStats(const shaderio::PTDebugPixel* dbgPixels, uint32_t width, uint32_t height);
	void logM1AStatsOnly(int frameNumber);
	void destroyPasses();
	void writeSnapshot(int frameNumber);

	// <ReSTIR_PT> block / env overrides.  The base class owns <saveFrame> (pt_reference.png), so
	// the ReSTIR_PT snapshot frame is a separate field with a separate name on purpose.
	int ptSaveFrame = -1;
	int debugDump = 0;
	int temporalReuse = 0;
	int spatialNeighbors = 0;
	int seedBase = 0;
	// M1-A offset diagnostic (RESTIR_PT_REPROJ_OFFSET, pixels, default 0): shifts the temporal source
	// pixel in x so cross-pixel direction reuse can be measured on the static fixture.  Test only;
	// 0 must stay byte-identical to the M1-A self-pixel behavior.
	int reprojOffset = 0;
	// M1-A diagnostic (RESTIR_PT_FORCE_INVALID, default 0): 1 = treat every temporal candidate as
	// invalid (w_prev = 0) to measure the invalid-candidate merge path on its own.  Test only.
	int forceInvalid = 0;
	// M1-A diagnostic (RESTIR_PT_FORCE_EMPTY_SRC, default 0): 1 = treat every cross-pixel source
	// reservoir as empty (pHat = weightSum = 0) so the "source pixel has nothing to reuse" branch can be
	// measured against the invalid-only probe (1/21).  Same-pixel candidates are unaffected.  Test only.
	int forceEmptySrc = 0;
	// Reuse visibility switch (RESTIR_PT_VISIBILITY, default 1): 0 skips the visibleToSample() shadow
	// ray on reused samples.  This is the ReSTIR_PT counterpart of GI2 <spatialVisibility value="0"/>,
	// i.e. the negative control that must show a biased result once depth3 / M2 call the helper.
	// It has no consumer in M1-A (the candidate's own trace proves visibility), so both values are
	// bit-identical today.
	int visibility = 1;
	// S0b: path length in SEGMENTS (camera -> x1 is segment 1), RESTIR_PT_MAX_PATH_LENGTH, default 3.
	// The initial loop runs maxPathLength - 1 BSDF hops: 2 = old depth2, 3 = old depth3 (baseline).
	// Clamped to [2, 8].  The legacy RESTIR_PT_DEPTH3 env still maps 0 -> 2 / 1 -> 3.
	int maxPathLength = 3;
	// depth3 route A (derived: maxPathLength >= 3): 1 = merge the second segment's omega2 in temporal;
	// 0 = depth2 only.  temporal/spatial read this flag, so it must stay consistent with maxPathLength.
	int depth3 = 1;
	// Test-only negative control (RESTIR_PT_RC_LE_PCT, default 100): scales Le(x3) in percent.  105
	// must turn the depth3 difference gate red (DEPTH3_CONTRACT §5.2).
	float rcLeScale = 1.0f;
	// S1b-2 (RESTIR_PT_RC_MODE): 1 = k=2 reconnection shift (Eq 52).  NOT the default yet: the 4096-frame
	// gate measured 1.0249 vs reuse-off (control 1.0005), so production stays on 0 until the shift / M
	// bookkeeping is fixed; 0 = direction-carry control arm (J = 1); 2 = E3 re-sample omega2.
	int rcMode = 0;
	// S1b-2 binary search (RESTIR_PT_MIS_FORCE, default 0): 1 = m_prev=0 (canonical only),
	// 2 = m_prev=1 where a candidate hit (E2).  Test-only, never a production default.
	int misForce = 0;
	// Test-only J negative controls (RESTIR_PT_RC_JMODE): 0 = production, 1 = J:=1, 2 = |cos|,
	// 3 = J sign flipped.  Each must turn the depth3 difference gate red (DEPTH3_CONTRACT §7.5).
	int rcJMode = 0;
	// GUARD (RESTIR_PT_ALLOW_CROSS_PIXEL, default 0): 1 arms the test-only REPROJ_OFFSET probe.  With 0,
	// a temporal candidate whose source pixel is not the camera-reprojected pixel is discarded and counted
	// (crossGuardFrames): feeding a neighbour's history into the temporal M accumulation is a bug that
	// silently biases energy (withdrawn 2026-12-09: off8/off16 numbers are void for that reason).
	int allowCrossPixel = 0;
	// M2 spatial: neighbour offset table radius (px) and the test-only MIS-semantics switch.
	int spatialRadius = 20;
	int spatialMis = 0;
	// S1b-1 test-only self-check (RESTIR_PT_REPLAY_CHECK, default 0): replay each pixel's canonical path
	// from its own x1 and compare vertex-by-vertex.  Off must leave the image byte-identical.
	int replayCheck = 0;
	int spp = 1;
	// X4: 0 = f/p_source (raw canonical contribution), 1 = f*W (through the reservoir).
	// rendererInfo.xml is frozen, so <mode> is only a fallback and RESTIR_PT_MODE overrides it.
	int mode = 0;
	int frameCap = 1;
	// Automation: 1 = close the app right after the snapshot was written, so the logger flushes.
	int exitAfterSave = 0;
	// RESTIR_PT_VERBOSE (default 0): per-frame dispatch/push-constant lines are noisy at 4096 frames
	// (~1.9 MB), so they are off unless this is set.  Config / gate-contract lines stay unconditional.
	int verbose = 0;

	bool passesReady = false;
	VkPipelineLayout passLayout = VK_NULL_HANDLE;
	std::array<VkPipeline, 5> passPipelines{};

	// M1-B: ping-pong reservoir pair + host-visible debug channel (m_prev self check).  set 0 stays
	// the base class' pack; set 1 is {0 = TLAS, 1 = cur, 2 = prev, 3 = debug}, bound per frame parity.
	nvvk::Buffer reservoirBufs[2]{};
	nvvk::Buffer stagingBuf{};
	nvvk::Buffer debugBuf{};       // device-local: written every temporal frame (no PCIe traffic)
	nvvk::Buffer debugStagingBuf{};  // host-visible copy read back at the save frame only
	nvvk::Buffer neighborOffsetBuf{};  // M2: 8192 int8-pair neighbour offsets (16 KiB)
	nvvk::DescriptorPack passDescPack;
	VkDeviceSize reservoirBytes = 0;
	VkDeviceSize debugBytes = 0;
};

}

#endif
