#pragma once

#include "renderer/PathTracingRenderer/hard/PathTracingRenderer.h"
#include "ReSTIR_PTShaderio.h"

#include <array>

#ifndef FZB_RENDERER_RESTIR_PT_H
#define FZB_RENDERER_RESTIR_PT_H

namespace FzbRenderer {

// ReSTIR_PT, M0 step 1: the renderer is registered and produces an image through the
// PathTracingRenderer base (maxDepth / useNEE come from rendererInfo.xml).  The five ReSTIR_PT
// passes exist as compilable kernels and are linked into pipelines at init(), so a broken shader
// fails at startup instead of at the first dispatch, but no pass is dispatched yet and no reuse
// (temporal / spatial) is implemented.  That is the M0 gate, not this commit.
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
	void createPassResources();
	void updatePassDescriptors();
	void destroyPassResources();
	void writeDump(int frameNumber);
	void destroyPasses();
	void writeSnapshot(int frameNumber);

	// <ReSTIR_PT> block / env overrides.  The base class owns <saveFrame> (pt_reference.png), so
	// the ReSTIR_PT snapshot frame is a separate field with a separate name on purpose.
	int ptSaveFrame = -1;
	int debugDump = 0;
	int temporalReuse = 0;
	int spatialNeighbors = 0;
	int seedBase = 0;
	int spp = 1;
	// X4: 0 = f/p_source (raw canonical contribution), 1 = f*W (through the reservoir).
	// rendererInfo.xml is frozen, so <mode> is only a fallback and RESTIR_PT_MODE overrides it.
	int mode = 0;
	int frameCap = 1;
	// Automation: 1 = close the app right after the snapshot was written, so the logger flushes.
	int exitAfterSave = 0;

	bool passesReady = false;
	VkPipelineLayout passLayout = VK_NULL_HANDLE;
	std::array<VkPipeline, 5> passPipelines{};

	// S1d: set 1 (reservoir SSBO + host-visible staging).  set 0 stays the base class' pack.
	nvvk::Buffer reservoirBuf{};
	nvvk::Buffer stagingBuf{};
	nvvk::DescriptorPack passDescPack;
	VkDeviceSize reservoirBytes = 0;
};

}

#endif
