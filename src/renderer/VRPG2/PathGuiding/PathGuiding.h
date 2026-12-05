#pragma once

#include "feature/Feature.h"
#include "renderer/VRPG2/PathGuiding/PathGuidingShaderio.h"
#include <renderer/PathTracingRenderer/hard/AccelerationStructure.h>

#ifndef FZBRENDERER_VRPG2_PATHGUIDING_H
#define FZBRENDERER_VRPG2_PATHGUIDING_H
namespace FzbRenderer {
struct PathGuidingCreateInfo_VRPG2 {
	nvvk::GBuffer* gBuffers = nullptr;	// render target (eImgRendered / eImgTonemapped)
	AccelerationStructureManager* asManager = nullptr;
};

// Path tracing with guided sampling: every bounce mixes a BSDF sample and a sample drawn from the
// RIS candidate tables of the current geometric cluster (balance heuristic MIS).
class PathGuiding_VRPG : public Feature {
public:
	PathGuiding_VRPG() = default;
	virtual ~PathGuiding_VRPG() = default;

	PathGuiding_VRPG(pugi::xml_node& featureNode);

	void init(PathGuidingCreateInfo_VRPG2 createInfo);
	void clean();
	void uiRender();

	void preRender();
	void render(VkCommandBuffer cmd);

private:
	void createDescriptorSetLayout();
	void createDescriptorSet();
	void createPipeline();
	void compileAndCreateShaders();
	void updateDataPerFrame(VkCommandBuffer cmd);

	shaderio::PathGuidingPushConstant_VRPG2 pushConstant{};
	VkPushConstantsInfo pushInfo{};

	nvvk::GBuffer* gBuffers = nullptr;
	AccelerationStructureManager* asManager = nullptr;

	VkPipelineLayout pipelineLayout{};

	VkShaderEXT computeShader_pathGuiding{};

	// TEMP(perf): GPU timestamp measurement of the PathGuiding dispatch. Enabled by env
	// VRPG2_GPU_TIMING=1, printed at the frame given by VRPG2_SAVE_FRAME. Remove after the series.
	void createGpuTimingResources();
	void readGpuTiming();
	void beginGpuTiming(VkCommandBuffer cmd);
	void endGpuTiming(VkCommandBuffer cmd);
	VkQueryPool gpuTimingQueryPool = VK_NULL_HANDLE;
	nvvk::Buffer gpuTimingReadback{};
	bool  gpuTimingEnabled = false;
	bool  gpuTimingPending = false;
	float gpuTimingTimestampPeriod = 0.0f;
	double gpuTimingSumMs = 0.0;
	int   gpuTimingCount = 0;
	int   gpuTimingPrintFrame = -1;



};
}
#endif
