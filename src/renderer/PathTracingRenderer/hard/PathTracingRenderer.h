#pragma once

#include "renderer/Renderer.h"
#include <glm/ext/vector_float2.hpp>
#include "common/Shader/nvvk/shaderio.h"
#include <nvvk/acceleration_structures.hpp>
#include <nvvk/sbt_generator.hpp>
#include <nvvk/staging.hpp>
#include "common/Shader/shaderStructType.h"
#include "./shaderio.h"
#include "common/Application/Application.h"
#include "AccelerationStructure.h"
#include <feature/PathTracing/PathTracing.h>
#include <feature/FLIP/FLIP.h>
#include <feature/MSE/MSE.h>

#include <memory>

#ifndef FZB_PATH_TRACING_RENDERER_H
#define FZB_PATH_TRACING_RENDERER_H

namespace FzbRenderer {

class PathTracingRenderer : public FzbRenderer::Renderer {
public:
	PathTracingRenderer() = default;
	~PathTracingRenderer() = default;

	PathTracingRenderer(pugi::xml_node& rendererNode);

	void init() override;
	void clean() override;
	void uiRender() override;
	void resize(VkCommandBuffer cmd, const VkExtent2D& size) override;
	void preRender() override;
	void render(VkCommandBuffer* cmdPtr) override;

	void compileAndCreateShaders() override;
	void updateDataPerFrame(VkCommandBuffer cmd) override;

	// --- E1: optional in-engine FLIP evaluation of the current frame's tonemapped output -------
	// Enabled by <perRendererEnv> (e.g. "VRPG_FLIP_EVAL") or FZB_FLIP_EVAL. The reference PNG is
	// FZB_FLIP_REFERENCE; FZB_FLIP_TEST_IMAGE overrides the test image (validation path).
	void initFlipEval(const char* perRendererEnv);
	void cleanFlipEval();
	void evaluateFlipCurrentFrame(VkCommandBuffer cmd, VkImage tonemapped, const VkDescriptorImageInfo& descriptor);
	void pollFlipStats();
	bool flipEvalRequested() const { return flipEvalRequestedFlag; }

	// --- Host-side per-frame MSE against FZB_MSE_REFERENCE; FZB_MSE_EVERY default 1 ---------------
	void initMseEval(const char* perRendererEnv);
	void cleanMseEval();
	void evaluateMseCurrentFrame(VkCommandBuffer cmd, VkImage tonemapped);
	void pollMseStats();
	bool mseEvalRequested() const { return mseEvalRequestedFlag; }

	virtual void createRayTracingDescriptorLayout();
	virtual void createRayTracingDescriptor();
	virtual void createRayTracingPipeline();
	void rayTraceScene(VkCommandBuffer cmd);
	void createPTComputePipeline();

	void resetFrame() { Application::frameIndex = 0; };

	int maxFrames = (MAX_FRAME) / 2;

	// <saveFrame>: when >= 0, the tonemapped result of that frame is written to pt_reference.png.
	// -1 (the default) means the hook is entirely inactive.
	int saveFrame = -1;

	// PT_SAVE_LINEAR (dump only): when true, the same hook additionally writes the ray shader's
	// untonemapped RGBA32F running average to pt_linear.txt as float text.  Default false, so the
	// default PT output is byte for byte unchanged.
	bool saveLinear = false;

	PathTracingContext ptContext;

	VkPipeline rtPipeline{};
	VkPipeline ptComputePipeline{}; // optional PT NEE-off CS/RayQuery path (PT_CS_RAYQUERY=1)
	bool useCsRayQuery = true;

	std::vector<VkAccelerationStructureInstanceKHR> staticTlasInstances;

	AccelerationStructureManager asManager;
	nvvk::SBTGenerator sbtGenerator;
	nvvk::Buffer sbtBuffer;
private:
	shaderio::PathTracingPushConstant pushValues{};

	bool useNEE = true;
	bool useRCV = false;

	std::unique_ptr<FzbRenderer::FLIP> flipEval;
	bool                               flipEvalRequestedFlag = false;

	std::unique_ptr<FzbRenderer::MSE> mseEval;
	bool                              mseEvalRequestedFlag = false;
};

}

#endif
