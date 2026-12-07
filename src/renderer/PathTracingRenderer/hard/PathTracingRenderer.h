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

	virtual void createRayTracingDescriptorLayout();
	virtual void createRayTracingDescriptor();
	virtual void createRayTracingPipeline();
	void rayTraceScene(VkCommandBuffer cmd);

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

	std::vector<VkAccelerationStructureInstanceKHR> staticTlasInstances;

	AccelerationStructureManager asManager;
	nvvk::SBTGenerator sbtGenerator;
	nvvk::Buffer sbtBuffer;
private:
	shaderio::PathTracingPushConstant pushValues{};

	bool useNEE = true;
	bool useRCV = false;
};

}

#endif