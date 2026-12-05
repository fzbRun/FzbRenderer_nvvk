#pragma once

#include "feature/Feature.h"
#include <pugixml.hpp>
#include "./GeometryInjectionShaderio.h"
#include <nvvk/context.hpp>
#include <nvvk/resource_allocator.hpp>

#ifndef FZBRENDERER_Geometry_Injection_VRPG
#define FZBRENDERER_Geometry_Injection_VRPG

namespace FzbRenderer {
class GeometryInjection_VRPG : public Feature {
public:
	GeometryInjection_VRPG() = default;
	virtual ~GeometryInjection_VRPG() = default;

	GeometryInjection_VRPG(pugi::xml_node& featureNode);

	void init() override;
	void resize(VkCommandBuffer cmd, const VkExtent2D& size) override;
	void preRender();
	void uiRender() override;
	void updateDataPerFrame(VkCommandBuffer cmd) override;
	void render(VkCommandBuffer cmd);
	void clean() override;

private:
	void createVGBs();
	void createDescriptorSetLayout() override;
	void createDescriptorSet();

	void compileAndCreateShaders() override;


	VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomicFloatFeatures{};
	VkPipelineRasterizationConservativeStateCreateInfoEXT conservativeRasterFeature{};

	shaderio::GeometryInjectionPushConstant_VRPG pushConstant;
	VkPushConstantsInfo pushInfo;

	VkShaderEXT computeShader_initVGB{};
	void initVGB(VkCommandBuffer cmd);

	VkShaderEXT vertexShader{};
	VkShaderEXT geometryShader{};
	VkShaderEXT fragmentShader{};
	VkShaderEXT fragmentShader_Agg{};
	void injection(VkCommandBuffer cmd);

	// TEMP(perf): GPU timestamp timing for the injection passes (removed after the optimization series).
	void createGpuTimingResources();
	void readGpuTiming();
	void beginGpuTiming(VkCommandBuffer cmd);
	void endGpuTiming(VkCommandBuffer cmd);
	VkQueryPool giTimingQueryPool{};
	nvvk::Buffer giTimingReadback;
	bool giTimingEnabled = false;
	bool giTimingPending = false;
	int giTimingPrintFrame = -1;
	int giTimingPendingVariant = 0;
	float giTimingTimestampPeriod = 1.0f;
	double giTimingSumMs = 0.0;
	int giTimingCount = 0;
	double giAbSum[2] = { 0.0, 0.0 };
	int giAbCount[2] = { 0, 0 };

	bool showThreeView = false;
	VkShaderEXT geometryShader_ThreeView{};
	VkShaderEXT fragmentShader_ThreeView{};
	void injection_ThreeView(VkCommandBuffer cmd);
};
}

#endif