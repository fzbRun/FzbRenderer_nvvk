#include "ReSTIR_PT.h"

#include <common/Application/Application.h>
#include <common/Shader/Shader.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

#include <nvutils/file_operations.hpp>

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

}  // namespace

FzbRenderer::ReSTIR_PT::ReSTIR_PT(pugi::xml_node& rendererNode) : PathTracingRenderer(rendererNode) {
	const pugi::xml_node block = rendererNode.child("ReSTIR_PT");

	ptSaveFrame      = readXmlInt(block, "saveFrame", -1);
	debugDump        = readXmlInt(block, "debugDump", 0);
	temporalReuse    = readXmlInt(block, "temporalReuse", 0);
	spatialNeighbors = readXmlInt(block, "spatialNeighbors", 0);
	seedBase         = readXmlInt(block, "seedBase", 0);
	frameCap         = readXmlInt(block, "maxFrames", 1);

	ptSaveFrame      = readEnvInt("RESTIR_PT_SAVE_FRAME", ptSaveFrame);
	debugDump        = readEnvInt("RESTIR_PT_DEBUG_DUMP", debugDump);
	temporalReuse    = readEnvInt("RESTIR_PT_TEMPORAL_REUSE", temporalReuse);
	spatialNeighbors = readEnvInt("RESTIR_PT_SPATIAL_NEIGHBORS", spatialNeighbors);
	seedBase         = readEnvInt("RESTIR_PT_SEED_BASE", seedBase);
	frameCap         = readEnvInt("RESTIR_PT_MAX_FRAMES", frameCap);

	// M0 skeleton: reuse is parsed so the xml/env contract is stable, but nothing consumes it yet.
	spatialNeighbors = std::clamp(spatialNeighbors, 0, ReSTIR_PT_MaxSpatialNeighbors);
	frameCap         = std::max(frameCap, 1);
	// The base accumulates while maxFrameCount > 1 and replaces the image every frame at 1, which
	// is exactly the "1 spp" / "mean of N frames" switch the M0 gate needs.
	maxFrames = frameCap;

	LOGI("ReSTIR_PT: M0 skeleton (no temporal / spatial reuse). maxFrames = %d, "
	     "saveFrame = %d, debugDump = %d, temporalReuse = %d, spatialNeighbors = %d, seedBase = %d\n",
	     frameCap, ptSaveFrame, debugDump, temporalReuse, spatialNeighbors, seedBase);
}

void FzbRenderer::ReSTIR_PT::init() {
	PathTracingRenderer::init();

	// M-1 gate evidence: the scene must have exactly one active light so that PT's
	// NEE_MAX_SAMPLE_NUM = 1 cannot drop one.
	LOGI("ReSTIR_PT: renderer = ReSTIR_PT, numLights = %d\n", Application::sceneResource.sceneInfo.numLights);

	compilePasses();
}

void FzbRenderer::ReSTIR_PT::clean() {
	destroyPasses();
	PathTracingRenderer::clean();
}

void FzbRenderer::ReSTIR_PT::compileAndCreateShaders() {
	PathTracingRenderer::compileAndCreateShaders();
	compilePasses();
}

void FzbRenderer::ReSTIR_PT::compilePasses() {
	if (passesReady)
		return;

	const VkDevice device = Application::app->getDevice();

	VkPushConstantRange range{};
	range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	range.offset     = 0;
	range.size       = sizeof(shaderio::ReSTIR_PTPushConstant);

	VkPipelineLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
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
	const PassDesc passes[5] = {
		{ "createGBuffers.slang",     "createGBuffersMain" },
		{ "ReSTIR_PT_initial.slang",  "initialMain" },
		{ "ReSTIR_PT_temporal.slang", "temporalMain" },
		{ "ReSTIR_PT_spatial.slang",  "spatialMain" },
		{ "ReSTIR_PT_shade.slang",    "shadeMain" },
	};

	const std::filesystem::path shaderDir = std::filesystem::path(__FILE__).parent_path() / "shaders";
	for (int i = 0; i < 5; ++i) {
		const std::filesystem::path path = shaderDir / passes[i].file;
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
		// shade (index 4) binds the base class' set 0 (textures + outImage) and therefore needs the
		// base pipeline layout; the other four use the ReSTIR_PT push-constant-only layout.
		info.layout       = (i == 4) ? pipelineLayout : passLayout;
		const VkResult result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &passPipelines[i]);
		if (result == VK_SUCCESS)
			LOGI("ReSTIR_PT: pass %d/%d compiled: %s (%s)\n", i + 1, 5, passes[i].file, passes[i].entry);
		else
			LOGE("ReSTIR_PT: vkCreateComputePipelines failed (%d) for %s\n", int(result), passes[i].file);

		vkDestroyShaderModule(device, module, nullptr);
	}

	passesReady = true;
}

void FzbRenderer::ReSTIR_PT::destroyPasses() {
	const VkDevice device = Application::app->getDevice();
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
	passesReady = false;
}

void FzbRenderer::ReSTIR_PT::preRender() {
	PathTracingRenderer::preRender();

	// Same hook as ReSTIR_GI2: path tracing counts frameIndex from 0, so the frame that completes
	// the requested number of samples is saveFrame + 1.
	if (ptSaveFrame >= 0 && Application::frameIndex == ptSaveFrame + 1) {
		writeSnapshot(Application::frameIndex - 1);
		ptSaveFrame = -1;
	}
}

void FzbRenderer::ReSTIR_PT::render(VkCommandBuffer* cmdPtr) {
	VkCommandBuffer cmd = cmdPtr[0];

	// S1c: dispatch the shade pass (writes 0) instead of the base ray tracing.  Bind the base's
	// set 0 / layout so the tonemap + viewport descriptor chain stays the one the app owns.
	if (passesReady && passPipelines[4] != VK_NULL_HANDLE) {
		const VkExtent2D size = gBuffers.getSize();
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passPipelines[4]);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1,
		                        staticDescPack.getSetPtr(), 0, nullptr);
		vkCmdDispatch(cmd, (size.width + 15) / 16, (size.height + 15) / 16, 1);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}

	Renderer::postProcess(cmd);
}

void FzbRenderer::ReSTIR_PT::writeSnapshot(int frameNumber) {
	std::filesystem::path path =
		std::filesystem::path(nvutils::getExecutablePath()).replace_filename("restir_pt_snapshot.png");
	Application::app->saveImageToFile(gBuffers.getColorImage(eImgTonemapped), gBuffers.getSize(), path.string());
	LOGI("ReSTIR_PT: wrote %s (frame %d, %dx%d)\n", path.string().c_str(), frameNumber, gBuffers.getSize().width,
	     gBuffers.getSize().height);
}

void FzbRenderer::ReSTIR_PT::uiRender() {
	PathTracingRenderer::uiRender();
}
