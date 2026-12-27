#include "../../../renderer/VRPG/VRPG.h"
#include "./PathGuiding.h"
#include <common/Application/Application.h>
#include <common/Shader/Shader.h>
#include <nvvk/compute_pipeline.hpp>
#include <nvvk/default_structs.hpp>
#include <nvgui/property_editor.hpp>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <algorithm>

using namespace FzbRenderer;

PathGuiding_VRPG::PathGuiding_VRPG(pugi::xml_node& featureNode) {
	if (pugi::xml_node jitterNode = featureNode.child("jitterRadiusScale"))
		VRPGRenderer::setting.jitterRadiusScale = std::stof(jitterNode.attribute("value").value());
	if (pugi::xml_node temporalNode = featureNode.child("temporalBinRotation"))
		VRPGRenderer::setting.temporalBinRotation = temporalNode.attribute("value").as_bool();
	// E9 six-scene diagnostics: allow the two PathGuiding settings to be overridden explicitly.
	if (const char* envJitter = std::getenv("VRPG_JITTER_RADIUS_SCALE"); envJitter != nullptr && envJitter[0] != '\0')
		VRPGRenderer::setting.jitterRadiusScale = std::stof(envJitter);
	if (const char* envTemporal = std::getenv("VRPG_TEMPORAL_BIN_ROTATION"); envTemporal != nullptr && envTemporal[0] != '\0')
		VRPGRenderer::setting.temporalBinRotation = (envTemporal[0] == '1' || envTemporal[0] == 't' || envTemporal[0] == 'T' || std::atoi(envTemporal) != 0);
	std::fprintf(stderr, "VRPG PathGuiding settings: jitterRadiusScale=%.6f temporalBinRotation=%d rotateOutgoing=%d\n",
		VRPGRenderer::setting.jitterRadiusScale, VRPGRenderer::setting.temporalBinRotation ? 1 : 0,
		VRPGRenderer::setting.rotateOutgoing ? 1 : 0);
}

void PathGuiding_VRPG::init(PathGuidingCreateInfo_VRPG createInfo) {
	gBuffers = createInfo.gBuffers;
	asManager = createInfo.asManager;

	createDescriptorSetLayout();
	createDescriptorSet();
	createPipeline();
	compileAndCreateShaders();

	createGpuTimingResources();
}

void PathGuiding_VRPG::clean() {
	VkDevice device = Application::app->getDevice();
	vkDestroyShaderEXT(device, computeShader_pathGuiding, nullptr);
	staticDescPack.deinit();
	dynamicDescPack.deinit();
	vkDestroyPipelineLayout(device, pipelineLayout, nullptr);

	if (gpuTimingQueryPool != VK_NULL_HANDLE)
	{
		vkDestroyQueryPool(device, gpuTimingQueryPool, nullptr);
		gpuTimingQueryPool = VK_NULL_HANDLE;
	}
	if (gpuTimingReadback.buffer != VK_NULL_HANDLE)
	{
		Application::allocator.destroyBuffer(gpuTimingReadback);
	}
}

void PathGuiding_VRPG::uiRender() {}

void PathGuiding_VRPG::preRender() {}

void PathGuiding_VRPG::updateDataPerFrame(VkCommandBuffer cmd) {
	pushConstant.maxFrameCount = VRPGRenderer::setting.maxFrameCount;
	pushConstant.frameIndex = VRPGRenderer::setting.frameIndex;
	pushConstant.randomFrameIndex = (VRPG_RANDOM_FRAME_SOURCE != 0)
		? VRPGRenderer::setting.randomFrameIndex
		: VRPGRenderer::setting.frameIndex;
	pushConstant.staticScene = VRPGRenderer::setting.staticScene ? 1 : 0;
	pushConstant.time = Application::sceneResource.time;
	pushConstant.maxDepth = VRPGRenderer::setting.maxBounces;
	pushConstant.spp = VRPGRenderer::setting.spp;
	pushConstant.maxOctreeLayer = VRPGRenderer::setting.geometryOctreeDepth;
	// the light tree is built on the coarse light voxels (VRPG's light VGB), not on the geometry VGB
	uint32_t lightVoxelCount = 1u << VRPGRenderer::setting.lightOctreeDepth;
	glm::vec3 sceneExtent = VRPGRenderer::setting.voxelSize * float(VRPGRenderer::setting.voxelGridResolution);
	glm::vec3 lightVoxelSize = sceneExtent / float(lightVoxelCount);
	pushConstant.lightMaxOctreeLayer = int(VRPGRenderer::setting.lightOctreeDepth);
	pushConstant.VGBVoxelSize = VRPGRenderer::setting.voxelSize;
	pushConstant.VGBStartPos_Size = shaderio::float4(VRPGRenderer::setting.voxelGridStartPos, VRPGRenderer::setting.voxelGridResolution);
	pushConstant.lightVGBStartPos_Size = shaderio::float4(VRPGRenderer::setting.voxelGridStartPos, float(lightVoxelCount));
	pushConstant.lightVGBVoxelSize = shaderio::float4(lightVoxelSize, 1.0f);
	pushConstant.jitterRadiusScale = VRPGRenderer::setting.jitterRadiusScale;
	pushConstant.sceneInfoAddress = (shaderio::SceneInfo*)Application::sceneResource.bSceneInfo.address;

	// Must match the rotation the cached RIS tables were built with.
	pushConstant.randomRotateMatrix = VRPGRenderer::setting.risRandomRotateMatrix;
	pushConstant.padding1 = VRPGRenderer::setting.rotateOutgoing ? (VRPGRenderer::setting.temporalBinRotation ? 2 : 1) : 0;

	VkExtent2D sceneSize = Application::renderResolution;
	pushConstant.sceneSize = shaderio::uint2(sceneSize.width, sceneSize.height);
	VkExtent2D groupSize = nvvk::getGroupCounts(sceneSize, VkExtent2D{ FZB_PATHGUIDING_THREADGROUP_SIZE_X, FZB_PATHGUIDING_THREADGROUP_SIZE_Y });
	pushConstant.threadGroupCount = shaderio::uint2(groupSize.width, groupSize.height);
	pushConstant.dispatchOffset = shaderio::uint2(0, 0);

	pushInfo = {
		.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
		.layout = pipelineLayout,
		.stageFlags = VK_SHADER_STAGE_ALL,
		.offset = 0,
		.size = sizeof(shaderio::PathGuidingPushConstant_VRPG),
		.pValues = &pushConstant,
	};
}

void PathGuiding_VRPG::createGpuTimingResources() {
	const char* env = std::getenv("VRPG_GPU_TIMING");
	gpuTimingEnabled = env && std::atoi(env) != 0;
	if (!gpuTimingEnabled) return;
	const char* printEnv = std::getenv("VRPG_SAVE_FRAME");
	gpuTimingPrintFrame = printEnv ? std::atoi(printEnv) : 512;

	VkPhysicalDeviceProperties props{};
	vkGetPhysicalDeviceProperties(Application::app->getPhysicalDevice(), &props);
	gpuTimingTimestampPeriod = props.limits.timestampPeriod;

	VkQueryPoolCreateInfo qci{ .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
	if (vkCreateQueryPool(Application::app->getDevice(), &qci, nullptr, &gpuTimingQueryPool) != VK_SUCCESS)
	{
		gpuTimingEnabled = false;
		return;
	}
	Application::allocator.createBuffer(gpuTimingReadback, 2 * sizeof(uint64_t), VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
		VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
		VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
}

void PathGuiding_VRPG::readGpuTiming() {
	if (!gpuTimingEnabled || !gpuTimingPending || gpuTimingReadback.mapping == nullptr) return;
	gpuTimingPending = false;
	uint64_t ts[2] = { 0, 0 };
	const VkResult qr = vkGetQueryPoolResults(Application::app->getDevice(), gpuTimingQueryPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
		VK_QUERY_RESULT_64_BIT);
	if (qr != VK_SUCCESS) std::fprintf(stderr, "VRPG DIAG: query results failed (%d)\n", (int)qr);
	const double ms = double(ts[1] - ts[0]) * double(gpuTimingTimestampPeriod) / 1e6;
	if (Application::frameIndex <= 12)
	{
		std::fprintf(stderr, "VRPG DIAG: ts0=%llu ts1=%llu period=%.3f ms=%.4f\n", (unsigned long long)ts[0], (unsigned long long)ts[1], (double)gpuTimingTimestampPeriod, ms);
		std::fflush(stderr);
	}
	if (Application::frameIndex > 8) { gpuTimingSumMs += ms; ++gpuTimingCount; }
	if (Application::frameIndex == gpuTimingPrintFrame)
	{
		std::fprintf(stderr, "VRPG DIAG: PathGuiding GPU avg %.4f ms (frames 9..%d, n=%d)\n",
			gpuTimingSumMs / std::max(1, gpuTimingCount), gpuTimingPrintFrame, gpuTimingCount);



		std::fflush(stderr);
	}
}

void PathGuiding_VRPG::beginGpuTiming(VkCommandBuffer cmd) {
	if (!gpuTimingEnabled) return;
	vkCmdResetQueryPool(cmd, gpuTimingQueryPool, 0, 2);
	vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, gpuTimingQueryPool, 0);
}

void PathGuiding_VRPG::endGpuTiming(VkCommandBuffer cmd) {
	if (!gpuTimingEnabled) return;
	vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, gpuTimingQueryPool, 1);
	gpuTimingPending = true;
}

void PathGuiding_VRPG::render(VkCommandBuffer cmd) {
	NVVK_DBG_SCOPE(cmd, "PathGuiding_render");

	readGpuTiming();

	updateDataPerFrame(cmd);

	// bind the shader first: it establishes the pipeline layout that the push descriptor set targets
	VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
	vkCmdBindShadersEXT(cmd, 1, &stage, &computeShader_pathGuiding);

	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, staticDescPack.getSetPtr(), 0, nullptr);

	nvvk::WriteSetContainer write{};
	write.append(dynamicDescPack.makeWrite(shaderio::DynamicSetBindingPoints_PT::eTlas_PT), asManager->asBuilder.tlas);
	vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 1, write.size(), write.data());

	const VkExtent2D sceneSize = Application::renderResolution;
	const VkExtent2D groupSize = nvvk::getGroupCounts(sceneSize, VkExtent2D{ FZB_PATHGUIDING_THREADGROUP_SIZE_X, FZB_PATHGUIDING_THREADGROUP_SIZE_Y });

	// long paths exceed the GPU watchdog in one dispatch, split the image into horizontal bands
	beginGpuTiming(cmd);

	const uint32_t bandCount = pushConstant.maxDepth >= 8 ? 4u : 1u;
	const uint32_t bandGroupHeight = (groupSize.height + bandCount - 1u) / bandCount;
	for (uint32_t band = 0; band < bandCount; ++band) {
		const uint32_t groupY = band * bandGroupHeight;
		if (groupY >= groupSize.height) break;
		const uint32_t dispatchGroupHeight = std::min(bandGroupHeight, groupSize.height - groupY);

		pushConstant.dispatchOffset = shaderio::uint2(0, groupY * FZB_PATHGUIDING_THREADGROUP_SIZE_Y);
		vkCmdPushConstants2(cmd, &pushInfo);
		vkCmdDispatch(cmd, groupSize.width, dispatchGroupHeight, 1);
	}

	endGpuTiming(cmd);
}

void PathGuiding_VRPG::createDescriptorSetLayout() {
	nvvk::DescriptorBindings bindings;
	bindings.addBinding({ .binding = shaderio::StaticSetBindingPoints_PT::eTextures_PT,
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.descriptorCount = std::max(uint32_t(Application::sceneResource.textures.size()), 1u),
		.stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = shaderio::StaticSetBindingPoints_PT::eOutImage_PT,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_ALL });

	bindings.addBinding({ .binding = (uint32_t)shaderio::PathGuidingBindingPoints_VRPG::eClusterInfo_Octree,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.descriptorCount = (uint32_t)VRPGRenderer::source.clusterInfoBuffer_Octree.size(), .stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = (uint32_t)shaderio::PathGuidingBindingPoints_VRPG::eLightNodeData_Octree,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.descriptorCount = (uint32_t)VRPGRenderer::source.lightNodeDataBuffer_Octree.size(), .stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = (uint32_t)shaderio::PathGuidingBindingPoints_VRPG::eCandidateSubTreeInfo,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = (uint32_t)shaderio::PathGuidingBindingPoints_VRPG::eCandidateLeafNodeData,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = (uint32_t)shaderio::PathGuidingBindingPoints_VRPG::eCandidateSampleData,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = (uint32_t)shaderio::PathGuidingBindingPoints_VRPG::eCandidateSamplePrefixWSum,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = (uint32_t)shaderio::PathGuidingBindingPoints_VRPG::eGlobalInfo,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = (uint32_t)shaderio::PathGuidingBindingPoints_VRPG::eClusterData_Octree,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.descriptorCount = (uint32_t)VRPGRenderer::source.clusterDataBuffer_Octree.size(), .stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = (uint32_t)shaderio::PathGuidingBindingPoints_VRPG::eNearbyClusterInfos,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_ALL });

	bindings.addBinding({ .binding = (uint32_t)shaderio::PathGuidingBindingPoints_VRPG::eClusterLabelGrid,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = (uint32_t)shaderio::PathGuidingBindingPoints_VRPG::eSortedCandidateRanges,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_ALL });

	staticDescPack.init(bindings, Application::app->getDevice(), 1, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
		VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT);
	NVVK_DBG_NAME(staticDescPack.getLayout());
	NVVK_DBG_NAME(staticDescPack.getPool());
	NVVK_DBG_NAME(staticDescPack.getSet(0));

	bindings.clear();
	bindings.addBinding({ .binding = shaderio::DynamicSetBindingPoints_PT::eTlas_PT,
		.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_ALL });
	dynamicDescPack.init(bindings, Application::app->getDevice(), 0, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT);
}

void PathGuiding_VRPG::createDescriptorSet() {
	nvvk::WriteSetContainer write{};

	if (!Application::sceneResource.textures.empty()) {
		VkWriteDescriptorSet allTextures = staticDescPack.makeWrite(shaderio::StaticSetBindingPoints_PT::eTextures_PT, 0, 0,
			uint32_t(Application::sceneResource.textures.size()));
		write.append(allTextures, Application::sceneResource.textures.data());
	}
	VkWriteDescriptorSet outImageWrite = staticDescPack.makeWrite(shaderio::StaticSetBindingPoints_PT::eOutImage_PT, 0, 0, 1);
	write.append(outImageWrite, gBuffers->getColorImageView(VRPGRenderer::eImgRendered), VK_IMAGE_LAYOUT_GENERAL);

	auto writeArray = [&](shaderio::PathGuidingBindingPoints_VRPG binding, std::vector<nvvk::Buffer>& buffers) {
		VkWriteDescriptorSet w = staticDescPack.makeWrite((uint32_t)binding, 0, 0, (uint32_t)buffers.size());
		write.append(w, buffers.data());
	};
	auto writeOne = [&](shaderio::PathGuidingBindingPoints_VRPG binding, nvvk::Buffer& buffer) {
		VkWriteDescriptorSet w = staticDescPack.makeWrite((uint32_t)binding, 0, 0, 1);
		write.append(w, buffer, 0, buffer.bufferSize);
	};

	writeArray(shaderio::PathGuidingBindingPoints_VRPG::eClusterInfo_Octree, VRPGRenderer::source.clusterInfoBuffer_Octree);
	writeArray(shaderio::PathGuidingBindingPoints_VRPG::eLightNodeData_Octree, VRPGRenderer::source.lightNodeDataBuffer_Octree);
	writeArray(shaderio::PathGuidingBindingPoints_VRPG::eClusterData_Octree, VRPGRenderer::source.clusterDataBuffer_Octree);
	writeOne(shaderio::PathGuidingBindingPoints_VRPG::eGlobalInfo, VRPGRenderer::source.globalInfoBuffer);
	writeOne(shaderio::PathGuidingBindingPoints_VRPG::eCandidateSubTreeInfo, VRPGRenderer::source.candidateSubTreeInfoBuffer);
	writeOne(shaderio::PathGuidingBindingPoints_VRPG::eCandidateLeafNodeData, VRPGRenderer::source.candidateLeafNodeDataBuffer);
	writeOne(shaderio::PathGuidingBindingPoints_VRPG::eCandidateSampleData, VRPGRenderer::source.candidateSampleDataBuffer);
	writeOne(shaderio::PathGuidingBindingPoints_VRPG::eCandidateSamplePrefixWSum, VRPGRenderer::source.candidateSamplePrefixWSumBuffer);
	writeOne(shaderio::PathGuidingBindingPoints_VRPG::eNearbyClusterInfos, VRPGRenderer::source.nearbyClusterInfoBuffer);
	writeOne(shaderio::PathGuidingBindingPoints_VRPG::eClusterLabelGrid, VRPGRenderer::source.clusterLabelGridBuffer);
	writeOne(shaderio::PathGuidingBindingPoints_VRPG::eSortedCandidateRanges, VRPGRenderer::source.sortedCandidateRangeBuffer);

	vkUpdateDescriptorSets(Application::app->getDevice(), write.size(), write.data(), 0, nullptr);
}

void PathGuiding_VRPG::createPipeline() {
	const VkPushConstantRange pushConstantRange{ .stageFlags = VK_SHADER_STAGE_ALL, .offset = 0, .size = sizeof(shaderio::PathGuidingPushConstant_VRPG) };
	// set 0 = static buffers, set 1 = the push descriptor set holding the TLAS (same as VRPG)
	std::array<VkDescriptorSetLayout, 2> layouts = { {staticDescPack.getLayout(), dynamicDescPack.getLayout()} };
	const VkPipelineLayoutCreateInfo pipelineLayoutInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = (uint32_t)layouts.size(),
		.pSetLayouts = layouts.data(),
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &pushConstantRange,
	};
	NVVK_CHECK(vkCreatePipelineLayout(Application::app->getDevice(), &pipelineLayoutInfo, nullptr, &pipelineLayout));
	NVVK_DBG_NAME(pipelineLayout);
}

void PathGuiding_VRPG::compileAndCreateShaders() {
	const std::filesystem::path shaderPath = std::filesystem::path(__FILE__).parent_path() / "shaders";
	const std::filesystem::path shaderSource = shaderPath / "pathGuiding.slang";
	VkShaderModuleCreateInfo shaderCode = FzbRenderer::compileSlangShader(shaderSource, {});

	std::array<VkDescriptorSetLayout, 2> layouts = { {staticDescPack.getLayout(), dynamicDescPack.getLayout()} };
	const VkPushConstantRange pushConstantRange{ .stageFlags = VK_SHADER_STAGE_ALL, .offset = 0, .size = sizeof(shaderio::PathGuidingPushConstant_VRPG) };
	VkShaderCreateInfoEXT shaderInfo{
		.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
		.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
		.pName = "computeMain_VRPG",
		.setLayoutCount = (uint32_t)layouts.size(),
		.pSetLayouts = layouts.data(),
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &pushConstantRange,
	};
	shaderInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	shaderInfo.nextStage = 0;
	shaderInfo.codeSize = shaderCode.codeSize;
	shaderInfo.pCode = shaderCode.pCode;
	VkDevice device = Application::app->getDevice();
	vkDestroyShaderEXT(device, computeShader_pathGuiding, nullptr);
	vkCreateShadersEXT(device, 1U, &shaderInfo, nullptr, &computeShader_pathGuiding);
	NVVK_DBG_NAME(computeShader_pathGuiding);
}
