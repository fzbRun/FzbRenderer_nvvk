#include "PathTracingRenderer.h"
#include <common/Application/Application.h>
#include <nvvk/formats.hpp>
#include "common/Shader/nvvk/shaderio.h"
#include <nvgui/sky.hpp>
#include <nvvk/default_structs.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <common/Shader/Shader.h>
#include <common/utils.hpp>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <fstream>
#include <nvutils/file_operations.hpp>
#include <nvvk/helpers.hpp>

FzbRenderer::PathTracingRenderer::PathTracingRenderer(pugi::xml_node& rendererNode) {
	ptContext.setContextInfo();

	if (pugi::xml_node maxDepthNode = rendererNode.child("maxDepth")) 
		pushValues.maxDepth = std::stoi(maxDepthNode.attribute("value").value());
	if (pugi::xml_node sppNode = rendererNode.child("spp"))
		pushValues.spp = std::stoi(sppNode.attribute("value").value());
	if (pugi::xml_node useNEENode = rendererNode.child("useNEE"))
		useNEE = std::string(useNEENode.attribute("value").value()) == "true";
	if (pugi::xml_node useRCVNode = rendererNode.child("useRCV"))
		useRCV = std::string(useRCVNode.attribute("value").value()) == "true";

	// E1: accumulation count. maxFrames = 1 -> per-frame independent output (no accumulation).
	// rendererInfo.xml <maxFrames value="N"/> or FZB_MAX_FRAMES overrides the default.
	if (pugi::xml_node maxFramesNode = rendererNode.child("maxFrames"))
		maxFrames = std::clamp(maxFramesNode.attribute("value").as_int(maxFrames), 1, MAX_FRAME);
	if (const char* maxFramesEnv = std::getenv("FZB_MAX_FRAMES"); maxFramesEnv != nullptr && maxFramesEnv[0] != 0)
		maxFrames = std::clamp(std::atoi(maxFramesEnv), 1, MAX_FRAME);

	// Debug / automation hook: <saveFrame> plus the PT_SAVE_FRAME override.  Inactive as long as
	// saveFrame stays -1, so every renderer sharing this class pays nothing for it.
	// as_int(-1) keeps a missing / non numeric value from throwing out of the constructor (a
	// std::stoi here would terminate the process on <saveFrame/> without a value).
	if (pugi::xml_node saveFrameNode = rendererNode.child("saveFrame"))
		saveFrame = std::clamp(saveFrameNode.attribute("value").as_int(-1), -1, MAX_FRAME);
	// Unified save-frame resolution (E0): env (PT_SAVE_FRAME / FZB_SAVE_FRAME) > xml <saveFrame> > off.
	saveFrame = FzbRenderer::resolveSaveFrame(saveFrame, "PT_SAVE_FRAME");
	// PT_SAVE_LINEAR (dump only): any non empty value other than "0" switches the linear HDR text
	// dump on.  Same "empty is ignored" rule so exporting the variable as "" cannot change a run.
	if (const char* text = std::getenv("PT_SAVE_LINEAR"))
		saveLinear = (text[0] != '\0') && (std::strcmp(text, "0") != 0);
}
//-----------------------------------------创造光追管线----------------------------------------------------------
/*
void FzbRenderer::PathTracingRenderer::createShaderBindingTable(const VkRayTracingPipelineCreateInfoKHR& rtPipelineInfo) {
	//STB，顾名思义，就是shader大的绑定表；
	//其将pipeline各个阶段的shader组进行绑定
	//每个实例只能用每个阶段的shader组中的一个条目
	//每个组和条目都需要对齐
SCOPED_TIMER(__FUNCTION__);
Application::allocator.destroyBuffer(sbtBuffer);

//STB中shader必须对齐
VkDevice device = Application::app->getDevice();
uint32_t handleSize = rtProperties.shaderGroupHandleSize;		//shader句柄的大小
uint32_t handleAlignment = rtProperties.shaderGroupHandleAlignment;		//每个shader的对齐
uint32_t baseAlignment = rtProperties.shaderGroupBaseAlignment;		//每个shader组的对齐
uint32_t groupCount = rtPipelineInfo.groupCount;

size_t dataSize = handleSize * groupCount;	//目前每组只有一个shader（条目），所以乘以组数
shaderHandles.resize(dataSize);
NVVK_CHECK(vkGetRayTracingShaderGroupHandlesKHR(device, rtPipeline, 0, groupCount, dataSize, shaderHandles.data()));

auto alignUp = [](uint32_t size, uint32_t alignment) {return (size + alignment - 1) & ~(alignment - 1); };
uint32_t raygenSize = alignUp(handleSize, handleAlignment);		//目前没有附加数据，所以都一样
uint32_t missSize = alignUp(handleSize, handleAlignment);
uint32_t hitSize = alignUp(handleSize, handleAlignment);
uint32_t callableSize = 0;

uint32_t raygenOffset = 0;
uint32_t missOffset = alignUp(raygenSize, baseAlignment);
uint32_t hitOffset = alignUp(missOffset + missSize, baseAlignment);
uint32_t callableOffset = alignUp(hitOffset + hitSize, baseAlignment);

size_t bufferSize = callableOffset + callableSize;
NVVK_CHECK(Application::allocator.createBuffer(
	sbtBuffer, bufferSize,
	VK_BUFFER_USAGE_2_SHADER_BINDING_TABLE_BIT_KHR, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
));
NVVK_DBG_NAME(sbtBuffer.buffer);
uint8_t* pData = static_cast<uint8_t*>(sbtBuffer.mapping);

memcpy(pData + raygenOffset, shaderHandles.data() + 0 * handleSize, handleSize);
raygenRegion.deviceAddress = sbtBuffer.address + raygenOffset;
raygenRegion.stride = raygenSize;	//raygen中每个shader的条目
raygenRegion.size = raygenSize;		//raygen组总大小

memcpy(pData + missOffset, shaderHandles.data() + 1 * handleSize, handleSize);	//shaderHandles是紧密的
missRegion.deviceAddress = sbtBuffer.address + missOffset;
missRegion.stride = missSize;
missRegion.size = missSize;

memcpy(pData + hitOffset, shaderHandles.data() + 2 * handleSize, handleSize);
hitRegion.deviceAddress = sbtBuffer.address + hitOffset;
hitRegion.stride = hitSize;
hitRegion.size = hitSize;

callableRegion.deviceAddress = 0;
callableRegion.stride = 0;
callableRegion.size = 0;

LOGI(" Shader binding table created and populated\n");
}
*/
//-----------------------------------------创造光追管线----------------------------------------------------------
/*
整个rtPipeline的逻辑应该是：
1. 确定rtPipelien有哪些阶段stages：raygen->miss/(anyhit->hit)
2. 为每个阶段创建group，表示这个阶段可能有多个不同的shader，如hit有两个，一个处理导体，一个处理电介质
3. 创建SBT，将每个阶段的shader（条目）绑定到SBT中（有严格的对齐要求）
4. 再创建tlas时可以指定instanceShaderBindingTableRecordOffset，表面其使用每个组中的那个shader（条目），如电介质可以使用专门处理电介质的hit
*/
void FzbRenderer::PathTracingRenderer::createRayTracingDescriptorLayout() {
	SCOPED_TIMER(__FUNCTION__);
	nvvk::DescriptorBindings bindings;
	bindings.addBinding({ 
			.binding = shaderio::StaticSetBindingPoints_PT::eTextures_PT,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = std::max(uint32_t(Application::sceneResource.textures.size()), 1u),
			.stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({	//分辨率变化的话就需要重新赋值
			.binding = shaderio::StaticSetBindingPoints_PT::eOutImage_PT,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_ALL});
	staticDescPack.init(bindings, Application::app->getDevice(), 1, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
		VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT);

	NVVK_DBG_NAME(staticDescPack.getLayout());
	NVVK_DBG_NAME(staticDescPack.getPool());
	NVVK_DBG_NAME(staticDescPack.getSet(0));

	bindings.clear();
	bindings.addBinding({
			.binding = shaderio::DynamicSetBindingPoints_PT::eTlas_PT,
			.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_ALL
		});
	dynamicDescPack.init(bindings, Application::app->getDevice(), 0, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT);

	LOGI("Ray tracing descriptor layout created\n");
}
void FzbRenderer::PathTracingRenderer::createRayTracingDescriptor() {
	nvvk::WriteSetContainer write{};
	if (!Application::sceneResource.textures.empty()) {
		VkWriteDescriptorSet    allTextures =
			staticDescPack.makeWrite(shaderio::StaticSetBindingPoints_PT::eTextures_PT, 0, 0, uint32_t(Application::sceneResource.textures.size()));
		nvvk::Image* allImages = Application::sceneResource.textures.data();
		write.append(allTextures, allImages);
	}
	VkWriteDescriptorSet    OutImageWrite =
		staticDescPack.makeWrite(shaderio::StaticSetBindingPoints_PT::eOutImage_PT, 0, 0, 1);
	write.append(OutImageWrite, gBuffers.getColorImageView(eImgRendered), VK_IMAGE_LAYOUT_GENERAL);

	vkUpdateDescriptorSets(Application::app->getDevice(), write.size(), write.data(), 0, nullptr);
}
void FzbRenderer::PathTracingRenderer::createRayTracingPipeline() {
	SCOPED_TIMER(__FUNCTION__);
	LOGI(" Creating ray tracing pipeline Structure\n");

	Application::allocator.destroyBuffer(sbtBuffer);
	if (ptComputePipeline != VK_NULL_HANDLE) { vkDestroyPipeline(Application::app->getDevice(), ptComputePipeline, nullptr); ptComputePipeline = VK_NULL_HANDLE; }
	vkDestroyPipeline(Application::app->getDevice(), rtPipeline, nullptr);
	vkDestroyPipelineLayout(Application::app->getDevice(), pipelineLayout, nullptr);

	//这里的枚举是指为了自己识别，真正有用的是stage，如VK_SHADER_STAGE_RAYGEN_BIT_KHR这些
	//nvvk的addIndices函数会将所有相同stage的shader作为一个group的条目
	enum StageIndices {
		eRaygen,
		eMiss,
		eClosestHit,
		//eAnyHit,

		eClosestHit_HitTest,

		eCallable_DiffuseMaterial,
		eCallable_ConductorMaterial,
		eCallable_DielectricMaterial,
		eCallable_RoughConductorMaterial,
		eCallable_RoughDielectricMaterial,
		eCallable_RoughPlasticMaterial,
		eShaderGroupCount
	};
	std::vector<VkPipelineShaderStageCreateInfo> stages(eShaderGroupCount);
	for(auto& s : stages)
		s.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;

	addPathTracingSlangMacro();
	std::string shaderSlangName;
	if (useNEE) shaderSlangName = "pathTracingNEEShaders.slang";
	else if (useRCV) shaderSlangName = "pathTracingRCVShaders.slang";
	else shaderSlangName = "pathTracingShaders.slang";
	pushValues.HitTestShaderIndex = 1;

	//VkShaderModuleCreateInfo shaderCode = compileSlangShader("pathTracingShaders.slang", {});
	std::filesystem::path shaderPath = std::filesystem::path(__FILE__).parent_path() / "shaders";
	std::filesystem::path shaderSource = shaderPath / shaderSlangName;
	VkShaderModuleCreateInfo shaderCode = FzbRenderer::compileSlangShader(shaderSource, {});

	stages[eRaygen].pNext = &shaderCode;
	stages[eRaygen].pName = "raygenMain";
	stages[eRaygen].stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
	stages[eMiss].pNext = &shaderCode;
	stages[eMiss].pName = "rayMissMain";
	stages[eMiss].stage = VK_SHADER_STAGE_MISS_BIT_KHR;

	stages[eClosestHit].pNext = &shaderCode;
	stages[eClosestHit].pName = "rayClosestHitMain";
	stages[eClosestHit].stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;

	//stages[eAnyHit].pNext = &shaderCode;
	//stages[eAnyHit].pName = "rayAnyHitMain";
	//stages[eAnyHit].stage = VK_SHADER_STAGE_ANY_HIT_BIT_KHR;

	stages[eClosestHit_HitTest].pNext = &shaderCode;
	stages[eClosestHit_HitTest].pName = "HitTestClosestHitMain";
	stages[eClosestHit_HitTest].stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;

	stages[eCallable_DiffuseMaterial].pNext = &shaderCode;
	stages[eCallable_DiffuseMaterial].pName = "diffuseMaterialMain";
	stages[eCallable_DiffuseMaterial].stage = VK_SHADER_STAGE_CALLABLE_BIT_KHR;

	stages[eCallable_ConductorMaterial].pNext = &shaderCode;
	stages[eCallable_ConductorMaterial].pName = "conductorMaterialMain";
	stages[eCallable_ConductorMaterial].stage = VK_SHADER_STAGE_CALLABLE_BIT_KHR;

	stages[eCallable_DielectricMaterial].pNext = &shaderCode;
	stages[eCallable_DielectricMaterial].pName = "dielectricMaterialMain";
	stages[eCallable_DielectricMaterial].stage = VK_SHADER_STAGE_CALLABLE_BIT_KHR;

	stages[eCallable_RoughConductorMaterial].pNext = &shaderCode;
	stages[eCallable_RoughConductorMaterial].pName = "roughConductorMaterialMain";
	stages[eCallable_RoughConductorMaterial].stage = VK_SHADER_STAGE_CALLABLE_BIT_KHR;

	stages[eCallable_RoughDielectricMaterial].pNext = &shaderCode;
	stages[eCallable_RoughDielectricMaterial].pName = "roughDielectricMaterialMain";
	stages[eCallable_RoughDielectricMaterial].stage = VK_SHADER_STAGE_CALLABLE_BIT_KHR;

	stages[eCallable_RoughPlasticMaterial].pNext = &shaderCode;
	stages[eCallable_RoughPlasticMaterial].pName = "roughPlasticMaterialMain";
	stages[eCallable_RoughPlasticMaterial].stage = VK_SHADER_STAGE_CALLABLE_BIT_KHR;

	std::vector<VkRayTracingShaderGroupCreateInfoKHR> shader_groups;	//表示光线追踪pipeline有几个阶段，光纤生成->打中/没打中
	VkRayTracingShaderGroupCreateInfoKHR group{ VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR };
	group.anyHitShader = VK_SHADER_UNUSED_KHR;
	group.closestHitShader = VK_SHADER_UNUSED_KHR;
	group.generalShader = VK_SHADER_UNUSED_KHR;
	group.intersectionShader = VK_SHADER_UNUSED_KHR;

	//光线生成shader组，此时只有一个条目（shader）
	group.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	group.generalShader = eRaygen;
	shader_groups.push_back(group);

	//光线没打中shader组，此时只有一个条目（shader）
	group.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	group.generalShader = eMiss;
	shader_groups.push_back(group);

	//光线打中shader组，此时只有一个条目（shader）
	group.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
	group.generalShader = VK_SHADER_UNUSED_KHR;
	group.closestHitShader = eClosestHit;
	//group.anyHitShader = eAnyHit;
	shader_groups.push_back(group);

	group.closestHitShader = eClosestHit_HitTest;
	shader_groups.push_back(group);

	group.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	group.closestHitShader = VK_SHADER_UNUSED_KHR;

	group.generalShader = eCallable_DiffuseMaterial;
	shader_groups.push_back(group);

	group.generalShader = eCallable_ConductorMaterial;
	shader_groups.push_back(group);

	group.generalShader = eCallable_DielectricMaterial;
	shader_groups.push_back(group);

	group.generalShader = eCallable_RoughConductorMaterial;
	shader_groups.push_back(group);

	group.generalShader = eCallable_RoughDielectricMaterial;
	shader_groups.push_back(group);

	group.generalShader = eCallable_RoughPlasticMaterial;
	shader_groups.push_back(group);

	const VkPushConstantRange push_constant{ VK_SHADER_STAGE_ALL, 0, sizeof(shaderio::PathTracingPushConstant) };

	VkPipelineLayoutCreateInfo pipeline_layout_create_info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	pipeline_layout_create_info.pushConstantRangeCount = 1;
	pipeline_layout_create_info.pPushConstantRanges = &push_constant;

	std::vector<VkDescriptorSetLayout> layouts = { { staticDescPack.getLayout(), dynamicDescPack.getLayout()} };	//二合一
	pipeline_layout_create_info.setLayoutCount = uint32_t(layouts.size());
	pipeline_layout_create_info.pSetLayouts = layouts.data();
	vkCreatePipelineLayout(Application::app->getDevice(), &pipeline_layout_create_info, nullptr, &pipelineLayout);
	NVVK_DBG_NAME(pipelineLayout);

	// Optional PT NEE-off compute/RayQuery execution model; default off (old RT pipeline unchanged).
	useCsRayQuery = false;
	if (const char* cs = std::getenv("PT_CS_RAYQUERY"); cs != nullptr && cs[0] != '\0' && std::atoi(cs) != 0) {
		if (useNEE || useRCV) {
			std::fprintf(stderr, "PT CS: PT_CS_RAYQUERY only supported for PT NEE-off; keeping RT pipeline\n");
			std::fflush(stderr);
		} else { useCsRayQuery = true; }
	}

	VkRayTracingPipelineCreateInfoKHR rtPipelineInfo{ VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR };
	rtPipelineInfo.stageCount = static_cast<uint32_t>(stages.size());
	rtPipelineInfo.pStages = stages.data();
	rtPipelineInfo.groupCount = static_cast<uint32_t>(shader_groups.size());
	rtPipelineInfo.pGroups = shader_groups.data();
	rtPipelineInfo.maxPipelineRayRecursionDepth = std::min(MAX_DEPTH, ptContext.rtProperties.maxRayRecursionDepth);		//最大bounce数
	rtPipelineInfo.layout = pipelineLayout;
#ifdef PathTracingMotionBlur
	rtPipelineInfo.flags = VK_PIPELINE_CREATE_RAY_TRACING_ALLOW_MOTION_BIT_NV;
#endif
	vkCreateRayTracingPipelinesKHR(Application::app->getDevice(), {}, {}, 1, & rtPipelineInfo, nullptr, &rtPipeline);
	NVVK_DBG_NAME(rtPipeline);

	LOGI("Ray tracing pipeline layout created successfully\n");

	//hitShader条目在group中会同时存储shaderhandle和data，这个data包含三角形索引范围、AABB和自定义数据
	//如可以通过PrimitiveIndex函数获得三角形索引
	//sbtGenerator.addData(nvvk::SBTGenerator::eHit, 1, hitShaderRecord[0]);		//data会与group中的条目（shader描述符）放在一起，需要一起对齐
	//sbtGenerator.addData(nvvk::SBTGenerator::eHit, 2, hitShaderRecord[1]);
	//createShaderBindingTable(rtPipelineInfo);
	FzbRenderer::createShaderBindingTable(rtPipelineInfo, rtPipeline, sbtGenerator, sbtBuffer);
	if (useCsRayQuery) createPTComputePipeline();
}
//-----------------------------------------光追函数----------------------------------------------------------
void FzbRenderer::PathTracingRenderer::rayTraceScene(VkCommandBuffer cmd) {
	NVVK_DBG_SCOPE(cmd);

	if (useCsRayQuery) {
		const VkExtent2D& size = Application::renderResolution;
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ptComputePipeline);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, staticDescPack.getSetPtr(), 0, nullptr);
		nvvk::WriteSetContainer write{};
		write.append(dynamicDescPack.makeWrite(shaderio::DynamicSetBindingPoints_PT::eTlas_PT), asManager.asBuilder.tlas);
		vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 1, write.size(), write.data());
		const VkPushConstantsInfo pushInfo{ .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO, .layout = pipelineLayout,
			.stageFlags = VK_SHADER_STAGE_ALL, .size = sizeof(shaderio::PathTracingPushConstant), .pValues = &pushValues };
		vkCmdPushConstants2(cmd, &pushInfo);
		vkCmdDispatch(cmd, (size.width + 7u) / 8u, (size.height + 7u) / 8u, 1u);
		return;
	}

	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rtPipeline);

	const VkBindDescriptorSetsInfo bindDescriptorSetsInfo{
		.sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
		.stageFlags = VK_SHADER_STAGE_ALL,
		.layout = pipelineLayout,
		.firstSet = 0,
		.descriptorSetCount = 1,
		.pDescriptorSets = staticDescPack.getSetPtr()
	};
	//vkCmdBindDescriptorSets2(cmd, &bindDescriptorSetsInfo);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipelineLayout, 0, 1,
		staticDescPack.getSetPtr(), 0, nullptr);

	nvvk::WriteSetContainer write{};
	write.append(dynamicDescPack.makeWrite(shaderio::DynamicSetBindingPoints_PT::eTlas_PT), asManager.asBuilder.tlas);
	vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipelineLayout, 1, write.size(), write.data());

	const VkPushConstantsInfo pushInfo{
		.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
		.layout = pipelineLayout,
		.stageFlags = VK_SHADER_STAGE_ALL,
		.size = sizeof(shaderio::PathTracingPushConstant),
		.pValues = &pushValues
	};
	vkCmdPushConstants2(cmd, &pushInfo);

	const nvvk::SBTGenerator::Regions& regions = sbtGenerator.getSBTRegions();
	const VkExtent2D& size = Application::renderResolution;// Application::app->getViewportSize();
	vkCmdTraceRaysKHR(cmd, &regions.raygen, &regions.miss, &regions.hit, &regions.callable, size.width, size.height, 1);
}

void FzbRenderer::PathTracingRenderer::updateDataPerFrame(VkCommandBuffer cmd) {}
//-----------------------------------------渲染器行为----------------------------------------------------------
void FzbRenderer::PathTracingRenderer::init() {
	ptContext.getRayTracingPropertiesAndFeature();

	asManager.init();	//建立AS
	sbtGenerator.init(Application::app->getDevice(), ptContext.rtProperties);

	Renderer::createGBuffer(false, true, 1, {1, 1});

	createRayTracingDescriptorLayout();
	Renderer::createPipelineLayout(sizeof(shaderio::PathTracingPushConstant));
	createRayTracingDescriptor();
	createRayTracingPipeline();

	initFlipEval("PT_FLIP_EVAL");
	initMseEval("PT_MSE_EVAL");

	Renderer::init();
}
void FzbRenderer::PathTracingRenderer::clean() {
	cleanFlipEval();
	cleanMseEval();

	Renderer::clean();
	VkDevice device = Application::app->getDevice();

	asManager.clean();
	sbtGenerator.deinit();

	vkDestroyPipeline(device, rtPipeline, nullptr);
	if (ptComputePipeline != VK_NULL_HANDLE) { vkDestroyPipeline(device, ptComputePipeline, nullptr); ptComputePipeline = VK_NULL_HANDLE; }
	Application::allocator.destroyBuffer(sbtBuffer);
};
void FzbRenderer::PathTracingRenderer::uiRender() {
	bool& UIModified = Application::UIModified;

	namespace PE = nvgui::PropertyEditor;
	Application::viewportImage = gBuffers.getDescriptorSet(eImgTonemapped);

	if (ImGui::Begin("PathTracingSettings"))
	{
		ImGui::SeparatorText("Jitter");
		//UIModified |= ImGui::SliderInt("Max Acc Frames", &maxFrames, 1, MAX_FRAME);
		PE::begin();
		UIModified |= PE::DragInt("Max Frames", &maxFrames);
		PE::end();
		ImGui::TextDisabled("Current PathTracing Frame: %d", pushValues.frameIndex);
		ImGui::TextDisabled("Current Renderer Frame: %d", Application::frameIndex);


		ImGui::SeparatorText("Bounces");
		{
			if (useRCV) ImGui::Text("Bounce depth = 3");
			else {
				PE::begin();
				PE::SliderInt("Bounces Depth", &pushValues.maxDepth, 1, std::min(MAX_DEPTH, ptContext.rtProperties.maxRayRecursionDepth), "%d", ImGuiSliderFlags_AlwaysClamp,
					"Maximum Bounces depth");
				PE::end();
			}
		}
		ImGui::SeparatorText("SPP");
		{
			PE::begin();
			UIModified |= PE::SliderInt("SPP", &pushValues.spp, 1, 64, "%d", ImGuiSliderFlags_AlwaysClamp,
				"Sample Per Pixel");
			PE::end();
		}

		bool NEEChange = ImGui::Checkbox("USE NEE", (bool*)&useNEE);
		if (NEEChange) {
			vkQueueWaitIdle(Application::app->getQueue(0).queue);
			createRayTracingPipeline();

			UIModified |= NEEChange;
		}

		if (ptContext.rtPosFetchFeature.rayTracingPositionFetch == VK_FALSE)
		{
			ImGui::TextColored({ 1, 0, 0, 1 }, "ERROR: Position Fetch not supported!");
			ImGui::Text("This hardware does not support");
			ImGui::Text("VK_KHR_ray_tracing_position_fetch");
			ImGui::Text("Please use RTX 20 series or newer GPU.");
		}
		else
		{
			ImGui::TextColored({ 0, 1, 0, 1 }, "Position Fetch: SUPPORTED");
			ImGui::Separator();
		}
	}
	ImGui::End();

	if(UIModified) resetFrame();
};
void FzbRenderer::PathTracingRenderer::resize(VkCommandBuffer cmd, const VkExtent2D& size) {
	NVVK_CHECK(gBuffers.update(cmd, size));

	nvvk::WriteSetContainer write{};
	VkWriteDescriptorSet    OutImageWrite =
		staticDescPack.makeWrite(shaderio::StaticSetBindingPoints_PT::eOutImage_PT, 0, 0, 1);
	write.append(OutImageWrite, gBuffers.getColorImageView(eImgRendered), VK_IMAGE_LAYOUT_GENERAL);

	vkUpdateDescriptorSets(Application::app->getDevice(), write.size(), write.data(), 0, nullptr);
};
void FzbRenderer::PathTracingRenderer::preRender() {
	pollFlipStats();
	pollMseStats();

	Scene& scene = Application::sceneResource;

	if (scene.cameraChange) resetFrame();	//如果相机参数变化，则从新累计帧

	if (scene.periodInstanceCount + scene.randomInstanceCount > 0 || scene.hasDynamicLight) maxFrames = 1;
	if (Application::frameIndex == 0)
	{
		const bool staticScene = scene.periodInstanceCount == 0 && scene.randomInstanceCount == 0 && !scene.hasDynamicLight;
		std::fprintf(stderr, "SCENE STATIC: scene=%s isStaticScene=%d period=%u random=%u dynamicLight=%d maxFrames=%d\n",
			scene.name.c_str(), staticScene ? 1 : 0, scene.periodInstanceCount, scene.randomInstanceCount,
			scene.hasDynamicLight ? 1 : 0, maxFrames);
		std::fflush(stderr);
	}
	pushValues.frameIndex = Application::frameIndex;
	pushValues.maxFrameCount = maxFrames;
	pushValues.time = Application::sceneResource.time;

	pushValues.sceneInfoAddress = (shaderio::SceneInfo*)Application::sceneResource.bSceneInfo.address;

	asManager.updateToplevelAS();

	// Debug / automation hook: save the tonemapped result of frame 'saveFrame'.
	// Done here rather than in render() because render() returns early once
	// frameIndex >= maxFrames, while preRender() still runs, so the last accumulated frame can
	// still be saved.  Inactive when saveFrame < 0.
	if (FzbRenderer::shouldSaveFrame(Application::frameIndex, saveFrame + 1))
	{
		vkDeviceWaitIdle(Application::app->getDevice());
		const std::string path = FzbRenderer::snapshotPath("pt_snapshot.png");
		FzbRenderer::saveToneMappedToFile(path, gBuffers.getColorImage(eImgTonemapped), gBuffers.getSize());
		LOGI("PathTracing: wrote %s\n", path.c_str());
		std::fprintf(stderr, "PathTracing DIAG: snapshot frame=%d saved=%s maxFrames=%d\n", Application::frameIndex, path.c_str(), maxFrames);
		std::fflush(stderr);

		// PT_SAVE_LINEAR (dump only): eImgRendered is the ray shader's RGBA32F untonemapped running
		// average, and the energy comparison has to happen in linear HDR.  A .hdr goes through stbi's
		// RGBE, which truncates ~0.2%, so the image is converted to a linear tiled RGBA32F image and
		// written as float text instead.  Row 0 of the file is row 0 of the image (no flip); the
		// offline reader walks layout.rowPitch exactly like nvvk::saveImageToFile does.
		if (saveLinear)
		{
			const VkExtent2D       linearSize     = gBuffers.getSize();
			const VkDevice         device         = Application::app->getDevice();
			const VkPhysicalDevice physicalDevice = Application::app->getPhysicalDevice();

			VkCommandBuffer cmd            = Application::app->createTempCmdBuffer();
			VkImage         dstImage       = VK_NULL_HANDLE;
			VkDeviceMemory  dstImageMemory = VK_NULL_HANDLE;
			const VkResult  linearResult   = nvvk::imageToLinear(cmd, device, physicalDevice,
                                                               gBuffers.getColorImage(eImgRendered), linearSize,
                                                               dstImage, dstImageMemory,
                                                               VK_FORMAT_R32G32B32A32_SFLOAT);
			Application::app->submitAndWaitTempCmdBuffer(cmd);

			if (linearResult != VK_SUCCESS || dstImage == VK_NULL_HANDLE || dstImageMemory == VK_NULL_HANDLE)
			{
				LOGE("PathTracing: PT_SAVE_LINEAR readback failed (VkResult %d)\n", int(linearResult));
			}
			else
			{
				VkImageSubresource  subResource{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
				VkSubresourceLayout layout{};
				vkGetImageSubresourceLayout(device, dstImage, &subResource, &layout);
				const char* data = nullptr;
				if (vkMapMemory(device, dstImageMemory, 0, VK_WHOLE_SIZE, 0, (void**)&data) != VK_SUCCESS || data == nullptr)
				{
					LOGE("PathTracing: PT_SAVE_LINEAR vkMapMemory failed\n");
				}
				else
				{
					data += layout.offset;
					std::filesystem::path linearPath =
						std::filesystem::path(nvutils::getExecutablePath()).replace_filename("pt_linear.txt");
					std::ofstream linearFile(linearPath, std::ios::binary);
					if (!linearFile.is_open())
					{
						LOGE("PathTracing: could not open %s\n", linearPath.string().c_str());
					}
					else
					{
						char linearLine[128];
						linearFile << linearSize.width << ' ' << linearSize.height << '\n';
						for (uint32_t y = 0; y < linearSize.height; ++y)
						{
							const float* row = reinterpret_cast<const float*>(data + size_t(y) * layout.rowPitch);
							for (uint32_t x = 0; x < linearSize.width; ++x)
							{
								const float* pixel = row + size_t(x) * 4;
								std::snprintf(linearLine, sizeof(linearLine), "%u %u %.9g %.9g %.9g\n", x, y,
								              pixel[0], pixel[1], pixel[2]);
								linearFile << linearLine;
							}
						}
						linearFile.close();
						LOGI("PathTracing: wrote %s (%dx%d, frameIndex=%d, maxFrameCount=%d)\n",
						     linearPath.string().c_str(), linearSize.width, linearSize.height,
						     pushValues.frameIndex, pushValues.maxFrameCount);
					}
					vkUnmapMemory(device, dstImageMemory);
				}
			}
			if (dstImageMemory != VK_NULL_HANDLE)
				vkFreeMemory(device, dstImageMemory, nullptr);
			if (dstImage != VK_NULL_HANDLE)
				vkDestroyImage(device, dstImage, nullptr);
		}
		FzbRenderer::requestExitAfterSnapshot();
		saveFrame = -1;
	}
}
void FzbRenderer::PathTracingRenderer::render(VkCommandBuffer* cmdPtr) {
	VkCommandBuffer cmd = cmdPtr[0];
	NVVK_DBG_SCOPE(cmd);

	//maxFrames等于1表示只要一帧，我们就每帧都替换
	if (pushValues.frameIndex >= maxFrames && maxFrames > 1) return;

	updateDataPerFrame(cmd);
	rayTraceScene(cmd);
	if (useCsRayQuery) nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	else nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	Renderer::postProcess(cmd);
	evaluateFlipCurrentFrame(cmd, gBuffers.getColorImage(eImgTonemapped), gBuffers.getDescriptorImageInfo(eImgTonemapped));
	evaluateMseCurrentFrame(cmd, gBuffers.getColorImage(eImgTonemapped));
};

void FzbRenderer::PathTracingRenderer::compileAndCreateShaders() {
	createRayTracingPipeline();
};

void FzbRenderer::PathTracingRenderer::initFlipEval(const char* perRendererEnv) {
	const char* specific = std::getenv(perRendererEnv);
	const char* generic = std::getenv("FZB_FLIP_EVAL");
	bool enabled = false;
	if (specific != nullptr && specific[0] != 0) enabled = std::atoi(specific) != 0;
	else if (generic != nullptr && generic[0] != 0) enabled = std::atoi(generic) != 0;
	if (!enabled) return;

	const char* referencePath = std::getenv("FZB_FLIP_REFERENCE");
	if (referencePath == nullptr || referencePath[0] == 0) {
		std::fprintf(stderr, "FLIP: eval requested but FZB_FLIP_REFERENCE is not set; disabled.\n");
		return;
	}

	FLIPCreateInfo info{};
	info.referenceImagePath = std::filesystem::path(referencePath);
	info.pixelsPerDegree = 67.0206f;
	info.referenceIsSRGB = true;
	info.testIsSRGB = true;
	if (const char* testPath = std::getenv("FZB_FLIP_TEST_IMAGE"); testPath != nullptr && testPath[0] != 0)
		info.testImagePath = std::filesystem::path(testPath);

	flipEval = std::make_unique<FLIP>();
	flipEval->init(info);
	flipEvalRequestedFlag = true;
	std::fprintf(stderr, "FLIP: eval enabled (%s) reference=%s ppd=67.0206 test=%s\n", perRendererEnv, referencePath,
		info.testImagePath.empty() ? "<current frame>" : info.testImagePath.string().c_str());
	std::fflush(stderr);
}

void FzbRenderer::PathTracingRenderer::cleanFlipEval() {
	if (flipEval) {
		flipEval->clean();
		flipEval.reset();
	}
	flipEvalRequestedFlag = false;
}

void FzbRenderer::PathTracingRenderer::evaluateFlipCurrentFrame(VkCommandBuffer cmd, VkImage tonemapped, const VkDescriptorImageInfo& descriptor) {
	if (!flipEval) return;
	// E7: sample FLIP every N frames (FZB_FLIP_EVERY), default 1 (every frame). Non-sampled frames skip
	// the FLIP dispatch and therefore also the per-frame readback/pooling in pollStats().
	static const int flipEvery = [] {
		const char* e = std::getenv("FZB_FLIP_EVERY");
		return (e != nullptr && e[0] != 0) ? std::max(1, std::atoi(e)) : 1;
	}();
	if (flipEvery > 1 && (Application::frameIndex % uint32_t(flipEvery)) != 0) return;
	nvvk::Image testImage{};
	testImage.image = tonemapped;
	testImage.descriptor = descriptor;
	flipEval->evaluateFrame(cmd, testImage);
}

void FzbRenderer::PathTracingRenderer::pollFlipStats() {
	if (flipEval) flipEval->pollStats();
}

void FzbRenderer::PathTracingRenderer::initMseEval(const char* perRendererEnv) {
	const char* specific = std::getenv(perRendererEnv);
	const char* generic = std::getenv("FZB_MSE_EVAL");
	bool enabled = false;
	if (specific != nullptr && specific[0] != 0) enabled = std::atoi(specific) != 0;
	else if (generic != nullptr && generic[0] != 0) enabled = std::atoi(generic) != 0;
	if (!enabled) return;
	auto mse = std::make_unique<FzbRenderer::MSE>();
	if (!mse->initFromEnvironment()) return;
	mseEval = std::move(mse);
	mseEvalRequestedFlag = true;
	std::fprintf(stderr, "MSE: eval enabled (%s) reference=%s every=%d\n", perRendererEnv, mseEval->referencePath().c_str(), mseEval->everyFrames());
	std::fflush(stderr);
}

void FzbRenderer::PathTracingRenderer::cleanMseEval() {
	if (mseEval) {
		mseEval->clean();
		mseEval.reset();
	}
	mseEvalRequestedFlag = false;
}

void FzbRenderer::PathTracingRenderer::evaluateMseCurrentFrame(VkCommandBuffer cmd, VkImage tonemapped) {
	if (!mseEval) return;
	nvvk::Image testImage{};
	testImage.image = tonemapped;
	testImage.format = VK_FORMAT_R8G8B8A8_UNORM;
	testImage.extent = { gBuffers.getSize().width, gBuffers.getSize().height, 1 };
	mseEval->evaluateFrame(cmd, testImage);
}

void FzbRenderer::PathTracingRenderer::pollMseStats() {
	if (mseEval) mseEval->pollStats();
}

void FzbRenderer::PathTracingRenderer::createPTComputePipeline() {
	VkDevice device = Application::app->getDevice();
	if (ptComputePipeline != VK_NULL_HANDLE) { vkDestroyPipeline(device, ptComputePipeline, nullptr); ptComputePipeline = VK_NULL_HANDLE; }
	std::filesystem::path shaderPath = std::filesystem::path(__FILE__).parent_path() / "shaders" / "pathTracingCS.slang";
	VkShaderModuleCreateInfo code = FzbRenderer::compileSlangShader(shaderPath, {});
	if (code.pCode == nullptr || code.codeSize == 0) {
		std::fprintf(stderr, "PT CS: pathTracingCS.slang failed to compile; falling back to RT pipeline\n");
		std::fflush(stderr); useCsRayQuery = false; return;
	}
	VkShaderModule module = VK_NULL_HANDLE;
	VkResult result = vkCreateShaderModule(device, &code, nullptr, &module);
	if (result != VK_SUCCESS) {
		std::fprintf(stderr, "PT CS: vkCreateShaderModule failed (%d); falling back to RT pipeline\n", int(result));
		std::fflush(stderr); useCsRayQuery = false; return;
	}
	VkComputePipelineCreateInfo info{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	info.stage.module = module;
	info.stage.pName = "raygenCSMain";
	info.layout = pipelineLayout;
	result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &ptComputePipeline);
	vkDestroyShaderModule(device, module, nullptr);
	if (result != VK_SUCCESS) {
		ptComputePipeline = VK_NULL_HANDLE;
		std::fprintf(stderr, "PT CS: vkCreateComputePipelines failed (%d); falling back to RT pipeline\n", int(result));
		std::fflush(stderr); useCsRayQuery = false; return;
	}
	std::fprintf(stderr, "PT CS: enabled (PT_CS_RAYQUERY=1), compute pipeline pathTracingCS.slang::raygenCSMain, 8x8 groups; directional light uses inline RayQuery\n");
	std::fflush(stderr);
}
