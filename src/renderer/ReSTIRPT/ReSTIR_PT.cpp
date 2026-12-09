#include "ReSTIR_PT.h"

#include <common/Application/Application.h>
#include <common/Shader/Shader.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

#include <nvutils/file_operations.hpp>
#include <nvutils/logger.hpp>
#include <nvvk/helpers.hpp>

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
	spp              = readXmlInt(block, "spp", 1);
	mode             = readXmlInt(block, "mode", 1);
	frameCap         = readXmlInt(block, "maxFrames", 1);

	ptSaveFrame      = readEnvInt("RESTIR_PT_SAVE_FRAME", ptSaveFrame);
	debugDump        = readEnvInt("RESTIR_PT_DEBUG_DUMP", debugDump);
	temporalReuse    = readEnvInt("RESTIR_PT_TEMPORAL_REUSE", temporalReuse);
	spatialNeighbors = readEnvInt("RESTIR_PT_SPATIAL_NEIGHBORS", spatialNeighbors);
	seedBase         = readEnvInt("RESTIR_PT_SEED_BASE", seedBase);
	frameCap         = readEnvInt("RESTIR_PT_MAX_FRAMES", frameCap);
	exitAfterSave    = readEnvInt("RESTIR_PT_EXIT_AFTER_SAVE", exitAfterSave);
	verbose          = readEnvInt("RESTIR_PT_VERBOSE", verbose);

	// M0 skeleton: reuse is parsed so the xml/env contract is stable, but nothing consumes it yet.
	spatialNeighbors = std::clamp(spatialNeighbors, 0, ReSTIR_PT_MaxSpatialNeighbors);
	frameCap         = std::max(frameCap, 1);
	// The base accumulates while maxFrameCount > 1 and replaces the image every frame at 1, which
	// is exactly the "1 spp" / "mean of N frames" switch the M0 gate needs.
	maxFrames = frameCap;

	// Automation: the logger keeps its log file buffered by default, so a run that has to be
	// killed before the snapshot leaves a 0-byte log.  Flush per line when a save frame is
	// requested so the log always shows how far the run got.
	if (ptSaveFrame >= 0)
		nvutils::Logger::getInstance().setFileFlush(true);
	LOGI("ReSTIR_PT: xml renderer type = \"%s\", scene = \"%s\"\n", rendererNode.attribute("type").value(),
	     Application::sceneResource.scenePath.string().c_str());

	LOGI("ReSTIR_PT: M0 skeleton (no temporal / spatial reuse). maxFrames = %d, "
	     "saveFrame = %d, debugDump = %d, temporalReuse = %d, spatialNeighbors = %d, seedBase = %d\n",
	     frameCap, ptSaveFrame, debugDump, temporalReuse, spatialNeighbors, seedBase);
	LOGI("ReSTIR_PT: env exitAfterSave = %d, verbose = %d (RESTIR_PT_VERBOSE)\n", exitAfterSave, verbose);
}

void FzbRenderer::ReSTIR_PT::init() {
	LOGI("ReSTIR_PT::init: enter (ptSaveFrame = %d)\n", ptSaveFrame);

	// MODE: <mode> in rendererInfo.xml is the default (1 = f*W, the production path) and
	// RESTIR_PT_MODE overrides it; mode 0 (f/p_source) is an explicit A/B control only.
	mode = readEnvInt("RESTIR_PT_MODE", mode);
	if (mode != 0 && mode != 1) {
		LOGE("ReSTIR_PT: RESTIR_PT_MODE = %d is out of range [0, 1], using mode = 1\n", mode);
		mode = 1;
	}
	LOGI("ReSTIR_PT::init: mode = %d (0 = f/p_source, 1 = f*W), spp = %d\n", mode, spp);

	PathTracingRenderer::init();
	LOGI("ReSTIR_PT::init: base PathTracingRenderer::init done\n");

	// M-1 gate evidence: the scene must have exactly one active light so that PT's
	// NEE_MAX_SAMPLE_NUM = 1 cannot drop one.
	LOGI("ReSTIR_PT: renderer = ReSTIR_PT, numLights = %d\n", Application::sceneResource.sceneInfo.numLights);

	// Startup observability for the closed form in gate1 / compare_energy.py: the parser needs the
	// scene's own light[0] geometry (pos/edge1/edge2/color/intensity), not a hand-copied constant.
	const int lightCount = std::clamp<int>(Application::sceneResource.sceneInfo.numLights, 0, LIGHT_COUNT);
	for (int i = 0; i < lightCount; ++i) {
		const shaderio::Light& light = Application::sceneResource.sceneInfo.lights[i];
		LOGI("ReSTIR_PT: light[%d] type = %d pos = (%.6f, %.6f, %.6f) edge1 = (%.6f, %.6f, %.6f) "
		     "edge2 = (%.6f, %.6f, %.6f) direction = (%.6f, %.6f, %.6f) color = (%.6f, %.6f, %.6f) "
		     "intensity = %.6f SphericalRectangleSample = %d\n",
		     i, int(light.type), light.pos.x, light.pos.y, light.pos.z, light.edge1.x, light.edge1.y,
		     light.edge1.z, light.edge2.x, light.edge2.y, light.edge2.z, light.direction.x, light.direction.y,
		     light.direction.z, light.color.x, light.color.y, light.color.z, light.intensity,
		     int(light.SphericalRectangleSample));
	}

	LOGI("ReSTIR_PT::init: entering compilePasses\n");
	compilePasses();
	LOGI("ReSTIR_PT::init: exit (passesReady = %d, passPipelines[1] = %s, [4] = %s)\n", int(passesReady),
	     passPipelines[1] != VK_NULL_HANDLE ? "ok" : "null", passPipelines[4] != VK_NULL_HANDLE ? "ok" : "null");
}

void FzbRenderer::ReSTIR_PT::clean() {
	destroyPasses();
	PathTracingRenderer::clean();
}

void FzbRenderer::ReSTIR_PT::compileAndCreateShaders() {
	PathTracingRenderer::compileAndCreateShaders();
	compilePasses();
}

void FzbRenderer::ReSTIR_PT::createPassResources() {
	if (reservoirBuf.buffer != VK_NULL_HANDLE)
		return;
	const VkDevice device = Application::app->getDevice();
	const VkExtent2D size = gBuffers.getSize();
	LOGI("ReSTIR_PT: createPassResources enter (gBuffers = %ux%u)\n", size.width, size.height);
	reservoirBytes = VkDeviceSize(size.width) * VkDeviceSize(size.height) * sizeof(shaderio::PTReservoir);
	LOGI("ReSTIR_PT: createPassResources: creating reservoir (%llu B) + staging\n",
	     (unsigned long long)reservoirBytes);
	if (Application::allocator.createBuffer(reservoirBuf, reservoirBytes,
	        VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT,
	        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0) != VK_SUCCESS) {
		LOGE("ReSTIR_PT: reservoir buffer creation failed\n");
		return;
	}
	if (Application::allocator.createBuffer(stagingBuf, reservoirBytes,
	        VK_BUFFER_USAGE_2_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
	        VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT) != VK_SUCCESS) {
		LOGE("ReSTIR_PT: staging buffer creation failed\n");
		return;
	}
	if (stagingBuf.mapping)
		std::memset(stagingBuf.mapping, 0, size_t(reservoirBytes));
	LOGI("ReSTIR_PT: createPassResources: buffers created (staging mapping = %s)\n",
	     stagingBuf.mapping != nullptr ? "ok" : "null");

	nvvk::DescriptorBindings bindings;
	// set 1: binding 0 stays the TLAS (pathTracingCommon.slang hardcodes it), binding 1 is the
	// reservoir.  initial/shade include pathTracingCommon for RayQuery, so the order is fixed.
	bindings.addBinding({ .binding = shaderio::ReSTIR_PTSet1BindingPoints::eTlas_ReSTIR_PT,
	                      .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
	                      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT });
	bindings.addBinding({ .binding = shaderio::ReSTIR_PTSet1BindingPoints::eReservoir_ReSTIR_PT,
	                      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	                      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT });
	// NOTE: getSet(0) on a default-constructed pack indexes an empty vector (UB -> access violation),
	// so the "not initialized yet" test must be getLayout().
	if (passDescPack.getLayout() == VK_NULL_HANDLE) {
		const VkResult packResult = passDescPack.init(bindings, device, 1, 0, 0);
		LOGI("ReSTIR_PT: createPassResources: passDescPack.init = %d, layout = %p, sets = %zu\n",
		     int(packResult), (void*)passDescPack.getLayout(), passDescPack.getSets().size());
	}
	// F-3: the descriptors are written here, once.  asManager.asBuilder.tlas is final after the base
	// init() (updateTopLevelAS_nvvk early-returns while the scene has no dynamic instances), so no
	// per-frame descriptor update is needed.  TODO: if a dynamic AS rebuild is added, call
	// updatePassDescriptors() again after the rebuild (or ring-buffer the set).
	updatePassDescriptors();
	LOGI("ReSTIR_PT: reservoir %llu B, set1 = {0 = TLAS, 1 = reservoir} (written once, not per frame)\n",
	     (unsigned long long)reservoirBytes);
}

void FzbRenderer::ReSTIR_PT::updatePassDescriptors() {
	// Called once from createPassResources() and again every frame: asManager.updateToplevelAS()
	// may rebuild the TLAS, and the reservoir buffer is recreated on resize.  Both writes are cheap.
	if (passDescPack.getSets().empty())
		return;
	const VkDevice device = Application::app->getDevice();
	nvvk::WriteSetContainer write{};
	write.append(passDescPack.makeWrite(shaderio::ReSTIR_PTSet1BindingPoints::eTlas_ReSTIR_PT, 0, 0, 1),
	             asManager.asBuilder.tlas);
	VkDescriptorBufferInfo bufferInfo{ reservoirBuf.buffer, 0, VK_WHOLE_SIZE };
	write.append(passDescPack.makeWrite(shaderio::ReSTIR_PTSet1BindingPoints::eReservoir_ReSTIR_PT, 0, 0, 1),
	             bufferInfo);
	vkUpdateDescriptorSets(device, write.size(), write.data(), 0, nullptr);
}

void FzbRenderer::ReSTIR_PT::destroyPassResources() {
	// Idempotent: clean() / destroyPasses() and the resize rebuild in render() all call this, and
	// nvvk::ResourceAllocator::destroyBuffer already resets the nvvk::Buffer it is given.
	if (reservoirBuf.buffer != VK_NULL_HANDLE) {
		LOGI("ReSTIR_PT: destroyPassResources: free reservoir (%llu B)\n", (unsigned long long)reservoirBytes);
		Application::allocator.destroyBuffer(reservoirBuf);
	}
	if (stagingBuf.buffer != VK_NULL_HANDLE) {
		LOGI("ReSTIR_PT: destroyPassResources: free staging (%llu B)\n", (unsigned long long)reservoirBytes);
		Application::allocator.destroyBuffer(stagingBuf);
	}
	reservoirBytes = 0;
}

void FzbRenderer::ReSTIR_PT::writeDump(int frameNumber) {
	const VkDevice device = Application::app->getDevice();
	if (reservoirBuf.buffer == VK_NULL_HANDLE || stagingBuf.buffer == VK_NULL_HANDLE
	    || stagingBuf.mapping == nullptr || reservoirBytes == 0) {
		LOGE("ReSTIR_PT: writeDump skipped (reservoir = %d, staging = %d, mapping = %d, bytes = %llu)\n",
		     int(reservoirBuf.buffer != VK_NULL_HANDLE), int(stagingBuf.buffer != VK_NULL_HANDLE),
		     int(stagingBuf.mapping != nullptr), (unsigned long long)reservoirBytes);
		return;
	}
	const VkExtent2D size = gBuffers.getSize();

	// Open the file before touching the GPU so every failure below has nothing to clean up.
	std::filesystem::path path =
		std::filesystem::path(nvutils::getExecutablePath()).replace_filename("restir_pt_debug.txt");
	std::ofstream file(path, std::ios::binary);
	if (!file.is_open()) {
		LOGE("ReSTIR_PT: could not open %s\n", path.string().c_str());
		return;
	}

	VkCommandBuffer cmd = Application::app->createTempCmdBuffer();
	// X6: the reservoir (initial) and the linear image (shade) were written by the save frame's compute
	// passes.  The previous submission's queue order is not an access/visibility guarantee, so this
	// temp command buffer starts with an explicit shader-write -> transfer-read barrier.
	const VkMemoryBarrier shaderToTransfer{ VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
	                                        VK_ACCESS_TRANSFER_READ_BIT };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
	                     &shaderToTransfer, 0, nullptr, 0, nullptr);
	const VkBufferMemoryBarrier reservoirBarrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
	                                              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
	                                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
	                                              reservoirBuf.buffer, 0, VK_WHOLE_SIZE };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1,
	                     &reservoirBarrier, 0, nullptr);
	VkBufferCopy region{ 0, 0, reservoirBytes };
	vkCmdCopyBuffer(cmd, reservoirBuf.buffer, stagingBuf.buffer, 1, &region);
	const VkBufferMemoryBarrier transferToHost{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
	                                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
	                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
	                                            stagingBuf.buffer, 0, VK_WHOLE_SIZE };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
	                     &transferToHost, 0, nullptr);
	// Columns 12-14 must be the save frame's accumulated *linear* image (eImgRendered), not a single
	// sample's f*W: the M0 gate compares the 4096-frame mean against the closed form.  Same helper the
	// base PT_SAVE_LINEAR path uses (PathTracingRenderer.cpp:493-530).
	VkImage        linearImage       = VK_NULL_HANDLE;
	VkDeviceMemory linearImageMemory = VK_NULL_HANDLE;
	const VkResult linearResult      = nvvk::imageToLinear(cmd, device, Application::app->getPhysicalDevice(),
	                                                       gBuffers.getColorImage(eImgRendered), size, linearImage,
	                                                       linearImageMemory, VK_FORMAT_R32G32B32A32_SFLOAT);
	if (linearResult != VK_SUCCESS) {
		// F-6: imageToLinear can leave a created image behind when its own memory allocation fails;
		// the cleanup block below destroys whatever handle it did produce.
		LOGE("ReSTIR_PT: imageToLinear(eImgRendered) failed (%d); linear columns 12-14 will be 0\n",
		     int(linearResult));
	}
	Application::app->submitAndWaitTempCmdBuffer(cmd);

	const shaderio::PTReservoir* res = reinterpret_cast<const shaderio::PTReservoir*>(stagingBuf.mapping);

	const char* linearBase     = nullptr;
	size_t      linearRowPitch = 0;
	bool        linearMapped   = false;
	if (linearResult == VK_SUCCESS && linearImage != VK_NULL_HANDLE && linearImageMemory != VK_NULL_HANDLE) {
		VkImageSubresource  subResource{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
		VkSubresourceLayout layout{};
		vkGetImageSubresourceLayout(device, linearImage, &subResource, &layout);
		void* mapped = nullptr;
		if (vkMapMemory(device, linearImageMemory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS && mapped != nullptr) {
			linearBase     = reinterpret_cast<const char*>(mapped) + layout.offset;
			linearRowPitch = layout.rowPitch;
			linearMapped   = true;
		}
	}
	LOGI("ReSTIR_PT: dump linear readback (result = %d, mapped = %d, rowPitch = %zu)\n", int(linearResult),
	     int(linearMapped), linearRowPitch);

	file << frameNumber << ' ' << seedBase << ' ' << size.width << ' ' << size.height << " 16\n";
	char line[320];
	for (uint32_t y = 0; y < size.height; ++y) {
		for (uint32_t x = 0; x < size.width; ++x) {
			const shaderio::PTReservoir& r = res[size_t(y) * size.width + x];
			// Columns: single source is build/logs/restir_pt/compare_energy.py (0-based, append only).
			// 0-1 x/y, 2-4 hitPos(x1), 5 matIdx(x1), 6-8 f(z), 9 W, 10 pHat, 11 hitCount,
			// 12-14 linearColor (save frame's accumulated linear image), 15 p_source.
			const float W = r.pHat > 0.0f ? r.weightSum / r.pHat : 0.0f;
			float       linearR = 0.0f, linearG = 0.0f, linearB = 0.0f;
			if (linearBase != nullptr) {
				const float* linearPix =
				    reinterpret_cast<const float*>(linearBase + size_t(y) * linearRowPitch + size_t(x) * 16);
				linearR = linearPix[0];
				linearG = linearPix[1];
				linearB = linearPix[2];
			}
			std::snprintf(line, sizeof(line),
			              "%u %u %.9g %.9g %.9g %d %.9g %.9g %.9g %.9g %.9g %u %.9g %.9g %.9g %.9g\n", x, y,
			              r.hitPos.x, r.hitPos.y, r.hitPos.z, r.matIdx, r.radiance.x, r.radiance.y,
			              r.radiance.z, W, r.pHat, r.hitCount, linearR, linearG, linearB, r.pSource);
			file << line;
		}
	}
	file.close();
	if (linearMapped)
		vkUnmapMemory(device, linearImageMemory);
	if (linearImageMemory != VK_NULL_HANDLE)
		vkFreeMemory(device, linearImageMemory, nullptr);
	if (linearImage != VK_NULL_HANDLE)
		vkDestroyImage(device, linearImage, nullptr);
	std::error_code dumpEc;
	const auto      dumpBytes = std::filesystem::file_size(path, dumpEc);
	LOGI("ReSTIR_PT: wrote %s (frame %d, %ux%u, %llu B on disk, linear = %d, ec=%d)\n", path.string().c_str(),
	     frameNumber, size.width, size.height, (unsigned long long)dumpBytes, int(linearMapped),
	     int(dumpEc.value()));
}

void FzbRenderer::ReSTIR_PT::compilePasses() {
	if (passesReady)
		return;

	LOGI("ReSTIR_PT: compilePasses enter\n");
	const VkDevice device = Application::app->getDevice();

	createPassResources();
	LOGI("ReSTIR_PT: compilePasses: set1 resources ready (layout = %p, sets = %zu)\n",
	     (void*)passDescPack.getLayout(), passDescPack.getSets().size());

	VkPushConstantRange range{};
	range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	range.offset     = 0;
	range.size       = sizeof(shaderio::ReSTIR_PTPushConstant);

	VkDescriptorSetLayout setLayouts[2] = { staticDescPack.getLayout(), passDescPack.getLayout() };
	VkPipelineLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	layoutInfo.setLayoutCount         = 2;
	layoutInfo.pSetLayouts            = setLayouts;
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
		LOGI("ReSTIR_PT: compiling pass %d/5: %s (%s)\n", i + 1, passes[i].file, passes[i].entry);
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
		// S1d: every pass uses the two-set layout (set 0 = base pack, set 1 = reservoir).
		info.layout       = passLayout;
		const VkResult result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &passPipelines[i]);
		if (result == VK_SUCCESS)
			LOGI("ReSTIR_PT: pass %d/%d compiled: %s (%s)\n", i + 1, 5, passes[i].file, passes[i].entry);
		else
			LOGE("ReSTIR_PT: vkCreateComputePipelines failed (%d) for %s\n", int(result), passes[i].file);

		vkDestroyShaderModule(device, module, nullptr);
	}

	// F-7: a failed pass must not be dispatched later, so passesReady is only true when every pipeline
	// exists (the render guard binds both [1] and [4]).
	int readyCount = 0;
	for (VkPipeline pipeline : passPipelines)
		if (pipeline != VK_NULL_HANDLE)
			++readyCount;
	passesReady = (readyCount == int(passPipelines.size()));
	LOGI("ReSTIR_PT: compilePasses done (passesReady = %d, pipelines = %d/%zu)\n", int(passesReady), readyCount,
	     passPipelines.size());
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
	// Leak fix: reservoir/staging are VMA allocations that outlive the pipelines, and passDescPack
	// owns its own set1 layout/pool/set.  Free both here so allocator.deinit() has nothing to report.
	destroyPassResources();
	const bool hadPack = passDescPack.getLayout() != VK_NULL_HANDLE;
	passDescPack.deinit();
	passesReady = false;
	LOGI("ReSTIR_PT: destroyPasses done (passDescPack freed = %d, reservoirBytes = %llu)\n", int(hadPack),
	     (unsigned long long)reservoirBytes);
}

void FzbRenderer::ReSTIR_PT::preRender() {
	PathTracingRenderer::preRender();

	// Same hook as ReSTIR_GI2: path tracing counts frameIndex from 0, so the frame that completes
	// the requested number of samples is saveFrame + 1.
	if (ptSaveFrame >= 0 && Application::frameIndex == ptSaveFrame + 1) {
		LOGI("ReSTIR_PT: save hook at frameIndex = %d (ptSaveFrame = %d, debugDump = %d)\n",
		     Application::frameIndex, ptSaveFrame, debugDump);
		// X7: debugDump == 0 (the default) must have no dump side effect.  The "an all-zero dump is
		// still written" rule only applies to a run that explicitly sets DEBUG_DUMP=1.
		if (debugDump != 0) {
			writeDump(Application::frameIndex - 1);
			LOGI("ReSTIR_PT: dump step finished, snapshot next\n");
		}
		else {
			LOGI("ReSTIR_PT: dump skipped (debugDump=0)\n");
		}
		writeSnapshot(Application::frameIndex - 1);
		LOGI("ReSTIR_PT: snapshot step finished (exitAfterSave = %d)\n", exitAfterSave);
		ptSaveFrame = -1;
		if (exitAfterSave != 0) {
			LOGI("ReSTIR_PT: RESTIR_PT_EXIT_AFTER_SAVE=1 -> Application::app->close()\n");
			Application::app->close();
		}
	}
}

void FzbRenderer::ReSTIR_PT::render(VkCommandBuffer* cmdPtr) {
	VkCommandBuffer cmd = cmdPtr[0];
	if (verbose != 0)
		LOGI("ReSTIR_PT::render: frameIndex = %d, size = %ux%u, reservoirBytes = %llu, passesReady = %d\n",
		     Application::frameIndex, gBuffers.getSize().width, gBuffers.getSize().height,
		     (unsigned long long)reservoirBytes, int(passesReady));

	// The pass resources are created in init() while gBuffers is still 1x1; recreate them on the
	// first render, when the real resolution is known.
	{
		const VkExtent2D s = gBuffers.getSize();
		const VkDeviceSize need = VkDeviceSize(s.width) * s.height * sizeof(shaderio::PTReservoir);
		if (need != reservoirBytes) {
			destroyPassResources();
			createPassResources();
		}
	}

	// M0: initial writes the canonical sample into the reservoir, shade turns it into outImage.
	// The base class' ray tracing pipeline is not traced any more; set 0 (textures + outImage) and
	// set 1 (TLAS + reservoir) are the descriptor chain the passes need.
	if (passesReady && passPipelines[1] != VK_NULL_HANDLE && passPipelines[4] != VK_NULL_HANDLE
	    && !passDescPack.getSets().empty()) {
		const VkExtent2D size = gBuffers.getSize();
		// X4: the pass shaders early-return when screenWidth / screenHeight are 0, and push constants
		// are zero unless pushed.  Every dispatch therefore pushes the full 48 B struct first.
		shaderio::ReSTIR_PTPushConstant pc{};
		pc.screenWidth      = int(size.width);
		pc.screenHeight     = int(size.height);
		pc.frameIndex       = Application::frameIndex;
		pc.maxFrameCount    = maxFrames;
		pc.spp              = spp;
		pc.temporalReuse    = temporalReuse;
		pc.spatialNeighbors = spatialNeighbors;
		pc.seedBase         = seedBase;
		pc.mode             = mode;
		pc.sceneInfoAddress = (shaderio::SceneInfo*)Application::sceneResource.bSceneInfo.address;
		if (verbose != 0)
			LOGI("ReSTIR_PT: push constant (%zu B): mode = %d, screenWidth = %d, screenHeight = %d, "
			     "frameIndex = %d, maxFrameCount = %d, seedBase = %d, spp = %d, temporalReuse = %d, "
			     "spatialNeighbors = %d, sceneInfoAddress = %p\n",
			     sizeof(pc), pc.mode, pc.screenWidth, pc.screenHeight, pc.frameIndex, pc.maxFrameCount,
			     pc.seedBase, pc.spp, pc.temporalReuse, pc.spatialNeighbors, (void*)pc.sceneInfoAddress);

		// F-3: set 1 (TLAS + reservoir) is written once in createPassResources(), not per frame.
		VkDescriptorSet sets[2] = { staticDescPack.getSet(0), passDescPack.getSet(0) };
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passLayout, 0, 2, sets, 0, nullptr);
		const uint32_t gx = (size.width + 15) / 16, gy = (size.height + 15) / 16;
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passPipelines[1]);  // initial
		vkCmdPushConstants(cmd, passLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
		vkCmdDispatch(cmd, gx, gy, 1);
		if (verbose != 0)
			LOGI("ReSTIR_PT: initial dispatched, pixel=%ux%u (groups %ux%u), frameIndex = %d\n", size.width,
			     size.height, gx, gy, Application::frameIndex);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, passPipelines[4]);  // shade
		vkCmdPushConstants(cmd, passLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
		vkCmdDispatch(cmd, gx, gy, 1);
		if (verbose != 0)
			LOGI("ReSTIR_PT: shade dispatched, pixel=%ux%u (groups %ux%u)\n", size.width, size.height, gx, gy);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}

	// Once-per-run unconditional summary: the per-frame dispatch / push-constant lines are behind
	// RESTIR_PT_VERBOSE, but the first frame still shows the grid / mode that is actually used.
	if (Application::frameIndex == 0) {
		const VkExtent2D size = gBuffers.getSize();
		LOGI("ReSTIR_PT: first frame dispatched, pixel=%ux%u, mode = %d, pushConstant = %zu B\n", size.width,
		     size.height, mode, sizeof(shaderio::ReSTIR_PTPushConstant));
		// M0 deliberately does not run temporal / spatial reuse: log it as a decision, not a silence.
		LOGI("ReSTIR_PT: temporal pass skipped (not implemented in M0); spatial pass skipped (not implemented in M0)\n");
	}

	Renderer::postProcess(cmd);
}

void FzbRenderer::ReSTIR_PT::writeSnapshot(int frameNumber) {
	std::filesystem::path path =
		std::filesystem::path(nvutils::getExecutablePath()).replace_filename("restir_pt_snapshot.png");
	// X8: the save hook runs in preRender(), which is called before Application::onRender()'s
	// previous-frame wait (src/common/Application/Application.cpp:366-376), so the save frame's shade
	// and tonemap writes may still be in flight on the GPU.  A full idle is cheap here: the dump and
	// the snapshot are only produced on the single save frame.
	vkDeviceWaitIdle(Application::app->getDevice());
	LOGI("ReSTIR_PT: writeSnapshot begin %s (frame %d, %dx%d, gpu idle)\n", path.string().c_str(), frameNumber,
	     gBuffers.getSize().width, gBuffers.getSize().height);
	Application::app->saveImageToFile(gBuffers.getColorImage(eImgTonemapped), gBuffers.getSize(), path.string());
	std::error_code pngEc;
	const bool      pngExists = std::filesystem::exists(path, pngEc);
	const auto      pngBytes  = pngExists ? std::filesystem::file_size(path, pngEc) : 0ull;
	LOGI("ReSTIR_PT: writeSnapshot done %s (frame %d, %dx%d, exists = %d, %llu B)\n", path.string().c_str(),
	     frameNumber, gBuffers.getSize().width, gBuffers.getSize().height, int(pngExists),
	     (unsigned long long)pngBytes);
}

void FzbRenderer::ReSTIR_PT::uiRender() {
	PathTracingRenderer::uiRender();
}
