#include "./VXPG.h"

#include <common/Application/Application.h>
#include <common/Shader/Shader.h>
#include <common/utils.hpp>
#include <nvvk/compute_pipeline.hpp>
#include <nvgui/property_editor.hpp>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <iomanip>
#include <utility>
#include <vector>
#include <fstream>
#include <sstream>
#include <nvvk/default_structs.hpp>
#include <nvvk/helpers.hpp>
#include <cstdio>

using namespace FzbRenderer;

namespace {

uint32_t vxpgNextPowerOfTwo(uint32_t value){
	uint32_t result = 1;
	while (result < value)
		result <<= 1;
	return result;
}

uint32_t vxpgStageMask(){
	const char* value = std::getenv("VXPG_STAGE_MASK");
	return value ? uint32_t(std::strtoul(value, nullptr, 0)) : 0xffffffffu;
}

uint32_t vxpgLog2(uint32_t value){
	uint32_t result = 0;
	while ((1u << result) < value)
		++result;
	return result;
}

}  // namespace

VXPGRenderer::VXPGRenderer(pugi::xml_node& rendererNode){
	// Ray tracing extensions must be registered before the Vulkan device is created.
	ptContext.setContextInfo();

	// The light tree intensities are accumulated bottom up with float atomics (see
	// vxpgTreeAccumulateMain). The device pNext chain may contain the feature struct only once.
	atomicFloatFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
	atomicFloatFeatures.shaderBufferFloat32AtomicAdd = VK_TRUE;
	bool atomicFloatAdded = false;
	for (const auto& extension : Application::vkContextInitInfo.deviceExtensions)
	{
		if (extension.extensionName != nullptr &&
		    std::strcmp(extension.extensionName, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME) == 0)
		{
			atomicFloatAdded = true;
			break;
		}
	}
	if (!atomicFloatAdded) Application::vkContextInitInfo.deviceExtensions.push_back({ VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME, &atomicFloatFeatures });

	if (pugi::xml_node node = rendererNode.child("maxDepth"))
		pushConstant.maxDepth = std::max(1, std::stoi(node.attribute("value").value()));
	if (pugi::xml_node node = rendererNode.child("spp"))
		pushConstant.spp = std::max(1, std::stoi(node.attribute("value").value()));
	// E1: accumulation count (1 = per-frame independent output).
	if (pugi::xml_node maxFramesNode = rendererNode.child("maxFrames"))
		maxFrames = std::clamp(maxFramesNode.attribute("value").as_int(maxFrames), 1, MAX_FRAME);
	if (const char* maxFramesEnv = std::getenv("FZB_MAX_FRAMES"); maxFramesEnv != nullptr && maxFramesEnv[0] != 0)
		maxFrames = std::clamp(std::atoi(maxFramesEnv), 1, MAX_FRAME);
	if (pugi::xml_node node = rendererNode.child("saveFrame"))
		xmlSaveFrame = node.attribute("value").as_int(-1);
	// env > xml; the previous VRPG_SAVE_FRAME/VXPG_SAVE_FRAME scripts keep working.
	resolvedSaveFrame = FzbRenderer::resolveSaveFrame(xmlSaveFrame, "VXPG_SAVE_FRAME");

	pushConstant.mode = int(shaderio::VXPG_SampleMode::eGuidePlusBsdf);
	// 0 = one sample MIS (no per voxel pdf weight), 1 = balance, 2 = power.
	pushConstant.misMode = 0;
	pushConstant.visibilityMode = int(shaderio::VXPG_VisibilityMode::eSpixel);

	// Sane defaults: the renderer must work with a rendererInfo.xml block that has no <VXPG>
	// settings at all (a zero would mean a 921.600 entry superpixel grid, i.e. ~400 MB of
	// buffers and a pass grid that never finishes).
#ifdef NDEBUG
	constexpr int defaultVoxelResolution = 64;
#else
	// Debug builds run unoptimised shaders: keep the voxel grid (and therefore the light tree)
	// small enough that a frame stays well below the GPU watchdog.
	constexpr int defaultVoxelResolution = 32;
#endif
	pushConstant.voxelResolution = defaultVoxelResolution;
	pushConstant.spixelSize = 32;
	// Jitter ranges for debugging (exposed in the panel):
	//   jitterRadius   guide sampling SP jitter, in voxel sizes
	//   padding0       superpixel lookup jitter, in pixels
	//   padding1       light injection VPL position jitter, in voxel sizes
	pushConstant.jitterRadius = 0.5f;
	pushConstant.padding0 = 8.0f;
	pushConstant.padding1 = 0.0f;   // SV injection jitter, off by default (it costs light)
	pushConstant.fireflyClamp = 0.0f;
	pushConstant.kmppWeightE = 1.0f;   // Eq. (4) w_E: weight of the irradiance term
	pushConstant.neeTMin = 1.0e-4f;   // NEE shadow ray epsilon (see VXPG_DirectLight)
	// Paper default: light injection, tree/KMPP and spixel weights are rebuilt every frame,
	// while static geometry bounds are cached. Setting this false freezes light/VBuffer and
	// the tree after the frame-1 warm-up (the explicit diagnostic "Rebuild Guiding" toggle).
	rebuildPerFrame = true;
	// 0 = one sample MIS (no per voxel pdf weight), 1 = balance, 2 = power.
	pushConstant.misMode = 1;

	// Read the settings defensively: a missing or malformed value must never throw inside the
	// renderer constructor (std::stoi would terminate the process).
	auto readInt = [](pugi::xml_node parent, const char* name, int fallback, int minimum, int maximum) {
		pugi::xml_node node = parent.child(name);
		if (!node)
			return fallback;
		const char* text = node.attribute("value").value();
		if (text == nullptr || text[0] == '\0')
			return fallback;
		try
		{
			return std::clamp(std::stoi(text), minimum, maximum);
		}
		catch (...)
		{
			LOGW("VXPG: invalid value \"%s\" for <%s>, using %d\n", text, name, fallback);
			return fallback;
		}
	};

	if (pugi::xml_node node = rendererNode.child("VXPG"))
	{
		pushConstant.voxelResolution = readInt(node, "voxelResolution", defaultVoxelResolution, 8, VXPG_MAX_VOXEL_RESOLUTION);
		pushConstant.spixelSize = readInt(node, "spixelSize", 32, 4, 256);
		// Legacy <bounce> is intentionally ignored: maxDepth is the single path-length control.
		pushConstant.misMode = readInt(node, "misMode", 1, 0, 2);
		maxFrames = readInt(node, "maxFrames", maxFrames, 1, MAX_FRAME);
		if (pugi::xml_node value = node.child("rebuildPerFrame"))
			rebuildPerFrame = std::string(value.attribute("value").value()) != "false";
	}

	if (const char* debug = std::getenv("VXPG_DEBUG"))
		debugMode = std::atoi(debug);
	if (const char* v = std::getenv("VXPG_SP_JITTER"))
		pushConstant.jitterRadius = std::stof(v);
	if (const char* v = std::getenv("VXPG_SPIXEL_JITTER"))
		pushConstant.padding0 = std::stof(v);
	if (const char* v = std::getenv("VXPG_KMPP_WE"))
		pushConstant.kmppWeightE = std::stof(v);
	if (const char* v = std::getenv("VXPG_NEE_EPS"))
		pushConstant.neeTMin = std::stof(v);
	if (const char* v = std::getenv("VXPG_PDFTEST"))
		pdfTestEnabled = std::atoi(v) != 0;
	if (const char* v = std::getenv("VXPG_MIS"))
		pushConstant.misMode = std::clamp(std::atoi(v), 0, 2);
	if (const char* v = std::getenv("VXPG_SHOW_SPIXELS"))
		showSuperPixelDebug = std::atoi(v) != 0;
	if (const char* v = std::getenv("VXPG_SHOW_CLUSTERS"))
		showClusterDebug = std::atoi(v) != 0;
	if (const char* v = std::getenv("VXPG_FUZZY"))
		fuzzySpixel = std::atoi(v) != 0;
	if (const char* v = std::getenv("VXPG_KMPP"))
		useVisibilityClustering = std::atoi(v) != 0;
	if (const char* v = std::getenv("VXPG_KMPP_FORCE_FALLBACK"))
		forceKmpFallback = std::atoi(v) != 0;
	if (const char* v = std::getenv("VXPG_SECOND_DIAG"))
		secondBounceDiag = std::atoi(v) != 0;
	if (const char* v = std::getenv("VXPG_LIFECYCLE_LOG"))
		lifecycleLog = std::atoi(v) != 0;
	if (const char* v = std::getenv("VXPG_GUIDE"))
		enableGuiding = std::atoi(v) != 0;
	if (const char* v = std::getenv("VXPG_SV_JITTER"))
		pushConstant.padding1 = std::stof(v);
	if (const char* v = std::getenv("VXPG_MAX_FRAMES"))
		maxFrames = std::clamp(std::atoi(v), 1, MAX_FRAME);

}

//-------------------------------------------------------------------------------------------------
// Resolution / scene bounds
//-------------------------------------------------------------------------------------------------
void VXPGRenderer::computeResolution(){
	uint32_t resolution = std::clamp<uint32_t>(uint32_t(std::max(pushConstant.voxelResolution, 8)), 8u,
	                                           uint32_t(VXPG_MAX_VOXEL_RESOLUTION));
	resolution = vxpgNextPowerOfTwo(resolution);

	pushConstant.voxelResolution = int(resolution);
	pushConstant.maxTreeLevel = int(vxpgLog2(resolution));
	pushConstant.spixelSize = std::max(pushConstant.spixelSize, 1);
	pushConstant.clusterCount = VXPG_CLUSTER_COUNT;
	pushConstant.flags = (enableGuiding ? 1 : 0) | (debugMode << 1) | (fuzzySpixel ? 2048 : 0)
	                   | (useVisibilityClustering ? 512 : 0) | (pdfTestEnabled ? 4096 : 0)
	                   | (showSVDebug ? 16384 : 0) | (forceKmpFallback ? 32768 : 0)
	                   | (secondBounceDiag ? 65536 : 0);

	voxelCount = resolution * resolution * resolution;
	leafCount = voxelCount;
	nodeCount = 2u * leafCount - 1u;

	pushConstant.spixelSize = std::clamp(pushConstant.spixelSize, 4, 256);

	// Cap the superpixel grid: the per superpixel top level tree (64 floats) and the per
	// superpixel cluster weights grow with it, and a tiny superpixel size (e.g. 1 pixel) would
	// mean a 921.600 entry grid and ~400 MB of buffers.
	auto gridWidthFor = [&](int spixelSize) {
		return std::max(1u, (currentResolution.width + uint32_t(spixelSize) - 1u) / uint32_t(spixelSize));
	};
	auto gridHeightFor = [&](int spixelSize) {
		return std::max(1u, (currentResolution.height + uint32_t(spixelSize) - 1u) / uint32_t(spixelSize));
	};
	//ؿ̫ಢ̫Сͼӱ
	while (gridWidthFor(pushConstant.spixelSize) * gridHeightFor(pushConstant.spixelSize) > 8192u && pushConstant.spixelSize < 256){
		pushConstant.spixelSize *= 2;
		LOGW("VXPG: superpixel size raised to %d to keep the superpixel grid bounded\n", pushConstant.spixelSize);
	}

	spixelGridWidth = gridWidthFor(pushConstant.spixelSize);
	spixelGridHeight = gridHeightFor(pushConstant.spixelSize);
	spixelCount = spixelGridWidth * spixelGridHeight;
	pushConstant.spixelCount = int(spixelCount);
}

void VXPGRenderer::updateSceneBounds(){
	FzbRenderer::Scene& scene = Application::sceneResource;

	glm::vec3 minimum(FLT_MAX);
	glm::vec3 maximum(-FLT_MAX);
	for (const shaderio::Instance& instance : scene.instances){
		MeshInfo meshInfo = scene.getMeshInfo(instance.meshIndex);
		shaderio::AABB meshAABB = meshInfo.getAABB(instance.transform);
		minimum.x = std::min(minimum.x, meshAABB.minimum.x);
		minimum.y = std::min(minimum.y, meshAABB.minimum.y);
		minimum.z = std::min(minimum.z, meshAABB.minimum.z);
		maximum.x = std::max(maximum.x, meshAABB.maximum.x);
		maximum.y = std::max(maximum.y, meshAABB.maximum.y);
		maximum.z = std::max(maximum.z, meshAABB.maximum.z);
	}
	if (minimum.x > maximum.x){
		minimum = glm::vec3(-1.0f);
		maximum = glm::vec3(1.0f);
	}

	// Same construction as the reference VoxelTexInfo: a cube that covers the scene AABB.
	glm::vec3 extent = maximum - minimum;
	float extentMax = std::max(std::max(extent.x, extent.y), extent.z) * 0.5f + 0.01f;
	glm::vec3 center = (maximum + minimum) * 0.5f;

	// The voxel domain is a camera centred cube (the reference implementation's VXGI clipmap).
	// A whole scene AABB at 64^3 gives ~16 cm voxels and the guided estimate then shows the
	// voxel structure as visible squares; a clipmap keeps the voxels small where the camera is.
	// NOTE: a *smaller* clipmap would give finer voxels (and smaller blocks), but it also
	// shrinks the injected set; the value that reproduces the previous, verified behaviour is the
	// scene AABB half extent. Override it with <clipExtent value="..."/> to explore smaller domains.
	autoClipExtent = extentMax;
	sceneCenter = shaderio::float3(center);
	updateVoxelDomain();
}

// Places the cubic voxel domain around the camera and flags the guiding structure as dirty when
// the domain moved by more than half a voxel.
void VXPGRenderer::updateVoxelDomain(){
	const float extent = (clipExtentSetting > 0.0f) ? clipExtentSetting : autoClipExtent;

	sceneExtent = extent;
	sceneStartPos = shaderio::float3(sceneCenter - shaderio::float3(extent, extent, extent));
	sceneVoxelSize = shaderio::float3(2.0f * extent / float(pushConstant.voxelResolution));

	pushConstant.VGBStartPos = sceneStartPos;
	pushConstant.VGBExtent = sceneExtent;
	pushConstant.VGBVoxelSize = sceneVoxelSize;

	const float voxel = sceneVoxelSize.x;
	if (domainExtentBuild <= 0.0f || std::abs(extent - domainExtentBuild) > 0.25f * voxel){
		domainCenterBuild = glm::vec3(sceneCenter.x, sceneCenter.y, sceneCenter.z);
		domainExtentBuild = extent;
		guidingDirty = true;
		geometryCacheValid = false;
		geometryDirty = true;
	}
}

//-------------------------------------------------------------------------------------------------
// GPU resources
//-------------------------------------------------------------------------------------------------
void VXPGRenderer::createResources()
{
	nvvk::ResourceAllocator* allocator = Application::stagingUploader.getResourceAllocator();
	const VkBufferUsageFlags2 usage = VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT |
	                                  VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT;

	auto create = [&](nvvk::Buffer& buffer, VkDeviceSize size, const char* name) {
		allocator->createBuffer(buffer, size, usage);
		NVVK_DBG_NAME(buffer.buffer);
		LOGI("VXPG: %s = %.2f MB\n", name, double(size) / (1024.0 * 1024.0));
	};

	const VkDeviceSize pixelCount = VkDeviceSize(currentResolution.width) * VkDeviceSize(currentResolution.height);

	create(voxelIrradianceBuffer, VkDeviceSize(voxelCount) * sizeof(uint32_t), "voxelIrradiance");
	create(voxelVplCountBuffer, VkDeviceSize(voxelCount) * sizeof(uint32_t), "voxelVplCount");
	create(voxelBoundMinBuffer, VkDeviceSize(voxelCount) * 4 * sizeof(uint32_t), "voxelBoundMin");
	create(voxelBoundMaxBuffer, VkDeviceSize(voxelCount) * 4 * sizeof(uint32_t), "voxelBoundMax");
	create(pixelDataBuffer, pixelCount * sizeof(shaderio::VXPGPixelData), "pixelData");
	create(treeNodesBuffer, VkDeviceSize(nodeCount) * sizeof(shaderio::VXPGTreeNode), "treeNodes");
	create(clusterRootsBuffer, VkDeviceSize(VXPG_CLUSTER_COUNT) * sizeof(int32_t), "clusterRoots");
	create(topLevelTreeBuffer, VkDeviceSize(spixelCount) * VXPG_TOP_LEVEL_STRIDE * sizeof(float), "topLevelTree");
	create(spixelInfoBuffer, VkDeviceSize(spixelCount) * sizeof(shaderio::VXPGSpixelInfo), "spixelInfo");
	create(spixelClusterWeightBuffer, VkDeviceSize(spixelCount) * VXPG_CLUSTER_COUNT * sizeof(int32_t), "spixelClusterWeight");
	create(spixelClusterTotalBuffer, VkDeviceSize(spixelCount) * sizeof(int32_t), "spixelClusterTotal");
	create(spixelSvThroughputBuffer, VkDeviceSize(spixelCount) * VXPG_CLUSTER_COUNT * sizeof(float), "spixelSvThroughput");
	create(spixelMemberListBuffer, pixelCount * sizeof(uint32_t), "spixelMemberList");
	create(spixelMemberCursorBuffer, VkDeviceSize(spixelCount) * sizeof(uint32_t), "spixelMemberCursor");
	create(spixelMemberOffsetBuffer, VkDeviceSize(spixelCount + 1u) * sizeof(uint32_t), "spixelMemberOffset");
	create(svVplListBuffer, pixelCount * sizeof(uint32_t), "svVplList");
	create(svVplCursorBuffer, VkDeviceSize(VXPG_CLUSTER_COUNT) * sizeof(uint32_t), "svVplCursor");
	create(svVplOffsetBuffer, VkDeviceSize(VXPG_CLUSTER_COUNT + 1u) * sizeof(uint32_t), "svVplOffset");
	create(leafVoxelBuffer, VkDeviceSize(voxelCount) * sizeof(uint32_t), "leafVoxel");
	create(voxelLeafBuffer, VkDeviceSize(voxelCount) * sizeof(uint32_t), "voxelLeaf");
	create(clusterRangeBuffer, VkDeviceSize(VXPG_CLUSTER_COUNT) * 2 * sizeof(uint32_t), "clusterRange");
	create(repSPBuffer, VkDeviceSize(VXPG_REP_SP_COUNT) * sizeof(float) * 4, "repSP");
	create(voxelSignatureBuffer, VkDeviceSize(voxelCount) * sizeof(uint32_t) * 4, "voxelSignature");
	create(litVoxelListBuffer, VkDeviceSize(voxelCount) * sizeof(uint32_t), "litVoxelList");
	create(litVoxelCountBuffer, VkDeviceSize(1) * sizeof(uint32_t), "litVoxelCount");
	create(clusterCentroidBuffer, VkDeviceSize(VXPG_CLUSTER_COUNT) * sizeof(uint32_t) * 4, "clusterCentroid");
	create(clusterCentroidEBuffer, VkDeviceSize(VXPG_CLUSTER_COUNT) * sizeof(float), "clusterCentroidE");
	create(voxelClusterBuffer, VkDeviceSize(voxelCount) * sizeof(uint32_t), "voxelCluster");
	create(spixelAccumBuffer, VkDeviceSize(spixelCount) * sizeof(shaderio::VXPGSpixelAccum), "spixelAccum");
	create(pixelSpixelIdBuffer, pixelCount * sizeof(uint32_t), "pixelSpixelId");
	create(pixelCompactBuffer, pixelCount * sizeof(shaderio::VXPGPixelCompact), "pixelCompact");
	create(diagnosticsBuffer, VkDeviceSize(VXPG_DIAG_DEPTH_COUNT) * VXPG_DIAG_FIELDS * sizeof(uint32_t), "vxpgDiagnostics");

	// Indirect dispatch command + mean accumulator for the two stage supervoxel seeding. The
	// INDIRECT_BUFFER usage flag is required for vkCmdDispatchIndirect.
	{
		const VkBufferUsageFlags infoUsage = usage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
		allocator->createBuffer(globalInfoBuffer, VkDeviceSize(sizeof(shaderio::VXPGGlobalInfo)), infoUsage);
		NVVK_DBG_NAME(globalInfoBuffer.buffer);
	}

	// One shot initialization so that a partially built guiding structure can never be
	// dereferenced with uninitialized indices.
	VkCommandBuffer cmd = Application::app->createTempCmdBuffer();
	clearVoxelGrids(cmd);
	// The first light injection runs before the first VBuffer and reads pixelData. Filling the
	// whole record makes info.w == 0 deterministic, so frame 0 safely injects no VPL.
	vkCmdFillBuffer(cmd, pixelDataBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
	vkCmdFillBuffer(cmd, diagnosticsBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
	// One shot: the assignment is carried across frames when the guiding is not rebuilt, so the id
	// buffer must not be cleared per frame.
	vkCmdFillBuffer(cmd, pixelSpixelIdBuffer.buffer, 0, VK_WHOLE_SIZE, 0xffffffffu);
	vkCmdFillBuffer(cmd, pixelCompactBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
	vkCmdFillBuffer(cmd, treeNodesBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
	vkCmdFillBuffer(cmd, clusterRootsBuffer.buffer, 0, VK_WHOLE_SIZE, 0xffffffffu);
	vkCmdFillBuffer(cmd, topLevelTreeBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
	Application::app->submitAndWaitTempCmdBuffer(cmd);
	geometryCacheValid = false;
	geometryDirty = true;
	guidingDirty = true;
	geometryInjectionDispatches = 0;
	lightInjectionFrames = 0;
	structureRebuilds = 0;
	viewBufferFrames = 0;
	lastGeometryInjectionFrame = -1;
	lastStructureRebuildFrame = -1;
	lastGeometryRecordMs = 0.0;

#ifndef NDEBUG
	{
		nvutils::PrimitiveMesh primitive = FzbRenderer::MeshSet::createWireframe();
		FzbRenderer::MeshSet mesh = FzbRenderer::MeshSet("Wireframe", primitive);
		scene.addMeshSet(mesh);

		primitive = FzbRenderer::MeshSet::createCube(false, false);
		mesh = FzbRenderer::MeshSet("Cube", primitive);
		scene.addMeshSet(mesh);

		scene.createSceneInfoBuffer();
	}
#endif
}

void VXPGRenderer::destroyResources()
{
	struct BufferRef
	{
		nvvk::Buffer* buffer;
	};
	const BufferRef buffers[] = {
		{ &voxelIrradianceBuffer },      { &voxelVplCountBuffer },     { &voxelBoundMinBuffer },
		{ &voxelBoundMaxBuffer },        { &pixelDataBuffer },         { &treeNodesBuffer },
		{ &clusterRootsBuffer },         { &topLevelTreeBuffer },      { &spixelInfoBuffer },
		{ &spixelClusterWeightBuffer },  { &spixelClusterTotalBuffer },
		{ &leafVoxelBuffer },          { &voxelLeafBuffer },         { &clusterRangeBuffer },
		{ &repSPBuffer },              { &voxelSignatureBuffer },    { &litVoxelListBuffer },
		{ &litVoxelCountBuffer },      { &clusterCentroidBuffer },   { &voxelClusterBuffer },
		{ &spixelAccumBuffer },        { &globalInfoBuffer },        { &clusterCentroidEBuffer },
		{ &pixelSpixelIdBuffer },        { &pixelCompactBuffer },
		{ &spixelSvThroughputBuffer },  { &spixelMemberListBuffer }, { &spixelMemberCursorBuffer },
		{ &spixelMemberOffsetBuffer },  { &svVplListBuffer },        { &svVplCursorBuffer },
		{ &svVplOffsetBuffer },          { &diagnosticsBuffer },
	};
	for (const BufferRef& ref : buffers)
	{
		if (ref.buffer->buffer != VK_NULL_HANDLE)
			Application::allocator.destroyBuffer(*ref.buffer);
		*ref.buffer = {};
	}
}

void VXPGRenderer::pollGeometryTiming()
{
	if (!geometryTimingPending || geometryTimingPool == VK_NULL_HANDLE)
		return;
	uint64_t ticks[2] = { 0, 0 };
	const VkResult result = vkGetQueryPoolResults(Application::app->getDevice(), geometryTimingPool, 0, 2,
	                                              sizeof(ticks), ticks, sizeof(uint64_t),
	                                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
	geometryTimingPending = false;
	if (result != VK_SUCCESS || ticks[1] < ticks[0])
	{
		std::fprintf(stderr, "VXPG TIMING: geometry_injection=%s gpu_ms=unavailable (vkGetQueryPoolResults=%d)\n",
		             geometryTimingStartup ? "startup" : "per_frame", int(result));
		std::fflush(stderr);
		return;
	}
	const double ms = double(ticks[1] - ticks[0]) * geometryTimestampPeriodNs / 1.0e6;
	std::fprintf(stderr, "VXPG TIMING: geometry_injection=%s frame=%d gpu_ms=%.6f\n",
	             geometryTimingStartup ? "startup" : "per_frame", lastGeometryInjectionFrame, ms);
	std::fflush(stderr);
}

//-------------------------------------------------------------------------------------------------
// Renderer lifecycle
//-------------------------------------------------------------------------------------------------
void VXPGRenderer::init()
{
	ptContext.getRayTracingPropertiesAndFeature();
	asManager.init();
	sbtGenerator.init(Application::app->getDevice(), ptContext.rtProperties);

	IF_DEBUG(Feature::createGBuffer(true, true, (uint32_t)ImageType_VXPG::eImgTonemapped, Application::renderResolution),
	         Feature::createGBuffer(false, true, 1, Application::renderResolution));

	currentResolution = Application::renderResolution;
	computeResolution();
	updateSceneBounds();
	createResources();

	// Two GPU timestamps around the geometry-injection dispatch range. This is a lifecycle
	// diagnostic only; it never changes the passes or the paper timing definition.
	{
		VkPhysicalDeviceProperties props{};
		vkGetPhysicalDeviceProperties(Application::app->getPhysicalDevice(), &props);
		const uint32_t queueFamily = Application::app->getQueue(0).familyIndex;
		uint32_t familyValidBits = 0;
		uint32_t familyCount = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(Application::app->getPhysicalDevice(), &familyCount, nullptr);
		std::vector<VkQueueFamilyProperties> families(familyCount);
		vkGetPhysicalDeviceQueueFamilyProperties(Application::app->getPhysicalDevice(), &familyCount, families.data());
		if (queueFamily < familyCount) familyValidBits = families[queueFamily].timestampValidBits;
		geometryTimestampPeriodNs = double(props.limits.timestampPeriod);
		if (props.limits.timestampComputeAndGraphics != VK_FALSE && familyValidBits > 0 && geometryTimestampPeriodNs > 0.0)
		{
			VkQueryPoolCreateInfo queryInfo{ .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
			                                .queryType = VK_QUERY_TYPE_TIMESTAMP,
			                                .queryCount = 2 };
			if (vkCreateQueryPool(Application::app->getDevice(), &queryInfo, nullptr, &geometryTimingPool) != VK_SUCCESS)
			{
				geometryTimingPool = VK_NULL_HANDLE;
				LOGW("VXPG: geometry timestamp query pool creation failed; GPU geometry timing disabled\n");
			}
		}
	}

	createDescriptorSetLayout();
	createDescriptorSet();
	createPipelineLayout();
	compileAndCreateShaders();

	initFlipEval("VXPG_FLIP_EVAL");
	initMseEval("VXPG_MSE_EVAL");

	Renderer::init();
}

void VXPGRenderer::clean()
{
	cleanFlipEval();
	cleanMseEval();

	VkDevice device = Application::app->getDevice();
	if (geometryTimingPool != VK_NULL_HANDLE)
	{
		vkDestroyQueryPool(device, geometryTimingPool, nullptr);
		geometryTimingPool = VK_NULL_HANDLE;
	}
	for (VkShaderEXT* shader : { &shaderVBuffer, &shaderLightInject, &shaderGeometryInject, &shaderTreeInit,
	                             &shaderLeafMapInit, &shaderPdfTest, &shaderRepSP, &shaderLitVoxelSort, &shaderSignature, &shaderClusterSeed, &shaderClusterSeed2, &shaderClusterAssign,
	                             &shaderClusterUpdate, &shaderClusterSort, &shaderTreeInternal, &shaderTreeAccumulate, &shaderClusterRoots, &shaderSpixelCenters,
	                             &shaderSpixelAssign, &shaderSpixelUpdate, &shaderMemberCount, &shaderMemberOffsets, &shaderMemberFill, &shaderTopThroughput, &shaderTopLevel, &shaderIntegrator, &shaderIntegratorHot,
	                             &shaderDebugCluster_vert, &shaderDebugCluster_frag, &shaderSuperPixelDebug })
	{
		if (*shader != VK_NULL_HANDLE)
		{
			vkDestroyShaderEXT(device, *shader, nullptr);
			*shader = VK_NULL_HANDLE;
		}
	}

	destroyResources();
	PathTracingRenderer::clean();
}

void VXPGRenderer::resize(VkCommandBuffer cmd, const VkExtent2D& size)
{
	NVVK_CHECK(gBuffers.update(cmd, size));
	//
	if (gBuffers.m_res.gBufferDepth.image != VK_NULL_HANDLE)   // Release builds the G-buffer without depth
	{
		VkSamplerCreateInfo samplerInfo = DEFAULT_VkSamplerCreateInfo;
		samplerInfo.magFilter = VK_FILTER_NEAREST;
		samplerInfo.minFilter = VK_FILTER_NEAREST;
		samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
		Application::samplerPool.acquireSampler(gBuffers.m_res.gBufferDepth.descriptor.sampler, samplerInfo);

		const VkImageLayout layout{ VK_IMAGE_LAYOUT_GENERAL };
		VkImageMemoryBarrier2 barrier = nvvk::makeImageMemoryBarrier({ .image = gBuffers.m_res.gBufferDepth.image,
														.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
														.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
														.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS} });
		const VkDependencyInfo depInfo{ .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
									   .imageMemoryBarrierCount = 1,
									   .pImageMemoryBarriers = &barrier };

		vkCmdPipelineBarrier2(cmd, &depInfo);

		VkClearDepthStencilValue clearDepth = { 1.0f, 0 };
		VkImageSubresourceRange range = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
		vkCmdClearDepthStencilImage(cmd, gBuffers.m_res.gBufferDepth.image,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clearDepth, 1, &range);

		// Setting the layout to the final one
		barrier = nvvk::makeImageMemoryBarrier(
			{ .image = gBuffers.m_res.gBufferDepth.image, .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.newLayout = layout, .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS} });
		gBuffers.m_res.gBufferDepth.descriptor.imageLayout = layout;
		vkCmdPipelineBarrier2(cmd, &depInfo);
	}

	const bool resolutionChanged = (size.width != currentResolution.width) || (size.height != currentResolution.height);

	if (resolutionChanged)
	{
		destroyResources();
		currentResolution = size;
		computeResolution();
		updateSceneBounds();
		createResources();
		createDescriptorSet();
	}

	nvvk::WriteSetContainer write{};
	VkWriteDescriptorSet outImageWrite = staticDescPack.makeWrite(shaderio::StaticSetBindingPoints_PT::eOutImage_PT, 0, 0, 1);
	write.append(outImageWrite, gBuffers.getColorImageView((uint32_t)ImageType_VXPG::eImgRendered), VK_IMAGE_LAYOUT_GENERAL);
	vkUpdateDescriptorSets(Application::app->getDevice(), write.size(), write.data(), 0, nullptr);
}

void VXPGRenderer::preRender()
{
	pollFlipStats();
	pollMseStats();
	pollGeometryTiming();

	Scene& scene = Application::sceneResource;
	if (scene.cameraChange)
		resetFrame();
	if (scene.periodInstanceCount + scene.randomInstanceCount > 0 || scene.hasDynamicLight)
		maxFrames = 1;

	pushConstant.frameIndex = Application::frameIndex;
	pushConstant.randomFrameIndex = int(Application::randomFrameIndex);
	pushConstant.maxFrameCount = maxFrames;
	pushConstant.time = scene.time;
	pushConstant.mode = int(shaderio::VXPG_SampleMode::eGuidePlusBsdf);
	pushConstant.flags = (enableGuiding ? 1 : 0) | (debugMode << 1) | (fuzzySpixel ? 2048 : 0)
	                   | (useVisibilityClustering ? 512 : 0) | (pdfTestEnabled ? 4096 : 0)
	                   | (showSVDebug ? 16384 : 0) | (forceKmpFallback ? 32768 : 0)
	                   | (secondBounceDiag ? 65536 : 0);
	// Radius of the camera centred injection volume (2 scene half extents by default).
	updateVoxelDomain();
	pushConstant.sceneInfoAddress = (shaderio::SceneInfo*)scene.bSceneInfo.address;

	VkCommandBuffer cmd = Application::app->createTempCmdBuffer();
	asManager.updateToplevelAS(cmd);
	Application::app->submitAndWaitTempCmdBuffer(cmd);

	// Debug helper: VXPG_DUMP_FRAME=<frame> prints a summary of the guiding buffers.
	if (const char* dumpFrame = std::getenv("VXPG_DUMP_FRAME"))
		if (Application::frameIndex == std::atoi(dumpFrame))
			dumpGuidingState();

	// Unified snapshot (E0): env VXPG_SAVE_FRAME / FZB_SAVE_FRAME > xml <saveFrame> > off.
	// Always written next to the executable, never into the working directory.
	if (FzbRenderer::shouldSaveFrame(Application::frameIndex, resolvedSaveFrame))
	{
		const char* saveName = std::getenv("VXPG_SAVE_NAME");   // legacy name override, still honoured
		const std::string path = FzbRenderer::snapshotPath((saveName != nullptr && saveName[0] != 0) ? saveName : "vxpg_snapshot.png");
		FzbRenderer::saveToneMappedToFile(path, gBuffers.getColorImage((uint32_t)ImageType_VXPG::eImgTonemapped), gBuffers.getSize());
		LOGI("VXPG: wrote %s\n", path.c_str());

		// VXPG_SAVE_LINEAR (debug only): dump the untonemapped RGBA32F running average
		// (eImgRendered) as linear float text. Off unless the env var is set to a non-zero
		// value; the tonemapped snapshot, accumulation and normal rendering are unchanged.
		const char* linearEnv = std::getenv("VXPG_SAVE_LINEAR");
		const bool saveLinearVxpg = (linearEnv != nullptr) && (linearEnv[0] != '\0') &&
		                            (std::strcmp(linearEnv, "0") != 0);
		if (saveLinearVxpg)
		{
			const VkExtent2D       linearSize = gBuffers.getSize();
			const VkDevice         device = Application::app->getDevice();
			const VkPhysicalDevice physicalDevice = Application::app->getPhysicalDevice();
			VkCommandBuffer        linearCmd = Application::app->createTempCmdBuffer();
			VkImage                dstImage = VK_NULL_HANDLE;
			VkDeviceMemory         dstImageMemory = VK_NULL_HANDLE;
			const VkResult linearResult = nvvk::imageToLinear(
			    linearCmd, device, physicalDevice, gBuffers.getColorImage((uint32_t)ImageType_VXPG::eImgRendered),
			    linearSize, dstImage, dstImageMemory, VK_FORMAT_R32G32B32A32_SFLOAT);
			Application::app->submitAndWaitTempCmdBuffer(linearCmd);
			if (linearResult != VK_SUCCESS || dstImage == VK_NULL_HANDLE || dstImageMemory == VK_NULL_HANDLE)
			{
				LOGE("VXPG: VXPG_SAVE_LINEAR readback failed (VkResult %d)\n", int(linearResult));
			}
			else
			{
				VkImageSubresource  subResource{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
				VkSubresourceLayout layout{};
				vkGetImageSubresourceLayout(device, dstImage, &subResource, &layout);
				const char* data = nullptr;
				if (vkMapMemory(device, dstImageMemory, 0, VK_WHOLE_SIZE, 0, (void**)&data) != VK_SUCCESS || data == nullptr)
				{
					LOGE("VXPG: VXPG_SAVE_LINEAR vkMapMemory failed\n");
				}
				else
				{
					data += layout.offset;
					const char* linearNameEnv = std::getenv("VXPG_SAVE_LINEAR_NAME");
					const std::string linearName = (linearNameEnv != nullptr && linearNameEnv[0] != 0)
					    ? std::string(linearNameEnv) : std::string("vxpg_linear.txt");
					const std::string linearPath = FzbRenderer::snapshotPath(linearName.c_str());
					std::ofstream linearFile(linearPath, std::ios::binary);
					if (!linearFile.is_open())
					{
						LOGE("VXPG: could not open %s\n", linearPath.c_str());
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
						const std::string metaPath = linearPath + ".meta.txt";
						std::ofstream metaFile(metaPath, std::ios::binary);
						if (metaFile.is_open())
						{
							metaFile << "renderer=VXPG\n"
							         << "format=VK_FORMAT_R32G32B32A32_SFLOAT\n"
							         << "columns=x y r g b\n"
							         << "row_order=row 0 is the first row of eImgRendered (no flip)\n"
							         << "width=" << linearSize.width << "\nheight=" << linearSize.height << "\n"
							         << "data_offset=" << layout.offset << "\nrow_pitch=" << layout.rowPitch << "\n"
							         << "frameIndex=" << pushConstant.frameIndex << "\n"
							         << "maxFrameCount=" << pushConstant.maxFrameCount << "\n"
							         << "flags=" << pushConstant.flags << "\nmisMode=" << pushConstant.misMode << "\n"
							         << "spp=" << pushConstant.spp << "\nmaxDepth=" << pushConstant.maxDepth << "\n"
							         << "voxelResolution=" << pushConstant.voxelResolution
							         << "\nspixelSize=" << pushConstant.spixelSize << "\n"
							         << "shader=VXPG.slang\nconfig=rendererInfo.xml\n";
						}
						LOGI("VXPG: wrote %s (%dx%d, frameIndex=%d, maxFrameCount=%d)\n",
						     linearPath.c_str(), linearSize.width, linearSize.height, pushConstant.frameIndex,
						     pushConstant.maxFrameCount);
					}
					vkUnmapMemory(device, dstImageMemory);
				}
			}
			if (dstImageMemory != VK_NULL_HANDLE)
				vkFreeMemory(device, dstImageMemory, nullptr);
			if (dstImage != VK_NULL_HANDLE)
				vkDestroyImage(device, dstImage, nullptr);
		}
		std::fprintf(stderr, "VXPG DIAG: snapshot frame=%d saved=%s maxFrames=%d\n", Application::frameIndex, path.c_str(), maxFrames);
		std::fflush(stderr);
		FzbRenderer::requestExitAfterSnapshot();
	}
}

void VXPGRenderer::updateDataPerFrame(VkCommandBuffer cmd) {}

namespace {
// Flat voxel index -> voxel coordinate (diagnostics only).
glm::ivec3 vxpgVoxelFromFlat(uint32_t flat, uint32_t resolution)
{
	return glm::ivec3(int(flat % resolution), int((flat / resolution) % resolution), int(flat / (resolution * resolution)));
}

// Leaf-slot range covered by a node of the perfect heap-indexed tree (diagnostics only).
std::pair<uint32_t, uint32_t> vxpgNodeLeafRange(uint32_t node, uint32_t leafCount)
{
	const uint32_t leafStart = leafCount - 1u;
	if (node >= leafStart)
	{
		const uint32_t slot = node - leafStart;
		return { slot, slot };
	}
	uint32_t depth = 0;
	for (uint32_t level = node + 1u; level > 1u; level >>= 1u)
		++depth;
	const uint32_t block = leafCount >> depth;
	const uint32_t lo = (node - ((1u << depth) - 1u)) * block;
	return { lo, lo + block - 1u };
}
}  // namespace

// Debug helper: reads the guiding buffers back to the host and writes a summary to a text
// file (VXPG_DUMP_FRAME selects the frame, VXPG_DUMP_FILE the file name).
void VXPGRenderer::dumpGuidingState()
{
	struct Readback
	{
		nvvk::Buffer stage{};
	};

	std::vector<Readback> reads;
	VkCommandBuffer cmd = Application::app->createTempCmdBuffer();

	auto enqueue = [&](nvvk::Buffer& source, VkDeviceSize offset, VkDeviceSize size) {
		Readback read{};
		Application::allocator.createBuffer(read.stage, size,
			VK_BUFFER_USAGE_2_TRANSFER_DST_BIT | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT,
			VMA_MEMORY_USAGE_GPU_TO_CPU, VMA_ALLOCATION_CREATE_MAPPED_BIT);
		VkBufferCopy2 region{ .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2, .srcOffset = offset, .size = size };
		VkCopyBufferInfo2 info{ .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2, .srcBuffer = source.buffer,
			                    .dstBuffer = read.stage.buffer, .regionCount = 1, .pRegions = &region };
		vkCmdCopyBuffer2(cmd, &info);
		reads.push_back(read);
	};

	const VkDeviceSize treeBytes = VkDeviceSize(nodeCount) * sizeof(shaderio::VXPGTreeNode);
	const uint32_t probeRow = std::min<uint32_t>(360u, currentResolution.height > 0 ? currentResolution.height - 1u : 0u);
	const VkDeviceSize pixelOffset = VkDeviceSize(currentResolution.width) * VkDeviceSize(probeRow) * sizeof(shaderio::VXPGPixelData);

	enqueue(clusterRootsBuffer, 0, VkDeviceSize(VXPG_CLUSTER_COUNT) * sizeof(int32_t));
	enqueue(treeNodesBuffer, 0, treeBytes);
	enqueue(topLevelTreeBuffer, 0, VkDeviceSize(spixelCount) * VXPG_TOP_LEVEL_STRIDE * sizeof(float));
	enqueue(spixelClusterTotalBuffer, 0, VkDeviceSize(spixelCount) * sizeof(int32_t));
	enqueue(spixelClusterWeightBuffer, 0, VkDeviceSize(spixelCount) * VXPG_CLUSTER_COUNT * sizeof(int32_t));
	enqueue(voxelVplCountBuffer, 0, VkDeviceSize(voxelCount) * sizeof(uint32_t));
	enqueue(pixelDataBuffer, pixelOffset, VkDeviceSize(4) * sizeof(shaderio::VXPGPixelData));
	enqueue(spixelInfoBuffer, 0, VkDeviceSize(spixelCount) * sizeof(shaderio::VXPGSpixelInfo));
	const bool misDiag = (pushConstant.flags & 8192) != 0;
	if (misDiag)
		enqueue(pixelDataBuffer, 0,
		        VkDeviceSize(currentResolution.width) * currentResolution.height *
		            sizeof(shaderio::VXPGPixelData));
	const size_t extraBase = reads.size();
	enqueue(litVoxelCountBuffer, 0, sizeof(uint32_t));
	enqueue(litVoxelListBuffer, 0, VkDeviceSize(voxelCount) * sizeof(uint32_t));
	enqueue(leafVoxelBuffer, 0, VkDeviceSize(voxelCount) * sizeof(uint32_t));
	enqueue(voxelLeafBuffer, 0, VkDeviceSize(voxelCount) * sizeof(uint32_t));
	enqueue(voxelClusterBuffer, 0, VkDeviceSize(voxelCount) * sizeof(uint32_t));
	enqueue(clusterRangeBuffer, 0, VkDeviceSize(VXPG_CLUSTER_COUNT) * 2u * sizeof(uint32_t));
	enqueue(diagnosticsBuffer, 0, VkDeviceSize(VXPG_DIAG_DEPTH_COUNT) * VXPG_DIAG_FIELDS * sizeof(uint32_t));
	enqueue(voxelBoundMaxBuffer, 0, VkDeviceSize(voxelCount) * 4u * sizeof(uint32_t));

	Application::app->submitAndWaitTempCmdBuffer(cmd);

	auto mapped = [&](size_t index) { return static_cast<const uint8_t*>(reads[index].stage.mapping); };
	const int* clusterRootsHost = reinterpret_cast<const int*>(mapped(0));
	const shaderio::VXPGTreeNode* nodes = reinterpret_cast<const shaderio::VXPGTreeNode*>(mapped(1));
	const float* topLevel = reinterpret_cast<const float*>(mapped(2));
	const int* totals = reinterpret_cast<const int*>(mapped(3));
	const int* weights = reinterpret_cast<const int*>(mapped(4));
	const uint32_t* vpl = reinterpret_cast<const uint32_t*>(mapped(5));
	const shaderio::VXPGPixelData* pixels = reinterpret_cast<const shaderio::VXPGPixelData*>(mapped(6));
	const shaderio::VXPGSpixelInfo* spixels = reinterpret_cast<const shaderio::VXPGSpixelInfo*>(mapped(7));
	const shaderio::VXPGPixelData* diagPixels = misDiag
		? reinterpret_cast<const shaderio::VXPGPixelData*>(mapped(8)) : nullptr;
	const uint32_t* litCountHost = reinterpret_cast<const uint32_t*>(mapped(extraBase + 0));
	const uint32_t* litListHost = reinterpret_cast<const uint32_t*>(mapped(extraBase + 1));
	const uint32_t* leafVoxelHost = reinterpret_cast<const uint32_t*>(mapped(extraBase + 2));
	const uint32_t* voxelLeafHost = reinterpret_cast<const uint32_t*>(mapped(extraBase + 3));
	const uint32_t* voxelClusterHost = reinterpret_cast<const uint32_t*>(mapped(extraBase + 4));
	const uint32_t* clusterRangeHost = reinterpret_cast<const uint32_t*>(mapped(extraBase + 5));
	const uint32_t* diagCountHost = reinterpret_cast<const uint32_t*>(mapped(extraBase + 6));
	const uint32_t* voxelBoundMaxHost = reinterpret_cast<const uint32_t*>(mapped(extraBase + 7));

	uint64_t litVoxels = 0, totalVpls = 0;
	uint32_t maxVpl = 0;
	for (uint32_t i = 0; i < voxelCount; ++i)
	{
		if (vpl[i] != 0u)
		{
			++litVoxels;
			totalVpls += vpl[i];
			maxVpl = std::max(maxVpl, vpl[i]);
		}
	}

	// ---- Gate 1 structural invariants: full compaction, label agreement, exact cluster roots.
	const uint32_t rawLitCount = litCountHost[0];
	const uint32_t listedCount = std::min<uint32_t>(rawLitCount, voxelCount);
	std::vector<uint8_t> listed(voxelCount, 0);
	uint64_t listUnique = 0, listInvalid = 0, listDuplicate = 0;
	for (uint32_t i = 0; i < listedCount; ++i)
	{
		const uint32_t flat = litListHost[i];
		if (flat >= voxelCount || vpl[flat] == 0u)
		{
			++listInvalid;
			continue;
		}
		if (listed[flat] != 0u)
			++listDuplicate;
		else
		{
			listed[flat] = 1;
			++listUnique;
		}
	}
	const uint32_t perCluster = std::max(1u, voxelCount / uint32_t(VXPG_CLUSTER_COUNT));
	uint64_t mappedLit = 0, leafMapMismatch = 0, clusterLabelMismatch = 0;
	for (uint32_t flat = 0; flat < voxelCount; ++flat)
	{
		if (vpl[flat] == 0u)
			continue;
		const uint32_t slot = voxelLeafHost[flat];
		if (slot >= voxelCount || leafVoxelHost[slot] != flat)
		{
			++leafMapMismatch;
			continue;
		}
		++mappedLit;
		const uint32_t expected = slot / perCluster;
		const uint32_t label = ((pushConstant.flags & 512) != 0) ? voxelClusterHost[flat] : expected;
		if (label >= uint32_t(VXPG_CLUSTER_COUNT) || label != expected)
			++clusterLabelMismatch;
	}
	uint64_t mappedSlots = 0, slotInverseMismatch = 0, mappedZeroImportance = 0;
	for (uint32_t slot = 0; slot < voxelCount; ++slot)
	{
		const uint32_t flat = leafVoxelHost[slot];
		if (flat == 0xffffffffu)
			continue;
		++mappedSlots;
		if (flat >= voxelCount || voxelLeafHost[flat] != slot)
			++slotInverseMismatch;
		const uint32_t leaf = (voxelCount - 1u) + slot;
		if (leaf >= nodeCount || !(nodes[leaf].intensity > 0.0f))
			++mappedZeroImportance;
	}
	uint64_t boundedVoxels = 0, litBoundedVoxels = 0;
	for (uint32_t flat = 0; flat < voxelCount; ++flat)
	{
		if (voxelBoundMaxHost[flat * 4u + 3u] == 0u)
			continue;
		++boundedVoxels;
		if (vpl[flat] != 0u)
			++litBoundedVoxels;
	}
	uint64_t clusterRootMissing = 0, clusterRootCoverage = 0, clusterRootForeign = 0, clusterRootSumMismatch = 0;
	for (uint32_t c = 0; c < uint32_t(VXPG_CLUSTER_COUNT); ++c)
	{
		const int root = clusterRootsHost[c];
		const uint32_t lo = clusterRangeHost[c * 2u + 0u];
		const uint32_t hi = clusterRangeHost[c * 2u + 1u];
		if (hi < lo)
		{
			if (root != -1) ++clusterRootMissing;
			continue;
		}
		if (root < 0 || uint32_t(root) >= nodeCount || hi >= voxelCount)
		{
			++clusterRootMissing;
			continue;
		}
		const std::pair<uint32_t, uint32_t> range = vxpgNodeLeafRange(uint32_t(root), leafCount);
		if (!(range.first <= lo && hi <= range.second))
			++clusterRootCoverage;
		double leafSum = 0.0;
		for (uint32_t slot = range.first; slot <= range.second; ++slot)
		{
			const uint32_t flat = leafVoxelHost[slot];
			if (flat == 0xffffffffu || flat >= voxelCount)
				continue;
			const uint32_t leaf = (voxelCount - 1u) + slot;
			const float intensity = nodes[leaf].intensity;
			if (!(intensity > 0.0f))
				continue;
			leafSum += double(intensity);
			const uint32_t label = ((pushConstant.flags & 512) != 0) ? voxelClusterHost[flat] : slot / perCluster;
			if (label != c)
				++clusterRootForeign;
		}
		const double rootSum = double(nodes[uint32_t(root)].intensity);
		if (std::abs(leafSum - rootSum) > 1e-5 * std::max(1.0, std::abs(rootSum)))
			++clusterRootSumMismatch;
	}

	uint32_t spixelsWithTotal = 0;
	int64_t sumTotals = 0;
	for (uint32_t i = 0; i < spixelCount; ++i)
	{
		if (totals[i] > 0)
			++spixelsWithTotal;
		sumTotals += totals[i];
	}

	std::ostringstream out;
	out << "config misMode=" << pushConstant.misMode << " flags=" << pushConstant.flags
	    << " spp=" << pushConstant.spp << " maxFrames=" << maxFrames
	    << " voxelRes=" << pushConstant.voxelResolution << " spixel=" << pushConstant.spixelSize
	    << " domainExtent=" << sceneExtent << " voxelSize=" << sceneVoxelSize.x
	    << " showClusters=" << (showClusterDebug ? 1 : 0) << " showSpixels=" << (showSuperPixelDebug ? 1 : 0)
	    << " clusterShader=" << ((shaderDebugCluster_vert != VK_NULL_HANDLE && shaderDebugCluster_frag != VK_NULL_HANDLE) ? 1 : 0)
	    << " spJitter=" << pushConstant.jitterRadius << " spixelJitter=" << pushConstant.padding0
	    << " svJitter=" << pushConstant.padding1 << " clamp=" << pushConstant.fireflyClamp
	    << " neeTMin=" << pushConstant.neeTMin << " wE=" << pushConstant.kmppWeightE << "\n";
	out << "frame " << pushConstant.frameIndex << " resolution " << currentResolution.width << "x" << currentResolution.height
	    << " voxels " << pushConstant.voxelResolution << "^3 nodes " << nodeCount << " spixels " << spixelCount << "\n";
	out << "lifecycle light_frames=" << lightInjectionFrames << " vb_frames=" << viewBufferFrames
	    << " geometry_dispatches=" << geometryInjectionDispatches << " structure_rebuilds=" << structureRebuilds
	    << " last_geometry_frame=" << lastGeometryInjectionFrame << " last_structure_frame=" << lastStructureRebuildFrame
	    << " geometry_cache_valid=" << (geometryCacheValid ? 1 : 0) << " guiding_dirty=" << (guidingDirty ? 1 : 0)
	    << " geometry_record_ms=" << lastGeometryRecordMs
	    << " spixel_centers_dispatches=" << spixelCentersDispatches
	    << " spixel_assign_updates=" << spixelAssignUpdates << "\n";
	const FzbRenderer::Scene& scene = Application::sceneResource;
	out << "lights=" << scene.sceneInfo.numLights << " useSky=" << scene.sceneInfo.useSky
	    << " bg=(" << scene.sceneInfo.backgroundColor.x << " " << scene.sceneInfo.backgroundColor.y << " "
	    << scene.sceneInfo.backgroundColor.z << ")\n";
	for (int i = 0; i < scene.sceneInfo.numLights && i < 2; ++i)
	{
		const shaderio::Light& light = scene.sceneInfo.lights[i];
		out << "  light " << i << " type=" << light.type << " intensity=" << light.intensity
		    << " color=(" << light.color.x << " " << light.color.y << " " << light.color.z << ")"
		    << " dir=(" << light.direction.x << " " << light.direction.y << " " << light.direction.z << ")"
		    << " pos=(" << light.pos.x << " " << light.pos.y << " " << light.pos.z << ")\n";
	}

	// Spatial extent of the injected VPLs (world space), which tells which surfaces the
	// guiding distribution actually covers.
	glm::ivec3 litMin(INT_MAX), litMax(INT_MIN);
	for (uint32_t i = 0; i < voxelCount; ++i)
	{
		if (vpl[i] == 0u)
			continue;
		glm::ivec3 v = vxpgVoxelFromFlat(i, uint32_t(pushConstant.voxelResolution));
		litMin = glm::ivec3(std::min(litMin.x, v.x), std::min(litMin.y, v.y), std::min(litMin.z, v.z));
		litMax = glm::ivec3(std::max(litMax.x, v.x), std::max(litMax.y, v.y), std::max(litMax.z, v.z));
	}
	if (litVoxels > 0)
	{
		const glm::vec3 sceneMin = sceneStartPos;
		out << "lit voxel range=" << litMin.x << "," << litMin.y << "," << litMin.z << " .. " << litMax.x << ","
		    << litMax.y << "," << litMax.z << " world=(" << sceneMin.x + float(litMin.x) * sceneVoxelSize.x << " "
		    << sceneMin.y + float(litMin.y) * sceneVoxelSize.y << " " << sceneMin.z + float(litMin.z) * sceneVoxelSize.z
		    << ") .. (" << sceneMin.x + float(litMax.x + 1) * sceneVoxelSize.x << " "
		    << sceneMin.y + float(litMax.y + 1) * sceneVoxelSize.y << " "
		    << sceneMin.z + float(litMax.z + 1) * sceneVoxelSize.z << ")\n";
	}
	out << "litVoxels=" << litVoxels << " totalVpls=" << totalVpls << " maxVpl=" << maxVpl
	    << " spixelsWithTotal=" << spixelsWithTotal << "/" << spixelCount << " sumTotals=" << sumTotals << "\n";
	out << "VALIDATE litVoxels=" << litVoxels << " processedLit=" << rawLitCount
	    << " listUnique=" << listUnique << " listInvalid=" << listInvalid << " listDuplicate=" << listDuplicate
	    << " leafMappedLit=" << mappedLit << " mappedSlots=" << mappedSlots
	    << " leafMapMismatch=" << leafMapMismatch << " slotInverseMismatch=" << slotInverseMismatch
	    << " mappedZeroImportance=" << mappedZeroImportance << " clusterLabelMismatch=" << clusterLabelMismatch
	    << " clusterRootMissing=" << clusterRootMissing << " clusterRootCoverage=" << clusterRootCoverage
	    << " clusterRootForeignPositive=" << clusterRootForeign
	    << " clusterRootSumMismatch=" << clusterRootSumMismatch
	    << " boundedVoxels=" << boundedVoxels << " litBoundedVoxels=" << litBoundedVoxels << "\n";
	for (int depth = 0; depth < VXPG_DIAG_DEPTH_COUNT; ++depth)
	{
		const uint32_t* d = diagCountHost + depth * VXPG_DIAG_FIELDS;
		out << "DIAG_DEPTH index=" << depth << " transition=x" << (depth + 2) << "->x" << (depth + 3)
		    << " reached=" << d[VXPG_DIAG_REACHED] << " total=" << d[VXPG_DIAG_TOTAL]
		    << " bsdf_chosen=" << d[VXPG_DIAG_BSDF_CHOSEN] << " guide_chosen=" << d[VXPG_DIAG_GUIDE_CHOSEN]
		    << " guide_accept=" << d[VXPG_DIAG_GUIDE_ACCEPT] << " guide_invalid=" << d[VXPG_DIAG_GUIDE_INVALID]
		    << " guide_same_voxel=" << d[VXPG_DIAG_GUIDE_SAME_VOXEL]
		    << " guide_other_invalid=" << d[VXPG_DIAG_GUIDE_OTHER_INVALID]
		    << " guide_miss=" << d[VXPG_DIAG_GUIDE_MISS] << " guide_outside=" << d[VXPG_DIAG_GUIDE_OUTSIDE_VOXEL]
		    << " guide_bsdf_zero=" << d[VXPG_DIAG_GUIDE_BSDF_ZERO]
		    << " bsdf_hit_accept=" << d[VXPG_DIAG_BSDF_HIT_ACCEPT]
		    << " bsdf_miss=" << d[VXPG_DIAG_BSDF_MISS] << " bsdf_invalid=" << d[VXPG_DIAG_BSDF_INVALID]
		    << " delta_only=" << d[VXPG_DIAG_DELTA_ONLY] << " plain_fallback=" << d[VXPG_DIAG_PLAIN_FALLBACK]
		    << " pdf_checked=" << d[VXPG_DIAG_PDF_CHECKED] << " pdf_mismatch=" << d[VXPG_DIAG_PDF_MISMATCH]
		    << " pdf_max_err_ppm=" << d[VXPG_DIAG_PDF_MAX_ERR_PPM]
		    << " pdf_zero_denom=" << d[VXPG_DIAG_PDF_ZERO_DENOM]
		    << " bsdf_pg_positive=" << d[VXPG_DIAG_BSDF_PG_POSITIVE] << "\n";
	}
	out << "rootIntensity=" << nodes[0].intensity << " rootFlag=0x" << std::hex << nodes[0].flag << std::dec
	    << " rootLeft=" << nodes[0].leftIdx << " rootRight=" << nodes[0].rightIdx << "\n";
	for (int c = 0; c < VXPG_CLUSTER_COUNT; ++c)
	{
		const int root = clusterRootsHost[c];
		out << "cluster " << c << " root=" << root
		    << " intensity=" << ((root >= 0 && root < int(nodeCount)) ? nodes[root].intensity : -1.0f) << "\n";
	}
	out << "topLevel[1]=" << topLevel[1] << " leaves:";
	for (int c = 0; c < VXPG_CLUSTER_COUNT; ++c)
		out << " " << topLevel[VXPG_TOP_LEVEL_LEAF_OFFSET + c];
	out << "\nspixel0 weights:";
	for (int c = 0; c < VXPG_CLUSTER_COUNT; ++c)
		out << " " << weights[c];
	out << "\npixel(row 360, col 0) valid=" << pixels[0].info.w << " spixel=" << int(int32_t(pixels[0].info.x))
	    << " primaryVoxel=" << int(int32_t(pixels[0].info.y)) << " vplVoxel=" << int(int32_t(pixels[0].info.z)) << "\n";
	out << "pixel(row 360, col 1) valid=" << pixels[1].info.w << " spixel=" << int(int32_t(pixels[1].info.x))
	    << " primaryVoxel=" << int(int32_t(pixels[1].info.y)) << " vplVoxel=" << int(int32_t(pixels[1].info.z)) << "\n";
	for (int i = 0; i < 3; ++i)
	{
		out << "pdf breakdown pixel " << i << ": p_sph=" << pixels[i].vplPos.x
		    << " p_leaf=" << pixels[i].vplPos.y << " p_cluster=" << pixels[i].vplPos.z
		    << " guide.pdf=" << pixels[i].vplPos.w << "\n";
	}
	{
		const int probes[4] = { 0, spixelCount / 4, spixelCount / 2, std::max(int(spixelCount) - 1, 0) };
		for (int pi = 0; pi < 4; ++pi)
		{
			const int sp = probes[pi];
			out << "spixel " << sp << " noPixels=" << spixels[sp].noPixels
			    << " center=(" << spixels[sp].center.x << "," << spixels[sp].center.y << ")"
			    << " pos=(" << spixels[sp].pos.x << "," << spixels[sp].pos.y << "," << spixels[sp].pos.z << ")"
			    << " top=";
			for (int c = 0; c < 4; ++c)
				out << c << ":" << topLevel[sp * VXPG_TOP_LEVEL_STRIDE + VXPG_TOP_LEVEL_LEAF_OFFSET + c] << " ";
			out << "total=" << topLevel[sp * VXPG_TOP_LEVEL_STRIDE + 1] << "\n";
		}
	}
	out << "pixel(row 360, col 2) valid=" << pixels[2].info.w << " spixel=" << int(int32_t(pixels[2].info.x))
	    << " primaryVoxel=" << int(int32_t(pixels[2].info.y)) << " vplVoxel=" << int(int32_t(pixels[2].info.z)) << "\n";

	if (misDiag && diagPixels != nullptr)
	{
		const uint32_t diagPixelsCount = currentResolution.width * currentResolution.height;
		uint64_t validPixels = 0, guideSamples = 0, bsdfSamples = 0, supportBadSamples = 0;
		uint64_t invalidRatio = 0, ratioNearOne = 0, ratioWithin1e5 = 0;
		double maxRelRatio = 0.0;
		double sumWB = 0.0, sumWG = 0.0, sumSum = 0.0, sumRatio = 0.0;
		double minWB = 1e30, maxWB = -1e30, minWG = 1e30, maxWG = -1e30;
		double minSum = 1e30, maxSum = -1e30, minRatio = 1e30, maxRatio = -1e30;
		std::vector<float> wBValues, wGValues, sumValues, ratioValues;
		wBValues.reserve(diagPixelsCount / 8);
		wGValues.reserve(diagPixelsCount / 8);
		sumValues.reserve(diagPixelsCount / 8);
		ratioValues.reserve(diagPixelsCount / 8);
		for (uint32_t i = 0; i < diagPixelsCount; ++i)
		{
			const shaderio::VXPGPixelData& p = diagPixels[i];
			if (p.info.w == 0u)
				continue;
			++validPixels;
			if (p.info.y == 1u)
			{
				++bsdfSamples;
				if (p.info.z == 1u)
					++supportBadSamples;
			}
			if (p.info.x != 1u)
				continue;
			++guideSamples;
			const double wb = p.vplPos.x;
			const double wg = p.vplPos.y;
			const double sum = wb + wg;
			const double ratio = p.vplPos.z;
			sumWB += wb;
			sumWG += wg;
			sumSum += sum;
			minWB = std::min(minWB, wb);
			maxWB = std::max(maxWB, wb);
			minWG = std::min(minWG, wg);
			maxWG = std::max(maxWG, wg);
			minSum = std::min(minSum, sum);
			maxSum = std::max(maxSum, sum);
			wBValues.push_back(float(wb));
			wGValues.push_back(float(wg));
			sumValues.push_back(float(sum));
			if (ratio > 0.0)
			{
				sumRatio += ratio;
				minRatio = std::min(minRatio, ratio);
				maxRatio = std::max(maxRatio, ratio);
				maxRelRatio = std::max(maxRelRatio, std::abs(ratio - 1.0));
				if (std::abs(ratio - 1.0) <= 1e-5)
					++ratioWithin1e5;
				ratioValues.push_back(float(ratio));
				if (std::abs(ratio - 1.0) <= 0.01)
					++ratioNearOne;
			}
			else
			{
				++invalidRatio;
			}
		}
		auto quantile = [](std::vector<float>& values, double q) {
			if (values.empty())
				return 0.0;
			std::sort(values.begin(), values.end());
			const size_t index = size_t(std::clamp(q, 0.0, 1.0) * double(values.size() - 1));
			return double(values[index]);
		};
		const double p01Sum = quantile(sumValues, 0.01);
		const double p50Sum = quantile(sumValues, 0.50);
		const double p01WB = quantile(wBValues, 0.01);
		const double p50WB = quantile(wBValues, 0.50);
		const double p01WG = quantile(wGValues, 0.01);
		const double p50WG = quantile(wGValues, 0.50);
		const double p05Ratio = quantile(ratioValues, 0.05);
		const double p50Ratio = quantile(ratioValues, 0.50);
		const double p95Ratio = quantile(ratioValues, 0.95);
		out << "MISDIAG samples validPixels=" << validPixels << " guide=" << guideSamples
		    << " bsdf=" << bsdfSamples
		    << " supportBad(W>0&&leafIntensity<=0)=" << supportBadSamples << "\n";
		if (guideSamples > 0)
		{
			out << "MISDIAG wB mean=" << sumWB / double(guideSamples) << " min=" << minWB
			    << " p01=" << p01WB << " p50=" << p50WB << " max=" << maxWB << "\n";
			out << "MISDIAG wG mean=" << sumWG / double(guideSamples) << " min=" << minWG
			    << " p01=" << p01WG << " p50=" << p50WG << " max=" << maxWG << "\n";
			out << "MISDIAG wB+wG mean=" << sumSum / double(guideSamples) << " min=" << minSum
			    << " p01=" << p01Sum << " p50=" << p50Sum << " max=" << maxSum << "\n";
			const uint64_t ratioCount = guideSamples - invalidRatio;
			out << "MISDIAG guide.pdf/exact n=" << ratioCount << " invalid=" << invalidRatio;
			if (ratioCount > 0)
			    out << " mean=" << sumRatio / double(ratioCount) << " min=" << minRatio
			        << " p05=" << p05Ratio << " p50=" << p50Ratio << " p95=" << p95Ratio
			        << " max=" << maxRatio << " within1pct=" << ratioNearOne
			        << " within1e-5=" << ratioWithin1e5
			        << " max_rel_err=" << std::scientific << std::setprecision(12) << maxRelRatio << std::defaultfloat;
			out << "\n";
		}
	}

	const char* fileName = std::getenv("VXPG_DUMP_FILE");
	std::ofstream file(fileName ? fileName : "vxpg_dump.txt");
	file << out.str();
	file.close();

	for (Readback& read : reads)
		Application::allocator.destroyBuffer(read.stage);
}

//-------------------------------------------------------------------------------------------------
// Descriptors
//-------------------------------------------------------------------------------------------------
void VXPGRenderer::createDescriptorSetLayout()
{
	SCOPED_TIMER(__FUNCTION__);

	nvvk::DescriptorBindings bindings;
	bindings.addBinding({ .binding = shaderio::StaticSetBindingPoints_PT::eTextures_PT,
	                      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
	                      .descriptorCount = std::max(uint32_t(Application::sceneResource.textures.size()), 1u),
	                      .stageFlags = VK_SHADER_STAGE_ALL });
	bindings.addBinding({ .binding = shaderio::StaticSetBindingPoints_PT::eOutImage_PT,
	                      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
	                      .descriptorCount = 1,
	                      .stageFlags = VK_SHADER_STAGE_ALL });

	const uint32_t bufferBindings[] = {
		(uint32_t)shaderio::VXPGStaticBindingPoints::eVoxelIrradiance,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eVoxelVplCount,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eVoxelBoundMin,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eVoxelBoundMax,
		(uint32_t)shaderio::VXPGStaticBindingPoints::ePixelData,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eTreeNodes,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eClusterRoots,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eTopLevelTree,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eSpixelInfo,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eSpixelClusterWeight,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eSpixelClusterTotal,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eLeafVoxel,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eVoxelLeaf,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eClusterRange,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eRepSP,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eVoxelSignature,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eLitVoxelList,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eLitVoxelCount,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eClusterCentroid,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eVoxelCluster,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eSpixelAccum,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eGlobalInfo,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eClusterCentroidE,
		(uint32_t)shaderio::VXPGStaticBindingPoints::ePixelSpixelId,
		(uint32_t)shaderio::VXPGStaticBindingPoints::ePixelCompact,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eSpixelSvThroughput,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eSpixelMemberList,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eSpixelMemberCursor,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eSpixelMemberOffset,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eSvVplList,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eSvVplCursor,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eSvVplOffset,
		(uint32_t)shaderio::VXPGStaticBindingPoints::eVXPGDiagnostics,
	};
	for (uint32_t binding : bufferBindings)
	{
		bindings.addBinding({ .binding = binding,
		                      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		                      .descriptorCount = 1,
		                      .stageFlags = VK_SHADER_STAGE_ALL });
	}

	staticDescPack.init(bindings, Application::app->getDevice(), 1,
	                    VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
	                    VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT);
	NVVK_DBG_NAME(staticDescPack.getLayout());

	bindings.clear();
	bindings.addBinding({ .binding = shaderio::DynamicSetBindingPoints_PT::eTlas_PT,
	                      .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
	                      .descriptorCount = 1,
	                      .stageFlags = VK_SHADER_STAGE_ALL });
	dynamicDescPack.init(bindings, Application::app->getDevice(), 0, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT);
}

void VXPGRenderer::createDescriptorSet()
{
	nvvk::WriteSetContainer write{};

	if (!Application::sceneResource.textures.empty())
	{
		VkWriteDescriptorSet allTextures =
			staticDescPack.makeWrite(shaderio::StaticSetBindingPoints_PT::eTextures_PT, 0, 0,
			                         uint32_t(Application::sceneResource.textures.size()));
		write.append(allTextures, Application::sceneResource.textures.data());
	}

	VkWriteDescriptorSet outImageWrite = staticDescPack.makeWrite(shaderio::StaticSetBindingPoints_PT::eOutImage_PT, 0, 0, 1);
	write.append(outImageWrite, gBuffers.getColorImageView((uint32_t)ImageType_VXPG::eImgRendered), VK_IMAGE_LAYOUT_GENERAL);

	auto appendBuffer = [&](shaderio::VXPGStaticBindingPoints binding, const nvvk::Buffer& buffer) {
		VkWriteDescriptorSet writeSet = staticDescPack.makeWrite((uint32_t)binding, 0, 0, 1);
		write.append(writeSet, buffer, 0, buffer.bufferSize);
	};

	appendBuffer(shaderio::VXPGStaticBindingPoints::eVoxelIrradiance, voxelIrradianceBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eVoxelVplCount, voxelVplCountBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eVoxelBoundMin, voxelBoundMinBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eVoxelBoundMax, voxelBoundMaxBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::ePixelData, pixelDataBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eTreeNodes, treeNodesBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eClusterRoots, clusterRootsBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eTopLevelTree, topLevelTreeBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eSpixelInfo, spixelInfoBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eSpixelClusterWeight, spixelClusterWeightBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eSpixelClusterTotal, spixelClusterTotalBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eLeafVoxel, leafVoxelBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eVoxelLeaf, voxelLeafBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eClusterRange, clusterRangeBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eRepSP, repSPBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eVoxelSignature, voxelSignatureBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eLitVoxelList, litVoxelListBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eLitVoxelCount, litVoxelCountBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eClusterCentroid, clusterCentroidBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eVoxelCluster, voxelClusterBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eSpixelAccum, spixelAccumBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eGlobalInfo, globalInfoBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eClusterCentroidE, clusterCentroidEBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::ePixelSpixelId, pixelSpixelIdBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::ePixelCompact, pixelCompactBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eSpixelSvThroughput, spixelSvThroughputBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eSpixelMemberList, spixelMemberListBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eSpixelMemberCursor, spixelMemberCursorBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eSpixelMemberOffset, spixelMemberOffsetBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eSvVplList, svVplListBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eSvVplCursor, svVplCursorBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eSvVplOffset, svVplOffsetBuffer);
	appendBuffer(shaderio::VXPGStaticBindingPoints::eVXPGDiagnostics, diagnosticsBuffer);

	vkUpdateDescriptorSets(Application::app->getDevice(), write.size(), write.data(), 0, nullptr);
}

void VXPGRenderer::createPipelineLayout()
{
	const VkPushConstantRange pushConstantRange{
		.stageFlags = VK_SHADER_STAGE_ALL,
		.offset = 0,
		.size = sizeof(shaderio::VXPGPushConstant),
	};

	std::array<VkDescriptorSetLayout, 2> layouts = { { staticDescPack.getLayout(), dynamicDescPack.getLayout() } };
	const VkPipelineLayoutCreateInfo pipelineLayoutInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = layouts.size(),
		.pSetLayouts = layouts.data(),
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &pushConstantRange,
	};
	NVVK_CHECK(vkCreatePipelineLayout(Application::app->getDevice(), &pipelineLayoutInfo, nullptr, &pipelineLayout));
	NVVK_DBG_NAME(pipelineLayout);
}

void VXPGRenderer::compileAndCreateShaders()
{
	SCOPED_TIMER(__FUNCTION__);

	VkDevice device = Application::app->getDevice();
	std::filesystem::path shaderPath = std::filesystem::path(__FILE__).parent_path() / "shaders";

	const VkPushConstantRange pushConstantRange{
		.stageFlags = VK_SHADER_STAGE_ALL,
		.offset = 0,
		.size = sizeof(shaderio::VXPGPushConstant),
	};
	std::array<VkDescriptorSetLayout, 2> layouts = { { staticDescPack.getLayout(), dynamicDescPack.getLayout() } };
	VkShaderCreateInfoEXT shaderInfo{
		.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
		.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
		.pName = "main",
		.setLayoutCount = layouts.size(),
		.pSetLayouts = layouts.data(),
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &pushConstantRange,
	};

	auto createShader = [&](VkShaderEXT& shader, const VkShaderModuleCreateInfo& code, const char* entryPoint) {
		if (code.codeSize == 0 || code.pCode == nullptr)
			return;
		vkDestroyShaderEXT(device, shader, nullptr);
		shaderInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
		shaderInfo.nextStage = 0;
		shaderInfo.pName = entryPoint;
		shaderInfo.codeSize = code.codeSize;
		shaderInfo.pCode = code.pCode;
		VkResult result = vkCreateShadersEXT(device, 1U, &shaderInfo, nullptr, &shader);
		if (result != VK_SUCCESS)
			LOGE("VXPG: failed to create shader object '%s'\n", entryPoint);
		else
			NVVK_DBG_NAME(shader);
	};

	VkShaderModuleCreateInfo passesCode = FzbRenderer::compileSlangShader(shaderPath / "VXPGPasses.slang", {});
	if (passesCode.codeSize > 0)
	{
		createShader(shaderVBuffer, passesCode, "vxpgVBufferMain");
		createShader(shaderLightInject, passesCode, "vxpgLightInjectMain");
		createShader(shaderGeometryInject, passesCode, "vxpgGeometryInjectMain");
		createShader(shaderLeafMapInit, passesCode, "vxpgLeafMapInitMain");
		createShader(shaderTreeInit, passesCode, "vxpgTreeInitMain");
		createShader(shaderTreeInternal, passesCode, "vxpgTreeInternalMain");
		createShader(shaderTreeAccumulate, passesCode, "vxpgTreeAccumulateMain");
		createShader(shaderClusterRoots, passesCode, "vxpgClusterRootsMain");
		createShader(shaderPdfTest, passesCode, "vxpgPdfTestMain");
		createShader(shaderRepSP, passesCode, "vxpgRepSPMain");
		createShader(shaderLitVoxelSort, passesCode, "vxpgLitVoxelSortMain");
		createShader(shaderSuperPixelDebug, passesCode, "vxpgSuperPixelDebugMain");
		createShader(shaderSignature, passesCode, "vxpgSignatureMain");
		createShader(shaderClusterSeed, passesCode, "vxpgClusterSeedMain_1");
		createShader(shaderClusterSeed2, passesCode, "vxpgClusterSeedMain_2");
		createShader(shaderClusterAssign, passesCode, "vxpgClusterAssignMain");
		createShader(shaderClusterUpdate, passesCode, "vxpgClusterUpdateMain");
		createShader(shaderClusterSort, passesCode, "vxpgClusterSortMain");
		createShader(shaderSpixelCenters, passesCode, "vxpgSpixelCentersMain");
		createShader(shaderSpixelAssign, passesCode, "vxpgSpixelAssignMain");
		createShader(shaderSpixelUpdate, passesCode, "vxpgSpixelUpdateMain");
		createShader(shaderMemberCount, passesCode, "vxpgSpixelMemberCountMain");
		createShader(shaderMemberOffsets, passesCode, "vxpgMemberOffsetsMain");
		createShader(shaderMemberFill, passesCode, "vxpgMemberFillMain");
		createShader(shaderTopThroughput, passesCode, "vxpgTopThroughputMain");
		createShader(shaderTopLevel, passesCode, "vxpgTopLevelMain");

		{
			vkDestroyShaderEXT(device, shaderDebugCluster_vert, nullptr);
			shaderInfo.stage = VK_SHADER_STAGE_VERTEX_BIT;
			// nextStage may only be non-zero when shader linking is used (LINK_STAGE_BIT); with 0 the
			// object links implicitly through matching IO and creation succeeds.
			shaderInfo.nextStage = VK_SHADER_STAGE_FRAGMENT_BIT;
			shaderInfo.pName = "vxpgDebugClusterMain_vert";
			shaderInfo.codeSize = passesCode.codeSize;
			shaderInfo.pCode = passesCode.pCode;
			VkResult vsResult = vkCreateShadersEXT(Application::app->getDevice(), 1U, &shaderInfo, nullptr, &shaderDebugCluster_vert);
			if (vsResult != VK_SUCCESS)
				LOGE("VXPG: failed to create the cluster debug vertex shader (%d)\n", int(vsResult));
			else
				NVVK_DBG_NAME(shaderDebugCluster_vert);

			vkDestroyShaderEXT(device, shaderDebugCluster_frag, nullptr);
			shaderInfo.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
			shaderInfo.nextStage = 0;
			shaderInfo.pName = "vxpgDebugClusterMain_frag";
			shaderInfo.codeSize = passesCode.codeSize;
			shaderInfo.pCode = passesCode.pCode;
			VkResult fsResult = vkCreateShadersEXT(Application::app->getDevice(), 1U, &shaderInfo, nullptr, &shaderDebugCluster_frag);
			if (fsResult != VK_SUCCESS)
				LOGE("VXPG: failed to create the cluster debug fragment shader (%d)\n", int(fsResult));
			else
				NVVK_DBG_NAME(shaderDebugCluster_frag);
		}
	}
	else
	{
		LOGE("VXPG: VXPGPasses.slang failed to compile, see the Slang diagnostics above\n");
	}

	VkShaderModuleCreateInfo integratorCode = FzbRenderer::compileSlangShader(shaderPath / "VXPG.slang", {});
	if (integratorCode.codeSize > 0)
		createShader(shaderIntegrator, integratorCode, "computeMain_VXPG");
	else
		LOGE("VXPG: VXPG.slang failed to compile, see the Slang diagnostics above\n");

	// VXPG-I1: second compilation of the same source with the canonical hot configuration
	// (spp=1, maxDepth=5, misMode=1, flags=2561) baked in; the generic entry above stays the
	// fallback for every other push-constant value.
	{
		auto& slangMacros = Application::slangCompiler.macros();
		const auto savedMacros = slangMacros;
		slangMacros.push_back({ "VXPG_HOT_CONFIG", "1" });
		VkShaderModuleCreateInfo hotIntegratorCode = FzbRenderer::compileSlangShader(shaderPath / "VXPG.slang", {});
		slangMacros = savedMacros;
		if (hotIntegratorCode.codeSize > 0)
			createShader(shaderIntegratorHot, hotIntegratorCode, "computeMain_VXPGHot");
		else
			LOGE("VXPG: VXPG.slang hot specialization failed to compile, keeping the generic integrator\n");
	}
}

//-------------------------------------------------------------------------------------------------
// Passes
//-------------------------------------------------------------------------------------------------
void VXPGRenderer::bindCommonState(VkCommandBuffer cmd)
{
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, staticDescPack.getSetPtr(), 0, nullptr);

	nvvk::WriteSetContainer write{};
	write.append(dynamicDescPack.makeWrite(shaderio::DynamicSetBindingPoints_PT::eTlas_PT), asManager.asBuilder.tlas);
	vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 1, write.size(), write.data());

	pushConstant.screenSize = shaderio::uint2(currentResolution.width, currentResolution.height);
	pushConstant.threadGroupCount = shaderio::uint2(
		(currentResolution.width + VXPG_THREADGROUP_SIZE_X - 1) / VXPG_THREADGROUP_SIZE_X,
		(currentResolution.height + VXPG_THREADGROUP_SIZE_Y - 1) / VXPG_THREADGROUP_SIZE_Y);

	const VkPushConstantsInfo pushInfo{
		.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
		.layout = pipelineLayout,
		.stageFlags = VK_SHADER_STAGE_ALL,
		.offset = 0,
		.size = sizeof(shaderio::VXPGPushConstant),
		.pValues = &pushConstant,
	};
	vkCmdPushConstants2(cmd, &pushInfo);
}

void VXPGRenderer::dispatchCompute(VkCommandBuffer cmd, VkShaderEXT shader, uint32_t groupCountX, uint32_t groupCountY,
                                   uint32_t groupCountZ)
{
	if (shader == VK_NULL_HANDLE || groupCountX == 0 || groupCountY == 0 || groupCountZ == 0)
		return;
	VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
	vkCmdBindShadersEXT(cmd, 1, &stage, &shader);
	vkCmdDispatch(cmd, groupCountX, groupCountY, groupCountZ);
}

void VXPGRenderer::dispatchComputeIndirect(VkCommandBuffer cmd, VkShaderEXT shader, VkBuffer buffer, VkDeviceSize offset)
{
	if (shader == VK_NULL_HANDLE || buffer == VK_NULL_HANDLE)
		return;
	VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
	vkCmdBindShadersEXT(cmd, 1, &stage, &shader);
	vkCmdDispatchIndirect(cmd, buffer, offset);
}

void VXPGRenderer::clearLightInjectionBuffers(VkCommandBuffer cmd)
{
	NVVK_DBG_SCOPE(cmd);
	vkCmdFillBuffer(cmd, voxelIrradianceBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
	vkCmdFillBuffer(cmd, voxelVplCountBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
}

void VXPGRenderer::clearGeometryBuffers(VkCommandBuffer cmd)
{
	NVVK_DBG_SCOPE(cmd);
	vkCmdFillBuffer(cmd, voxelBoundMinBuffer.buffer, 0, VK_WHOLE_SIZE, 0xffffffffu);
	vkCmdFillBuffer(cmd, voxelBoundMaxBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
}

void VXPGRenderer::clearGuidingStructureBuffers(VkCommandBuffer cmd)
{
	NVVK_DBG_SCOPE(cmd);
	vkCmdFillBuffer(cmd, leafVoxelBuffer.buffer, 0, VK_WHOLE_SIZE, 0xffffffffu);
	vkCmdFillBuffer(cmd, voxelLeafBuffer.buffer, 0, VK_WHOLE_SIZE, 0xffffffffu);
	vkCmdFillBuffer(cmd, clusterRangeBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
	vkCmdFillBuffer(cmd, litVoxelCountBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
	vkCmdFillBuffer(cmd, repSPBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
	vkCmdFillBuffer(cmd, voxelClusterBuffer.buffer, 0, VK_WHOLE_SIZE, 0xffffffffu);
	vkCmdFillBuffer(cmd, spixelAccumBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
	// 1 gives cmd = {1,1,1}: a valid default dispatch for both seeding stages (the mean is
	// overwritten by the first stage, so the fill value does not matter for it).
	vkCmdFillBuffer(cmd, globalInfoBuffer.buffer, 0, VK_WHOLE_SIZE, 1u);
	vkCmdFillBuffer(cmd, clusterCentroidEBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
}

void VXPGRenderer::clearVoxelGrids(VkCommandBuffer cmd, bool preserveInjection, bool preserveGeometry)
{
	if (!preserveInjection) clearLightInjectionBuffers(cmd);
	if (!preserveGeometry) clearGeometryBuffers(cmd);
	clearGuidingStructureBuffers(cmd);
}

// The per superpixel weights are rebuilt from the current frame, so they are always cleared.
void VXPGRenderer::clearSpixelWeights(VkCommandBuffer cmd)
{
	NVVK_DBG_SCOPE(cmd);
	vkCmdFillBuffer(cmd, spixelClusterWeightBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
	vkCmdFillBuffer(cmd, spixelClusterTotalBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
	vkCmdFillBuffer(cmd, spixelMemberCursorBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
	vkCmdFillBuffer(cmd, svVplCursorBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
}

void VXPGRenderer::runVBufferPass(VkCommandBuffer cmd)
{
	NVVK_DBG_SCOPE(cmd);
	dispatchCompute(cmd, shaderVBuffer, (currentResolution.width + VXPG_THREADGROUP_SIZE_X - 1) / VXPG_THREADGROUP_SIZE_X,
	                (currentResolution.height + VXPG_THREADGROUP_SIZE_Y - 1) / VXPG_THREADGROUP_SIZE_Y, 1);
}

void VXPGRenderer::runLightInjectionPass(VkCommandBuffer cmd)
{
	NVVK_DBG_SCOPE(cmd);
	dispatchCompute(cmd, shaderLightInject, (currentResolution.width + VXPG_THREADGROUP_SIZE_X - 1) / VXPG_THREADGROUP_SIZE_X,
	                (currentResolution.height + VXPG_THREADGROUP_SIZE_Y - 1) / VXPG_THREADGROUP_SIZE_Y, 1);
}

void VXPGRenderer::runGeometryInjectionPass(VkCommandBuffer cmd)
{
	NVVK_DBG_SCOPE(cmd);
	const auto recordStart = std::chrono::steady_clock::now();
	const bool startup = geometryInjectionDispatches == 0;
	if (geometryTimingPool != VK_NULL_HANDLE)
	{
		vkCmdResetQueryPool(cmd, geometryTimingPool, 0, 2);
		vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, geometryTimingPool, 0);
		geometryTimingStartup = startup;
	}
	FzbRenderer::Scene& scene = Application::sceneResource;
	for (uint32_t instanceIndex = 0; instanceIndex < uint32_t(scene.instances.size()); ++instanceIndex)
	{
		const uint32_t meshIndex = scene.instances[instanceIndex].meshIndex;
		if (meshIndex >= scene.meshes.size())
			continue;
		const uint32_t indexCount = scene.meshes[meshIndex].triMesh.indices.count;
		const uint32_t triangleCount = indexCount / 3u;
		if (triangleCount == 0u)
			continue;

		pushConstant.instanceIndex = int(instanceIndex);
		pushConstant.triangleCount = int(triangleCount);

		const VkPushConstantsInfo pushInfo{
			.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
			.layout = pipelineLayout,
			.stageFlags = VK_SHADER_STAGE_ALL,
			.offset = 0,
			.size = sizeof(shaderio::VXPGPushConstant),
			.pValues = &pushConstant,
		};
		vkCmdPushConstants2(cmd, &pushInfo);

		dispatchCompute(cmd, shaderGeometryInject, (triangleCount + 63u) / 64u, 1, 1);
	}
	pushConstant.instanceIndex = 0;
	pushConstant.triangleCount = 0;
	if (geometryTimingPool != VK_NULL_HANDLE)
	{
		vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, geometryTimingPool, 1);
		geometryTimingPending = true;
	}
	const auto recordEnd = std::chrono::steady_clock::now();
	lastGeometryRecordMs = std::chrono::duration<double, std::milli>(recordEnd - recordStart).count();
	++geometryInjectionDispatches;
	lastGeometryInjectionFrame = Application::frameIndex;
	if (lifecycleLog)
	{
		std::fprintf(stderr, "VXPG LIFECYCLE: geometry_injection frame=%d dispatch=%llu kind=%s record_ms=%.3f\n",
		             Application::frameIndex, static_cast<unsigned long long>(geometryInjectionDispatches),
		             startup ? "startup" : "per_frame", lastGeometryRecordMs);
		std::fflush(stderr);
	}
}

void VXPGRenderer::runClusterPasses(VkCommandBuffer cmd)
{
	NVVK_DBG_SCOPE(cmd);
	// vxpgClusterAssignMain runs with numthreads(512, 1, 1) and one warp (32 threads, one lane per
	// cluster) per lit voxel, so a group handles 16 lit voxels. The lit count is GPU side, hence the
	// upper bound is dispatched and the surplus warps exit immediately.
	const VkDeviceSize assignGroups = (uint64_t(voxelCount) + 15u) / 16u;

	dispatchCompute(cmd, shaderRepSP, 1, 1, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	// Step 1: compact the lit voxels into litVoxelList (numthreads(1024, 1, 1); the group sums its
	// wave counts so only one global atomic per group is issued).
	const uint32_t sortGroups = (uint32_t(voxelCount) + 1023u) / 1024u;
	dispatchCompute(cmd, shaderLitVoxelSort, sortGroups, 1, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	// Step 2: one workgroup per lit voxel, 128 threads = 128 representative SP visibility bits.
	// The lit count is GPU side, so the upper bound is dispatched; idle groups exit after one
	// groupshared clear and a barrier.
	// B2a: persistent grid-stride signature shader covers all lit voxels. Cap the launch at
	// 1024 groups instead of one group per voxel (voxelCount=262144 at res64).
	const uint32_t signatureGroups = std::min<uint32_t>(voxelCount, 1024u);
	dispatchCompute(cmd, shaderSignature, signatureGroups, 1, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	// KMPP seeding, split in two stages:
	//   stage 1 accumulates the mean lit voxel position (group count written by the signature pass),
	//   stage 2 picks the K-Means++ seeds with a single 32 thread group (stage 1 writes cmd.x = 1).
	dispatchComputeIndirect(cmd, shaderClusterSeed, globalInfoBuffer.buffer, 0);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	dispatchComputeIndirect(cmd, shaderClusterSeed2, globalInfoBuffer.buffer, 0);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	for (int iter = 0; iter < 2; ++iter)
	{
		dispatchCompute(cmd, shaderClusterAssign, assignGroups, 1, 1);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		dispatchCompute(cmd, shaderClusterUpdate, 1, 1, 1);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}

	// cluster sorted leaf order + per cluster leaf ranges
	dispatchCompute(cmd, shaderClusterSort, 1, 1, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
}

void VXPGRenderer::runTreePasses(VkCommandBuffer cmd)
{
	NVVK_DBG_SCOPE(cmd);
	const uint32_t treeGroups = (nodeCount + VXPG_TREE_THREADGROUP_SIZE - 1) / VXPG_TREE_THREADGROUP_SIZE;
	if ((pushConstant.flags & 4096) != 0)
	{
		dispatchCompute(cmd, shaderPdfTest, 1, 1, 1);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}

	// Leaf order for this frame: the KMPP visibility clustering (which also sorts the lit voxels
	// by cluster so every cluster is a contiguous leaf range) or the identity Morton order.
	if (useVisibilityClustering) runClusterPasses(cmd);
	else dispatchCompute(cmd, shaderLeafMapInit, (voxelCount + 63u) / 64u, 1, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	dispatchCompute(cmd, shaderTreeInit, treeGroups, 1, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	const uint32_t internalGroups = (leafCount + VXPG_TREE_THREADGROUP_SIZE - 1) / VXPG_TREE_THREADGROUP_SIZE;
	dispatchCompute(cmd, shaderTreeInternal, internalGroups, 1, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	// Leaf intensities are summed into all ancestors (deterministic, no cross thread handshake).
	dispatchCompute(cmd, shaderTreeAccumulate, internalGroups, 1, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	// Deterministic cluster roots (one thread per cluster).
	dispatchCompute(cmd, shaderClusterRoots, 1, 1, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
}

void VXPGRenderer::runSpixelPasses(VkCommandBuffer cmd)
{
	NVVK_DBG_SCOPE(cmd);
	// The superpixel passes use numthreads(64, 1, 1): the y extent has to come from the *group*
	// count, otherwise only row 0 of the superpixel grid is ever touched (that left every cluster
	// with id >= spixelGridWidth uninitialised and therefore skipped by the assignment).
	const uint32_t spixelGroupsX = (spixelGridWidth + 63u) / 64u;
	const uint32_t spixelGroupsY = spixelGridHeight;

	// J1 (undo B4a): SLIC centers + 3*(assign -> update) are always rebuilt per frame.
	dispatchCompute(cmd, shaderSpixelCenters, spixelGroupsX, spixelGroupsY, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	++spixelCentersDispatches;

	// SLIC iterations (assign -> update centre -> assign ...). Two iterations already give most of
	// the boundary adherence of the paper's converged segmentation at a fraction of the cost.
	const uint32_t assignGroupsX = (currentResolution.width + VXPG_THREADGROUP_SIZE_X - 1) / VXPG_THREADGROUP_SIZE_X;
	const uint32_t assignGroupsY = (currentResolution.height + VXPG_THREADGROUP_SIZE_Y - 1) / VXPG_THREADGROUP_SIZE_Y;
	// assign -> update centre, repeated until the segmentation is close to converged (SLIC uses ~10
	// iterations; three already give most of the boundary adherence here). The loop has to END with
	// the update so that the per superpixel position / normal stored for the fuzzy weights are means,
	// not running sums.
	for (int iteration = 0; iteration < 3; ++iteration)
	{
		dispatchCompute(cmd, shaderSpixelAssign, assignGroupsX, assignGroupsY, 1);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		++spixelAssignUpdates;
		dispatchCompute(cmd, shaderSpixelUpdate, spixelGroupsX, spixelGroupsY, 1);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}
	const uint32_t pixelGroupsX = (currentResolution.width + VXPG_THREADGROUP_SIZE_X - 1) / VXPG_THREADGROUP_SIZE_X;
	const uint32_t pixelGroupsY = (currentResolution.height + VXPG_THREADGROUP_SIZE_Y - 1) / VXPG_THREADGROUP_SIZE_Y;
	dispatchCompute(cmd, shaderMemberCount, pixelGroupsX, pixelGroupsY, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	dispatchCompute(cmd, shaderMemberOffsets, 1, 1, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	dispatchCompute(cmd, shaderMemberFill, pixelGroupsX, pixelGroupsY, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	dispatchCompute(cmd, shaderTopThroughput, (spixelCount * VXPG_CLUSTER_COUNT + 63u) / 64u, 1, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	dispatchCompute(cmd, shaderTopLevel, (spixelCount + 63u) / 64u, 1, 1);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
}

// Superpixel visualisation (UI: "Show Superpixel Colors"): every pixel is painted with the colour
// of the superpixel the SLIC passes assigned it to.
void VXPGRenderer::runSuperPixelDebugPass(VkCommandBuffer cmd)
{
	NVVK_DBG_SCOPE(cmd);
	pushConstant.dispatchOffset = shaderio::uint2(0, 0);
	const VkPushConstantsInfo pushInfo{
		.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
		.layout = pipelineLayout,
		.stageFlags = VK_SHADER_STAGE_ALL,
		.offset = 0,
		.size = sizeof(shaderio::VXPGPushConstant),
		.pValues = &pushConstant,
	};
	vkCmdPushConstants2(cmd, &pushInfo);

	// vxpgSuperPixelDebugMain is declared with numthreads(1, 1, 1), so one group per pixel is
	// needed; both group dimensions stay below the 65535 limit at the usual resolutions.
	dispatchCompute(cmd, shaderSuperPixelDebug, currentResolution.width, currentResolution.height, 1);
}

// Cluster visualisation: one primary ray per pixel, the first-hit voxel is painted with its
// cluster colour (UI checkbox "Show Cluster Colors").
void VXPGRenderer::runDebugClusterPass(VkCommandBuffer cmd)
{
	NVVK_DBG_SCOPE(cmd);

	nvvk::cmdImageMemoryBarrier(cmd, { gBuffers.getColorImage(uint32_t(ImageType_VXPG::eImgRendered)), VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL });
	nvvk::cmdImageMemoryBarrier(cmd, { gBuffers.getDepthImage(), VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS} });

	VkRenderingAttachmentInfo colorAttachment = DEFAULT_VkRenderingAttachmentInfo;
	colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	colorAttachment.imageView = gBuffers.getColorImageView(uint32_t(ImageType_VXPG::eImgRendered));
	colorAttachment.clearValue = { .color = {Application::sceneResource.sceneInfo.backgroundColor.x,
											Application::sceneResource.sceneInfo.backgroundColor.y,
											Application::sceneResource.sceneInfo.backgroundColor.z, 1.0f} };

	VkRenderingAttachmentInfo depthAttachment = DEFAULT_VkRenderingAttachmentInfo;
	depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	depthAttachment.clearValue = { .depthStencil = DEFAULT_VkClearDepthStencilValue };
	depthAttachment.imageView = gBuffers.getDepthImageView();

	VkRenderingInfo renderingInfo = DEFAULT_VkRenderingInfo;
	renderingInfo.renderArea = { {0, 0}, gBuffers.getSize() };
	renderingInfo.colorAttachmentCount = 1;
	renderingInfo.pColorAttachments = &colorAttachment;
	renderingInfo.pDepthAttachment = &depthAttachment;

	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1, staticDescPack.getSetPtr(), 0, nullptr);

	vkCmdBeginRendering(cmd, &renderingInfo);

	graphicsDynamicPipeline = nvvk::GraphicsPipelineState();
	const bool svBounds = (pushConstant.flags & 16384) != 0;
	graphicsDynamicPipeline.rasterizationState.cullMode = svBounds ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT;
	graphicsDynamicPipeline.rasterizationState.polygonMode = svBounds ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
	graphicsDynamicPipeline.depthStencilState.depthTestEnable = VK_TRUE;
	graphicsDynamicPipeline.depthStencilState.depthWriteEnable = VK_TRUE;

	graphicsDynamicPipeline.cmdApplyAllStates(cmd);
	graphicsDynamicPipeline.cmdSetViewportAndScissor(cmd, gBuffers.getSize());
	graphicsDynamicPipeline.cmdBindShaders(cmd, { .vertex = shaderDebugCluster_vert, .fragment = shaderDebugCluster_frag });

	VkVertexInputBindingDescription2EXT bindingDescription{};
	VkVertexInputAttributeDescription2EXT attributeDescription = {};
	vkCmdSetVertexInputEXT(cmd, 0, nullptr, 0, nullptr);

	bool useWireframe = false;
	uint32_t meshIndex = useWireframe ? 0 : 1;
	const shaderio::Mesh& mesh = scene.meshes[meshIndex];
	const shaderio::TriangleMesh& triMesh = mesh.triMesh;

	const VkPushConstantsInfo pushInfo{
		.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
		.layout = pipelineLayout,
		.stageFlags = VK_SHADER_STAGE_ALL,
		.offset = 0,
		.size = sizeof(shaderio::VXPGPushConstant),
		.pValues = &pushConstant,
	};
	vkCmdPushConstants2(cmd, &pushInfo);

	uint32_t bufferIndex = scene.getMeshBufferIndex(meshIndex);
	const nvvk::Buffer& v = scene.bDatas[bufferIndex];
	vkCmdBindIndexBuffer(cmd, v.buffer, triMesh.indices.offset, VkIndexType(mesh.indexType));

	uint32_t instanceCount = (pushConstant.flags & 16384) ? uint32_t(VXPG_CLUSTER_COUNT)
		: pushConstant.voxelResolution * pushConstant.voxelResolution * pushConstant.voxelResolution;
	vkCmdDrawIndexed(cmd, triMesh.indices.count, instanceCount, 0, 0, 0);

	vkCmdEndRendering(cmd);

	nvvk::cmdImageMemoryBarrier(cmd, { gBuffers.getColorImage(uint32_t(ImageType_VXPG::eImgRendered)), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL });
	nvvk::cmdImageMemoryBarrier(cmd, { gBuffers.getDepthImage(), VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS} });
}

void VXPGRenderer::runIntegratorPass(VkCommandBuffer cmd)
{
	NVVK_DBG_SCOPE(cmd);
	const VkPushConstantsInfo pushInfo{
		.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
		.layout = pipelineLayout,
		.stageFlags = VK_SHADER_STAGE_ALL,
		.offset = 0,
		.size = sizeof(shaderio::VXPGPushConstant),
		.pValues = &pushConstant,
	};

	// The integrator is the most expensive dispatch (three rays per pixel plus the guiding
	// traversal), and a single dispatch over the whole image can exceed the Windows GPU
	// watchdog (TDR), especially in Debug builds where the shaders are unoptimised. The image
	// is therefore traced in horizontal bands; the pixels are disjoint, so no barrier is needed.
	const uint32_t groupCountX = (currentResolution.width + VXPG_THREADGROUP_SIZE_X - 1) / VXPG_THREADGROUP_SIZE_X;
	const uint32_t groupCountY = (currentResolution.height + VXPG_THREADGROUP_SIZE_Y - 1) / VXPG_THREADGROUP_SIZE_Y;
	const uint32_t bandCount = std::clamp<uint32_t>(uint32_t(std::max(pushConstant.maxDepth - 1, 1)) * 2u, 2u, 16u);
	const uint32_t bandGroupHeight = (groupCountY + bandCount - 1u) / bandCount;
	const bool useHotIntegrator = pushConstant.spp == 1 && pushConstant.maxDepth == 5
		&& pushConstant.misMode == 1 && pushConstant.flags == 2561
		&& shaderIntegratorHot != VK_NULL_HANDLE;
	const VkShaderEXT integratorShader = useHotIntegrator ? shaderIntegratorHot : shaderIntegrator;

	for (uint32_t band = 0; band < bandCount; ++band)
	{
		const uint32_t groupY = band * bandGroupHeight;
		if (groupY >= groupCountY)
			break;
		const uint32_t dispatchGroupHeight = std::min(bandGroupHeight, groupCountY - groupY);
		pushConstant.dispatchOffset = shaderio::uint2(0u, groupY * VXPG_THREADGROUP_SIZE_Y);
		vkCmdPushConstants2(cmd, &pushInfo);
		dispatchCompute(cmd, integratorShader, groupCountX, dispatchGroupHeight, 1);
	}
}

void VXPGRenderer::render(VkCommandBuffer* cmdPtr)
{
	VkCommandBuffer cmd = cmdPtr[0];
	NVVK_DBG_SCOPE(cmd);

	updateDataPerFrame(cmd);
	// Same as VRPG: a rolling two frame average (maxFrames == 2) keeps rendering, only the
	// progressive mode stops once the target frame count is reached.
	if (maxFrames > 2 && pushConstant.frameIndex >= maxFrames) return;

	if (shaderIntegrator == VK_NULL_HANDLE) return;

	bindCommonState(cmd);

	uint32_t stageMask = vxpgStageMask();
	// E1 host-only experiment: frame 0 runs the full light/geometry/VBuffer injection; later frames
	// skip those injection passes (bits 1/2/4), preserve their voxel VPL/bounds buffers, and run
	// only SV (tree/cluster, bit 8) + SP (spixel, bit 16) rebuild + integrator (bit 32). Default off.
	static const bool e1CacheInjection = [] { const char* e = std::getenv("VXPG_E1_CACHE_INJECTION"); return e && std::atoi(e) != 0; }();
	const bool e1SkipInjection = e1CacheInjection && Application::frameIndex >= 2;
	if (e1SkipInjection) stageMask &= ~(1u | 2u | 4u);
	static bool e1CacheInjectionPrinted = false;
	if (e1CacheInjection && !e1CacheInjectionPrinted) {
		std::fprintf(stderr, "VXPG E1: warmup frames 0..1 full injection (light injection uses previous-frame samples; frame0 alone yields empty VPLs with maxFrames=1); frames>=2 skip VBuffer/light/geometry injection, preserve VPL+bounds, run SV tree/cluster (bit8) + SP spixel (bit16) + integrator (bit32)\r\n");
		std::fflush(stderr);
		e1CacheInjectionPrinted = true;
	}
	const Scene& scene = Application::sceneResource;
	const bool dynamicGeometry = (scene.periodInstanceCount + scene.randomInstanceCount) > 0u;
	// Three independent epochs:
	//   light/VBuffer: every frame by default (previous-frame BSDF samples, Eq. 8); the explicit
	//   rebuildPerFrame=false freeze skips them with the tree after the warm-up;
	//   geometry: static scenes once per domain/geometry epoch, dynamic scenes every frame;
	//   tree/KMPP/spixel: every frame by default (their weights depend on the new VPLs), or
	//   only on an explicit dirty/full-rebuild when rebuildPerFrame is disabled.
	const bool structureRebuild = rebuildPerFrame || guidingDirty || Application::frameIndex == 0 || e1CacheInjection;
	const bool refreshGeometry = !geometryCacheValid || geometryDirty || dynamicGeometry;

	if (!e1SkipInjection)
	{
		if (structureRebuild) clearLightInjectionBuffers(cmd);
		if (refreshGeometry) clearGeometryBuffers(cmd);
	}
	if (structureRebuild)
	{
		clearGuidingStructureBuffers(cmd);
		clearSpixelWeights(cmd);
	}
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	// Light injection runs FIRST so it consumes the previous frame's BSDF samples. The guide is
	// then independent from this frame's MIS estimator samples. VBuffer carries the injected VPL
	// fields into the current primary record.
	if (!e1SkipInjection && structureRebuild && (stageMask & 2u))
	{
		runLightInjectionPass(cmd);
		++lightInjectionFrames;
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}
	if (!e1SkipInjection && structureRebuild && (stageMask & 1u))
	{
		runVBufferPass(cmd);
		++viewBufferFrames;
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}
	if (!e1SkipInjection && (stageMask & 4u) && refreshGeometry)
	{
		runGeometryInjectionPass(cmd);
		geometryCacheValid = true;
		geometryDirty = false;
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}
	if (structureRebuild && (stageMask & 8u)) runTreePasses(cmd);
	if (structureRebuild && (stageMask & 16u)) runSpixelPasses(cmd);
	if (structureRebuild && (stageMask & 24u) == 24u)
	{
		++structureRebuilds;
		lastStructureRebuildFrame = Application::frameIndex;
		// Frame 0 has no previous-frame BSDF samples, so its light injection and cluster
		// structure are legitimately empty. Keep the dirty bit for one warm-up rebuild at
		// frame 1; only then can a static structure be frozen without freezing an empty guide.
		if (Application::frameIndex > 0)
			guidingDirty = false;
	}
	if (lifecycleLog)
	{
		std::fprintf(stderr,
		             "VXPG LIFECYCLE: frame=%d dynamic_geometry=%d structure_rebuild=%d geometry_refresh=%d "
		             "light_frames=%llu vb_frames=%llu geometry_dispatches=%llu structure_rebuilds=%llu dirty=%d cached=%d spixel_centers_dispatches=%llu spixel_assign_updates=%llu\n",
		             Application::frameIndex, dynamicGeometry ? 1 : 0, structureRebuild ? 1 : 0, refreshGeometry ? 1 : 0,
		             static_cast<unsigned long long>(lightInjectionFrames), static_cast<unsigned long long>(viewBufferFrames),
		             static_cast<unsigned long long>(geometryInjectionDispatches), static_cast<unsigned long long>(structureRebuilds),
		             guidingDirty ? 1 : 0, geometryCacheValid ? 1 : 0,
		             static_cast<unsigned long long>(spixelCentersDispatches), static_cast<unsigned long long>(spixelAssignUpdates));
		std::fflush(stderr);
	}

	// Per-frame diagnostic counters seen by the next frame's dump.
	vkCmdFillBuffer(cmd, diagnosticsBuffer.buffer, 0, VK_WHOLE_SIZE, 0u);
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	if (stageMask & 32u)
	{
		#ifndef NDEBUG
		if (showSuperPixelDebug)
			runSuperPixelDebugPass(cmd);
		else if (showClusterDebug)
			runDebugClusterPass(cmd);
		else if (showSVDebug)
			runDebugClusterPass(cmd);
		else
		#endif
			runIntegratorPass(cmd);
	}
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

	Application::tonemapper.runCompute(cmd, gBuffers.getSize(), Application::tonemapperData,
	                                  gBuffers.getDescriptorImageInfo((uint32_t)ImageType_VXPG::eImgRendered),
	                                  gBuffers.getDescriptorImageInfo((uint32_t)ImageType_VXPG::eImgTonemapped));
	nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
	                      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
	                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	nvvk::cmdMemoryBarrier(cmd,
	                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
	                          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
	                      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT);
	evaluateFlipCurrentFrame(cmd, gBuffers.getColorImage((uint32_t)ImageType_VXPG::eImgTonemapped), gBuffers.getDescriptorImageInfo((uint32_t)ImageType_VXPG::eImgTonemapped));
	evaluateMseCurrentFrame(cmd, gBuffers.getColorImage((uint32_t)ImageType_VXPG::eImgTonemapped));

}

//-------------------------------------------------------------------------------------------------
// UI
//-------------------------------------------------------------------------------------------------
void VXPGRenderer::uiRender()
{
	bool uiModified = Application::UIModified;

	Application::viewportImage = gBuffers.getDescriptorSet((uint32_t)ImageType_VXPG::eImgTonemapped);

	if (ImGui::Begin("VXPGSettings"))
	{
		ImGui::SeparatorText("VXPG");
		ImGui::TextDisabled("Frame: %d / %d", pushConstant.frameIndex, maxFrames);
		ImGui::TextDisabled("Voxel grid: %d^3 = %d voxels, %d tree nodes", pushConstant.voxelResolution, voxelCount, nodeCount);
		ImGui::TextDisabled("Superpixels: %d x %d = %d, %d clusters", spixelGridWidth, spixelGridHeight, spixelCount,
		                    VXPG_CLUSTER_COUNT);

		uiModified |= ImGui::DragInt("Max Frames", &maxFrames, 1.0f, 1, 100000);
		uiModified |= ImGui::Checkbox("Rebuild Guiding", &rebuildPerFrame);
		uiModified |= ImGui::Checkbox("Enable Guiding", &enableGuiding);

		ImGui::SeparatorText("Sampling");
		uiModified |= ImGui::SliderInt("Bounces (path length)", &pushConstant.maxDepth, 1, 16);
		uiModified |= ImGui::SliderInt("SPP", &pushConstant.spp, 1, 16);
		// Path length is the single source of truth. The first indirect vertex is traced by both
		// techniques; x2->x3 uses the second-bounce guide/BSDF one-sample MIS; deeper vertices
		// use plain BSDF + NEE.
		ImGui::TextDisabled("maxDepth=%d: 2 = first bounce only, 3 adds guided second bounce", pushConstant.maxDepth);
		int misMode = std::clamp(pushConstant.misMode, 0, 2);
		if (ImGui::Combo("MIS Mode", &misMode, "One-sample 50/50\0Balance\0Power\0"))
		{
			pushConstant.misMode = misMode;
			uiModified = true;
		}

		// Jitter ranges (0 disables the corresponding jitter). Useful to see what each one does:
		//   SP     : shading point offset while sampling the guide, in voxel sizes
		//   Spixel : superpixel lookup offset, in pixels
		//   SV     : injected VPL position offset before quantisation, in voxel sizes
		float spJitter = pushConstant.jitterRadius;
		if (ImGui::SliderFloat("SP Jitter (voxels)", &spJitter, 0.0f, 2.0f, "%.2f"))
		{
			pushConstant.jitterRadius = spJitter;
			uiModified = true;
		}
		float spixelJitter = pushConstant.padding0;
		if (ImGui::SliderFloat("Spixel Jitter (pixels)", &spixelJitter, 0.0f, 32.0f, "%.0f"))
		{
			pushConstant.padding0 = spixelJitter;
			uiModified = true;
		}
		float svJitter = pushConstant.padding1;
		if (ImGui::SliderFloat("SV Injection Jitter (voxels)", &svJitter, 0.0f, 2.0f, "%.2f"))
		{
			pushConstant.padding1 = svJitter;
			uiModified = true;
		}
		if (ImGui::Checkbox("Visibility Clustering (KMPP)", &useVisibilityClustering))
			uiModified = true;
		if (ImGui::Checkbox("Show Cluster Colors", &showClusterDebug))
			uiModified = true;
		if (ImGui::Checkbox("Show SV Bounds", &showSVDebug))
		{
			if (showSVDebug) { showClusterDebug = false; showSuperPixelDebug = false; }
			uiModified = true;
		}
		if (ImGui::Checkbox("Show Superpixel Colors", &showSuperPixelDebug))
			uiModified = true;
		float fireflyClamp = pushConstant.fireflyClamp;
		if (ImGui::SliderFloat("Indirect Clamp (0 = off)", &fireflyClamp, 0.0f, 500.0f, "%.0f"))
		{
			pushConstant.fireflyClamp = fireflyClamp;
			uiModified = true;
		}

		ImGui::SeparatorText("Voxel grid");
		int voxelResolution = pushConstant.voxelResolution;
		ImGui::DragInt("Voxel Resolution", &voxelResolution, 1.0f, 8, VXPG_MAX_VOXEL_RESOLUTION);
		int spixelSize = pushConstant.spixelSize;
		ImGui::DragInt("Superpixel Size", &spixelSize, 1.0f, 8, 128);
		if (ImGui::Button("Rebuild Voxel Grid"))
		{
			vkDeviceWaitIdle(Application::app->getDevice());
			destroyResources();
			pushConstant.voxelResolution = voxelResolution;
			pushConstant.spixelSize = spixelSize;
			computeResolution();
			updateSceneBounds();
			createResources();
			createDescriptorSet();
			resetFrame();
		}
	}
	ImGui::End();

	if (uiModified)
		resetFrame();
}
