#include "./VRPG.h"
#include <common/Application/Application.h>
#include <nvgui/sky.hpp>
#include <common/Shader/Shader.h>
#include <nvvk/compute_pipeline.hpp>
#include <nvvk/default_structs.hpp>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <filesystem>
#include <nvutils/file_operations.hpp>
#include <common/utils.hpp>
#include "./LightInjection/LightInjectionShaderio.h"
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <cmath>
#include <algorithm>

using namespace FzbRenderer;

VRPGSetting VRPGRenderer::setting;
VRPGSource VRPGRenderer::source;

namespace {
// Outgoing-bin dithering helper (see updateDataPerFrame).
// Uniform random rotation from three uniform values in [0,1) (Shoemake quaternion).
glm::mat3 vrpgRotationFromUniforms(float u1, float u2, float u3)
{
	const float twoPi = glm::two_pi<float>();
	const float a = std::sqrt(std::max(0.0f, 1.0f - u1));
	const float b = std::sqrt(std::max(0.0f, u1));
	const glm::quat q(b * std::sin(twoPi * u2), b * std::cos(twoPi * u2),
	                  a * std::sin(twoPi * u3), a * std::cos(twoPi * u3));
	return glm::mat3_cast(glm::normalize(q));
}
}


VRPGRenderer::VRPGRenderer(pugi::xml_node& rendererNode) {

	// E1: VRPG 不经过 PathTracingRenderer 的带参构造，必须在这里单独读 maxFrames，否则 FZB_MAX_FRAMES
	// 只对 PT/VXPG 生效，VRPG 会继续做帧间累积（逐帧独立前提被破坏）。
	if (pugi::xml_node maxFramesNode = rendererNode.child("maxFrames"))
		maxFrames = std::clamp(maxFramesNode.attribute("value").as_int(maxFrames), 1, MAX_FRAME);
	if (const char* maxFramesEnv = std::getenv("FZB_MAX_FRAMES"); maxFramesEnv != nullptr && maxFramesEnv[0] != 0)
		maxFrames = std::clamp(std::atoi(maxFramesEnv), 1, MAX_FRAME);
	// E7-diag: allow disabling the per-frame outgoing-bin rotation and the light-injection random
	// rotation from the environment (default stays the UI checkbox value = true).
	if (const char* rotateEnv = std::getenv("FZB_ROTATE_OUTGOING"); rotateEnv != nullptr && rotateEnv[0] != 0)
		setting.rotateOutgoing = std::atoi(rotateEnv) != 0;
	ptContext.setContextInfo();

	if (pugi::xml_node maxDepthNode = rendererNode.child("maxDepth"))
		setting.maxBounces = std::stoi(maxDepthNode.attribute("value").value());
	if (pugi::xml_node sppNode = rendererNode.child("spp"))
		setting.spp = std::stoi(sppNode.attribute("value").value());

	// Unified snapshot (E0, experiments-spec 2.2): env > xml <saveFrame> > off.
	// VRPG_SAVE_FRAME keeps working, FZB_SAVE_FRAME is the generic override.
	if (pugi::xml_node saveFrameNode = rendererNode.child("saveFrame"))
		xmlSaveFrame = saveFrameNode.attribute("value").as_int(-1);
	resolvedSaveFrame = FzbRenderer::resolveSaveFrame(xmlSaveFrame, "VRPG_SAVE_FRAME");
	if (const char* legacyFrame2 = std::getenv("VRPG_SAVE_FRAME2"))
		resolvedSaveFrame2 = (legacyFrame2[0] != '\0') ? std::atoi(legacyFrame2) : -1;

	// E0 GPU stage timing switch, default off: <gpuTiming value="1"/> or VRPG_STAGE_TIMING=1.
	int xmlGpuTiming = 0;
	if (pugi::xml_node gpuTimingNode = rendererNode.child("gpuTiming"))
		xmlGpuTiming = gpuTimingNode.attribute("value").as_int(0);
	const char* envGpuTiming = std::getenv("VRPG_STAGE_TIMING");
	stageTimingEnabled = (envGpuTiming != nullptr && envGpuTiming[0] != '\0' && std::atoi(envGpuTiming) != 0) || xmlGpuTiming != 0;

	// module settings live in the <VRPG> block, keep direct children working as well
	pugi::xml_node vrpgNode = rendererNode.child("VRPG");
	if (!vrpgNode) vrpgNode = rendererNode;

	if (pugi::xml_node geoInjecNode = vrpgNode.child("GeometryInjection"))
		geometryInjection = std::make_shared<GeometryInjection_VRPG>(geoInjecNode);
	if (pugi::xml_node geoClusteringNode = vrpgNode.child("GeometryClustering"))
		geometryClustering = std::make_shared<GeometryClustering_VRPG>(geoClusteringNode);
	if (pugi::xml_node lightInjectNode = vrpgNode.child("LightInjection"))
		lightInjection = std::make_shared<LightInjection_VRPG>(lightInjectNode);
	if (pugi::xml_node lightClusteringNode = vrpgNode.child("LightClustering"))
		lightClustering = std::make_shared<LightClustering_VRPG>(lightClusteringNode);
	if (pugi::xml_node pathGuidingNode = vrpgNode.child("PathGuiding"))
		pathGuiding = std::make_shared<PathGuiding_VRPG>(pathGuidingNode);
	else
		pathGuiding = std::make_shared<PathGuiding_VRPG>(vrpgNode);
	if (pugi::xml_node risNode = vrpgNode.child("RIS"))
		ris = std::make_shared<RIS_VRPG>(risNode);
	else
		ris = std::make_shared<RIS_VRPG>(vrpgNode);
	// the modules are required, fail early instead of dereferencing null later
	if (!geometryInjection || !geometryClustering || !lightInjection || !lightClustering) {
		std::fprintf(stderr, "VRPG: GeometryInjection / GeometryClustering / LightInjection / LightClustering blocks are required in rendererInfo.xml\n");
	}
}

void VRPGRenderer::init() {
	setting.staticScene = Application::sceneResource.isStaticScene;

	ptContext.getRayTracingPropertiesAndFeature();
	asManager.init();
	sbtGenerator.init(Application::app->getDevice(), ptContext.rtProperties);
	source.asManager = &asManager;

	// the guided path tracing pass writes into the renderer's own gBuffer
	Renderer::createGBuffer(false, true, 1, Application::renderResolution);
	geometryInjection->init();
	geometryClustering->init();
	lightInjection->init();
	lightClustering->init();
	ris->init();

	PathGuidingCreateInfo_VRPG pathGuidingInfo{};
	pathGuidingInfo.gBuffers = &gBuffers;
	pathGuidingInfo.asManager = &asManager;
	pathGuiding->init(pathGuidingInfo);

	initStageTiming();

	// E1: optional per-frame FLIP evaluation (default off; VRPG_FLIP_EVAL / FZB_FLIP_EVAL).
	initFlipEval("VRPG_FLIP_EVAL");
	initMseEval("VRPG_MSE_EVAL");

	Renderer::init();
}
void VRPGRenderer::clean() {
	cleanFlipEval();
	cleanMseEval();

	geometryInjection->clean();
	geometryClustering->clean();
	lightInjection->clean();
	lightClustering->clean();
	ris->clean();
	if (pathGuiding) pathGuiding->clean();

	// shared state owned by the renderer
	for (nvvk::Buffer& buffer : source.VGBs) Application::allocator.destroyBuffer(buffer);
	source.VGBs.clear();
	for (nvvk::Buffer& buffer : source.clusterDataBuffer_Octree) Application::allocator.destroyBuffer(buffer);
	source.clusterDataBuffer_Octree.clear();
	for (nvvk::Buffer& buffer : source.clusterInfoBuffer_Octree) Application::allocator.destroyBuffer(buffer);
	source.clusterInfoBuffer_Octree.clear();
	for (nvvk::Buffer& buffer : source.lightNodeDataBuffer_Octree) Application::allocator.destroyBuffer(buffer);
	source.lightNodeDataBuffer_Octree.clear();
	Application::allocator.destroyBuffer(source.clusterInfoBuffer_SVO);
	Application::allocator.destroyBuffer(source.nearbyClusterInfoBuffer);
	Application::allocator.destroyBuffer(source.clusterLabelGridBuffer);
	Application::allocator.destroyBuffer(source.sortedCandidateRangeBuffer);
	Application::allocator.destroyBuffer(source.globalInfoBuffer);
	Application::allocator.destroyBuffer(source.clusterPairInfoBuffer);
	Application::allocator.destroyBuffer(source.candidatePoolInfoBuffer);
	Application::allocator.destroyBuffer(source.candidatePoolNodeInfoBuffer);
	Application::allocator.destroyBuffer(source.clusterPairHitInfoBuffer);
	Application::allocator.destroyBuffer(source.candidateSubTreeInfoBuffer);
	Application::allocator.destroyBuffer(source.candidateLeafNodeDataBuffer);
	Application::allocator.destroyBuffer(source.candidateSampleDataBuffer);
	Application::allocator.destroyBuffer(source.candidateSamplePrefixWSumBuffer);

	// the base RT pipeline is not built in this renderer, clean up only what init() created
	Renderer::clean();
	asManager.clean();
	sbtGenerator.deinit();
};
void VRPGRenderer::uiRender() {
	bool& UIModified = Application::UIModified;

	namespace PE = nvgui::PropertyEditor;
	Application::viewportImage = gBuffers.getDescriptorSet(eImgTonemapped);

	if (ImGui::Begin("VRPGSettings"))
	{
		ImGui::SeparatorText("VRPG");
		PE::begin();
		UIModified |= PE::DragInt("Max Frames", &maxFrames);
		//maxFrames = maxFrames_temp + 1;
		PE::end();
		ImGui::TextDisabled("Frame: %d", setting.frameIndex);

		// Compile-time VRPG components.
		//ImGui::TextDisabled("Spatial Reuse: %d  Temporal Reuse: %d", VRPG_SPATIAL_REUSE, VRPG_TEMPORAL_REUSE);
		//ImGui::TextDisabled("Jitter: %d  Nearby: %d",
		//	VRPG_JITTER_SAMPLING, VRPG_NEARBY_NODE_COUNT);
		UIModified |= ImGui::SliderFloat("Jitter Radius", &setting.jitterRadiusScale, 0.0f, 10.0f, "%.2f");
		//ImGui::TextDisabled("Path Sampling Mode: %d", VRPG_PATH_SAMPLE_MODE);
		UIModified |= ImGui::Checkbox("Rotate Outgoing", &setting.rotateOutgoing);
	if (setting.rotateOutgoing)
		UIModified |= ImGui::Checkbox("Temporal Bin Rotation", &setting.temporalBinRotation);
		UIModified |= ImGui::Checkbox("Rebuild Per Frame", &setting.rebuildPerFrame);
		//ImGui::TextDisabled("M=%d  K=%d  S=%d  (compile-time)",
		//	Candidate_Samples_Count, OUTGOING_COUNT_VRPG, HITTEST_COUNT_VRPG);
		// ImGui::TextDisabled("Light VGB: %d^3", int(lightRasterVoxelization->setting.pushConstant.voxelSize_Count.w));

		ImGui::SeparatorText("Bounces"); {
			PE::begin();
			UIModified |= PE::SliderInt("Bounces Depth", &setting.maxBounces, 1, std::min(MAX_DEPTH, ptContext.rtProperties.maxRayRecursionDepth), "%d", ImGuiSliderFlags_AlwaysClamp,
				"Maximum Bounces depth");
			PE::end();
		}
		ImGui::SeparatorText("SPP"); {
			PE::begin();
			UIModified |= PE::SliderInt("SPP", &setting.spp, 1, 64, "%d", ImGuiSliderFlags_AlwaysClamp,
				"Sample Per Pixel");
			PE::end();
		}
		ImGui::SeparatorText("Light Injection"); {
			PE::begin();
			PE::SliderInt("Light Injection SPV", &setting.spv_lightInjection, 1, LIGHTINJECT_SAMPLE_COUNT_STATIC_SCENE, "%d",
				ImGuiSliderFlags_AlwaysClamp, "Sample Count Per Voxel");
			bool liSpvCommit = ImGui::IsItemDeactivatedAfterEdit();
			PE::SliderInt("Light Injection Bounces", &setting.bounces_lightInjection, 1, 10, "%d", ImGuiSliderFlags_AlwaysClamp,
				"Light Injection Bounces");
			bool liBounceCommit = ImGui::IsItemDeactivatedAfterEdit();
			PE::end();
			if (liSpvCommit || liBounceCommit) {
				UIModified = true;
				setting.lightChange = true;
			}
		}
		geometryInjection->uiRender();
		geometryClustering->uiRender();
		lightInjection->uiRender();
		lightClustering->uiRender();
		ris->uiRender();
		if (pathGuiding) pathGuiding->uiRender();
	}
	ImGui::End();

	if (UIModified) resetFrame();
};
void VRPGRenderer::resize(VkCommandBuffer cmd, const VkExtent2D& size) {
	geometryInjection->resize(cmd, size);
	geometryClustering->resize(cmd, size);
	lightInjection->resize(cmd, size);
	lightClustering->resize(cmd, size);
	ris->resize(cmd, size);
}


void VRPGRenderer::preRender() {
	// Read back the previous frame's in-engine FLIP result (no-op when FLIP eval is off).
	pollFlipStats();
	pollMseStats();

	// Read back the GPU stage batch once every recorded frame has been submitted.
	if (stageTimingActive && Application::frameIndex == stageTimingCollectFrame)
	{
		vkDeviceWaitIdle(Application::app->getDevice());
		collectStageTiming();
	}

	Scene& scene = Application::sceneResource;
	const bool dynamicScene = scene.periodInstanceCount + scene.randomInstanceCount > 0 || scene.hasDynamicLight;
	if (dynamicScene) maxFrames = 1;
	if (Application::frameIndex == 0)
	{
		const bool staticScene = scene.periodInstanceCount == 0 && scene.randomInstanceCount == 0 && !scene.hasDynamicLight;
		std::fprintf(stderr, "SCENE STATIC: scene=%s isStaticScene=%d period=%u random=%u dynamicLight=%d maxFrames=%d\n",
			scene.name.c_str(), staticScene ? 1 : 0, scene.periodInstanceCount, scene.randomInstanceCount,
			scene.hasDynamicLight ? 1 : 0, maxFrames);
		std::fflush(stderr);
	}
	// Period/random motion instances get their transforms from Scene::preRender() every frame; the
	// acceleration structure has to follow them (other renderers do the same in preRender).
	if (scene.periodInstanceCount + scene.randomInstanceCount > 0) asManager.updateToplevelAS();

	geometryInjection->preRender();
	geometryClustering->preRender();
	lightInjection->preRender();
	lightClustering->preRender();
	ris->preRender();
	pathGuiding->preRender();
}
void VRPGRenderer::updateDataPerFrame(VkCommandBuffer cmd) {
	Scene& scene = Application::sceneResource;
	bool cameraChange = scene.cameraChange;
	if (cameraChange || Application::UIModified) resetFrame();

	// TEMP(perf): force the rebuild-per-frame debug mode for headless measurements.
	static const bool forceRebuildPerFrame = [] { const char* e = std::getenv("VRPG_REBUILD_PER_FRAME"); return e && std::atoi(e) != 0; }();
	if (forceRebuildPerFrame) setting.rebuildPerFrame = true;
	// E1 (§2.4): decouple the two stages. Rebuild the clustering (and its light chain) every frame
	// while the geometry injection stays cached. Off by default; VRPG_REBUILD_PER_FRAME still forces
	// both, so the old debug modes keep working.
	static const bool forceClusteringPerFrame = [] { const char* e = std::getenv("VRPG_CLUSTERING_PER_FRAME"); return e && std::atoi(e) != 0; }();
	if (forceClusteringPerFrame) setting.clusteringPerFrame = true;
	// E1 host-only experiment: keep geometry injection + light injection from frame 0, but rebuild
	// geometry clustering + light clustering + RIS every frame. Default off; VRPG_CLUSTERING_PER_FRAME
	// is implied so the clustering stays per-frame. No shader/math change.
	static const bool forceE1CacheInjection = [] { const char* e = std::getenv("VRPG_E1_CACHE_INJECTION"); return e && std::atoi(e) != 0; }();
	if (forceE1CacheInjection) setting.clusteringPerFrame = true;
	setting.frameIndex = Application::frameIndex;
	setting.maxFrameCount = maxFrames;
	// TEMP(perf): deterministic RNG seed for A/B image comparison. Remove after the optimization series.
	static const int fixedRng = [] { const char* e = std::getenv("VRPG_FIXED_RNG"); return e ? std::atoi(e) : 0; }();
	if (fixedRng == 1) setting.randomFrameIndex = setting.frameIndex;
	else if (fixedRng == 2) setting.randomFrameIndex = 0; // frozen seed: fully deterministic builds + samples

	// Dynamic scenes and the "Rebuild Per Frame" debug mode rebuild the whole chain every frame.
	const bool forceFullRebuild = !scene.isStaticScene || setting.rebuildPerFrame;
	if (forceFullRebuild)
	{
		setting.geometryChange = true;
		setting.clusteringChange = true;
		setting.lightChange = true;
	}
	// Dynamic lights change the light tree even when the geometry is static.
	if (scene.hasDynamicLight) setting.lightChange = true;

	geometryInjection->updateDataPerFrame(cmd);
	geometryClustering->updateDataPerFrame(cmd);
	lightInjection->updateDataPerFrame(cmd);
	lightClustering->updateDataPerFrame(cmd);
	ris->updateDataPerFrame(cmd);

	// RIS is rebuilt every frame (the static-table cache is disabled).
	setting.risChange = true;
	// Rotate the outgoing bins per frame to dither the direction-bin discretization. A full 3D
	// rotation dithers both the Fibonacci spiral azimuth and its latitude rings. The UI checkbox
	// (Rotate Outgoing) enables/disables it; disabled keeps an identity rotation.
	glm::mat3 outgoingRotation = glm::mat3(1.0f);
	if (setting.rotateOutgoing)
	{
		const uint32_t frame = uint32_t(setting.randomFrameIndex);
		outgoingRotation = vrpgRotationFromUniforms(FzbRenderer::rand(frame + 11u), FzbRenderer::rand(frame + 37u),
		                                              FzbRenderer::rand(frame + 73u));
	}
	setting.risRandomRotateMatrix = outgoingRotation;
}
void VRPGRenderer::render(VkCommandBuffer* cmdPtr) {
	VkCommandBuffer cmd = cmdPtr[0];
	NVVK_DBG_SCOPE(cmd);

	updateDataPerFrame(cmd);
	if (setting.frameIndex >= maxFrames && maxFrames > 2) return;

	// --- E0 GPU stage timing: t0 = frame start (after updateDataPerFrame) ---
	const bool stageTimingThisFrame = stageTimingActive && Application::frameIndex < stageTimingRecordFrames;
	if (stageTimingThisFrame)
	{
		const uint32_t firstQuery = uint32_t(Application::frameIndex) * uint32_t(kStageTimingSlots);
		vkCmdResetQueryPool(cmd, stageQueryPool, firstQuery, uint32_t(kStageTimingSlots));
		stageTimingStamp(cmd, 0);
	}

	const bool geometryDirty = setting.geometryChange;
	const bool clusteringDirty = setting.clusteringChange;
	const bool lightDirty = setting.lightChange;
	const bool risDirty = setting.risChange;
	// E1 host-only switch: frame 0 runs the full injection; later frames skip geometry injection
	// and light injection render, keeping their GPU buffers cached, while geometry clustering,
	// light clustering and RIS still render every frame. Off by default.
	static const bool e1CacheInjection = [] { const char* e = std::getenv("VRPG_E1_CACHE_INJECTION"); return e && std::atoi(e) != 0; }();
	const bool e1SkipInjection = e1CacheInjection && Application::frameIndex > 0;
	static bool e1CacheInjectionPrinted = false;
	if (e1CacheInjection && !e1CacheInjectionPrinted) {
		std::fprintf(stderr, "VRPG E1: frame0 full geometry+light injection; frames>0 geometry/light injection cached (render skipped); geometry clustering + light clustering + RIS per frame\n");
		std::fflush(stderr);
		e1CacheInjectionPrinted = true;
	}

	if (geometryDirty && !e1SkipInjection) {
		geometryInjection->render(cmd);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}
	if (stageTimingThisFrame) stageTimingStamp(cmd, 1);
	if (clusteringDirty) {
		geometryClustering->render(cmd);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}
	if (stageTimingThisFrame) stageTimingStamp(cmd, 2);
	if (lightDirty && !e1SkipInjection) {
		lightInjection->render(cmd);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}
	// Stamp unconditionally: a reset query that is never written makes vkGetQueryPoolResults
	// with WAIT_BIT block forever, so every slot must be written on every recorded frame.
	if (stageTimingThisFrame) stageTimingStamp(cmd, 3);
	if (lightDirty) {
		lightClustering->render(cmd);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}
	if (stageTimingThisFrame) stageTimingStamp(cmd, 4);

	if (risDirty)
	{
		ris->render(cmd);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}
	if (stageTimingThisFrame) stageTimingStamp(cmd, 5);
	setting.risChange = false;

	{
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
		geometryInjection->postProcess(cmd);
		geometryClustering->postProcess(cmd);
		lightInjection->postProcess(cmd);
		lightClustering->postProcess(cmd);
		ris->postProcess(cmd);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
	}

	setting.geometryChange = false;
	setting.clusteringChange = false;
	setting.lightChange = false;

	{
		pathGuiding->render(cmd);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		if (stageTimingThisFrame) stageTimingStamp(cmd, 6);

		Application::tonemapper.runCompute(cmd, gBuffers.getSize(), Application::tonemapperData,
			gBuffers.getDescriptorImageInfo((uint32_t)eImgRendered),
			gBuffers.getDescriptorImageInfo((uint32_t)eImgTonemapped));
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}
	if (stageTimingThisFrame) stageTimingStamp(cmd, 7);

	// E1: evaluate FLIP on this frame's tonemapped output (after the tonemapper, before the
	// snapshot). The readback/pooling happens in preRender() of the next frame, so this pass adds
	// only the two FLIP dispatches to the current frame.
	evaluateFlipCurrentFrame(cmd, gBuffers.getColorImage(eImgTonemapped), gBuffers.getDescriptorImageInfo(eImgTonemapped));
	evaluateMseCurrentFrame(cmd, gBuffers.getColorImage(eImgTonemapped));

	// Snapshot + frame time logging (unified save-frame path, experiments-spec 2.2).
	{
		static auto   lastTime = std::chrono::steady_clock::now();
		static double timeSumMs = 0.0;
		static int    timeCount = 0;
		const auto   now = std::chrono::steady_clock::now();
		const double dtMs = std::chrono::duration<double, std::milli>(now - lastTime).count();
		lastTime = now;
		if (stageTimingActive && Application::frameIndex >= 0 && Application::frameIndex < stageTimingRecordFrames)
			stageFrameCpuMs[size_t(Application::frameIndex)] = dtMs;
		if (Application::frameIndex >= 8 && resolvedSaveFrame >= 0 && Application::frameIndex <= resolvedSaveFrame)
		{
			timeSumMs += dtMs;
			++timeCount;
		}
		if (FzbRenderer::shouldSaveFrame(Application::frameIndex, resolvedSaveFrame))
		{
			const std::string path = FzbRenderer::snapshotPath("vrpg_snapshot.png");
			FzbRenderer::saveToneMappedToFile(path, gBuffers.getColorImage(eImgTonemapped), gBuffers.getSize());
			const auto& cam = Application::sceneResource.sceneInfo.cameraPosition;
			std::fprintf(stderr, "VRPG DIAG: snapshot frame=%d saved=%s avgFrameMs[8..%d]=%.3f cam=(%.6f,%.6f,%.6f) rnd=%d maxFrames=%d\n",
				resolvedSaveFrame, path.c_str(), resolvedSaveFrame,
				timeCount > 0 ? timeSumMs / timeCount : 0.0,
				(double)cam.x, (double)cam.y, (double)cam.z, VRPGRenderer::setting.randomFrameIndex, maxFrames);
			std::fflush(stderr);
			FzbRenderer::requestExitAfterSnapshot();
		}
		if (FzbRenderer::shouldSaveFrame(Application::frameIndex, resolvedSaveFrame2))
		{
			const std::string path2 = FzbRenderer::snapshotPath("vrpg_snapshot2.png");
			FzbRenderer::saveToneMappedToFile(path2, gBuffers.getColorImage(eImgTonemapped), gBuffers.getSize());
			std::fprintf(stderr, "VRPG DIAG: snapshot2 frame=%d saved=%s\n", resolvedSaveFrame2, path2.c_str());
			std::fflush(stderr);
			FzbRenderer::requestExitAfterSnapshot();
		}
	}

	++setting.randomFrameIndex;
}

//--------------------------------------------------------------------------------------------------
// E0 GPU stage timing (single query pool, one slot per pass boundary, one reset per frame).
// Warmup frames are recorded but dropped; the snapshot frame is dropped because its PNG readback
// and encode are not part of the render cost. Runs once per process.
//--------------------------------------------------------------------------------------------------
void VRPGRenderer::initStageTiming() {
	if (!stageTimingEnabled) return;

	VkPhysicalDeviceProperties props{};
	vkGetPhysicalDeviceProperties(Application::app->getPhysicalDevice(), &props);

	const uint32_t queueFamily = Application::app->getQueue(0).familyIndex;
	uint32_t       familyValidBits = 0;
	{
		uint32_t familyCount = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(Application::app->getPhysicalDevice(), &familyCount, nullptr);
		std::vector<VkQueueFamilyProperties> families(familyCount);
		vkGetPhysicalDeviceQueueFamilyProperties(Application::app->getPhysicalDevice(), &familyCount, families.data());
		if (queueFamily < familyCount) familyValidBits = families[queueFamily].timestampValidBits;
	}

	stageTimestampPeriodNs  = double(props.limits.timestampPeriod);
	stageTimestampValidBits = familyValidBits;
	const bool usable = props.limits.timestampComputeAndGraphics != VK_FALSE && familyValidBits > 0 && stageTimestampPeriodNs > 0.0;
	stageTimingCpuFallback = !usable;

	stageTimingRecordFrames = kStageTimingWarmup + kStageTimingSamples;
	if (resolvedSaveFrame >= kStageTimingWarmup && resolvedSaveFrame < kStageTimingWarmup + kStageTimingSamples)
		stageTimingRecordFrames += 2;   // skip the snapshot frame and its PNG-encoding follow-up frame
	stageTimingCollectFrame = stageTimingRecordFrames;
	stageFrameCpuMs.assign(size_t(stageTimingRecordFrames), 0.0);

	std::fprintf(stderr,
		"VRPG DIAG: stage timing: timestampComputeAndGraphics=%u timestampPeriod=%.3f ns queueFamily=%u timestampValidBits=%u -> %s\n",
		uint32_t(props.limits.timestampComputeAndGraphics), stageTimestampPeriodNs, queueFamily, familyValidBits,
		stageTimingCpuFallback ? "CPU fallback (NOT GPU time)" : "VK_QUERY_TYPE_TIMESTAMP");

	if (stageTimingCpuFallback) return;

	VkQueryPoolCreateInfo poolInfo{ .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
		.queryType = VK_QUERY_TYPE_TIMESTAMP,
		.queryCount = uint32_t(size_t(stageTimingRecordFrames) * kStageTimingSlots) };
	if (vkCreateQueryPool(Application::app->getDevice(), &poolInfo, nullptr, &stageQueryPool) != VK_SUCCESS)
	{
		std::fprintf(stderr, "VRPG DIAG: stage timing: vkCreateQueryPool failed, timing disabled\n");
		stageTimingCpuFallback = true;
		return;
	}
	stageTimingTicks.assign(size_t(stageTimingRecordFrames) * kStageTimingSlots, 0);
	stageTimingActive = true;
	std::fprintf(stderr, "VRPG DIAG: stage timing: %d warmup + %d measured frames (%d recorded), %d timestamps/frame\n",
		kStageTimingWarmup, kStageTimingSamples, stageTimingRecordFrames, kStageTimingSlots);
}

void VRPGRenderer::stageTimingStamp(VkCommandBuffer cmd, int slot) {
	if (!stageTimingActive || stageTimingCpuFallback) return;
	vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, stageQueryPool,
		uint32_t(size_t(Application::frameIndex) * kStageTimingSlots + size_t(slot)));
}

void VRPGRenderer::collectStageTiming() {
	if (!stageTimingActive) return;
	stageTimingActive = false;
	stageTimingDone   = true;

	VkDevice device = Application::app->getDevice();
	if (stageQueryPool == VK_NULL_HANDLE) return;

	const uint32_t queryCount = uint32_t(stageTimingTicks.size());
	const VkResult result = vkGetQueryPoolResults(device, stageQueryPool, 0, queryCount,
		size_t(stageTimingTicks.size()) * sizeof(uint64_t), stageTimingTicks.data(), sizeof(uint64_t),
		VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);

	std::vector<std::array<double, 7>> spans;   // 6 CSV stages + tonemap
	std::vector<double>                totals;
	if (result == VK_SUCCESS)
	{
		for (int f = kStageTimingWarmup; f < stageTimingRecordFrames; ++f)
		{
			// The snapshot frame pays for the PNG readback; the next frame's wall clock carries it.
			if (f == resolvedSaveFrame || f == resolvedSaveFrame + 1) continue;
			const size_t base = size_t(f) * kStageTimingSlots;
			std::array<double, 7> d{};
			for (int s = 0; s < 7; ++s)
			{
				const uint64_t a = stageTimingTicks[base + size_t(s)];
				const uint64_t b = stageTimingTicks[base + size_t(s) + 1];
				d[size_t(s)] = double(b > a ? b - a : 0u) * stageTimestampPeriodNs / 1.0e6;
			}
			spans.push_back(d);
			totals.push_back(stageFrameCpuMs[size_t(f)]);
		}
	}
	else
	{
		std::fprintf(stderr, "VRPG DIAG: stage timing: vkGetQueryPoolResults failed (%d), no CSV\n", int(result));
	}

	auto median = [](std::vector<double> v) {
		if (v.empty()) return 0.0;
		std::sort(v.begin(), v.end());
		const size_t n = v.size();
		return (n % 2u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
	};
	auto p95 = [](std::vector<double> v) {
		if (v.empty()) return 0.0;
		std::sort(v.begin(), v.end());
		const size_t i = size_t(std::min<double>(double(v.size() - 1), std::ceil(0.95 * double(v.size())) - 1.0));
		return v[i];
	};

	const char* names[7] = { "inject_geo", "cluster_geo", "inject_light", "cluster_light", "ris", "trace", "tonemap" };
	std::vector<double> cols[7];
	for (int s = 0; s < 7; ++s)
	{
		cols[s].reserve(spans.size());
		for (const auto& d : spans) cols[s].push_back(d[size_t(s)]);
	}

	if (!spans.empty())
	{
		const char* csvEnv = std::getenv("VRPG_STAGES_CSV");
		const std::string csvPath = (csvEnv != nullptr && csvEnv[0] != '\0') ? std::string(csvEnv)
			: FzbRenderer::snapshotPath("vrpg_stages.csv");
		if (FILE* csv = std::fopen(csvPath.c_str(), "w"))
		{
			std::fprintf(csv, "frame,inject_geo_ms,cluster_geo_ms,inject_light_ms,cluster_light_ms,ris_ms,trace_ms,tonemap_ms,frame_total_ms\n");
			size_t row = 0;
			for (int f = kStageTimingWarmup; f < stageTimingRecordFrames; ++f)
			{
				if (f == resolvedSaveFrame || f == resolvedSaveFrame + 1) continue;
				const auto& d = spans[row];
				std::fprintf(csv, "%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", f,
					d[0], d[1], d[2], d[3], d[4], d[5], d[6], totals[row]);
				++row;
			}
			std::fclose(csv);
		}
		std::fprintf(stderr, "VRPG DIAG: stage csv written %s\n", csvPath.c_str());
	}

	std::fprintf(stderr, "VRPG DIAG: stage timing n=%zu frames %d..%d (snapshot frame %d skipped)\n",
		spans.size(), kStageTimingWarmup, stageTimingRecordFrames - 1, resolvedSaveFrame);
	for (int s = 0; s < 7; ++s)
		std::fprintf(stderr, "VRPG DIAG: stage %-13s median %.4f ms  p95 %.4f ms\n", names[s], median(cols[s]), p95(cols[s]));
	const double sumMedian = median(cols[0]) + median(cols[1]) + median(cols[2]) + median(cols[3]) + median(cols[4]) + median(cols[5]);
	const double totalMedian = median(totals);
	std::fprintf(stderr,
		"VRPG DIAG: stage sum(6) median %.4f ms  frame_total median %.4f ms  unexplained %.4f ms (%.1f%%; includes updateDataPerFrame/tonemap/barriers/present/CPU)\n",
		sumMedian, totalMedian, totalMedian - sumMedian,
		totalMedian > 0.0 ? 100.0 * (totalMedian - sumMedian) / totalMedian : 0.0);
	std::fflush(stderr);

	if (stageQueryPool != VK_NULL_HANDLE)
	{
		vkDestroyQueryPool(device, stageQueryPool, nullptr);
		stageQueryPool = VK_NULL_HANDLE;
	}
}
