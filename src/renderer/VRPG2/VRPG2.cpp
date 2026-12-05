#include "./VRPG2.h"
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

VRPGSetting VRPG2Renderer::setting;
VRPGSource VRPG2Renderer::source;

namespace {
// Outgoing-bin dithering helper (see updateDataPerFrame).
// Uniform random rotation from three uniform values in [0,1) (Shoemake quaternion).
glm::mat3 vrpG2RotationFromUniforms(float u1, float u2, float u3)
{
	const float twoPi = glm::two_pi<float>();
	const float a = std::sqrt(std::max(0.0f, 1.0f - u1));
	const float b = std::sqrt(std::max(0.0f, u1));
	const glm::quat q(b * std::sin(twoPi * u2), b * std::cos(twoPi * u2),
	                  a * std::sin(twoPi * u3), a * std::cos(twoPi * u3));
	return glm::mat3_cast(glm::normalize(q));
}
}


VRPG2Renderer::VRPG2Renderer(pugi::xml_node& rendererNode) {
	ptContext.setContextInfo();

	if (pugi::xml_node maxDepthNode = rendererNode.child("maxDepth"))
		setting.maxBounces = std::stoi(maxDepthNode.attribute("value").value());
	if (pugi::xml_node sppNode = rendererNode.child("spp"))
		setting.spp = std::stoi(sppNode.attribute("value").value());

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
		std::fprintf(stderr, "VRPG2: GeometryInjection / GeometryClustering / LightInjection / LightClustering blocks are required in rendererInfo.xml\n");
	}
}

void VRPG2Renderer::init() {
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

	PathGuidingCreateInfo_VRPG2 pathGuidingInfo{};
	pathGuidingInfo.gBuffers = &gBuffers;
	pathGuidingInfo.asManager = &asManager;
	pathGuiding->init(pathGuidingInfo);

	Renderer::init();
}
void VRPG2Renderer::clean() {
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
void VRPG2Renderer::uiRender() {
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
void VRPG2Renderer::resize(VkCommandBuffer cmd, const VkExtent2D& size) {
	geometryInjection->resize(cmd, size);
	geometryClustering->resize(cmd, size);
	lightInjection->resize(cmd, size);
	lightClustering->resize(cmd, size);
	ris->resize(cmd, size);
}
void VRPG2Renderer::preRender() {
	Scene& scene = Application::sceneResource;
	const bool dynamicScene = scene.periodInstanceCount + scene.randomInstanceCount > 0 || scene.hasDynamicLight;
	if (dynamicScene) maxFrames = 1;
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
void VRPG2Renderer::updateDataPerFrame(VkCommandBuffer cmd) {
	Scene& scene = Application::sceneResource;
	bool cameraChange = scene.cameraChange;
	if (cameraChange || Application::UIModified) resetFrame();

	// TEMP(perf): force the rebuild-per-frame debug mode for headless measurements.
	static const bool forceRebuildPerFrame = [] { const char* e = std::getenv("VRPG2_REBUILD_PER_FRAME"); return e && std::atoi(e) != 0; }();
	if (forceRebuildPerFrame) setting.rebuildPerFrame = true;
	setting.frameIndex = Application::frameIndex;
	setting.maxFrameCount = maxFrames;
	// TEMP(perf): deterministic RNG seed for A/B image comparison. Remove after the optimization series.
	static const int fixedRng = [] { const char* e = std::getenv("VRPG2_FIXED_RNG"); return e ? std::atoi(e) : 0; }();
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
		outgoingRotation = vrpG2RotationFromUniforms(FzbRenderer::rand(frame + 11u), FzbRenderer::rand(frame + 37u),
		                                              FzbRenderer::rand(frame + 73u));
	}
	setting.risRandomRotateMatrix = outgoingRotation;
}
void VRPG2Renderer::render(VkCommandBuffer* cmdPtr) {
	VkCommandBuffer cmd = cmdPtr[0];
	NVVK_DBG_SCOPE(cmd);

	updateDataPerFrame(cmd);
	if (setting.frameIndex >= maxFrames && maxFrames > 2) return;

	const bool geometryDirty = setting.geometryChange;
	const bool clusteringDirty = setting.clusteringChange;
	const bool lightDirty = setting.lightChange;
	const bool risDirty = setting.risChange;

	if (geometryDirty) {
		geometryInjection->render(cmd);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}
	if (clusteringDirty) {
		geometryClustering->render(cmd);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}
	if (lightDirty) {
		lightInjection->render(cmd);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		lightClustering->render(cmd);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}

	if (risDirty)
	{
		ris->render(cmd);
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}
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

		Application::tonemapper.runCompute(cmd, gBuffers.getSize(), Application::tonemapperData,
			gBuffers.getDescriptorImageInfo((uint32_t)eImgRendered),
			gBuffers.getDescriptorImageInfo((uint32_t)eImgTonemapped));
		nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	}

	// TEMP(perf): snapshot + frame time logging for A/B comparison. Remove after the optimization series.
	{
		static const int snapshotFrame = [] { const char* e = std::getenv("VRPG2_SAVE_FRAME"); return e ? std::atoi(e) : -1; }();
		static const int snapshotFrame2 = [] { const char* e = std::getenv("VRPG2_SAVE_FRAME2"); return e ? std::atoi(e) : -1; }(); // TEMP(perf)
		static auto   lastTime = std::chrono::steady_clock::now();
		static double timeSumMs = 0.0;
		static int    timeCount = 0;
		const auto   now = std::chrono::steady_clock::now();
		const double dtMs = std::chrono::duration<double, std::milli>(now - lastTime).count();
		lastTime = now;
		if (Application::frameIndex >= 8 && snapshotFrame >= 0 && Application::frameIndex <= snapshotFrame)
		{
			timeSumMs += dtMs;
			++timeCount;
		}
		if (snapshotFrame >= 0 && Application::frameIndex == snapshotFrame)
		{
			std::filesystem::path path = std::filesystem::path(nvutils::getExecutablePath()).replace_filename("vrpg2_snapshot.png");
			Application::app->saveImageToFile(gBuffers.getColorImage(eImgTonemapped), gBuffers.getSize(), path.string());
			const auto& cam = Application::sceneResource.sceneInfo.cameraPosition;
			std::fprintf(stderr, "VRPG2 DIAG: snapshot frame=%d saved=%s avgFrameMs[8..%d]=%.3f cam=(%.6f,%.6f,%.6f) rnd=%d\n", snapshotFrame, path.string().c_str(), snapshotFrame, timeCount > 0 ? timeSumMs / timeCount : 0.0, (double)cam.x, (double)cam.y, (double)cam.z, VRPG2Renderer::setting.randomFrameIndex);
		if (snapshotFrame2 >= 0 && Application::frameIndex == snapshotFrame2)
		{
			std::filesystem::path path2 = std::filesystem::path(nvutils::getExecutablePath()).replace_filename("vrpg2_snapshot2.png");
			Application::app->saveImageToFile(gBuffers.getColorImage(eImgTonemapped), gBuffers.getSize(), path2.string());
			std::fprintf(stderr, "VRPG2 DIAG: snapshot2 frame=%d saved=%s\n", snapshotFrame2, path2.string().c_str());
			std::fflush(stderr);
		}
			std::fflush(stderr);
		}
	}

	++setting.randomFrameIndex;
}

