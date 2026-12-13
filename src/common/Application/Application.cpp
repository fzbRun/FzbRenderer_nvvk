#define TINYGLTF_IMPLEMENTATION         // Implementation of the GLTF loader library
#define STB_IMAGE_IMPLEMENTATION        // Implementation of the image loading library
#define STB_IMAGE_WRITE_IMPLEMENTATION  // Implementation of the image writing library
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1  // Use dynamic Vulkan functions for VMA (Vulkan Memory Allocator)
#define VMA_IMPLEMENTATION              // Implementation of the Vulkan Memory Allocator
#define VMA_LEAK_LOG_FORMAT(format, ...)                                                                               \
  {                                                                                                                    \
    printf((format), __VA_ARGS__);                                                                                     \
    printf("\n");                                                                                                      \
  }
//#define USE_NSIGHT_AFTERMATH  (not always on, as it slows down the application)
#define FZB_NO_AFTERMATH      (define to build without GPU crash dumps)
#if !defined(NDEBUG) && !defined(FZB_NO_AFTERMATH)
#define USE_NSIGHT_AFTERMATH
#endif

#include "./Application.h"
#include "pugixml.hpp"
#include <nvvk/validation_settings.hpp>
#include <common/utils.hpp>
#include "common/Aftermath/aftermath_report.h"
#include <nvgui/camera.hpp>
#include <nvgui/sky.hpp>
#include <nvgui/camera.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <nvgui/tonemapper.hpp>
#include "common/Shader/nvvk/spv/sky_simple.slang.h"
#include "common/Shader/nvvk/spv/tonemapper.slang.h"
#include "common/Shader/Shader.h"
#include <imgui_internal.h>
#include <cstdlib>
#include <string>
#include <chrono>

void FzbRenderer::Application::getAppInfoFromXML(nvapp::ApplicationCreateInfo& appInfo) {
	std::filesystem::path exePath = nvutils::getExecutablePath().parent_path();
	std::filesystem::path rendererInfoXMLPath = std::filesystem::absolute(exePath / TARGET_EXE_TO_SOURCE_DIRECTORY / "rendererInfo") / "rendererInfo.xml";
	pugi::xml_document doc;
	auto result = doc.load_file(rendererInfoXMLPath.c_str());
	if (!result) {
		throw std::runtime_error("rendererInfoXML打开失败");
	}
	pugi::xml_node rendererInfo = doc.document_element();

	appInfo.name = rendererInfo.child("name").attribute("value").value();
	//appInfo.windowSize.x = std::stoi(rendererInfo.child("resolution").attribute("width").value());
	//appInfo.windowSize.y = std::stoi(rendererInfo.child("resolution").attribute("height").value());
	const uint32_t renderW = uint32_t(std::stoi(rendererInfo.child("resolution").attribute("width").value()));
	const uint32_t renderH = uint32_t(std::stoi(rendererInfo.child("resolution").attribute("height").value()));

	renderResolution = { renderW, renderH };

	sceneResource.scenePath = rendererInfo.child("sceneXML").attribute("path").value();
	sceneResource.scenePath = std::filesystem::absolute(exePath / TARGET_EXE_TO_SOURCE_DIRECTORY / "resources") / sceneResource.scenePath;

	if (pugi::xml_node rendererNode = rendererInfo.child("renderer")) {
		std::string rendererType = rendererNode.attribute("type").value();
		RendererCreateInfo rendererCreateInfo{
			.rendererTypeStr = rendererType,
			.rendererNode = rendererNode,
		};
		renderer = FzbRenderer::createRenderer(rendererCreateInfo);
	}
	else throw std::runtime_error("sceneInfoXML必须指定一个renderer！");

	{
		// 左侧面板固定 320，splitter 默认 4
		const uint32_t leftPanelWidth = 320;
		const uint32_t splitterSize = 2;

		appInfo.windowSize.x = renderResolution.width + leftPanelWidth + splitterSize;
		appInfo.windowSize.y = renderResolution.height;   // 不要菜单栏，才能精确 720

		appInfo.useMenu = true;          // 需要菜单栏就改成 renderH + 菜单高度
		const uint32_t menuBarHeight = 25;
		appInfo.windowSize.y = renderResolution.height + menuBarHeight;

		const uint32_t width = renderResolution.width;
		appInfo.dockSetup = [leftPanelWidth, width](ImGuiID dockID) {
			// nvapp 已经把 Viewport dock 到中央节点
			float ratio = float(leftPanelWidth) / float(leftPanelWidth + renderResolution.width); // 320 / 1600 = 0.2
			ImGuiID leftID = ImGui::DockBuilderSplitNode(dockID, ImGuiDir_Left, ratio, nullptr, &dockID);
			ImGui::DockBuilderDockWindow("Settings", leftID);
			};
	}

	appInfo.cmdCount = cmdCount;

	doc.reset();
}
FzbRenderer::Application::Application(nvapp::ApplicationCreateInfo& appInfo, nvvk::Context& vkContext) {
	this->vkContext = &vkContext;

	VkPhysicalDeviceShaderObjectFeaturesEXT shaderObjectFeatures{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT };
	vkContextInitInfo = {
		.instanceExtensions = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME},
		.deviceExtensions =
			{
				{VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME},
				{VK_EXT_SHADER_OBJECT_EXTENSION_NAME, &shaderObjectFeatures},
				{VK_KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION_NAME},
				{VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME}
			},
	};

	getAppInfoFromXML(appInfo);

	appInfo.vSync = false;
	appInfo.preferredVsyncOffMode = VK_PRESENT_MODE_MAILBOX_KHR;
	if (!appInfo.headless) {
		nvvk::addSurfaceExtensions(vkContextInitInfo.instanceExtensions, &vkContextInitInfo.deviceExtensions);
	}

#if defined(NDEBUG)
#else
	nvvk::ValidationSettings validationSettings;
	if (std::getenv("FZB_NO_VALIDATION") == nullptr)
	{
		validationSettings.setPreset(nvvk::ValidationSettings::LayerPresets::eStandard);
		validationSettings.printf_enable = VK_TRUE;
		validationSettings.printf_buffer_size = 1048576;
		vkContextInitInfo.instanceCreateInfoExt = validationSettings.buildPNextChain();
	}
#endif

{
	bool enableAftermath = false;
#if defined(USE_NSIGHT_AFTERMATH)
	enableAftermath = true;
#endif
	if (std::getenv("FZB_AFTERMATH_REPORT") != nullptr) enableAftermath = true;
	FzbRenderer::setAftermathCaptureEnabled(enableAftermath);
}

#if defined(USE_NSIGHT_AFTERMATH)   //GPU崩溃之后的调试工具
	auto& aftermath = AftermathCrashTracker::getInstance();
	aftermath.initialize();
	aftermath.addExtensions(vkContextInitInfo.deviceExtensions);
	nvvk::CheckError::getInstance().setCallbackFunction([&](VkResult result) {
		// Our own decoder needs the dump file, so run it first; the tracker callback below
		// waits for the dump as well and then calls exit(1).
		if (result == VK_ERROR_DEVICE_LOST)
		{
			FzbRenderer::printAftermathReport();
		}
		aftermath.errorCallback(result);
		});
#endif

	//vkContext.m_deviceFeatures12.scalarBlockLayout = VK_TRUE;

	if (vkContext.init(vkContextInitInfo) != VK_SUCCESS)
	{
		LOGE("Error in Vulkan context creation\n");
		throw std::runtime_error("VulkanContext 初始化失败");
	}

	appInfo.instance = vkContext.getInstance();
	appInfo.device = vkContext.getDevice();
	appInfo.physicalDevice = vkContext.getPhysicalDevice();
	appInfo.queues = vkContext.getQueueInfos();
}

void FzbRenderer::Application::onAttach(nvapp::Application* app) {
	this->app = app;
	VmaAllocatorCreateInfo allocatorInfo = {
		.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
		.physicalDevice = app->getPhysicalDevice(),
		.device = app->getDevice(),
		.instance = app->getInstance(),
		.vulkanApiVersion = VK_API_VERSION_1_4,
	};
	allocator.init(allocatorInfo);
	stagingUploader.init(&allocator, true);   //所有的CPU、GPU只一方可见的缓冲的交互都要经过暂存缓冲区
	for (auto& instanceExtension : vkContextInitInfo.instanceExtensions) {
		if (strcmp(instanceExtension, VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME) == 0) {
			allocatorExport.init(allocatorInfo);
			stagingUploaderExport.init(&allocatorExport, true);
		}
	}

	initSlangCompiler();
	samplerPool.init(app->getDevice());

	// Re-analyze an existing GPU crash dump without having to reproduce the crash again:
	//   set FZB_AFTERMATH_REPORT=<dump path> (or 1 for the newest dump in the exe dir) and launch the exe.
	if (const char* aftermathReportRequest = std::getenv("FZB_AFTERMATH_REPORT"))
	{
		if (aftermathReportRequest[0] != '\0' && std::string(aftermathReportRequest) != "1")
			FzbRenderer::printAftermathReport(aftermathReportRequest);
		else
			FzbRenderer::printAftermathReport();
	}

	sceneResource.createSceneFromXML();
	std::fprintf(stderr, "FZB TRACE: scene loaded\n");

	skySimple.init(&allocator, std::span(sky_simple_slang));
	tonemapper.init(&allocator, std::span(tonemapper_slang));

	// The built-in nvpro shaders do not go through the Slang compiler, register them explicitly
	// so a GPU crash inside them can be resolved by the crash report as well.
	FzbRenderer::aftermathRegisterShaderBinary(tonemapper_slang, sizeof(tonemapper_slang), "<built-in>/nvshaders/tonemapper.slang");
	FzbRenderer::aftermathRegisterShaderBinary(sky_simple_slang, sizeof(sky_simple_slang), "<built-in>/nvshaders/sky_simple.slang");

	std::fprintf(stderr, "FZB TRACE: renderer->init() begin\n");
	renderer->init();
	std::fprintf(stderr, "FZB TRACE: renderer->init() done\n");
}
void FzbRenderer::Application::initSlangCompiler() {
	//必须要有一个，否则在查询shader的for循环不会进入（数量为0），那么直接找不到;
//后面给绝对地址也没关系 commonShaderPath/xxx。会会删去commonShaderPath的，直接得到xxx
	std::filesystem::path commonShaderPath = FzbRenderer::getCommonDir().parent_path();
	slangCompiler.addSearchPaths({ commonShaderPath });

	slangCompiler.defaultTarget();
	slangCompiler.defaultOptions();

	slangIncludes.resize(0);
	slangIncludes.push_back(commonShaderPath.string());
	slangCompiler.addOption({ .name = slang::CompilerOptionName::Include,
		.value = {.kind = slang::CompilerOptionValueKind::String, .stringValue0 = slangIncludes[0].c_str()}
		});
	std::filesystem::path nvpro_core2Path = FzbRenderer::getProjectRootDir() / "third_party/nvpro_core2";
	slangIncludes.push_back(nvpro_core2Path.string());
	slangCompiler.addOption({ .name = slang::CompilerOptionName::Include,
		.value = {.kind = slang::CompilerOptionValueKind::String, .stringValue0 = slangIncludes[1].c_str()}
		});

#ifndef NDEBUG
	slangCompiler.addOption({ slang::CompilerOptionName::DebugInformation,
		{slang::CompilerOptionValueKind::Int, SLANG_DEBUG_INFO_LEVEL_MAXIMAL} });
#endif

	slangCompiler.addOption({
			.name = slang::CompilerOptionName::GLSLForceScalarLayout,
			.value = slang::CompilerOptionValue{.kind = slang::CompilerOptionValueKind::Int, .intValue0 = 1 }
	});

#ifndef NDEBUG
#else
	slangCompiler.addOption({
		.name = slang::CompilerOptionName::MacroDefine,
		.value = slang::CompilerOptionValue{.kind = slang::CompilerOptionValueKind::String, .stringValue0 = "NDEBUG"}
		});
#endif

//#if defined(AFTERMATH_AVAILABLE)
//	slangCompiler.setCompileCallback([&](const std::filesystem::path& sourceFile, const uint32_t* spirvCode, size_t spirvSize) {
//		std::span<const uint32_t> data(spirvCode, spirvSize / sizeof(uint32_t));
//		AftermathCrashTracker::getInstance().addShaderBinary(data);
//		});
//#endif
#if defined(AFTERMATH_AVAILABLE)
	// Registers the shader with Nsight Aftermath and dumps <hash>.spv + manifest.txt to
	// <exeDir>/aftermath_shaders so a GPU crash can be resolved back to this .slang file.
	slangCompiler.setCompileCallback([&](const std::filesystem::path& sourceFile, const uint32_t* spirvCode, size_t spirvSize) {
		FzbRenderer::aftermathRegisterShaderBinary(spirvCode, spirvSize, sourceFile);
		});
#endif
}

void FzbRenderer::Application::onDetach() {
	NVVK_CHECK(vkQueueWaitIdle(app->getQueue(0).queue));

	VkDevice device = app->getDevice();
	
	renderer->clean();
	sceneResource.clean();

	stagingUploader.deinit();
	stagingUploaderExport.deinit();

	skySimple.deinit();
	tonemapper.deinit();
	samplerPool.deinit();
	allocator.deinit();
	allocatorExport.deinit();
}
void FzbRenderer::Application::onUIRender() {
	namespace PE = nvgui::PropertyEditor;
	UIModified = false;
	if (ImGui::Begin("Settings"))
	{
		//ImGui::Checkbox("Use Ray Tracing", &m_useRayTracing);
		if (ImGui::CollapsingHeader("Camera"))
			nvgui::CameraWidget(sceneResource.cameraManip);
		if (ImGui::CollapsingHeader("Environment"))
		{
			UIModified |= ImGui::Checkbox("USE Sky", (bool*)&sceneResource.sceneInfo.useSky);
			if (sceneResource.sceneInfo.useSky)
				UIModified |= nvgui::skySimpleParametersUI(sceneResource.sceneInfo.skySimpleParam);
			else
			{
				PE::begin();
				UIModified |= PE::ColorEdit3("Background", (float*)&sceneResource.sceneInfo.backgroundColor);
				PE::end();
				// Light
				PE::begin();
				if (sceneResource.sceneInfo.lights[0].type == shaderio::GltfLightType::ePoint
					|| sceneResource.sceneInfo.lights[0].type == shaderio::GltfLightType::eSpot)
					UIModified |= PE::DragFloat3("Light Position", glm::value_ptr(sceneResource.sceneInfo.lights[0].pos),
						1.0f, -20.0f, 20.0f, "%.2f", ImGuiSliderFlags_None, "Position of the light");
				if (sceneResource.sceneInfo.lights[0].type == shaderio::GltfLightType::eDirectional
					|| sceneResource.sceneInfo.lights[0].type == shaderio::GltfLightType::eSpot)
					UIModified |= PE::SliderFloat3("Light Direction", glm::value_ptr(sceneResource.sceneInfo.lights[0].direction),
						-1.0f, 1.0f, "%.2f", ImGuiSliderFlags_None, "Direction of the light");

				UIModified |= PE::SliderFloat("Light Intensity", &sceneResource.sceneInfo.lights[0].intensity, 0.0f, 10000.0f,
					"%.2f", ImGuiSliderFlags_Logarithmic, "Intensity of the light");
				UIModified |= PE::ColorEdit3("Light Color", glm::value_ptr(sceneResource.sceneInfo.lights[0].color),
					ImGuiColorEditFlags_NoInputs, "Color of the light");
				UIModified |= PE::Combo("Light Type", (int*)&sceneResource.sceneInfo.lights[0].type,
					"Point\0Spot\0Directional\0", 3, "Type of the light (Point, Spot, Directional)");
				if (sceneResource.sceneInfo.lights[0].type == shaderio::GltfLightType::eSpot)
					UIModified |= PE::SliderAngle("Cone Angle", &sceneResource.sceneInfo.lights[0].coneAngle, 0.f, 90.f, "%.2f",
						ImGuiSliderFlags_AlwaysClamp, "Cone angle of the spot light");
				PE::end();
			}
		}
		if (ImGui::CollapsingHeader("Tonemapper"))
			nvgui::tonemapperWidget(tonemapperData);

		//ImGui::Separator();
		//PE::begin();
		//PE::SliderFloat2("Metallic/Roughness Override", glm::value_ptr(metallicRoughnessOverride), -0.01f, 1.0f,
		//	"%.2f", ImGuiSliderFlags_AlwaysClamp, "Override all material metallic and roughness");
		//PE::end();
	}
	ImGui::End();
	sceneResource.UIRender();
	renderer->uiRender();

	//if (ImGui::Begin("Viewport")) {
	//	viewportScreenPos = ImGui::GetCursorScreenPos();
	//	viewportContentSize = ImGui::GetContentRegionAvail();
	//	ImGui::Image(ImTextureID(viewportImage), viewportContentSize);
	//}
	//ImGui::End();

	ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
	if (ImGui::Begin("Viewport")) {
		viewportScreenPos = ImGui::GetCursorScreenPos();
		viewportContentSize = ImGui::GetContentRegionAvail();

		ImGui::Image(ImTextureID(viewportImage),
			ImVec2(float(Application::renderResolution.width),
				float(Application::renderResolution.height)));
	}
	ImGui::End();
	ImGui::PopStyleVar();
}
void FzbRenderer::Application::onResize(VkCommandBuffer cmd, const VkExtent2D& size) {
	std::fprintf(stderr, "FZB TRACE: onResize begin (%ux%u)\n", size.width, size.height);
	renderer->resize(cmd, renderResolution);	//这一步会初始化gBuffer
	if (sceneResource.cameraManip)
		sceneResource.cameraManip->setWindowSize({ renderResolution.width, renderResolution.height });
	std::fprintf(stderr, "FZB TRACE: onResize done\n");
}
void FzbRenderer::Application::onPreRender() {
	frameIndex = std::min(++frameIndex, MAX_FRAME);
	++randomFrameIndex;
	if (frameIndex <= 2) std::fprintf(stderr, "FZB TRACE: onPreRender frame=%d begin\n", frameIndex);
	sceneResource.preRender();
	renderer->preRender();
	if (frameIndex <= 2) std::fprintf(stderr, "FZB TRACE: onPreRender frame=%d done\n", frameIndex);
}
void FzbRenderer::Application::onRender(VkCommandBuffer* cmd) {
	if (frameIndex <= 2) std::fprintf(stderr, "FZB TRACE: onRender frame=%d begin\n", frameIndex);
	// Experiment instrumentation: FZB_FRAME_LOG=1 prints the wall clock interval between two
	// onRender() calls (i.e. one presented frame, no vsync: appInfo.vSync is false). Used by the
	// VRPG experiment harness to get a median frame time for every renderer with one definition.
	static const bool frameLogEnabled = [] { const char* e = std::getenv("FZB_FRAME_LOG"); return e != nullptr && std::atoi(e) != 0; }();
	static std::chrono::steady_clock::time_point frameLogLast{};
	static bool frameLogArmed = false;
	if (frameLogEnabled)
	{
		const auto frameLogNow = std::chrono::steady_clock::now();
		if (frameLogArmed)
		{
			const double dtMs = std::chrono::duration<double, std::milli>(frameLogNow - frameLogLast).count();
			std::fprintf(stderr, "FZB FRAME: frame=%d dt_ms=%.3f\n", frameIndex, dtMs);
			std::fflush(stderr);
		}
		frameLogLast  = frameLogNow;
		frameLogArmed = true;
	}

	// The renderer reuses single-copy per-frame resources (G-buffers, RIS candidate buffers,
	// tonemapper images, ...). nvapp only synchronizes the ring slot reuse, so consecutive
	// frames in flight would read/write those resources concurrently and the driver faulted
	// intermittently (device lost). Wait until the previous frame completed on the GPU so at
	// most one frame is in flight.
	const uint32_t            frameCycleSize = app->getFrameCycleSize();
	const nvvk::SemaphoreInfo frameSignal    = app->getFrameSignalSemaphore();
	if (frameSignal.value > frameCycleSize)
	{
		const uint64_t            waitValue = frameSignal.value - 1;  // the previous frame's value
		const VkSemaphoreWaitInfo waitInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
		                                   .semaphoreCount = 1,
		                                   .pSemaphores = &frameSignal.semaphore,
		                                   .pValues = &waitValue};
		NVVK_CHECK(vkWaitSemaphores(app->getDevice(), &waitInfo, std::numeric_limits<uint64_t>::max()));
	}

	sceneResource.updateDataPerFrame(cmd[0]);
	renderer->render(cmd);
	if (frameIndex <= 2) std::fprintf(stderr, "FZB TRACE: onRender frame=%d done\n", frameIndex);
}

void FzbRenderer::Application::onUIMenu() {
	bool reload = false;
	if (ImGui::BeginMenu("Tools"))
	{
		reload |= ImGui::MenuItem("Reload shaders", "F5");
		ImGui::EndMenu();
	}
	reload |= ImGui::IsKeyPressed(ImGuiKey_F5);
	if (reload)
	{
		vkQueueWaitIdle(app->getQueue(0).queue);
		renderer->compileAndCreateShaders();
	}
}
void FzbRenderer::Application::onLastHeadlessFrame() {
	renderer->onLastHeadlessFrame();
}

void FzbRenderer::Application::uploadResource() {
	VkCommandBuffer cmd = Application::app->createTempCmdBuffer();
	Application::stagingUploader.cmdUploadAppended(cmd);
	Application::stagingUploaderExport.cmdUploadAppended(cmd);
	Application::app->submitAndWaitTempCmdBuffer(cmd);
}
