#pragma once

#ifndef FZBRENDERER_FLIP_H
#define FZBRENDERER_FLIP_H

#include "feature/Feature.h"
#include "common/Image/Image.h"
#include "./FLIPShaderio.h"
#include "./FLIPPooling.h"

#include <filesystem>

namespace FzbRenderer {

// FLIP 中间结果，全部由 Feature 自己管理，外部只需要提供 reference/test 两张输入图
enum class GBuffers_FLIP {
	eOpponentReference = 0,		// YyCxCz 空间下的 reference
	eOpponentTest,				// YyCxCz 空间下的 test
	eHorizontalReference,		// (Y_h, Cx_h, dI/dx, d2I/dx2)
	eHorizontalReferenceCz,		// (Cz1_h, Cz2_h, gaussian(I), 0)
	eHorizontalTest,			// 同 eHorizontalReference，对应 test
	eHorizontalTestCz,			// 同 eHorizontalReferenceCz，对应 test
	eFlipResult,				// (display RGB, FLIP)

	bufferCount,
};

struct FLIPCreateInfo {
	nvvk::Image referenceImage{};			// 参考图（必须与 test 同分辨率）
	nvvk::Image testImage{};				// 被测图
	std::filesystem::path referenceImagePath{};	// 可选：从文件加载参考图（会被 Image 类上传）
	float pixelsPerDegree = 67.0f;			// 观察条件，默认 4K / 0.69m / 0.70m
	// 输入是否为 sRGB 编码（LDR）。为 true 时由 flipPreprocess.slang 做 sRGB->linear 转换，
	// 因此输入 nvvk::Image 必须以 UNORM 上传，**不能**用 *_SRGB 格式：sRGB 格式的纹理在采样时
	// 会被硬件再解码一次，导致双重 sRGB 解码（E0 校准实测 mean FLIP 0.1287 vs 官方 0.1597）。
	bool referenceIsSRGB = true;
	bool testIsSRGB = true;
	// Debug/validation override: when set, this PNG is used as the test image every frame instead of
	// the renderer's current tonemapped output. Used to cross-check the in-engine wiring against
	// flip_offline.exe on the official reference.png/test.png pair.
	std::filesystem::path testImagePath{};
};

/*
FLIP 使用方式（在任意 Renderer 中）：
	FLIP flip;
	FLIPCreateInfo info{
		.referenceImage = referenceImage,	// 参考图 nvvk::Image
		.testImage = testImage,				// 被测图 nvvk::Image
		.pixelsPerDegree = 67.0f,
	};
	flip.init(info);						// 放在宿主 Renderer::init() 中、提交 staging 之前
	flip.resize(cmd, size);					// 窗口/分辨率变化时调用
	flip.setInputImages(ref, test);			// 输入图变化时调用（可选）
	flip.evaluate(cmd);						// 生成 FLIP error map
	nvvk::Image& result = flip.getResultImage();	// R = FLIP
*/
class FLIP : public Feature {
public:
	FLIP();
	virtual ~FLIP() = default;

	void init(FLIPCreateInfo createInfo);
	void clean() override;
	void uiRender() override;
	void resize(VkCommandBuffer cmd, const VkExtent2D& size) override;
	void render(VkCommandBuffer* cmdPtr) override;
	void render(VkCommandBuffer cmd);
	void evaluate(VkCommandBuffer cmd);
	void evaluate(VkCommandBuffer cmd, nvvk::Image referenceImage, nvvk::Image testImage);

	// --- In-engine per-frame evaluation (E1) -----------------------------------------------------
	// evaluateFrame(): uses the *current* frame's tonemapped image as the test image (unless a
	// testImagePath override is set), records the FLIP pass and remembers the frame index.
	// pollStats(): must be called one frame later (after the GPU finished the frame). It reads the
	// result image back, pools it and prints
	//   FLIP: frame=<i> wmedian=.. mean=.. q25=.. q75=.. min=.. max=..
	void evaluateFrame(VkCommandBuffer cmd, nvvk::Image currentTonemapped);
	void pollStats();
	bool hasPendingStats() const { return statsPending; }

	// 输入图改变时调用（例如每帧双缓冲切换），只更新描述符，不重建纹理
	void resize(VkCommandBuffer cmd, const VkExtent2D& size, nvvk::Image referenceImage, nvvk::Image testImage);
	void setInputImages(nvvk::Image referenceImage, nvvk::Image testImage);
	bool hasValidInputs() const { return inputsValid; }

	// 结果图：R = FLIP error map，后续 Renderer 可以直接读取/显示
	nvvk::Image& getResultImage() { return gBuffers.m_res.gBufferColor[(uint32_t)GBuffers_FLIP::eFlipResult]; }
	VkDescriptorSet getResultDescriptorSet() { return gBuffers.getDescriptorSet((uint32_t)GBuffers_FLIP::eFlipResult); }
	const VkDescriptorImageInfo& getResultDescriptorImageInfo() { return gBuffers.getDescriptorImageInfo((uint32_t)GBuffers_FLIP::eFlipResult); }

	void createDescriptorSetLayout();
	void createDescriptorSet();
	void createPipeline();
	void compileAndCreateShaders() override;

	FLIPCreateInfo setting;
	nvvk::Buffer kernelBuffer{};
	bool showErrorMap = false;

private:
	void buildKernels();
	void updatePushConstant();
	void updateGBufferDescriptors();
	void updateInputDescriptors();

	void dispatchPreprocess(VkCommandBuffer cmd);
	void dispatchHorizontal(VkCommandBuffer cmd);
	void dispatchEvaluate(VkCommandBuffer cmd);

	int calculateSpatialFilterRadius(float ppd) const;
	int calculateFeatureFilterRadius(float ppd) const;
	float computeCMax() const;

	shaderio::FLIPKernelData kernelData{};
	shaderio::FLIPPushConstant pushConstant{};

	bool kernelDirty = true;
	bool inputsValid = false;
	bool warnedNoInputs = false;
	VkExtent2D resolution{ 0, 0 };

	// 通过 referenceImagePath 加载参考图时，用它持有纹理生命周期
	FzbRenderer::Image referenceImageFile;
	// testImagePath 覆盖时用它持有 test 纹理
	FzbRenderer::Image testImageFile;

	bool     testImageOverride = false;
	bool     statsPending = false;
	int      statsPendingFrame = -1;
	nvvk::Buffer statsReadbackBuffer{};
	VkDeviceSize statsReadbackSize = 0;

	VkShaderEXT computeShader_preprocess{};
	VkShaderEXT computeShader_horizontal{};
	VkShaderEXT computeShader_evaluate{};
};

}

#endif
