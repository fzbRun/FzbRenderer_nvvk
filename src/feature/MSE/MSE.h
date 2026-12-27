#pragma once

#ifndef FZBRENDERER_MSE_H
#define FZBRENDERER_MSE_H

#include "feature/Feature.h"
#include "common/Image/Image.h"

#include <cstdint>
#include <string>
#include <vector>

namespace FzbRenderer {

// Host-side per-frame MSE evaluation against an sRGB reference PNG.
//
// MSE: frame=<i> mse_srgb=<...> rmse_srgb=<...> mse_linear=<...> rmse_linear=<...>
//
// The test image is the current renderer's eImgTonemapped (R8G8B8A8_UNORM, sRGB encoded).
// mse_srgb is mean over RGB channels and pixels of (ref/255 - test/255)^2 in [0,1].
// mse_linear applies the sRGB EOTF to those 8-bit values before squaring; it is NOT a
// comparison against the raw HDR image. Alpha is ignored.
class MSE {
public:
	MSE() = default;
	~MSE() = default;

	// Reads FZB_MSE_REFERENCE and FZB_MSE_EVERY (default 1), loads the reference PNG on CPU.
	// Returns false (and prints a clear MSE error to stderr) when reference loading fails.
	bool initFromEnvironment();
	void clean();
	void pollStats();

	// Record a host-visible readback of currentTonemapped on sampled frames. No GPU work and no
	// readback when this is not a sampled frame. The image is restored to GENERAL afterwards.
	void evaluateFrame(VkCommandBuffer cmd, nvvk::Image currentTonemapped);

	int everyFrames() const { return every; }
	const std::string& referencePath() const { return refPath; }
	bool hasPendingStats() const { return statsPending; }

private:
	void destroyReadbackBuffer();

	std::string refPath;
	std::vector<uint8_t> referenceRgba; // RGBA8, original sRGB bytes; alpha ignored
	uint32_t referenceWidth = 0;
	uint32_t referenceHeight = 0;
	int every = 1;

	bool statsPending = false;
	int statsPendingFrame = -1;
	nvvk::Buffer readbackBuffer{};
	VkDeviceSize readbackSize = 0;

	bool warnedFormat = false;
	bool warnedResolution = false;
	bool warnedAllocation = false;
	bool warnedInternalFormat = false;
};

}

#endif
