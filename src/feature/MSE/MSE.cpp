#include "./MSE.h"

#include <common/Application/Application.h>
#include <common/utils.hpp>
#include <nvvk/barriers.hpp>

#include <stb/stb_image.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

using namespace FzbRenderer;

namespace {

double srgbToLinear(double c) {
	return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

} // namespace

bool MSE::initFromEnvironment() {
	const char* path = std::getenv("FZB_MSE_REFERENCE");
	if (path == nullptr || path[0] == '\0') {
		std::fprintf(stderr, "MSE: eval requested but FZB_MSE_REFERENCE is not set; disabled.\n");
		std::fflush(stderr);
		return false;
	}
	refPath = path;

	every = 1;
	if (const char* e = std::getenv("FZB_MSE_EVERY"); e != nullptr && e[0] != '\0') {
		const int parsed = std::atoi(e);
		if (parsed >= 1)
			every = parsed;
		else
			std::fprintf(stderr, "MSE: invalid FZB_MSE_EVERY='%s', using 1.\n", e);
	}

	// getenv() returns the process ANSI code page on Windows, so construct the native path from it.
	const std::filesystem::path widePath = std::filesystem::path(refPath);
	std::ifstream file(widePath, std::ios::binary | std::ios::ate);
	if (!file) {
		std::fprintf(stderr, "MSE: failed to open reference PNG '%s'.\n", refPath.c_str());
		std::fflush(stderr);
		refPath.clear();
		return false;
	}
	const std::streamoff fileSize = file.tellg();
	if (fileSize <= 0) {
		std::fprintf(stderr, "MSE: reference PNG is empty '%s'.\n", refPath.c_str());
		std::fflush(stderr);
		refPath.clear();
		return false;
	}
	std::vector<unsigned char> fileBytes(static_cast<size_t>(fileSize));
	file.seekg(0);
	file.read(reinterpret_cast<char*>(fileBytes.data()), fileSize);
	if (!file) {
		std::fprintf(stderr, "MSE: failed to read reference PNG '%s'.\n", refPath.c_str());
		std::fflush(stderr);
		refPath.clear();
		return false;
	}
	int w = 0, h = 0, comp = 0;
	stbi_uc* data = stbi_load_from_memory(fileBytes.data(), static_cast<int>(fileBytes.size()), &w, &h, &comp, 4);
	if (data == nullptr || w <= 0 || h <= 0) {
		std::fprintf(stderr, "MSE: failed to load reference PNG '%s' (%s).\n",
			refPath.c_str(), stbi_failure_reason() ? stbi_failure_reason() : "unknown error");
		std::fflush(stderr);
		if (data != nullptr)
			stbi_image_free(data);
		refPath.clear();
		return false;
	}
	referenceWidth = static_cast<uint32_t>(w);
	referenceHeight = static_cast<uint32_t>(h);
	referenceRgba.assign(data, data + static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
	stbi_image_free(data);
	statsPending = false;
	statsPendingFrame = -1;
	return true;
}

void MSE::destroyReadbackBuffer() {
	if (readbackBuffer.buffer != VK_NULL_HANDLE) {
		Application::allocator.destroyBuffer(readbackBuffer);
		readbackBuffer = {};
	}
	readbackSize = 0;
}

void MSE::clean() {
	destroyReadbackBuffer();
	referenceRgba.clear();
	referenceRgba.shrink_to_fit();
	refPath.clear();
	referenceWidth = referenceHeight = 0;
	statsPending = false;
	statsPendingFrame = -1;
}

void MSE::evaluateFrame(VkCommandBuffer cmd, nvvk::Image currentTonemapped) {
	if (statsPending) {
		// A previous sample has not been polled yet; do not overwrite its readback.
		return;
	}
	if (every > 1 && (Application::frameIndex % static_cast<uint32_t>(every)) != 0)
		return;
	if (currentTonemapped.image == VK_NULL_HANDLE || currentTonemapped.format != VK_FORMAT_R8G8B8A8_UNORM) {
		if (!warnedFormat) {
			std::fprintf(stderr, "MSE: test image must be VK_FORMAT_R8G8B8A8_UNORM (got format %d); skipping.\n",
				static_cast<int>(currentTonemapped.format));
			std::fflush(stderr);
			warnedFormat = true;
		}
		return;
	}
	if (currentTonemapped.extent.width != referenceWidth || currentTonemapped.extent.height != referenceHeight) {
		if (!warnedResolution) {
			std::fprintf(stderr, "MSE: test/reference resolution mismatch (%ux%u vs %ux%u); skipping.\n",
				currentTonemapped.extent.width, currentTonemapped.extent.height, referenceWidth, referenceHeight);
			std::fflush(stderr);
			warnedResolution = true;
		}
		return;
	}

	const VkDeviceSize byteSize = static_cast<VkDeviceSize>(referenceWidth) * static_cast<VkDeviceSize>(referenceHeight) * 4ull;
	if (readbackBuffer.buffer == VK_NULL_HANDLE || readbackSize != byteSize) {
		destroyReadbackBuffer();
		VkBufferCreateInfo bufferInfo{ .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = byteSize, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
		VmaAllocationCreateInfo allocInfo{ .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
			.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST };
		const VkResult result = Application::allocator.createBuffer(readbackBuffer, bufferInfo, allocInfo);
		if (result != VK_SUCCESS) {
			if (!warnedAllocation) {
				std::fprintf(stderr, "MSE: failed to allocate %llu-byte readback buffer (VkResult %d).\n",
					static_cast<unsigned long long>(byteSize), static_cast<int>(result));
				std::fflush(stderr);
				warnedAllocation = true;
			}
			return;
		}
		readbackSize = byteSize;
	}

	// Record the copy into the current frame command buffer. eImgTonemapped is in GENERAL; restore
	// it before returning so later passes/snapshots see the same layout as before.
	const VkImage image = currentTonemapped.image;
	{
		VkImageMemoryBarrier2 barrier = nvvk::makeImageMemoryBarrier(
			{ .image = image, .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			  .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } });
		const VkDependencyInfo dep{ .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier };
		vkCmdPipelineBarrier2(cmd, &dep);
	}
	VkBufferImageCopy region{ .bufferOffset = 0, .bufferRowLength = 0, .bufferImageHeight = 0,
		.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageOffset = { 0, 0, 0 },
		.imageExtent = { referenceWidth, referenceHeight, 1 } };
	vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readbackBuffer.buffer, 1, &region);
	{
		VkImageMemoryBarrier2 barrier = nvvk::makeImageMemoryBarrier(
			{ .image = image, .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
			  .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } });
		const VkDependencyInfo dep{ .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier };
		vkCmdPipelineBarrier2(cmd, &dep);
	}
	statsPending = true;
	statsPendingFrame = static_cast<int>(Application::frameIndex);
}

void MSE::pollStats() {
	if (!statsPending)
		return;
	statsPending = false;
	if (referenceRgba.empty() || referenceWidth == 0 || referenceHeight == 0 || readbackBuffer.buffer == VK_NULL_HANDLE)
		return;

	VkDevice device = Application::app->getDevice();
	vkDeviceWaitIdle(device);

	const uint8_t* test = reinterpret_cast<const uint8_t*>(readbackBuffer.mapping);
	if (test == nullptr) {
		if (!warnedAllocation) {
			std::fprintf(stderr, "MSE: readback buffer is not mapped; skipping frame %d.\n", statsPendingFrame);
			std::fflush(stderr);
			warnedAllocation = true;
		}
		return;
	}
	const uint8_t* ref = referenceRgba.data();
	const size_t pixelCount = static_cast<size_t>(referenceWidth) * static_cast<size_t>(referenceHeight);
	double sumSrgb = 0.0;
	double sumLinear = 0.0;
	for (size_t p = 0; p < pixelCount; ++p) {
		for (int c = 0; c < 3; ++c) {
			const double r = static_cast<double>(ref[p * 4 + c]) / 255.0;
			const double t = static_cast<double>(test[p * 4 + c]) / 255.0;
			const double dSrgb = r - t;
			const double dLinear = srgbToLinear(r) - srgbToLinear(t);
			sumSrgb += dSrgb * dSrgb;
			sumLinear += dLinear * dLinear;
		}
	}
	const double norm = static_cast<double>(pixelCount) * 3.0;
	const double mseSrgb = sumSrgb / norm;
	const double mseLinear = sumLinear / norm;
	std::fprintf(stderr, "MSE: frame=%d mse_srgb=%.12g rmse_srgb=%.12g mse_linear=%.12g rmse_linear=%.12g\n",
		statsPendingFrame, mseSrgb, std::sqrt(mseSrgb), mseLinear, std::sqrt(mseLinear));
	std::fflush(stderr);
}
