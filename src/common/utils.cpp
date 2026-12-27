/*
 * Copyright (c) 2024-2025, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-FileCopyrightText: Copyright (c) 2024-2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <nvvk/staging.hpp>
#include <nvvk/default_structs.hpp>
#include <nvvk/check_error.hpp>
#include <nvutils/timers.hpp>
#include <nvutils/file_operations.hpp>

#include <stb/stb_image.h>

#include "utils.hpp"
#include <cstdlib>
#include <common/Application/Application.h>

namespace nvsamples {

nvvk::Image loadAndCreateImage(VkCommandBuffer cmd, nvvk::StagingUploader& staging, VkDevice device, const std::filesystem::path& filename, bool sRgb)
{
  // Load the image from disk
  int            w, h, comp, req_comp{4};
  std::string    filenameUtf8 = nvutils::utf8FromPath(filename);
  const stbi_uc* data         = stbi_load(filenameUtf8.c_str(), &w, &h, &comp, req_comp);
  assert((data != nullptr) && "Could not load texture image!");

  // Define how to create the image
  VkImageCreateInfo imageInfo = DEFAULT_VkImageCreateInfo;
  imageInfo.format            = sRgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
  imageInfo.usage             = VK_IMAGE_USAGE_SAMPLED_BIT;
  imageInfo.extent            = {uint32_t(w), uint32_t(h), 1};

  nvvk::ResourceAllocator* allocator = staging.getResourceAllocator();

  // Use the VMA allocator to create the image
  const std::span dataSpan(data, w * h * req_comp);
  nvvk::Image     texture;
  NVVK_CHECK(allocator->createImage(texture, imageInfo, DEFAULT_VkImageViewCreateInfo));
  NVVK_CHECK(staging.appendImage(texture, dataSpan, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));

  return texture;
}

}  // namespace nvsamples

namespace FzbRenderer {
	glm::vec3 getRGBFromString(std::string str) {
		std::vector<float> float3_array(0);
		std::stringstream ss(str);
		std::string token;
		while (std::getline(ss, token, ',')) {
			float3_array.push_back(std::stof(token));
		}
		if (float3_array.size() == 1) return glm::vec3(float3_array[0]);
		return glm::vec3(float3_array[0], float3_array[1], float3_array[2]);
	}
	glm::mat4 getMat4FromString(std::string str) {
		std::vector<float> mat4_array;
		std::stringstream ss(str);
		std::string token;
		while (std::getline(ss, token, ' ')) {
			mat4_array.push_back(std::stof(token));
		}
		return glm::mat4(mat4_array[0], mat4_array[4], mat4_array[8], mat4_array[12],
			mat4_array[1], mat4_array[5], mat4_array[9], mat4_array[13],
			mat4_array[2], mat4_array[6], mat4_array[10], mat4_array[14],
			mat4_array[3], mat4_array[7], mat4_array[11], mat4_array[15]);
	}
	glm::vec2 getfloat2FromString(std::string str) {
		std::vector<float> float2_array;
		std::stringstream ss(str);
		std::string token;
		while (std::getline(ss, token, ' ')) {
			float2_array.push_back(std::stof(token));
		}
		return glm::vec2(float2_array[0], float2_array[1]);
	}
	glm::vec4 getRGBAFromString(std::string str) {
		std::vector<float> float4_array;
		std::stringstream ss(str);
		std::string token;
		while (std::getline(ss, token, ',')) {
			float4_array.push_back(std::stof(token));
		}
		if (float4_array.size() == 3) return glm::vec4(float4_array[0], float4_array[1], float4_array[2], 1.0f);
		return glm::vec4(float4_array[0], float4_array[1], float4_array[2], float4_array[3]);
	}

	void printfMat4(glm::mat4& matrix) {
		printf("TLAS transform:\n%f %f %f %f\n%f %f %f %f\n%f %f %f %f\n%f %f %f %f\n",
			matrix[0][0], matrix[0][1], matrix[0][2], matrix[0][3],
			matrix[1][0], matrix[1][1], matrix[1][2], matrix[1][3],
			matrix[2][0], matrix[2][1], matrix[2][2], matrix[2][3],
			matrix[3][0], matrix[3][1], matrix[3][2], matrix[3][3]
		);
	}

	float rand(uint32_t seed) {
		uint32_t state = seed * 747796405u + 2891336453u;
		uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
		uint32_t rand_bits = (word >> 22u) ^ word;

		// Ó³Éäµ½ [0, 1) ¸¡µãÊý
		float rand_01 = float(rand_bits) / 4294967296.0f; // 2^32
		return rand_01;
	}

	nvvk::Buffer createStagingBuffer(size_t bufferSize, size_t dataSize, const void* data) {
		nvvk::Buffer stagingBuffer;

		VmaAllocationCreateInfo allocInfo = {
			.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
			.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
			.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		};

		const VkBufferUsageFlags2CreateInfo bufferUsageFlags2CreateInfo{
			.sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO,
			.usage = VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT_KHR | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
		};

		const VkBufferCreateInfo bufferInfo{
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.pNext = &bufferUsageFlags2CreateInfo,
			.size = bufferSize,
			.usage = 0,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		};

		// Create a staging buffer
		Application::allocator.createBuffer(stagingBuffer, bufferInfo, allocInfo);
		NVVK_DBG_NAME(stagingBuffer.buffer);

		memcpy(stagingBuffer.mapping, data, dataSize);

		return stagingBuffer;
	}

	void GetMemoryWin32HandleKHR(VkMemoryGetWin32HandleInfoKHR* handleInfo, HANDLE* handle) {
		VkDevice device = FzbRenderer::Application::app->getDevice();
		auto func = (PFN_vkGetMemoryWin32HandleKHR)vkGetDeviceProcAddr(device, "vkGetMemoryWin32HandleKHR");
		if (func != nullptr) {
			func(device, handleInfo, handle);
		}
	}

	//----------------------------------------------------------------------------------------------
	// Screenshot / save-frame unification (E0, experiments-spec 2.2). Only affects *whether* and
	// *where* a frame is written; it never changes what is rendered.
	//----------------------------------------------------------------------------------------------
	namespace {
		bool readSaveFrameEnv(const char* name, int& value) {
			if (name == nullptr || name[0] == '\0') return false;
			const char* text = std::getenv(name);
			if (text == nullptr || text[0] == '\0') return false;
			value = std::atoi(text);
			return true;
		}
	}

	int resolveSaveFrame(int xmlSaveFrame, const char* rendererEnvVar) {
		int value = xmlSaveFrame;
		int envValue = 0;
		// renderer specific name first, then the generic one: FZB_SAVE_FRAME always wins.
		if (readSaveFrameEnv(rendererEnvVar, envValue)) value = envValue;
		if (readSaveFrameEnv("FZB_SAVE_FRAME", envValue)) value = envValue;
		if (value < -1) value = -1;
		if (value > MAX_FRAME) value = MAX_FRAME;
		return value;
	}

	bool shouldSaveFrame(int frameIndex, int resolvedFrame) {
		return resolvedFrame >= 0 && frameIndex == resolvedFrame;
	}

	std::string snapshotPath(const char* fileName) {
		return nvutils::getExecutablePath().replace_filename(fileName).string();
	}

	void saveToneMappedToFile(const std::string& path, VkImage image, VkExtent2D size) {
		if (Application::app == nullptr || image == VK_NULL_HANDLE) return;
		Application::app->saveImageToFile(image, size, path);
	}

	void requestExitAfterSnapshot() {
		const char* text = std::getenv("FZB_EXIT_AFTER_SAVE");
		if (text == nullptr || text[0] == '\0' || std::atoi(text) == 0) return;
		if (Application::app != nullptr) Application::app->close();
	}
}