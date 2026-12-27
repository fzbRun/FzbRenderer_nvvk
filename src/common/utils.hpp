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


#pragma once

#include <filesystem>
#include <span>
#include <string>
#include <vector>
#include <random>

#include <nvutils/file_operations.hpp>
#include <vulkan/vulkan_core.h>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <nvvk/resources.hpp>
#include <nvvk/staging.hpp>

namespace nvsamples {

inline static VkShaderModuleCreateInfo getShaderModuleCreateInfo(const std::span<const uint32_t>& spirv)
{
  return VkShaderModuleCreateInfo{
      .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spirv.size_bytes(),
      .pCode    = spirv.data(),
  };
}

nvvk::Image loadAndCreateImage(VkCommandBuffer              cmd,
                               nvvk::StagingUploader&       staging,
                               VkDevice                     device,
                               const std::filesystem::path& filename,
                               bool                         sRgb = true);

}  // namespace nvsamples

namespace FzbRenderer {
    glm::vec3 getRGBFromString(std::string str);
    glm::mat4 getMat4FromString(std::string str);
    glm::vec2 getfloat2FromString(std::string str);
    glm::vec4 getRGBAFromString(std::string str);

    void printfMat4(glm::mat4* matrix);
    float rand(uint32_t seed);

    // ---- Screenshot / save-frame unification (E0, experiments-spec 2.2) ----
    // Priority: FZB_SAVE_FRAME (generic) > rendererEnvVar (e.g. "VRPG_SAVE_FRAME") > xmlSaveFrame.
    // Returns -1 when no snapshot is requested. Values are clamped to [-1, MAX_FRAME].
    int  resolveSaveFrame(int xmlSaveFrame, const char* rendererEnvVar);
    bool shouldSaveFrame(int frameIndex, int resolvedFrame);
    // Absolute path next to the executable, so every renderer writes into the same directory.
    std::string snapshotPath(const char* fileName);
    // One PNG writer shared by the renderers (the image is already tonemapped).
    void saveToneMappedToFile(const std::string& path, VkImage image, VkExtent2D size);
    // FZB_EXIT_AFTER_SAVE=1: close the application right after a snapshot was written (graceful
    // shutdown for the experiment runs instead of terminating the process from outside).
    void requestExitAfterSnapshot();
    
    nvvk::Buffer createStagingBuffer(size_t bufferSize, size_t dataSize, const void* data);
    void GetMemoryWin32HandleKHR(VkMemoryGetWin32HandleInfoKHR* handleInfo, HANDLE* handle);

    inline std::mt19937& engine() {
        static thread_local std::mt19937 gen(std::random_device{}());
        return gen;
    }

    inline glm::mat3 randomRotationMatrix() {
        auto& rng = engine();
        // 生成四个独立的标准正态分布随机数
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        glm::quat q(gauss(rng), gauss(rng), gauss(rng), gauss(rng));
        // 归一化得到均匀分布在 SO(3) 上的四元数
        q = glm::normalize(q);
        return glm::mat3_cast(q);
    }
}