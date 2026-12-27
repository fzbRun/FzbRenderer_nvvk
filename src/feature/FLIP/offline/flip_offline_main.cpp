//--------------------------------------------------------------------------------------------------
// Offline FLIP runner (E0 calibration / E1 metric driver).
//
//   flip_offline.exe --manifest jobs.txt --out-dir DIR [--ppd 67] [--no-srgb]
//
// Each manifest line is:   id|reference.png|test.png
//
// The runner boots the normal application (device, allocator, sampler pool and Slang compiler are
// initialized by FzbRenderer::Application::onAttach), loads each PNG pair, runs the real FLIP
// feature (the same FLIP.cpp + shaders the renderers use), reads the float error map back and
// writes:
//   <out>/<id>.f32              raw float32 FLIP map (row major, width*height)
//   <out>/<id>_error.pgm        8-bit grayscale error map (for figures / quick look)
//   <out>/<id>.histogram.csv    bucket_index,weighted_count (weighted count / megapixel)
//   <out>/flip_metrics.csv      one row per manifest entry (append-free: header written here)
//
// Pooling follows the official NVlabs/flip tool:
//   * mean / min / max: plain pixel statistics (src/cpp/tool/pooling.h update()).
//   * weighted median / quartiles: the *exact* data-based percentile the tool prints
//     (FLIPToolHelpers.h:342-344 -> pooling.h getPercentile(percent, bWeighted=true)).
//   * the histogram-interpolated variant (pooling.h getWeightedPercentile) is also written as
//     wmedian_hist/q25_hist/q75_hist for cross-checking; it is NOT what the official tool prints.
//--------------------------------------------------------------------------------------------------

#include <nvapp/application.hpp>
#include <nvvk/barriers.hpp>
#include <nvvk/context.hpp>
#include <nvvk/default_structs.hpp>

#include "common/Application/Application.h"
#include "common/Image/Image.h"
#include "feature/FLIP/FLIP.h"
#include "feature/FLIP/FLIPPooling.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace FzbRenderer;

namespace {

constexpr int kBuckets = 100;

struct Job
{
	std::string id;
	std::string reference;
	std::string test;
};

bool readResultMap(FLIP& flip, uint32_t width, uint32_t height, std::vector<float>& values)
{
	const VkExtent2D extent{ width, height };
	const VkDeviceSize byteSize = VkDeviceSize(width) * VkDeviceSize(height) * 16ull;

	nvvk::Buffer           readback{};
	VkBufferCreateInfo     bufferInfo{ .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                                   .size = byteSize,
	                                   .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                                   .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
	VmaAllocationCreateInfo allocInfo{ .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
	                                   .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST };
	if (Application::allocator.createBuffer(readback, bufferInfo, allocInfo) != VK_SUCCESS)
		return false;

	const VkImage image = flip.getResultImage().image;

	VkCommandBuffer cmd = Application::app->createTempCmdBuffer();
	{
		VkImageMemoryBarrier2 barrier = nvvk::makeImageMemoryBarrier(
			{ .image = image, .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			  .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } });
		const VkDependencyInfo dependency{ .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier };
		vkCmdPipelineBarrier2(cmd, &dependency);
	}

	VkBufferImageCopy region{ .bufferOffset = 0, .bufferRowLength = 0, .bufferImageHeight = 0,
	                          .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
	                          .imageOffset = { 0, 0, 0 }, .imageExtent = { extent.width, extent.height, 1 } };
	vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.buffer, 1, &region);

	{
		VkImageMemoryBarrier2 barrier = nvvk::makeImageMemoryBarrier(
			{ .image = image, .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
			  .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } });
		const VkDependencyInfo dependency{ .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier };
		vkCmdPipelineBarrier2(cmd, &dependency);
	}
	Application::app->submitAndWaitTempCmdBuffer(cmd);

	const float* pixels = reinterpret_cast<const float*>(readback.mapping);
	values.resize(size_t(width) * size_t(height));
	for (size_t i = 0; i < values.size(); ++i)
		values[i] = pixels[i * 4 + 0];   // R channel = FLIP value (evaluate() stores it in R and A)

	Application::allocator.destroyBuffer(readback);
	return true;
}

void writeFloatMap(const std::string& path, const std::vector<float>& values)
{
	std::ofstream file(path, std::ios::binary);
	file.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size() * sizeof(float)));
}

void writeGrayPgm(const std::string& path, uint32_t width, uint32_t height, const std::vector<float>& values)
{
	FILE* file = std::fopen(path.c_str(), "wb");
	if (file == nullptr)
		return;
	std::fprintf(file, "P5\n%u %u\n255\n", width, height);
	for (float value : values)
	{
		const unsigned char c = (unsigned char)std::lround(std::clamp(double(value), 0.0, 1.0) * 255.0);
		std::fputc(c, file);
	}
	std::fclose(file);
}

}   // namespace

#ifdef FLIP_OFFLINE_RUNNER
int main(int argc, char** argv)
{
	std::string manifestPath;
	std::string outDir = ".";
	// The official tool's default PPD is calculatePPD(0.7 m, 3840 px, 0.7 m) = 3840*pi/180 = 67.0206
	// (it prints "Pixels per degree: 67"). Using the exact value reproduces its 0.159693 mean.
	float       ppd = 3840.0f * 3.14159265358979f / 180.0f;
	bool        srgb = true;

	for (int i = 1; i < argc; ++i)
	{
		const std::string arg = argv[i];
		if (arg == "--manifest" && i + 1 < argc)
			manifestPath = argv[++i];
		else if (arg == "--out-dir" && i + 1 < argc)
			outDir = argv[++i];
		else if (arg == "--ppd" && i + 1 < argc)
			ppd = float(std::atof(argv[++i]));
		else if (arg == "--no-srgb")
			srgb = false;
		else
		{
			std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
			return 1;
		}
	}
	if (manifestPath.empty())
	{
		std::fprintf(stderr, "Usage: flip_offline --manifest <jobs.txt> --out-dir <dir> [--ppd 67] [--no-srgb]\n");
		return 1;
	}

	std::vector<Job> jobs;
	{
		std::ifstream manifest(manifestPath);
		std::string    line;
		while (std::getline(manifest, line))
		{
			if (line.empty() || line[0] == '#')
				continue;
			std::stringstream ss(line);
			Job               job;
			if (!std::getline(ss, job.id, '|') || !std::getline(ss, job.reference, '|') || !std::getline(ss, job.test, '|'))
			{
				std::fprintf(stderr, "Bad manifest line: %s\n", line.c_str());
				return 1;
			}
			jobs.push_back(job);
		}
	}
	if (jobs.empty())
	{
		std::fprintf(stderr, "Manifest has no jobs\n");
		return 1;
	}

	// Boot the normal application so the device, allocator, sampler pool and Slang compiler are set up.
	nvapp::ApplicationCreateInfo appInfo{};
	nvvk::Context                vkContext;
	auto                         rendererApp = std::make_shared<FzbRenderer::Application>(appInfo, vkContext);
	nvapp::Application           application;
	application.init(appInfo);
	application.addElement(rendererApp);   // calls onAttach(): device + scene + renderer init

	std::filesystem::create_directories(outDir);

	const std::string metricsPath = outDir + "/flip_metrics.csv";
	std::ofstream     metrics(metricsPath);
	metrics << std::fixed << std::setprecision(9);
	// Schema from FLIP-metric-audit.md 3.2. Fields the runner cannot know (scene/renderer/spp/
	// budget_ms/frames/tonemap) are left empty; the E1 driver fills them when it stitches runs.
	metrics << "run_id,scene,renderer,spp,budget_ms,frames,wmedian,mean,q25,q75,min,max,buckets,ppd,"
	           "reference_is_srgb,test_is_srgb,tonemap\n";

	std::vector<std::unique_ptr<Image>> keepAlive;

	for (const Job& job : jobs)
	{
		auto reference = std::make_unique<Image>("FLIPRef_" + job.id);
		auto test = std::make_unique<Image>("FLIPTest_" + job.id);
		std::filesystem::path referencePath = job.reference;
		std::filesystem::path testPath = job.test;
		// Upload as UNORM and let the FLIP preprocess shader do the sRGB->linear conversion
		// (referenceIsSRGB/testIsSRGB). Creating the images as *_SRGB would make the hardware
		// convert on read and the shader convert again -> double sRGB decode.
		if (reference->init(referencePath, nullptr, false) != VK_SUCCESS
		    || test->init(testPath, nullptr, false) != VK_SUCCESS)
		{
			std::fprintf(stderr, "FLIP offline: failed to load %s / %s\n", job.reference.c_str(), job.test.c_str());
			continue;
		}

		VkCommandBuffer uploadCmd = Application::app->createTempCmdBuffer();
		Application::stagingUploader.cmdUploadAppended(uploadCmd);
		Application::app->submitAndWaitTempCmdBuffer(uploadCmd);

		const uint32_t width = reference->image.extent.width;
		const uint32_t height = reference->image.extent.height;
		if (test->image.extent.width != width || test->image.extent.height != height)
		{
			std::fprintf(stderr, "FLIP offline: size mismatch for %s\n", job.id.c_str());
			continue;
		}

		FLIP flip;
		FLIPCreateInfo createInfo{
			.referenceImage = reference->image,
			.testImage = test->image,
			.pixelsPerDegree = ppd,
			.referenceIsSRGB = srgb,
			.testIsSRGB = srgb,
		};
		flip.init(createInfo);

		VkCommandBuffer cmd = Application::app->createTempCmdBuffer();
		flip.evaluate(cmd);
		Application::app->submitAndWaitTempCmdBuffer(cmd);

		std::vector<float> values;
		if (!readResultMap(flip, width, height, values))
		{
			std::fprintf(stderr, "FLIP offline: readback failed for %s\n", job.id.c_str());
			flip.clean();
			continue;
		}

		std::vector<size_t> histogram;
		FLIPStats           pooling = flipComputePooling(values, kBuckets, &histogram);

		writeFloatMap(outDir + "/" + job.id + ".f32", values);
		writeGrayPgm(outDir + "/" + job.id + "_error.pgm", width, height, values);

		{
			std::ofstream hist(outDir + "/" + job.id + ".histogram.csv");
			const double megapixels = double(width) * double(height) / (1024.0 * 1024.0);
			hist << "bucket_index,weighted_count\n";
			for (int bucket = 0; bucket < kBuckets; ++bucket)
			{
				const double weight = (double(bucket) + 0.5) / double(kBuckets);
				const double weighted = double(histogram[bucket]) * weight / megapixels;
				hist << bucket << "," << weighted << "\n";
			}
		}

		metrics << job.id << ",,,,,," // run_id, scene, renderer, spp, budget_ms, frames (5 empty)
		        << pooling.wmedian << "," << pooling.mean << "," << pooling.q25 << "," << pooling.q75 << ","
		        << pooling.minValue << "," << pooling.maxValue << "," << kBuckets << "," << ppd << ","
		        << (srgb ? 1 : 0) << "," << (srgb ? 1 : 0) << ",\n";
		metrics.flush();

		std::fprintf(stderr,
			"FLIP: wmedian=%.9f mean=%.9f q25=%.9f q75=%.9f min=%.9f max=%.9f id=%s\n",
			pooling.wmedian, pooling.mean, pooling.q25, pooling.q75, pooling.minValue, pooling.maxValue, job.id.c_str());
		std::fprintf(stderr,
			"FLIP: id=%s histogram-interpolated wmedian=%.9f q25=%.9f q75=%.9f buckets=%d out_of_range=%zu\n",
			job.id.c_str(), pooling.wmedianHist, pooling.q25Hist, pooling.q75Hist, kBuckets, pooling.outOfRange);
		std::fflush(stderr);

		flip.clean();
		keepAlive.push_back(std::move(reference));
		keepAlive.push_back(std::move(test));
	}

	metrics.close();
	std::fflush(stderr);
	std::_Exit(0);
}
#endif   // FLIP_OFFLINE_RUNNER
