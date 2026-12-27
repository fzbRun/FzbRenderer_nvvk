#pragma once

#include "./VRPGShaderio.h"
#include <glm/glm.hpp>
#include "renderer/PathTracingRenderer/hard/PathTracingRenderer.h"

#include <feature/ShadowMap/ShadowMap.h>
#include <feature/FLIP/FLIP.h>
#include "GeometryInjection/GeometryInjection.h"
#include "GeometryClustering/GeometryClustering.h"
#include "LightInjection/LightInjection.h"
#include "LightClustering/LightClustering.h"
#include "RIS/RIS.h"
#include "PathGuiding/PathGuiding.h"

#include <array>
#include <chrono>
#include <vector>

#ifndef FZBRENDERER_VRPG_2_H
#define FZBRENDERER_VRPG_2_H

namespace FzbRenderer {
struct VRPGSetting {
	int frameIndex = 0;
	int randomFrameIndex = 0;

	int spp = 1;
	int maxBounces = 4;
	int maxFrameCount = 1;		//frames the image is accumulated over (renderer maxFrames)

	bool staticScene = true;
	bool rebuildPerFrame = false;
	// E1 (§2.4): rebuild the geometry clustering (and therefore the light chain) every frame while
	// keeping the geometry injection cached. Default false = unchanged behaviour. Enabled with
	// VRPG_CLUSTERING_PER_FRAME=1.
	bool clusteringPerFrame = false;
	// RIS tables only depend on geometry/light/camera-independent data, so a static scene can
	// reuse them. risRandomRotateMatrix is the frozen bin rotation shared by RIS and PathGuiding.
	bool risChange = true;
	// Whether the outgoing direction bins are randomly rotated every frame (RIS and PathGuiding).
	bool rotateOutgoing = true;
	bool temporalBinRotation = false; // low-discrepancy per-cluster rotation over frames
	glm::mat3 risRandomRotateMatrix{ 1.0f };

	//GeometryInjection
	bool geometryChange = false;
	shaderio::int2 rasterVoxelizatioResolution;
	int voxelGridResolution;
	shaderio::float3 voxelGridStartPos;
	shaderio::float3 voxelSize;

	//GeometryClustering
	bool clusteringChange = false;
	// Distance adaptive clustering: the merge threshold is interpolated between the strict value
	// (near the camera) and clusteringThreshold (far away). Distances are ratios of the scene
	// diagonal so the settings do not have to be retuned per scene.
	bool  clusteringAdaptive = true;
	float clusteringThreshold = 0.75f;        // far / loose threshold
	float clusteringThresholdNear = 0.9f;     // near / strict threshold
	float clusteringNearDistanceRatio = 0.02f;
	float clusteringFarDistanceRatio = 0.35f;
	float clusteringRebuildEpsilonRatio = 0.02f;
	// Screen-space footprint limit (angular size, in degrees): a node may only stop splitting when
	// its angular size is below this value. Small near the camera => finer clusters; large far away
	// => coarser clusters. This is what actually makes the near/far difference visible (the
	// similarity score alone is mostly saturated close to 1).
	float clusteringNearMaxAngleDeg = 1.0f;
	float clusteringFarMaxAngleDeg = 30.0f;
	int geometryOctreeDepth;
	int geometryClusteringTopLayer = 3;

	//LightInjection
	bool lightChange = false;
	int spv_lightInjection = 32;		//spv: sample per voxel
	int bounces_lightInjection = 1;

	//LightClustering
	int lightOctreeDepth;

	//PathGuiding
	float jitterRadiusScale = 3.0f;
};
struct VRPGSource {
	AccelerationStructureManager* asManager;

	std::vector<nvvk::Buffer> VGBs;		//6 normal

	nvvk::Buffer globalInfoBuffer;

	std::vector<nvvk::Buffer> clusterDataBuffer_Octree;
	std::vector<nvvk::Buffer> clusterInfoBuffer_Octree;	//label_indivisible
	nvvk::Buffer clusterInfoBuffer_SVO;		//layerIndex, nodeIndex
	nvvk::Buffer nearbyClusterInfoBuffer;
	nvvk::Buffer clusterLabelGridBuffer; // per (normal, voxel): G cluster label + layer/node
	nvvk::Buffer sortedCandidateRangeBuffer; // per (cluster, candidate): sorted light-leaf ranges

	std::vector<nvvk::Buffer> lightNodeDataBuffer_Octree;

	// RIS candidate tables (written by RIS_VRPG, read by the path guiding pass)
	nvvk::Buffer clusterPairInfoBuffer;
	nvvk::Buffer candidatePoolInfoBuffer;
	nvvk::Buffer candidatePoolNodeInfoBuffer;
	nvvk::Buffer clusterPairHitInfoBuffer;
	nvvk::Buffer candidateSubTreeInfoBuffer;
	nvvk::Buffer candidateLeafNodeDataBuffer;
	nvvk::Buffer candidateSampleDataBuffer;
	nvvk::Buffer candidateSamplePrefixWSumBuffer;
};

class VRPGRenderer : public PathTracingRenderer {
public:
	VRPGRenderer() = default;
	~VRPGRenderer() = default;

	VRPGRenderer(pugi::xml_node& rendererNode);

	void init() override;
	void resize(VkCommandBuffer cmd, const VkExtent2D& size) override;
	void preRender() override;
	void uiRender() override;
	void updateDataPerFrame(VkCommandBuffer cmd) override;
	void render(VkCommandBuffer* cmd) override;
	void clean() override;


	static VRPGSetting setting;
	static VRPGSource source;
private:
	// Unified snapshot (E0): env > xml <saveFrame> > off; the PNG is written next to the exe.
	int xmlSaveFrame = -1;
	int resolvedSaveFrame = -1;
	int resolvedSaveFrame2 = -1;   // legacy VRPG_SAVE_FRAME2 (environment only)

	// ---- E0 GPU stage timing: one query pool, kStageTimingSlots boundaries per frame ----
	// 0 frame start (after updateDataPerFrame), 1 geo injection, 2 geo clustering,
	// 3 light injection, 4 light clustering, 5 RIS, 6 pathGuiding, 7 tonemap.
	static constexpr int kStageTimingSlots   = 8;
	static constexpr int kStageTimingWarmup  = 8;
	static constexpr int kStageTimingSamples = 310;
	VkQueryPool stageQueryPool = VK_NULL_HANDLE;
	bool        stageTimingEnabled = false;
	bool        stageTimingActive = false;
	bool        stageTimingDone = false;
	bool        stageTimingCpuFallback = false;
	double      stageTimestampPeriodNs = 0.0;
	uint32_t    stageTimestampValidBits = 0;
	int         stageTimingRecordFrames = 0;   // warmup + samples (+1 when the snapshot frame is inside)
	int         stageTimingCollectFrame = -1;  // frameIndex at which the pool is read back
	std::vector<uint64_t> stageTimingTicks;
	std::vector<double>   stageFrameCpuMs;
	void initStageTiming();
	void stageTimingStamp(VkCommandBuffer cmd, int slot);
	void collectStageTiming();

	std::shared_ptr<GeometryInjection_VRPG> geometryInjection;
	std::shared_ptr<GeometryClustering_VRPG> geometryClustering;
	std::shared_ptr<LightInjection_VRPG> lightInjection;
	std::shared_ptr<LightClustering_VRPG> lightClustering;
	std::shared_ptr<RIS_VRPG> ris;
	std::shared_ptr<PathGuiding_VRPG> pathGuiding;
};
}

#endif
