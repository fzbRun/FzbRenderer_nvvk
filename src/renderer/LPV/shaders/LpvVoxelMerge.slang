#include "renderer/LPV/shaders/LPVCommon.slang"

//-----------------------------------------------------------------------------------------
// Pass 3: merge the per cascade volumes (GV component wise maximum, or the SSLLP voxel statistics)
//------------------------------------------------------------------------------------------
[numthreads(LPV_VOXEL_THREADGROUP, LPV_VOXEL_THREADGROUP, LPV_VOXEL_THREADGROUP)]
[shader("compute")] void lpvVoxelMergeMain(uint3 threadIndex : SV_DispatchThreadID){
    int resolution = LPV_GvResolution(pushConst.cascadeIndex);
    int3 cell = int3(threadIndex);
    if (!LPV_CellInside(cell, resolution)) return;

    int cascade = pushConst.cascadeIndex;
    if (pushConst.SSLLP == 0) {
        uint base = LPV_GvFloatIndex(cascade, cell, 0);
        for (int coefficient = 0; coefficient < LPV_GV_FLOATS; ++coefficient) {
            gvMerged[cascade][base + coefficient] = max(gvCamera[cascade][base + coefficient], gvRsm[cascade][base + coefficient]);
        }
    } else {
        int3 voxelIndex = cell;
        int voxelResolution = LPV_CascadeResolution(cascade);
        if (!LPV_CellInside(voxelIndex, voxelResolution)) return;
        int voxelIndexU = voxelIndex.x + voxelIndex.y * voxelResolution + voxelIndex.z * voxelResolution * voxelResolution;
        VoxelData_SSLLP voxelData = voxelData_SSLLP[cascade][voxelIndexU];
        VoxelData_SSLLP voxelData2 = voxelData2_SSLLP[cascade][voxelIndexU];
        voxelData.mean_WorldPos += voxelData2.mean_WorldPos;
        voxelData.mean2_WorldPos += voxelData2.mean2_WorldPos;
        voxelData.mean_normal += voxelData2.mean_normal;
        voxelData_SSLLP[cascade][voxelIndexU] = voxelData;
    }
}
