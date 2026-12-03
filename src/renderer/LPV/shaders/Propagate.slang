#include "renderer/LPV/shaders/LPVCommon.slang"

//---------------------------------------------------------------------------------
int3 LPV_FaceAxis(int face) {
    static const int3 a[6] = {
        int3(1, 0, 0),  int3(-1, 0, 0),
        int3(0, 1, 0), int3(0, -1, 0),
        int3(0, 0, 1),  int3(0, 0, -1)
    };
    return a[uint(face) < 6u ? face : 5];
}

float3 getBlockProb_Uniform(float3 mean, float3 Var, float3 pos, float3 dir){
    const float eps = 1e-6f;

    float3 d = sqrt(max(3.0f * Var, 0.0f));
    float3 a = mean - d;
    float3 b = mean + d;
    float3 width = max(b - a, eps); // 2*d, avoid division by zero

    // Continuous uniform distribution: P(X < pos)
    float3 F = saturate((pos - a) / width);

    // Degenerate case Var == 0: P(X < pos) and P(X > pos)
    float3 lessDeg = (pos > mean) ? 1.0f : 0.0f;
    float3 greaterDeg = (pos < mean) ? 1.0f : 0.0f;

    // Get P(X < pos) and P(X > pos) separately
    float3 less = (Var > 0.0f) ? F : lessDeg;
    float3 greater = (Var > 0.0f) ? (1.0f - F) : greaterDeg;

    // Select based on direction
    float3 isNeg = (float3)(dir < 0.0f);
    float3 isPos = (float3)(dir > 0.0f);

    // dir < 0: use P(X < pos); dir > 0: use P(X > pos); dir == 0: return 0
    float3 prob = isNeg * less + isPos * greater;

    return prob;
}
float GetAttenuation_SSLLP(float3 dir, float3 pos) {
    int cascade = pushConst.cascadeIndex;
    float3 gridStartPos = LPV_CascadeOrigin(cascade);
    float cellSize = LPV_CascadeCellSize(cascade);
    int3 voxelIndex = int3((pos - gridStartPos) / cellSize);
    float3 voxelCenterPos = gridStartPos + (float3(voxelIndex) + 0.5f) * cellSize;

    int voxelResolution = LPV_CascadeResolution(cascade);
    int voxelIndexU = voxelIndex.x + voxelIndex.y * voxelResolution + voxelIndex.z * voxelResolution * voxelResolution;
    VoxelData_SSLLP voxelData = voxelData_SSLLP[cascade][voxelIndexU];
    if (voxelData.mean_WorldPos.w == 0.0f) return 1.0f;

    float3 meanPos = voxelData.mean_WorldPos.xyz / voxelData.mean_WorldPos.w;
    float3 mean2Pos = voxelData.mean2_WorldPos.xyz / voxelData.mean2_WorldPos.w;
    float3 varPos = max(mean2Pos - meanPos * meanPos, 0.0f);

    float3 pos = pushConst.iteration == 0 ? meanPos + dir * 0.1f * cellSize : voxelCenterPos;

    float3 d = pos - meanPos.xyz;
    float3 blockProb = saturate(varPos / (varPos + d * d + 1e-6f));

    float3 symbol = (pos - meanPos) * dir;
    blockProb = sign(symbol) * blockProb + sign(-symbol) * (1.0f - blockProb) + (1.0f - abs(sign(symbol))) * 0.5f;
    {
        // if (pushConst.frameIndex == 50 && voxelIndex.x == 7 && voxelIndex.y == 13 && voxelIndex.z == 5) {
        //    float3 absDir = abs(dir);
        //    int3 neighbour = int3(sign(absDir - max(absDir.x, max(absDir.y, absDir.z))) + 1.0f);
        //    int3 face = sign(dir);
        //
        //    printf("neighbour: %d %d %d, face: %d %d %d\n mean: %f %f %f, mean2: %f %f %f, var: %f %f %f\n pos: %f %f %f blockProb: %f %f %f\n",
        //        neighbour.x, neighbour.y, neighbour.z,
        //        face.x, face.y, face.z,
        //        mean_worldPos.x, mean_worldPos.y, mean_worldPos.z,
        //        mean2_worldPos.x, mean2_worldPos.y, mean2_worldPos.z,
        //        var_worldPos.x, var_worldPos.y, var_worldPos.z,
        //        pos.x, pos.y, pos.z,
        //        blockProb.x, blockProb.y, blockProb.z,
        //    );
        //}
    }

    float attenuation = saturate(1.0f - dot(blockProb, 1.0f));

    //voxelIndex += sign(dir);
    //blockProb = getBlockProb_SSLLP(voxelIndex, offsetPos, dir);
    //attenuation *= saturate(1.0f - dot(blockProb, dir));
    
    return attenuation;
}
float GetAttenuation_GvSH(float4 blockingSH, float3 dir, float3 pos) {
    float blockProb1 = saturate(dot(blockingSH, LPV_SH_Basis(-dir)));
    float blockProb2 = pushConst.occTwoFace == 1 ? saturate(dot(blockingSH, LPV_SH_Basis(dir))) : 0.0f;
    float attenuation = 1.0 - blockProb1 - blockProb2;
    return attenuation;
}

[numthreads(LPV_VOXEL_THREADGROUP, LPV_VOXEL_THREADGROUP, LPV_VOXEL_THREADGROUP)]
[shader("compute")] void lpvPropagateMain(uint3 threadIndex: SV_DispatchThreadID){
    int resolution = LPV_CascadeResolution(pushConst.cascadeIndex);
    int3 cell = int3(threadIndex);
    if (!LPV_CellInside(cell, resolution)) return;

    int cascade = pushConst.cascadeIndex;
    int iteration = pushConst.iteration;
    int readVolume = iteration & 1;
    int writeVolume = 1 - readVolume;

    float cellSize = LPV_CascadeCellSize(cascade);
    bool useOcclusion = (pushConst.flags & LPVFlags::eLPVFlagOcclusion) != 0;

    float3 cellCenter = LPV_CellCenter(cascade, cell);
    LPVSH result = LPV_MakeSH(float4(0.0, 0.0, 0.0, 0.0), float4(0.0, 0.0, 0.0, 0.0), float4(0.0, 0.0, 0.0, 0.0));
    for (int offset = 0; offset < 6; ++offset) {
        int3 offset3 = LPV_FaceAxis(offset);
        int3 neighbour = cell - offset3;
        if (!LPV_CellInside(neighbour, resolution)) continue;

        float4 neighbourR = LPV_LoadVolumeSH(readVolume, cascade, neighbour, 0);
        float4 neighbourG = LPV_LoadVolumeSH(readVolume, cascade, neighbour, 1);
        float4 neighbourB = LPV_LoadVolumeSH(readVolume, cascade, neighbour, 2);

        float3 neighbourCenter = cellCenter - offset3 * cellSize;

        float4 blocking = 0.0f;
        if (useOcclusion && pushConst.SSLLP == 0) {
            float3 faceCenter = cellCenter - 0.5 * cellSize * offset3;
            int3 voxelIndex = int3((faceCenter - LPV_GvOrigin(cascade)) / cellSize);
            if (LPV_CellInside(voxelIndex, LPV_GvResolution(cascade)))
                blocking = LPV_LoadGvMerged(cascade, voxelIndex);
        }

        for (int face = 0; face < 6; ++face) {
            if (offset == face) continue;

            int3 axis = LPV_FaceAxis(face);
            float3 faceNormal = float3(axis.x, axis.y, axis.z);
            float3 faceCenter = cellCenter - 0.5 * cellSize * faceNormal;

            float3 propagateDir = normalize(faceCenter - neighbourCenter);

            float attenuation = pushConst.SSLLP == 0 ? (useOcclusion ? GetAttenuation_GvSH(blocking, propagateDir, faceCenter) : 1.0f) : 
                GetAttenuation_SSLLP(propagateDir, neighbourCenter);
            //float attenuation = useOcclusion ? GetAttenuation_GvSH(blocking, propagateDir, faceCenter) : 1.0f;

            float4 basisValue = LPV_SH_Basis(propagateDir);
            float intensityR = max(0.0, dot(neighbourR, basisValue));
            float intensityG = max(0.0, dot(neighbourG, basisValue));
            float intensityB = max(0.0, dot(neighbourB, basisValue));

            float4 lobe = LPV_SH_Lobe(-faceNormal);
            float solidAngle = (offset / 2 == face / 2) ? LPV_DIRECT_FACE_SOLID_ANGLE : LPV_SIDE_FACE_SOLID_ANGLE;
            float scale = solidAngle * LPV_INV_PI * attenuation;
            result.r += (scale * intensityR) * lobe;
            result.g += (scale * intensityG) * lobe;
            result.b += (scale * intensityB) * lobe;
        }
    }

    LPV_StoreVolumeSH(writeVolume, cascade, cell, result);
    LPV_AddAccumSH(cascade, cell, result);

    if (pushConst.frameIndex == 0) {
        if (cell.x == 5 && cell.y == 12 && cell.z == 5) {
            printf("iteration: %d, result: %f %f %f\n", pushConst.iteration, result.r.x, result.r.y, result.r.z);
        }
    }
}