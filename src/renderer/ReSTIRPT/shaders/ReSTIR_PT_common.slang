#ifndef RESTIR_PT_COMMON_SLANG
#define RESTIR_PT_COMMON_SLANG

// Shared helpers of the ReSTIR_PT passes (initial / temporal).  pathTracingCommon.slang must be
// included *first* by the entry-point file: it provides CallablePayload, getBSDF, RayQuery,
// orthonormalBasis, the XXH/RNG helpers and the set0/set1 bindings (TLAS at set 1 binding 0).
#include "renderer/ReSTIRPT/ReSTIR_PTShaderio.h"

[[vk::push_constant]] ConstantBuffer<ReSTIR_PTPushConstant, ScalarDataLayout> pushConst;

// Same luminance (Rec.709) the M0 initial pass used for p_hat = luminance(f).
float luminancePT(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

// Same construction as ReSTIR_GI2_common.slang traceSurface(): inline RayQuery with position fetch,
// textured material and the one sided emissive cosine gate.  Copied (not included) because GI2's
// header declares its own push constant / descriptor bindings.
bool traceSurfacePT(RayDesc ray, inout CallablePayload payload, out int materialIndex) {
    materialIndex = -1;
    if (any(isnan(ray.Direction))) return false;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(topLevelAS, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit();
    }
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return false;

    float2 barycentricCoords = q.CommittedTriangleBarycentrics();
    float4x3 worldToObject = q.CommittedWorldToObject4x3();
    float4x3 objectToWorld = q.CommittedObjectToWorld4x3();
    int instanceIndex = q.CommittedInstanceIndex();
    uint primitiveIndex = q.CommittedPrimitiveIndex();

    SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    Instance instance = sceneInfo.instances[instanceIndex];
    Mesh mesh = sceneInfo.meshes[instance.meshIndex];

    materialIndex = int(instance.materialIndex);
    payload.material = sceneInfo.materials[instance.materialIndex];

    const float3 barycentrics = float3(1.0 - barycentricCoords.x - barycentricCoords.y,
                                       barycentricCoords.x, barycentricCoords.y);
    float3 triPos[3] = q.CommittedGetIntersectionTriangleVertexPositions();
    const float3 localPosition = triPos[0] * barycentrics.x + triPos[1] * barycentrics.y + triPos[2] * barycentrics.z;
    payload.hitPos = float3(mul(float4(localPosition, 1.0), objectToWorld));

    const float3 edge1 = triPos[1] - triPos[0];
    const float3 edge2 = triPos[2] - triPos[0];
    const float3 geoNormal = normalize(cross(edge1, edge2));
    payload.hitNormal = normalize(mul(geoNormal, transpose(worldToObject)).xyz);

    float cosineON = dot(payload.hitNormal, -ray.Direction);
    if (cosineON <= 0.0f) payload.hitNormal = -payload.hitNormal;
    if (payload.material.type != MaterialType::Dielectric && payload.material.type != MaterialType::RoughDielectric)
        payload.material.emissive *= cosineON > 0.0f ? 1.0f : 0.0f;

    float3 tangent, bitangent;
    orthonormalBasis(payload.hitNormal, tangent, bitangent);
    payload.TBN = float3x3(tangent, bitangent, payload.hitNormal);

    if (payload.material.materialMapIndex.x >= 0 || payload.material.materialMapIndex.y >= 0
        || payload.material.materialMapIndex.z >= 0) {
        int3 indices = getTriangleIndices(mesh.dataBuffer, mesh.triMesh, primitiveIndex);
        float2 texCoords = getTriangleAttribute<float2>(mesh.dataBuffer, mesh.triMesh.texCoords, indices, barycentrics);
        texCoords.y = 1.0f - texCoords.y;
        getTextueData(payload, texCoords);
    }
    return true;
}

// Camera primary ray used by the temporal pass to rebuild the receiver x1 of this pixel.
// M1-B static control: temporal reuse runs pin the sub-pixel jitter to the pixel centre on every
// frame, so the receiver x1 is identical across frames -- the exact premise of the static self-pixel
// Talbot identity m_prev == c/(1+c).  (initialMain applies the same rule when temporalReuse != 0;
// with temporalReuse == 0 it keeps the M0 per-frame jitter, which is what gate B2 compares.)
RayDesc makeStaticPrimaryRayPT(uint2 threadIndex) {
    const SceneInfo* sceneInfo = pushConst.sceneInfoAddress;
    const float2 launchSize = float2(pushConst.screenWidth, pushConst.screenHeight);
    const float2 pixelCenter = float2(threadIndex) + float2(0.5f, 0.5f);
    const float2 clipCoords = pixelCenter / launchSize * 2.0 - 1.0;
    float4 viewCoords = mul(float4(clipCoords, 1.0, 1.0), sceneInfo[0].projInvMatrix);
    viewCoords /= viewCoords.w;

    RayDesc ray;
    ray.Origin = sceneInfo[0].cameraPosition;
    ray.Direction = normalize(mul(float4(normalize(viewCoords.xyz), 0.0), sceneInfo[0].viewInvMatrix).xyz);
    ray.TMin = 0.001f;
    ray.TMax = INFINITE;
    return ray;
}

#endif
