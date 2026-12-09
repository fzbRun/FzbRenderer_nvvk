#ifndef RESTIR_PT_INITIAL_SLANG
#define RESTIR_PT_INITIAL_SLANG

// M0 initial pass: one canonical path sample per pixel.
//   primary ray -> x1 -> one BSDF-sampled direction -> x2.
// Pure BSDF sampling, no NEE, no environment / sky term (M0 gate):
//   * x2 on an emissive body: f = bsdf * cos(x1) * emissive(x2), pHat = luminance(f),
//     p_source = p_bsdf(sampled direction) in solid angle -- NEVER multiplied by cos/r^2.
//   * primary ray hits an emissive body: f = emissive (camera segment, p_source = 1), so
//     mode0 and mode1 agree exactly for those pixels.
//   * anything else (ordinary hit with a non-emissive x2, or a miss): f = 0.
// The reservoir stores f undivided; shade divides by p_source (mode 0) or by weightSum/pHat (mode 1).
#include "feature/PathTracing/shaders/pathTracingCommon.slang"
#include "renderer/ReSTIRPT/ReSTIR_PTShaderio.h"

[[vk::push_constant]] ConstantBuffer<ReSTIR_PTPushConstant, ScalarDataLayout> pushConst;
// set 1: binding 0 is the TLAS declared by pathTracingCommon (hardcoded there), binding 1 is ours.
[[vk::binding(ReSTIR_PTSet1BindingPoints::eReservoir_ReSTIR_PT, 1)]] RWStructuredBuffer<PTReservoir, ScalarDataLayout> reservoirBuffer;

float luminanceM0(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

// Same construction as ReSTIR_GI2_common.slang traceSurface(): inline RayQuery with position fetch,
// textured material, and the emissive cosine gate.  Copied rather than included because GI2's header
// declares its own push constant and descriptor bindings.
bool traceSurfaceM0(RayDesc ray, inout CallablePayload payload, out int materialIndex) {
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

[numthreads(ReSTIR_PT_GroupSize, ReSTIR_PT_GroupSize, 1)]
[shader("compute")]
void initialMain(uint2 threadIndex : SV_DispatchThreadID) {
    if (threadIndex.x >= uint(pushConst.screenWidth) || threadIndex.y >= uint(pushConst.screenHeight))
        return;

    const uint index = threadIndex.y * uint(pushConst.screenWidth) + threadIndex.x;
    const SceneInfo* sceneInfo = pushConst.sceneInfoAddress;

    // hitCount is a cross-frame counter (dump only, never imaged), so read the previous value before
    // overwriting the row.  The device buffer is not cleared on creation: frameIndex 0 initialises it.
    PTReservoir outRes;
    outRes.radiance = float3(0.0f);
    outRes.pHat = 0.0f;
    outRes.weightSum = 0.0f;
    outRes.M = 1.0f;
    outRes.hitCount = pushConst.frameIndex > 0 ? reservoirBuffer[index].hitCount : 0u;
    outRes.rngState = 0u;
    outRes.pSource = 0.0f;
    outRes.matIdx = -1;
    outRes.hitPos = float3(0.0f);
    outRes.pad = 0.0f;

    // Same seed / jitter rule as the base path tracer raygen:
    // seed = xxhash32(pixel, frameIndex); jitter = 0.5 on frame 0 else two rand() draws.
    uint seed = xxhash32(uint3(uint2(threadIndex.xy), uint(pushConst.frameIndex)));
    float r1 = rand(seed);
    float r2 = rand(seed);
    float2 subpixelJitter = pushConst.frameIndex == 0 ? float2(0.5f, 0.5f) : float2(r1, r2);
    outRes.rngState = seed;

    const float2 launchSize = float2(pushConst.screenWidth, pushConst.screenHeight);
    const float2 pixelCenter = float2(threadIndex) + subpixelJitter;
    const float2 clipCoords = pixelCenter / launchSize * 2.0 - 1.0;
    float4 viewCoords = mul(float4(clipCoords, 1.0, 1.0), sceneInfo[0].projInvMatrix);
    viewCoords /= viewCoords.w;

    RayDesc primaryRay;
    primaryRay.Origin = sceneInfo[0].cameraPosition;
    primaryRay.Direction = normalize(mul(float4(normalize(viewCoords.xyz), 0.0), sceneInfo[0].viewInvMatrix).xyz);
    primaryRay.TMin = 0.001f;
    primaryRay.TMax = INFINITE;

    CallablePayload surface;
    surface.randomSeed = seed;
    surface.outgoing = -primaryRay.Direction;
    surface.isExt = true;
    int x1MatIdx = -1;
    if (!traceSurfaceM0(primaryRay, surface, x1MatIdx)) {
        reservoirBuffer[index] = outRes;  // camera ray missed: M0 has no environment term
        return;
    }

    outRes.matIdx = x1MatIdx;
    outRes.hitPos = surface.hitPos;
    outRes.rngState = surface.randomSeed;

    // Camera sees an emitter: camera segment pdf = 1, so f = emissive and weightSum = pHat keeps
    // mode0 == mode1 exactly for these pixels.
    if (any(surface.material.emissive > float3(0.0f))) {
        outRes.radiance = surface.material.emissive;
        outRes.pHat = luminanceM0(outRes.radiance);
        outRes.pSource = 1.0f;
        outRes.weightSum = outRes.pHat;
        reservoirBuffer[index] = outRes;
        return;
    }

    // x1: sample one BSDF direction (cosine hemisphere / GGX / mirror, per material type).
    BSDF_SAMPLE(surface);
    outRes.rngState = surface.randomSeed;
    const float3 sampledDir = normalize(surface.incidence);
    if (!(surface.pdf > 0.0f) || any(isnan(sampledDir)) || any(isinf(sampledDir))) {
        reservoirBuffer[index] = outRes;
        return;
    }
    outRes.pSource = surface.pdf;

    RayDesc bsdfRay;
    bsdfRay.Origin = surface.hitPos + 0.001f * sampledDir;
    bsdfRay.Direction = sampledDir;
    bsdfRay.TMin = 0.001f;
    bsdfRay.TMax = INFINITE;

    CallablePayload hit2;
    hit2.randomSeed = surface.randomSeed;
    hit2.outgoing = -sampledDir;
    hit2.isExt = true;
    int x2MatIdx = -1;
    if (!traceSurfaceM0(bsdfRay, hit2, x2MatIdx)) {
        reservoirBuffer[index] = outRes;  // miss: M0 has no sky / environment term
        return;
    }
    if (any(hit2.material.emissive > float3(0.0f))) {
        const float cosX1 = abs(dot(surface.hitNormal, sampledDir));
        outRes.radiance = surface.bsdf * cosX1 * hit2.material.emissive;
        outRes.pHat = luminanceM0(outRes.radiance);
        outRes.weightSum = outRes.pHat > 0.0f ? outRes.pHat / surface.pdf : 0.0f;
        outRes.hitCount += 1u;  // counted only when the canonical BSDF ray hits an emissive body
    }
    reservoirBuffer[index] = outRes;
}

#endif
