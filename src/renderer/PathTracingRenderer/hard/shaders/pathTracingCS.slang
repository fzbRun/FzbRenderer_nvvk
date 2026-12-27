// Optional PT NEE-off compute implementation using inline RayQuery (no RT pipeline/SBT/CallShader).
// Enabled by host env PT_CS_RAYQUERY=1; default PT RT path/shader is untouched.
#include "feature/PathTracing/shaders/pathTracingCommon.slang"

[[vk::push_constant]] ConstantBuffer<PathTracingPushConstant, ScalarDataLayout> pushConst;

// Directional-light helper: mirrors pathTracingShaders.slang rayClosestHitMain -> getDirectionalLight
// (origin offset 0.001, TMin 0.001, TMax infinite, any committed triangle blocks, signed cosine as
// used by the RT path), with the shadow query done by inline RayQuery.
void getDirectionalLightCS(inout CallablePayload payload, SceneInfo sceneInfo)
{
    payload.directionLightRadiance = float3(0.0f);
    payload.directionLightDir = float3(0.0f);

    bool isDielectric = payload.material.type == uint(MaterialType::Dielectric) ||
                        payload.material.type == uint(MaterialType::RoughDielectric);
    uint lightNum = min(sceneInfo.numLights, NEE_MAX_SAMPLE_NUM);
    for (int lightIndex = 0; lightIndex < lightNum; ++lightIndex)
    {
        Light light = sceneInfo.lights[lightIndex];
        if (light.type == uint(LightType::Direction))
        {
            float3 sampleDir = -light.direction;
            float cosine = dot(sampleDir, payload.hitNormal);
            if (!isDielectric && cosine <= 0.001f) continue;

            RayDesc tempRay;
            tempRay.Direction = normalize(sampleDir);
            tempRay.Origin = payload.hitPos + payload.hitNormal * 0.0001f;
            tempRay.TMin = 0.0001f;
            tempRay.TMax = INFINITE;
            HitTestPayload tempPayload;
            tempPayload.distance = MISS_DISTANCE;
            hitTestTraceRay(tempRay, tempPayload);
            if (tempPayload.distance != MISS_DISTANCE) continue;

            payload.directionLightDir = light.direction;
            payload.directionLightRadiance = light.color * light.intensity * cosine;
        }
    }
}

void inlineMaterialCS(inout CallablePayload payload)
{
    // Same material dispatch/order as BSDF_SAMPLE; no CallShader.
    if (payload.material.type == MaterialType::Diffuse) PopulateCallablePayload_DiffuseMaterial(payload);
    else if (payload.material.type == MaterialType::RoughConductor) PopulateCallablePayload_RoughConductorMaterial(payload);
    else if (payload.material.type == MaterialType::Conductor) PopulateCallablePayload_ConductorMaterial(payload);
    else if (payload.material.type == MaterialType::Dielectric) PopulateCallablePayload_DielectricMaterial(payload);
    else if (payload.material.type == MaterialType::RoughDielectric) PopulateCallablePayload_RoughDielectricMaterial(payload);
    else if (payload.material.type == MaterialType::RoughPlastic) PopulateCallablePayload_RoughPlasticMaterial(payload);
}

// Single closest-hit-or-miss step. Mirrors raygenMain's TraceRay + rayClosestHitMain/rayMissMain.
void traceRayCS(inout HitPayload payload, RayDesc ray, SceneInfo sceneInfo)
{
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(topLevelAS, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit();
    }

    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        const float2 bc = q.CommittedTriangleBarycentrics();
        const float3 barycentrics = float3(1.0f - bc.x - bc.y, bc.x, bc.y);
        const int instanceID = q.CommittedInstanceIndex();
        const uint primitiveID = q.CommittedPrimitiveIndex();
        const float4x3 worldToObject = q.CommittedWorldToObject4x3();
        const float4x3 objectToWorld = q.CommittedObjectToWorld4x3();

        Instance instance = sceneInfo.instances[instanceID];
        Mesh mesh = sceneInfo.meshes[instance.meshIndex];
        BSDFMaterial material = sceneInfo.materials[instance.materialIndex];

        // Same hit-state math as getHitStateWithPositionFetch, using the committed inline-hit
        // triangle vertices/transforms instead of the RT built-ins.
        float3 triPos[3] = q.CommittedGetIntersectionTriangleVertexPositions();
        const float3 localPosition = triPos[0] * barycentrics.x + triPos[1] * barycentrics.y + triPos[2] * barycentrics.z;
        const float3 hitPos = float3(mul(float4(localPosition, 1.0f), objectToWorld));
        const float3 edge1 = triPos[1] - triPos[0];
        const float3 edge2 = triPos[2] - triPos[0];
        const float3 geoNormal = normalize(cross(edge1, edge2));
        float3 hitNormal = normalize(mul(geoNormal, transpose(worldToObject)).xyz);
        const float cosineON = dot(hitNormal, -payload.rayDirection);
        if (cosineON < 0.0f) hitNormal = -hitNormal;

        if (material.type != MaterialType::Dielectric && material.type != MaterialType::RoughDielectric)
            material.emissive *= cosineON > 0.0f ? 1.0f : 0.0f;

        float3 tangent, bitangent;
        orthonormalBasis(hitNormal, tangent, bitangent);

        CallablePayload callablePayload;
        callablePayload.material = material;
        callablePayload.TBN = float3x3(tangent, bitangent, hitNormal);
        callablePayload.randomSeed = payload.randomSeed;
        callablePayload.bsdf = float3(0.0f);
        callablePayload.pdf = 1.0f;
        callablePayload.hitPos = hitPos;
        callablePayload.hitNormal = hitNormal;
        callablePayload.outgoing = -payload.rayDirection;
        callablePayload.isExt = payload.isExt;
        callablePayload.directionLightDir = float3(0.0f);
        callablePayload.directionLightRadiance = float3(0.0f);

        if (material.materialMapIndex.x >= 0 || material.materialMapIndex.y >= 0 || material.materialMapIndex.z >= 0)
        {
            int3 indices = getTriangleIndices(mesh.dataBuffer, mesh.triMesh, primitiveID);
            float2 texCoords = getTriangleAttribute<float2>(mesh.dataBuffer, mesh.triMesh.texCoords, indices, barycentrics);
            texCoords.y = 1.0f - texCoords.y;
            getTextueData(callablePayload, texCoords);
        }

        // Keep getDirectionalLight (direct light and its inline shadow query) in the CS path.
        getDirectionalLightCS(callablePayload, sceneInfo);
        inlineMaterialCS(callablePayload);

        payload.randomSeed = callablePayload.randomSeed;
        payload.radiance = (callablePayload.material.emissive + callablePayload.directionLightRadiance) * payload.bsdf_cosine / payload.pdf;
        payload.rayDirection = callablePayload.incidence;
        payload.rayOrigin = callablePayload.hitPos + 0.001f * payload.rayDirection;
        payload.bsdf_cosine *= callablePayload.bsdf * abs(dot(callablePayload.hitNormal, payload.rayDirection));
        payload.pdf *= callablePayload.pdf;
        payload.isExt = callablePayload.isExt;
        payload.bounceDepth++;
    }
    else
    {
        if (sceneInfo.useSky == 1)
        {
            float3 skyColor = evalSimpleSky(sceneInfo.skySimpleParam, ray.Direction);
            payload.radiance = skyColor * payload.bsdf_cosine / payload.pdf;
        }
        else payload.radiance = sceneInfo.backgroundColor * payload.bsdf_cosine / payload.pdf;
        payload.bounceDepth = MISS_DEPTH;
    }
}

[numthreads(8, 8, 1)]
[shader("compute")]
void raygenCSMain(uint2 threadIndex : SV_DispatchThreadID)
{
    uint2 screenSize;
    outImage.GetDimensions(screenSize.x, screenSize.y);
    if (threadIndex.x >= screenSize.x || threadIndex.y >= screenSize.y) return;

    const float2 launchID = float2(threadIndex);
    const float2 launchSize = float2(screenSize);
    SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];

    HitPayload payload;
    payload.randomSeed = xxhash32(uint3(threadIndex, pushConst.frameIndex));

    const uint rayFlags = 0;
    RayDesc ray;
    ray.TMin = 0.001;
    ray.TMax = INFINITE;

    float3 accumulatedRadiance = float3(0.0f);
    uint validSamples = 0;
    float RR = 0.8f;

    for (int sampleIndex = 0; sampleIndex < pushConst.spp; ++sampleIndex)
    {
        float3 sampleRadiance = float3(0.0f);
        float r1 = rand(payload.randomSeed);
        float r2 = rand(payload.randomSeed);
        float2 subpixel_jitter = pushConst.frameIndex == 0 && sampleIndex == 0 ? float2(0.5f, 0.5f) : float2(r1, r2);

        const float2 pixelCenter = launchID + subpixel_jitter;
        const float2 clipCoords = pixelCenter / launchSize * 2.0 - 1.0;
        float4 viewCoords = mul(float4(clipCoords, 1.0, 1.0), sceneInfo.projInvMatrix);
        viewCoords /= viewCoords.w;

        ray.Origin = sceneInfo.cameraPosition;
        ray.Direction = normalize(mul(float4(normalize(viewCoords.xyz), 0.0), sceneInfo.viewInvMatrix).xyz);

        payload.radiance = float3(0.0f);
        payload.bsdf_cosine = float3(1.0f);
        payload.pdf = 1.0f;
        payload.bounceDepth = 0;
        payload.rayOrigin = ray.Origin;
        payload.rayDirection = ray.Direction;
        payload.isExt = true;

        while (payload.bounceDepth < pushConst.maxDepth && (payload.bsdf_cosine.x + payload.bsdf_cosine.y + payload.bsdf_cosine.z > 0.0f))
        {
            traceRayCS(payload, ray, sceneInfo);
            sampleRadiance += payload.radiance;

            float randomNumber = rand(payload.randomSeed);
            if (randomNumber >= RR) break;
            payload.pdf *= RR;

            ray.Origin = payload.rayOrigin;
            ray.Direction = payload.rayDirection;
        }
        // Finite handling: never early-return (which left alpha=0 transparent holes).
        // Reject a non-finite sample, normalize by the number of valid samples, and always
        // write alpha=1, including the all-invalid and non-finite accumulated-frame cases.
        if (!any(isnan(sampleRadiance)) && !any(isinf(sampleRadiance)))
        {
            float3 nextAccum = accumulatedRadiance + sampleRadiance;
            if (!any(isnan(nextAccum)) && !any(isinf(nextAccum)))
            {
                accumulatedRadiance = nextAccum;
                validSamples++;
            }
        }
    }

    if (pushConst.maxFrameCount > 1 && pushConst.frameIndex > 0)
    {
        float3 old_color = outImage[int2(launchID)].xyz;
        if (validSamples == 0)
        {
            // Non-finite accumulated frame: skip the update but still write opaque alpha.
            outImage[int2(launchID)] = float4(old_color, 1.0f);
        }
        else
        {
            float3 sampleMean = accumulatedRadiance / float(validSamples);
            float a = 1.0f / float(pushConst.frameIndex + 1);
            outImage[int2(launchID)] = float4(lerp(old_color, sampleMean, a), 1.0f);
        }
    }
    else
    {
        float3 sampleMean = validSamples > 0 ? accumulatedRadiance / float(validSamples) : float3(0.0f);
        outImage[int2(launchID)] = float4(sampleMean, 1.0f);
    }
}
