#define NEE
#include "feature/PathTracing/shaders/pathTracingCommon.slang"

[[vk::push_constant]]                           ConstantBuffer<PathTracingPushConstant, ScalarDataLayout> pushConst;

struct NEEHitPayload {
    uint randomSeed;

    float3 radiance_emissive;
    float3 radiance_directLightSample;
    float pdf_bsdfSample;

    float3 bsdf_cosine;

    bool isExt;
    bool scatterIsDelta;

    float3 rayOrigin;
    float3 rayDirection;

    uint bounceDepth;
}

//-------------------------------------------------Ö÷Shader-------------------------------------------------
[shader("raygeneration")]
void raygenMain()
{
    float2 launchID   = (float2)DispatchRaysIndex().xy;
    float2 launchSize = (float2)DispatchRaysDimensions().xy;

    SceneInfo* sceneInfo = pushConst.sceneInfoAddress;

    uint seed = xxhash32(uint3(uint2(launchID.xy), pushConst.frameIndex));
    float r1 = rand(seed);
    float r2 = rand(seed);
    float2 subpixel_jitter = pushConst.frameIndex == 0 ? float2(0.5f, 0.5f) : float2(r1, r2);

    const uint rayFlags = 0;    //RAY_FLAG_CULL_BACK_FACING_TRIANGLES;
    const float2 pixelCenter = launchID + subpixel_jitter;
    const float2 clipCoords = pixelCenter / launchSize * 2.0 - 1.0;
    float4 viewCoords = mul(float4(clipCoords, 1.0, 1.0), sceneInfo.projInvMatrix);
    viewCoords /= viewCoords.w;

    RayDesc ray;
    ray.Origin = sceneInfo.cameraPosition; // mul(float4(0.0, 0.0, 0.0, 1.0), sceneInfo.viewInvMatrix).xyz;
    ray.Direction =  normalize(mul(float4(normalize(viewCoords.xyz), 0.0), sceneInfo.viewInvMatrix).xyz);
    ray.TMin = 0.001;
    ray.TMax = INFINITE;

    // Initial state
    NEEHitPayload payload;
    payload.randomSeed = seed;
    payload.radiance_emissive = float3(0, 0, 0);
    payload.radiance_directLightSample = float3(0, 0, 0);
    payload.pdf_bsdfSample  = 1.0f;
    payload.bsdf_cosine = float3(1.0f);
    payload.isExt = true;
    payload.scatterIsDelta = false;
    payload.rayOrigin = ray.Origin;
    payload.rayDirection = ray.Direction;
    payload.bounceDepth = 0;

    float3 accumulatedRadiance = float3(0, 0, 0);
    float RR = 0.8f;
    float RRPdf = 1.0f;

    float weight_bsdf = 1.0f;
    float pdf_bsdfSample = 1.0f;
    uint lightNum = min(sceneInfo.numLights, NEE_MAX_SAMPLE_NUM);
    while (payload.bounceDepth < pushConst.maxDepth && (payload.bsdf_cosine.x + payload.bsdf_cosine.y + payload.bsdf_cosine.z > 0.0f))
    {
        // MIS weights below describe the segment ending at the hit we are about to take.
        // Keep the pre-trace ray: the light pdf must be evaluated at the previous vertex,
        // for the incoming direction, not on the hit point (which is on the light).
        const float3 prevOrigin = ray.Origin;
        const float3 prevDir    = ray.Direction;
        const bool   prevScatterIsDelta = payload.scatterIsDelta;

        #ifdef PathTracingMotionBlur
        TraceMotionRay(topLevelAS, rayFlags, 0xff, 0, 0, 0, ray, pushConst.time, payload);
        #else
        TraceRay(topLevelAS, rayFlags, 0xff, 0, 0, 0, ray, payload);
        #endif

        ray.Origin = payload.rayOrigin;
        ray.Direction = payload.rayDirection;

        if (payload.bounceDepth == MISS_DEPTH) {
            // The environment/background has no light-sampling strategy of its own:
            // the last segment still needs its 1/pdf factor (camera segment has pdf 1).
            weight_bsdf /= (pdf_bsdfSample + 0.0001f);
        }
        else if (payload.bounceDepth > 1) { // except first bounce
            float pdf_directLightSample = 0.0f;
            // A delta BSDF cannot be hit by light sampling: there is no MIS competitor
            // for the incoming segment, so only the BSDF pdf belongs in the denominator.
            if (!prevScatterIsDelta) {
                for (int i = 0; i < lightNum; ++i) {
                    Light light = sceneInfo.lights[i];
                    // The hit point being on the light means that light sampling at the
                    // previous vertex could have generated this incoming segment.
                    if (!isPosInDirectionLight(payload.rayOrigin, light)) continue;
                    pdf_directLightSample = getPdf_directionLightSample(prevOrigin, prevDir, light);
                    break; // bsdf sample only in one direct light, other lights pdf is 0
                }
            }
            weight_bsdf /= (pdf_bsdfSample + pdf_directLightSample + 0.0001f);
        }

        pdf_bsdfSample = payload.pdf_bsdfSample;
        accumulatedRadiance += (payload.radiance_emissive + payload.radiance_directLightSample) * weight_bsdf / RRPdf;

        float randomNumber = rand(payload.randomSeed);
        if (randomNumber >= RR) break;
        RRPdf *= RR;
    }
    //accumulatedRadiance = accumulatedRadiance - payload.radiance_directLightSample * weight_bsdf / RRPdf;

    if (any(isnan(accumulatedRadiance)) || any(isinf(accumulatedRadiance))) return;
    // When the maximum frame rate is reached, the original image will decay by ((maxframe-1)/maxframe)^k < 1, and the final image will turn black
    if (pushConst.maxFrameCount > 1 && pushConst.frameIndex > 0)
    {
        float a = 1.0f / float(pushConst.frameIndex + 1);
        float3 old_color = outImage[int2(launchID)].xyz;
        outImage[int2(launchID)] = float4(lerp(old_color, accumulatedRadiance, a), 1.0f);
    }
    else outImage[int2(launchID)] = float4(accumulatedRadiance, 1.0f);
}

[shader("closesthit")]
void rayClosestHitMain(inout NEEHitPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    float3 barycentrics = float3(1 - attr.barycentrics.x - attr.barycentrics.y, attr.barycentrics.x, attr.barycentrics.y);
    uint   instanceID   = InstanceIndex();
    uint   meshID       = InstanceID();
    uint   triID        = PrimitiveIndex();

    SceneInfo         sceneInfo = pushConst.sceneInfoAddress[0];
    Instance          instance  = sceneInfo.instances[instanceID];
    Mesh              mesh      = sceneInfo.meshes[instance.meshIndex];
    BSDFMaterial material  = sceneInfo.materials[instance.materialIndex];

    HitState hitState = getHitStateWithPositionFetch(barycentrics, payload.rayDirection);

    if (material.type != MaterialType::Dielectric && material.type != MaterialType::RoughDielectric)
        material.emissive *= hitState.cosineON > 0.0f ? 1.0f : 0.0f;

    CallablePayload callablePayload;
    callablePayload.material = material;
    callablePayload.TBN = hitState.TBN;
    callablePayload.randomSeed = payload.randomSeed;
    callablePayload.bsdf = float3(0.0f);
    callablePayload.pdf = 1.0f;
    callablePayload.hitPos = hitState.pos;
    callablePayload.hitNormal = hitState.normal;
    callablePayload.outgoing = -payload.rayDirection;
    callablePayload.isExt = payload.isExt;

    if (material.materialMapIndex.x >= 0 || material.materialMapIndex.y >= 0 || material.materialMapIndex.z >= 0) {
        int3 indices = getTriangleIndices(mesh.dataBuffer, mesh.triMesh, triID);
        float2 texCoords = getTriangleAttribute<float2>(mesh.dataBuffer, mesh.triMesh.texCoords, indices, barycentrics);
        texCoords.y = 1.0f - texCoords.y;
        getTextueData(callablePayload, texCoords);
    }

    callablePayload.radianceSum_nee = float3(0.0f);
    if (pushConst.HitTestShaderIndex > 0) initNEE(callablePayload, pushConst.sceneInfoAddress[0], pushConst.HitTestShaderIndex, pushConst.time);

    CallShader<CallablePayload>(uint(material.type), callablePayload);

    payload.randomSeed = callablePayload.randomSeed;

    payload.radiance_emissive = material.emissive * payload.bsdf_cosine;
    payload.radiance_directLightSample = callablePayload.radianceSum_nee * payload.bsdf_cosine;

    payload.pdf_bsdfSample = callablePayload.pdf;

    payload.rayDirection = callablePayload.incidence;
    payload.rayOrigin = hitState.pos + payload.rayDirection * 0.001f;
    payload.bsdf_cosine *= callablePayload.bsdf * abs(dot(hitState.normal, payload.rayDirection));;
    payload.isExt = callablePayload.isExt;
    payload.scatterIsDelta = (material.type == MaterialType::Conductor || material.type == MaterialType::Dielectric);

    payload.bounceDepth++;
}

[shader("miss")]
void rayMissMain(inout NEEHitPayload payload)
{
    SceneInfo* sceneInfo = pushConst.sceneInfoAddress;
    if (sceneInfo.useSky == 1)
    {
        float3 skyColor = evalSimpleSky(sceneInfo.skySimpleParam, WorldRayDirection());
        payload.radiance_emissive += skyColor * payload.bsdf_cosine;
    }
    else payload.radiance_emissive += sceneInfo.backgroundColor * payload.bsdf_cosine;

    payload.radiance_directLightSample = float3(0.0f);
    payload.bounceDepth = MISS_DEPTH; // Stop
}

//-------------------------------------------------callableShader--------------------------------------------------
[shader("callable")]
void diffuseMaterialMain(inout CallablePayload payload) {
    PopulateCallablePayload_DiffuseMaterial(payload);

    if (pushConst.HitTestShaderIndex > 0) {
        uint lightNum = min(pushConst.sceneInfoAddress[0].numLights, NEE_MAX_SAMPLE_NUM);
        for (int i = 0; i < lightNum; ++i) {
            float3 radiance_nee = payload.radiance_nee[i];
            if (radiance_nee.x + radiance_nee.y + radiance_nee.z < 0.001f) continue;

            float3 sampleDir = payload.sampleDir_nee[i];

            //float cosine = dot(payload.hitNormal, payload.outgoing);
            float3 bsdf = M_1_PI * payload.material.albedo;
            radiance_nee = radiance_nee * bsdf * max(dot(sampleDir, payload.hitNormal), 0.0f);

            // first, calc sampleDir's directLightSample pdf and bsdfSample pdf
            float pdf_directLightSample = payload.radiancePdf_nee[i];
            float pdf_bsdfSample = getPdf_Diffuse(sampleDir, payload.hitNormal);

            //radiance_nee *= pdf_directLightSample / (pdf_directLightSample + pdf_bsdfSample + 0.0001f);
            const uint lt = pushConst.sceneInfoAddress[0].lights[i].type;
            const bool deltaLight = (lt == uint(LightType::Direction)) || (lt == uint(LightType::Point)) || (lt == uint(LightType::Spot));
            if (!deltaLight) radiance_nee /= (pdf_directLightSample + pdf_bsdfSample + 0.0001f);
            payload.radianceSum_nee += radiance_nee;
        }
    }
}

[shader("callable")]
void conductorMaterialMain(inout CallablePayload payload) {
    payload.bsdf = 1.0f;
    payload.pdf = 1.0f;
    payload.incidence = reflect(-payload.outgoing, payload.hitNormal);

    // Delta BSDF: light sampling cannot produce the mirror direction, so there is no
    // MIS competitor for this scatter. The BSDF strategy alone is unbiased, and
    // the scatterIsDelta handling in raygenMain gives it the full weight. No NEE term.
}

[shader("callable")]
void dielectricMaterialMain(inout CallablePayload payload) {
    PopulateCallablePayload_DielectricMaterial(payload);

    // Delta BSDF: light sampling cannot produce this reflection/refraction direction,
    // so there is no MIS competitor for this scatter. The BSDF strategy alone is
    // unbiased, and the scatterIsDelta handling in raygenMain gives it the full weight.
}

[shader("callable")]
void roughConductorMaterialMain(inout CallablePayload payload) {
    PopulateCallablePayload_RoughConductorMaterial(payload);

    if (pushConst.HitTestShaderIndex > 0) {
        uint lightNum = min(pushConst.sceneInfoAddress[0].numLights, NEE_MAX_SAMPLE_NUM);
        for (int i = 0; i < lightNum; ++i) {
            float3 radiance_nee = payload.radiance_nee[i];
            if (radiance_nee.x + radiance_nee.y + radiance_nee.z < 0.001f) continue;

            float3 sampleDir = payload.sampleDir_nee[i];
            // Use the same BSDF and pdf as the BSDF sampler, so both MIS strategies
            // share one definition (the previous inline formula did not match it).
            float3 bsdf = getBSDF_RoughConductor(payload.material.albedo, payload.material.roughness,
                                                 sampleDir, payload.hitNormal, payload.outgoing, payload.TBN);
            radiance_nee = radiance_nee * bsdf * max(dot(sampleDir, payload.hitNormal), 0.0f);

            float pdf_directLightSample = payload.radiancePdf_nee[i];
            float pdf_bsdfSample = getPdf_RoughConductor(payload.material.roughness,
                                                         sampleDir, payload.hitNormal, payload.outgoing, payload.TBN);

            const uint lt = pushConst.sceneInfoAddress[0].lights[i].type;
            const bool deltaLight = (lt == uint(LightType::Direction)) || (lt == uint(LightType::Point)) || (lt == uint(LightType::Spot));
            if (!deltaLight) radiance_nee /= (pdf_directLightSample + pdf_bsdfSample + 0.0001f);
            payload.radianceSum_nee += radiance_nee;
        }
    }
}

[shader("callable")]
void roughDielectricMaterialMain(inout CallablePayload payload) {
    float eta = 1.0f / payload.material.eta.x;
    if (!payload.isExt) eta = 1.0f / eta;

    PopulateCallablePayload_RoughDielectricMaterial(payload);

    if (pushConst.HitTestShaderIndex > 0) {
        uint lightNum = min(pushConst.sceneInfoAddress[0].numLights, NEE_MAX_SAMPLE_NUM);
        for (int i = 0; i < lightNum; ++i) {
            float3 radiance_nee = payload.radiance_nee[i];
            if (radiance_nee.x + radiance_nee.y + radiance_nee.z < 0.001f) continue;

            float3 sampleDir = payload.sampleDir_nee[i];
            // Shared evaluation, identical to the BSDF sampler. This also removes the
            // old refraction branch that wrote payload.bsdf instead of a local bsdf.
            float3 bsdf = getBSDF_RoughDielectric(eta, payload.material.albedo, payload.material.roughness,
                                                  sampleDir, payload.hitNormal, payload.outgoing, payload.TBN);
            radiance_nee = radiance_nee * bsdf * abs(dot(sampleDir, payload.hitNormal));

            float pdf_directLightSample = payload.radiancePdf_nee[i];
            float pdf_bsdfSample = getPdf_RoughDielectric(eta, payload.material.albedo, payload.material.roughness,
                                                          sampleDir, payload.hitNormal, payload.outgoing, payload.TBN);

            const uint lt = pushConst.sceneInfoAddress[0].lights[i].type;
            const bool deltaLight = (lt == uint(LightType::Direction)) || (lt == uint(LightType::Point)) || (lt == uint(LightType::Spot));
            if (!deltaLight) radiance_nee /= (pdf_directLightSample + pdf_bsdfSample + 0.0001f);
            payload.radianceSum_nee += radiance_nee;
        }
    }
}

[shader("callable")]
void roughPlasticMaterialMain(inout CallablePayload payload) {
    PopulateCallablePayload_RoughPlasticMaterial(payload);

    if (pushConst.HitTestShaderIndex > 0) {
        uint lightNum = min(pushConst.sceneInfoAddress[0].numLights, NEE_MAX_SAMPLE_NUM);
        for (int i = 0; i < lightNum; ++i) {
            float3 radiance_nee = payload.radiance_nee[i];
            if (radiance_nee.x + radiance_nee.y + radiance_nee.z < 0.001f) continue;

            float3 sampleDir = payload.sampleDir_nee[i];
            float3 bsdf = getBSDF_RoughPlastic(payload.material.eta.x, payload.material.albedo, payload.material.albedo_specular, payload.material.roughness, sampleDir, payload.hitNormal, payload.outgoing, payload.TBN);
            radiance_nee = radiance_nee * bsdf * max(dot(sampleDir, payload.hitNormal), 0.0f);

            float pdf_directLightSample = payload.radiancePdf_nee[i];
            float pdf_bsdfSample = getPdf_RoughPlastic(payload.material.albedo, payload.material.albedo_specular, payload.material.roughness, sampleDir, payload.hitNormal, payload.outgoing, payload.TBN, payload.material.eta.x);

            const uint lt = pushConst.sceneInfoAddress[0].lights[i].type;
            const bool deltaLight = (lt == uint(LightType::Direction)) || (lt == uint(LightType::Point)) || (lt == uint(LightType::Spot));
            if (!deltaLight) radiance_nee /= (pdf_directLightSample + pdf_bsdfSample + 0.0001f);
            payload.radianceSum_nee += radiance_nee;
        }
    }
}