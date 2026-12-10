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
// S1a: the *Vertex* variant additionally returns the TLAS instance, the primitive and the barycentrics,
// because the reservoir stores the reconnection vertex as (instance, primitive, bary) instead of a world
// position.  traceSurfacePT() stays as the 3-argument wrapper so the other passes are untouched.
bool traceSurfacePTVertex(RayDesc ray, inout CallablePayload payload, out int materialIndex,
                          out uint instanceID, out uint primIndex, out float2 bary) {
    materialIndex = -1;
    instanceID = 0xFFFFFFFFu;
    primIndex = 0xFFFFFFFFu;
    bary = float2(0.0f);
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
    instanceID = uint(instanceIndex);
    primIndex = primitiveIndex;
    bary = barycentricCoords;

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

// 3-argument wrapper kept for the passes that only need the material index (temporal/spatial paths).
bool traceSurfacePT(RayDesc ray, inout CallablePayload payload, out int materialIndex) {
    uint instanceID, primIndex;
    float2 bary;
    return traceSurfacePTVertex(ray, payload, materialIndex, instanceID, primIndex, bary);
}

// ---------------------------------------------------------------------------------------------
// S1a: the reservoir stores the reconnection vertex x2 as (instance, primitive, barycentrics), so every
// consumer rebuilds its world position/normal here.  The normal is built from world-space triangle
// edges (equivalent to traceSurfacePT's object-space cross transformed by the inverse transpose, but
// without a matrix inverse); the caller re-applies traceSurfacePT's facing flip with its incoming
// direction, because that is the convention the stored normal had before S1a.
// ---------------------------------------------------------------------------------------------
bool reconstructVertex(uint instanceID, uint primIndex, float2 bary, out float3 pos, out float3 normal) {
    pos = float3(0.0f);
    normal = float3(0.0f);
    if (instanceID == 0xFFFFFFFFu) return false;

    const SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    const Instance instance = sceneInfo.instances[instanceID];
    const Mesh mesh = sceneInfo.meshes[instance.meshIndex];
    const int3 indices = getTriangleIndices(mesh.dataBuffer, mesh.triMesh, primIndex);
    const float3 bary3 = float3(1.0f - bary.x - bary.y, bary.x, bary.y);
    const float3 p0 = getTriangleAttribute<float3>(mesh.dataBuffer, mesh.triMesh.positions, indices, float3(1.0f, 0.0f, 0.0f));
    const float3 p1 = getTriangleAttribute<float3>(mesh.dataBuffer, mesh.triMesh.positions, indices, float3(0.0f, 1.0f, 0.0f));
    const float3 p2 = getTriangleAttribute<float3>(mesh.dataBuffer, mesh.triMesh.positions, indices, float3(0.0f, 0.0f, 1.0f));
    const float3 w0 = mul(float4(p0, 1.0f), instance.transform).xyz;
    const float3 w1 = mul(float4(p1, 1.0f), instance.transform).xyz;
    const float3 w2 = mul(float4(p2, 1.0f), instance.transform).xyz;
    pos = w0 * bary3.x + w1 * bary3.y + w2 * bary3.z;
    const float3 n = cross(w1 - w0, w2 - w0);
    const float n2 = dot(n, n);
    if (!(n2 > 0.0f)) return false;
    normal = n * rsqrt(n2);
    return true;
}

// Reconnection vertex + its material, with the stored normal's facing convention restored.
bool reconnectionVertex(const PTReservoir r, out float3 pos, out float3 normal, out int matIdx) {
    matIdx = -1;
    if ((r.pathFlags & ReSTIR_PT_RcHasSecond) == 0u) return false;
    if (!reconstructVertex(r.rcInstanceID, r.rcPrimIndex, r.rcBary, pos, normal)) return false;
    matIdx = int(pushConst.sceneInfoAddress[0].instances[r.rcInstanceID].materialIndex);
    if (dot(normal, -r.omega) <= 0.0f) normal = -normal;
    return true;
}

// ---------------------------------------------------------------------------------------------
// Depth3 / M2 shared helpers.  Both are line-for-line ports of ReSTIR_GI2_common.slang (the only
// reference implementation in this repo that has passed its own gates) rather than #includes, for
// the same reason traceSurfacePT is copied: the GI2 header owns its own push constant and descriptor
// bindings, so including it would collide with ReSTIR_PT's set-1 layout.
//
// Differences from ReSTIR_GI2_common.slang:231-247 (IsValidNeighbor) and :324-352 (visibleToSample):
//   * none in the math or the thresholds (0.5 dot ~= 60 deg, 0.1 relative depth, 1e-8 / 1e-4 / 0.9999
//     in the shadow ray); they are copied verbatim on purpose, so a debug diverge is a code bug.
//   * `visibleToSample` has NO call site yet.  M1-A's temporal candidate visibility is already proven
//     by its own trace (ray x1 -> omega -> light), and the canonical's x1 -> light segment is that same
//     ray; the first real consumer is depth3's reused suffix and then M2's neighbour candidates.
//     Callers must gate it with pushConst.visibility so the negative control of GI2
//     (<spatialVisibility value="0"/> omits the test => biased) can be reproduced: GI2
//     ReSTIR_GI2_spatial.slang:275-281/334-341.
// ---------------------------------------------------------------------------------------------

// G-buffer only neighbour gate (engineering guide 9.2 == SIByL gbuffer_prev_interface.hlsli:60-68):
// normal dot > 0.5, relative depth < 0.1.  It never looks at W / radiance / M, so it cannot
// conditionalise the reservoir sample (M1_CONTRACT V18); that is why it is the only legal early out.
bool IsValidNeighbor(float3 normalCur, float3 normalPrev, float depthCur, float depthPrev) {
    if (!(dot(normalCur, normalPrev) > 0.5f))
        return false;

    const float maxDepth = max(depthCur, depthPrev);
    if (!(maxDepth > 0.0f) || !isfinite(maxDepth))
        return false;

    return abs(depthCur - depthPrev) / maxDepth < 0.1f;
}

// Visibility of a reused sample point seen from the *current* receiver (SPEC 3.5 / V19).  A blocked
// connection turns p_hat into 0, which turns the candidate weight into 0 -- never into a skip.
bool visibleToSample(float3 receiverPos, float3 samplePos) {
    const float3 toSample = samplePos - receiverPos;
    const float  distSq = dot(toSample, toSample);
    if (!(distSq > 1e-8f))
        return false;

    const float  dist = sqrt(distSq);
    const float3 wi = toSample / dist;
    const float  tMax = dist * 0.9999f;  // stop just before the sample point itself
    if (!(tMax > 1e-5f))
        return false;

    RayDesc shadowRay;
    shadowRay.Origin = receiverPos + 1e-4f * wi;
    shadowRay.Direction = wi;
    shadowRay.TMin = 0.0f;
    shadowRay.TMax = tMax;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(topLevelAS, RAY_FLAG_NONE, 0xFF, shadowRay);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit();
    }
    return q.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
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

// ---- S0a: fixed-quota BSDF sampling (replay prerequisite) ----------------------------------------
// BSDF_SAMPLE (pathTracingCommon.slang, OUTSIDE the edit boundary) consumes a material-dependent number
// of rand() draws.  A replay is only bit-reproducible if the stream position after a hop depends on the
// hop index alone, so every hop is padded to a fixed quota of 3 draws, plus one separate draw for the
// (future) lobe choice.
#define ReSTIR_PT_SampleQuota 3u

// Per-(material type, delta branch) BSDF_SAMPLE draw counts are documentation only -- the table lives
// in VARIABLE_PATH_LENGTH_CONTRACT.md §4 (S0a (1) note).  It is deliberately NOT a production lookup:
// the closure below reads the actual count back, so a wrong table cannot break the invariant.  The
// Diffuse / RoughConductor (2) and RoughPlastic (3) entries are measured; the two dielectric TIR
// splits (Dielectric 0/1, RoughDielectric 2/3) were never hit by the measured scenes and come from
// the public sampler's source.

// Exact number of rand() draws consumed between two RNG states.  rand() is a pure state step (pcg),
// so replaying it forward recovers the count uniquely.  The padding below has to use this instead of
// a quota table because RoughDielectric decides its TIR branch *after* its two GGX draws -- i.e. after
// any quota would have had to be chosen -- so only the read-back count is exact for every (type, delta).
uint rngDrawCount(uint startSeed, uint endSeed) {
    uint s = startSeed;
    for (uint k = 0u; k <= 8u; ++k) {
        if (s == endSeed) return k;
        rand(s);
    }
    return 0xFFFFFFFFu;
}

// One hop: exactly 1 (lobe) + 3 (BSDF) random draws, independent of the material.
void sampleLobe_PT(inout CallablePayload payload) {
    rand(payload.randomSeed);  // fixed 1: reserved for the lobe selector
}

uint sampleBSDF_PT(inout CallablePayload payload) {
    const uint startSeed = payload.randomSeed;
    BSDF_SAMPLE(payload);
    const uint used = rngDrawCount(startSeed, payload.randomSeed);
    for (uint i = used; i < ReSTIR_PT_SampleQuota; ++i)
        rand(payload.randomSeed);  // pad to the fixed quota
    return used;
}

// ---- S1b-1: PSS path replay (helper only; no production pass calls it yet) ----------------------
// Replays the pure-BSDF path from a receiver vertex.  `y1` carries the vertex state the sampler needs
// (material / hitPos / hitNormal / TBN / outgoing), `initSeed` is the post-jitter RNG state initial
// stores in PTReservoir.initRandomSeed, and `maxPathLength` is the segment count (hops = k - 1).
// Per hop it consumes exactly the same 1 (lobe) + 3 (BSDF) draws as initialMain and traces with the
// same origin epsilon, so replaying from the base path's own x1 with its own seed reproduces the base
// path bit for bit (R2).  Radiance / f are NOT evaluated here: the helper only produces the vertex
// sequence that S1b-2 will compare / reuse.  rcLeScale is not modelled (it is a test-only negative
// control for the suffix radiance, not for the vertex sequence).
struct PTReplayVertex {
    float3 pos;
    float3 normal;
    uint   valid;   // 1 = a real vertex was reached
};

struct PTReplayPath {
    PTReplayVertex v[ReSTIR_PT_MaxPathLength];  // v[0] = y1, v[i] = the vertex after hop i
    int            count;                       // highest vertex index reached (0 = only y1)
    float3         radiance;                    // beta * Le of the path (0 when it did not end on a light)
    float          pSource;                     // product of the sampled pdfs (solid angle)
};

// Eq 52 (paper): J of the k=2 reconnection = cos2y * |x2-x1_base|^2 / (cos2x * |x2-y1|^2), with both
// cosines SIGNED.  Shared by the temporal and spatial passes (one copy, not two).  Returns 0 and sets
// the cosines to 0 when the two segments are degenerate.
float eq52Jacobian(float3 y1, float3 x1b, float3 x2, float3 n2, out float cos2y, out float cos2x) {
    const float3 toCur = x2 - y1;
    const float3 toBase = x2 - x1b;
    const float dCur2 = dot(toCur, toCur);
    const float dBase2 = dot(toBase, toBase);
    cos2y = 0.0f;
    cos2x = 0.0f;
    if (!(dCur2 > 1e-8f) || !(dBase2 > 1e-8f)) return 0.0f;
    cos2y = dot(n2, -(toCur * rsqrt(dCur2)));
    cos2x = dot(n2, -(toBase * rsqrt(dBase2)));
    return cos2y * dBase2 / (cos2x * dCur2);
}

// PSS: a reconnection across a delta lobe is undefined (no neighbourhood in solid angle).
bool isDeltaMaterial(BSDFMaterial m) {
    return m.type == MaterialType::Conductor || m.type == MaterialType::Dielectric;
}

PTReplayPath replayPath_PT(CallablePayload y1, uint initSeed, int maxPathLength) {
    PTReplayPath path;
    for (int i = 0; i < ReSTIR_PT_MaxPathLength; ++i) {
        path.v[i].pos = float3(0.0f);
        path.v[i].normal = float3(0.0f);
        path.v[i].valid = 0u;
    }
    path.count = 0;
    path.radiance = float3(0.0f);
    path.pSource = 0.0f;
    path.v[0].pos = y1.hitPos;
    path.v[0].normal = y1.hitNormal;
    path.v[0].valid = 1u;

    const int maxHops = max(maxPathLength - 1, 1);
    uint rng = initSeed;  // initial's post-jitter state: the first hop's stream position
    CallablePayload cur = y1;
    cur.bsdf = float3(0.0f);
    cur.pdf = 0.0f;
    cur.incidence = float3(0.0f);
    float3 incoming = -y1.outgoing;
    float3 beta = float3(1.0f);
    float  pdfProd = 1.0f;

    for (int hop = 1; hop <= maxHops; ++hop) {
        // Same per-hop rules as initialMain: sample the BSDF at cur, trace cur -> next.
        CallablePayload sample = cur;
        sample.randomSeed = rng;
        sample.outgoing = -incoming;
        sample.isExt = true;
        sampleLobe_PT(sample);
        sampleBSDF_PT(sample);
        rng = sample.randomSeed;
        const float3 dir = normalize(sample.incidence);
        if (!(sample.pdf > 0.0f) || any(isnan(dir)) || any(isinf(dir)))
            break;
        pdfProd *= sample.pdf;
        const float3 f = (hop == 1) ? sample.bsdf
                                    : getBSDF(cur.material, dir, cur.hitNormal, -incoming, cur.TBN, true);
        beta = beta * f * abs(dot(cur.hitNormal, dir));

        RayDesc ray;
        ray.Origin = cur.hitPos + 0.001f * dir;
        ray.Direction = dir;
        ray.TMin = 0.001f;
        ray.TMax = INFINITE;

        CallablePayload next;
        next.randomSeed = rng;
        next.outgoing = -dir;
        next.isExt = true;
        next.bsdf = float3(0.0f);
        next.pdf = 0.0f;
        next.incidence = float3(0.0f);
        int nextMatIdx = -1;
        if (!traceSurfacePT(ray, next, nextMatIdx))
            break;
        if (hop < ReSTIR_PT_MaxPathLength) {
            path.v[hop].pos = next.hitPos;
            path.v[hop].normal = next.hitNormal;
            path.v[hop].valid = 1u;
            path.count = hop;
        }
        if (any(next.material.emissive > float3(0.0f))) {
            path.radiance = beta * next.material.emissive;
            path.pSource = pdfProd;
            break;  // light vertex terminates the pure-BSDF path
        }
        cur = next;
        incoming = dir;
    }
    return path;
}
