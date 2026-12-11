#ifndef RESTIR_PT_COMMON_SLANG
#define RESTIR_PT_COMMON_SLANG

// Shared helpers of the ReSTIR_PT passes (initial / temporal).  pathTracingCommon.slang must be
// included *first* by the entry-point file: it provides CallablePayload, getBSDF, RayQuery,
// orthonormalBasis, the XXH/RNG helpers and the set0/set1 bindings (TLAS at set 1 binding 0).
#include "renderer/ReSTIRPT/ReSTIR_PTShaderio.h"
#include "feature/PathTracing/shaders/pathTracingCommon.slang"

[[vk::push_constant]] ConstantBuffer<ReSTIR_PTPushConstant, ScalarDataLayout> pushConst;

// Same luminance (Rec.709) the M0 initial pass used for p_hat = luminance(f).
float luminancePT(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

// Same construction as ReSTIR_GI2_common.slang traceSurface(): inline RayQuery with position fetch,
// textured material and the one sided emissive cosine gate.  Copied (not included) because GI2's
// header declares its own push constant / descriptor bindings.
// S1a: the *Vertex* variant additionally returns the TLAS instance, the primitive and the barycentrics,
// because the reservoir stores the reconnection vertex as (instance, primitive, bary) instead of a world
// position.  traceSurfacePT() stays as the 3-argument wrapper so the other passes are untouched.
bool traceSurfacePTVertex(RayDesc ray, inout CallablePayload payload, out int materialIndex, out uint instanceID, out uint primIndex, out float2 bary) {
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

// P0: position of a stored vertex with the SAME arithmetic order traceSurfacePT used: interpolate in
// object space, then apply the instance transform.  reconstructVertex() does the opposite order
// (transform each vertex, then interpolate); mathematically identical, but it differs by ~1e-6 m in
// float, and the hybrid shift's suffix replay starts from this point -- a grazing cosine (the two
// directions nearly coincide) then amplifies that into a relative target error far above any weight
// tolerance (measured: up to 3.9e-4 on the identity self-check of restir_pt_multibounce).  The normal
// is not recomputed here: the reservoir stores the traced normal (rcNormal).
bool reconstructVertexPosition(uint instanceID, uint primIndex, float2 bary, out float3 pos) {
    pos = float3(0.0f);
    if (instanceID == 0xFFFFFFFFu) return false;
    const SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    const Instance instance = sceneInfo.instances[instanceID];
    const Mesh mesh = sceneInfo.meshes[instance.meshIndex];
    const int3 indices = getTriangleIndices(mesh.dataBuffer, mesh.triMesh, primIndex);
    if (indices.x < 0 || indices.y < 0 || indices.z < 0) return false;
    const float3 bary3 = float3(1.0f - bary.x - bary.y, bary.x, bary.y);
    const float3 localPosition =
        getTriangleAttribute<float3>(mesh.dataBuffer, mesh.triMesh.positions, indices, bary3);
    pos = mul(float4(localPosition, 1.0f), instance.transform).xyz;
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

// Visibility of a NEW reconnection segment y_{k-1} -> x_k (P0).  Same ray query as visibleToSample,
// but the margins are ABSOLUTE, because the destination is an exact surface vertex, not a light
// point: visibleToSample starts 1e-4 along the ray and stops at 0.9999*dist, so for any segment
// shorter than ~1 m the destination triangle itself lies inside [TMin, TMax] and the test reports a
// self-hit (measured: 5.4% of the k = 2 reconnections in restir_pt_multibounce, all spurious).
// 1e-3 m at both ends is scale free here (the reconnection d_min is 0.02 m, so a tested segment is
// always >= 0.02 m) and resolves any occluder thicker than 1 mm.
bool visibleSegmentPT(float3 from, float3 to) {
    const float3 delta = to - from;
    const float  dist  = length(delta);
    if (!(dist > 2.0e-3f))
        return true;  // shorter than the margins: nothing resolvable can sit in between
    const float3 wi = delta / dist;
    RayDesc shadowRay;
    shadowRay.Origin    = from + 1.0e-3f * wi;
    shadowRay.Direction = wi;
    shadowRay.TMin      = 0.0f;
    shadowRay.TMax      = dist - 2.0e-3f;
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
// P0: returns the index of the sampled lobe, which is the per-vertex lobe tag l_i of the extended path
// space (资料整理 §9.6, Eq 6.12).  A reconnection shift MUST copy l_{k-1} (GRIS §7.5 / CN Eq 6.12:
// "if such lobe does not exist on y_{k-1}, then the shift fails"), so the index has to be part of the
// reservoir.  The draw is always consumed; for now the value is 0 = "the only lobe", because the base
// BSDF_SAMPLE evaluates the *full* BSDF sum (both bsdf and pdf), i.e. the current sampler has no
// per-lobe split to name.  Returning 0 is honest: it does not claim a lobe choice that was never made.
uint sampleLobe_PT(inout CallablePayload payload) {
    rand(payload.randomSeed);  // fixed 1: reserved for the lobe selector
    return 0u;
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

// ---------------------------------------------------------------------------------------------
// M3 (GRIS path tree) NEE helpers.  New helpers only -- replayPath_PT / eq52Jacobian /
// sampleBSDF_PT keep their existing semantics (the temporal pass and the old tests depend on them).
// ---------------------------------------------------------------------------------------------

// One light[0] NEE sample with a FIXED draw quota: consumes exactly ReSTIR_PT_NeeQuota (3) draws
// from `seed` -- draw 0 is the reserved lobe / light selector (the PT fixtures have numLights == 1,
// so it only exists to make the quota material independent), draws 1 and 2 are the uniform area
// coordinates on light[0]'s quad.  The returned `pLightSa` is the SOLID-ANGLE pdf
//   p_light_sa = p_area * r^2 / |cos_light|,   p_area = 1 / |edge1 x edge2|
// i.e. the area -> solid-angle conversion dA/domega = r^2 / cos_light (the inverse of the
// solid-angle -> area conversion p_A = p_omega * cos/r^2 that the repo's area-measure NEE uses).
// The quota is ALWAYS fully consumed, even when the light is unusable (valid = false), so the RNG
// stream position of a hop depends on the hop index alone (RNG contract, 落地方案 §5.6.3).
struct PTNeeSample {
    bool   valid;        // geometric sample usable: front-facing light point, receiver above surface
    float3 wi;           // unit direction receiver -> light point
    float3 lightPos;     // world-space sampled point on light[0]
    float3 Le;           // emitted radiance = light.color * light.intensity
    float  pLightSa;     // solid-angle pdf of this sample
    float  cosReceiver;  // dot(receiverNormal, wi) > 0
};

PTNeeSample sampleLight0NEE(float3 receiverPos, float3 receiverNormal, inout uint seed) {
    PTNeeSample s;
    s.valid = false;
    s.wi = float3(0.0f);
    s.lightPos = float3(0.0f);
    s.Le = float3(0.0f);
    s.pLightSa = 0.0f;
    s.cosReceiver = 0.0f;

    const float reservedLobeDraw = rand(seed);  // 1: reserved lobe / light selector (always consumed)
    const float u = rand(seed);                 // 2: area coordinate
    const float v = rand(seed);                 // 3: area coordinate
    // Never true; it only makes the reserved draw observably live to the compiler.
    if (reservedLobeDraw < 0.0f) return s;

    const SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    if (sceneInfo.numLights <= 0) return s;
    const Light light = sceneInfo.lights[0];
    if (light.type != int(LightType::Area)) return s;

    const float3 e1 = light.edge1;
    const float3 e2 = light.edge2;
    const float area = length(cross(e1, e2));
    if (!(area > 1e-8f)) return s;

    const float3 p = light.pos + e1 * u + e2 * v;  // same uniform area mapping the scene NEE uses
    const float3 toLight = p - receiverPos;
    const float  r2 = dot(toLight, toLight);
    if (!(r2 > 1e-8f)) return s;
    const float  r = sqrt(r2);
    const float3 wi = toLight / r;
    const float cosLight = dot(light.direction, -wi);  // emitting side of the quad
    const float cosRecv = dot(receiverNormal, wi);
    if (!(cosLight > 0.0f) || !(cosRecv > 0.0f)) return s;

    s.valid = true;
    s.wi = wi;
    s.lightPos = p;
    s.Le = light.color * light.intensity;
    s.pLightSa = (1.0f / area) * r2 / cosLight;  // area pdf * dA/domega
    s.cosReceiver = cosRecv;
    return s;
}

// Solid-angle pdf that sampleLight0NEE would have produced for a path whose last segment is
// receiverPos -> hitPos (direction `wi`, unit).  Returns false when hitPos is not on light[0]'s
// emitting quad -- then the NEE technique cannot generate that path and its technical MIS weight
// is 0 (the BSDF hit takes the full weight, m_BSDF = 1).  Used for both:
//   * m_BSDF of a BSDF candidate that hit the emitter (p_bsdf vs p_light_sa), and
//   * the same conversion for a NEE candidate's own path in the symmetric direction.
bool light0SolidAnglePdf(float3 receiverPos, float3 hitPos, float3 wi, out float pLightSa, out float3 Le) {
    pLightSa = 0.0f;
    Le = float3(0.0f);
    const SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    if (sceneInfo.numLights <= 0) return false;
    const Light light = sceneInfo.lights[0];
    if (light.type != int(LightType::Area)) return false;

    const float3 e1 = light.edge1;
    const float3 e2 = light.edge2;
    const float area = length(cross(e1, e2));
    const float e1sq = dot(e1, e1);
    const float e2sq = dot(e2, e2);
    if (!(area > 1e-8f) || !(e1sq > 1e-8f) || !(e2sq > 1e-8f)) return false;

    const float3 d = hitPos - light.pos;
    const float u = dot(d, e1) / e1sq;
    const float v = dot(d, e2) / e2sq;
    const float eps = 1e-3f;
    if (u < -eps || u > 1.0f + eps || v < -eps || v > 1.0f + eps) return false;
    if (abs(dot(d, light.direction)) > eps * (1.0f + length(d))) return false;

    const float3 toHit = hitPos - receiverPos;
    const float r2 = dot(toHit, toHit);
    if (!(r2 > 1e-8f)) return false;
    const float cosLight = dot(light.direction, -wi);
    if (!(cosLight > 0.0f)) return false;

    pLightSa = (1.0f / area) * r2 / cosLight;
    Le = light.color * light.intensity;
    return pLightSa > 0.0f;
}

// Solid-angle BSDF pdf of `dir` without consuming RNG.  getPdf() takes (incidence = the sampled
// direction, outgoing = the direction back to the previous vertex), the same convention as
// BSDF_SAMPLE (payload.incidence / payload.outgoing); `incoming` is the ray direction arriving at
// the vertex, i.e. outgoing = -incoming.
float bsdfPdfPT(BSDFMaterial material, float3 dir, float3 normal, float3 incoming, float3x3 TBN) {
    return getPdf(material, dir, normal, -incoming, TBN, true);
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

// =============================================================================================
// P0.5: unified path-target evaluation -- the single API the temporal / spatial shifts call.
//
// `base` is the reservoir initialMain produced (the *base* path of the shift); `receiver` is the
// receiver vertex x1 of the pixel the base sample is being shifted INTO (= y1: material / hitPos /
// hitNormal / TBN / outgoing set, exactly like initialMain's `surface` after the primary trace).
//
// STATIC SCENE CONTRACT (资料整理 §9.4(3) L1825, §9.10 L2164; 落地方案 §2.7 L197): the suffix after
// the reconnection vertex is NOT replayed.  The base path precomputes (omega_k, L_k) and the shift
// copies them:
//   * omega_k = the direction x_k -> x_{k+1}               (PTReservoir.rcWi, exact copy of the base's
//                                                          sampled direction: it is re-used, not
//                                                          re-derived, so it costs no density);
//   * L_k     = the ENTIRE suffix incident radiance at x_{k+1}... i.e. every remaining segment's
//               f_s * cos / p factor times Le(x_D) (PTReservoir.rcRadiance, see initialMain).  It is
//               NOT "Le of the last segment": that old D = 3-only reading is what made D >= 4 look
//               unreusable (IMPLEMENTATION.md T2 was a storage limit, not a theory limit).
//   * xi_2 / PTReservoir.suffixSeed is therefore only needed for DYNAMIC scenes (suffix vertices move
//     and L_k goes stale).  Kept in the layout for that branch -- TODO(debug), not implemented.
//
// The shift itself, per the paper's F(Y) (Course Notes p.33, 资料整理 §9.10 L2152-2162):
//   F(Y) = beta * m_t(omega^y_k) * f_s(omega^y_{k-1})/p(omega^y_{k-1}) * f_s(omega^y_k)/p(omega^y_k) * L
// with beta = the replayed PREFIX throughput (PSS random replay, Jacobian 1 per segment).  This
// function returns the two factors of F that the reservoir's estimator splits into (f, p_source):
//     f       = prod_prefix [f_s * |cos|] * f_s(omega_k) * |cos_k| * L_k * m_t
//     pSource = prod_prefix [p] * p(omega_k)
// so that f / pSource == F(Y) exactly (the contribution).  The static suffix contributes NO density:
// it is a copied direction/radiance, so the only densities are the prefix's and the one re-evaluated
// segment at y_k (which is where the "BSDF or NEE last segment" technical MIS factor m_t lives).
//
// Steps:
//   1. prefix replay     hops 1 .. k-2 from base.initRandomSeed (PSS: same random numbers as the
//                        base path, so every vertex uses the base's material decisions);
//   2. reconnection      hop k-1: the sampled direction is REPLACED by y_{k-1} -> x_k and y_k is set
//                        to the stored x_k (rcInstanceID/rcPrimIndex/rcBary + rcNormal/rcMatIdx).
//                        This is the only non-identity mapping (Eq 6.15); its Jacobian is the
//                        caller's job (rcJ holds the base side, see ReSTIR_PTShaderio.h).  k is the
//                        minimum connectable index recorded by initialMain, and k = 2 is the
//                        minimum possible, so "no smaller connectable k'" (GRIS §7.5) is vacuous.
//   3. suffix head       the single segment at y_k toward x_{k+1}, direction = the COPIED omega_k:
//                        its BSDF/cos/pdf must be re-evaluated because the incoming direction at y_k
//                        changed (资料整理 §9.7: "same direction, different sampling pdfs");
//   4. static suffix     multiply the stored L_k (no replay); m_t is applied on the y_k segment, and
//                        it differs from 1 only when y_{k+1} IS the light vertex, i.e. D == k+1.
//                        For D > k+1 the segment at y_k is an ordinary BSDF segment (m_t = 1) and
//                        the LAST segment's m_t is already baked into L_k (initialMain cannot be
//                        recomputed here without re-deriving that segment).
//   5. D = 2 / 3 / >= 4 run the same code: path length no longer limits reusability, only
//      rcId == ReSTIR_PT_RcIdNone does (no connectable vertex => valid == false).
//
// Contract:
//   * RNG: nothing here touches the global RNG -- every hop draws from a local seed copy, so a
//     caller in temporal/spatial cannot shift any stream.  The receiver payload is taken by value.
//   * valid == false means the shift is undefined: rcId == 0xFF (not reusable), malformed rcId, a
//     replay vertex mismatch, not connectable (distance / backside / delta lobe), or a y_k segment
//     outside the target's support.  An *occluded* reconnection (V = 0) is NOT undefined: it
//     returns valid == true with f == 0, per 落地方案 §6.3 ("V=0 => w=0", never a skip).
// =============================================================================================
struct PTPathEval {
    float3 f;        // target numerator incl. the technical MIS factor m_t (0 when invalid)
    float  pHat;     // luminancePT(f)
    float  pSource;  // solid-angle generation density of the replayed part (0 when invalid)
    bool   valid;    // false = shift undefined (see the contract above)
    // RESTIR_PT_VISIBILITY_REUSE instrumentation, set AT the connection-visibility branch so the
    // temporal pass can count hits / refreshes exactly (an early reject before the ray sets neither):
    bool   visRayTested;  // the connection-segment visibility ray was actually traced
    bool   visRaySkipped; // the ray was suppressed because the caller passed skipConnectionVis
};

// =============================================================================================
// LIGHT-ENDPOINT reconnection: k = D, i.e. the reconnection vertex is the LIGHT vertex itself.
// Selected when the base path has no connectable BSDF vertex: D == 2 has none by construction, and
// a longer path has none when initialMain rejected x2 (d_min / delta lobe).  initialMain publishes
//   rcId = D, rcCached = x_k (WORLD POSITION: an NEE area sample has no triangle index to rebuild
//   it from), rcNormal = the light's outward normal, rcRadiance = Le(x_k), rcWi unused here.
//
// Target (the one-segment shape; x_{k-1} is the receiver y_1):
//   omega   = normalize(x_k - receiver.hitPos)
//   f       = BSDF(receiver, omega) * |cos(receiver)| * Le(x_k) * m_t
//   pSource = p_light  (tech NEE)  or  p_bsdf (tech BSDF), BOTH re-evaluated on the NEW connection
//   m_t     = the same technical MIS balance initialMain used, but recomputed at the new connection:
//             NEE : p_light / (p_bsdf + p_light)
//             BSDF: p_bsdf / (p_bsdf + p_light), or 1 when the point is not on light[0] (p_light = 0)
// There is no stored suffix (L_k IS Le) and no prefix.  J is NOT formed here: the caller owns it
// (Eq 52, with n_k = rcNormal).  Failures (no x_k, no normal, no Le, d_min, signed cosine <= 0,
// delta receiver, occluded new segment) return valid == false, and the caller falls back to the
// direction-identity shift (J = 1).  Never clamps, never fabricates.
//
// MEASURE (explicit choice, do not mix): this branch stays in SOLID ANGLE, because initialMain's
// pSource is pLightSa (solid angle).  Therefore m_t/pdf and the target are the solid-angle forms
// (target = f * Le, pSource = pBsdf or pLightSa) and the shift Jacobian MUST be J = Eq 52 (formed by
// the caller).  The other self-consistent option -- AREA measure, where reusing the same light point
// gives J = 1, pSource = p_light_area (= pLightSa * cos_light / r^2) and target = f * G * Le with
// G = cos_recv * cos_light / r^2 -- would require changing BOTH pSource and target here AND in every
// consumer; it is deliberately NOT taken this round.  Do not mix the two: area-J=1 with a solid-angle
// pSource (or vice versa) is a measure mismatch / systematic energy error.
// =============================================================================================
PTPathEval evalPathTargetLightEndpoint(CallablePayload receiver, const PTReservoir base,
                                       uint maxPathLength, bool skipConnectionVis = false) {
    PTPathEval out;
    out.f       = float3(0.0f);
    out.pHat    = 0.0f;
    out.pSource = 0.0f;
    out.valid   = false;
    out.visRayTested  = false;
    out.visRaySkipped = false;

    const uint D    = (base.pathFlags >> ReSTIR_PT_RcPathLenShift) & 0xFu;
    const uint tech = (base.pathFlags >> ReSTIR_PT_RcTechShift) & 0xFu;
    const uint rcId = (base.pathFlags >> ReSTIR_PT_RcIdShift) & 0xFFu;
    if (D < 2u || D != rcId || D > maxPathLength || D > uint(ReSTIR_PT_MaxPathLength))
        return out;
    // TODO(debug): this target has NO prefix replay, so it is the correct shift only for D == 2
    // (there x_{k-1} == x1 == the receiver: one BSDF segment).  For D >= 3 the base path has prefix
    // vertices x2..x_{D-1} that this function would drop, and Eq 52 would need x_{D-1}, which the
    // reservoir does not store (only hitPos = x1).  Such samples therefore fall back to the
    // direction-identity class in temporal.slang.  First check: the rcId histogram of a D >= 3 run
    // in which x2 is not connectable.
    if (D != 2u)
        return out;

    const float3 xkPos = base.rcCached;
    if (!(dot(xkPos, xkPos) >= 1e-12f))
        return out;  // x_k not stored
    float3 xkNormal = base.rcNormal;
    if (!(dot(xkNormal, xkNormal) > 0.5f))
        return out;  // light normal not stored: never guess
    xkNormal = normalize(xkNormal);
    const float3 le = base.rcRadiance;
    if (!any(le > float3(0.0f)))
        return out;  // Le(x_k) not stored

    const float3 toK   = xkPos - receiver.hitPos;
    const float  dCur2 = dot(toK, toK);
    if (!(dCur2 >= ReSTIR_PT_DMin * ReSTIR_PT_DMin))
        return out;  // d_min (Eq 6.10): undefined, never clamped
    const float3 omega = toK * rsqrt(dCur2);
    const float  cosY  = dot(receiver.hitNormal, omega);
    if (!(cosY > 0.0f))
        return out;  // receiver below its horizon
    const float cosK = dot(xkNormal, -omega);
    if (!(cosK > 0.0f))
        return out;  // light point not front-facing the new segment (SIGNED cosine)
    if (isDeltaMaterial(receiver.material))
        return out;  // delta lobe: no solid-angle neighbourhood
    if (pushConst.visibility != 0) {
        // RESTIR_PT_VISIBILITY_REUSE (BIASED perf option, default 0): the caller may skip this ray
        // when the cached PTReservoir.vis bit already proves the stored segment visible.  When it
        // does not, the ray is traced exactly as before (skipConnectionVis == false is the default,
        // so every existing caller -- spatial included -- is byte-for-byte unchanged).
        if (skipConnectionVis) {
            out.visRaySkipped = true;
        } else {
            out.visRayTested = true;
            if (!visibleSegmentPT(receiver.hitPos, xkPos))
                return out;  // occluded new connection: undefined for this class (caller falls back)
        }
    }

    // Both pdfs on the NEW segment (the connection moved, so neither may be copied from the base).
    const float pBsdf = bsdfPdfPT(receiver.material, omega, receiver.hitNormal, -receiver.outgoing,
                                  receiver.TBN);
    float  pLight  = 0.0f;
    float3 leAtHit = float3(0.0f);
    const bool onLight = light0SolidAnglePdf(receiver.hitPos, xkPos, omega, pLight, leAtHit);
    float mT = 1.0f;
    float pK = pBsdf;
    if (tech == ReSTIR_PT_TechNee) {
        if (!onLight || !(pLight > 0.0f))
            return out;  // the NEE technique cannot generate this connection
        pK = pLight;
        if (pBsdf + pLight > 0.0f)
            mT = pLight / (pBsdf + pLight);
    } else if (tech == ReSTIR_PT_TechBsdf) {
        if (!(pBsdf > 0.0f))
            return out;
        if (onLight && pLight > 0.0f && (pBsdf + pLight) > 0.0f)
            mT = pBsdf / (pBsdf + pLight);
    } else {
        return out;  // unknown technique: never guess
    }

    const float3 f = getBSDF(receiver.material, omega, receiver.hitNormal, receiver.outgoing,
                             receiver.TBN, true) * abs(cosY) * le * mT;
    out.f       = f;
    out.pHat    = luminancePT(f);
    out.pSource = pK;
    out.valid   = (out.pHat > 0.0f) && isfinite(out.pHat) && isfinite(out.pSource)
                  && (out.pSource > 0.0f);
    return out;
}

PTPathEval evalPathTargetStatic(CallablePayload receiver, const PTReservoir base, uint maxPathLength,
                                bool skipConnectionVis = false) {
    PTPathEval out;
    out.f       = float3(0.0f);
    out.pHat    = 0.0f;
    out.pSource = 0.0f;
    out.valid   = false;
    out.visRayTested  = false;
    out.visRaySkipped = false;

    const uint D    = (base.pathFlags >> ReSTIR_PT_RcPathLenShift) & 0xFu;  // vertices after the camera
    const uint tech = (base.pathFlags >> ReSTIR_PT_RcTechShift) & 0xFu;
    const uint rcId = (base.pathFlags >> ReSTIR_PT_RcIdShift) & 0xFFu;
    if (D < 1u || D > maxPathLength || D > uint(ReSTIR_PT_MaxPathLength))
        return out;

    // D = 1: the receiver itself is the emitter (camera-direct sentinel, camera pdf = 1).
    if (D == 1u) {
        if (!any(receiver.material.emissive > float3(0.0f))) return out;
        out.f       = receiver.material.emissive;
        out.pHat    = luminancePT(out.f);
        out.pSource = 1.0f;
        out.valid   = (out.pHat > 0.0f) && isfinite(out.pHat);
        return out;
    }

    // k = D: the reconnection vertex IS the light vertex -> LIGHT-ENDPOINT class (see above).  This
    // test must come before the "no connectable vertex" sentinel: with the light endpoint published
    // rcId is D, not 0xFF.
    if (rcId == D)
        return evalPathTargetLightEndpoint(receiver, base, maxPathLength, skipConnectionVis);

    // No connectable vertex => the static hybrid shift is undefined (the *only* thing that makes a
    // sample non-reusable; pathLen does not restrict it any more).
    if (rcId == ReSTIR_PT_RcIdNone)
        return out;
    // A reconnect vertex must be a non-terminal vertex of the base path: 2 <= k <= D-1.
    if (rcId < 2u || rcId + 1u > D)
        return out;  // malformed reservoir: never guess

    const SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];

    // Stored x_k (the reconnection target).  y_k is set to x_k *exactly* -- reconnection is not a
    // re-trace: that is what lets the suffix be copied instead of replayed.
    float3 xkPos    = float3(0.0f);
    float3 xkNormal = float3(0.0f);
    int    xkMatIdx = -1;
    if (!reconstructVertexPosition(base.rcInstanceID, base.rcPrimIndex, base.rcBary, xkPos))
        return out;
    xkNormal = base.rcNormal;
    if (!(dot(xkNormal, xkNormal) > 0.5f)) {  // stored normal unusable -> geometric fallback
        float3 geoNormal = float3(0.0f);
        if (!reconstructVertex(base.rcInstanceID, base.rcPrimIndex, base.rcBary, xkPos, geoNormal))
            return out;
        xkNormal = geoNormal;
    }
    xkNormal = normalize(xkNormal);
    xkMatIdx = base.rcMatIdx;
    if (xkMatIdx < 0)
        xkMatIdx = int(sceneInfo.instances[base.rcInstanceID].materialIndex);
    if (xkMatIdx < 0)
        return out;

    CallablePayload cur = receiver;
    cur.randomSeed  = base.initRandomSeed;
    cur.bsdf        = float3(0.0f);
    cur.pdf         = 0.0f;
    cur.incidence   = float3(0.0f);
    float3 incoming = -receiver.outgoing;
    float3 beta     = float3(1.0f);   // prod f_s * |cos| (the numerator side of the throughput)
    float  pdfProd  = 1.0f;           // prod p (the density side)
    uint   rng      = base.initRandomSeed;
    bool   reconnected = false;

    // ---- 1. prefix replay (hops 1 .. k-2), PSS random replay from the base's own seed -----------
    for (uint hop = 1u; hop + 1u < rcId; ++hop) {
        CallablePayload sample = cur;
        sample.randomSeed = rng;
        sample.outgoing   = -incoming;
        sample.isExt      = true;
        sampleLobe_PT(sample);
        sampleBSDF_PT(sample);
        rng = sample.randomSeed;
        PTNeeSample nee = sampleLight0NEE(cur.hitPos, cur.hitNormal, rng);  // fixed quota, unused
        if (!(nee.pLightSa >= 0.0f)) return out;                            // keep the quota live

        const float3 dir = normalize(sample.incidence);
        if (!(sample.pdf > 0.0f) || any(isnan(dir)) || any(isinf(dir)))
            return out;  // replay vertex mismatch: initialMain's own hop would have stopped here
        RayDesc ray;
        ray.Origin    = cur.hitPos + 0.001f * dir;  // same origin epsilon as initialMain
        ray.Direction = dir;
        ray.TMin      = 0.001f;
        ray.TMax      = INFINITE;
        CallablePayload next;
        next.randomSeed = rng;
        next.outgoing   = -dir;
        next.isExt      = true;
        next.bsdf       = float3(0.0f);
        next.pdf        = 0.0f;
        next.incidence  = float3(0.0f);
        int nextMatIdx  = -1;
        if (!traceSurfacePT(ray, next, nextMatIdx))
            return out;  // miss: the base path is longer than this replay
        if (any(next.material.emissive > float3(0.0f)))
            return out;  // the base chain would have terminated here (different A^D)
        beta *= sample.bsdf * abs(dot(cur.hitNormal, dir));
        pdfProd *= sample.pdf;
        cur      = next;
        incoming = dir;
    }

    // ---- 2. reconnection (hop k-1) --------------------------------------------------------------
    {
        // Fixed hop quota, exactly like initialMain, so the local stream stays in the same PSS.
        CallablePayload sample = cur;
        sample.randomSeed = rng;
        sample.outgoing   = -incoming;
        sample.isExt      = true;
        sampleLobe_PT(sample);
        sampleBSDF_PT(sample);
        rng = sample.randomSeed;
        PTNeeSample nee = sampleLight0NEE(cur.hitPos, cur.hitNormal, rng);
        if (!(nee.pLightSa >= 0.0f)) return out;

        // Distance condition, offset side (Eq 6.10).  The base side |x_k - x_{k-1}| >= d_min was
        // already enforced when initialMain picked k.  Both cosines are SIGNED (Eq 6.15).
        const float3 toK   = xkPos - cur.hitPos;
        const float  dCur2 = dot(toK, toK);
        if (!(dCur2 >= ReSTIR_PT_DMin * ReSTIR_PT_DMin))
            return out;
        float3 wiK = toK * rsqrt(dCur2);
        // Identity shift (the receiver IS the base path's own x1 -- self-pixel temporal reuse, and
        // this self-check): the base's reconnect direction is the PSS-replayed sampled direction,
        // which is bit-exact (same seed, same TBN, same material), while normalize(x_k - x_{k-1}) is
        // a difference of world coordinates and can only reproduce it to ~1e-7 rad.  A reconnect
        // cosine below ~1e-2 amplifies that past any target tolerance (measured: 660 / 2010560
        // checks, max relative error 7.3e-4).  The two directions are the same ray, so taking the
        // replayed one does NOT change the estimator; it makes the identity case exact, which is
        // GRIS's identity requirement (落地方案 §7 M5).
        if (all(receiver.hitPos == base.hitPos) && sample.pdf > 0.0f && !any(isnan(sample.incidence))
            && !any(isinf(sample.incidence)))
            wiK = normalize(sample.incidence);
        const float cosPrev = dot(cur.hitNormal, wiK);
        const float cosK    = dot(xkNormal, -wiK);
        if (!(cosPrev > 0.0f) || !(cosK > 0.0f))
            return out;  // backside: undefined (落地方案 §6.3 row 2)
        // Lobe-specific connectivity (资料整理 §9.4(4), Eq 6.7/6.9/6.11): a delta lobe has no
        // solid-angle neighbourhood, so a reconnection to or from one is undefined.  Same predicate
        // as initialMain's x2Valid; keep the two in sync.
        if (isDeltaMaterial(cur.material) || isDeltaMaterial(sceneInfo.materials[xkMatIdx]))
            return out;
        // Visibility of the NEW segment: the base's own segment was traced, this one is not.
        // RESTIR_PT_VISIBILITY_REUSE (BIASED perf option, default 0): a same-pixel static (unshifted)
        // caller may skip this ray when PTReservoir.vis == 1; the default false keeps every existing
        // caller (spatial included) byte-for-byte unchanged.
        if (pushConst.visibility != 0) {
            if (skipConnectionVis) {
                out.visRaySkipped = true;
            } else {
                out.visRayTested = true;
                if (!visibleSegmentPT(cur.hitPos, xkPos)) {
                    out.valid = true;  // defined shift, occluded target (§6.3: w = 0, not a skip)
                    return out;
                }
            }
        }
        beta *= getBSDF(cur.material, wiK, cur.hitNormal, -incoming, cur.TBN, true) * abs(cosPrev);
        pdfProd *= bsdfPdfPT(cur.material, wiK, cur.hitNormal, incoming, cur.TBN);
        // y_k := x_k.
        cur.hitPos    = xkPos;
        cur.hitNormal = xkNormal;
        cur.material  = sceneInfo.materials[xkMatIdx];
        float3 tangent, bitangent;
        orthonormalBasis(xkNormal, tangent, bitangent);
        cur.TBN       = float3x3(tangent, bitangent, xkNormal);
        cur.outgoing  = -wiK;
        cur.incidence = float3(0.0f);
        incoming      = wiK;
        reconnected   = true;
    }
    if (!reconnected)
        return out;

    // ---- 3. suffix head: the ONE segment at y_k, direction = the copied omega_k ------------------
    // Its f_s/cos/pdf must be recomputed because the incoming direction at y_k changed.  The direction
    // itself is a copied variable (the static suffix produces no new sampling density), but the pdf
    // of the technique that generated that segment stays in the contribution (the paper's f/p term at
    // y_k, Course Notes p.33), so it is multiplied into pSource:
    //   * D == k+1: the segment ends on the light vertex, so its density is the one of the technique
    //     base.pathFlags records (BSDF pdf for tech=BSDF, light pdf for tech=NEE) and m_t is the
    //     balance heuristic between them;
    //   * D >  k+1: it is an ordinary BSDF segments (x_{k+1} is a surface vertex), m_t = 1, and the
    //     LAST segment's m_t is already inside L_k.
    const float3 wk = base.rcWi;
    if (!(dot(wk, wk) > 0.5f))
        return out;  // no stored direction => not a reusable sample
    const float3 wkDir = normalize(wk);
    const float  cosK2 = dot(cur.hitNormal, wkDir);
    if (!(cosK2 > 0.0f))
        return out;  // the copied suffix direction went below y_k's horizon under the new incoming
    const float3 fK = getBSDF(cur.material, wkDir, cur.hitNormal, -incoming, cur.TBN, true);
    const float  pBsdfK = bsdfPdfPT(cur.material, wkDir, cur.hitNormal, incoming, cur.TBN);
    float        pK = pBsdfK;
    float        mT = 1.0f;
    if (D == rcId + 1u) {
        // The segment at y_k is the LAST one and it ends on light[0].  Its light pdf is COPIED from
        // the reservoir (rcLightPdf), not recovered from the direction: the segment does not move, so
        // its density does not move -- and the direction -> point inversion is ill-conditioned at
        // grazing light planes (a 2.3e-4 relative error was measured, enough to fail the 1e-5
        // self-check on 44 / 618850 samples).
        const float pLight = base.rcLightPdf;
        if (tech == ReSTIR_PT_TechNee) {
            if (!(pLight > 0.0f))
                return out;  // stored sample was not on light[0]: the NEE technique cannot generate it
            pK = pLight;
            if (pBsdfK + pLight > 0.0f)
                mT = pLight / (pBsdfK + pLight);
        } else if (tech == ReSTIR_PT_TechBsdf) {
            if (!(pBsdfK > 0.0f))
                return out;
            if (pLight > 0.0f && (pBsdfK + pLight) > 0.0f)
                mT = pBsdfK / (pBsdfK + pLight);
        } else {
            return out;  // unknown tech
        }
    } else if (tech != ReSTIR_PT_TechBsdf && tech != ReSTIR_PT_TechNee) {
        return out;  // unknown tech
    } else if (!(pBsdfK > 0.0f)) {
        return out;
    }
    beta *= fK * abs(cosK2);
    pdfProd *= pK;
    // ---- 4. static suffix: multiply the stored L_k (no replay) ------------------------------------
    // L_k is the whole copied suffix radiance from x_{k+1} on (every remaining f_s*cos/p and the last
    // segment's m_t); 0 means "not stored" => not reusable.
    if (!any(base.rcRadiance > float3(0.0f)))
        return out;
    out.f       = beta * base.rcRadiance * mT;
    out.pHat    = luminancePT(out.f);
    out.pSource = pdfProd;
    out.valid   = isfinite(out.pHat) && isfinite(out.pSource) && (out.pHat >= 0.0f);
    return out;
}

// ---------------------------------------------------------------------------------------------
// Direction-identity shift (J = 1): reuse the base's world direction omega from the NEW receiver
// and re-trace it.  This is the valid shift class for samples with NO connectable vertex
// (rcId == 0xFF, i.e. D = 2 and, defensively, any malformed longer path).  It is NOT a
// compensation: it has its own J = 1 and its own target, so MIS must treat it as a candidate.
//
//   f       = getBSDF(receiver, omega) * |dot(n_y, omega)| * Le(x_light) * m_t
//   pSource = base.pSource   (the direction is a copied variable: it produces no new density)
//
// m_t is the technical MIS factor of the segment that produced omega (Course Notes Eq 6.16-6.18),
// re-evaluated at the CURRENT receiver.  evalPathTargetStatic can copy base.rcLightPdf for its
// D == k+1 branch because there y_k := x_k, so the segment does not move; here the segment origin
// moves x1 -> y1, so the light pdf must be the one of the new origin.  For a D = 2 reservoir
// initialMain does not even record rcLightPdf (initial.slang:587 copies it only for D >= 3), so when
// the stored value is absent it is recovered from the exact light hit point with
// light0SolidAnglePdf() -- the same pdf source initialMain used.  A stored positive rcLightPdf still
// wins when it exists.
// ---------------------------------------------------------------------------------------------
bool directionIdentityMt(const PTReservoir base, CallablePayload receiver, float3 dir, float3 hitPos,
                         out float mT, out float pBsdf, out float pLight) {
    const uint tech = (base.pathFlags >> ReSTIR_PT_RcTechShift) & 0xFu;
    mT     = 1.0f;
    // bsdfPdfPT takes the direction ARRIVING at the vertex (outgoing = -incoming), while the payload
    // stores `outgoing` = the direction back toward the previous vertex: pass -outgoing, exactly like
    // evalPathTargetStatic does with its `incoming` variable.
    pBsdf  = bsdfPdfPT(receiver.material, dir, receiver.hitNormal, -receiver.outgoing, receiver.TBN);
    pLight = base.rcLightPdf;
    if (!(pLight > 0.0f)) {
        float3 leAtHit = float3(0.0f);
        if (!light0SolidAnglePdf(receiver.hitPos, hitPos, dir, pLight, leAtHit))
            pLight = 0.0f;
    }
    if (tech == ReSTIR_PT_TechNee) {
        // The NEE technique can only generate a segment that ends on light[0].
        if (!(pLight > 0.0f))
            return false;
        if (pBsdf + pLight > 0.0f)
            mT = pLight / (pBsdf + pLight);
    } else if (tech == ReSTIR_PT_TechBsdf) {
        // pLight == 0 means "the BSDF hit is not on light[0]": the NEE technique cannot generate it
        // and the BSDF hit takes the full weight (m_t = 1), the same rule initialMain applies.
        if (!(pBsdf > 0.0f))
            return false;
        if (pLight > 0.0f && (pBsdf + pLight) > 0.0f)
            mT = pBsdf / (pBsdf + pLight);
    } else {
        return false;  // unknown technique: never guess
    }
    return true;
}

PTPathEval evalPathTargetDirectionIdentity(CallablePayload receiver, const PTReservoir base,
                                           uint maxPathLength) {
    PTPathEval out;
    out.f       = float3(0.0f);
    out.pHat    = 0.0f;
    out.pSource = 0.0f;
    out.valid   = false;
    out.visRayTested  = false;  // no connection-segment ray in this class
    out.visRaySkipped = false;

    const uint D = (base.pathFlags >> ReSTIR_PT_RcPathLenShift) & 0xFu;
    if (D < 1u || D > maxPathLength || D > uint(ReSTIR_PT_MaxPathLength))
        return out;

    // A camera-direct-emissive sample stores omega = (0,0,0): there is no direction to reuse.
    const float3 omega = base.omega;
    if (dot(omega, omega) < 0.5f || any(isnan(omega)) || any(isinf(omega)))
        return out;

    RayDesc ray;
    ray.Origin    = receiver.hitPos + 0.001f * omega;  // same origin epsilon as initialMain
    ray.Direction = omega;
    ray.TMin      = 0.001f;
    ray.TMax      = INFINITE;
    CallablePayload hit;
    hit.randomSeed = receiver.randomSeed;
    hit.outgoing   = -omega;
    hit.isExt      = true;
    int hitMat = -1;
    if (!traceSurfacePT(ray, hit, hitMat))
        return out;  // miss: no emitting vertex => target 0 (never a guess)
    const float3 le = hit.material.emissive;
    if (!any(le > float3(0.0f)))
        return out;

    const float cosY = dot(receiver.hitNormal, omega);
    if (!(cosY > 0.0f))
        return out;  // below the new receiver's horizon: the shift is undefined

    float mT, pBsdf, pLight;
    if (!directionIdentityMt(base, receiver, omega, hit.hitPos, mT, pBsdf, pLight))
        return out;

    const float3 f = getBSDF(receiver.material, omega, receiver.hitNormal, receiver.outgoing,
                             receiver.TBN, true) * abs(cosY) * le * mT;
    out.f       = f;
    out.pHat    = luminancePT(f);
    out.pSource = base.pSource;  // copied direction: no new sampling density
    out.valid   = (out.pHat > 0.0f) && isfinite(out.pHat);
    return out;
}

// ---------------------------------------------------------------------------------------------
// P0.5 reference/secondary branch: evaluate the same target by REPLAYING the whole path (prefix
// from initRandomSeed, reconnection at k, suffix from suffixSeed).  This is the DYNAMIC-scene
// fallback (资料整理 §9.10 L2164: xi_2 only for dynamic scenes) and the reference side of the
// static-vs-replay conservation self-check (RESTIR_PT_TARGET_SELFCHECK).  It is also the only
// branch that can evaluate a sample with rcId == 0xFF (pure random replay, Jacobian 1).
// Returns (f, pSource) in the same split: f / pSource == the path contribution.
// ---------------------------------------------------------------------------------------------
PTPathEval evalPathTargetByReplay(CallablePayload receiver, const PTReservoir base, uint maxPathLength) {
    PTPathEval out;
    out.f       = float3(0.0f);
    out.pHat    = 0.0f;
    out.pSource = 0.0f;
    out.valid   = false;
    out.visRayTested  = false;  // replay traces no connection segment; the switch never skips here
    out.visRaySkipped = false;

    const uint D    = (base.pathFlags >> ReSTIR_PT_RcPathLenShift) & 0xFu;
    const uint tech = (base.pathFlags >> ReSTIR_PT_RcTechShift) & 0xFu;
    const uint rcId = (base.pathFlags >> ReSTIR_PT_RcIdShift) & 0xFFu;
    if (D < 1u || D > maxPathLength || D > uint(ReSTIR_PT_MaxPathLength))
        return out;

    if (D == 1u) {
        if (!any(receiver.material.emissive > float3(0.0f))) return out;
        out.f       = receiver.material.emissive;
        out.pHat    = luminancePT(out.f);
        out.pSource = 1.0f;
        out.valid   = (out.pHat > 0.0f) && isfinite(out.pHat);
        return out;
    }

    const bool hasRc = (rcId != ReSTIR_PT_RcIdNone);
    if (hasRc && (rcId < 2u || rcId + 1u > D))
        return out;

    const SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];

    float3 xkPos    = float3(0.0f);
    float3 xkNormal = float3(0.0f);
    int    xkMatIdx = -1;
    if (hasRc) {
        if (!reconstructVertexPosition(base.rcInstanceID, base.rcPrimIndex, base.rcBary, xkPos))
            return out;
        xkNormal = base.rcNormal;
        if (!(dot(xkNormal, xkNormal) > 0.5f)) {
            float3 geoNormal = float3(0.0f);
            if (!reconstructVertex(base.rcInstanceID, base.rcPrimIndex, base.rcBary, xkPos, geoNormal))
                return out;
            xkNormal = geoNormal;
        }
        xkNormal = normalize(xkNormal);
        xkMatIdx = base.rcMatIdx;
        if (xkMatIdx < 0)
            xkMatIdx = int(sceneInfo.instances[base.rcInstanceID].materialIndex);
        if (xkMatIdx < 0)
            return out;
    }

    CallablePayload cur = receiver;
    cur.randomSeed  = base.initRandomSeed;
    cur.bsdf        = float3(0.0f);
    cur.pdf         = 0.0f;
    cur.incidence   = float3(0.0f);
    float3 incoming = -receiver.outgoing;
    float3 beta     = float3(1.0f);
    float  pdfProd  = 1.0f;
    uint   rng      = base.initRandomSeed;
    const uint H    = D - 1u;
    bool   lastEval = false;

    for (uint hop = 1u; hop <= H; ++hop) {
        const bool isLast  = (hop == H);
        const bool isRcHop = hasRc && (hop + 1u == rcId);

        CallablePayload sample = cur;
        sample.randomSeed = rng;
        sample.outgoing   = -incoming;
        sample.isExt      = true;
        sampleLobe_PT(sample);
        sampleBSDF_PT(sample);
        rng = sample.randomSeed;
        PTNeeSample nee = sampleLight0NEE(cur.hitPos, cur.hitNormal, rng);

        // Test-only negative control mirrored from initialMain (RESTIR_PT_RC_LE_PCT scales the hop-2
        // Le only); 1.0 in production.
        const float leScale = (hop == 2u) ? pushConst.rcLeScale : 1.0f;

        if (isRcHop) {
            const float3 toK   = xkPos - cur.hitPos;
            const float  dCur2 = dot(toK, toK);
            if (!(dCur2 >= ReSTIR_PT_DMin * ReSTIR_PT_DMin))
                return out;
            float3 wiK = toK * rsqrt(dCur2);
            if (all(receiver.hitPos == base.hitPos) && sample.pdf > 0.0f && !any(isnan(sample.incidence))
                && !any(isinf(sample.incidence)))
                wiK = normalize(sample.incidence);
            const float cosPrev = dot(cur.hitNormal, wiK);
            const float cosK    = dot(xkNormal, -wiK);
            if (!(cosPrev > 0.0f) || !(cosK > 0.0f))
                return out;
            if (isDeltaMaterial(cur.material) || isDeltaMaterial(sceneInfo.materials[xkMatIdx]))
                return out;
            if (pushConst.visibility != 0 && !visibleSegmentPT(cur.hitPos, xkPos)) {
                out.valid = true;
                return out;
            }
            beta *= getBSDF(cur.material, wiK, cur.hitNormal, -incoming, cur.TBN, true) * abs(cosPrev);
            pdfProd *= bsdfPdfPT(cur.material, wiK, cur.hitNormal, incoming, cur.TBN);
            cur.hitPos    = xkPos;
            cur.hitNormal = xkNormal;
            cur.material  = sceneInfo.materials[xkMatIdx];
            float3 tangent, bitangent;
            orthonormalBasis(xkNormal, tangent, bitangent);
            cur.TBN       = float3x3(tangent, bitangent, xkNormal);
            cur.outgoing  = -wiK;
            cur.incidence = float3(0.0f);
            incoming      = wiK;
            rng           = base.suffixSeed;
            continue;
        }

        const float3 dir = normalize(sample.incidence);
        if (!(sample.pdf > 0.0f) || any(isnan(dir)) || any(isinf(dir)))
            return out;

        if (!isLast) {
            RayDesc ray;
            ray.Origin    = cur.hitPos + 0.001f * dir;
            ray.Direction = dir;
            ray.TMin      = 0.001f;
            ray.TMax      = INFINITE;
            CallablePayload next;
            next.randomSeed = rng;
            next.outgoing   = -dir;
            next.isExt      = true;
            next.bsdf       = float3(0.0f);
            next.pdf        = 0.0f;
            next.incidence  = float3(0.0f);
            int nextMatIdx  = -1;
            if (!traceSurfacePT(ray, next, nextMatIdx))
                return out;
            if (any(next.material.emissive > float3(0.0f)))
                return out;
            beta *= sample.bsdf * abs(dot(cur.hitNormal, dir));
            pdfProd *= sample.pdf;
            cur      = next;
            incoming = dir;
            continue;
        }

        if (tech == ReSTIR_PT_TechBsdf) {
            RayDesc ray;
            ray.Origin    = cur.hitPos + 0.001f * dir;
            ray.Direction = dir;
            ray.TMin      = 0.001f;
            ray.TMax      = INFINITE;
            CallablePayload next;
            next.randomSeed = rng;
            next.outgoing   = -dir;
            next.isExt      = true;
            next.bsdf       = float3(0.0f);
            next.pdf        = 0.0f;
            next.incidence  = float3(0.0f);
            int nextMatIdx  = -1;
            if (!traceSurfacePT(ray, next, nextMatIdx))
                return out;
            if (!any(next.material.emissive > float3(0.0f)))
                return out;
            beta *= sample.bsdf * abs(dot(cur.hitNormal, dir));
            pdfProd *= sample.pdf;
            float  mBsdf    = 1.0f;
            float  pLightSa = 0.0f;
            float3 leAtHit  = float3(0.0f);
            if (light0SolidAnglePdf(cur.hitPos, next.hitPos, dir, pLightSa, leAtHit)) {
                if (sample.pdf + pLightSa > 0.0f)
                    mBsdf = sample.pdf / (sample.pdf + pLightSa);
            }
            out.f    = beta * next.material.emissive * leScale * mBsdf;
            lastEval = true;
        } else if (tech == ReSTIR_PT_TechNee) {
            if (!nee.valid || !(nee.pLightSa > 0.0f) || !any(nee.Le > float3(0.0f)))
                return out;
            if (!visibleToSample(cur.hitPos, nee.lightPos))
                return out;
            const float3 fBsdf = getBSDF(cur.material, nee.wi, cur.hitNormal, -incoming, cur.TBN, true);
            const float  pBsdf = bsdfPdfPT(cur.material, nee.wi, cur.hitNormal, incoming, cur.TBN);
            float        mNee  = 1.0f;
            if (pBsdf > 0.0f && nee.pLightSa > 0.0f)
                mNee = nee.pLightSa / (pBsdf + nee.pLightSa);
            beta *= fBsdf * nee.cosReceiver;
            pdfProd *= nee.pLightSa;
            out.f    = beta * nee.Le * leScale * mNee;
            lastEval = true;
        } else {
            return out;
        }
        break;
    }

    if (!lastEval)
        return out;
    out.pHat    = luminancePT(out.f);
    out.pSource = pdfProd;
    out.valid   = isfinite(out.pHat) && isfinite(out.pSource) && (out.pHat >= 0.0f);
    return out;
}
// =============================================================================================
// Public entry point of P0.5.  `allowSuffixReplay` selects the branch EXPLICITLY (never an env):
//   * false (default, and what spatial MUST pass): the static-scene copy of (omega_k, L_k).  Same-frame
//     neighbours always see the same suffix geometry, so the suffix never needs a replay there.
//   * true: dynamic-scene suffix replay (evalPathTargetByReplay), for the temporal pass only, when the
//     suffix vertices can move between frames (moving instances / changed L_k).  It is also the
//     reference side of the conservation self-check.
// =============================================================================================
PTPathEval evalPathTarget(CallablePayload receiver, const PTReservoir base, uint maxPathLength,
                         bool allowSuffixReplay = false, bool skipConnectionVis = false) {
    if (allowSuffixReplay)
        return evalPathTargetByReplay(receiver, base, maxPathLength);
    return evalPathTargetStatic(receiver, base, maxPathLength, skipConnectionVis);
}
