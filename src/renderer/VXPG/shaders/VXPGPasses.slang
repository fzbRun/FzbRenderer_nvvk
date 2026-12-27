// VXPG - all compute passes except the integrator (see VXPG.slang).
//
// One module with several entry points, like the reference implementation which has one
// shader per pass. All entry points share the descriptor set / push constant declared in
// VXPGCommon.slang.
#include "renderer/VXPG/shaders/VXPGCommon.slang"

//------------------------------------------------------------------------------------------
// 1) VBuffer: trace the primary ray at the pixel centre and store the shading point.
//------------------------------------------------------------------------------------------
[numthreads(VXPG_THREADGROUP_SIZE_X, VXPG_THREADGROUP_SIZE_Y, 1)]
[shader("compute")]
void vxpgVBufferMain(uint2 threadIndex : SV_DispatchThreadID){
    if (any(threadIndex >= pushConst.screenSize)) return;

    SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    float2 launchID = float2(threadIndex) + 0.5;
    float2 launchSize = float2(pushConst.screenSize);
    float2 clipCoords = launchID / launchSize * 2.0 - 1.0;

    float4 viewCoords = mul(float4(clipCoords, 1.0, 1.0), sceneInfo.projInvMatrix);
    viewCoords /= viewCoords.w;

    RayDesc ray;
    ray.Origin = sceneInfo.cameraPosition;
    ray.Direction = normalize(mul(float4(normalize(viewCoords.xyz), 0.0), sceneInfo.viewInvMatrix).xyz);
    ray.TMin = 0.001;
    ray.TMax = INFINITE;

    VXPGHit hit = VXPG_TraceRay(ray);

    // Keep the superpixel id of the previous frame: when the guiding structure is not rebuilt
    // every frame, this is the only place the assignment survives.
    uint index = threadIndex.y * pushConst.screenSize.x + threadIndex.x;
    const VXPGPixelData previous = pixelData[index];
    // The VPL voxel and the throughput were produced by the injection pass that ran just before
    // this pass (from the previous frame's samples), so they have to survive this overwrite.
    const uint previousVplVoxel = previous.info.z;
    const float4 previousVplPosition = previous.vplPos;
    const float4 previousVplNormal = previous.vplNormal;

    VXPGPixelData pd;
    pd.position = float4(0.0);
    pd.normalMaterial = float4(0.0);
    pd.vplPos = previousVplPosition;
    pd.info = uint4(VXPG_INVALID_INDEX, VXPG_INVALID_INDEX, previousVplVoxel, 0u);
    pd.texCoordsIsExt = float4(0.0f, 0.0f, 0.0f, 0.0f);
    pd.vplNormal = previousVplNormal;

    if (hit.hit){
        pd.position = float4(hit.position, 1.0);
        pd.normalMaterial = float4(hit.normal, asfloat(uint(hit.materialIndex)));
        pd.info.y = VXPG_FlatIndex(VXPG_WorldToVoxelID(hit.position));
        pd.info.w = 1u;
        pd.texCoordsIsExt.xy = hit.texCoords;
        pd.texCoordsIsExt.z = hit.hasTexCoords ? 1.0f : 0.0f;
        pd.texCoordsIsExt.w = hit.frontFacing ? 1.0f : 0.0f;
    }

    pixelData[index] = pd;
    VXPGPixelCompact compact;
    compact.posValid = float4(pd.position.xyz, pd.info.w != 0u ? 1.0 : 0.0);
    compact.normal = float4(pd.normalMaterial.xyz, 0.0);
    pixelCompact[index] = compact;
}

//------------------------------------------------------------------------------------------
// 2) Light injection: place one virtual point light at the 1st indirect vertex of a camera
//    path and accumulate its irradiance into the voxel grid (reference "ImportonInjection").
//------------------------------------------------------------------------------------------
[numthreads(VXPG_THREADGROUP_SIZE_X, VXPG_THREADGROUP_SIZE_Y, 1)]
[shader("compute")]
void vxpgLightInjectMain(uint2 threadIndex : SV_DispatchThreadID){
    if (any(threadIndex >= pushConst.screenSize)) return;

    uint index = threadIndex.y * pushConst.screenSize.x + threadIndex.x;

    // The injection runs BEFORE vBuffer and therefore reads the BSDF samples of the previous frame
    // (supplemental Eq. 8): the guiding distribution must not be conditioned on the samples that
    // the MIS estimator uses this frame, otherwise the balance heuristic is biased. The results are
    // stored in the record so vBuffer can carry them into this frame's record.
    {
        VXPGPixelData previous = pixelData[index];
        previous.info.z = VXPG_INVALID_INDEX;
        previous.vplPos.w = 0.0;
        pixelData[index] = previous;
    }

    SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    // Independent random stream (supplemental Eq. 8): the injected BSDF sample has to be an
    // independent draw from p0, not the very sample the MIS estimator uses for this pixel. With a
    // shared seed the guide distribution is fitted to the estimator's own sample and the balance
    // heuristic becomes biased. This is the cheap variant of "trace two sets of BSDF samples".
    uint seed = xxhash32(uint3(threadIndex, uint(pushConst.randomFrameIndex) ^ 0x9E3779B9u));
    // Reuses the hit record of the previous frame (position / shading normal / material / texcoords /
    // front facing); the camera ray is only needed for the exact outgoing direction.
    float2 launchID = float2(threadIndex) + 0.5;
    float2 launchSize = float2(pushConst.screenSize);
    float2 clipCoords = launchID / launchSize * 2.0 - 1.0;
    float4 viewCoords = mul(float4(clipCoords, 1.0, 1.0), sceneInfo.projInvMatrix);
    viewCoords /= viewCoords.w;

    RayDesc cameraRay;
    cameraRay.Origin = sceneInfo.cameraPosition;
    cameraRay.Direction = normalize(mul(float4(normalize(viewCoords.xyz), 0.0), sceneInfo.viewInvMatrix).xyz);
    cameraRay.TMin = 0.001;
    cameraRay.TMax = INFINITE;

    //VXPGHit primary = VXPG_TraceRay(cameraRay);
    //if (!primary.hit) return;

    VXPGPixelData pd = pixelData[index];
    if (pd.info.w == 0u) return;

    CallablePayload payload;
    VXPG_MakePayload(payload, pd, -cameraRay.Direction, seed, sceneInfo);
    payload.isExt = true;

    BSDF_SAMPLE(payload);
    float3 bsdfCosine = payload.bsdf * abs(dot(payload.incidence, payload.hitNormal));
    if (!(payload.pdf > 0.0) || all(bsdfCosine <= 0.0)) return;

    RayDesc ray = VXPG_SpawnRay(payload.hitPos, payload.hitNormal, payload.incidence);
    VXPGHit hit = VXPG_TraceRay(ray);
    if (!hit.hit) return;
    // A VPL on a back facing surface carries no physical light on the side the path sees it
    // from, and a VPL far outside the camera volume is either unreachable or would waste the
    // voxel grid (the reference implementation uses a camera centred clipmap for this).
    if (!hit.frontFacing) return;
    if (!VXPG_PositionInDomain(hit.position)) return;

    const bool injectionPrevIsExt = payload.isExt;
    VXPG_MakePayload(payload, hit, -payload.incidence, seed, sceneInfo);
    payload.isExt = injectionPrevIsExt;
    float3 radiance = VXPG_DirectionalLightPT(payload, sceneInfo);

    float irradiance = max(max(radiance.x, radiance.y), radiance.z);
    if (!(irradiance > 0.0)) return;

    // Jittered injection: the VPL position is jittered by up to half a voxel (SV Injection Jitter
    // in the panel) before it is quantised, so the per voxel importance becomes a smooth function
    // of the position instead of a hard per voxel count.
    const float3 jitter = float3(rand(seed) - 0.5, rand(seed) - 0.5, rand(seed) - 0.5) * pushConst.VGBVoxelSize * pushConst.padding1;
    int3 voxel = VXPG_WorldToVoxelID(hit.position + jitter);
    uint flat = VXPG_FlatIndex(voxel);
    uint packedIrradiance = uint(irradiance * VXPG_IRRADIANCE_SCALE);
    if (packedIrradiance == 0u) packedIrradiance = 1u;

    InterlockedAdd(voxelIrradiance[flat], packedIrradiance);
    InterlockedAdd(voxelVplCount[flat], 1u);

    // w stores the luminance of paper Eq.(8) average throughput f_r*G*V. It no longer
    // contains radiance or the BSDF sampling pdf; radiance still drives voxel power above.
    pd.vplPos = float4(hit.position, 0.0f);
    pd.vplNormal = float4(hit.normal, 0.0f);
    pd.info.z = flat;
    pixelData[index] = pd;
}

//------------------------------------------------------------------------------------------
// 3) Geometry injection: conservative per triangle voxelization. The triangle is clipped
//    against all six voxel planes with Sutherland-Hodgman; the AABB of the clipped polygon
//    (NOT the triangle AABB clamped to the voxel) is merged into the per-voxel surface
//    bounds, which the guide sampler uses as the spherical voxel shape (paper Sec. 5.1,
//    Fig. 4(c)).
//------------------------------------------------------------------------------------------
[numthreads(64, 1, 1)]
[shader("compute")]
void vxpgGeometryInjectMain(uint threadIndex : SV_DispatchThreadID)
{
    if (threadIndex >= uint(pushConst.triangleCount)) return;

    SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
    Instance instance = sceneInfo.instances[pushConst.instanceIndex];
    Mesh mesh = sceneInfo.meshes[instance.meshIndex];

    if (mesh.dataBuffer == nullptr) return;
    const uint vertexCount = mesh.triMesh.positions.count;
    if (vertexCount == 0u || mesh.triMesh.indices.count == 0u) return;

    int3 indices = getTriangleIndices(mesh.dataBuffer, mesh.triMesh, int(threadIndex));
    if (indices.x < 0 || indices.y < 0 || indices.z < 0) return;
    if (uint(indices.x) >= vertexCount || uint(indices.y) >= vertexCount || uint(indices.z) >= vertexCount) return;

    float3 v0 = getAttribute<float3>(mesh.dataBuffer, mesh.triMesh.positions, uint(indices.x));
    float3 v1 = getAttribute<float3>(mesh.dataBuffer, mesh.triMesh.positions, uint(indices.y));
    float3 v2 = getAttribute<float3>(mesh.dataBuffer, mesh.triMesh.positions, uint(indices.z));
    float3 p0 = mul(float4(v0, 1.0), instance.transform).xyz;
    float3 p1 = mul(float4(v1, 1.0), instance.transform).xyz;
    float3 p2 = mul(float4(v2, 1.0), instance.transform).xyz;

    float3 lo = min(p0, min(p1, p2));
    float3 hi = max(p0, max(p1, p2));

    // Reject triangles that do not overlap the (camera centred) voxel domain: clamping them
    // into the border voxels would write bogus surface bounds there.
    const float3 domainMin = pushConst.VGBStartPos;
    const float3 domainMax = domainMin + float3(2.0 * pushConst.VGBExtent, 2.0 * pushConst.VGBExtent, 2.0 * pushConst.VGBExtent);
    if (any(hi < domainMin) || any(lo > domainMax)) return;

    // Conservative voxel range: the +/- guard in voxel units includes both voxels when a
    // vertex/edge lies exactly on a voxel boundary. Extra empty candidates are discarded by
    // the clipping test below; no triangle intersecting a voxel may be skipped.
    const float voxelSize = pushConst.VGBVoxelSize.x;
    const float rangeGuard = 1e-5f;
    int3 vlo = int3(floor((lo - domainMin) / voxelSize - float3(rangeGuard)));
    int3 vhi = int3(floor((hi - domainMin) / voxelSize + float3(rangeGuard)));
    const int maxVoxel = VXPG_VoxelResolution() - 1;
    vlo = max(vlo, int3(0, 0, 0));
    vhi = min(vhi, int3(maxVoxel, maxVoxel, maxVoxel));
    if (any(vlo > vhi)) return;

    // Every overlapping voxel is visited (the old at-most-4-per-axis / 64-cell lattice
    // subsampling is intentionally removed). Geometry bounds are independent of the light
    // injection epoch, so static geometry can be precomputed before/without fresh VPLs.
    for (int z = vlo.z; z <= vhi.z; ++z)
    for (int y = vlo.y; y <= vhi.y; ++y)
    for (int x = vlo.x; x <= vhi.x; ++x)
    {
        int3 voxel = int3(x, y, z);
        uint flat = VXPG_FlatIndex(voxel);

        float3 vmin = VXPG_VoxelMin(voxel);
        float3 vmax = VXPG_VoxelMax(voxel);

        // Sutherland-Hodgman clip of the triangle against the six voxel planes. A triangle
        // clipped by a convex box has at most 7 vertices; 32 covers boundary duplicates and
        // leaves headroom for the sequential six-plane clip.
        float3 poly[32];
        float3 nextPoly[32];
        poly[0] = p0;
        poly[1] = p1;
        poly[2] = p2;
        int polyCount = 3;
        // ULP-scale conservative guard against float plane vs double-typed scene vertex mismatch on exact voxel boundaries; the final AABB is clamped back to the voxel.
        const float clipGuard = 1e-5f * voxelSize;
        for (int axis = 0; axis < 3 && polyCount > 0; ++axis)
        {
            for (int side = 0; side < 2 && polyCount > 0; ++side)
            {
                const float plane = side == 0 ? (vmin[axis] - clipGuard) : (vmax[axis] + clipGuard);
                int nextCount = 0;
                for (int i = 0; i < polyCount; ++i)
                {
                    float3 a = poly[i];
                    float3 b = poly[(i + 1) % polyCount];
                    float da = (side == 0) ? (a[axis] - plane) : (plane - a[axis]);
                    float db = (side == 0) ? (b[axis] - plane) : (plane - b[axis]);
                    const bool ia = da >= 0.0f;
                    const bool ib = db >= 0.0f;
                    if (ia) nextPoly[nextCount++] = a;
                    if (ia != ib)
                    {
                        const float denom = da - db;
                        const float t = (abs(denom) > 1e-20f) ? (da / denom) : 0.0f;
                        nextPoly[nextCount++] = a + (b - a) * t;
                    }
                }
                polyCount = nextCount;
                for (int i = 0; i < polyCount; ++i) poly[i] = nextPoly[i];
            }
        }
        if (polyCount == 0) continue;

        // AABB of the clipped polygon, after clipping (paper Fig. 4(c)).
        float3 bmin = poly[0];
        float3 bmax = poly[0];
        for (int i = 1; i < polyCount; ++i) { bmin = min(bmin, poly[i]); bmax = max(bmax, poly[i]); }
        bmin = clamp(bmin, vmin, vmax); bmax = clamp(bmax, vmin, vmax);
        float3 qmin = saturate((bmin - vmin) / voxelSize);
        float3 qmax = saturate((bmax - vmin) / voxelSize);
        // Outward quantization: min is rounded down, max rounded up. The packed range uses
        // 0xffffff00 as its scale (exactly representable in float), both here and when
        // decoding in VXPG_VoxelSurfaceBounds.
        const float kMaxQuant = 4294967040.0f;
        uint3 qmn = uint3(min(floor(qmin * kMaxQuant), kMaxQuant));
        uint3 qmx = uint3(min(ceil(qmax * kMaxQuant), kMaxQuant));

        InterlockedMin(voxelBoundMin[flat * 4 + 0], qmn.x);
        InterlockedMin(voxelBoundMin[flat * 4 + 1], qmn.y);
        InterlockedMin(voxelBoundMin[flat * 4 + 2], qmn.z);
        InterlockedMax(voxelBoundMax[flat * 4 + 0], qmx.x);
        InterlockedMax(voxelBoundMax[flat * 4 + 1], qmx.y);
        InterlockedMax(voxelBoundMax[flat * 4 + 2], qmx.z);
        // Fourth component: number of non-empty clipped polygons merged into this voxel.
        // We use it as the explicit "bounds written" flag in the guiding shaders.
        InterlockedAdd(voxelBoundMax[flat * 4 + 3], 1u);
    }
}

//------------------------------------------------------------------------------------------
// 4) Light tree initialization: default internal nodes and leaf nodes (leaf == voxel slot).
//------------------------------------------------------------------------------------------
[numthreads(VXPG_TREE_THREADGROUP_SIZE, 1, 1)]
[shader("compute")]
void vxpgTreeInitMain(uint threadIndex : SV_DispatchThreadID)
{
    if (threadIndex < uint(VXPG_CLUSTER_COUNT)) clusterRoots[threadIndex] = -1;

    uint leafCount = VXPG_LeafCount();
    uint leafStart = VXPG_LeafStartIndex();

    //NOTE: leafVoxel / voxelLeaf / clusterRange are filled by vxpgLeafMapInitMain (separate pass,
    // because this pass reads them).
    if (threadIndex >= VXPG_NodeCount())
        return;

    VXPGTreeNode node;
    node.intensity = 0.0f;
    node.flag = 0u;
    node.parentIdx = VXPG_INVALID_INDEX;
    node.leftIdx = VXPG_INVALID_INDEX;
    node.rightIdx = VXPG_INVALID_INDEX;
    node.voxelSlot = VXPG_INVALID_INDEX;

    if (threadIndex < leafStart)
    {
        treeNodes[threadIndex] = node;
        return;
    }

    uint slot = threadIndex - leafStart;
    uint flat = leafVoxel[slot];
    if (flat == VXPG_INVALID_INDEX)
    {
        // Leaf that no lit voxel was sorted into (the cluster sorted order only fills the first
        // litVoxelCount leaves): keep it empty so the sampler never descends into it.
        treeNodes[threadIndex] = node;
        return;
    }

    node.intensity = VXPG_VoxelImportance(flat);
    node.flag = VXPG_ClusterOfSlot(slot);
    node.voxelSlot = slot;
    treeNodes[threadIndex] = node;
}

//------------------------------------------------------------------------------------------
// 5) Light tree topology: perfect balanced binary tree over all N leaf slots.
//    Node indices are standard heap indices; no radix/LCA topology remains.
//------------------------------------------------------------------------------------------
[numthreads(VXPG_TREE_THREADGROUP_SIZE, 1, 1)]
[shader("compute")]
void vxpgTreeInternalMain(uint threadIndex : SV_DispatchThreadID)
{
    // Perfect balanced binary tree over leaf slots 0..N-1. Node indices are standard heap
    // indices: internal nodes 0..N-2, leaves N-1..2N-2. Because N is a power of two and every
    // cluster owns an aligned block of N/32 slots, each cluster block is an exact subtree.
    const uint leafStart = VXPG_LeafStartIndex();
    if (threadIndex >= leafStart) return;

    const uint left = 2u * threadIndex + 1u;
    const uint right = left + 1u;
    const uint nodeCap = VXPG_NodeCount();
    if (left >= nodeCap || right >= nodeCap)
        return;
    treeNodes[threadIndex].leftIdx = left;
    treeNodes[threadIndex].rightIdx = right;
    treeNodes[left].parentIdx = threadIndex;
    treeNodes[right].parentIdx = threadIndex;
}

//------------------------------------------------------------------------------------------
// 6) Light tree intensities: every leaf adds its importance to all of its ancestors. This
//    replaces the intensity computation of the reference merge pass, which relies on a
//    lock step handshake between the two children threads; that handshake is not guaranteed
//    to publish the child intensity before the parent reads it, which left internal nodes at
//    zero (the guide sampler then aborted most descents). Summing from the leaves with
//    float atomics is order independent and always exact.
//------------------------------------------------------------------------------------------
[numthreads(VXPG_TREE_THREADGROUP_SIZE, 1, 1)]
[shader("compute")]
void vxpgTreeAccumulateMain(uint threadIndex : SV_DispatchThreadID)
{
    uint leafCount = VXPG_LeafCount();
    uint leafStart = VXPG_LeafStartIndex();
    if (threadIndex >= leafCount)
        return;

    uint leafNode = leafStart + threadIndex;
    float intensity = treeNodes[leafNode].intensity;
    if (!(intensity > 0.0))
        return;

    const uint nodeCap = VXPG_NodeCount();
    uint node = treeNodes[leafNode].parentIdx;
    for (int iter = 0; iter < 64; ++iter)
    {
        if (node == VXPG_INVALID_INDEX || node >= nodeCap)
            break;
        InterlockedAdd(treeNodes[node].intensity, intensity);
        node = treeNodes[node].parentIdx;
    }
}
//------------------------------------------------------------------------------------------
// 7) Cluster roots: every cluster owns an aligned N/32 block, an exact subtree of the perfect
//    tree. The root is the smallest node whose leaf range covers clusterRange and can only
//    contain that cluster's leaves (plus zero-weight padding within the same block). One
//    thread per cluster keeps the choice deterministic:
//    the reference's "two children handshake" merge is not, because it relies on cross thread
//    memory ordering and on the two siblings arriving in a specific order.
//------------------------------------------------------------------------------------------
uint2 VXPG_NodeRange(uint node)
{
    const uint leafStart = VXPG_LeafStartIndex();
    if (node >= leafStart)
    {
        const uint slot = node - leafStart;
        return uint2(slot, slot);
    }
    // Heap index i has depth floor(log2(i+1)) and covers an equal contiguous leaf block.
    const uint level = node + 1u;
    const uint depth = uint(firstbithigh(level));
    const uint firstAtDepth = (1u << depth) - 1u;
    const uint block = VXPG_LeafCount() >> depth;
    const uint lo = (node - firstAtDepth) * block;
    return uint2(lo, lo + block - 1u);
}

[numthreads(VXPG_CLUSTER_COUNT, 1, 1)]
[shader("compute")]
void vxpgClusterRootsMain(uint clusterIndex : SV_DispatchThreadID)
{
    if (clusterIndex >= uint(VXPG_CLUSTER_COUNT))
        return;

    const uint leafCount = VXPG_LeafCount();
    const uint leafStart = VXPG_LeafStartIndex();
    const uint2 leafRange = clusterRange[clusterIndex];
    const uint lo = leafRange.x;
    const uint hi = leafRange.y;
    if (hi < lo)
    {
        // Empty cluster (no lit voxel was assigned to it): no root, no weight.
        clusterRoots[clusterIndex] = -1;
        return;
    }

    uint node = 0;
    for (int iter = 0; iter < 64; ++iter)
    {
        if (node >= leafStart)
            break;

        const uint left = treeNodes[node].leftIdx;
        const uint right = treeNodes[node].rightIdx;
        if (left >= VXPG_NodeCount() || right >= VXPG_NodeCount())
            break;
        const uint2 leftRange = VXPG_NodeRange(left);
        const uint2 rightRange = VXPG_NodeRange(right);

        if (leftRange.x <= lo && hi <= leftRange.y)
            node = left;
        else if (rightRange.x <= lo && hi <= rightRange.y)
            node = right;
        else
            break;
    }

    if (node >= VXPG_NodeCount())
    {
        clusterRoots[clusterIndex] = -1;
        return;
    }
    const uint2 range = VXPG_NodeRange(node);
    clusterRoots[clusterIndex] = (range.x <= lo && hi <= range.y) ? int(node) : -1;
}

//------------------------------------------------------------------------------------------
// 7) Superpixel centres (reference gSLICr "InitClusterCenter", without the SLIC iterations).
//------------------------------------------------------------------------------------------
int2 VXPG_SpixelGridSize()
{
    int2 res = int2(pushConst.screenSize);
    int s = max(pushConst.spixelSize, 1);
    return (res + int2(s - 1, s - 1)) / s;
}

//------------------------------------------------------------------------------------------
// 9) Superpixel segmentation, following the SLIC algorithm (Achanta et al. 2012, Algorithm 1),
//    which is what VXPG uses to build the shading point slabs:
//      init     : grid centres, moved to the lowest gradient position in a 3x3 neighbourhood
//      assign   : 2S x 2S search (3x3 cells), SLIC distance, accumulate cluster sums
//      update   : centre = mean of the assigned pixels
//    This port is a tuned variant: three assign/update rounds (the supplemental specifies
//    one assignment from 32x32 tile centres). This remaining fidelity difference is documented
//    in README.md; it changes proposal quality, not the sampler/PDF identity.
//------------------------------------------------------------------------------------------
float VXPG_SpixelGradient(int2 p, int2 res)
{
    float g = 0.0;
    for (int dir = 0; dir < 2; ++dir)
    {
        const int2 axis = (dir == 0) ? int2(1, 0) : int2(0, 1);
        const int2 a = clamp(p + axis, int2(0, 0), res - int2(1, 1));
        const int2 c = clamp(p - axis, int2(0, 0), res - int2(1, 1));
        const VXPGPixelData pa = pixelData[a.y * res.x + a.x];
        const VXPGPixelData pc = pixelData[c.y * res.x + c.x];
        if (pa.info.w == 0u || pc.info.w == 0u)
            continue;
        g += length(pa.position.xyz - pc.position.xyz);
        g += 1.0 - clamp(dot(normalize(pa.normalMaterial.xyz), normalize(pc.normalMaterial.xyz)), -1.0, 1.0);
    }
    return g;
}

[numthreads(64, 1, 1)]
[shader("compute")]
void vxpgSpixelCentersMain(uint2 threadIndex : SV_DispatchThreadID)
{
    const int2 grid = VXPG_SpixelGridSize();
    if (any(int2(threadIndex) >= grid)) return;

    const int2 res = int2(pushConst.screenSize);
    const int s = max(pushConst.spixelSize, 1);
    const int2 base = int2(threadIndex) * s;
    int2 center = min(base + int2(s / 2, s / 2), res - int2(1, 1));

    // SLIC initialisation: move the centre to the lowest gradient position in its 3x3 window.
    float bestGradient = 1e30;
    int2 best = center;
    for (int dy = -1; dy <= 1; ++dy)
    {
        for (int dx = -1; dx <= 1; ++dx)
        {
            const int2 p = clamp(center + int2(dx, dy), int2(0, 0), res - int2(1, 1));
            if (pixelData[p.y * res.x + p.x].info.w == 0u) continue;
            const float g = VXPG_SpixelGradient(p, res);
            if (g < bestGradient){
                bestGradient = g;
                best = p;
            }
        }
    }

    const int id = int(threadIndex.y) * grid.x + int(threadIndex.x);
    VXPGSpixelInfo info;
    info.pos = float4(0.0);
    info.normal = float4(0.0);
    info.center = float2(best);
    info.noPixels = 0;
    info.id = id;

    VXPGPixelData pd = pixelData[best.y * res.x + best.x];
    int2 chosen = best;
    if (pd.info.w == 0u)
    {
        // background centre: use the first valid pixel inside the cell (coarse scan)
        [loop]
        for (int yy = base.y; yy < min(base.y + s, res.y); yy += 4)
        {
            [loop]
            for (int xx = base.x; xx < min(base.x + s, res.x); xx += 4)
            {
                const VXPGPixelData candidate = pixelData[yy * res.x + xx];
                if (candidate.info.w != 0u)
                {
                    pd = candidate;
                    chosen = int2(xx, yy);
                    break;
                }
            }
            if (pd.info.w != 0u)
                break;
        }
    }
    if (pd.info.w != 0u)
    {
        info.center = float2(chosen);
        info.pos = float4(pd.position.xyz, 1.0);          // w = sample count
        info.normal = float4(normalize(pd.normalMaterial.xyz), 0.0);
        info.noPixels = 1;
    }
    spixelInfo[id] = info;
}

// The 3x3 candidate superpixels are the same for every thread of a workgroup (a 16x16 group fits
// inside one cell whenever the superpixel size is a multiple of 16), so they are staged once per
// group in shared memory. That removes the 9 global loads of the 48 byte VXPGSpixelInfo per pixel
// which dominated the Nsight capture (LSU global load 81% + LG throttle 40%).
groupshared VXPGSpixelInfo sCandidates[9];
// Screen space centres of the candidates: the early-out only needs these eight bytes, so the full
// 48 byte struct is read from shared memory only for the (usually one or two) candidates that
// survive the bound test.
groupshared float2 sCenters[9];

[numthreads(VXPG_THREADGROUP_SIZE_X, VXPG_THREADGROUP_SIZE_Y, 1)]
[shader("compute")]
void vxpgSpixelAssignMain(uint2 threadIndex : SV_DispatchThreadID, uint2 groupIndex : SV_GroupID,
                          uint groupThreadIndex : SV_GroupIndex)
{
    const int2 grid = VXPG_SpixelGridSize();
    const int s = max(pushConst.spixelSize, 1);
    const int2 groupOrigin = int2(groupIndex) * int2(VXPG_THREADGROUP_SIZE_X, VXPG_THREADGROUP_SIZE_Y);
    const int2 groupCell = clamp(groupOrigin / s, int2(0, 0), grid - int2(1, 1));

    // Stage the 3x3 neighbourhood of the group's cell (nine threads, one each).
    if (groupThreadIndex < 9u)
    {
        const int2 offset = int2(int(groupThreadIndex % 3u) - 1, int(groupThreadIndex / 3u) - 1);
        const int2 tile = clamp(groupCell + offset, int2(0, 0), grid - int2(1, 1));
        const VXPGSpixelInfo info = spixelInfo[tile.y * grid.x + tile.x];
        sCandidates[groupThreadIndex] = info;
        sCenters[groupThreadIndex] = info.center;
    }
    GroupMemoryBarrierWithGroupSync();

    if (any(threadIndex >= pushConst.screenSize))
        return;

    const uint index = threadIndex.y * pushConst.screenSize.x + threadIndex.x;
    const VXPGPixelCompact pix = pixelCompact[index];
    if (pix.posValid.w == 0.0)
        return;

    const int2 cell = clamp(int2(threadIndex) / s, int2(0, 0), grid - int2(1, 1));
    const float3 pixPos = pix.posValid.xyz;
    const float3 pixNormal = normalize(pix.normal.xyz);
    const float2 pixXY = float2(threadIndex);

    // The staged candidates are valid for the whole group when it does not cross a cell boundary
    // (always true while the superpixel size is a multiple of the group size). The decision is taken
    // per group so that every thread takes the same path and the warp reduction below can use the
    // uniform group cell.
    const bool stageValid = ((s % VXPG_THREADGROUP_SIZE_X) == 0)
                         || (groupOrigin.x / s == (groupOrigin.x + VXPG_THREADGROUP_SIZE_X - 1) / s);
    const bool useStage = stageValid
                       && ((s % VXPG_THREADGROUP_SIZE_Y) == 0
                           || (groupOrigin.y / s == (groupOrigin.y + VXPG_THREADGROUP_SIZE_Y - 1) / s));

    // The full distance is screenTerm + worldTerm and both terms are non negative, so a candidate
    // whose screen term alone already exceeds the best distance cannot win: it is rejected without
    // touching its position/normal. The centre candidate is tested first (order table below) so the
    // bound is tight for the remaining eight, which is where most of the savings come from.
    static const uint kSearchOrder[9] = { 4u, 3u, 1u, 5u, 7u, 0u, 2u, 6u, 8u };
    const float invS  = 1.0f / (1.4242f * float(s));
    const float invS2 = invS * invS;

    float best = 1e30;
    int bestId = -1;
    uint bestSlot = 0u;
    for (uint k = 0u; k < 9u; ++k)
    {
        const uint slot = kSearchOrder[k];
        const int2 offset = int2(int(slot % 3u) - 1, int(slot / 3u) - 1);
        const int2 tile = clamp(cell + offset, int2(0, 0), grid - int2(1, 1));
        const int id = tile.y * grid.x + tile.x;

        // Screen bound first: it only needs the compact centre, so the 48 byte candidate record is
        // touched only when the candidate can still win.
        const float2 center = useStage ? sCenters[slot] : spixelInfo[id].center;
        const float2 dXY = pixXY - center;
        if (dot(dXY, dXY) * invS2 >= best)
            continue;   // the world term can only make it larger

        const VXPGSpixelInfo info = useStage ? sCandidates[slot] : spixelInfo[id];
        if (info.pos.w <= 0.0)
            continue;

        const float distance = VXPG_SpixelDistance(pixPos, pixNormal, pixXY, info);
        if (distance < best)
        {
            best = distance;
            bestId = id;
            bestSlot = slot;
        }
    }

    if (bestId < 0)
    {
        pixelSpixelId[index] = VXPG_INVALID_INDEX;
        return;
    }

    // Accumulate the SLIC sums. Nine per pixel float atomics were the second hottest spot in the
    // Nsight capture, so the contributions are reduced per warp and per candidate slot first: the
    // atomics are then issued once per warp (usually for two or three slots) instead of nine times
    // per pixel.
    if (useStage)
    {
        for (uint slot = 0u; slot < 9u; ++slot)
        {
            const bool mine = (bestSlot == slot);
            // The count is wave uniform, so the guarded reductions below are executed by the whole
            // wave or by none of it. Reducing only the non empty slots cuts the warp level
            // instructions from 4 per slot (36) down to about 4 per occupied slot (usually 1-2).
            const uint count = WaveActiveSum(mine ? 1u : 0u);
            if (count == 0u)
                continue;
            const float3 posSum = WaveActiveSum(mine ? pixPos : float3(0.0));
            const float3 nrmSum = WaveActiveSum(mine ? pixNormal : float3(0.0));
            const float2 xySum  = WaveActiveSum(mine ? pixXY : float2(0.0));

            if (WaveIsFirstLane())
            {
                const int2 offset = int2(int(slot % 3u) - 1, int(slot / 3u) - 1);
                const int2 tile = clamp(groupCell + offset, int2(0, 0), grid - int2(1, 1));
                const int id = tile.y * grid.x + tile.x;
                InterlockedAdd(spixelAccum[id].posSum.x, posSum.x);
                InterlockedAdd(spixelAccum[id].posSum.y, posSum.y);
                InterlockedAdd(spixelAccum[id].posSum.z, posSum.z);
                InterlockedAdd(spixelAccum[id].posSum.w, float(count));
                InterlockedAdd(spixelAccum[id].normalSum.x, nrmSum.x);
                InterlockedAdd(spixelAccum[id].normalSum.y, nrmSum.y);
                InterlockedAdd(spixelAccum[id].normalSum.z, nrmSum.z);
                InterlockedAdd(spixelAccum[id].xySum.x, xySum.x);
                InterlockedAdd(spixelAccum[id].xySum.y, xySum.y);
            }
        }
    }
    else
    {
        // rare fallback (group crosses a cell boundary): per thread atomics
        InterlockedAdd(spixelAccum[bestId].posSum.x, pixPos.x);
        InterlockedAdd(spixelAccum[bestId].posSum.y, pixPos.y);
        InterlockedAdd(spixelAccum[bestId].posSum.z, pixPos.z);
        InterlockedAdd(spixelAccum[bestId].posSum.w, 1.0);
        InterlockedAdd(spixelAccum[bestId].normalSum.x, pixNormal.x);
        InterlockedAdd(spixelAccum[bestId].normalSum.y, pixNormal.y);
        InterlockedAdd(spixelAccum[bestId].normalSum.z, pixNormal.z);
        InterlockedAdd(spixelAccum[bestId].xySum.x, pixXY.x);
        InterlockedAdd(spixelAccum[bestId].xySum.y, pixXY.y);
    }

    pixelSpixelId[index] = uint(bestId);
}

// Centre = mean of the assigned pixels; the sums are cleared for the next iteration.
[numthreads(64, 1, 1)]
[shader("compute")]
void vxpgSpixelUpdateMain(uint2 threadIndex : SV_DispatchThreadID)
{
    const int2 grid = VXPG_SpixelGridSize();
    if (any(int2(threadIndex) >= grid))
        return;

    const int id = int(threadIndex.y) * grid.x + int(threadIndex.x);
    VXPGSpixelAccum acc = spixelAccum[id];
    VXPGSpixelInfo info = spixelInfo[id];
    const int count = int(acc.posSum.w);
    if (count > 0)
    {
        const float invCount = 1.0 / float(count);
        info.pos = float4(acc.posSum.xyz * invCount, 1.0);
        info.normal = float4(normalize(acc.normalSum.xyz), 0.0);
        info.center = acc.xySum * invCount;
        info.noPixels = count;
    }
    else
    {
        // Keep the previous centre: an emptied cluster must be able to attract pixels again on the
        // next iteration (zeroing it made it permanently dead).
        info.noPixels = max(info.noPixels, 0);
    }
    spixelInfo[id] = info;

    // reset the sums for the next iteration
    acc.posSum = float4(0.0);
    acc.normalSum = float4(0.0);
    acc.xySum = float2(0.0);
    spixelAccum[id] = acc;
}


//------------------------------------------------------------------------------------------
// 9) Paper Section 5.2 preparation: group shading points by SP and injected VPLs by SV.
//    The counts are turned into prefix offsets, then the same buffers become fill cursors.
//------------------------------------------------------------------------------------------
[numthreads(VXPG_THREADGROUP_SIZE_X, VXPG_THREADGROUP_SIZE_Y, 1)]
[shader("compute")]
void vxpgSpixelMemberCountMain(uint2 threadIndex : SV_DispatchThreadID)
{
    if (any(threadIndex >= pushConst.screenSize))
        return;
    const uint pixel = threadIndex.y * pushConst.screenSize.x + threadIndex.x;
    const VXPGPixelData pd = pixelData[pixel];
    const uint sp = pixelSpixelId[pixel];
    if (sp < uint(pushConst.spixelCount))
    {
        if (pd.info.w != 0u)
            InterlockedAdd(spixelMemberCursor[sp], 1u);
        if (pd.info.z != VXPG_INVALID_INDEX)
        {
            const uint slot = VXPG_VoxelLeafSlot(VXPG_ReconstructIndex(pd.info.z));
            const int cluster = VXPG_ClusterOfLeafSlot(slot);
            if (cluster >= 0 && cluster < VXPG_CLUSTER_COUNT)
                InterlockedAdd(svVplCursor[uint(cluster)], 1u);
        }
    }
}

[numthreads(1, 1, 1)]
[shader("compute")]
void vxpgMemberOffsetsMain(uint threadIndex : SV_DispatchThreadID)
{
    if (threadIndex != 0u)
        return;
    uint offset = 0u;
    for (uint sp = 0u; sp < uint(pushConst.spixelCount); ++sp)
    {
        spixelMemberOffset[sp] = offset;
        offset += spixelMemberCursor[sp];
        spixelMemberCursor[sp] = spixelMemberOffset[sp];
    }
    spixelMemberOffset[uint(pushConst.spixelCount)] = offset;

    uint vplOffset = 0u;
    for (uint sv = 0u; sv < uint(VXPG_CLUSTER_COUNT); ++sv)
    {
        svVplOffset[sv] = vplOffset;
        vplOffset += svVplCursor[sv];
        svVplCursor[sv] = svVplOffset[sv];
    }
    svVplOffset[uint(VXPG_CLUSTER_COUNT)] = vplOffset;
}

[numthreads(VXPG_THREADGROUP_SIZE_X, VXPG_THREADGROUP_SIZE_Y, 1)]
[shader("compute")]
void vxpgMemberFillMain(uint2 threadIndex : SV_DispatchThreadID)
{
    if (any(threadIndex >= pushConst.screenSize))
        return;
    const uint pixel = threadIndex.y * pushConst.screenSize.x + threadIndex.x;
    const VXPGPixelData pd = pixelData[pixel];
    const uint sp = pixelSpixelId[pixel];
    if (sp < uint(pushConst.spixelCount))
    {
        if (pd.info.w != 0u)
        {
            uint slot = 0u;
            InterlockedAdd(spixelMemberCursor[sp], 1u, slot);
            spixelMemberList[slot] = pixel;
        }
        if (pd.info.z != VXPG_INVALID_INDEX)
        {
            const uint leafSlot = VXPG_VoxelLeafSlot(VXPG_ReconstructIndex(pd.info.z));
            const int cluster = VXPG_ClusterOfLeafSlot(leafSlot);
            if (cluster >= 0 && cluster < VXPG_CLUSTER_COUNT)
            {
                uint slot = 0u;
                InterlockedAdd(svVplCursor[uint(cluster)], 1u, slot);
                svVplList[slot] = pixel;
            }
        }
    }
}

//------------------------------------------------------------------------------------------
// 10) Paper Eq.(8): 32 deterministic pairs per SP-SV.  Each pair uses x1=(position, normal,
//     BSDF material, camera outgoing) and x2=(injected position, preserved normal), strictly
//     rejects either back-facing side, traces binary visibility, and averages luminance(fr*G*V).
//     The treeNode intensity is the Eq.(7) sum of Phi; leafWeight = Tbar * totalPower(SV).
//------------------------------------------------------------------------------------------
[numthreads(64, 1, 1)]
[shader("compute")]
void vxpgTopThroughputMain(uint threadIndex : SV_DispatchThreadID)
{
    const uint pairCount = uint(pushConst.spixelCount) * uint(VXPG_CLUSTER_COUNT);
    if (threadIndex >= pairCount)
        return;
    const uint sp = threadIndex / uint(VXPG_CLUSTER_COUNT);
    const uint sv = threadIndex % uint(VXPG_CLUSTER_COUNT);
    const uint spBegin = spixelMemberOffset[sp];
    const uint spEnd = spixelMemberOffset[sp + 1u];
    const uint svBegin = svVplOffset[sv];
    const uint svEnd = svVplOffset[sv + 1u];
    const uint nsp = spEnd - spBegin;
    const uint nsv = svEnd - svBegin;

    float tbar = 0.0;
    if (nsp > 0u && nsv > 0u)
    {
        SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];
        const float2 launchSize = float2(pushConst.screenSize);
        for (uint k = 0u; k < 32u; ++k)
        {
            const uint h1 = xxhash32(uint3(sp, sv ^ 0x85ebca6bu,
                k * 2u + uint(pushConst.frameIndex) * 0x9e3779b9u));
            const uint h2 = xxhash32(uint3(sp ^ 0xc2b2ae35u, sv,
                k * 2u + 1u + uint(pushConst.frameIndex) * 0x27d4eb2fu));
            const uint bin1 = (k * nsp) / 32u;
            const uint bin1n = max(((k + 1u) * nsp) / 32u - bin1, 1u);
            const uint bin2 = (k * nsv) / 32u;
            const uint bin2n = max(((k + 1u) * nsv) / 32u - bin2, 1u);
            const uint i1 = min(bin1 + (h1 % bin1n), nsp - 1u);
            const uint i2 = min(bin2 + (h2 % bin2n), nsv - 1u);

            const uint pixel1 = spixelMemberList[spBegin + i1];
            const uint pixel2 = svVplList[svBegin + i2];
            const VXPGPixelData pd1 = pixelData[pixel1];
            const VXPGPixelData pd2 = pixelData[pixel2];
            const float3 n1 = pd1.normalMaterial.xyz;
            const float3 n2 = pd2.vplNormal.xyz;
            if (length(n1) < 0.5 || length(n2) < 0.5)
                continue;
            const float3 delta = pd2.vplPos.xyz - pd1.position.xyz;
            const float dist2 = dot(delta, delta);
            if (!(dist2 > 1e-8f))
                continue;
            const float dist = sqrt(dist2);
            const float3 wi = delta / dist;
            const float cos1 = dot(n1, wi);
            const float cos2 = dot(n2, -wi);
            if (!(cos1 > 0.0 && cos2 > 0.0))
                continue;

            const uint2 pixCoord = uint2(pixel1 % pushConst.screenSize.x,
                                         pixel1 / pushConst.screenSize.x);
            const float2 launchID = float2(pixCoord) + 0.5;
            const float2 clipCoords = launchID / launchSize * 2.0 - 1.0;
            float4 viewCoords = mul(float4(clipCoords, 1.0, 1.0), sceneInfo.projInvMatrix);
            viewCoords /= viewCoords.w;
            const float3 outgoing = -normalize(mul(float4(normalize(viewCoords.xyz), 0.0),
                                                    sceneInfo.viewInvMatrix).xyz);
            CallablePayload p;
            const uint pseed = xxhash32(uint3(pixel1, pixel2, k ^ uint(pushConst.frameIndex)));
            VXPG_MakePayload(p, pd1, outgoing, pseed, sceneInfo);
            p.isExt = true;
            const float3 fr = getBSDF(p.material, wi, n1, outgoing, p.TBN, p.isExt);
            const float3 throughputRGB = fr * (cos1 * cos2 / max(dist2, 1e-12f));
            const float tPair = dot(throughputRGB, float3(0.2126, 0.7152, 0.0722));

            RayDesc visRay = VXPG_SpawnRay(pd1.position.xyz, n1, wi);
            visRay.TMax = dist - 0.002f;
            const bool visible = visRay.TMax > visRay.TMin && !VXPG_TraceRay(visRay).hit;
            if (visible && tPair > 0.0 && !isnan(tPair) && !isinf(tPair))
                tbar += tPair;
        }
        tbar /= 32.0;
    }

    if (!(tbar >= 0.0) || isnan(tbar) || isinf(tbar))
        tbar = 0.0;
    float totalPower = 0.0;
    const int root = clusterRoots[sv];
    if (root >= 0)
        totalPower = max(treeNodes[uint(root)].intensity, 0.0);
    float weight = tbar * totalPower;
    if (!(weight >= 0.0) || isnan(weight) || isinf(weight) || !(totalPower > 0.0))
        weight = 0.0;
    spixelSvThroughput[threadIndex] = tbar;
    spixelClusterWeight[threadIndex] = weight;
}

//------------------------------------------------------------------------------------------
// 11) Per superpixel top level tree (32 leaves, same 64 float heap layout as the reference).
//     Leaves are the exact Tbar*power values; no global prior and no minimum floor.
//------------------------------------------------------------------------------------------
[numthreads(64, 1, 1)]
[shader("compute")]
void vxpgTopLevelMain(uint threadIndex : SV_DispatchThreadID)
{
    if (int(threadIndex) >= pushConst.spixelCount)
        return;

    int spixel = int(threadIndex);
    int offset = spixel * VXPG_TOP_LEVEL_STRIDE;

    float local[VXPG_TOP_LEVEL_STRIDE];
    for (int i = 0; i < VXPG_TOP_LEVEL_STRIDE; ++i)
        local[i] = 0.0;

    for (int c = 0; c < VXPG_CLUSTER_COUNT; ++c)
    {
        const float w = spixelClusterWeight[spixel * VXPG_CLUSTER_COUNT + c];
        local[VXPG_TOP_LEVEL_LEAF_OFFSET + c] = (w >= 0.0) ? w : 0.0;
    }

    // Bottom up sums of the complete binary heap: the 32 leaves live at indices
    // VXPG_TOP_LEVEL_LEAF_OFFSET .. +31, so the first level to reduce is 31.
    for (int i = VXPG_TOP_LEVEL_LEAF_OFFSET - 1; i >= 1; --i)
        local[i] = local[i * 2] + local[i * 2 + 1];

    for (int i = 0; i < VXPG_TOP_LEVEL_STRIDE; ++i)
        topLevelTree[offset + i] = local[i];
}

//------------------------------------------------------------------------------------------
// Leaf order indirection: identity mapping + Morton contiguous cluster ranges. Step 1 of the
// visibility clustering work; everything downstream (light tree init, cluster roots, guide
// sampling, pdf) reads these buffers, so exchanging the identity order for a KMPP order later
// does not touch the samplers. Separate pass because the tree init reads what this writes.
//------------------------------------------------------------------------------------------
[numthreads(64, 1, 1)]
[shader("compute")]
void vxpgLeafMapInitMain(uint threadIndex : SV_DispatchThreadID)
{
    const uint leafCount = VXPG_LeafCount();
    if (threadIndex < leafCount)
    {
        const uint flatId = VXPG_FlatIndex(VXPG_SlotToVoxel(threadIndex));
        leafVoxel[threadIndex] = flatId;
        voxelLeaf[flatId] = threadIndex;
    }
    if (threadIndex < uint(VXPG_CLUSTER_COUNT))
    {
        const uint perCluster = max(1u, leafCount / uint(VXPG_CLUSTER_COUNT));
        const uint lo = threadIndex * perCluster;
        clusterRange[threadIndex] = uint2(lo, min(lo + perCluster - 1u, leafCount - 1u));
    }
}

//------------------------------------------------------------------------------------------
// Visibility clustering (paper Section 5.2, MRCS): 128 stratified jittered representative
// shading points, one 128 bit visibility signature per lit voxel, KMPP clustering into
// VXPG_CLUSTER_COUNT clusters, and a cluster sorted leaf order so that every cluster is a
// contiguous leaf range (which keeps the existing cluster root / pdf code valid).
//------------------------------------------------------------------------------------------
[numthreads(128, 1, 1)]
[shader("compute")]
void vxpgRepSPMain(uint threadIndex : SV_DispatchThreadID)
{
    if (threadIndex >= uint(VXPG_REP_SP_COUNT)) return;

    const uint2 cells = uint2(16, 8);
    const uint2 cell = uint2(threadIndex % cells.x, threadIndex / cells.x);
    uint seed = xxhash32(uint3(threadIndex, uint(pushConst.randomFrameIndex), 0x5eed1234u));
    const float2 cellSize = float2(pushConst.screenSize) / float2(cells);
    const float2 pos = cellSize * (float2(cell) + float2(rand(seed), rand(seed)));
    const uint2 px = min(uint2(pos), max(pushConst.screenSize - uint2(1, 1), uint2(0, 0)));

    VXPGPixelData pd = pixelData[px.y * pushConst.screenSize.x + px.x];
    repSP[threadIndex] = float4(pd.position.xyz, (pd.info.w != 0u) ? 1.0 : 0.0);
}

groupshared uint groupLitVoxelCount;
groupshared uint groupLitVoxelOffset;
[numthreads(1024, 1, 1)]
[shader("compute")]
void vxpgLitVoxelSortMain(uint threadIndex: SV_DispatchThreadID, uint threadGroupIndex: SV_GroupID, uint groupThreadIndex: SV_GroupThreadID) {
    if (groupThreadIndex == 0) groupLitVoxelCount = 0u;
    GroupMemoryBarrierWithGroupSync();

    bool lit = threadIndex >= VXPG_VoxelCount() ? false : voxelVplCount[threadIndex] > 0u;
    uint listIndex = 0u;
    {
        uint warpLitVoxelCount = WaveActiveCountBits(lit);
        uint warpLitVoxelOffset = 0u;
        if ((groupThreadIndex & 31) == 0) InterlockedAdd(groupLitVoxelCount, warpLitVoxelCount, warpLitVoxelOffset);
        GroupMemoryBarrierWithGroupSync();
        if (groupThreadIndex == 0) InterlockedAdd(litVoxelCount[0], groupLitVoxelCount, groupLitVoxelOffset);
        GroupMemoryBarrierWithGroupSync();

        listIndex = WavePrefixCountBits(lit);
        listIndex += WaveReadLaneFirst(warpLitVoxelOffset);
        listIndex += groupLitVoxelOffset;
    }
    if (lit) litVoxelList[listIndex] = threadIndex;
}

groupshared uint groupWords[VXPG_SIGNATURE_WORDS];
// B2a: persistent grid-stride version of the signature pass. The host now launches at most
// 1024 groups instead of voxelCount groups; each group handles lit voxel indices
// groupID, groupID+gridDim.x, ... until litCount. Every lit voxel is still processed and
// writes the same voxelSignature[flat]; only the launch/empty-group overhead changes.
[numthreads(128, 1, 1)]
[shader("compute")]
void vxpgSignatureMain(uint threadIndex: SV_DispatchThreadID, uint threadGroupIndex: SV_GroupID, uint groupThreadIndex: SV_GroupThreadID) {
    const uint litCount = litVoxelCount[0];
    if (threadIndex == 0) {
        globalInfo[0].cmd.x = 1;   // the mean stage runs as a single 1024 thread group
        globalInfo[0].cmd.y = 1; globalInfo[0].cmd.z = 1;
    }
    // Host launches min(voxelCount, 1024) groups; a constant stride also covers smaller grids.
    const uint gridGroups = 1024u;
    for (uint workGroup = threadGroupIndex; workGroup < litCount; workGroup += gridGroups) {
        if (groupThreadIndex < 4) groupWords[groupThreadIndex] = 0u;
        GroupMemoryBarrierWithGroupSync();
        const uint voxelFlat = litVoxelList[workGroup];
        const int3 voxel = VXPG_ReconstructIndex(voxelFlat);
        const float3 center = 0.5 * (VXPG_VoxelMin(voxel) + VXPG_VoxelMax(voxel));
        const int repSpIndex = groupThreadIndex;
        const float4 sp = repSP[repSpIndex];
        if (sp.w != 0.0) {
            const float3 toVoxel = center - sp.xyz;
            const float dist = length(toVoxel);
            if (dist > 1e-4) {
                RayDesc ray;
                ray.Direction = toVoxel / dist;
                ray.Origin = sp.xyz + ray.Direction * 1e-3;
                ray.TMin = 0.0;
                ray.TMax = dist * 0.999;
                if (!VXPG_TraceRay(ray).hit)
                    groupWords[repSpIndex >> 5u] |= (1u << (repSpIndex & 31u));
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (groupThreadIndex == 0)
            voxelSignature[voxelFlat] = uint4(groupWords[0], groupWords[1], groupWords[2], groupWords[3]);
        GroupMemoryBarrierWithGroupSync();
    }
}

groupshared float3 groupMean;
groupshared float3 warpMeans[32];
[numthreads(1024, 1, 1)]
[shader("compute")]
void vxpgClusterSeedMain_1(uint threadIndex: SV_DispatchThreadID, uint threadGroupIndex: SV_GroupID, uint groupThreadIndex: SV_GroupThreadID){
    const uint litCount = litVoxelCount[0];
    if (litCount == 0u) {
        for (uint c = 0; c < uint(VXPG_CLUSTER_COUNT); ++c) clusterCentroid[c] = uint4(0u, 0u, 0u, 0u);
        return;
    }
    if (groupThreadIndex == 0) groupMean = float3(0.0);
    GroupMemoryBarrierWithGroupSync();

    // Sum the lit voxel centres. A single 1024 thread group loops over the list (at most
    // voxelCount / 1024 iterations per thread), so no (unsupported) floating point
    // atomics are needed: the reduction is a wave sum plus a groupshared warp table.
    float3 local = float3(0.0);
    for (uint i = threadIndex; i < litCount; i += 1024u) {
        const int3 v = VXPG_ReconstructIndex(litVoxelList[i]);
        local += 0.5 * (VXPG_VoxelMin(v) + VXPG_VoxelMax(v));
    }
    local = WaveActiveSum(local);
    if ((groupThreadIndex & 31) == 0)
        warpMeans[groupThreadIndex >> 5] = local;
    GroupMemoryBarrierWithGroupSync();

    if (groupThreadIndex == 0) {
        float3 total = float3(0.0);
        for (uint w = 0; w < 32u; ++w)
            total += warpMeans[w];
        globalInfo[0].globalMean = total;
        globalInfo[0].cmd.x = 1;   // the seed selection stage runs as a single 32 thread group
        globalInfo[0].cmd.y = 1;
        globalInfo[0].cmd.z = 1;
    }
}

// Supplemental Eq. (4): distR(p, q) = countbits(R_p ^ R_q) + w_E * |E_p - E_q|. The irradiance
// term keeps the clustering informative when the signatures are degenerate (every lit voxel is
// invisible from the 128 representative screen points, so every XOR is 0): the voxels still differ
// in brightness.
float VXPG_ClusterDistance(uint4 sigA, float eA, uint4 sigB, float eB)
{
    return float(VXPG_HammingWeight(sigA, sigB)) + max(pushConst.kmppWeightE, 0.0f) * abs(eA - eB);
}

uint VXPG_HammingWeight(uint4 a, uint4 b)
{
    return countbits(a.x ^ b.x) + countbits(a.y ^ b.y) + countbits(a.z ^ b.z) + countbits(a.w ^ b.w);
}

groupshared uint4 groupCentroid[VXPG_CLUSTER_COUNT];
groupshared float groupCentroidE[VXPG_CLUSTER_COUNT];
[numthreads(32, 1, 1)]
[shader("compute")]
void vxpgClusterSeedMain_2(uint threadIndex : SV_DispatchThreadID)
{
    const uint litCount = litVoxelCount[0];
    if (litCount == 0u){
        for (uint c = 0; c < uint(VXPG_CLUSTER_COUNT); ++c) clusterCentroid[c] = uint4(0u, 0u, 0u, 0u);
        return;
    }

    // First seed: the lit voxel closest to the mean position (deterministic starting point).
    float3 mean = globalInfo[0].globalMean;
    mean /= float(litCount);

    float best = 1e30;
    uint firstVoxel = litVoxelList[0];
    for (uint i = threadIndex; i < litCount; i += 32)
    {
        const int3 v = VXPG_ReconstructIndex(litVoxelList[i]);
        const float d = distance(0.5 * (VXPG_VoxelMin(v) + VXPG_VoxelMax(v)), mean);
        if (d < best) { best = d; firstVoxel = litVoxelList[i]; }
    }
    float warpBest = WaveActiveMin(best);
    if (best == warpBest && WavePrefixCountBits(best == warpBest) == 0)
    {
        groupCentroid[0]  = voxelSignature[firstVoxel];
        groupCentroidE[0] = VXPG_VoxelIrradiance(firstVoxel);
    }
    GroupMemoryBarrierWithWaveSync();

    // Remaining seeds: deterministic farthest-first (tuned variant; the supplemental uses probabilistic K-means++).
    for (uint c = 1; c < uint(VXPG_CLUSTER_COUNT); ++c)
    {
        float bestD = -1.0;
        uint bestVoxel = firstVoxel;
        for (uint i = threadIndex; i < litCount; i += 32)
        {
            const uint voxel = litVoxelList[i];
            const uint4 sig = voxelSignature[voxel];
            const float irradiance = VXPG_VoxelIrradiance(voxel);
            float nearest = 1e30;
            for (uint j = 0; j < c; ++j)
                nearest = min(nearest, VXPG_ClusterDistance(sig, irradiance, groupCentroid[j], groupCentroidE[j]));
            // K-means++: score by the squared distance to the nearest centroid. The irradiance term
            // is part of the distance now (Eq. 4), so it is no longer multiplied in separately.
            const float score = nearest * nearest;
            if (score > bestD) { bestD = score; bestVoxel = voxel; }
        }
        float warpBestD = WaveActiveMax(bestD);
        if (bestD == warpBestD && WavePrefixCountBits(bestD == warpBestD) == 0)
        {
            groupCentroid[c]  = voxelSignature[bestVoxel];
            groupCentroidE[c] = VXPG_VoxelIrradiance(bestVoxel);
        }
        GroupMemoryBarrierWithWaveSync();
    }

    for (int i = threadIndex; i < VXPG_CLUSTER_COUNT; i += 32)
    {
        clusterCentroid[i]  = groupCentroid[i];
        clusterCentroidE[i] = groupCentroidE[i];
    }
}

[numthreads(512, 1, 1)]
[shader("compute")]
void vxpgClusterAssignMain(uint threadIndex: SV_DispatchThreadID, uint groupThreadIndex: SV_GroupThreadID)
{
    const uint litCount = litVoxelCount[0];
    int litVoxelIndex = threadIndex / 32;
    if (litVoxelIndex >= litCount) return;

    const uint voxel = litVoxelList[litVoxelIndex];
    int warpLane = groupThreadIndex & 31;
    uint bestCluster = 0u;
    float bestD = 1e30;
    const uint4 sig = voxelSignature[voxel];
    const float irradiance = VXPG_VoxelIrradiance(voxel);
    for (uint c = warpLane; c < uint(VXPG_CLUSTER_COUNT); c += 32)
    {
        const float d = VXPG_ClusterDistance(sig, irradiance, clusterCentroid[c], clusterCentroidE[c]);
        if (d < bestD) { bestD = d; bestCluster = c; }
    }
    float warpBestD = WaveActiveMin(bestD);
    if (bestD == warpBestD && WavePrefixCountBits(bestD == warpBestD) == 0) voxelCluster[voxel] = bestCluster;
}

[numthreads(VXPG_CLUSTER_COUNT, 1, 1)]
[shader("compute")]
void vxpgClusterUpdateMain(uint threadIndex : SV_DispatchThreadID)
{
    if (threadIndex >= uint(VXPG_CLUSTER_COUNT)) return;

    const uint litCount = litVoxelCount[0];
    uint ones[VXPG_REP_SP_COUNT];
    for (uint k = 0; k < uint(VXPG_REP_SP_COUNT); ++k) ones[k] = 0u;

    uint members = 0u;
    float sumIrradiance = 0.0f;
    for (uint i = 0; i < litCount; ++i)
    {
        const uint voxel = litVoxelList[i];
        if (voxelCluster[voxel] != threadIndex) continue;
        ++members;
        sumIrradiance += VXPG_VoxelIrradiance(voxel);
        const uint4 sig = voxelSignature[voxel];
        for (uint k = 0; k < uint(VXPG_REP_SP_COUNT); ++k) ones[k] += (sig[k >> 5u] >> (k & 31u)) & 1u;
    }
    if (members == 0u)  return;   // keep the seeded centroid for an empty cluster

    uint words[VXPG_SIGNATURE_WORDS] = { 0u, 0u, 0u, 0u };
    for (uint k = 0; k < uint(VXPG_REP_SP_COUNT); ++k)
        if (ones[k] * 2u > members) words[k >> 5u] |= (1u << (k & 31u));
    clusterCentroid[threadIndex]  = uint4(words[0], words[1], words[2], words[3]);
    clusterCentroidE[threadIndex] = sumIrradiance / float(members);
}

[numthreads(1, 1, 1)]
[shader("compute")]
void vxpgClusterSortMain(uint threadIndex : SV_DispatchThreadID)
{
    const uint litCount = litVoxelCount[0];
    const uint leafCount = VXPG_LeafCount();
    // The perfect balanced tree in vxpgTreeInternalMain makes every aligned block of N/32 leaf
    // slots an exact subtree. Each KMPP cluster is packed into its own such block; a cluster
    // root can therefore never cover a positive leaf of another cluster.
    // Overflow is rejected before this point by the largest > perBlock fallback test.
    // The fallback also rewrites voxelCluster so sampler/PDF/top-level labels stay identical.
    const uint perBlock = max(1u, leafCount / uint(VXPG_CLUSTER_COUNT));

    uint counts[VXPG_CLUSTER_COUNT];
    for (uint c = 0; c < uint(VXPG_CLUSTER_COUNT); ++c) counts[c] = 0u;
    for (uint i = 0; i < litCount; ++i){
        const uint cl = min(voxelCluster[litVoxelList[i]], uint(VXPG_CLUSTER_COUNT) - 1u);
        ++counts[cl];
    }

    uint nonEmpty = 0u;
    uint largest = 0u;
    for (uint c = 0; c < uint(VXPG_CLUSTER_COUNT); ++c)
    {
        if (counts[c] > 0u)  ++nonEmpty;
        largest = max(largest, counts[c]);
    }

    // A KMPP run on nearly identical signatures produces a wildly unbalanced partition (almost all
    // lit voxels in one cluster). The top level distribution then collapses onto a single cluster
    // and the guided estimate degenerates, so such a partition is rejected in favour of the
    // spatial one; the clustering only takes over when it actually separates the voxels.
    // Relaxed test: only reject the partition when it carries no information at all (a single non
    // empty cluster) or when a cluster no longer fits its aligned block (perBlock leaves). A merely
    // skewed partition (e.g. one cluster with 60% of the voxels and 31 small ones) is still useful:
    // every cluster keeps a non zero weight in the top level distribution, and rejecting it would
    // throw the clustering away and pay for the single threaded leafCount iteration Morton rewrite.
    const bool unbalanced = ((pushConst.flags & 32768) != 0) || (nonEmpty <= 1u) || (largest > perBlock);

    //if (threadIndex == 0) printf("nonEmpty: %d, unbalanced: %d£¬ largest: %d, litCount: %d\n", nonEmpty, unbalanced, largest, litCount);
    if (nonEmpty <= 1u || unbalanced){
        // Degenerate signatures (every representative point sees the same lit set): the clustering
        // carries no information, so fall back to the Morton partition, which is byte for byte the
        // behaviour without visibility clustering.
        const uint perCluster = max(1u, leafCount / uint(VXPG_CLUSTER_COUNT));
        for (uint j = 0; j < leafCount; ++j)
        {
            const uint flatId = VXPG_FlatIndex(VXPG_SlotToVoxel(j));
            leafVoxel[j] = flatId;
            voxelLeaf[flatId] = j;
            // The fallback must rewrite the labels too: every consumer reads voxelCluster
            // while bit 9 is set, so leaving the stale KMPP labels would mix distributions.
            voxelCluster[flatId] = VXPG_ClusterOfSlot(j);
        }
        for (uint c = 0; c < uint(VXPG_CLUSTER_COUNT); ++c)
        {
            const uint lo = c * perCluster;
            clusterRange[c] = uint2(lo, min(lo + perCluster - 1u, leafCount - 1u));
        }
        return;
    }

    uint cursor[VXPG_CLUSTER_COUNT];
    for (uint c = 0; c < uint(VXPG_CLUSTER_COUNT); ++c)
    {
        const uint blockStart = min(c * perBlock, leafCount - 1u);
        const uint capacity = min(perBlock, leafCount - blockStart);
        const uint used = min(counts[c], capacity);
        cursor[c] = blockStart;
        clusterRange[c] = (used > 0u) ? uint2(blockStart, blockStart + used - 1u) : uint2(1u, 0u);
    }

    for (uint i = 0; i < litCount; ++i)
    {
        const uint voxel = litVoxelList[i];
        const uint cl = min(voxelCluster[voxel], uint(VXPG_CLUSTER_COUNT) - 1u);
        const uint blockStart = min(cl * perBlock, leafCount - 1u);
        const uint capacity = min(perBlock, leafCount - blockStart);
        const uint blockEnd = blockStart + capacity;
        if (cursor[cl] >= blockEnd) continue;   // block full: the voxel stays without a leaf (bounce falls back to BSDF)
        const uint slot = cursor[cl]++;
        leafVoxel[slot] = voxel;
        voxelLeaf[voxel] = slot;
    }
}

//------------------------------------------------------------------------------------------
// PDF consistency test (VXPG_PDFTEST=1 -> flags bit 4096): is 1/p_sph really the solid angle of
// the patch that the sampler targets? For a fixed lit voxel and a fixed shading point we
//   * measure the solid angle of the patch empirically (uniform sphere sampling + ray/AABB),
//   * ask the sampler for its pdf,
// and write both into pixel 0's record so the dump can print them.
//------------------------------------------------------------------------------------------
[numthreads(1, 1, 1)]
[shader("compute")]
void vxpgPdfTestMain(uint threadIndex : SV_DispatchThreadID)
{
    // The CPU dump reads pixelData from row 360 onwards, so the probe result has to be stored in
    // the record of that row (pixel 0 of the dump window).
    const uint probeIndex = pushConst.screenSize.x * 360u;

    // sentinel so the dump can tell "ran" from "did not run"
    {
        VXPGPixelData stamp = pixelData[probeIndex];
        stamp.vplPos = float4(-1.0, -1.0, -1.0, -1.0);
        pixelData[probeIndex] = stamp;
    }

    // first lit voxel (prefer one that already has written surface bounds)
    uint flat = VXPG_INVALID_INDEX;
    uint litCount = 0u;
    uint boundedCount = 0u;
    for (uint f = 0; f < VXPG_VoxelCount(); ++f)
    {
        if (voxelVplCount[f] == 0u)
            continue;
        ++litCount;
        const bool bounded = voxelBoundMax[f * 4 + 3] != 0u;
        if (bounded) ++boundedCount;
        if (bounded && flat == VXPG_INVALID_INDEX)
            flat = f;
        else if (flat == VXPG_INVALID_INDEX)
            flat = f;
    }
    if (flat == VXPG_INVALID_INDEX)
    {
        VXPGPixelData none = pixelData[probeIndex];
        none.vplPos = float4(-2.0, -2.0, float(litCount), float(boundedCount));
        pixelData[probeIndex] = none;
        return;
    }

    int3 voxel = VXPG_ReconstructIndex(flat);
    float3 bmin, bmax;
    if (!VXPG_VoxelSurfaceBounds(voxel, bmin, bmax)) return;
    float3 center = 0.5 * (bmin + bmax);
    float3 extend = max(0.5 * (bmax - bmin), float3(1e-6));

    // fixed shading point at a realistic distance from the patch
    const float3 sp = center + float3(0.6, 0.35, 2.2);

    uint seed = 0x1234u;
    float sphPdf = 0.0;
    VXPG_SampleSphericalVoxel(center, extend, sp, float3(rand(seed), rand(seed), rand(seed)), sphPdf);

    // empirical solid angle of the patch: uniform sphere sampling, ray vs patch AABB
    const uint M = 262144u;   // 256k directions: ~60 hits for a 1e-3 sr patch
    uint hits = 0u;
    for (uint i = 0; i < M; ++i)
    {
        float z = 1.0 - 2.0 * rand(seed);
        float r = sqrt(max(1.0 - z * z, 0.0));
        float phi = 6.28318530718 * rand(seed);
        float3 dir = float3(r * cos(phi), r * sin(phi), z);

        float tmin = 0.0;
        float tmax = 1e30;
        bool miss = false;
        for (int axis = 0; axis < 3; ++axis)
        {
            float d = dir[axis];
            float o = sp[axis];
            float lo = bmin[axis];
            float hi = bmax[axis];
            if (abs(d) < 1e-12)
            {
                if (o < lo || o > hi) { miss = true; break; }
            }
            else
            {
                float t1 = (lo - o) / d;
                float t2 = (hi - o) / d;
                if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }
                tmin = max(tmin, t1);
                tmax = min(tmax, t2);
                if (tmin > tmax) { miss = true; break; }
            }
        }
        if (!miss && tmax > 0.0)
            ++hits;
    }

    const float omegaEmpirical = 12.5663706144 * float(hits) / float(M);
    VXPGPixelData rec = pixelData[probeIndex];
    rec.vplPos = float4(omegaEmpirical, (sphPdf > 0.0) ? 1.0 / sphPdf : 0.0,
                        float(hits) / float(M), sphPdf);
    pixelData[probeIndex] = rec;
}

//------------------------------------------------------------------------------------------
// Cluster visualisation (UI: "Show Cluster Colors"). One primary ray per pixel; the first-hit
// voxel is drawn as a square tile coloured by its supervoxel (cluster) id, with a dark border at
// the voxel faces so the voxel grid itself stays readable. Unlit geometry is dark grey and the
// background nearly black. This mirrors computeMain_GetDebugClusterG of the FzbPathGuiding
// renderer (primary ray -> voxel of the hit -> cluster id -> colour).
//------------------------------------------------------------------------------------------
// Colour key that depends on the cluster's *content* instead of its index. The cluster indices are
// permuted whenever the compact lit voxel list comes out in a different order (it is filled with
// atomics), so an index based colour flickers every frame; the centroid signature and irradiance
// are permutation invariant, hence a cluster keeps its colour for a static scene.
uint VXPG_ClusterDebugColorKey(uint cluster)
{
    const uint4 sig = clusterCentroid[cluster];
    uint h = (sig.x * 73856093u) ^ (sig.y * 19349663u) ^ (sig.z * 83492791u) ^ (sig.w * 2654435761u);
    h ^= asuint(clusterCentroidE[cluster]) * 2246822519u;
    h ^= h >> 13u;
    return h;
}

float3 VXPG_ClusterDebugColor(uint cluster)
{
    // Golden ratio hue stepping: 32 ids land far apart on the colour wheel. The slight brightness
    // variation keeps neighbouring ids distinguishable in greyscale as well.
    const float h = frac(float(cluster) * 0.6180339887 + 0.08);
    const float3 k = float3(1.0, 2.0 / 3.0, 1.0 / 3.0);
    const float3 rgb = clamp(abs(frac(h + k) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    return rgb * (0.75 + 0.25 * frac(float(cluster) * 0.37));
}

//------------------------------------------------------------------------------------------
static const int3 kCubeCorners[8] = {
    int3(0, 0, 0), int3(1, 0, 0), int3(0, 1, 0), int3(1, 1, 0),
    int3(0, 0, 1), int3(1, 0, 1), int3(0, 1, 1), int3(1, 1, 1)
};
// 12 edges of the unit cube, two vertices per edge (LINE_LIST)
static const int kCubeEdges[24] = {
    0, 1, 1, 3, 3, 2, 2, 0,
    4, 5, 5, 7, 7, 6, 6, 4,
    0, 4, 1, 5, 2, 6, 3, 7
};
struct VSout {
    float4 sv_position : SV_Position;
    nointerpolation float4 color;
};
struct PSout
{
    float4 color0 : SV_Target0;
};
[shader("vertex")]
VSout vxpgDebugClusterMain_vert(uint vertexIndex: SV_VertexID, int instanceIndex: SV_InstanceID) {
    VSout output;
    output.color = float4(0.30, 0.30, 0.32, 1.0);
    output.sv_position = float4(2.0, 2.0, 2.0, 1.0);

    if (vertexIndex >= 24u || instanceIndex < 0)
        return output;
    if ((pushConst.flags & 16384) != 0) {
        const uint cluster = uint(instanceIndex);
        if (cluster >= uint(VXPG_CLUSTER_COUNT) || clusterRoots[cluster] < 0) return output;
        float3 mn = float3(1e30f), mx = float3(-1e30f);
        const uint litCount = litVoxelCount[0];
        for (uint i = 0; i < litCount; ++i) {
            const uint flat = litVoxelList[i];
            if (voxelVplCount[flat] == 0u) continue;
            const int3 v = VXPG_ReconstructIndex(flat);
            const uint slot = VXPG_VoxelLeafSlot(v);
            if (slot == VXPG_INVALID_INDEX || VXPG_ClusterOfLeafSlot(slot) != int(cluster)) continue;
            mn = min(mn, float3(VXPG_VoxelMin(v)));
            mx = max(mx, float3(VXPG_VoxelMax(v)));
        }
        if (mx.x < mn.x) return output;
        output.color = float4(VXPG_ClusterDebugColor(VXPG_ClusterDebugColorKey(cluster) & 31u), 1.0f);
        const uint vi = vertexIndex & 7u;
        output.sv_position = float4(mn + float3((vi & 1u) == 1 ? 1.0 : 0.0, (vi & 2u) == 2 ? 1.0 : 0.0,
            (vi & 4u) == 4 ? 1.0 : 0.0) * (mx - mn), 1.0f);
        output.sv_position = mul(float4(output.sv_position.xyz, 1.0f), pushConst.sceneInfoAddress[0].viewProjMatrix);
        return output;
    }
    if (voxelVplCount[instanceIndex] == 0u) {
        output.sv_position = float4(2.0, 2.0, 2.0, 1.0);
        return output;
    }

    const int3 voxel = VXPG_ReconstructIndex(instanceIndex);
    const float3 vmin = float3(VXPG_VoxelMin(voxel));
    const float3 size = float3(VXPG_VoxelMax(voxel)) - vmin;

    // Cluster colour: resolved through the leaf slot so the Metzner fallback (KMPP off) works too.
    const uint slot = VXPG_VoxelLeafSlot(voxel);
    const int  cluster = (slot != VXPG_INVALID_INDEX) ? VXPG_ClusterOfLeafSlot(slot) : -1;
    output.color = (cluster < 0)
        ? float4(0.30, 0.30, 0.32, 1.0)
        : float4(VXPG_ClusterDebugColor(VXPG_ClusterDebugColorKey(uint(cluster)) & 31u), 1.0f);

    // Cube wireframe from the 8 corners; vertexIndex selects the corner through a bit pattern.
    const uint vi = vertexIndex & 7u;
    output.sv_position = float4( vmin + float3((vi & 1u) == 1 ? 1.0 : 0.0, (vi & 2u) == 2 ? 1.0 : 0.0, (vi & 4u) == 4 ? 1.0 : 0.0) * size, 1.0f);
    output.sv_position = mul(float4(output.sv_position.xyz, 1.0f), pushConst.sceneInfoAddress[0].viewProjMatrix);
    return output;
}

[shader("pixel")]
PSout vxpgDebugClusterMain_frag(VSout input) {
    return { input.color };
}
//------------------------------------------------------------------------------------------
[numthreads(1, 1, 1)]
[shader("compute")]
void vxpgSuperPixelDebugMain(uint2 threadIndex: SV_DispatchThreadID) {
    if(any(threadIndex >= pushConst.screenSize)) return;

    const uint pixelIndex = threadIndex.y * pushConst.screenSize.x + threadIndex.x;
    int superPixelIndex = int(pixelSpixelId[pixelIndex]);
    outImage[threadIndex] = float4(VXPG_ClusterDebugColor(superPixelIndex), 1.0f);
}