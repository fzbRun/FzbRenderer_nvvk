#ifndef RESTIR_PT_CREATE_GBUFFERS_SLANG
#define RESTIR_PT_CREATE_GBUFFERS_SLANG

// =============================================================================================
// Step 1: raster velocity G-buffer (port of ReSTIRGI2/shaders/createGBuffers.slang).
//
// Writes ONE colour attachment, the screen-space velocity of the visible surface:
//     velocity = screenPos_Current - screenPos_Last      ([0, 1] screen space, y down)
// and uses the depth attachment only to keep the nearest fragment.  The compute temporal pass
// reads it back as `prevUV = uv - velocity` (ReSTIR_PT_temporal.slang), the same convention as GI2.
//
// TODO(dynamic-as): the vertex shader moves the CURRENT vertices with the *previous* instance
// transform, but the previous path / x1 themselves are rasterised against the CURRENT TLAS.  There
// is no previous-frame BLAS/TLAS here, so a moving or deforming instance produces a velocity that
// only describes the rigid transform of its mesh: a previous-frame path vertex reconstructed from
// the current geometry can be off by the motion delta, and the temporal target is then evaluated
// at the wrong world point.  The result is biased for dynamic instances until Step 3 (previous AS)
// lands; dynamic=1 is therefore a behaviour/preview switch, not an unbiased estimator.
// =============================================================================================
#include "renderer/ReSTIRPT/ReSTIR_PTShaderio.h"

[[vk::push_constant]] ConstantBuffer<CreateGBufferPushConstant_ReSTIR_PT, ScalarDataLayout> pushConst;

__generic<T : IFloat> T getAttribute(uint8_t* dataBufferAddress, BufferView bufferView, uint attributeIndex) {
    if (bufferView.count > 0) {
        T* ptr = (T*)(dataBufferAddress + bufferView.offset + attributeIndex * bufferView.byteStride);
        return ptr[0];
    }

    return T(1);  // Error case
}

struct VSin {
    float3 position : POSITION;
    float3 normal : NORMAL;
};

struct VSout {
    float4 sv_position : SV_Position;

    float2 screenPos_Current;
    float2 screenPos_Last;
};

[shader("vertex")]
VSout vertexMain(VSin input, uint vertexIndex : SV_VertexID) {
    int instanceIndex = pushConst.instanceIndex;

    SceneInfo sceneInfo = pushConst.sceneInfoAddress[0];

    Instance instance = sceneInfo.instances[instanceIndex];
    Mesh meshIo = sceneInfo.meshes[instance.meshIndex];

    // Retrieve the data
    float3 posMesh = getAttribute<float3>(meshIo.dataBuffer, meshIo.triMesh.positions, vertexIndex);
    float4 pos = mul(float4(posMesh, 1.0), instance.transform);
    float4x4 projMatrix = sceneInfo.projMatrix;

    VSout output;
    output.sv_position = mul(mul(pos, sceneInfo.viewMatrix), projMatrix);

    float4 clipPos_Cur = mul(pos, sceneInfo.viewProjMatrix);
    output.screenPos_Current = clipPos_Cur.xy / clipPos_Cur.w * 0.5f + 0.5f;

    float4 worldPos_lastFrame = mul(float4(posMesh, 1.0f), pushConst.tansfromMatrix_lastFrame);
    float4 clipPos_Last = mul(worldPos_lastFrame, pushConst.vpMatrix_lastFrame);
    output.screenPos_Last = clipPos_Last.xy / clipPos_Last.w * 0.5f + 0.5f;

    return output;
}

struct PSout {
    float4 velocity : SV_Target0;
};

[shader("pixel")]
PSout fragmentMain(VSout input) {
    PSout out;
    out.velocity = float4(input.screenPos_Current - input.screenPos_Last, 0.0f, 1.0f);
    return out;
}

#endif
