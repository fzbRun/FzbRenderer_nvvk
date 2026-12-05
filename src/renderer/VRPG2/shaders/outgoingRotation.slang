#include "common/Shader/Slang/commonFunction.slang"

// Fixed per-cluster rotation of the 64 Fibonacci outgoing bins. Hashing the G cluster label
// (no frame index) decorrelates bin quantization across surfaces while staying temporally
// stable: no per-frame global rotation -> no whole-image flicker, no screen-fixed banding.
float3x3 vrpgOutgoingRotationFromUniforms(float u1, float u2, float u3) {
    const float twoPi = 6.28318530718f;
    const float a = sqrt(max(0.0f, 1.0f - u1));
    const float b = sqrt(max(0.0f, u1));
    const float qx = b * sin(twoPi * u2);
    const float qy = b * cos(twoPi * u2);
    const float qz = a * sin(twoPi * u3);
    const float qw = a * cos(twoPi * u3);
    return float3x3(
        float3(1.0f - 2.0f * (qy * qy + qz * qz), 2.0f * (qx * qy + qw * qz), 2.0f * (qx * qz - qw * qy)),
        float3(2.0f * (qx * qy - qw * qz), 1.0f - 2.0f * (qx * qx + qz * qz), 2.0f * (qy * qz + qw * qx)),
        float3(2.0f * (qx * qz + qw * qy), 2.0f * (qy * qz - qw * qx), 1.0f - 2.0f * (qx * qx + qy * qy)));
}

// Low-discrepancy temporal variant (R2 sequence): the rotation sweeps smoothly over frames
// instead of jumping randomly, so temporal accumulation averages the residual quantization.
float3x3 vrpgClusterTemporalRotation(int clusterLabel, uint frame) {
    uint seed = xxhash32(uint3(uint(clusterLabel), 0x165667B1u, 0xD3A2646Cu));
    const float f = float(frame) + 1.0f;
    const float u1 = frac(rand(seed) + f * 0.7548776662f);
    const float u2 = frac(rand(seed) + f * 0.5698402910f);
    const float u3 = frac(rand(seed) + f * 0.6180339887f);
    return vrpgOutgoingRotationFromUniforms(u1, u2, u3);
}

float3x3 vrpgClusterOutgoingRotation(int clusterLabel) {
    uint seed = xxhash32(uint3(uint(clusterLabel), 0x9E3779B9u, 0x85EBCA6Bu));
    return vrpgOutgoingRotationFromUniforms(rand(seed), rand(seed), rand(seed));
}
