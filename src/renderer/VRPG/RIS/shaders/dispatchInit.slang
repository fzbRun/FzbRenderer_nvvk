#include "common/Shader/Slang/commonFunction.slang"
#include "renderer/VRPG/VRPGShaderio.h"
#include "renderer/VRPG/RIS/RISShaderio.h"

[[vk::push_constant]] ConstantBuffer<RISPushConstant_VRPG> pushConst;
[[vk::binding(RISBindingPoints_VRPG::eRISGlobalInfo)]] RWStructuredBuffer<RISGlobalInfo_VRPG, ScalarDataLayout> risGlobalInfoBuffer;
[[vk::binding(RISBindingPoints_VRPG::eGlobalInfo)]] RWStructuredBuffer<GlobalInfo_VRPG, ScalarDataLayout> GlobalInfoBuffer;

// Sizes the RIS init dispatch from the actual G cluster count instead of always launching the
// maximum 64 * 8192 * 64 threads worth of groups.
[numthreads(1, 1, 1)]
[shader("compute")]
void computeMain_dispatchInit() {
    DispatchIndirectCommand cmd;
    const int clusterCount = int(GlobalInfoBuffer[0].ClusterCount);
    if (clusterCount > 0) {
        const int threadTotal = OUTGOING_COUNT_VRPG * clusterCount * Candidate_Samples_Count;
        cmd.x = (threadTotal + 1023) / 1024;
    } else {
        cmd.x = 0;
        risGlobalInfoBuffer[0].clusterPairCount = 0;
    }
    cmd.y = 1; cmd.z = 1;
    GlobalInfoBuffer[0].cmd = cmd;
}
