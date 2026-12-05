#include "common/Shader/Slang/commonFunction.slang"
#include "renderer/VRPG2/VRPG2Shaderio.h"
#include "renderer/VRPG2/RIS/RISShaderio.h"

[[vk::push_constant]] ConstantBuffer<RISPushConstant_VRPG2> pushConst;
[[vk::binding(RISBindingPoints_VRPG2::eRISGlobalInfo)]] RWStructuredBuffer<RISGlobalInfo_VRPG2, ScalarDataLayout> risGlobalInfoBuffer;
[[vk::binding(RISBindingPoints_VRPG2::eGlobalInfo)]] RWStructuredBuffer<GlobalInfo_VRPG2, ScalarDataLayout> GlobalInfoBuffer;

// Sizes the RIS init dispatch from the actual G cluster count instead of always launching the
// maximum 64 * 8192 * 64 threads worth of groups.
[numthreads(1, 1, 1)]
[shader("compute")]
void computeMain_dispatchInit() {
    DispatchIndirectCommand cmd;
    const int clusterCount = int(GlobalInfoBuffer[0].ClusterCount);
    if (clusterCount > 0) {
        const int threadTotal = OUTGOING_COUNT_VRPG2 * clusterCount * Candidate_Samples_Count;
        cmd.x = (threadTotal + 1023) / 1024;
    } else {
        cmd.x = 0;
        risGlobalInfoBuffer[0].clusterPairCount = 0;
    }
    cmd.y = 1; cmd.z = 1;
    GlobalInfoBuffer[0].cmd = cmd;
}
