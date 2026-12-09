# ReSTIR 工程落地指南

> **配套文档**：理论部分（RIS/GRIS 的无偏性条件、移位映射、MIS 三族权重的推导）见同目录 [ReSTIR_PT_资料整理.md](ReSTIR_PT_资料整理.md)。本文**不重复推导**，只回答一个问题：**在 `FzbRenderer_nvvk` 里，这些公式要写成什么样的代码。**

**读者**：接下来要在本仓库实现 ReSTIR DI / ReSTIR GI / GRIS(ReSTIR PT) 的 AI 会话或工程师。

**素材来源**：本文的工程结论来自两个工程的交叉审计 ——
1. 本仓库现有的 [ReSTIRGI/](src/renderer/ReSTIRGI/)（可运行，但是特例化的最小实现）；
2. `C:\Users\fangzanbo\Desktop\VXPG\SIByLEngine2023-main\SIByLEngine2023-main`（下称 **SIByL**）里移植的 NVIDIA RTXDI 代码（部分可运行，部分是死代码）。

---

## 0 给 AI 会话的操作协议

这一节写给接下来动手的 AI。**先读完本节再动代码。**

### 0.1 推荐的阅读顺序

| 步骤 | 读什么 | 目的 |
|---|---|---|
| 1 | 本文 §1 | 知道哪些代码能抄、哪些是坑，避免把死代码当权威 |
| 2 | 本文 §2、§3 | 知道基座 API 与数据布局长什么样 |
| 3 | 理论文档 §3（RIS）、§4（蓄水池）、§6（跨域复用） | 补齐估计器与 MIS 的数学 |
| 4 | 理论文档 §8（GRIS 三约束）、§9（ReSTIR PT 算法） | 动手写 GRIS 前必读 |
| 5 | 本文 §4（pass 图）、§12（路线图） | 决定这一轮改哪个 pass |

### 0.2 动手前的固定检查

- **新增渲染器要改 4 处**（详见 §2.2）：`Renderer.cpp` 的 `#include` → `enum FzbRendererType` → `RendererTypeMap` → `createRenderer` 的 `switch`，外加 `rendererInfo/rendererInfo.xml` 的参数分支。`ReSTIRPT` 目前**未注册**，所以这条路要走一遍。
- **确认编码**：`src` 下约 73 个文件是 **GBK**。`src/renderer/ReSTIRGI/ReSTIR_GI.cpp` 就是 GBK，`read` 工具会直接报 `invalid UTF-8`。读它要用 GBK 解码（例：`[System.Text.Encoding]::GetEncoding(936)`），**并且绝不要整文件重写**——中文注释会变乱码。新增文件一律 UTF-8。
- **不要 Rebuild Solution**（全量 + CUDA 极慢）。增量构建：`cmake --build build --config Release --target FzbRenderer_nvvk`。

### 0.3 验证回路（每个 pass 都要走一遍）

```
1. 改 shader  →  删掉同名 .spv（缓存按 mtime 比较，不删可能用旧二进制）
2. 跑 _bin/Release/FzbRenderer_nvvk.exe
3. 看日志里的 [SlangCompile] 与 Error compiling 行  ←  编译失败不会中断程序，只会静默用旧/空 module
4. 看内置 saveFrame / 截图
```

改 `rendererInfo.xml`、换场景、改 shader **都不需要重新编译**，直接跑 exe。

### 0.4 禁做清单

- 不做与当前 pass 无关的重构 / 重命名 / 批量替换。
- 不新建 `.bak` / `.zip` 快照，回退用 `git diff` / `git checkout --`。
- 不把 `_bin/*.png`、`build/*.log` 提交进仓库。
- 不在没跑通的情况下连写三个 pass —— 一次只推进一个 pass，并留下可对照的截图。

### 0.5 本文的引用约定

- 本仓库路径写成 `文件:行`，可直接定位。
- SIByL（根目录 `C:\Users\fangzanbo\Desktop\VXPG\SIByLEngine2023-main\SIByLEngine2023-main`）路径写成 `SIByL:Engine\Shaders\...\file:行`；为省行宽，文中常把中间目录缩成 `SIByL:...\file:行`，**解析时以文件名为准**（本文引用的文件名互不重名）。
- 公式引用理论文档的编号，例如「GRIS Eq. 18」「Course Notes Eq 6.6」。

---

## 1 两个工程的可信度判定

这是本文最重要的一节。**SIByL 里那两套 ReSTIR，可信度差别极大**，混着抄会出事。

### 1.1 总判定

| 代码 | 位置 | 真实状态 | 该怎么用 |
|---|---|---|---|
| **ReSTIR DI 光线追踪 pass** | `SIByL:Engine\Shaders\SRenderer\raytracer\restir_di\*.rgen`（initial / temporal / spatial / fused）+ `common\restir_di.glsl` + `common\restir_di_def.h` | **未接线的 RTXDI 移植，且是半拆解状态**。全仓库 C++ 侧没有任何代码引用这几个 `.rgen`；`restir_di.glsl` 有 **664 / 1217 行（55%）被注释掉**，`RTXDI_StreamSample`、`RTXDI_CombineReservoirs` **只出现在注释里**（无任何未注释的调用、也无定义），`RTXDI_FinalizeResampling`、`RTXDI_StreamLocalLightAtUVIntoReservoir` 的**定义只在注释里**（`:401` / `:1028`），却被未注释的 `RTXDI_SampleLocalLightsInternal` 在 `:1087` / `:1092` 调用 → **这个文件按现状编不过** | **只抄 `restir_di_def.h` 的 struct 与位域**（纯数据，可靠）。`.rgen` / `.glsl` 当**算法阅读材料**，不许当"已验证代码"引用 |
| **ReSTIR GI addon** | `SIByL:Engine\Shaders\SRenderer\addon\restirgi\*` + `Engine\Source\Addon\RestirGI\` | **真正在跑**：`SIByL:Sandbox\src\main.cpp:118` 启用的 `VXPGReSTIRPipeline` 里，`SIByL:Sandbox\src\CustomPipeline.hpp:1648 / :1654 / :1659` 依次挂了 `RestirGI::{TemporalResampling, SpatialResampling, FinalShading}`；首段"InitialSample"位置（`:1625`）换成了 `VXGuiding::VXGuiderReSTIRGIPass`。另一张**未启用**的图 `:192-208` 才是以 `RestirGI::InitialSample` 开头的四段链（`RestirGIPipeline` 在 `main.cpp:103/109/110` 全部被注释） | 这是 SIByL 唯一"能跑"的 ReSTIR。**pass 组织、reservoir 打包、合并/归一化、Jacobian 都可抄**；但有 §1.3 的缺陷 |
| **本仓库 ReSTIRGI** | [ReSTIRGI/](src/renderer/ReSTIRGI/) | 可运行，但**为特例场景写死** | 抄**基座 API 用法**（VkShaderEXT、descriptor、push constant）。逻辑要重写 |

**一句话**：SIByL 的 DI 是"资料"，SIByL 的 GI 是"参考实现"，本仓库的 ReSTIRGI 是"API 样板"。

### 1.2 从 SIByL 可以放心拿走的东西（数据布局）

这些是 RTXDI SDK 的数据结构，与 SPEC 一致，可直接翻译：

| 资产 | 位置 | 内容 |
|---|---|---|
| DI 蓄水池（未打包） | `SIByL:...\common\restir_di_def.h:10-25` | `lightData`（低 31 位光源索引 + bit31 有效性）、`uvData`（16-bit 定点 UV）、`weightSum`（**流式阶段是 RIS 权重和，Finalize 后变成 $W$**）、`targetPdf`、`M`（float，因为 pairwise MIS 下不是整数）、`packedVisibility`、`spatialDistance`、`age`、`canonicalWeight` |
| DI 蓄水池（打包） | 同上 `:35-42` | 6×4 = 24 B：`M` 14 位、`age` 8 位、`spatialDistance` 8+8 位、`visibility` 18 位 |
| 存储布局 | 同上 `:83` | `RTXDI_RESERVOIR_BLOCK_SIZE 16` —— **块线性（block-linear）**，每 16×16 像素一块连续存放 |
| GI 蓄水池 | `SIByL:...\addon\restirgi\include\GIReservoir.hlsli:25-41` | `position`/`normal`/`radiance`（第二跳命中点）+ `weightSum`/`M`/`age`/`RNGState` |
| GI 打包 | 同上 `:43-50` | 32 B（`float3 position` 12 B + 5×4 B）：`normal` 用 octahedral 压成 2×16 bit，`radiance` 用 RGBE，`M` 8 位、`age` 8 位，剩下 16 位留给应用（RTXDI 自己不用） |
| 合并 | `SIByL:...\gi\include\GIResamplingFunctions.hlsli:91-113` | `risWeight = targetPdf * weightSum * M`；`M += newM`；`weightSum += risWeight`；按 `random * weightSum <= risWeight` 选样本 |
| 归一化 | 同上 `:128-135` | `W = weightSum * num / (M * targetPdf)`，分母为 0 则整条蓄水池无效 |

> **注意 `weightSum` 的双重身份**：流式阶段它存的是权重和 $\sum w_i$，`FinalizeGIResampling` 之后它就变成了无偏贡献权重 $W$。RTXDI 的注释（`GIResamplingFunctions.hlsli:121-122`）明确写了「GRIS 把 $1/M$ 移进了 $w_i$，所以公式略有不同」——**这正是理论文档 §3.1 警告的那个 $1/M$ 位置问题**。读这两处注释就够省一小时调试。

### 1.3 SIByL 的缺陷（别照抄的部分）

| 编号 | 位置 | 问题 |
|---|---|---|
| S1 | `SIByL:...\SE.Addon.RestirGI.cpp:175`、`SIByL:Sandbox\src\CustomPipeline.hpp:183` | `traceRays(1280, 720, 1)`、`InitializeParameters(1280, 720)` **硬编码 1280×720**，换分辨率就错 |
| S2 | `SIByL:...\gi-initial-sample.slang:50-51` | `const PolymorphicLightInfo light = lights[0];` + `for (int i = 0; i < 1; ++i)` —— 只采 0 号光源 |
| S3 | `SIByL:...\gi-initial-sample.slang:86-88` | 光线未命中时 `reservoir.M++` 却没有对应权重累加 → $M$ 与 $\sum w$ 不一致 |
| S4 | `SIByL:...\GIResamplingFunctions.hlsli:377-378` | `ValidateGISampleWithJacobian()` 被**注释掉**，作者标注 "Could influence unbiasedness (?)"，即 Jacobian 只乘进权重、不做拒绝。**这不是错，但要理解后果**（见 §7.3） |
| S5 | 同上 `:386-390` | 按 `age` 丢弃历史被注释掉，作者注释「我的经验是按 age 丢会产生偏差，所以改成按 M 丢」 |

S5 这条经验很值钱：**用 `age` 做硬截断会破坏无偏性**，因为你在用样本的随机属性决定它是否参与，而没有相应地修正权重；而 `M` 的上限是作用在置信度上的、对所有候选一致，可以视为一种有意的有偏设计。

### 1.4 本仓库 ReSTIRGI 的缺陷

见 §附录 D 的 D1–D6（带行号与修法）。核心是三条：**光源硬编码**、**空间复用的几何项算错**、**本像素自己的样本被丢弃**。

---

## 2 FzbRenderer 实现基座

### 2.1 类继承与虚函数

```
Feature                              src/feature/Feature.h:13
 └─ Renderer                         src/renderer/Renderer.h:18    (eImgRendered / eImgTonemapped 在 :22-23)
     └─ PathTracingRenderer          src/renderer/PathTracingRenderer/hard/PathTracingRenderer.h
         └─ ReSTIR_GI                src/renderer/ReSTIRGI/ReSTIR_GI.h:25
```

`Feature` 提供的可覆写点（[Feature.h:18-35](src/feature/Feature.h)）：

```cpp
virtual void init();                 // 一次性初始化
virtual void clean();
virtual void uiRender();             // ImGui 参数面板
virtual void resize(VkCommandBuffer cmd, const VkExtent2D& size);
virtual void preRender();
virtual void render(VkCommandBuffer* cmdPtr);   // 每帧录制命令
virtual void postProcess(VkCommandBuffer cmd);
virtual void createGBuffer(bool useDepth = true, bool postProcess = true,
                           uint32_t colorAttachmentCount = 1, VkExtent2D resolution = {0,0},
                           VkSamplerCreateInfo samplerCreateInfo = {...});
virtual void createDescriptorSetLayout();
virtual void createPipelineLayout(uint32_t pushConstantSize = sizeof(shaderio::DefaultPushConstant));
virtual void compileAndCreateShaders();
virtual void updateDataPerFrame(VkCommandBuffer cmd);
```

可直接用的成员：`nvvk::GBuffer gBuffers`、`nvvk::DescriptorPack staticDescPack` / `dynamicDescPack`、`VkPipelineLayout pipelineLayout`、`FzbRenderer::Scene scene`。

**实践建议**：新渲染器**继承 `PathTracingRenderer`** 而不是 `Renderer` —— 你能白拿 TLAS 管理（`asManager`）、SBT（`sbtGenerator`）、`shaderio::DynamicSetBindingPoints_PT`，以及 `ptContext` 的 RT 属性查询。现有的 `ReSTIR_GI` 就是这么做的（[ReSTIR_GI.h:25](src/renderer/ReSTIRGI/ReSTIR_GI.h)）。

### 2.2 注册一个新渲染器（四处 + xml）

```cpp
// src/renderer/Renderer.cpp   （2026-12-08 实测行号）
#include "ReSTIRPT/ReSTIR_PT.h"                                  // :12-13 附近（现有 ReSTIRGI :12、ReSTIRGI2 :13）
enum FzbRendererType { ..., FZB_RENDERER_RESTIR_PT };            // enum 块 :19 起（成员在 :22-:37）
{ "ReSTIR_PT", FZB_RENDERER_RESTIR_PT },                         // RendererTypeMap :39 起（"ReSTIR_GI" :49 / "ReSTIR_GI2" :50 之后）
case FZB_RENDERER_RESTIR_PT:                                     // switch :62 起（case :70 / :71 之后）
    return std::make_shared<ReSTIR_PT>(createInfo.rendererNode);
```

> `ReSTIR_PT` 这个名字目前**没有被占用**（`RendererTypeMap` 里只有 `ReSTIR_GI` 与 `ReSTIR_GI2`），可以直接用。`src/renderer/ReSTIRPT/` 目录已存在，但里面只有 `资料/`，把代码放进去即可（与 `资料/` 共存没问题）。

然后在 `rendererInfo/rendererInfo.xml` 里把 `<renderer type="...">` 改成新类型；参数从构造函数拿到的 `pugi::xml_node& rendererNode` 里读（照抄 `ReSTIR_GI` 的构造函数写法即可）。

> `Renderer.cpp` 也是 **GBK**，编辑时同样只做最小范围替换。

### 2.3 Shader 编译：一次编译，多个 entry point

这是本仓库最省事、也最容易踩坑的设计。`FzbRenderer::compileSlangShader(path, {})` 返回 `VkShaderModuleCreateInfo`，然后**用同一个 SPIR-V、不同的 `pName` 创建多个 `VkShaderEXT`**（[ReSTIR_GI.cpp:414-482](src/renderer/ReSTIRGI/ReSTIR_GI.cpp)）：

```cpp
VkShaderCreateInfoEXT shaderInfo{
    .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
    .codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT,
    .pName = "main",
    .setLayoutCount = layouts.size(),     // = 2：set0 静态 + set1 push descriptor
    .pSetLayouts = layouts.data(),
    .pushConstantRangeCount = 1,
    .pPushConstantRanges = &pushConstantRange,   // .stageFlags = ALL, .offset = 0, .size = 256
};
// 图形阶段
shaderInfo.stage = VK_SHADER_STAGE_VERTEX_BIT;   shaderInfo.pName = "vertexMain";
shaderInfo.stage = VK_SHADER_STAGE_FRAGMENT_BIT; shaderInfo.pName = "fragmentMain";
// 计算阶段（同一个 .slang 里三个入口）
shaderInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;  shaderInfo.pName = "computeMain_ReSTIR_GI";
shaderInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;  shaderInfo.pName = "computeMain_ReSTIR_GI_SpatialReuse";
shaderInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;  shaderInfo.pName = "computeMain_ReSTIR_GI_TemporalReuse";
```

**结论**：新增 pass 时，优先在**已有的 `.slang` 文件里加一个 `[shader("compute")]` 入口**，而不是新建 .slang 文件——省掉一次编译、共享所有 `#include` 与绑定声明。

**必守规则**：
- `.spv` 缓存按 **mtime** 失效（`.spv` 比 `.slang` 新就直接用），改 shader 后**先删 `.spv`**；
- 编译失败只 `LOGE`、不中断，所以**每次都看日志的 `[SlangCompile]` / `Error compiling`**。

### 2.4 描述符：set 0 静态 + set 1 push descriptor

（[ReSTIR_GI.cpp:311-366](src/renderer/ReSTIRGI/ReSTIR_GI.cpp)）

```cpp
// set 0：静态、UPDATE_AFTER_BIND，一次性绑定
bindings.addBinding({ .binding = StaticSetBindingPoints_PT::eTextures_PT, COMBINED_IMAGE_SAMPLER, ... });
bindings.addBinding({ .binding = StaticSetBindingPoints_PT::eOutImage_PT, STORAGE_IMAGE, 1, ALL });
bindings.addBinding({ .binding = StaticBindingPoints_ReSTIR_GI::eAreaLights, STORAGE_BUFFER, 1, ALL });
// set 1：push descriptor，每帧 vkCmdPushDescriptorSetKHR 推 TLAS
```

绑定槽位用一个 `enum class` 在 C++/Slang 共享的头里统一定义（[ReSTIR_GIShaderio.h:67-72](src/renderer/ReSTIRGI/ReSTIR_GIShaderio.h)），**不要在 .slang 里写裸数字**。

### 2.5 Push constant 上限是 256 字节 —— 这条会卡你

`VkPushConstantRange.size = 256`（[ReSTIR_GI.cpp:407-411](src/renderer/ReSTIRGI/ReSTIR_GI.cpp)），且 `vkCmdPushConstants2` 里 `.size = 256`。你的 `ReSTIR_XXXConstant` 结构体**必须 ≤256 B**。

实际影响：把「每帧不变」的东西（矩阵、场景指针、分辨率）留在 push constant；把**每 pass 变化的量**（读写缓冲索引、本 pass 的随机种子、邻居半径）也用 push constant 没问题，但**参数一多就会撑爆**。撑爆时按 §2.6 的做法把这些量塞进一个小的 uniform buffer。

现有 `ReSTIR_GIConstant` 的**有效字段只占约 40 B**，其余是 216 B 的 padding 字段（3×`float4x4` + `float4` + `float2`），按字段累加**恰好 256 B**（不是"超过"）：6×int 24 + `SceneInfo*` 8 + `uint2` 8 + 3×`mat4` 192 + `float4` 16 + `float2` 8 = 256。`vkCmdPushConstants2` 的 `.size` 也正好写 256，所以目前**没有截断**。

但"正好卡满"这件事本身很危险：加任何真实字段都会越过 256，而超出的部分会被**静默截断**（Vulkan 不报错）。所以：

- 新渲染器的 push constant 结构体**必须加 `static_assert(sizeof(...) <= 256)`**；本仓库 `ReSTIR_GI2Shaderio.h` 里 `ReSTIR_GI2Constant` 的断言块（`static_assert(sizeof(...) <= 256, "push constant must stay <= 256 B")`）就是范式，照抄。
- 现有 `ReSTIR_GI2Constant` 是 **136 B**（同一处 `static_assert(sizeof(...) == 136)`），还有 ~120 B 余量——PT 第一版够用，不必急着上 UBO。

### 2.6 C++ 与 Slang 双写共享结构体

本仓库的做法是**同一份 struct 定义两次**：C++ 侧 `shaderio::Xxx`（`NAMESPACE_SHADERIO_BEGIN()` 包裹），Slang 侧 `#include` 同一个 `.h`（[ReSTIR_GIShaderio.h:1-7](src/renderer/ReSTIRGI/ReSTIR_GIShaderio.h) 只有 `#pragma once` + include + namespace 宏，Slang 能直接吃）。

要点：
- **加字段必须两边同时改**，否则 Slang 侧偏移错位，症状是"参数怎么调都没反应"或"渲染结果随机乱"。
- 对齐：**本仓库不是 std430**。`Application.cpp:231-234` 给 Slang 编译器强制了 `GLSLForceScalarLayout = 1`，所以 `float3` 就是 12 B / 4 B 对齐，**没有** 16 B 对齐、也没有隐式空洞。**不要按 std430 手动补 padding**——补出来的字节 Slang 侧不存在，C++ 与 Slang 的偏移表会分叉。
- 现有代码用 `CHECK_STRUCT_ALIGNMENT(X)` 宏（见 [shaderStructType.h](src/common/Shader/shaderStructType.h)）做编译期静态检查——新结构体加上它。更细的逐字段断言看 `ReSTIR_GI2Shaderio.h` 里 `GIReservoir` 之后那一大段 `// These compile time checks are the C++ half of …`（`sizeof` + 每字段一个 `offsetof`），照抄那个格式。

### 2.7 GBuffer 与"只写速度"的光栅 pass

`Feature::createGBuffer(useDepth, postProcess, colorAttachmentCount, ...)` 创建的是 `nvvk::GBuffer`。现有 ReSTIR_GI 的用法值得注意：它的 GBuffer pass **只输出速度**（[createGBuffers.slang:44-61](src/renderer/ReSTIRGI/shaders/createGBuffers.slang)）：

```slang
struct PSout { float4 velocity : SV_Target0; };
// vertex：用 instance.transform 与 transform_lastTime + vpMatrix_lastFrame 投影两次
out.velocity = float4(input.screenPos_Current - input.screenPos_Last, 0.0f, 1.0f);
```

也就是说：**速度来自几何的两次投影（相机运动 + 物体运动），在归一化屏幕空间**；而 `hitPos`/`hitNormal`/`materialIndex` 这些"延迟像素数据"是后面在 compute pass 里用 RayQuery 打主光线得到的，存在 `PixelData` 缓冲里。

对 ReSTIR PT 的建议：**保留这个两段式**（光栅算速度 + RT 算 G-buffer），因为 PT 需要多跳顶点数据，不适合塞进 MRT。

### 2.8 手边就有的 BSDF 与光源工具

[pathTracingCommon.slang](src/feature/PathTracing/shaders/pathTracingCommon.slang) 是全仓库共享的，直接 `#include` 即可：

| 函数 | 行 | 用途 |
|---|---|---|
| `getBSDF(BSDFMaterial, incidence, normal, outgoing, TBN, isExt)` | :834 | 求 BSDF 值 |
| `getPdf(BSDFMaterial, incidence, normal, outgoing, TBN, isExt)` | :1029 | 求 BSDF 采样的 pdf |
| `BSDF_SAMPLE(CallablePayload)` | :1400 | callable shader，按材质类型采样方向 |
| `initNEE(payload, sceneInfo, HitTestShaderIndex, time)` | :268 | 下一次事件估计 |
| `hitTest(distance, sampleDir, hitPos, hitNormal, ...)` | :206 | 可见性测试 |
| `getBSDFTextureData(material, texCoords)` | :131 | 采样 albedo/normal 贴图 |
| 材质类型 | [shaderStructType.h](src/common/Shader/shaderStructType.h) | `Diffuse/Conductor/Dielectric/RoughConductor/RoughDielectric/RoughPlastic` |

**光源的硬约束**（这条会决定你的架构）：`SceneInfo` 里是 `Light lights[LIGHT_COUNT]`，而 **`LIGHT_COUNT == 2`**。没有光源列表、没有别名表、没有发光三角形采样。

两条路，**按场景灯数选**：

| 路线 | 做法 | 够用的场合 | 代价 |
|---|---|---|---|
| **A. 直接用 `SceneInfo.lights[]`** | `createSourceData()` 把发光实例写进 `SceneInfo.lights[]`，shader 侧 `for (i < numLights)` | **≤ 2 盏解析光**（GI2 走的就是这条：`init()` 里把灯数 clamp 到 `LIGHT_COUNT` 并打日志） | 几乎零成本；但**灯数被 2 卡死** |
| **B. 自建光源缓冲** | `AreaLight[]` + 别名表 / 发光三角形列表，走独立 SSBO | **任意灯数、任意发光几何**（PT 必须走这条） | 要自己写采样、pdf 记账、描述符 |

GI2 走 A 是因为它只做「1–2 盏解析面光」的 GI；**ReSTIR PT 走 B 是刚需**——路径要能在发光三角形上终止。B 的两种实现见 §5.2。

> 历史注：`src/renderer/ReSTIRGI/` 也走过 B（`AreaLight_ReSTIR_GI[]` + `areaLightsBuffer`），但那是为了绕开 `LIGHT_COUNT`，同时把 9×9 面光硬编码进了代码（D1）。**不要照抄它**，照 §5.2 的方案 A。

---

## 3 Reservoir 的三种形态

**不要一个结构体打天下**。DI / GI / PT 三种复用的"样本"含义完全不同，字段也不同。下面给出建议结构，并标注哪些字段来自哪个已验证的源。

### 3.1 DI 蓄水池（直接光照，样本 = 光源上的一个点）

```cpp
// 未打包（shader 内运算用）
struct DIReservoir {
    uint  lightData;      // bit0..30 光源索引，bit31 有效性
    uint  uvData;         // 16-bit 定点 UV（复用时不存位置，存参数）
    float weightSum;      // 流式阶段 = Σw；Finalize 后 = W
    float targetPdf;      // 选中样本的目标 pdf（当前像素域）
    float M;              // 候选数（pairwise MIS 下为 float）
    uint  packedVisibility;
    int2  spatialDistance;
    uint  age;
    float canonicalWeight;
};
```

来源：`SIByL:...\common\restir_di_def.h:10-25`。

**为什么存 UV 而不是世界坐标**：RTXDI 的做法是"样本引用"——存 `(lightIndex, uv)`，用的时候按当前着色点重新求位置与 pdf。这样复用/移位都变成参数变换，省内存也避免精度问题。

打包成 24 B 存进 structured buffer（`restir_di_def.h:35-42`）：

```
uint lightData;   // 索引 + 有效性
uint uvData;      // 16-bit 定点 ×2
uint mVisibility; // 低 18 位 visibility，高 14 位 M
uint distanceAge; // 低 16 位 spatialDistance，高 8 位 age
float targetPdf;
float weight;     // = 1/PDF 的倒数形式
```

### 3.2 GI 蓄水池（间接光照，样本 = 第二跳命中点）

```cpp
struct GIReservoir {
    float3 position;   // 第二跳命中点
    float3 normal;
    float3 radiance;   // 该点来的入射辐亮度
    float  weightSum;  // 流式 = Σw；Finalize 后 = W
    uint   M;
    uint   age;
    uint   RNGState;   // 复现该样本所需的随机数状态
};
```

来源：`SIByL:...\gi\include\GIReservoir.hlsli:25-41`。打包成 **32 B**（`float3 position` 12 B + 5×4 B：`packed_miscData_age_M`、`packed_radiance`、`weight`、`packed_normal`、`RNGState`）；其中 `normal` → octahedral 2×16 bit，`radiance` → RGBE，`M`/`age` 各 8 位，高 16 位留给应用。

**关键点**：`radiance` 是"沿 `position → 接收点` 方向的入射辐亮度"的**烘焙值**。复用到一个新的接收点时，这个值被当作不变 —— 这就是 ReSTIR GI 有偏的根源（理论文档 §7.6）。`RNGState` 的存在是为了让样本可复现（重放/重连需要）。

### 3.3 PT 蓄水池（路径复用，样本 = 一整条路径）

这是你真正要新写的。基于 GRIS，样本是带 lobe 标签的路径（理论文档 Eq 6.12）：

```cpp
struct PTReservoir {
    // ---- 选中样本 ----
    uint   pathLength;        // 顶点数
    uint   pathFlags;         // 打包：长度、采样技术、是否有 delta 顶点
    float  weightSum;         // Σw
    float  targetPdf;         // p̂(Y)
    float  M;
    uint   age;
    // ---- 历史路径的"种子"：用来 random replay 复现整条路径 ----
    uint   initRandomSeed;    // 主命中的随机状态（replay 起点）
    float3 rcVertexPos;       // 重连顶点 x_k
    float3 rcVertexNormal;
    float3 rcVertexRadiance;  // 缓存的重连后贡献
    uint   rcVertexId;        // 三角 id + 重心坐标打包
    float  J;                 // 缓存的重连 Jacobian
    // ---- 可选：采样时预计算的量，复用时可省一次求值 ----
    float  cachedPdf;
};
```

（字段顺序仅为建议，按 §3.4 的对齐规则重排。）

来源与依据：
- `pathFlags` / lobe 标签：理论文档 §9.4、Eq 6.12；
- `initRandomSeed` + `rcVertex*` 的"每像素常数存储"：理论文档 §9.4 与 GRIS §8 的结论（"only a reconnection vertex and a random-number-generating seed in addition to other reservoir data"）；
- 88 B 的实测结构体参考：GRIS 论文 §S.4 Algorithm 1。

**PT 蓄水池的核心难点**：它不能像 DI 那样存"样本引用"，因为路径的每个顶点都要能在移位后被复用。所以要么存整条路径（贵），要么存"一颗种子 + 重连顶点"（GRIS 的选择，每像素常数存储）。

### 3.4 对齐与双写规则

**前提：本仓库是标量布局（scalar layout），不是 std430。** `Application.cpp:231-234` 强制了 `GLSLForceScalarLayout = 1`，效果等价于给所有 buffer/push constant 加 `layout(scalar)`：

- `float3` = **12 B / 4 B 对齐**，`float4` = 16 B，`float2` = 8 B；**没有** vec3 的 16 B 对齐，也没有"后接 float2 就跳到 24"的规则。
- `float3 a; float b;` 在标量布局里就是 `a@0`、`b@12`，紧接着的下一个 `float2` 在 16。
- 所以：**不要为了"满足 std430"手动补 padding**。补出来的字节 Slang 侧不存在，偏移表分叉，症状是"参数怎么调都没反应"或"画面随机错位"。

四条规则：

1. **布局以编译期断言为准，不以记忆为准**。每个新结构体在 C++ 侧写 `static_assert(sizeof(X) == N)` 加逐字段 `static_assert(offsetof(X, field) == K)`。现成范本：`ReSTIR_GI2Shaderio.h:335-419`（`GIReservoir` 64 B）与 `:392`（push constant ≤256 B）。现有宏 `CHECK_STRUCT_ALIGNMENT(X)`（[shaderStructType.h](src/common/Shader/shaderStructType.h)）只有 size 检查，不够。
2. **shader 侧注明布局**。本仓库 `.slang` 里对同一批结构体写了 `ScalarDataLayout`（见 `ReSTIR_GI2Shaderio.h:332` 的注释与 `ReSTIRGI/shaders/ReSTIR_GI.slang:4-8`）。
3. **packed reservoir 一律走 structured buffer**。不是因为 16 B 取整（标量布局下没有），而是为了 `stride == sizeof` 且能被 `vkCmdUpdateBuffer` 之外的方式按索引访问。
4. C++ 侧用 `shaderio::` 命名空间，Slang 侧 `#include` 同一个头，**加字段两边同时改**。

> 为什么这里要强调：`AGENTS.md` 的 shader 小节写的是"注意 std430 / vec3 对齐"，那是上一轮遗留的说法，与本仓库现行编译选项不符。**以本节和 `static_assert` 为准。**

### 3.5 $M$ 的语义（三种身份，别混）

| 语境 | 含义 | 谁改它 |
|---|---|---|
| 流式 RIS | 已见候选数 | 每次 `StreamSample` +1 |
| 合并两个蓄水池 | 两个候选池之和：`M += newM` | 合并函数 |
| 跨帧历史 | "置信度"，受 M-cap 限制 | 时间复用后 `min(M, M_cap)` |

**与理论文档的记号对照**：理论文档把「本轮候选数」记作 $M$、把「置信度」记作 $c$（上界 $c_{cap}$）——它沿用了 Course Notes 的约定（原文："We adopt the convention of denoting confidence by $c$ and its cap by $c_{cap}$."）。本文与下面的代码沿用 ReSTIR 的历史写法，统一用 $M$ / $M_{cap}$。**两者是同一个量的两种命名传统，不是三个量**；读老代码时判据是「合并时无条件相加的那个是置信度」。

**M-cap 是必须的**：无上限时旧样本的相对权重指数衰减到 0，会收敛到错误结果（GRIS §6.4）。实测取值：GRIS 用 $M_c=20$；SIByL 用 `min(M, 20)`（`GIResamplingFunctions.hlsli:382`）与 `maxHistoryLength = 8`（`SE.Addon.RestirGI.cpp:163`）；本仓库现有 `ReSTIR_GI` 用 `Max_Temporal_Confidence 20`（[ReSTIR_GI.slang:10](src/renderer/ReSTIRGI/shaders/ReSTIR_GI.slang)）。**20 是这些实现里最一致的经验值，建议照用。**

---

## 4 Pass 图与同步

### 4.1 三条路线的 pass 划分

**ReSTIR DI**（参考 `SIByL:...\raytracer\restir_di\`，注意该实现是死代码，仅借结构）：

```
[可选] Presample lights   → 每 tile 预采一组光源索引 + 1/pdf（RIS buffer）
Initial samples           → 打主光线拿 surface；采 N 个光源样本 → RIS → 写 reservoir
Temporal resampling       → 用速度重投影，合并上一帧 reservoir
Spatial resampling        → 采 M 个邻居，逐个重算 p̂ 后合并
Shading                   → 用 W 着色 + 可见性
```

RTXDI 把 temporal + spatial 融合成 `fused_resampling.rgen`（`SIByL:...\fused_resampling.rgen:41`），好处是少一次显存往返；坏处是调试困难。**建议先分开写，跑通再考虑融合。**

**ReSTIR GI**（`SIByL:...\addon\restirgi\`，真实可运行；注意实际启用的图把首段换成了 `VXGuiderReSTIRGIPass`，但三段复用逻辑就是 addon 原样）：

```
InitialSample      → 主光线 + BSDF 采样方向 → 命中第二跳 → 存 GIReservoir
TemporalResampling → 重投影 + 邻域搜索 + Jacobian + 合并 + Finalize
SpatialResampling  → 邻域偏移表取 M 个邻居 + Jacobian + 合并
FinalShading       → 用 W 着色
```

**GRIS / ReSTIR PT**（你的目标）：

```
Pass 0  GBuffer      → 光栅写速度（复用 §2.7 的做法）；可选同时写深度/法线
Pass 1  Initial      → 打一棵 path tree（NEE + BSDF 采样），RIS 选出 1 条 canonical 路径
                       → 记录 initRandomSeed、重连顶点 (x_k)、PSS 下的 F(Y) 与 J 缓存
Pass 2  Temporal     → 路径样本按时间重投影；MIS = Talbot（Eq 36）
Pass 3  Spatial      → hybrid shift 移位到邻居；MIS = defensive pairwise（Eq 38）
Pass 4  Shade        → out = F(Y) * W_Y
```

> 与 GI 的根本差别：GI 移位的是**一个点**（第二跳命中点），PT 移位的是**一条路径**（要重放前面的顶点、只重连最后一段）。所以 PT 的 Pass 1 必须留下"能复现整条路径"的种子。

### 4.2 双缓冲与屏障

现有实现的双缓冲做法（[ReSTIR_GI.cpp:148-191](src/renderer/ReSTIRGI/ReSTIR_GI.cpp)）：

```cpp
RIS(cmd);
nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
TemporalReuse(cmd);
nvvk::cmdMemoryBarrier(cmd, ...COMPUTE..., ...COMPUTE...);
SpatialReuse(cmd);
nvvk::cmdMemoryBarrier(cmd, ...COMPUTE..., ...COMPUTE...);
shade / tonemap
```

`pixelDataBuffer` 与 `pixelDataBuffer_lastFrame` 是**两块独立的 buffer**，pass 末尾用 `vkCmdCopyBuffer2` 把当前帧拷进 lastFrame（[ReSTIR_GI.cpp:607](src/renderer/ReSTIRGI/ReSTIR_GI.cpp)）。

**建议改进**：不要拷贝，改用**指针翻转**（两个 descriptor 交替绑定，或用 push constant 里的 buffer index 切换）。RTXDI 的做法就是给每个 pass 传 `inputBufferIndex` / `outputBufferIndex`（`SIByL:...\gi-temporal-resample.slang:16-17`），零拷贝。

**屏障粒度**：光栅 → 计算那条要用
`VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT → VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT`；
计算 → 计算用 `COMPUTE → COMPUTE`。漏屏障的典型症状是**上一帧的 reservoir 偶尔被读到**（画面闪烁、拖影突然跳变）。

### 4.3 `render()` 骨架

```cpp
void ReSTIR_PT::render(VkCommandBuffer* cmdPtr) {
    VkCommandBuffer cmd = cmdPtr[0];
    updateDataPerFrame(cmd);                       // 更新 UBO / 矩阵
    pushInfo = { .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
                 .layout = pipelineLayout, .stageFlags = VK_SHADER_STAGE_ALL,
                 .offset = 0, .size = 256, .pValues = &pushConstant };

    createGBuffers(cmd);                           // 光栅：速度（+可选深度法线）
    nvvk::cmdMemoryBarrier(cmd, COLOR_ATTACHMENT_OUTPUT, COMPUTE);

    vkCmdBindDescriptorSets(cmd, COMPUTE, pipelineLayout, 0, 1,
                            staticDescPack.getSetPtr(), 0, nullptr);
    nvvk::WriteSetContainer write{};
    write.append(dynamicDescPack.makeWrite(shaderio::DynamicSetBindingPoints_PT::eTlas_PT),
                 asManager.asBuilder.tlas);
    vkCmdPushDescriptorSetKHR(cmd, COMPUTE, pipelineLayout, 1, write.size(), write.data());

    initialPass(cmd);  barrier(cmd);
    temporalPass(cmd); barrier(cmd);
    spatialPass(cmd);  barrier(cmd);
    shadePass(cmd);    barrier(cmd);
    Application::tonemapper.runCompute(cmd, gBuffers.getSize(), Application::tonemapperData,
        gBuffers.getDescriptorImageInfo((uint32_t)GBuffers_ReSTIR_PT::eImgRendered),
        gBuffers.getDescriptorImageInfo((uint32_t)GBuffers_ReSTIR_PT::eImgTonemapped));
}
```

每个 pass 都是一个 `vkCmdBindShadersEXT(stage=COMPUTE, &computeShader_X)` + 可选的 `vkCmdPushConstants2` + `vkCmdDispatch`（同 [ReSTIRGI/ReSTIR_GI.cpp:569-589](src/renderer/ReSTIRGI/ReSTIR_GI.cpp) 的 `RIS()` / `SpatialReuse()`）。

---

## 5 场景数据准备

这一节对应「为什么现有实现只能跑一个场景」。**这是从 demo 走向可用的第一道关。**

### 5.1 构建通用区域光列表（替换 D1 的硬编码）

> **先看 §2.8 末尾那张二选一表。** 如果你的场景只有 ≤2 盏解析光，**不需要**这一节——直接把发光实例写进 `SceneInfo.lights[]`（GI2 的做法，见 `init()` 里的灯数 clamp）。这一节和 §5.2 是给"任意灯数 / 发光三角形"用的，PT 属于这一类。

现有写法（[ReSTIR_GI.cpp:198-262](src/renderer/ReSTIRGI/ReSTIR_GI.cpp)）是**在代码里生成** 9×9 面光、写死墙面 AABB 与材质名，只对 `ReSTIR_Test_Scene` 有效。

通用做法：

```cpp
areaLights.clear();
for (auto& instanceSet : scene.staticInstanceSets) {
    for (auto& inst : instanceSet.childInstances) {
        const auto& mat = scene.materials[inst.materialIndex];
        float emisLum = glm::dot(mat.emissive, float3(0.2126, 0.7152, 0.0722));
        if (emisLum <= 0.0f) continue;                     // 非发光，跳过
        // 用 mesh 的局部 AABB × instance 变换，得到世界空间四边面
        // 假设发光体是薄板：取 AABB 两个最大轴作为 edge1/edge2，法线取最短轴
        AreaLight L;
        L.startPos = worldMin;
        L.edge1    = worldMax.x 方向向量;
        L.edge2    = worldMax.y 方向向量;
        L.normal   = normalize(cross(L.edge1, L.edge2));   // 或取最短轴
        L.color    = mat.emissive;
        areaLights.push_back(L);
    }
}
```

要点：
- **发光体必须被当成"光"而不是"几何"**。若同一块面既在 TLAS 里、又被当作解析光采样，主光线打到它时会重复计一次自发光 → 画面过亮。现有 `ReSTIR_GI` **没有做这个排除**：光源 quad 既 `addInstanceSet` 进场景、又进 `areaLights` 显式光列表（[ReSTIR_GI.cpp:217-262](src/renderer/ReSTIRGI/ReSTIR_GI.cpp)），`initNEE` 里也没有"命中点就是光源"的判断；`isPosInLight` 虽已定义（`pathTracingCommon.slang:386`），但全仓库无调用点（唯一一处 `injection.slang:338` 被注释）。**这个规避要自己实现**。
- 面光的**采样要使 solid angle pdf 与位置无关地可复算**（复用时要重算），所以存 `(startPos, edge1, edge2, normal, color)` 五个量就够——这正是 `AreaLight_ReSTIR_GI` 的字段（[ReSTIR_GIShaderio.h:40-46](src/renderer/ReSTIRGI/ReSTIR_GIShaderio.h)）。

### 5.2 发光三角形（当前缺失，且是 PT 的刚需）

`SceneInfo` 里只有 ≤2 个解析光源，**没有发光三角形采样**。而 ReSTIR PT 的路径通常终止在发光三角形上，没有它就写不出通用的 PT。

三种补法，按成本排序：

| 方案 | 做法 | 代价 | 建议 |
|---|---|---|---|
| A. 均匀 + 别名表 | CPU 侧收集所有发光三角形，按面积建别名表（`std::discrete_distribution` 或手写 Vose）；GPU 侧 O(1) 采样 + 面积→立体角 PDF | 一次性 CPU 开销 + 一个 storage buffer | **首选**，实现简单且无偏 |
| B. 每实例代理四边形 | 每个发光实例用世界 AABB 近似成一块四边形 | 近似 → **有偏**（形状不对） | 只在 M0 阶段临时用 |
| C. 光源 BVH / ReGIR | 层级采样 | 实现重 | 后期优化再上 |

方案 A 的数据结构：

```cpp
struct TriangleLight {
    float3 v0, e1, e2;   // 三角形参数化
    float3 radiance;     // 发光亮度 × 面积归一化
    float  pdfArea;      // 面积测度 pdf（= 面积/总面积）
};
```
采样：先按别名表选三角形，再在三角形上均匀取点（`sqrt` 变换），最后把面积 pdf 换成立体角 pdf：$p_\omega = p_A \cdot \frac{\|x - y\|^2}{|\cos\theta_y|}$。注意这个 $\cos\theta_y$ 与 $\|x-y\|^2$ **不是移位 Jacobian，而是面积↔立体角的测度换算**（每次在新的接收点上求 $\hat p$ 都会重算，所以不需要额外修正）；它解释了为什么 DI 复用不需要额外乘 Jacobian（见 §7.1）。

### 5.3 光源采样 PDF 的记账（最容易错的一处）

一次 NEE 采样的总概率密度通常是两级之积：

$$p_{\text{nee}}(x) = \underbrace{p_{\text{select}}(\text{light}_i)}_{\text{选光源}} \cdot \underbrace{p_{\text{area}\to\omega}(x \mid \text{light}_i)}_{\text{在面上取点并转立体角}}$$

现有代码里 `p_nee = 1.0f / (areaLightCount * quad.S)`（[ReSTIR_GI.slang:260](src/renderer/ReSTIRGI/shaders/ReSTIR_GI.slang)），即「均匀选光源 × 面内均匀」的合并写形式。**注意 `quad.S` 的物理含义必须与你的采样一致**——是要立体角还是面积，差一个 $\cos/r^2$ 就会让整幅图偏亮或偏暗一个随距离变化的因子。

> **待确认项**：`quad.S` 在 `sphericalRectangleSample` 里的确切定义（立体角还是别的），建议实现时用一个已知场景（单个 1×1 面光、距离 1）手算校验。

### 5.4 G-buffer / VBuffer / 速度

| 需要的数据 | 来源 | 备注 |
|---|---|---|
| 屏幕空间速度 | 光栅 GBuffer pass 写 `SV_Target0`（§2.7） | **归一化屏幕空间**，重投影时 `screenPos - velocity` |
| 主命中位置/法线/材质 | compute 里 RayQuery 打主光线，存进 `PixelData` | 现成的 `traceRay()` 见 [ReSTIR_GI.slang:32-97](src/renderer/ReSTIRGI/shaders/ReSTIR_GI.slang) |
| 上一帧位置/法线 | 存一份 `PixelData_lastFrame` | 用于几何一致性检验 |
| 路径顶点序列（PT） | Pass 1 里存在 reservoir 或独立 buffer | 存储上限决定 max path length |

### 5.5 push constant 与 uniform buffer 的划分

| 放 push constant（≤256 B） | 放 UBO / storage buffer |
|---|---|
| 矩阵（或指向 `SceneInfo` 的指针） | 光源数组、三角形光别名表 |
| 分辨率、帧号、随机种子 | reservoir 缓冲（双份） |
| 本 pass 的 `inputIndex` / `outputIndex` | `PixelData` / `PixelData_lastFrame` |
| 邻域半径、`M_cap`、阈值 | 大数组一律不进 push constant |

现有 `ReSTIR_GIConstant`（[ReSTIR_GIShaderio.h:23-39](src/renderer/ReSTIRGI/ReSTIR_GIShaderio.h)）就是这个划分的样板：指针 + 标量参数 + 大段 padding。

---

## 6 随机数

### 6.1 种子与分流

现有做法：

```slang
uint randomSeed = xxhash32(uint3(threadIndex, pushConst.frameIndex));   // ReSTIR_GI.slang:416 / :553
```

RAM 里的 `rand(randomSeed)` 是一个可变的 LCG 状态。要点：

- **种子必须含帧号**，否则每帧噪声图案固定，时间复用拿不到新信息，画面会出现"凝固的噪点"。
- **同一个像素的不同 pass 要用不同流**。SIByL 的写法是 `InitRNG(pixelPosition, g_Const.frameIndex + pass * 13)`（`SIByL:...\fused_resampling.rgen:8`）。建议照抄：`seed = hash(pixel, frame, pass)`。
- **不要用线程号 + 常量**，那样每帧相同。

### 6.2 random replay 的随机数契约（PT 必读）

hybrid shift 的 `random replay` 要求：**用基路径（base path）在每个弹射点的随机数，重走下一跳，并做出与基路径相同的选择**。这带来三条硬性工程约束：

1. **必须在 Pass 1 存下"路径开始时的 RNG 状态"**（`initRandomSeed`），而不是存"结束时"的。
2. **每个顶点的随机数消费量必须固定**，不能依赖分支。例如 `if (rough) sampleGGX(); else sampleDelta();` 两者消耗的随机数个数必须一致，否则 replay 会走偏。不一致时要么统一消费个数，要么显式 `skipRandom(n)`。
3. **lobe 标签必须一起存**（理论文档 Eq 6.12 的 $\ell$）。replay 时按 `ℓ_k` 选择"用哪种采样"，才能保证与基路径同分布；没有标签就无法复现。

> 这正是理论文档 §9.4 那句「重连时必须拷贝 lobe 索引 $\ell_{k-1}$ 以保证双射；若该 lobe 不存在于 $y_{k-1}$，则 shift 失败」的工程含义。

### 6.3 常见错误对照

| 症状 | 原因 |
|---|---|
| 噪点图案冻结不动 | 种子不含帧号 |
| 时间复用后出现规律条纹 | 所有像素共用同一随机序列 |
| replay 出来的路径与基路径"差一点点" | 某个分支多/少消费了一个随机数 |
| 同一帧内不同 pass 复用同一批随机数 | 没做 pass 分流 |

---

## 7 Shift 映射与 Jacobian 的工程实现

### 7.1 三类复用的移位形态

| 复用 | 样本是什么 | 移位做什么 | 需要 Jacobian 吗 |
|---|---|---|---|
| **DI** | 光源上的一个点 `(lightIndex, uv)` | 把同一光点拿到新接收点上**重新求值** p̂（光源域里是恒等映射） | **不需要**（$J=1$） |
| **GI** | 第二跳命中点 `position` | 新接收点 → 旧样本点**重连**；方向变了，立体角密度变了 | **需要** |
| **PT** | 一整条路径 | 重放前缀顶点 + **重连**最后一段 | **需要**（PSS 下只有重连那一步） |

**为什么 DI 不需要 Jacobian**：样本是在**光源面上**的参数化（`lightIndex, uv`），相邻像素复用时光源参数完全不变，映射是光源域上的恒等变换。而"面积密度 → 立体角密度"的那次换算发生在**求 p̂ 的采样 pdf 里**（§5.2 的 $\cos/r^2$），每次求值都会重算，所以不需要额外的移位修正。这就是 RTXDI 只需要 `targetPdf` 与 `1/pdf` 两个标量就能做复用合并的原因。

### 7.2 GI 的 Jacobian：公式与代码

SIByL 的实现（`SIByL:...\gi\include\GIResamplingFunctions.hlsli:196-228`，`CalculatePartialJacobian` 从 :196 起）：

```slang
// 计算接收点看样本点方向的"距离 + 余弦"
void CalculatePartialJacobian(float3 recieverPos, float3 samplePos, float3 sampleNormal,
                              out float distanceToSurface, out float cosineEmissionAngle) {
    float3 vec = recieverPos - samplePos;
    distanceToSurface = length(vec);
    cosineEmissionAngle = saturate(dot(sampleNormal, vec / distanceToSurface));
}

float CalculateJacobian(float3 recieverPos, float3 neighborReceiverPos, GIReservoir neighborReservoir) {
    float originalDistance, originalCosine, newDistance, newCosine;
    CalculatePartialJacobian(recieverPos,        neighborReservoir.position, neighborReservoir.normal, newDistance,      newCosine);
    CalculatePartialJacobian(neighborReceiverPos, neighborReservoir.position, neighborReservoir.normal, originalDistance, originalCosine);
    float jacobian = (newCosine * originalDistance * originalDistance)
                   / (originalCosine * newDistance * newDistance);
    return (isinf(jacobian) || isnan(jacobian)) ? 0.0 : jacobian;
}
```

即

$$J = \frac{\cos_{\text{new}} \cdot d_{\text{orig}}^2}{\cos_{\text{orig}} \cdot d_{\text{new}}^2}$$

**这就是理论文档 §7.5 里 ReSTIR GI Eq 11 的形状**，也是 Course Notes Eq 6.15 的立体角 Jacobian。读的时候注意两点：

1. **分子是"新接收点"的量**。`newCosine/newDistance` 是从**新接收点**看样本点算出来的；`originalCosine/originalDistance` 是从**旧接收点**（样本原本的接收者）算的。
2. **这就是"方向约定"的实体**。GI 的重连移位是一对**真正的互逆移位**，所以正向与反向的 Jacobian 确实互为倒数（理论文档 §6.2 的「规则一」）——**写成 $1/J$ 本身不错，错的是把"新接收点"和"样本原本的接收者"这两个角色搞反**，效果等价于用了 $1/J$，后果是**亮暗梯度反着加**。理论文档 §6.2 的「规则二」另外提醒：不要把它与"同一移位的立体角/PSS 两种参数化"混为一谈（那两者的换元结果恰好是 1，不是倒数）。**验证方法**：让两个接收点重合，$J$ 必须等于 1；让新接收点沿样本点反方向远离，$J$ 应随之变化且保持有限（超出 $[0.1, 10]$ 视为无效样本，见下）。

### 7.3 拒绝阈值与"要不要拒绝"

SIByL 有一个现成但**被注释掉**的判断（`GIResamplingFunctions.hlsli:231-239`）：

```slang
bool ValidateGISampleWithJacobian(inout float jacobian) {
    if (jacobian > 10.0 || jacobian < 1.0 / 10.0) return false;   // 立体角比例过于悬殊，丢弃
    return true;
}
```

以及调用处被注释（`GIResamplingFunctions.hlsli:377-378`），作者留了句 `// Could influence unbiasedness (?)`，实际做法是**只把 $J$ 乘进权重、不做拒绝**（`:380` 的 `temporalReservoir.weightSum *= jacobian`）。

**正确的理解**：
- **拒绝一个样本 = 把它的权重设为 0**。只要这个"拒绝条件"依赖的是样本的随机属性（$J$ 的大小），拒绝就会引入偏差 —— 你在有偏地丢弃一部分本该计入的贡献。
- **不拒绝、只乘 $J$**：无偏，但 $J$ 很大时会产生 firefly（高亮噪点）。
- **权衡**：想要无偏就别拒绝；想压 firefly 就用 $J$ 的 clamp（`jacobian = clamp(jacobian, 1/3, 3)`），**clamp 也会引入偏差但幅度可控**，属于工程上常见的"小偏差换稳定"。

**建议**：第一版**不拒绝、不 clamp**（保证无偏，便于用收敛测试验证）；等收敛验证通过、再考虑加 clamp 并用 §11 的对照实验量化偏差。

### 7.4 PT 的 hybrid shift：落到代码的判据

理论文档 §9.4 给了四条判据（Course Notes Eq 6.6–6.11）。工程实现顺序：

```slang
// 1) Pass 1：基路径扫描时，找出"最早的、满足条件的"重连顶点 x_k (k>=2)
//    条件：(Eq 6.8) ||x_k - x_{k-1}|| >= d_min
//         (Eq 6.9) min(alpha(x_{k-1}, l_{k-1}), alpha(x_k, l_k)) >= alpha_min
//    存下 k 与 x_k、以及该顶点处的 lobe 索引

// 2) Pass 3：对每个邻居
//    a. 从本像素 x_1 开始 random replay（拷贝基路径随机数）
//    b. 走到 y_{k-1}，检查
//        (Eq 6.10) ||x_k - y_{k-1}|| >= d_min
//        (Eq 6.7)  min(alpha(x_{k-1}, l_{k-1}), alpha(y_{k-1}, l'_{k-1}), alpha(x_k, l_k)) >= alpha_min
//        (Eq 6.11) min(alpha(y_{k-1}, l_{k-1}), alpha(x_k, l_k)) >= alpha_min
//                  （Eq 6.11 是 Eq 6.7 在"拷贝 lobe 使 l'_{k-1} = l_{k-1}"之后的简化形，见 Course Notes 脚注 5）
//        (Eq 6.6)  min(||x_k-x_{k-1}||, ||x_k-y_{k-1}||) >= d_min
//    c. 断言不存在 k' < k 同时满足上述条件 —— 否则双射被破坏，返回 undefined（w=0）
//    d. reconnection：y_k = x_k，并拷贝 lobe 索引 l_{k-1}
//    e. PSS 下 J = 重连那一步的局部 Jacobian（replay 部分恒等）
```

**参数建议值**（论文值 + 本仓库现状；`SIByL:...\SE.Addon.RestirGI.cpp:160-170` 与理论文档 §9.4）：

| 参数 | 建议值 | 来源 / 本仓库现状 |
|---|---|---|
| `d_min` | 场景尺度的 1%–5% | GRIS §8.3；本仓库未实测 |
| `alpha_min`（GGX roughness） | 0.2 | GRIS §8.3；本仓库材质没有直接 `alpha` 读数，需从 `roughness` 换算（未验证） |
| `M_cap` | 20 | GRIS §8.3；本仓库 GI2 默认 20（`rendererInfo.xml` 未覆盖时用代码默认） |
| 空间邻居数（实时） | 论文 3 / **本仓库默认 4** | GRIS §8.3；`939dbe6` 把 GI2 默认翻成 4（修复后偏差 ≤0.2%） |
| 空间邻居半径 | 20 px | GRIS §8.3；`rendererInfo.xml` 的 `<spatialRadius value="20">`（改它要重启） |
| 空间邻居数（离线） | 6，半径 10 px，3 轮 | GRIS §8.3；本仓库未做离线路径 |
| 初始路径树（离线） | 32 | GRIS §8.3；本仓库未做 |

> `d_min` 与 `alpha_min` 是**场景相关**的，论文只给符号不给绝对值。实现时把它们做成 `uiRender()` 里的可调参数，先用上表初值。

### 7.5 不可逆样本：返回 undefined 而不是"跳过"

理论文档 Eq 19 的分段形式明确写了：**移位不存在时 $w_i = 0$**。工程上要区分两种写法：

```slang
// ✗ 错：直接 continue，等于这次候选根本没被考虑，但这个候选是"应该存在"的
if (!shiftValid) continue;

// ✓ 对：让这个候选以 0 权重参与（M 仍然加 1 或按你的 M 语义处理）
float wi = shiftValid ? (mi * p_hat * Wi * J) : 0.0;
```

差别在于 $M$ 的语义：跳过会让 $M$ 少算一个候选，使得 $\frac{\sum w_j}{M}$ 的归一化与真实候选数不符。**RTXDI 的做法也是把无效样本以 0 权重进入流式合并**。

---

## 8 MIS 三族权重的落地写法

理论见理论文档 §8.5 与 GRIS Eq 36/37/38。这里只给可编译的形式与选择建议。

记号：$\hat p$ 是当前像素的目标函数，$\hat p_{\leftarrow i}(y) = \hat p_i(T_i^{-1}(y))\,|\partial T_i^{-1}/\partial y|$ 是把 $y$ 经逆移位拉回源域 $i$ 后算出的目标值，$R$ 是 canonical 样本索引集，$|R|$ 其个数，$M$ 候选总数。

### 8.1 三族权重

**Generalized Talbot（Eq 36）**

$$m_i(y) = \frac{\hat p_{\leftarrow i}(y)}{\sum_{j=1}^{M}\hat p_{\leftarrow j}(y)}$$

实现了"按各源域的可能性分摊"，与 Veach 的 balance heuristic 同构。代价 $O(M^2)$（每个候选都要算所有 $\hat p_{\leftarrow j}$）。

**Uniform pairwise（Eq 37）**

$$m_i(y) = \begin{cases}\dfrac{1}{M-|R|}\displaystyle\sum_{j\notin R}\dfrac{\hat p(y)}{|R|\hat p(y)+(M-|R|)\hat p_{\leftarrow j}(y)} & i\in R\\[2mm] \dfrac{\hat p_{\leftarrow i}(y)}{|R|\hat p(y)+(M-|R|)\hat p_{\leftarrow i}(y)} & i\notin R\end{cases}$$

把 MIS 限制在"自己 vs 目标"这一对上，复杂度降到 $O(M|R|)$。

**Defensive pairwise（Eq 38）**——GRIS 实际用的空间复用权重

$$m_i(y)=\begin{cases}\dfrac{1}{M}+\dfrac{1}{M}\displaystyle\sum_{j\notin R}\dfrac{\hat p(y)}{|R|\hat p(y)+(M-|R|)\hat p_{\leftarrow j}(y)} & i\in R\\[2mm] \dfrac{M-|R|}{M}\cdot\dfrac{\hat p_{\leftarrow i}(y)}{|R|\hat p(y)+(M-|R|)\hat p_{\leftarrow i}(y)} & i\notin R\end{cases}$$

比 uniform 版略贵，但**保证 canonical 样本的权重永远不低于非 canonical**，更稳。GRIS §8 的原话是：空间复用用 Eq 38，实时版的时间复用用 Eq 36，两者都取 $|R|=1$。

### 8.2 $|R|=1$ 时的化简（直接可写）

只有当前像素一条 canonical 路径时（$\hat p_{\leftarrow \text{canon}}(y)=\hat p(y)$），defensive 化为：

$$m_{\text{canon}}(y)=\frac{1}{M}+\frac{1}{M}\sum_{j\notin R}\frac{\hat p(y)}{\hat p(y)+(M-1)\hat p_{\leftarrow j}(y)},\qquad
m_{\text{reused},i}(y)=\frac{M-1}{M}\cdot\frac{\hat p_{\leftarrow i}(y)}{\hat p(y)+(M-1)\hat p_{\leftarrow i}(y)}$$

**这个求和是 $O(M)$，实时算得起——必须真的算。** 别被"求和"两个字吓到：canonical 那一条要把 $M-1$ 个候选各算一次（每次只是在一个已知分母上取一个比值，$O(1)$），而每个 reused 候选自己只有一项。总计 $O(M\lvert R\rvert)=O(M)$，不是 $O(M^2)$。GRIS 的实时版本就是 3 个邻居 → 3 项；离线 6 邻居 → 6 项。**§8.1 里"复杂度降到 $O(M\lvert R\rvert)$"说的就是这件事。**

具体写法（$|R|=1$，`C` 是含 canonical 的候选总数，即 $M$）：

```
p̂(y)     = 当前接收点对 y 的目标值
den_j    = p̂(y) + (C-1)·p̂_{←j}(y)        // 每个邻居算一次
m_canon  = 1/C + (1/C) · Σ_j [ p̂(y) / den_j ]
m_j      = ((C-1)/C) · p̂_{←j}(y) / den_j
自检（要求全部项在同一个 y 上）：m_canon + Σ_j m_j == 1
```

**⚠ 最容易写错的一点：$y$ 必须是同一个。** §5.3 的 Eq 19/22 要求*每个候选在自己的样本 $Y_i$ 上*求值，
所以第一遍只有 $m_j(Y_j)$，**算不出 $m_c$**。$m_c$ 要的是 $m_c(Y_c)$，必须把每个邻居的
$\hat p_{\leftarrow j}(Y_c)=\hat p_j(T_j^{-1}(Y_c))/J_j^{*}$ 再求一次：用**邻居的接收点 +
canonical 的辐射亮度**（$\omega_i^*=\mathrm{normalize}(x_{2c}-x_{1j})$），$J_j^{*}$ 在 **canonical 的
样本点**上调用移位雅可比（不能复用邻居那一遍的 $J_j$，求值点不同）。代价仍是 $O(M)$。

| 写法 | 后果 |
|---|---|
| ~~`m_c = 1 − Σ_j m_j(Y_j)`~~ | **有偏（本仓库实际踩过，k=1/2/3 偏差 +23.7/+42.5/+53.9%）**。`1−Σ` 只在**同一 y** 下等于 $m_c$；各 $Y_j$ 不同时，无效邻居的那一份被 canonical 吸收，偏差 $\propto(1-F_C)\,k^2/(k+1)^2$ |
| `m_c = 1 − Σ_j m_j(Y_c)`（补第二遍） | 正确，且浮点上 $\sum=1$ 更稳，推荐 |
| 直接写 $1/C+(1/C)\sum_j\hat p(Y_c)/\mathrm{den}_j$ | 同样正确（与上一行代数恒等，只差舍入） |

**推论：把 `m_c + Σ_j m_j == 1` 当运行时断言是错的**——这个和只在同一 $y$ 成立，而实现里两边分别落在
$Y_c$ 与 $Y_j$ 上，**同一帧必然不等于 1**。要做自检，就单独建成"全部在 $Y_c$ 上"的和再比。

**$C$ 的口径**：`C = 1 + k` 里的 $k$ 是**候选槽位数**，包含移位被拒/被遮挡的候选——邻居集不允许依赖
样本内容（否则偏差随场景变化）。被拒候选按 $m_i=0$ 参与，它的 $1/C$ 份额留在 canonical 里。

**可见性**：canonical 项的 $\hat p_j(T_j^{-1}(Y_c))$ **也必须**过 $V(x_{1j},x_{2c})$。漏了它，被遮挡的移位
仍然给出一个正的目标值 ⇒ 它的份额从 $m_c$ 里被扣掉，而它自己的 $w_j$ 是 $0$（第一轮已被 $V$ 拒）⇒
这块能量无人认领；邻居全被挡时 $m_c$ 本应回到 $1$
（$1/C+(C-1)/C$），漏了 $V$ 会停在 $1/C$ 附近。GRIS 原文的说法是：给 $\hat p_i$ 不乘 $V$ 会产生
"有正目标值却永远采不到"的路径，$\mathrm{supp}\,\hat p_i\not\subset\mathrm{supp}\,X_i$，该样本就不再 canonical。

**量级（本仓库 veach-ajar 实测，$k=4$）**：漏 $V$ 只让全图能量低 **0.83%**，但它在 $\hat p(Y_c)>0$ 的像素里
命中 **37.4%** —— 所以它是**正确性问题**，不是"补上画面就会变亮"的问题。**受影响像素的中位亮度是 43.2，
而 $\hat p(Y_c)>0$ 的全集是 31.4** ⇒ 它是**亮像素上的份额记账修正**，**不要**拿它解释暗区
（早期草稿写过"折线/接触边缘/半影处系统性变暗"，那是未实测的猜测，已作废）。暗区更可能是**单帧命中率**造成的方差
（默认 `neeAtX1=0` 时直射光只来自 BSDF 射线命中光源），
那种情形帧数 ×10 会收敛到同一点；只有当帧数 ×10 后收敛到一个**偏暗的固定值**，才是真正的支撑缺口。

**不要用下面这些"折中"**（它们是偏差源，不是优化）：

- ~~$m_i=\hat p_{\leftarrow i}/(\hat p+\hat p_{\leftarrow i})$~~：这不是 Eq 38 的任何一项。对 $|R|=1$、$M>2$，$\sum_j m_j$ 一般 $>1$，加上 $m_c$ 后单位分解被破坏 → 有偏，而且偏差随邻居数变化（与 §8.4 末尾那条"重复计入"警告同源：都是 $\sum_i m_i\neq1$）。
- ~~"只比较自己 vs 当前候选"~~：同上。GRIS 的 pairwise 之所以叫 pairwise，是因为它把 $M$ **元**平衡拆成 $M-1$ 个**二元**平衡再按 $1/M$ 加权平均——省掉那个平均就不再是 pairwise MIS。

> 什么时候可以省：如果某一步只有 **2 个**候选（典型是时间复用：自己 + 上一帧），那 Eq 38 和 $m=M_{\text{old}}/(M_{\text{cur}}+M_{\text{old}})$ 恰好等价（GRIS §6.2 的 reservoir merge 就是这么定义的），可以直接用后者。

### 8.3 现有实现的写法与偏差

本仓库的空间复用是"Talbot 式"的（[ReSTIR_GI.slang:458-491](src/renderer/ReSTIRGI/shaders/ReSTIR_GI.slang)）：

```slang
float p_x_i = dot(pixelData_x_i.f, 1.0f);           // 源域的目标值
float p_x_j_sum = p_x_i * pixelData_x_i.reservoir.M;
for (j ...) { p_x_j_sum += p_x_j * pixelData_x_j.reservoir.M; }
float mi = p_x_i * pixelData_x_i.reservoir.M / max(p_x_j_sum, 1e-30f);
float wi = mi * p_hat_x_i * pixelData_x_i.reservoir.W;
```

结构是对的（$\hat p_i M_i / \sum_j \hat p_j M_j$，即带置信度的 Talbot），但有 **D2/D3/D4** 三个缺陷（附录 D）。

### 8.4 写法建议

| 场景 | 建议权重 | 理由 |
|---|---|---|
| DI 的空间复用 | 两两 balance（$O(1)$）或带 $M$ 的 Talbot | 邻居少、$\hat p$ 便宜 |
| GI/PT 的**空间**复用 | **defensive pairwise（Eq 38）**，$|R|=1$，$O(M)$ 真算 | GRIS 的选择，canonical 优先；见 §8.2 的写法 |
| GI/PT 的**时间**复用 | **generalized Talbot（Eq 36）** | 历史候选与当前候选只有一对，$O(1)$ 可得 |
| 只有 2 个候选的 merge | $\frac{M_{\text{old}}}{M_{\text{cur}}+M_{\text{old}}}$ | 与 Eq 38 在 2 元情形下等价；**仅限 2 元**，别推广到 $k$ 个邻居 |

> **不要**在空间复用里把同一个邻居样本既当 canonical 又当 reused 计入两次 —— 那是附录 D 里 D3 的同类错误，会导致域重叠区过亮。
>
> **也不要**为了"省"把 Eq 38 化简成 $m_i=\hat p_{\leftarrow i}/(\hat p+\hat p_{\leftarrow i})$：那会让 $\sum_i m_i\neq1$，是上面"重复计入"的 **反面**（漏计/多计混杂），同样破坏单位分解，而且偏差随邻居数变化、很难归因。

---

## 9 有偏与去偏

### 9.1 有偏近似清单（按"是否可接受"排序）

| 近似 | 出处 | 偏差性质 | 建议 |
|---|---|---|---|
| **M-cap**（$M\le 20$） | GRIS §6.4 | 有意的、可控的有偏，换来历史不被稀释 | **保留**，无它反而不收敛 |
| **可见性复用** | Course S8 p.47 / RTXDI | 复用邻居/历史的可见性 → 累积偏差 | 只做**门控**（$\hat V=0$ 则权重 0），**不写回历史** |
| **Jacobian clamp** | 工程惯例 | 引入偏差，压 firefly | 先不用；有 firefly 再加 |
| **GI 的"辐亮度沿重连方向不变"** | ReSTIR GI §4 | 对 specular 完全不成立 | 只在 M2 阶段的 GI 里用；PT 必须用完整路径贡献 |
| **空间复用不做几何检验** | 现有实现 D5 | 跨物体错误复用 → 局部错误 | **必须修**，见 §9.2 |
| **无效样本直接跳过而非 0 权重** | §7.5 | $M$ 与 $\sum w$ 不一致 | **必须修** |

### 9.2 邻域有效性检验（现有实现缺失）

`getPixelData` 只检查 `materialIndex != -1 && reservoir.W != 0`（[ReSTIR_GI.slang:27](src/renderer/ReSTIRGI/shaders/ReSTIR_GI.slang)），**没有深度/法线检验**。后果是：物体边缘的像素会拿背景或另一物体的样本，产生"拖影穿过轮廓"。

正确做法（RTXDI 的真实实现在 `SIByL:...\addon\gbuffer\gbuffer_prev_interface.hlsli:60-68`，GI 时间复用在 `SIByL:...\GIResamplingFunctions.hlsli:337-341` 调用它）：

```slang
// gbuffer_prev_interface.hlsli:60-68
bool IsValidNeighbor(float3 ourNorm, float3 theirNorm, float ourDepth, float theirDepth,
                     float normalThreshold, float depthThreshold) {
    return (dot(theirNorm, ourNorm) >= normalThreshold)
        && CompareRelativeDifference(ourDepth, theirDepth, depthThreshold);
}
```

（`CompareRelativeDifference` 是同一文件里的相对深度比较工具，等价于 `abs(d0-d1)/max(d0,d1) < thresh` 这类归一化判据；要自己实现时按你的深度尺度选一种并固定。）

实测参数：`temporalNormalThreshold = 0.5`、`temporalDepthThreshold = 0.1`（`SIByL:...\SE.Addon.RestirGI.cpp:165-166`）。

> 注意：`0.5` 是 **dot 阈值**（不是夹角），对应约 60°；有些实现用夹角余弦的不同写法，抄的时候确认一下。

### 9.3 bias correction 的三档（GI 阶段用）

SIByL 的实现（`SIByL:...\GIResamplingFunctions.hlsli:405-431`）分两档：

```slang
if (tparams.biasCorrectionMode >= 1) {
    float pi    = selectedTargetPdf;                       // 选中样本在新域的 p̂
    float piSum = selectedTargetPdf * inputReservoir.M;    // 当前样本的贡献
    if (IsValidGIReservoir(curReservoir) && foundTemporalReservoir) {
        // 反向求：若把"当前样本"拿到上一帧的接收点上，它的 p̂ 是多少
        float temporalP = GetGISampleTargetPdfForSurface(curReservoir.position, curReservoir.radiance,
                                                         temporalSurface, prev_camera.posW);
        if (tparams.biasCorrectionMode == 2 && temporalP > 0) {
            // 模式 2：再用上一帧的 TLAS 做一次可见性检验，剔除"其实提不出来"的样本
            if (!GetTemporalConservativeVisibility(temporalSurface, curReservoir.position, RNG))
                temporalP = 0;
        }
        pi = selectedPreviousSample ? temporalP : pi;
        piSum += temporalP * temporalReservoir.M;
    }
    FinalizeGIResampling(curReservoir, /*num=*/pi, /*den=*/piSum * selectedTargetPdf);
} else {
    FinalizeGIResampling(curReservoir, 1.0, selectedTargetPdf * curReservoir.M);   // 无校正
}
```

**三档的含义**：
- `mode 0`：不做反向 pdf 修正 —— 最简单，但在两帧接收点差异大时偏亮/偏暗。
- `mode 1`：用**当前帧**的信息算反向 $\hat p$，把"这个样本在新域能被提出来的概率"补进分母。
- `mode 2`：在 mode 1 基础上再对反向样本做**保守可见性**测试，剔除实际提不出来的样本。最准，最贵（多一根光线的代价）。

**建议**：GI/PT 从 `mode 1` 起步；要压 firefly/漏光再上 `mode 2`。

### 9.4 可见性复用的正确姿势

RTXDI 在 reservoir 里存了 `packedVisibility` + `spatialDistance` + `age` 三个字段（`restir_di_def.h:18-23`），就是为了"**跨像素/跨帧复用可见性结果**"：如果某个邻居离当前像素足够近（`spatialDistance` 小）且生成时间不久（`age` 小），它缓存的可见性可以当作当前像素的近似可见性用，**省掉一根 shadow ray**。

**红线**（Course S8 明确警告）：**不要把复用来的可见性写回历史**。一旦写回，一个错误的可见性会沿着时间链无限传播，误差累积成"不知道为什么"的黑斑或漏光。正确做法是让它只影响**当帧**的着色。

---

## 10 性能工程

### 10.1 先做对，再做快

按经验，ReSTIR 的性能瓶颈通常不在算术，而在**发散 + 带宽**。下列顺序收益从高到低：

1. **减少每像素的光线数**（最重要）。空间复用里对每个邻居都打一根 shadow ray 是主要开销。RTXDI 用"可见性复用"把大部分邻居的光线省掉；也可以直接用"邻域内共享可见性"。
2. **groupshared 邻居缓存**。现有实现已有：`sharedPixelData[16][16]`，同 group 内的邻居从共享内存读，否则读全局（[ReSTIR_GI.slang:18, 24-26](src/renderer/ReSTIRGI/shaders/ReSTIR_GI.slang)）。**这是必抄的优化**。
3. **block-linear 存储**（`RTXDI_RESERVOIR_BLOCK_SIZE 16`）。相邻像素的 reservoir 落在相邻地址，命中 L1/L2。线性扫描顺序会让邻居访问跳跃 720/1080 个元素。
4. **避免 warp 内随机分支**。幻灯片实测：一次随机的 `if` 会造成 32× 串行化（Course S8 p.5）。把"随机选邻居"改成分层/查表，让同 warp 走同一分支。
5. **光源子集 / 重要性预采样**。光源多时（>几千），用 RIS buffer 每 tile 预采一组候选光源（`SIByL:...\restir_di.glsl:229-257` 的 `PresampleLocalLights`），把每样本的 O(N) 搜素降为 O(1)。实测可把候选选择成本降约 50×（Course S7 p.35）。
6. **降低分辨率做复用**。半分辨率 reservoir + 全分辨率着色，或 checkerboard 更新。
7. **缓存一致性**：`float3` 打包成 `float4` 对齐；避免 `if` 里加载。

### 10.2 每 pass 预算的观测方式

在 `render()` 里给每个 pass 插 `NVVK_DBG_SCOPE`/时间戳，先把**每 pass 的 ms** 打出来，再谈优化。现有代码用了 `SCOPED_TIMER(__FUNCTION__)` 做 CPU 侧计时（[ReSTIR_GI.cpp:401](src/renderer/ReSTIRGI/ReSTIR_GI.cpp)），GPU 侧建议加 timestamp query。

> 参考资料只给了端到端数字（如 RTX 4090 上 hybrid shift 9.4 ms vs naïve 7.3 ms、ReSTIR PT 1 spp 9.4 ms vs PT 4 spp 10.5 ms），**没有逐 pass 分解**。所以只能自己测。

### 10.3 存储预算

| 项 | 估算 |
|---|---|
| GBuffer（速度 1 张 **RGBA32F** + 深度 D32） | 1080p ≈ **33 MB + 8 MB**；GI2 实际开 2 张 color（`createGBuffer(true, true, eImgTonemapped)`，[ReSTIR_GI2.cpp:1369](src/renderer/ReSTIRGI2/ReSTIR_GI2.cpp)）→ **≈ 66 MB**，再加一张 RGBA8 postProcess ≈ 8 MB |
| `PixelData`（per pixel，含 reservoir） | 若 80 B/像素 → 1080p ≈ 166 MB × 2（双缓冲） |
| PT reservoir（含路径种子） | 若 96 B/像素 → 1080p ≈ 200 MB × 2 |
| 三角形光别名表 | 几千条 × 64 B ≈ < 1 MB |

**PT 的显存很容易到 800–900 MB（1080p、双缓冲、路径历史较长时）**——这是【推断】，实现时请实测。

> 口径提醒：`Feature.cpp:29` 把所有 color attachment 一律建成 `VK_FORMAT_R32G32B32A32_SFLOAT`（16 B/像素），**没有** R32G32F 这种紧凑格式。所以任何"1 张速度图 ≈ 16 MB @1080p"的估算都要乘 2。真要省，得自己改 `Feature::createGBuffer` 或另建一张 `R32G32_SFLOAT`——那属于跨渲染器的改动，先别碰。

---

## 11 验证与调参

### 11.1 保留"模式开关"做对照实验

现有实现已经有一个很好的设计：`ReSTIR_GI_Mode` 枚举（[ReSTIR_GI.h:18-23](src/renderer/ReSTIRGI/ReSTIR_GI.h)）

```cpp
enum class ReSTIR_GI_Mode { ePT = 0, eRIS, eRIS_Spatial_Reuse, eRIS_SpatialTemporal_Reuse };
```

在 `render()` 里按 mode 开关 pass（`if (mode >= eRIS_Spatial_Reuse) SpatialReuse(cmd);`）。**新实现务必沿用这个模式**，它是定位问题的唯一手段：任何一个 pass 出问题，都能退一档看到"上一步是对的"。

### 11.2 收敛测试（判断有没有偏的唯一硬指标）

1. 固定场景、固定相机、**关闭所有有偏近似**（`M_cap` 设大、不 clamp J、不用可见性复用）。
2. 每帧 1 spp，连续渲染 N 帧（N=512~4096），把结果与**高 spp 路径追踪参考图**比较。
3. 判定：
   - **MSE 随 N 单调下降** → 无偏（方差在收敛）。
   - **MSE 下降到某个平台后不再降，且平台上的图与参考图有明显的亮/暗差** → **有偏**。这时差异区域会告诉你哪个近似在捣鬼（边缘 = 几何检验；暗部 = 能量丢失；高光 = Jacobian；整体偏亮 = 重复计数）。
4. 用 **MAPE**（相对误差）而不是 MSE 做主指标 —— 它对偶发 firefly 更稳（GRIS 论文的 §9.3 就明确用了 L1/MAPE 作为主指标）。

### 11.3 可视化调试

强烈建议加一个 debug 视图（`uiRender` 里选），把下列量画成热图：

| 量 | 正常表现 | 异常表现与对应问题 |
|---|---|---|
| `M` | 随着复用增长，受 `M_cap` 截断 | 恒为 1 → 复用没生效；爆炸 → 没做 cap |
| `W`（权重） | 平滑、量级稳定 | 个别像素 $10^6$ → Jacobian 或 $\hat p$ 记账错误 |
| `p̂(Y)` | 与亮度分布相关 | 大片为 0 → support 覆盖被破坏（理论文档 Eq 15） |
| 逐 pass 输出 | 逐级变干净 | 某 pass 后反而变脏 → 该 pass 的 MIS 或移位有问题 |

### 11.4 常见错误结果 → 排查方向

| 症状 | 优先怀疑 |
|---|---|
| 画面整体偏亮 | 域重叠重复计数（$c_i$ 不满足单位分解）；光源被当几何又当光 |
| 整体偏暗 | support 覆盖丢失；无效样本被跳过而不是 0 权重；$\hat p$ 与 $f$ 错配 |
| 边缘拖影/穿帮 | 缺深度/法线检验（§9.2） |
| 出现随距离变化的亮暗梯度 | Jacobian 装反或漏乘（§7.2、理论文档 §6.2） |
| 高光区 firefly | 移位接受率低 + 无 clamp；`p̂` 有尖峰（`f` 与 `p̂` 不匹配） |
| 时间上闪烁 | 种子不含帧号；M-cap 未生效；双缓冲读到了正在写的缓冲 |
| 改参数无反应 | C++/Slang 结构体不同步（§2.6）；`.spv` 未失效 |

---

## 12 分阶段路线图

每一阶段都要求**能跑、能截图、能对照**，再进下一阶段。不要一次写五个 pass。

| 阶段 | 目标 | 交付判据 |
|---|---|---|
| **M0** | 通用 ReSTIR DI（能跑任意场景） | ① 光源列表从场景自动构建（不再硬编码）；② initial + temporal + spatial + shade 四段跑通；③ 与"直接 NEE 无复用"对比，同 spp 下噪声明显更低；④ 收敛测试通过（MSE 单调降） |
| **M1** | 修掉现有缺陷，做到无偏 | ① 附录 D 的 D2/D3/D4/D5 全部修完；② 无效样本走 0 权重而非跳过；③ M-cap 生效；④ 收敛测试与参考图无明显偏差 |
| **M2** | ReSTIR GI | ① 引入 GI reservoir（$x_2$ 点 + radiance）与重连 Jacobian；② bias correction mode 1 跑通；③ 与 M0+M1 对比，间接光噪声下降 |
| **M3** | GRIS / ReSTIR PT | ① PT reservoir（路径 + 种子 + 重连顶点 + lobe 标签）；② hybrid shift 四条判据齐备；③ PSS Jacobian 正确（用 §7.2 的自检验证）；④ defensive pairwise MIS（空间）+ Talbot（时间）；⑤ 收敛测试通过 |
| **M4** | 性能 | ① 每 pass 有 ms 分解；② groupshared 邻居缓存 + block-linear 布局；③ 可见性复用（只做门控）；④ 达到目标帧时间 |
| **M5** | 健壮性 | ① 换 3 个以上场景/分辨率不崩；② 动态物体（速度正确）③ 参数面板可调且有合理默认值 |

---

## 附录 A 建议的文件清单与职责

放在 `src/renderer/ReSTIRPT/`：

| 文件 | 职责 | 备注 |
|---|---|---|
| `ReSTIR_PT.h` / `ReSTIR_PT.cpp` | 渲染器主体：生命周期、pass 编排、描述符 | 继承 `PathTracingRenderer`；照 [ReSTIR_GI.cpp](src/renderer/ReSTIRGI/ReSTIR_GI.cpp) 的骨架 |
| `ReSTIR_PTShaderio.h` | C++/Slang 共享结构体（reservoir、push constant、绑定枚举） | 加 `CHECK_STRUCT_ALIGNMENT` |
| `shaders/ReSTIR_PT.slang` | 全部 compute 入口（initial / temporal / spatial / shade） | **一个文件多入口**，省编译（§2.3） |
| `shaders/createGBuffers.slang` | 光栅速度 pass | 直接抄 [现有的](src/renderer/ReSTIRGI/shaders/createGBuffers.slang) |
| `shaders/reservoir.slang` | reservoir struct + `StreamSample` / `Combine` / `Finalize` | 语义对照 §1.2 的 SIByL 实现 |
| `shaders/mis.slang` | 三族 MIS 权重 | 对照 §8 |
| `shaders/shift.slang` | 移位映射 + Jacobian | 对照 §7 |
| `shaders/lightSampling.slang` | 区域光 / 三角形光采样 + pdf | 对照 §5 |
| `LightSampling.h` / `.cpp` | CPU 侧：从场景收集光源、建别名表、上传 buffer | 在 `createSourceData()` 里调用 |

**关键约定**：
- 所有 pass 的入口名统一为 `computeMain_<Pass>`，在 `compileAndCreateShaders()` 里一次编译多 `pName`。
- `PixelData` 与 reservoir 用 `inputBufferIndex`/`outputBufferIndex` 做零拷贝翻转，而不是 `vkCmdCopyBuffer2`。

---

## 附录 B 参数速查

| 参数 | 建议初值 | 来源 | 备注 |
|---|---|---|---|
| `M_cap`（历史置信度上限） | 20 | GRIS §8.3 / SIByL | 三处实现一致 |
| `maxHistoryLength` | 8 | `SIByL:...\SE.Addon.RestirGI.cpp:163` | 与 `M_cap` 不同：这是**帧数**上限 |
| 空间邻居数（实时） | 3 | GRIS §8.3 | 半径 20 px |
| 空间邻居数（离线） | 6，3 轮 | GRIS §8.3 | 半径 10 px |
| 初始路径树（离线） | 32 | GRIS §8.3 | |
| `d_min` | 场景尺度 1%–5% | GRIS §8.3 | **场景相关，做成可调** |
| `alpha_min`（GGX roughness） | 0.2 | GRIS §8.3 | 多 lobe 取 max |
| 法线阈值（dot） | 0.5 | SIByL | 约 60° |
| 相对深度阈值 | 0.1 | SIByL | |
| Jacobian 拒绝范围 | [0.1, 10] | SIByL `GIResamplingFunctions.hlsli:233` | **建议先不启用**（§7.3） |
| 初始候选数（实时） | 1 棵 path tree | GRIS §8.3 | 靠 temporal 积累 |
| 初始候选数（离线） | 32 | GRIS §8.3 | |

---

## 附录 C 公式 ↔ 代码对照

理论文档的公式在代码里长什么样：

| 理论 | 理论文档位置 | 代码位置 | 注意 |
|---|---|---|---|
| $w_i = m_i\hat p W_i\lvert\partial T_i/\partial X_i\rvert$ | GRIS Eq 7 / §8.2 | `StreamSample` 的流式合并 | **Jacobian 在最外层**，移位后才乘 |
| $W_Y = c_s W_s \frac{\sum w_j}{w_s}\lvert\partial T_s/\partial X_s\rvert$ | GRIS Eq 18 / §8.3 | `FinalizeGIResampling(res, 1.0, p̂·M)`（`SIByL:...\GIResamplingFunctions.hlsli:128-135`） | **没有额外 $1/M$**（已并入 $w_i$） |
| $\mathrm{supp}\,Y=\mathrm{supp}\,\hat p\cap\bigcup_i T_i(\mathrm{supp}X_i)$ | GRIS Eq 15 / §6.3 | canonical 样本必然存在（每像素 1 spp 新样本） | 少了它 → 系统性变暗 |
| $\sum_i c_i(y)=1$ | GRIS Eq 17 / §6.3 | MIS 权重函数的归一化 | 域重叠时重复计数 → 偏亮 |
| $m_i$（Talbot） | GRIS Eq 36 / §8.5 | `mi = p̂_i M_i / Σ_j p̂_j M_j`（[ReSTIR_GI.slang:490](src/renderer/ReSTIRGI/shaders/ReSTIR_GI.slang)） | 现有写法结构正确，几何项有 D2 |
| $m_i$（defensive pairwise） | GRIS Eq 38 / §8.5 | 需新写（§8.1） | $\lvert R\rvert=1$ 时可化简 |
| 距离/粗糙度可连接条件 | Course Notes Eq 6.6–6.11 / §9.4 | hybrid shift 的 validate 函数（需新写） | 还有"不存在更小 $k'$"这条 |
| PSS 下的 hybrid shift Jacobian | Course Notes Eq 6.16–6.18 / §9.4 | 重连那一步的局部 J | replay 部分恒等（=1） |
| 立体角重连 Jacobian | Course Notes Eq 6.15 / §7.2 | `CalculateJacobian`（`SIByL:...\GIResamplingFunctions.hlsli:209-227`） | 分子是新接收点 |
| extended path sample（lobe 标签） | Course Notes Eq 6.12 / §9.4 | `pathFlags` + 每顶点 lobe 索引 | replay 的双射前提 |
| 目标函数 $\hat p$ | Course Notes Eq 4.4 / §5 | `GetGISampleTargetPdfForSurface`（`SIByL:...`:145-167） | GI 用 `luminance(radiance·bsdf)` |

---

## 附录 D 缺陷清单（带修法）

### D. 本仓库 `ReSTIRGI`（能跑，但要修）

| 编号 | 位置 | 问题 | 修法 |
|---|---|---|---|
| D1 | [ReSTIR_GI.cpp:198-262](src/renderer/ReSTIRGI/ReSTIR_GI.cpp) | 9×9 面光 + 写死墙面 AABB + 写死材质名 `LightBSDF_red/green/blue` | 改为遍历场景发光实例自动构建（§5.1） |
| D2 | [ReSTIR_GI.slang:483-485](src/renderer/ReSTIRGI/shaders/ReSTIR_GI.slang) | 内层 MIS 求 $p_{x_j}$ 时 `d = distance(pixelData_cur.hitPos, …)`，应为 `pixelData_x_j.hitPos`；`G` 的余弦用 $x_j$ 的、距离用 cur 的，不一致 | 改用 `pixelData_x_j.hitPos` |
| D3 | [ReSTIR_GI.slang:426](src/renderer/ReSTIRGI/shaders/ReSTIR_GI.slang) | 空间复用把本像素 `reservoir.M = 0`，自己的样本被丢弃 | 把当前 reservoir 作为第一个候选参与合并 |
| D4 | [ReSTIR_GI.slang:439, 505](src/renderer/ReSTIRGI/shaders/ReSTIR_GI.slang) | `M_sum` 累加所有邻居的 `M`（含未选中者） | 只累加实际参与流式合并的候选 |
| D5 | [ReSTIR_GI.slang:20-30](src/renderer/ReSTIRGI/shaders/ReSTIR_GI.slang) | `getPixelData` 无深度/法线检验 | 加 `IsValidNeighbor`（§9.2） |
| D6 | [ReSTIR_GI.slang:512-517](src/renderer/ReSTIRGI/shaders/ReSTIR_GI.slang) | `1/(frameIndex+1)` 对最终颜色滑动平均，同时又在做时间复用 → 历史被重复计入 | 二选一：要么靠 reservoir 时间复用、要么靠累积，不要叠加 |

### S. SIByL（参考材料，别照抄）

| 编号 | 位置 | 问题 |
|---|---|---|
| S1 | `SE.Addon.RestirGI.cpp:175`、`CustomPipeline.hpp:183` | 硬编码 1280×720 |
| S2 | `gi-initial-sample.slang:50-51` | 只采 `lights[0]` |
| S3 | `gi-initial-sample.slang:86-88` | 未命中 `M++` 但无权重 |
| S4 | `GIResamplingFunctions.hlsli:377-378` | Jacobian 拒绝被注释（有意的取舍，不是 bug） |
| S5 | `GIResamplingFunctions.hlsli:386-390` | 按 age 丢弃被注释（作者经验：会产生偏差） |
| S6 | `common/restir_di.glsl` | **55% 被注释、核心函数只在注释里、按现状编不过** |

---

## 附录 E 待确认（实现时必须实测）

1. **`quad.S` 的物理含义**（[ReSTIR_GI.slang:260](src/renderer/ReSTIRGI/shaders/ReSTIR_GI.slang)）：立体角还是面积？影响整个光源采样 pdf 的量纲。用一个 1×1 面光、距离 1 的场景手算校验。
2. **速度缓冲由谁写**：`eVelocityImage` 在 `ReSTIR_GI.slang:539` 只被读，写入在光栅 GBuffer pass（`createGBuffers.slang:44-61`）。但 `SVGF`/`TAA` 也各自持有 `velocityImage`（`SVGF.cpp:62-64`、`TAA.cpp:68-70`），**需要确认是否存在共享的 velocity 生产者，还是每个 feature 各写一份**。
3. **`SV_Target0` 的格式**：`Feature::createGBuffer` 目前把所有 color attachment 固定成 `R32G32B32A32_SFLOAT`（[Feature.cpp:29](src/feature/Feature.cpp)），想换成 `R16G16_SFLOAT` 得改这个公共函数（会影响所有渲染器）。Velocity 的精度本身够用，瓶颈在格式不可选。
4. **`|R|` 的取值**：实时版按 GRIS 取 1；若你要做离线多 canonical，MIS 公式要按 $|R|>1$ 的通用形式写。
5. **PT 的显存占用**：路径历史长度直接决定每像素字节数，实现后实测。
6. **`PathTracingRenderer` 的 `preRender()` / `updateDataPerFrame()` 约定**：现有一份是空实现（[ReSTIR_GI.cpp:484](src/renderer/ReSTIRGI/ReSTIR_GI.cpp)），新渲染器需要真的填矩阵与帧号。
7. **`ptContext` 与 `sbtGenerator` 的使用是否必需**：`ReSTIR_GI` / `ReSTIR_GI2` 用了 compute + RayQuery，没有走 SBT；如果你要换成 `TraceRay()` + shader binding table，初始化流程要照 `PathTracingRenderer` 补。

---

## 结语：给下一个会话的四句话

1. **不要再去修 `src/renderer/ReSTIRGI/`**。那个目录保留为"旧基线 + 缺陷样本"（附录 D 的 D1–D6 就是它的价值）。GI 的正确实现已经在 `src/renderer/ReSTIRGI2/` 里跑通并通过验证，**PT 从 GI2 的骨架出发**，不要从旧 GI 出发。
2. **理论抄这套文档、数据布局抄 `ReSTIR_GI2Shaderio.h`、API 用法抄 `ReSTIR_GI2.cpp`**，三者不要混用来源。SIByL 只当"这个功能长什么样"的参考，**别抄它的结构体**（它有 S1–S6 若干缺陷）。
3. **每加一个 pass 就跑一次收敛测试**；ReSTIR 的 bug 几乎都表现为"看起来还行，但收敛到错的地方"。
4. **判据必须能落到可机读的输出**（dump 列 / 日志里的自检行）。写不出对应读数的判据，等于没写。

---

## 附录 F 修订记录

**2026-12-08 复核**：把本文所有关于本仓库的断言逐条对代码核了一遍。改的是下面 7 处，**其中前 3 处会直接导致写错代码**。

| # | 位置 | 原文 | 已改为 | 依据 |
|---|---|---|---|---|
| 1 | §2.6、§3.4 | "Slang 默认 std430，`float3` 后面紧跟 `float` 会被打散，手动补 padding" | 本仓库强制 `GLSLForceScalarLayout=1`，`float3`=12 B、无隐式 padding，**不要补 padding**；用 `static_assert(offsetof)` 钉住 | `Application.cpp:231-234`；`GIReservoir` 的 `float3` 走 0/12/24 且 `sizeof==64`（`ReSTIR_GI2Shaderio.h:76-95`）；`AreaLight` 5×`float3`=60 B 按 `sizeof` 上传（`ReSTIR_GI.cpp:299`） |
| 2 | §8.2 | "实时渲染里你通常**算不起**这个求和…工程折中：只比较自己 vs 当前候选" | 求和是 **$O(M)$**，必须真算；给出 $|R|=1$ 的可写形式与单位分解断言；明确禁止那个折中 | Eq 38 的复杂度是 $O(M\lvert R\rvert)$（GRIS 正文），$|R|=1$ 时就是 $O(M)$；折中会让 $\sum_i m_i\neq1$ |
| 3 | §2.5 | "`ReSTIR_GIConstant` 的 `sizeof` **已经超过 256 B**，尾部被静默截断" | 按字段累加**恰好 256 B**，当前没有截断；但"卡满"很危险，必须加 `static_assert(sizeof<=256)`；GI2 是 136 B，还有 ~120 B 余量 | 24+8+8+192+16+8=256；`REsTIR_GI.cpp:160` 的 `.size=256`；`ReSTIR_GI2Shaderio.h:391-392` |
| 4 | §10.3 | "GBuffer（速度 1 张 `R32G32F` + 深度）1080p ≈ 16 MB" | 所有 color attachment 都是 `RGBA32F` → 单张 ≈ 33 MB；GI2 实际开 2 张 ≈ 66 MB | `Feature.cpp:29`、`ReSTIR_GI2.cpp:1369` |
| 5 | §2.2 | `:30 / :47 / :67` | `enum :19`、`RendererTypeMap :39`、`switch :62`，并注明 `ReSTIR_PT` 名字未被占用 | `Renderer.cpp` 实测 |
| 6 | §5.2 | 把 $\cos/r^2$ 说成"隐式的移位 Jacobian" | 那是面积↔立体角的测度换算，不是移位 Jacobian；与 §7.1 统一 | 概念性错误，与 §7.1 自相矛盾 |
| 7 | §7.2 | SIByL `GIResamplingFunctions.hlsli:209-227` | `:196-228` | 函数定义从 :196 起（`:205` 的 `saturate` 是原文就有的） |

**顺带确认、不必再查的**（逐条对过代码）：

- 附录 D 的 **D1–D6** 现象与行号全部成立（9×9 硬编码光源、MIS 几何项用 `pixelData_cur.hitPos`、`M=0` 丢弃自身样本、`M_sum` 重复计数、无深度/法线检验、`1/(frameIndex+1)` 双重累加）。
- SIByL 的 **S1–S6** 成立；`RTXDI_FinalizeResampling` 在 `Engine/Shaders` 下确实没有定义，只被未注释地调用（`restir_di.glsl:1092`）。
- `LIGHT_COUNT == 2`、DI 24 B / GI 32 B packed、push constant 256、`.spv` mtime 缓存机制、`pathTracingCommon.slang` 的几个行号（131/206/268/834/1029/1400）、`REsTIR_GI.slang:260` 的 `p_nee`、`ReSTIR_GI.slang:458-491` 的 Talbot 写法——全部对得上。
- 唯一要注意的是 `.spv`：本仓库**现行**渲染器（含 GI2/PT）走的是 `compileSlangShader(path, {})` 这个重载（`Shader.cpp:8-32`），**每次从源码编译、不读不写 `.spv`**；带 mtime 缓存的重载（`Shader.cpp:33-70`）目前没有调用点。所以"改 shader 没效果先删 `.spv`"对这两个渲染器不适用（详见实施手册的修订记录）。

### F.2 2026-12-09 增量修订（审计后）

| # | 位置 | 改了什么 | 为什么 |
|---|---|---|---|
| 8 | §2.5、§2.8 | `ReSTIR_GI2Shaderio.h:391/392`、`:335-419` 三个行号 → 改成断言块/宏的**符号描述** | `b04f5e2`/`150e389` 之后行号整体漂移（真实位置在 `:430`、`:368-431`） |
| 9 | §2.8、§5.1 | `ReSTIR_GI2.cpp:1392`（灯数 clamp）→ 符号描述 | 同一原因（真实位置在 `init()` 的日志处） |
| 10 | §7.4 参数表 | 表头"参数**实测**值"→"参数**建议**值"，并把"空间邻居数 3"拆成"论文 3 / 本仓库默认 4" | 原表把 GRIS 论文值写成了本仓库实测值；`939dbe6` 之后默认是 4 |
| 11 | §8.2 可见性量级段 | 删掉"折线/接触边缘/半影处系统性变暗"这一未实测的空间分布断言，换成实测的"受影响像素中位 43.2 vs 全集 31.4" | 同一页下面自己写着"受影响像素反而比平均更亮，不要拿它解释暗区"，前后矛盾 |

> 审计报告：`build/logs/restir_pt/AUDIT_MDS.md`（不入库）。


