# AGENTS.md

FzbRenderer 1.0 —— 基于 nvpro_core2 的 Vulkan 渲染器集合（光栅化 / 路径追踪 / Real-time Path Guiding / 降噪）。
**一个可执行文件，通过 `rendererInfo/rendererInfo.xml` 在十余个渲染器之间切换。**
本文件是给 AI 代理的项目地图与工作约定。动手前先读这里，不要靠猜。

> **ReSTIR 相关任务**先读 `src/renderer/ReSTIRPT/资料/会话执行前的必读清单.md`（约 6k token）。
> 查公式/理论位置用同目录 `资料查询.md`（索引），**不要整读** `ReSTIR_PT_资料整理.md`；落地方案见
> `ReSTIR_PT_落地方案.md`。读文档与开子 agent 的规矩见必读清单 §7。

> **性能 / Shader / Kernel 优化必读**：先读根目录 `NsightGraphics-GPU-Trace-必读.md`。
> 本机可用 `ngfx.exe --activity "GPU Trace Profiler"` 直接抓 Vulkan GPU Trace，不需要 MCP。
> 必须使用正常窗口，**不要设 `FZB_HEADLESS=1`**；加 `--auto-export`，`FZB_SAVE_FRAME=40`
> （已验证），成功后输出 `.ngfx-gputrace` 与 `BASE/GPUTRACE_REGIMES.xls` 等 per-pass 指标。

## 目录地图

| 路径 | 作用 |
|---|---|
| `src/main.cpp` | 入口 |
| `src/common/Application/` | 应用框架：解析 `rendererInfo.xml`、开窗、主循环、ImGui |
| `src/common/Scene/` `Mesh/` `Material/` `Image/` `Buffer/` | 场景图与 GPU 资源 |
| `src/common/RayTracingManager/` `RasterizationManager/` `Semaphore/` | 加速结构、光栅化、同步 |
| `src/common/CUDA/` | CUDA 互操作（光注入、去噪等） |
| `src/common/Shader/` | Slang 编译、shader 结构体共享头 |
| `src/feature/` | 可复用特性：`ShadowMap` `TAA` `SVGF` `FLIP` `PathTracing` `LightInject` `SceneDivision` |
| `src/renderer/<Name>/` | 每个渲染器一个目录，含 `.cpp/.h`、`shaders/`、可选 `README.md` |
| `rendererInfo/rendererInfo.xml` | **唯一入口配置**：选渲染器、分辨率、场景、各渲染器参数 |
| `resources/<scene>/sceneInfo.xml` | 场景描述：相机、材质、灯光、mesh、实例 |
| `third_party/` | vendored：`nvpro_core2`、Slang。**只读** |
| `.dsh/skills/` | AI 工作流流程：`code-review` `code-change` `renderer-debug`，用法见 `docs/ai-workflow.md` |

## 构建

生成器 **Visual Studio 17 2022**，C++17 + CUDA，构建目录 `build/`，产物 `_bin/{Debug,Release}/FzbRenderer_nvvk.exe`。

```powershell
cmake --build build --config Release --target FzbRenderer_nvvk   # 日常：增量构建
cmake --build build --config Debug                                # 需要调试/断点
cmake -S . -B build                                               # 重新配置（参数见 .vscode/settings.json）
```

依赖在**仓库外**，不要假设 `third_party/` 里都有：

- Vulkan SDK / assimp / pugixml / meshoptimizer：`C:/Users/fangzanbo/Desktop/render/third_party/...`
- TensorRT 10.16.1.11：`C:/Users/fangzanbo/Desktop/AI/TensorRT/...`
- Slang：仓库内 `third_party/Slang-windows-x86_64-2025.13.1`
- 权威参数清单：`.vscode/settings.json` 的 `cmake.configureArgs`

注意：

- **不要用 Rebuild Solution**（全量重编 + CUDA，非常慢）。工程已设 `DisableFastUpToDateCheck`，Build 就是增量。
- `src/CMakeLists.txt` 是历史遗留，根 `CMakeLists.txt` 直接 `GLOB_RECURSE src/*.*` 收集源码，改它没有效果。
- 新增文件不用改 CMake，重新配置即可。

## 运行与验证

exe 通过编译期宏 `TARGET_EXE_TO_SOURCE_DIRECTORY` 回到**源码目录**读取 `rendererInfo/` 和 `resources/`（见 `src/common/Application/Application.cpp:29,46`）。

推论：

- 改 `rendererInfo.xml`、换场景、**改 shader 都不需要重新编译**，直接跑 exe。
- 但 exe 必须保持在 `_bin/Release`（或保持到源码目录的相对位置），否则找不到 xml。

最小验证回路：

1. 改 `rendererInfo.xml` 的 `<renderer type="...">` 与 `<sceneXML path="...">`
2. 运行 exe，**把 stderr 重定向到文件**（`2> build\logs\stderr.txt`），先看里面的 `[SlangCompile]` 与 `Error compiling`。
   `_bin/Release/log_FzbRenderer_nvvk.txt` 是**跑过一次才存在**的程序日志，且 `Stop-Process -Force` 时尾部可能没落盘——不要把它当唯一依据。
3. 渲染器内置的 `saveFrame` / 截图，对比 `_bin/Release/*.png`

- Validation layer 由 `nvvk::ValidationSettings` 配置（`Application.cpp`）。
- **Aftermath 默认关闭**（`USE_NSIGHT_AFTERMATH` 被注释）；需要 GPU 崩溃定位时打开，DLL 已在 `_bin`。
- 新产生的日志/截图放 `build/logs/` 或 `_bin/Release/`，**不要污染仓库根**。

## 新增一个渲染器：四处都要改

1. `src/renderer/<Name>/` 下实现类，继承 `FzbRenderer::Renderer`
2. `src/renderer/Renderer.cpp`：`#include` → `enum FzbRendererType` → `RendererTypeMap` → `createRenderer` 的 `switch`
3. `rendererInfo.xml` 里加 `<renderer type="<Name>">` 分支解析参数
4. CMake 不用改

`RendererTypeMap` 的字符串就是 xml 里 `type` 的合法取值（`Forward` `Deferred` `PathTracing` `PathTracing_soft` `VXPG` `LPV` `VRPG` `VRPG2` `PathTracing_KPCNNDenoising` `ReSTIR_GI` `ReSTIR_GI2` `StochasticLightcuts` `NeuralTextureCompression` `Mesh` `ZhiHuCode`）。

## Shader 管线（最容易踩的坑）

- **运行时编译**：`src/common/Shader/Shader.cpp` 有**两个**重载，行为不同：
  - `compileSlangShader(path, std::span<const uint32_t>)`（`Shader.cpp:8-32`）——直接编译源码，**不读不写 `.spv`**。**现行渲染器（含 ReSTIRGI2）都走这个**。
  - `compileSlangShader(path&, std::vector<uint32_t>&)`（`Shader.cpp:33-70`）——有 `.spv` 缓存，按 mtime 失效。目前**没有调用点**。
  → **改完 shader 没效果：先看 stderr 里的 `[SlangCompile] <路径>` 与 `Error compiling`**；只有当某渲染器显式用了带缓存的重载时才需要删 `.spv`。
- 编译失败只 `LOGE` 打日志、不中断；程序会继续跑（用的是**空 module**，表现是黑图/花屏，不是崩溃）。`[SlangCompile]` 与 `Error compiling` 走 **stderr**，**不在** `log_*.txt` 里——排查时请把 stderr 重定向到文件。
- C++ 与 Slang 共享结构体：`src/common/Shader/shaderio.h`、`shaderStructType.h` 以及各渲染器的 `*Shaderio.h`（如 `src/renderer/ReSTIRGI2/ReSTIR_GI2Shaderio.h`）。
  **加字段必须两边同时改**。对齐是**标量布局**：`src/common/Application/Application.cpp:231-234` 强制了 `GLSLForceScalarLayout = 1`，所以 `float3` = **12 B / 4 B 对齐**，**不是** std430 的 16 B。
  → **不要按 std430 手动补 padding**（补出来的字节 Slang 侧不存在，偏移会分叉）；新结构体用 `static_assert(offsetof(...))` 逐字段钉住，范本见 `ReSTIR_GI2Shaderio.h` 的 30 余行断言。
- `src/common/Shader/nvvk/spv/*.slang.h` 是构建产物（`sky_simple`、`tonemapper`），**不要手改**。

## 编码坑（重要）

`src` 下约 **73 / 316** 个源文件是 **GBK** 编码（如 `src/main.cpp`、`src/renderer/Renderer.cpp`、`src/common/Scene/Scene.h`、`src/common/CUDA/*`、`src/feature/*` 多数文件）。

- 只读工具对这些文件会报 `invalid UTF-8`；改用 grep 定位行号，或按字节读取。
- **绝不要整文件重写这些文件**——中文注释会被写成乱码。只做最小范围的替换，或先确认编码再操作。
- 新增文件用 UTF-8。

## 版本控制现状

- 当前分支 `RT_02`（上游 `origin/RT_02`）。`src/renderer/VRPG2/` 与 `src/renderer/LPV/` **已作为基线提交进 git**，有 diff 可查。
- 调试期间**不需要频繁提交**：基线已有，改坏了 `git checkout -- <file>` 或 `git diff` 就能回退。收尾时再压成一次干净提交。
- `.gitignore` 已覆盖 `build/`、`_bin/`、`_tools/` 的调试产物。
- 已跟踪的 `*.bak`、`__pycache__/*.pyc`、`*.spv` 需要 `git rm --cached` 才会撤出索引 —— 留到收尾统一处理，不要顺手删。

## 工作协议（给 AI 代理）

1. **先定范围再动手**：先读 `Renderer.cpp` 注册表 + 目标渲染器目录 + 它的 `README.md`，列出本次要看的文件清单，再逐个处理。不要"通读全仓库"。
2. **每个改动单元都要可验证**：能在 `_bin/Release` 跑起来、能看日志/截图，再进入下一个改动。
3. **最小改动**：不顺手重构、不改命名、不改 public 接口、不调格式。
4. **不要新建 `.bak` / `.zip` 快照**。回退用 git；如果没基线，先提醒用户提交。
5. **输出审查结论的格式**：`文件:行` + 触发条件 + 为什么现有代码会失败 + 建议改法 + 置信度。先说结论，不要复述代码。
6. 不确定的结论标成"待确认"，不要当事实上报。

## 工作流（三个 skill）

遇到对应用户请求时**先加载 skill，再动手**：

- `code-review` —— 只读审查。用户说"检查/审查/有没有 bug"时走这个，**不要直接通读全仓库**。产出：带证据的问题清单。
- `code-change` —— 实现/修复。先定契约（改什么、怎么算改完、不碰什么），再最小改动 + 构建 + 验证。
- `renderer-debug` —— 症状驱动定位。先排除假因（shader 没重编、编译静默失败、xml 未生效、改错渲染器），再二分。

三者如何串联、一次会话该给哪些信息，见 `docs/ai-workflow.md`。

## 禁区

- 不改 `third_party/`（vendored 依赖）
- 不改 `_downloaded_resources/`、`build/` 里的历史日志
- 不做与当前任务无关的格式化 / 重命名 / 批量替换
- 不提交 `_bin/*.png`、`build/*.log`、`*.bak`、`*.zip`
