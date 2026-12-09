# ReSTIR_PT

**状态（2026-12-09，M0 第 ① 步）**：渲染器已注册（`src/renderer/Renderer.cpp` 4 行 + `rendererInfo/rendererInfo.xml`
1 个 `<ReSTIR_PT>` 块）。当前**通过 `PathTracingRenderer` 基类出图**，`maxDepth`/`useNEE` 来自 xml；
`shaders/` 下 5 个 pass（`createGBuffers` / `initial` / `temporal` / `spatial` / `shade`）只编译 + 建 pipeline，
**尚未 dispatch**；temporal / spatial 复用未实现（M1 / M2）。

参考场景锁定 `restir_gi2_analytic`（单灯 + 闭式解），参考图口径见 `build/logs/restir_pt/VERIFY_M-1.md`。

## Gotchas

1. **`maxDepth` / `useNEE` 是 `<renderer>` 的直接子节点，不在 `<ReSTIR_PT>` 块里。**
   `PathTracingRenderer` 的构造函数读的是 `rendererNode.child("maxDepth")` / `child("useNEE")`
   （`src/renderer/PathTracingRenderer/hard/PathTracingRenderer.cpp:19-26`），写进 `<ReSTIR_PT>` 块里**基类读不到**。
   ⇒ 换渲染器必须同步改这三行（`type` / `maxDepth` / `useNEE`），否则切回别的渲染器会**静默**拿到 `maxDepth=2`。
   这就是"切回去出参考图、结果悄悄是 depth2"的根因。
2. **这三个值是全局的**（没有按渲染器隔离）：`<renderer>` 只有一份直接子节点，所有 PathTracing 系渲染器共用。
   某个渲染器要单独配置，只能用**它自己的 `<Xxx>` 块 + 自己解析**，不能指望 xml 的 `maxDepth` / `useNEE`。
   当前默认值：`type=ReSTIR_PT`、`maxDepth=2`、`useNEE=true`（原值 `ReSTIR_GI2` / `4` / `false`，
   恢复指令见 `build/logs/restir_pt/STATUS_M0.md` §C）。
3. **参考图一律显式设定**：`type=PathTracing` + `maxDepth=2` + `useNEE=true` + `PT_SAVE_FRAME` + `PT_SAVE_LINEAR`，
   不依赖默认值（默认值会随最后一次改动漂）；provenance 里写全这五个量。
4. **`.spv` 缓存无效**：走 `compileSlangShader(path, {})`，每次从源码编译。"改了没效果"先看 stderr 的
   `[SlangCompile]` 与 `Error compiling`（编译失败只 `LOGE`，程序继续跑，表现是黑图）。
5. **快照钩子**：`Application::frameIndex == saveFrame + 1`，写 `_bin/Release/restir_pt_snapshot.png`；
   `<maxFrames>` 接到基类累加器：1 = 每帧替换（单帧 1 spp），N>1 = N 帧均值。
6. **`DEBUG_DUMP=1` 会差 1 px × 1 LSB**：逐字节基线（两次 run 相同 / 6 帧 SHA）只能用 `DEBUG_DUMP=0`。
7. **`ReSTIR_Test_Scene` 禁用**：它的 `<light>` 的 `instanceRef` 指向被注释掉的实例，灯功率断言 = `inf`。
8. **跳数语义（纯 BSDF，M0 起）**：`maxDepth=2` = **只直射**（相机段 + 1 次散射，散射射线命中发光体才算直射，
   命中普通面记 0）；`maxDepth=3` = 直射 + 1 次弹射。**加 NEE 之后**，`maxDepth=2` 才等价于“直射 + 1 次弹射”。
   别拿 GI2 的 `maxDepth` 语义直接搬过来。
9. **M0 的 `shade` 只输出 `f(z)·W`**：不要再加一个 `directLight` 项（那是 GI2 的 x1 NEE，这里会双算）。
10. **默认构造的 `nvvk::DescriptorPack` 不能直接 `getSet(0)`**：`DescriptorPack::getSet()` 直接
    `return m_sets[setIndex]`，默认构造时 `m_sets` 是空 vector ⇒ 越界解引用（Release 实测
    `0xc0000005`，崩在 `createPassResources()`，日志停在 `compilePasses enter`）。
    "还没初始化"要判 `getLayout() == VK_NULL_HANDLE`，不能判 `getSet(0) == VK_NULL_HANDLE`。

## M0 gate（纯 BSDF、只直射、`maxDepth=2`；不含复用）

1. `initial` / `shade` 真正 dispatch：主光线 → x1 → **BSDF 采样一条方向** → 命中发光体才有贡献，
   非发光体记 0；**不调 NEE、不做光源采样、不做 MIS**。`shade` 只输出 `f(z)·W`。
2. **mode0 vs mode1 逐像素相等**（`f/p_source` vs `f·W`，1 canonical、同种子、同帧；相对差 < 1e-5）。
3. **shade 线性能量 == Σ f(z)·W**（相对差 < 1e-5）——确认 dump 的 `f(z)`/`W` 就是进图的那两个量。
4. **对闭式解比**（不比对 PT 参考图）：`restir_gi2_analytic`、`matIdx==1` 掩膜、线性域、4096 帧；
   全局 Σours/ΣE ∈ ±1%，16×16 块中位 ∈ ±2%。**不做逐像素比**（最暗块命中率 1.85%，4096 帧 ≈76 次命中，
   逐像素噪声 ~11%，比出来全是噪声）。
5. **方差实测**：dump 带“该像素 BSDF 命中发光体次数”列，报直方图；最暗块 <100 次就把帧数提到 16384 再判。
6. 关复用两次独立 run 的 6 帧 SHA 一致（`temporalReuse=0 ∧ spatialNeighbors=0 ∧ DEBUG_DUMP=0`）。
7. 冻结 PT 自己 6 帧 SHA，写进 §4 基线表并注明"只能 `DEBUG_DUMP=0` 生成/复核"。
