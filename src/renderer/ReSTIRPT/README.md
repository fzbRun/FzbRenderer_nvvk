# ReSTIR_PT

**状态（2026-12-09，M0 收口 + M1-B）**：`initial` / `temporal` / `shade` 三个 compute pass 已 dispatch（spatial 仍为空，
M2）。`initial` RayQuery 主光线 → x1 → BSDF 采样一条 ω → x2，命中发光体写 `f = bsdf·cos·emissive`、`pHat=lum(f)`、
`p_source=p_bsdf(ω)`、`omega=ω`；`temporal` 是**静态自像素严格版**（同像素、无重投影、J_t=1）Talbot merge：把上一帧
final reservoir 的 ω 在当前 x1 重打 ray、按 `c=min(M_prev, mCap=20)` 重算 `m_prev` / `P_prev` / `P_cur`，`weightSum =
w_c + w_prev`，出口 `M=min(M,mCap)`、`W=weightSum/pHat`；`shade` 输出 `f·W`（mode1）/ `f/p_source`（mode0），并按基类
规则做 1/(N+1) 渐进累积。**不再走** `PathTracingRenderer` 的 ray tracing 管线；set 0 = 基类 textures+outImage，
set 1 = `{0 = TLAS, 1 = cur reservoir, 2 = prev reservoir, 3 = debug}` × 2 个 parity set（按 `frameIndex & 1` 绑定）。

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
11. **set 1 的 binding 0 必须是 TLAS，且 1/2/3 固定为 cur/prev/debug**：`pathTracingCommon.slang:14` 把 `topLevelAS`
    硬编码在 set 1 binding 0。M1-B 的 set1 = `{0 = TLAS, 1 = reservoir_cur, 2 = reservoir_prev, 3 = debug}`，两个
    parity set 只把 binding 1/2 的物理 buffer 互换（`updatePassDescriptors()` 一次写好）。shader 里
    `[[vk::binding(binding, set)]]` 的**第二个参数是 set 号**：写成 2/3 会让 prev/debug 静默绑定到不存在的 set
    （读到 0、m_prev 全 0），第一版就踩过。
12. **dump 列 12-14 不是单帧 `f·W`**：是 save 帧的**累积线性图**（`eImgRendered` 用 `nvvk::imageToLinear`
    读回）。门1 比的是 4096 帧均值对闭式解；写成单帧 `f·W` 会让能量比差一个 ~1/P(hit) 的因子。
13. **门1 的闭式解依赖 `light[0]` 启动日志**：`compare_energy.parse_light` 从 log 用正则抓
    `light[0] ... pos/edge1/edge2/color/intensity`；`ReSTIR_PT::init` 按 SceneInfo 原样打印，改措辞会让
    gate1 直接 FAIL(missing light[0])。
14. **initial 的 `pHat = luminance(f)`，不是 f 本身**：`weightSum = pHat/p_source`、`W = weightSum/pHat =
    1/p_source`；`pHat` 与 `weightSum` 若用不同量，mode0 ≠ mode1（门2 必挂）。
15. **`RESTIR_PT_VERBOSE`（默认 0）控制每帧日志**：每帧的 render 入口 / push constant / initial+shade dispatched
    四条只在 `RESTIR_PT_VERBOSE=1` 时打印（4096 帧约 1.9 MB）；init 配置行、5 条 pass compiled、dump/snapshot/
    close、`dump skipped (debugDump=0)` 和首帧摘要行**无条件**（gate 脚本要解析它们）。
16. **set 1 descriptor 只在 `createPassResources()` 里写一次**（`updatePassDescriptors()`）：`asManager.asBuilder.tlas`
    在基类 `init()` 后已定型（`updateTopLevelAS_nvvk` 对无动态实例的场景直接 return），不需要每帧更新；将来若
    加动态 AS 重建，必须在重建后重写 set1（或 ring 化）。
17. **`spp` 在 M0 只是透传**：push constant 带 `spp`，但 initial/shade 没有 spp 循环（M0 固定 1 spp）。
18. **M1-B dump 是 17 列**：前 16 列语义/顺序不变（append-only），第 17 列（0-based 16）= `m_prev`（save 帧；
    `temporalReuse=0` 或该像素本帧未 merge 时为 0）。header 的 cols 写 17；`compare_energy.py` / `assert_dump.py`
    需要同步认 17 列（verifier 写域）。
19. **M1-B 静态控制：temporalReuse != 0 时 sub-pixel jitter 固定为像素中心**（initial 与 temporal 同一规则）。
    这是"静态自像素"前提 `P_prev == P_cur` 成立的必要条件。`temporalReuse=0` 保留 M0 的每帧随机 jitter ——
    门B2 要求 PNG SHA 与前 16 列逐像素等于 M0，靠的就是这条不共享。M1-A 恢复 jitter 时必须同时带重投影 + J_t。
20. **m_prev 自检的语义**：`P_prev = p_hat_cur(ω_prev)`（当前 x1 重算）、`P_cur = 上一帧存的 p_hat`；恒等式
    `m_prev == c/(1+c)` 只在 `P_prev == P_cur` 时成立。shader 逐像素逐帧统计 `|m_prev − c/(1+c)| > 1e-6` 的
    violation 并累计，save 帧由 C++ 读回打 log。静态控制下 violations=0、max|diff| 仅 float 舍入（~1.5e-7）、
    `premise mismatches` 应为 0。

## 回归项（M0 收口后固定；改 pass / 同步 / 屏障前必须重跑）

1. **确定性**：同配置（4096 帧 / saveFrame=4095 / debugDump=1 / `temporalReuse=0`）三次独立 run 的 dump + png
   SHA256 必须相同。M0 收口基线：dump `569c6626…5c1505`、png `36b221d8…02bfa14`。口径保持"三次 SHA 相同 =
   未观测到，≠ 已证明"。
2. **X6/X8 同步不回归**：`writeDump` 的 compute→transfer 屏障（reservoir / debug / eImgRendered）与
   `writeSnapshot` 前的 `vkDeviceWaitIdle` 必须保留；任一被删都可能让 SHA 在别的机器或驱动上漂。
3. **门1/2/3**（`build/logs/restir_pt/m0_gates.py`）：门1 闭式解 ±1%、门2 mode0/mode1 cols12-14 max rel < 1e-5、
   门3 两次独立 run SHA 相等 + UNFREED=0 + `debugDump=0` 无 dump。改 M0 估计器后必须重跑。
4. **M1-B 门B1/B2/B3**：B1 `m_prev == c/(1+c)`（violations=0）；B2 `temporalReuse=0` 的 png SHA 等于 M0 基线
   `36b221d8…02bfa14` 且 dump 前 16 列逐像素相等；B3 4096 vs 512 帧线性能量比 ∈ [0.99, 1.01]。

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
