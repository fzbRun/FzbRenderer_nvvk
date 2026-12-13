# ReSTIR_PT

> **2026-12-11 清理**：`PTDebugPixel` / debug buffer（约 300 MB）/ 49 列 dump、`writeDump()`、
> `logM1AStats*()` 已删除；`debugDump` / `targetSelfcheck` 开关保留但为 no-op。下文凡提到 dump 列号、
> `DEBUG_DUMP`、debug buffer 的内容均为历史记录。

> **2026-12-10 清理**：`build/logs/` 与 `_bin/` 下的旧参考图、dump、日志已全部删除（约 3.5 GB），
> 下面所有 SHA / 基线 / 参考图路径**均已失效**，重新测试前必须按 `资料/ReSTIR_PT_落地方案.md` 的 M0 重冻。

## UI（2026-12-11）

ImGui 窗口 `ReSTIR_PT` 按模块分组：

- **Estimator**：mode、SPP、Seed Base、Max Path Length；
- **Temporal Reuse**：开关、**M Cap**（1–512；默认 20，可用 `<mCap>` / `RESTIR_PT_MCAP` 覆盖）；
- **Spatial Reuse**：开关、Spatial Neighbors（0 = 关）、Spatial Radius（改半径需重启，偏移表在启动时烘焙）、
  connection visibility ray（关 = 有偏，仅诊断）；
- **Hybrid Shift / Visibility Reuse**：hybrid shift、dynamic suffix replay（仅 temporal）、
  visibility reuse A（**有偏**，`sceneDynamic=1` 时自动刷新）、sceneDynamic 提示；
- **Debug**：Save Frame、Verbose logging；49 列 dump / debug buffer 已移除，`debugDump` / `targetSelfcheck`
  开关保留但不再产生输出。

所有改动走 `resetFrame()`，不会拿旧的 `M` 值去比新的 `mCap`。

**状态（2026-12-09，M0 收口 + M1-B + M1-A）**：`initial` / `temporal` / `shade` 三个 compute pass 已 dispatch（spatial 仍为空，
M2）。`initial` RayQuery 主光线 → x1 → BSDF 采样一条 ω → x2，命中发光体写 `f = bsdf·cos·emissive`、`pHat=lum(f)`、
`p_source=p_bsdf(ω)`、`omega=ω`；`temporal` 是 **M1-A 方向恒等版**（复用世界方向 ω，换接收点不改变方向/立体角测度
⇒ **J≡1**，不需要 replay/PSS）：把当前 x1 经 `SceneInfo.prevViewProjMatrix` 投到上一帧像素（PT 基类**没有 velocity
缓冲**，这是 prevViewProj fallback；静态几何/静态相机精确，动态实例不支持 → TODO），取该像素上一帧 final reservoir
的 `omega/pSource/pHat/W/M`，沿 ω 在当前 x1 重打 ray、按 `c=min(M_prev, mCap=20)` 重算 `m_prev` / `P_prev` / `P_cur`，
`weightSum = w_c + w_prev`，出口 `M=min(M,mCap)`、`W=weightSum/pHat`；**proposal 密度 = 上一帧存的 `pSource`（立体角）**，
绝不能用当前 x1 的 BSDF pdf 当分母；候选无效时 `w_prev=0`（不注入能量）但 `M += M_prev` 仍执行（数据无关）。
`shade` 输出 `f·W`（mode1）/ `f/p_source`（mode0），并按基类规则做 1/(N+1) 渐进累积。**不再走** `PathTracingRenderer`
的 ray tracing 管线；set 0 = 基类 textures+outImage，set 1 = `{0 = TLAS, 1 = cur reservoir, 2 = prev reservoir, 3 = debug}`
× 2 个 parity set（按 `frameIndex & 1` 绑定）。

参考场景锁定 `restir_gi2_analytic`（单灯 + 闭式解），参考图口径见 `build/logs/restir_pt/VERIFY_M-1.md`。

## 参考图规范（硬规则，不得例外）

**参考一律用 `type=PathTracing` + `useNEE=false` + `maxDepth=3`。**

| 配置 | 实际传输阶数 |
|---|---|
| 纯 BSDF + maxDepth=2 | 只直射 |
| **纯 BSDF + maxDepth=3** | **直射 + 1 弹射** ← 本渲染器 depth3 对照的就是这个 |
| NEE + maxDepth=2 | 直射 + 1 弹射（与上一行等价，实测比值 1.0047） |
| **NEE + maxDepth=3** | 直射 + 2 弹射（**多一跳，禁止**） |

- 开 NEE 时 `maxDepth` 的物理含义整体 **+1**，所以"NEE + 3"永远比 PT 的 depth3 深一跳。
- 参考文件名必须带 `_bsdf-d<N>`，把阶数写进文件名；**不带后缀的参考图视为无效**。
- 跑参考前先执行 `tools/check_ref_config.ps1`，它不通过就不许跑。
- 每次跑参考，把 `rendererInfo.xml` 这三行贴进报告：`<renderer type>` / `<maxDepth>` / `<useNEE>`。
- **PT 自己的深度不由 xml 的 `maxDepth` 决定**：`ReSTIR_PT` 用 `RESTIR_PT_DEPTH3`（0/1）与 `maxPathLength`，
  xml 的 `maxDepth` 只影响 `PathTracingRenderer`。别把两者混为一谈。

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
11. **set 1 的 binding 0 必须是 TLAS，1/2 固定为 cur/prev，3 已删除**：`pathTracingCommon.slang:14` 把 `topLevelAS`
    硬编码在 set 1 binding 0。当前 set1 = `{0 = TLAS, 1 = reservoir_cur, 2 = reservoir_prev, 4 = neighbour
    offsets, 5 = velocity}`，两个 parity set 只把 binding 1/2 的物理 buffer 互换（`updatePassDescriptors()` 一次写好）。
    shader 里 `[[vk::binding(binding, set)]]` 的**第二个参数是 set 号**：写成 2/3 会让 prev/neighbour 静默绑定到
    不存在的 set（读到 0、m_prev 全 0），第一版就踩过。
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
18. **dump 是 18 列（M1-A）**：前 16 列语义/顺序不变（append-only），第 17 列（0-based 16）= `m_prev`（save 帧），
    第 18 列（0-based 17）= `accept`（0/1：上一帧方向经重投影后在当前 x1 重打命中发光体且 `f_cur>0`；未尝试/
    越界/背面/miss/非发光 = 0；`temporalReuse=0` 时全 0）。header 的 cols 写 18；`compare_energy.py` /
    `assert_dump.py` 由 verifier 同步认 16/17/18（legacy 警告）。
19. **M1-A 的静态 provenance**：temporalReuse != 0 时 sub-pixel jitter 仍固定为像素中心（initial 与 temporal 同一规则），
    run provenance 必须写死"static camera + static scene"。**恢复每帧 jitter / 支持动态实例**需要 velocity buffer
    或重连 + J_t（M2/M3），不在 M1-A；`Scene.cpp` 的 `prevViewProjMatrix` 对纯相机运动 + 静态几何是精确的，
    本 pass 仍按"x1 投到上一帧像素"实现。
20. **m_prev 自检的语义**：`P_prev = pHat_prev`（上一帧目标值）、`P_cur = p_hat_cur(ω_prev)`（当前 x1 重算）；
    恒等式 `m_prev == c/(1+c)` 只在 `P_prev == P_cur` 时成立。shader 逐像素逐帧统计 `|m_prev − c/(1+c)| > 1e-6` 的
    violation 并累计，**只统计重投影到自像素（self-pixel）的候选**（跨像素没有该前提）；save 帧由 C++ 读回打 log。
21. **`accept` 与 MA1 接受率的分母**：`accept=1` ⟺ MA1 的 H（`A` 中重打命中发光体且 `f_cur>0`）；MA1 的
    `A`（attempted）= 上一帧对应像素有可复用方向样本（`M_prev>0 && pHat_prev>0 && pSource_prev>0 && |omega_prev|≈1`）。
    **接受率 = H/A，不许用 receiver P 当分母**（否则被"上一帧没有可用方向"稀释）。`PTDebugPixel` 里
    `attempted/hit/reproj_inbounds/receiver` 既存 save 帧 0/1 标志（dump col 17 = `acceptSave`）又有 per-pixel
    逐帧累计计数（读回后求和），C++ 打两行机器可读日志：`m1a accept stats: attempted=.. hit=.. reproj_inbounds=..
    receiver=..`（save 帧）与 `m1a reprojection+acceptance run totals: ...`（全程累计）；`debugDump=0` 时
    `logM1AStatsOnly()` 只读回 debug 通道打同样的行（不写 dump 文件，保 X7）。
22. **重投影失败分类**（只影响是否复用，不影响无偏性）：非有限 clip / `w<=0` / 主光线重打失败 = degenerate；
    投到 `[0,w)×[0,h)` 外 = bounds；上一帧该像素 `matIdx<0` = no_prev_receiver。任一失败 ⇒ 该像素跳过 merge
    （保留 canonical，M=1），不计数为 attempted。动态物体/形变会让 prevViewProj 投影失效 —— 未支持，写 TODO。
23. **M1-A 还保留 M1-B 的数据无关 merge**：`mergeFrame` 只由几何/时序决定；`M += M_prev` 无条件执行；
    候选无效时 `m_prev` 取确定性 fallback `c/(1+c)`、`w_prev=0`（不注入能量）。改这里会重现 B3 的 +1/N 瞬态。
    M1-A diag 实测（`M1A_DIAG.md`）：这条 fallback 是 invalid 候选掉能量的主因（`FORCE_INVALID=1` 的 invalid-only
    4096 帧能量 = 1/21 = 0.048）；但"把 invalid 候选从 MIS 里剔除（`m_c=1`）"的修法已试并**回退**——它会让
    valid/invalid 混合路径过冲（off0 +11.3%、B3 4096/512 = 0.588），因为 invalid 帧写回单样本 W 而 `M += M_prev`
    仍把 c 记到 20。正确记账**待裁决**，不要再单侧改。
24. **两个 test-only 诊断 env（默认 0，startup log 带 "test-only diagnostic" 标注）**：
    `RESTIR_PT_REPROJ_OFFSET`（int px）= 把 temporal 复用源像素 x 方向平移 N 像素（静态相机/静态场景下
    prevViewProj 恒为自像素，只有平移才能制造跨像素复用），越界仍走 bounds 跳过与计数；
    `RESTIR_PT_FORCE_INVALID`（0/1）= 强制所有 temporal 候选无效（`w_prev=0`），单独测量 invalid 路径。
    `offset=0 ∧ forceInvalid=0` 必须逐字节等于 M1-A 行为。跨像素/判别实验数据见
    `build/logs/restir_pt/M1A_OFFSET_RUNS.md`、`build/logs/restir_pt/M1A_DIAG.md`。

## 回归项（M0 收口后固定；改 pass / 同步 / 屏障前必须重跑）

1. **确定性**：同配置（4096 帧 / saveFrame=4095 / debugDump=1 / `temporalReuse=0`）三次独立 run 的 dump + png
   SHA256 必须相同。M0 收口基线：dump `569c6626…5c1505`、png `36b221d8…02bfa14`。口径保持"三次 SHA 相同 =
   未观测到，≠ 已证明"。
2. **X6/X8 同步不回归**：`writeDump` 的 compute→transfer 屏障（reservoir / debug / eImgRendered）与
   `writeSnapshot` 前的 `vkDeviceWaitIdle` 必须保留；任一被删都可能让 SHA 在别的机器或驱动上漂。
3. **门1/2/3**（`build/logs/restir_pt/m0_gates.py`）：门1 闭式解 ±1%、门2 mode0/mode1 cols12-14 max rel < 1e-5、
   门3 两次独立 run SHA 相等 + UNFREED=0 + `debugDump=0` 无 dump。改 M0 估计器后必须重跑。
4. **M1-B 门B1/B2/B3**：B1 `m_prev == c/(1+c)`（violations=0，M1-A 起只统计 self-pixel 候选）；B2
   `temporalReuse=0` 的 png SHA 等于 M0 基线 `36b221d8…02bfa14` 且 dump 前 16 列逐像素相等；B3 4096 vs 512 帧
   线性能量比 ∈ [0.99, 1.01]。
5. **M1-A A1–A4**（`build/logs/restir_pt/m1a/`；详见 `M1A_RUNS.md`）：A1 t1/4096 对闭式解全局 `Σours/ΣE` ∈
   [0.99,1.01]、16×16 块中位只观察；A2 save 帧 `m1a accept stats` 的 H/A 与 `reproj_inbounds/receiver`
   （分母必须是 A 与 P，不是彼此）；A3 同配置两次独立 t1/4096 run 的 PNG SHA 与 dump SHA 相等（dump 18 列）；
   A4 `temporalReuse=0`/4096 的 PNG SHA 等于 M0 基线、dump 前 16 列与 M0 gate1 逐 token 相同、col16/col17 全 0。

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
