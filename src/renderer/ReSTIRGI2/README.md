# ReSTIR_GI2

ReSTIR GI（Generalized Resampled Importance Sampling 的 GI 特化）：每像素每帧 1 个 canonical 样本，
时间复用（generalized Talbot + 置信度）+ 空间复用（defensive pairwise MIS），带 GI 专用移位 Jacobian。

- 类型名：`ReSTIR_GI2`（`rendererInfo/rendererInfo.xml` 的 `<renderer type>`）
- 继承：`PathTracingRenderer`（白拿 TLAS/SBT/`ptContext`）
- 代码：`ReSTIR_GI2.h/.cpp`、`ReSTIR_GI2Shaderio.h`（C++/Slang 共享结构体）、`shaders/ReSTIR_GI2_common.slang`（共用声明与函数，无入口）、`shaders/ReSTIR_GI2_initial.slang`（`initialMain`）、`shaders/ReSTIR_GI2_spatial.slang`（`spatialMain` + 它的 groupshared tile）、`shaders/ReSTIR_GI2_shade.slang`（`shadeMain`）、`shaders/createGBuffers.slang`（光栅速度 pass）

## 当前实现的边界（先读这段）

**本渲染器当前实现的是直接光**：`x1` 的 NEE（场景 XML 的 `<light>`）+ BSDF 命中"灯表外的发光体"。
**不含漫反射互反射**：`camera → x1 → x2(漫反射) → light` 这条路径被有意省略，在 `veach-ajar` 上占 **35.46%** 的能量
（该场景 151.78 → 97.96，比值 0.6454；证据：Phase C 默认配置的 f31 与 `RESTIR_GI2_DIRECT_ONLY=1` **逐字节相同**）。

`isPosOnNeeLightList` 用于**避免与 NEE 重复计数**：两者定义域互补——灯表内归 NEE（x2 落在灯表上 → radiance 0），
灯表外归 BSDF（x2 落在未声明的发光体上 → 取该材质 `emissive`）。

**加回 GI 的路径**：让 `x2` 恢复 NEE，并在 `x1` NEE 与 `x2` NEE 之间引入 MIS（同一束光被两条路径覆盖时按权重分摊）；
`isPosOnNeeLightList` 与 `TERM_STATS` 可直接复用。

## 怎么跑

```xml
<sceneXML path = "veach-ajar" />
<renderer type = "ReSTIR_GI2">
    <spp value="1"/> <maxFrames value="512"/> <mode value="1"/>
    <spatialNeighbors value="3"/> <spatialRadius value="20"/> <spatialVisibility value="1"/>
    <temporalJacobian value="1"/> <mCap value="20"/> <accumulate value="0"/>
</renderer>
```

构建：`cmake --build build --config Release --target FzbRenderer_nvvk`（增量；改 `.slang` 后删同名 `.spv`）。

**自动化/实验用的环境变量**（优先级：env > xml > 内置默认）
`RESTIR_GI2_SAVE_FRAME`（支持逗号列表，如 `1,2,3,7,31,32` → `restir_gi2_snapshot_f<N>.png`）、
`RESTIR_GI2_DEBUG_DUMP` + `RESTIR_GI2_DEBUG_DUMP_STRIDE`（dump 17 列文本，含 `W/p_source/M/pHat/.../lr lg lb` 线性色）、
`RESTIR_GI2_MCAP`、`RESTIR_GI2_TEMPORAL_JACOBIAN`、`RESTIR_GI2_SPATIAL_NEIGHBORS`、`RESTIR_GI2_SPATIAL_VISIBILITY`、
`RESTIR_GI2_SEED_BASE`、`RESTIR_GI2_CAMERA_PAN` + `RESTIR_GI2_CAMERA_PAN_FRAMES`（脚本化相机平移，测试用）、
`RESTIR_GI2_DIRECT_ONLY` + `RESTIR_GI2_LIGHT_MASK`（调试：跳过 GI 项 / 只让指定位的灯参与 NEE）、
`RESTIR_GI2_AREA_SAMPLER`（0 = 按 XML `<SphericalRectangleSample>`、1 = 强制均匀面积采样、2 = 强制球面矩形/立体角采样；
两种采样器是同一个估计量，均值必须一致，这是 pdf 记账的自检门）、
`RESTIR_GI2_RESIZE_AT_FRAME` + `RESTIR_GI2_RESIZE_SIZE`（脚本化 resize，测试用）、`RESTIR_GI2_GPU_TIMING`、
`RESTIR_GI2_TERM_STATS`（1 = shadeMain 逐像素写 `(direct, reservoir)` 统计量，CPU 每帧汇总成一行
`term stats`；纯测量开关，默认 0 = 不写、图与不开时逐字节相同）。

## Phase B：光源来源 = 场景 XML `<light>`

`evalNEE()`（`shaders/ReSTIR_GI2_common.slang`）不再读任何"自发光实例/面光源 buffer"，而是遍历
`SceneInfo.lights[0 .. min(numLights, LIGHT_COUNT))` —— 和 PathTracing 同一份灯表、同一个几何约定
（`Scene.cpp:325-334`：`pos` = 角点 v0、`edge1 = v1-v0`、`edge2 = v3-v0`、`direction = normalize(cross(edge1,edge2))`）。

- **辐射度约定**：`radiance = light.color * light.intensity`（= PathTracing 的 `Light{color,intensity}`）。
  **不要**再用材质 `emissive`：材质 emissive 只是发光几何体自身表面看起来的亮度，Phase C 才用它（x2 自发光判定）。
  两者在 `veach-ajar` 里恰好都是 100，这正是历史上 8×/10× 事故难以察觉的原因。
- **四种类型**（按 `light.type` 分派）：`Area`（面积/立体角采样）、`Direction`（δ，pdf = 1，只测遮挡）、
  `Point`（δ，`color*intensity*bsdf*cos/d²`）、`Spot`（同 Point + `coneAngle` 锥内判断）。
  `lightMask` 仍是"在允许的灯里均匀选一盏"，归一化 `1/(allowedCount * pdf_light)`。
- **`Area` 两种采样**（B3）：XML `<SphericalRectangleSample value="true">` → 立体角采样（pdf = `1/S`，单面 `cos_l > 0`）；
  否则均匀面积采样（pdf = `1/area`）。见 `sampleSphericalRectangle()`。
- **删除**：`AreaLight_ReSTIR_GI2` 结构体、`areaLightsBuffer`（创建/上传/描述符/动态刷新）、push constant 的
  `areaLightCount`（槽位 16 改成 `areaSampler`，push constant 仍 96 B）。光源直方图的桶下标改成 SceneInfo 灯下标。

## Phase C：x2 的 radiance 规则（不再对第二个击中点做 NEE）

`initialMain` 里 x2 的 outgoing radiance 不再调用 `evalNEE`（全文件唯一调用点变成 `ReSTIR_GI2_initial.slang:79`
的 x1 NEE）。四条互斥规则（`isPosOnNeeLightList()`，`ReSTIR_GI2_common.slang`）：

| 条件 | radiance | 理由 |
|---|---|---|
| x2 在 NEE 光列表的某盏 `Area` 光源上 | `0` | 该传输（灯 → x1 → 眼）已被 x1 的 NEE 估过，再算就是重复计数 |
| x2 不在光列表、但材质 emissive 亮度 > 0 | `material.emissive` | NEE 的采样域里没有这块发光体，BSDF 采样是唯一能看见它的估计量（定义域互补） |
| 光线打空 | `RayMiss(wi)` | 环境，解析 NEE 永远采不到 |
| 其余（普通漫反射面） | `0` | 在 x2 做第二次 NEE 需要与 BSDF 采样之间的 MIS；没有 MIS 就不估这一项 |

- `isPosOnNeeLightList()` 自己实现（不复用 `pathTracingCommon.slang` 的 `isPosInLight`：后者循环上界是
  `NEE_MAX_SAMPLE_NUM`(=1)，只判 `lights[0]`）。判定 = 平面距离 `|dot(x2-pos, direction)| < 1e-3` 且
  `edge1/edge2` 解出的 `(u,v) ∈ [0,1]±1e-4`；只判 `LightType::Area`；循环上界 `min(numLights, LIGHT_COUNT)`。
- `ReSTIR_GI2_temporal.slang`：上一帧样本 `radiance == 0` 时直接跳过 J_t 与可见性射线（权重本来就是 0，
  与 J_t 取什么值无关）。注意这会让这些像素的 J_t 停在 1、`J_t <= 0` 计数下降，**不是 Jacobian 坏了**。
- **后果（必读）**：`veach-ajar` 里唯一的发光体就是那盏已声明的 `<light>`、背景全黑，所以整个 reservoir 项
  = 0，图 = `emissive + NEE(x1)`，`meanLum` 比 Phase B 低约 35%（97.96 vs 151.78，比值 0.645）。
  这不是重复计数没消掉，而是规则 4 的直接后果；可复现证据：Phase C 默认配置与
  `RESTIR_GI2_DIRECT_ONLY=1` 的快照**逐字节相同**（`756A8013…`）。要看"非零 reservoir"，用
  `resources/restir_gi2_multilight`（9 块发光板，只有 1 条 `<light>`）：reservoir 占 7.67%（frame 31），
  `meanLum` 227.25（Phase B 218.60，+3.95%）。
- 与 `LIGHT_COUNT`/`NEE_MAX_SAMPLE_NUM`/`shiftJacobian`/空间复用 J 的用法、x1 NEE 与 BSDF 之间的 MIS
  全部无关（没有引入 MIS，靠"定义域互补"避免重复计数）。

## 冻结基线

`veach-ajar`、1280×720、`J_t=1`、`k=3`、`SPATIAL_VISIBILITY=1`、`ACCUMULATE=0`、`maxFrames=512`、
**不设任何 env**、`SAVE_FRAME=1,2,3,7,31,32`：

**Phase C 重取的 6 个 SHA（x2 radiance 规则改完之后）**：

```
f1  762E714D9D1855C21048C15F4B16708CC84BD8C4877979897B1B36503AAFA1C3
f2  578B8C373CAC466B1194B95353E61E6E12283A7C4CEAAC94CFDE364E28AA379F
f3  664768D191034400C45112B2543C9D25C0F8922A9F8D7B94D4CF4F1407934224
f7  B3429588E1A10DD25899E12023E36C41B824F1CA3B6AC9805FFF7E29EC85DBAF
f31 756A8013A317C8BB82DD2A161834F302AA12A1ED576AC08F945D1A361D806392
f32 65B514EE045BB641124B03991AA8C24EC7917699ADEB2D656E05E956EF8DE23E
```

`meanLum` = 97.9758 / 97.9846 / 97.9825 / 98.0219 / 97.9600 / 98.0183。
**Phase B 的 6 个 SHA（`f1 EF6E02B9…` 那组，meanLum 138.35 / 146.71 / …）自 Phase C 起作废**。
两次独立 run 的 6 帧逐字节相同（确定性）。

任何代码改动后必须重录这 6 个 SHA。参数面板/`M_cap`/多光源改动已确认不改变默认成像。

> **基线只能用 `DEBUG_DUMP=0` 的 run 生成**：开 dump 的 run 与不开的 run 会差 **1 个像素 × 1 LSB**
> （`meanLum` 相同、影响 3e-9；机理疑似 dump 分支改变了寄存器分配/浮点重排，未追）。生成/复核基线时请不要开 dump。

### 两个口径各自回答不同的问题（不要混用）

| 口径 | 配置 | 参照物 | 回答的问题 | 实测 |
|---|---|---|---|---|
| **正确性** | `mode=0` + `maxFrames=1` + `ACCUMULATE=1`，512 帧，`DIRECT_ONLY=1` | **PT `maxDepth=1`**（有真值） | 估计量对不对 | **mean 0.50%**、块中位数 1.0006、分位数 0.990/0.999/0.994、斜率 0.9938 ⇒ 全图一致、无结构性偏差 |
| **回归哨兵** | 默认配置 + `DIRECT_ONLY=1`，`SAVE_FRAME=511` | **上一阶段同配置的实测值**（无真值） | 发货配置的画风有没有漂 | 7.26%、块中位数 0.966（含「1 spp + 8 bit tonemap 凹映射」的系统性成分；3 seed σ=0.033% 证明是稳定偏移，不是噪声） |

要点：**「1 spp + 8bit tonemap 的均值」不能判估计量对错**；判估计量必须用收敛口径或线性 HDR（dump 的 `lr lg lb`）。

**PT 参考图的 provenance**：参考图（`maxDepth=1` / `useNEE=true` / 编译 `pathTracingNEEShaders.slang` / 512 帧 / `veach-ajar`，灯 `emissive 100` = 材质 `emissive 100`）已用**修复后的 build 重渲**，
数值与修复前**逐位一致**（`meanLum` 231.717 / 166.003）——这同时证明 **PT 是确定性的**，以及
`pathTracingNEEShaders.slang` 那 2 行是 **no-op**（默认 `useNEE=false` 时该 shader 根本不编译）。
复现时应信"重渲后"的那两张，两张相同是预期。

## 精度

**直接光正确性（仍然有效）**：`mode=0` + `maxFrames=1` + `ACCUMULATE=1`、512 帧、`DIRECT_ONLY=1`
vs PT `maxDepth=1`：**mean 0.50%**、块比值中位数 1.0006、分位数 0.990/0.999/0.994、斜率 0.9938。
（`x1` 的 NEE 在 Phase C 里没动，这个数继续适用。）

**~~完整 GI 口径~~（pre-Phase-C，不再适用）**：曾记录「相对 PT(`maxDepth=2`) 块中位数偏低 2.1%、
按平均亮度计偏低 5.47% ± 0.04%」。Phase C 之后估计器**不再包含漫反射互反射**，
与 `maxDepth=2` 的 PT 已不是同一族估计量，**这两个数字作废，不要引用**。

## 已知限制

1. **`M_cap` 保持 20**：矩阵实验（`{20,40,80} × J_t{0,1}`，配对 seed）显示提高 cap 不降噪（改善 ≤2%，CI 全盖 0）、lag 不可测、离 PT 更远 ⇒ 不建议提。结论**限定在当时的 build**。
2. **绝对标定未完成**：仓库里有 `resources/restir_gi2_analytic/`（1 灯 2 quad 最小场景），但**只用于相对对照**（PT vs ours 1.5%）；它**不是**解析标定 fixture（plane 默认尺寸/朝向与 `lookAt` 映射未确认，实测与闭式解差 16×）。要做绝对标定需给 dump 加 `hitPos/hitNormal` 两列。
3. **「绝对水平 vs PT ≤ X%」这个门已退休**：该量由 GI 的 Lambertian 近似与单次弹射近似主导（我们 = 直接光 + 1 跳，PT depth=2 才是同口径），且受 1 spp 方差地板限制；改用带误差棒的偏差估计。
4. **`J` 背面拒绝的实跑覆盖**：算术层由启动期 CPU 自检覆盖（重合 `J=1`、`d_r=2d_q → J=0.25`、不对称构型 `J=0.7071`）。
   静态相机下 `shiftJacobian` 走"同一世界点 → 1"的早退，所以 Phase B 的所有日志里 `back side` 恒为 0。
   Phase C 之后第一次出现非零：`restir_gi2_multilight` + `RESTIR_GI2_CAMERA_PAN=104` + `SAVE_FRAME=7`
   → `J_t <= 0: 21 [empty 0, back side 21, …]`（21/230400 = 0.009%，因为未声明的发光板是真实几何、
   从背面看得到）。数量仍很小，双面材质 / 折射路径的场景还没覆盖。
5. **多光源路径只做过自洽**：Phase B 之后 NEE 的灯表 = 场景 XML `<light>`，所以 `resources/restir_gi2_multilight`
   只有 1 盏灯；Phase C 起另外 8 块发光板的作用是"不在光列表里的发光体"，由 BSDF 采样（规则 2）看见，
   于是它成为**唯一能测出非零 reservoir 项**的场景（7.67% @ frame 31）。多灯覆盖仍用
   `veach-ajar-dynamic`（direction + area，2 灯）与 `veach-bidir`（2 面光）：直方图 max/min = 1.000，
   `<lightMask>` 生效（只允许 1 盏时直方图为 `[0 N]`）。仍未做多灯 PT 绝对对照
   （`NEE_MAX_SAMPLE_NUM=1` 使 PT 只采 `lights[0]`，灯集无法对齐）。

## 参考

- 理论：`src/renderer/ReSTIRPT/资料/ReSTIR_PT_资料整理.md`
- 工程（本仓库 API / 数据布局 / pass 图 / 已知缺陷）：`src/renderer/ReSTIRPT/资料/ReSTIR_工程落地指南.md`
- 实施手册（含重标定判据，附录 A）：`src/renderer/ReSTIRPT/资料/ReSTIR_GI_多Agent实施手册.md`

## 对比 PT 参考时的护栏（今天翻车两次的教训）

按 `instanceRef` 逐个匹配，断言 `<light>.emissive × <light>.intensity == <material>.emissive`，
并打印「功率 / 材质 emissive / 比值」。**注意**：该断言只保证"灯与材质一致"，
**不保证场景没有被整体缩放**——PT 参考图必须记录 provenance（useNEE、实际编译的 shader、灯/材质数值、帧数）。

**Phase B 之后这条护栏的含义变了**：NEE 的辐射度**只**取 `light.color * light.intensity`，材质 emissive 不再进入
估计量。所以上面那个等式不再是"必须成立"，而只是"场景作者把两者调成同一数值"的**历史约定**：对不上时
ReSTIR_GI2 与 PT 会**一致地**用灯的值（两者都对），但相机看到的发光面亮度由材质 emissive 决定，两者允许不同。
逐灯日志（`ReSTIR_GI2: light[i] type = ... color = ... intensity = ... SphericalRectangleSample = ...`）
就是给这条核对用的。
