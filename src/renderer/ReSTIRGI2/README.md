# ReSTIR_GI2

ReSTIR GI（Generalized Resampled Importance Sampling 的 GI 特化）：每像素每帧 1 个 canonical 样本，
时间复用（generalized Talbot + 置信度）+ 空间复用（defensive pairwise MIS），带 GI 专用移位 Jacobian。

- 类型名：`ReSTIR_GI2`（`rendererInfo/rendererInfo.xml` 的 `<renderer type>`）
- 继承：`PathTracingRenderer`（白拿 TLAS/SBT/`ptContext`）
- 代码：`ReSTIR_GI2.h/.cpp`、`ReSTIR_GI2Shaderio.h`（C++/Slang 共享结构体）、`shaders/ReSTIR_GI2_common.slang`（共用声明与函数，无入口）、`shaders/ReSTIR_GI2_initial.slang`（`initialMain`）、`shaders/ReSTIR_GI2_spatial.slang`（`spatialMain` + 它的 groupshared tile）、`shaders/ReSTIR_GI2_shade.slang`（`shadeMain`）、`shaders/createGBuffers.slang`（光栅速度 pass）

## 当前实现的边界（先读这段）

**本渲染器只用 BSDF 采样估计直接光**：`camera → x1 ─BSDF→ x2`，x2 命中发光体取其材质 `emissive`，
打空取环境（`RayMiss`），普通面为 0。**默认不做 NEE**（`neeAtX1 = 0`，`directLight` 恒为 0）；
NEE 是可选加速路径（`neeAtX1 = 1`，见下面的四象限表）。**不含漫反射互反射**。
`p̂ = luminance(radiance · bsdf · cos)`（Phase C：四处消费者统一走 `giTargetFunction`，见后文）。
canonical 方向由共享的 `BSDF_SAMPLE` 采样、`getPdf` 给出立体角密度（Phase B）。
**直接光降噪完全依赖 reservoir 的时间/空间复用**。

- **`neeAtX1 = 0`（默认）时 `SceneInfo.lights` 与 `isPosOnNeeLightList` 不参与任何成像计算**：规则 1 的
  `pushConst.neeAtX1 != 0` 短路让 `isPosOnNeeLightList` 根本不被调用；`evalNEE` 在 x1 仍被调用但返回值被丢弃、
  随机流回滚（保持与 `neeAtX1 = 1` 逐位相同的随机流，是刻意设计，不是灯表参与成像）。
  灯表的声明只影响 `neeAtX1 = 1` 的可选路径。
- **默认配置实测**（`veach-ajar`、512 帧、帧 400..511、`RESTIR_GI2_TERM_STATS=1`）：`direct = 2.927626`
  （纯 emissive）、`reservoir = 1.066857`、**reservoir 份额 26.71%** —— **不是 0**。旧文档里
  "`veach-ajar` 上 reservoir 恒为 0" 只在 `neeAtX1 = 1` + 规则 1 时成立（那是 pre-Phase-A 的默认）。
- **直接光由谁提供**：**BSDF 采样**（默认），x1 的 NEE **只在手动开启 `neeAtX1 = 1` 时**提供。
- **默认配置的已知特征（中性事实，不是缺陷）**：默认是**纯 BSDF 采样的直接光**，1 spp 预览会明显**更暗更噪**
  （`veach-ajar` f31 `meanLum` **≈48 vs NEE 路径 ≈105**），**收敛值不受影响**（4096 帧 @vs PT `maxDepth=1`
  = **0.9921**）。**需要平滑预览**时可用 `RESTIR_GI2_NEE_X1=1`（NEE 路径 512 帧即收敛，见帧数规则）。
- **头号内部正确性证据**：两个**独立估计量**在 4096 帧下收敛到 **0.3% 以内** ——
  NEE 路径 **0.9951** vs BSDF 路径 **0.9921**（都以 PT `maxDepth=1` 为参照）。两条路径的实现与采样方式完全不同，
  却不依赖任何"外部渲染器约定"地对上，这是本项目最硬的一条自证。

### 四象限：`neeAtX1` × `zeroDeclaredEmitterHit`

| `neeAtX1` | `zeroDeclaredEmitterHit` | 直接光来自 | x2 命中已声明面光 | 说明 |
|---|---|---|---|---|
| **0（默认）** | 任意 | BSDF 采样 | 取材质 `emissive` | 规则 1 被 `neeAtX1 != 0` 短路 ⇒ `zeroDeclaredEmitterHit` **无意义**；发货配置 |
| 1 | 1 | x1 NEE | `0`（避免与 NEE 重复计数） | pre-Phase-A 行为，四条规则全开 |
| 1 | 0 | x1 NEE | 取材质 `emissive` | 故意双算（诊断用）：同一积分被 NEE 与 BSDF 各估一次，直接光项约等于两份相加（**本 build 未实测**），图会明显偏亮 |

> **历史对照（保留决策链）**：`neeAtX1 = 1` 是 Phase C / M6a 的默认；M6a 曾把 x2 普通面改成 `evalNEE(x2)`
> （一次弹射的间接光），Phase A 已回退；更早 Phase C 的 "151.78 → 97.96，35.46%" 只作历史对照
> （那是 `neeAtX1 = 1` + 规则 4 = 0 的形态）。

**进一步加 MIS（Phase 2，未做）的前置条件**：若要让 BSDF 采样与 NEE 同时覆盖同一束光并在两者之间分摊权重，
必须先处理 spatial 复用的 **k 依赖**（见「已知限制」第 6 条：k=1 +5.2%、k=3 +13.6%）。
在 k 偏差还在时做 MIS，验证只会得到假的"MIS 写错了"信号。

## 怎么跑

```xml
<sceneXML path = "veach-ajar" />
<renderer type = "ReSTIR_GI2">
    <neeAtX1 value="0"/>          <!-- 默认：纯 BSDF 采样的直接光；1 = 回到 x1 NEE（pre-Phase-A） -->
    <zeroDeclaredEmitterHit value="1"/>  <!-- 只在 neeAtX1=1 时有效 -->
    <spp value="1"/> <maxFrames value="512"/> <mode value="1"/>
    <spatialNeighbors value="0"/> <spatialRadius value="20"/> <spatialVisibility value="1"/>
    <temporalJacobian value="1"/> <mCap value="20"/> <accumulate value="0"/>
</renderer>
```

构建：`cmake --build build --config Release --target FzbRenderer_nvvk`（增量；改 `.slang` 后删同名 `.spv`）。

**默认 `spatialNeighbors = 0`（临时，挂 Talbot MIS，与 NEE 无关）**：
`k > 0` 的 spatial 复用带着**已知偏差**（4096 帧收敛：`k0/PT = 0.9921`、`k3/PT = 1.1073` ⇒ **`k3/k0 = +11.6%`**；
线性域 B4–B9 近似常数 **~1.5×**）。机制已定稿：**defensive pairwise MIS（Eq 38）的 `m_j` 尺度不变，
压不住 `p_source` 极小、`W_j` 极大的尾部候选**（top 1% 候选占 `Σw` 的 81%，其 `m_j` 与普通候选无差别 0.190 vs 0.188）。
代价只是噪声：跨 seed `sqrt(var)` 约 **16.75 vs 9.80**。
**要用 k > 0 时必须同时报告这条已知偏差。** 默认值会在 **"校正 Eq 38 的实现/前提"**（不是"换 Talbot MIS"：
空间复用按 GRIS §8.3 就是 Eq 38，Talbot/Eq 36 只用于时间复用）落地后重新评估，验收：
`k = 0/1/2/3` @4096 收敛值两两一致（块中位数 1.00 ± 2%）。

**运行中动态打开 `debugDump` / `saveFrame` 需要重启**：未开启时 debug buffer 只分配 **1 个元素占位**（160 B，
原为 140.62 MiB 满尺寸），占位状态下 `writeDebugDump` 只打一条警告并跳过，避免重建缓冲时描述符指向旧 buffer。

**自动化/实验用的环境变量**（优先级：env > xml > 内置默认）
`RESTIR_GI2_SAVE_FRAME`（支持逗号列表，如 `1,2,3,7,31,32` → `restir_gi2_snapshot_f<N>.png`）、
`RESTIR_GI2_DEBUG_DUMP` + `RESTIR_GI2_DEBUG_DUMP_STRIDE`（dump **40 列**文本：原来的 17 列
`x y W p_source M pHat m_prev m_c pHatCurPrev J_t lr lg lb m_c_spatial C sumM_j weightSum` 顺序与含义不变；
第 18–20 列是 `matIdx`（x1 材质索引，-1 = 无表面）、`cosX1`（canonical 方向在 x1 的余弦，0 = 无候选）、
`depthX1`（x1 的相机距离，m）；第 21–38 列是 3 个候选槽 × `(W_j, J_j, p̂_cur, p̂_←, m_j, visibility)`
（空槽 `J = 0`，`visibility = 1` 表示通过有效性链）；第 39–40 列是 `w_c = m_c·weightSum_t` 与 `Σw_j`
（`weightSum = w_c + Σw_j`，实测 1.4e-7）；`lr lg lb` 是线性色）、
`RESTIR_GI2_DUMP_ACCUM`（1 = dump 的 `lr/lg/lb` 改为**累积（收敛）线性色**，默认 0）、
`RESTIR_GI2_DUMP_AT_SAVE`（1 = 只在 `<saveFrame>` 上写 dump 文件，默认 0；长收敛 run 用它避免每帧的
debug 读回开销——`DEBUG_DUMP=1` 每帧写 debug buffer，实测 4096 帧会从 ~67 fps 掉到 ~2.4 fps）、
`RESTIR_GI2_MCAP`、`RESTIR_GI2_TEMPORAL_JACOBIAN`、`RESTIR_GI2_SPATIAL_NEIGHBORS`、`RESTIR_GI2_SPATIAL_VISIBILITY`、
`RESTIR_GI2_SEED_BASE`、`RESTIR_GI2_CAMERA_PAN` + `RESTIR_GI2_CAMERA_PAN_FRAMES`（脚本化相机平移，测试用）、
`RESTIR_GI2_DIRECT_ONLY` + `RESTIR_GI2_LIGHT_MASK`（调试：跳过 GI 项 / 只让指定位的灯参与 NEE）、
`RESTIR_GI2_AREA_SAMPLER`（0 = 按 XML `<SphericalRectangleSample>`、1 = 强制均匀面积采样、2 = 强制球面矩形/立体角采样；
两种采样器是同一个估计量，均值必须一致，这是 pdf 记账的自检门）、
`RESTIR_GI2_RESIZE_AT_FRAME` + `RESTIR_GI2_RESIZE_SIZE`（脚本化 resize，测试用）、`RESTIR_GI2_GPU_TIMING`、
`RESTIR_GI2_TERM_STATS`（1 = shadeMain 逐像素写 `(direct, reservoir)` 统计量，CPU 每帧汇总成一行
`term stats`；纯测量开关，默认 0 = 不写、图与不开时逐字节相同）。

## 早期 Phase B：光源来源 = 场景 XML `<light>`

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
  `areaLightCount`（槽位 16 改成 `areaSampler`；push constant 当时仍 96 B，后续 Phase D/A/C 加到 112 B，布局见 `ReSTIR_GI2Shaderio.h`）。光源直方图的桶下标改成 SceneInfo 灯下标。

## Phase A：默认 = 纯 BSDF 采样的直接光（`neeAtX1 = 0`）

`initialMain` 里 x2 的 outgoing radiance 按四条规则决定（`isPosOnNeeLightList()`，`ReSTIR_GI2_common.slang`）：

| 条件 | radiance | 理由 |
|---|---|---|
| x2 在 NEE 光列表的某盏 `Area` 光源上，**且 `neeAtX1 = 1`** | `0` | 该传输（灯 → x1 → 眼）已被 x1 的 NEE 估过，再算就是重复计数 |
| x2 命中材质 emissive 亮度 > 0 的发光体 | `material.emissive` | **默认配置的直接光路径**（灯表内外都走这里） |
| 光线打空 | `RayMiss(wi)` | 环境，解析 NEE 永远采不到 |
| 其余（普通面） | `0` | Phase A 只做直接光；M6a 的 x2 `evalNEE` 已回退 |

- `isPosOnNeeLightList()` 自己实现（不复用 `pathTracingCommon.slang` 的 `isPosInLight`：后者循环上界是
  `NEE_MAX_SAMPLE_NUM`(=1)，只判 `lights[0]`）。判定 = 平面距离 `|dot(x2-pos, direction)| < 1e-3` 且
  `edge1/edge2` 解出的 `(u,v) ∈ [0,1]±1e-4`；只判 `LightType::Area`；循环上界 `min(numLights, LIGHT_COUNT)`。
- `ReSTIR_GI2_temporal.slang`：上一帧样本 `radiance == 0` 时直接跳过 J_t 与可见性射线（权重本来就是 0，
  与 J_t 取什么值无关）。注意这会让这些像素的 J_t 停在 1、`J_t <= 0` 计数下降，**不是 Jacobian 坏了**。
- **结果（512 帧，必读）**：`veach-ajar` 默认配置 reservoir 份额 **0 → 23.64%**（Phase A 时测得，当时 canonical 还是均匀半球；
  Phase B/C 之后同一口径为 **26.71%**，见边界段。direct = 2.927626，纯 emissive；Phase A 的 reservoir = 0.906398）。
  收敛口径（`mode=0` + `maxFrames=1` + `ACCUMULATE=1`，512 帧）vs PT `maxDepth=1`
  （`useNEE=true`，512 样本）：**块中位数 0.9894（−1.06%，PASS ±3%）**、meanLum 99.4234 vs 105.6198（0.9413）、
  mean signed relLumDiff −6.48%、斜率 0.9641、r = 0.9354。回退路径（`neeAtX1 = 1`）同口径：块中位数
  **1.000000（0.00%）**、meanLum 105.0910 vs 105.6198（0.9950）、mean signed −0.68%、斜率 0.9943、r = 0.9925。
- **收敛值变了吗？变了。** 线性 HDR 总均值 **3.9488 → 4.0694（+3.05%）**；tonemapped `meanLum` 105.09 → 99.42
  （−5.4%）。这是 Phase D 追查里已知的"BSDF 灯项比 NEE 高 11.7%"（两臂都不复用，mode 0 对照），**不是 Phase A
  新引入的**：Phase A 默认配置的成像与旧 "NEE=0 + ZERO=0" 配置的 meanLum 四位小数一致（101.6384 / 101.4815）。
- 与 `LIGHT_COUNT`/`NEE_MAX_SAMPLE_NUM`/`shiftJacobian`/空间复用 J 的用法无关。

## Phase B：canonical 采样改为 BSDF 采样（`sourcePdf` = 真实立体角 pdf）

`initialMain` 的 canonical 方向不再用均匀半球（旧的解析 `p_omega = 1/(2 pi)`），而是复用共享 callable：

```slang
CallablePayload canonicalPayload = payload;   // copy: BSDF_SAMPLE mutates the payload
BSDF_SAMPLE(canonicalPayload);               // fills incidence / bsdf / pdf
float3 wi = canonicalPayload.incidence;
float sourcePdf = getPdf(payload.material, wi, payload.hitNormal, payload.outgoing, payload.TBN, payload.isExt);
```

`pixelData.sourcePdf` = 该方向的**立体角 pdf**（来自 `getPdf`，`MakeGIReservoir` 的输入 UCW 变成 `1 / sourcePdf`）；
`f` 仍是 `getBSDF(...) * <cos> * L_o`；**`p̂` 本 Phase 未动**（留给 Phase C）。

- **不做材质分支**：六种材质的采样与密度都在 `pathTracingCommon.slang` 的 `BSDF_SAMPLE` / `getPdf` 里，
  这里只调用，不重写。
- **退化样本**：`getPdf <= 0` 或非有限 ⇒ 没有可追踪方向，退回既有"零目标 canonical"路径
  （`cos = 0` ⇒ 不追踪 x2、`f = 0`、`p̂ = 0` ⇒ `weightSum = W = 0`），`sourcePdf` 给 1 的占位值，
  保证永远不出现 `1/0`（`W` 不会变成 inf）。
- **近镜面守卫**（`spatialMain`）：被复用的方向可能落在当前像素 BSDF 支撑外 ⇒ `p̂_cur ≈ 0`。
  此时把该候选的 `m_j` 置 0（于是 `w_j = 0`，`m_c = 1 − Σm_j` 精确吸收，partition of unity 不变），
  候选仍计入 `M`，并计入 `misStats` 的 `rec3.w`（`RESTIR_GI2_MIS_STATS=1` 时每帧打印
  "Phase B near-specular guard = N"）。本 Phase 全部 run 实测 **0 次**（方向退化到 0 的情况已被
  拒绝计数覆盖）。
- **结果**：**收敛值不变** —— 线性 HDR 总均值 Phase A `4.069386` → Phase B `4.070865`（**+0.036%**，
  两臂同为 mode 0 + `ACCUMULATE=1` + 512 帧）；tonemapped 块中位数 Phase B/Phase A = **0.9911（−0.89%）**、
  Phase B/PT `maxDepth=1` = **0.9701（−2.99%）**。tonemapped `meanLum` 99.42 → 96.25（−3.2%）是**方差**
  造成的（BSDF 采样在掠射灯位上命中率低）：高频噪声代理 73.9 → 101.7（+38%），凹的 tonemap 把均值压低；
  线性均值没变 ⇒ 没有系统偏差。
- **1 spp 噪声**（4 seed @512，mode 1 默认）：跨 seed `var = 275.14`、`sqrt(var) = 16.59`
  （Phase A 280.59 / 16.75，略好 1.9%）；`256→512` 漂移 −0.08%。
- **风险（已写进 shader 注释）**：`BSDF_SAMPLE` 与 `getPdf` 是两套实现，六种材质任一不一致就会让 `f/pdf`
  有偏；验收 1（收敛值不变）就是它的门。

## Phase C：`p̂` 加入接收点余弦（四处统一走 `giTargetFunction`）

`p̂ = lum(L_o · f_s · cos_r)`，即样本的**被积函数 f**。cos 由 `giTargetFunction(radiance, bsdf, cosAtReceiver)`
统一求值（`cos <= 0 ⇒ p̂ = 0 ⇒ w = 0`），四个消费者都读同一个字段：

1. 候选权重 `w_i = m_i · p̂(Y_i) · W_i · |J|`（`spatialMain` 的 `weight`、`temporalMain` 的 `weightPrev`）
2. 最终除法 `W = weightSum / p̂(Y)`（`FinalizeGIResampling` 读 `reservoir.pHat`）
3. MIS 目标 `P_j^cur`（`candidate.pHatCur` / `pHatCurPrev`）
4. 拉回 `p̂_{←j} = stored.pHat / J_j`（存下来的已含**邻居接收点**的 cos）

`f` 未变（本来就含 cos）；`p̂ = 0` 的候选仍计 `M`（既有路径）。

**结果**：

- **收敛值**：mode 0 的估计量是 `f / p_source`，**与 p̂ 无关** ⇒ 与 Phase B 的收敛图**逐像素相同**
  （块中位数 1.000000、meanLum 96.2514 = 96.2514、线性 HDR 总均值 4.070865 = 4.070865）。
  这个门对 Phase C 是**空门**，真正有意义的门是下面的 mode-1 对照。
- **噪声**（4 seed @512，mode 1 默认）：跨 seed `var 275.14 → 96.13`、`sqrt 16.59 → 9.80`（**−41%**）——
  把 p̂ 换成真正的被积函数带来的收益。
- **mode-1 收敛对照**（`mode=1` + `maxFrames=1` + `ACCUMULATE=1`，512 帧）：
  `spatialNeighbors=0` 时与 mode 0 **逐像素相同**（确认配置本身没问题）；`k=3` 时比 mode 0
  **块中位数 1.110（+11%）**、meanLum 112.25 vs 96.25。即**空间复用那一步在 cos-target 下偏亮 ~11%**。
  Phase 0 的 k 剂量-反应曾显示同一位置的偏差方向相反、幅度 −26%（对 reservoir 项，**时间复用开**）；
  Phase C 补测的 no-cos 对照（RESTIR_GI2_PHAT_NO_COS=1，跑完已删除）与含 cos 版只差 0.04–0.1 个百分点
  ⇒ 它是 **与 p̂ 是否含 cos 无关**的、spatial 合并自身的偏差（见「已知限制」第 6 条），不是 Phase C 写错。
- 不变量不变：`max|Σm−1| = 3.030e-08`、`|W·p̂−Σw|/Σw = 1.365e-07`；`256→512` 漂移 −0.16%。

**k 一致性实测**（mode=1 + maxFrames=1 + ACCUMULATE=1，512 帧，veach-ajar 默认）：

| k | 线性 reservoir 均值 | meanLum | 块中位数 vs k=0 |
|---|---|---|---|
| 0 | 1.143239 | 96.2514 | 1.000 |
| 1 | 1.282241 | 104.2923 | 1.052 |
| 3 | 1.475796 | 112.2460 | 1.136 |

⇒ **k 改变收敛值：k=1 线性 +12.2%、k=3 +29.1%**（块中位数 1.052 / 1.136）。
**与 p̂ 的 cos 无关**：用临时开关 RESTIR_GI2_PHAT_NO_COS=1（Phase 0/Phase B 的无 cos 形态，跑完已删除）
重跑同一扫描，得到 **+12.20% / +29.19%**（块中位数 1.053 / 1.137），与含 cos 版只差 0.04–0.1 个百分点。
本 Phase 已确认 (2) 的写法**本来就是**"候选自己的 L_j + 当前接收点的 bsdf/cos 重估"（spatial/temporal 都是），
所以这是 **Eq 38 defensive pairwise 降偏启发式**（p̂ 与样本相关 ⇒ m_j 与 _j 相关）自带的偏差，
不是 p̂ 的重估缺失。**若要严格无偏需换 Talbot 正确形式，本次不做**（会牵动整条 MIS）。

## 冻结基线

`veach-ajar`、1280×720、`J_t=1`、`k=0`（默认）、`SPATIAL_VISIBILITY=1`、`ACCUMULATE=0`、`maxFrames=512`、

**最终基线 = 下面的 Phase F（`k = 0` 默认）6 个 SHA**（当前默认配置：`neeAtX1 = 0`、BSDF 采样、
p̂ 含 cos、`spatialNeighbors = 0`）。更下面的 Phase C / Phase B / Phase A / M6a / pre-M6a 块只作历史对照，
不要引用为当前基线。

**Phase F 重取的 6 个 SHA（默认 `spatialNeighbors = 0`，正确性优先）**：

```
f1  6D8193947467685867F386F357CBE400E1633AC3B0DD284FC1F8F8C8D9514AFC
f2  2DC036C8A04D32BEFA74C14717E647B3BCF84156316A4F71F346F69724EB18FB
f3  9B4DAA48B28DBFC2B3EBB77AAC70D3B505F8D2F09D22AD3E469065C5D38009A4
f7  2E2581C01798E853D2B36A366D331D3EA7E8C5A3D521BFCF48FF234D204BBE1F
f31 C3BA0735E8FDD959E425F07A4BFC1DF227F39EDD6E20BFBD2317C0FA1B69A395
f32 069A0D631F49CA10733F593B63668FE0F1D4E34E0FE3650A024E2835E492DA0A
```

`meanLum` = 12.6174 / 15.6246 / 17.9157 / 24.6357 / 48.4126 / 49.1548（6 帧都在 burn-in 内，只作确定性门；
连跑两次逐字节一致）。**pre-Phase-F 的 Phase C 6 个 SHA（`f1 C26BF602…` 那组）自本阶段起作废**：

**Phase C 重取的 6 个 SHA（p̂ 加入接收点余弦之后）**：

```
f1  C26BF60239E4D5D6A8BB6ADF131F95FA0CA301B347CB0E7A9BB309A8E3AA8B8E
f2  CD803F48FD6FC8576B10355FD3A1B1D7E2CDE6959A0419E8EBB4853263AEA963
f3  FF7F6CD8303977D6769E23DABD1371223A6A386CCA26E57F105D924D5C31E6A6
f7  7D3504EE669BC138B51533431BD52CA6D51CAEE2FD4DE79599FF5C564F331F71
f31 9F99B1A6EBFB5A43DBF45AD496E14DDFE19A7AE472A2E4BCF5B4A2C9D012859B
f32 F61C0CF9F0CB1516B8788D40909487CF4AFA1680CE78CBB0715D8FCAFAB2B0DE
```

`meanLum` = 19.3953 / 36.0468 / 63.3415 / 154.0655 / 149.3328 / 148.2287（6 帧仍在 burn-in 内，只作确定性门；
512 帧稳态 `meanLum` = 103.2263，256 帧 103.3960，漂移 −0.16%）。

**pre-Phase-C 的 Phase B 6 个 SHA（`f1 FCBD7D06…` 那组，meanLum 19.3886 / … / 144.1110）自 Phase C 起作废**：

**Phase B 重取的 6 个 SHA（canonical 改为 BSDF 采样之后，pre-Phase-C）**：

```
f1  FCBD7D0641F14A56CDB08C20AC85CDB2CF0E48025DEA551081782AFBCCD91559
f2  7735D55FD490B0E7D9A4B7809917C2807DEBB4B7D49365AFD7993164C49A4467
f3  79C34BF1CE8F60A9F4C30466C7A4FD62BDBDF5148A7014745C54D516978316FE
f7  3E3B442E890C1881286C8E9A1AC5729AA5DF86741D8D484670560D2BFB9987FE
f31 B56D1CB1A02232660928B07A89A74DAC5C00731C3BDB25B3BE51C6FD9DEBF82B
f32 BD5FFE03B5FB3E3CAA7A2E4E162B3A8BDACE7960549EA924B5399ABDFB1FBC3B
```

`meanLum` = 19.3886 / 36.0037 / 63.2098 / 152.1116 / 145.2021 / 144.1110。这 6 帧同样都在 BSDF-only 的
burn-in 内（512 帧稳态 `meanLum` = 102.15，256 帧 102.23，漂移 −0.08%）⇒ 只作确定性门。

**pre-Phase-B 的 Phase A 6 个 SHA（`f1 6F6B513B…` 那组，meanLum 16.0255 / … / 131.6697）自 Phase B 起作废**：

**Phase A 的 6 个 SHA（`neeAtX1` 默认 0 之后，pre-Phase-B）**：

```
f1  6F6B513B1915C76B9493C13B775BDBC063CB04544FC3BBBEB02D55C0BA976D6D
f2  455288EA396C9C201C132CF6FE2894163E537BF9CF4A4C84CCBDCC7C4878070F
f3  52D47688F9AF8A454A71C260D09ACE170EFB1E4084911A2F34F48F7EC55B9FE6
f7  3374F1149FE76874CC0DBECE1832D638C5076174A6033CDF7D1335A6D00799B3
f31 35B794AED0AA0BD0E3152BDF801B010EE9E56E14325D41FAEA8A34FC8729C86F
f32 AAB77DCEDD6E882EA009C953A74D5B1E95943A6E05FDF4CBC0243471F8DA9EF7
```

`meanLum` = 16.0255 / 37.5490 / 75.6178 / 148.2421 / 132.5006 / 131.6697。
**注意 f1..f32 全部落在 BSDF-only 的 burn-in 里**（reservoir 链要到 ~200 帧才稳；512 帧稳态 `meanLum` = 101.48，
与 256 帧的 101.64 差 −0.15%）。这组 SHA 只用于确定性/回归，不要拿 f31 当收敛值。

**pre-Phase-A 的 M6a 6 个 SHA（`f1 8B76B5DA…` 那组，meanLum 138.3488 / … / 151.7325）自 Phase A 起作废，只作历史对照**：

**M6a 的 6 个 SHA（x2 NEE 回归之后，pre-Phase-A）**：

```
f1  8B76B5DA9C621D610CD932EF28BECB229BA01E06C50DD6D1279EE1414CBF8D9F
f2  23F06415D86FC9F1FDBDB5EDBCC3084D9FC4AC5B8613AB5730D6B4B2AC18F4F5
f3  1E84812012E459771FAA1286257DBA594DC06662209A255545BB59C39DC87A46
f7  86B78A577F561C30BC9A5302E26D3C66BAE99AEEBDD20322E09C2BA273EE9A18
f31 D888368BBADBF2ADEC40B14FEA5BCE60CAAAB11634A3013500CF1A26BB192E13
f32 F7A591E75FEED8F802309DDBE7D9B2A77E24B0A847C7AB5F57C40F3F8FC7C33F
```

`meanLum` = 138.3488 / 146.7116 / 151.1482 / 154.6101 / 151.7762 / 151.7325。
（f31 的 151.7762 与 Phase B 的 151.776196 一致到小数点后 4 位 ⇒ M6a 复现了 Phase B 的估计器。）

**pre-M6a 的 Phase C 6 个 SHA（`f1 762E714D…` 那组，meanLum 97.9758 / … / 98.0183）自 M6a 起作废，只作历史对照**。
**Phase B 的 6 个 SHA（`f1 EF6E02B9…`）更早已作废**。
两次独立 run 的 6 帧逐字节相同（确定性）。

任何代码改动后必须重录这 6 个 SHA。参数面板/`M_cap`/多光源改动已确认不改变默认成像。

> **基线只能用 `DEBUG_DUMP=0` 的 run 生成**：开 dump 的 run 与不开的 run 会差 **1 个像素 × 1 LSB**
> （`meanLum` 相同、影响 3e-9；机理疑似 dump 分支改变了寄存器分配/浮点重排，未追）。生成/复核基线时请不要开 dump。

### 两个口径各自回答不同的问题（不要混用）

| 口径 | 配置 | 参照物 | 回答的问题 | 实测（当前默认） |
|---|---|---|---|---|
| **正确性** | `mode=0` + `maxFrames=1` + `ACCUMULATE=1`，512 帧 | **PT `maxDepth=1`**（有真值） | 估计量对不对 | 块中位数 0.9701、mean 0.9113（见「精度」；线性域与 Phase A 只差 +0.036%） |
| **回归哨兵** | 默认配置，`SAVE_FRAME` 固定 | **上一阶段的 6 SHA**（无真值） | 发货配置的画风有没有漂 | 见「冻结基线」 |

要点：**「1 spp + 8bit tonemap 的均值」不能判估计量对错**；判估计量必须用收敛口径（`mode=0` +
`ACCUMULATE`，≥512 帧）或线性 HDR（dump 的 `lr lg lb` / `TERM_STATS` 的 `direct/reservoir` 列）。


**PT 参考图的 provenance**：参考图（`maxDepth=1` / `useNEE=true` / 编译 `pathTracingNEEShaders.slang` / 512 帧 / `veach-ajar`，灯 `emissive 100` = 材质 `emissive 100`）已用**修复后的 build 重渲**，
数值与修复前**逐位一致**（`meanLum` 231.717 / 166.003）——这同时证明 **PT 是确定性的**，以及
`pathTracingNEEShaders.slang` 那 2 行是 **no-op**（默认 `useNEE=false` 时该 shader 根本不编译）。
复现时应信"重渲后"的那两张，两张相同是预期。

## 精度

**直接光正确性（当前默认：BSDF 采样 + p̂ 含 cos）**：`mode=0` + `maxFrames=1` + `ACCUMULATE=1`、512 帧、
**口径警告（2026-12-07 复核）**：下面的 0.9701 是 **`mode=0`（不经 reservoir 的 `f/p_source`）** 收敛口径。
**当前默认（`mode=1`、`spatialNeighbors = 0`，4096 帧）**：`meanLum` 104.7883 / PT 105.6198 = **0.9921**；
`k=3` 是 **1.1073** ⇒ `k3/k0 = +11.6%`。512 帧口径下 `k=0` 块中位数 0.9170、`k=1` 1.0043、`k=3` 1.0678
⇒ k 对收敛值的影响约 +16.4%（512 帧）/ +11.6%（4096 帧）。

`mode=0` vs PT `maxDepth=1`：块比值中位数 **0.9701（−2.99%）**、meanLum 96.2514/105.6198 = 0.9113、
mean signed relLumDiff −13.41%、斜率 0.9744、r = 0.9048（Phase B 测得；Phase C 的 mode 0 图与它逐像素相同）。
这 −3% / −13% 主要来自 BSDF 采样在掠射灯位上的高方差经 8-bit tonemap 凹映射，不是线性域的系统偏差
（线性 HDR 总均值与 Phase A 的差异只有 +0.036%）。

**可选 NEE 路径（`neeAtX1 = 1`）**：同口径 vs PT `maxDepth=1` 块中位数 **1.000000**、
meanLum 105.0910/105.6198 = 0.9950、mean signed −0.68%、斜率 0.9943、r = 0.9925
（Phase A 测得；之后没有改动这条路径）。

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
5. **多光源路径只做过自洽**：NEE 的灯表 = 场景 XML `<light>`，所以 `resources/restir_gi2_multilight`
   只有 1 盏灯；其余 8 块发光板是"不在光列表里的发光体"，由 BSDF 采样（规则 2）看见。
   在 `neeAtX1 = 1` 的旧默认下，它曾是**唯一能测出非零 reservoir 项**的场景（7.67% @ frame 31）；
   **Phase A 起默认 `neeAtX1 = 0`，`veach-ajar` 也有 26.71% 的 reservoir 份额**，这条限制只对旧配置成立。
   多灯覆盖仍用 `veach-ajar-dynamic`（direction + area，2 灯）与 `veach-bidir`（2 面光）：直方图 max/min = 1.000，
   `<lightMask>` 生效（只允许 1 盏时直方图为 `[0 N]`）。仍未做多灯 PT 绝对对照
   （`NEE_MAX_SAMPLE_NUM=1` 使 PT 只采 `lights[0]`，灯集无法对齐）。
6. **已知限制：spatial 复用（`k > 0`）存在未定位的收敛值偏差**。**默认已设 `k = 0` 规避**；
   显式开启时必须带这条偏差。

   **事实**：`k3/k0 = +12.0%`（global 线性）/ **+16.8%（块中位数）**。
   **4096 → 16384 帧不衰减**（1.116 → 1.120）⇒ **不是收敛问题**。
   逐像素 `k3/k0`：中位 **1.48**、p10 1.16、p90 1.77 ⇒ **被照亮表面普遍 ~1.5×**；
   直接可见的发光板 ratio ≈ 1.0 且占能量大头，把全局稀释到 +8%。

   **已排除（均为实测，不是推理）**：
   - `M` 取"有效源数"：**方向相反**（预测 1.1009 > 当前 1.0817）—— *实测排除*
   - `p̂_j·W_j` 无界：邻域上界 ≈80，**但该上界疑似 `mCap` 副作用，故不能据此声明"无界已排除"** —— *只能作废不能排除*
   - 除数域错误：`spatial.slang:365` 在合并前已把 `pHat` 覆盖为当前接收点的目标 —— *实测排除*
   - 可见性：`vis=1 → 1.116`，`vis=0 → 1.124`（无改善）—— *实测排除*
   - `J` 方向：`J_j` p50 = **0.9997** —— *实测排除*
   - `m_c` 双算：与论文 `m_c` **代数恒等**，该检查**恒真、不可用作判据** —— *只能作废不能排除*

   代码四处（重采样权重 Eq.19 / MIS 分子分母 Eq.38 / 最终除法 Eq.22）与论文**逐字一致**
   ⇒ **不是公式选择问题**。

   **首要嫌疑（未验证）**：`w_j = m_j·p̂_cur·W_j·J` 里的 `W_j` 是 **`1/p_source_邻居`**，
   而 `m_j` 尺度不变，**无法修正"两个接收点的采样 pdf 之比"**；
   若邻居与被着色点的 BSDF 尖锐度不同，`w_j` 会被系统性放大。
   **验证方法（未做，留给后续会话）**：把逐像素 `k3/k0` 与"邻居材质的尖锐度 / 邻居的 `p_source`"做相关。

   另注：Phase 0（**时间复用开**、`p̂` 不含 cos）在 reservoir 项上是 **偏低 −23%** —— 符号随配置翻转，引用必须注明口径。


## 参考

- 理论：`src/renderer/ReSTIRPT/资料/ReSTIR_PT_资料整理.md`
- 工程（本仓库 API / 数据布局 / pass 图 / 已知缺陷）：`src/renderer/ReSTIRPT/资料/ReSTIR_工程落地指南.md`
- 实施手册（含重标定判据，附录 A）：`src/renderer/ReSTIRPT/资料/ReSTIR_GI_多Agent实施手册.md`

## 对比 PT 参考时的护栏（今天翻车两次的教训）

按 `instanceRef` 逐个匹配，断言 `<light>.emissive × <light>.intensity == <material>.emissive`，
并打印「功率 / 材质 emissive / 比值」。**注意**：该断言只保证"灯与材质一致"，
**不保证场景没有被整体缩放**——PT 参考图必须记录 provenance（useNEE、实际编译的 shader、灯/材质数值、帧数）。

**tonemapped 比较必须跑够帧数（2026-12-07 实测）**：小面积光源 + BSDF 采样时，512 帧的 tonemapped 比较会被
**收敛偏差**主导 —— `veach-ajar` 同一配置从 **512 帧的 0.9111** 升到 **4096 帧的 0.9921**（全局 `Σours/ΣPT`），
逐材质同样：Diffuse 0.886→0.987、Floor 0.949→1.007、Table 0.836→0.971，而直接可见的发光板（Light）恒为 **1.0000**。
⇒ **规则（按每样本方差分档，2026-12-07 控制实验）**：
**BSDF 采样路径（默认 `neeAtX1=0`）必须 ≥4096 帧（或改线性域）**；
**NEE 路径（`neeAtX1=1`）512 帧够用** —— 实测 512 vs 4096：全局 `0.9950 vs 0.9951`、块中位数 `1.0015 vs 1.0015`（几乎不动）。
512 帧的 BSDF 读数只够判"没崩"。
本项目此前多次"12–15% 亏空"的读数都是这一条造成的。

**报"vs PT 的 X%"必须同时声明度量定义**：同一张图（`veach-ajar` 默认、`conv_k0`）实测
**块中位数(16×16) 0.9169 / 逐像素中位数 0.9875 / 均值比 0.9111** —— 三种口径相差 **8 个百分点**。
本项目已因此产生过两次假结论（"k=0 低 8.3%"、"走 reservoir 丢 5.4% 能量"，均已作废）。
写法要求：`块大小 + 掩膜 + 均值比还是中位数`，三者缺一不可。
**判正确性用逐像素中位数与均值比；判局部亏空才用分桶后的块/桶均值比。**

**`PT_SAVE_FRAME=511` 才是"512 个样本"**（帧号 0..511）。写 `512` 会变成 **513 个样本**，参考图差 +3e-6；
写 `255` 是 256 个样本。复现任何 PT 参考图之前先确认这一位，否则"同一张参考"其实不是同一张。
（与"灯功率必须等于材质 emissive"并列，都属于**参考图自身的口径**。）

**比较两个渲染器的数值时必须同帧**：`meanLum` 逐帧会波动（`veach-ajar` 默认配置 f31 vs f511 差 **0.7%**），
所以"回到某个历史值"的判据要么固定帧号，要么用 ≥512 帧的累积/平均口径。

**Phase B 之后这条护栏的含义变了**：NEE 的辐射度**只**取 `light.color * light.intensity`，材质 emissive 不再进入
估计量。所以上面那个等式不再是"必须成立"，而只是"场景作者把两者调成同一数值"的**历史约定**：对不上时
ReSTIR_GI2 与 PT 会**一致地**用灯的值（两者都对），但相机看到的发光面亮度由材质 emissive 决定，两者允许不同。
逐灯日志（`ReSTIR_GI2: light[i] type = ... color = ... intensity = ... SphericalRectangleSample = ...`）
就是给这条核对用的。
