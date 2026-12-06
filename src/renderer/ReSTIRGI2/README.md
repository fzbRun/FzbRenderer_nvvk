# ReSTIR_GI2

ReSTIR GI（Generalized Resampled Importance Sampling 的 GI 特化）：每像素每帧 1 个 canonical 样本，
时间复用（generalized Talbot + 置信度）+ 空间复用（defensive pairwise MIS），带 GI 专用移位 Jacobian。

- 类型名：`ReSTIR_GI2`（`rendererInfo/rendererInfo.xml` 的 `<renderer type>`）
- 继承：`PathTracingRenderer`（白拿 TLAS/SBT/`ptContext`）
- 代码：`ReSTIR_GI2.h/.cpp`、`ReSTIR_GI2Shaderio.h`（C++/Slang 共享结构体）、`shaders/ReSTIR_GI2_common.slang`（共用声明与函数，无入口）、`shaders/ReSTIR_GI2_initial.slang`（`initialMain`）、`shaders/ReSTIR_GI2_spatial.slang`（`spatialMain` + 它的 groupshared tile）、`shaders/ReSTIR_GI2_shade.slang`（`shadeMain`）、`shaders/createGBuffers.slang`（光栅速度 pass）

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
`RESTIR_GI2_RESIZE_AT_FRAME` + `RESTIR_GI2_RESIZE_SIZE`（脚本化 resize，测试用）、`RESTIR_GI2_GPU_TIMING`。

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

## 冻结基线

`veach-ajar`、1280×720、`J_t=1`、`k=3`、`SPATIAL_VISIBILITY=1`、`ACCUMULATE=0`、`maxFrames=512`、
**不设任何 env**、`SAVE_FRAME=1,2,3,7,31,32`：

**Phase B 重取的 6 个 SHA（光源改成读场景 XML `<light>` 之后；Phase A 那 6 个旧 SHA 已作废、不要再用）**：

```
f1  EF6E02B9DE01EB541276E1618308D76EF05E71DDAF8B688DE13E942F8D3AA8AD
f2  6BCDF9CB80B499231D1971995560793B5304B75BE8CAD4F9587EE057E554DA23
f3  97833BCFB630B74BA596D052D7AF3BA2D615999807A7D9C97EFD2A13F2FA451E
f7  E25872AD508BA3130BE2F7CA5B96429C078428C4030EFF0FA71F9DB04478B8A5
f31 D888368BBADBF2ADEC40B14FEA5BCE60CAAAB11634A3013500CF1A26BB192E13
f32 321C7F149B9B6F1219C26714FBF44EAE89F3562610FCAFDFE3E6D907F4AB8B99
```

运行目录 `build/logs/restir_gi2/phase_b_work/runs/b5_baseline6_*.png`（`meanLum` = 138.35 / 146.71 /
151.15 / 154.61 / 151.78 / 151.73）。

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

## 精度（同口径、等帧数 512、单灯对齐）

相对 PathTracing 参考（`maxDepth=2`、`useNEE=true`、512 帧；**Phase B 之前**的口径，保留作历史对照）：
- **块中位数偏低 2.1%**（块 64×64）
- **按平均亮度计偏低 5.47% ± 0.04%**（4 个独立 `seedBase` 的 95% CI，**仅统计误差**）

> `±0.04%` 只反映采样随机性；**系统性误差未单独估计**（参考图对齐、tonemap、场景、测量谓词），
> 故该数字的实际不确定度**大于 ±0.04%**。偏差集中在亮部 HDR 尾部。

## 已知限制

1. **`M_cap` 保持 20**：矩阵实验（`{20,40,80} × J_t{0,1}`，配对 seed）显示提高 cap 不降噪（改善 ≤2%，CI 全盖 0）、lag 不可测、离 PT 更远 ⇒ 不建议提。结论**限定在当时的 build**。
2. **绝对标定未完成**：仓库里有 `resources/restir_gi2_analytic/`（1 灯 2 quad 最小场景），但**只用于相对对照**（PT vs ours 1.5%）；它**不是**解析标定 fixture（plane 默认尺寸/朝向与 `lookAt` 映射未确认，实测与闭式解差 16×）。要做绝对标定需给 dump 加 `hitPos/hitNormal` 两列。
3. **「绝对水平 vs PT ≤ X%」这个门已退休**：该量由 GI 的 Lambertian 近似与单次弹射近似主导（我们 = 直接光 + 1 跳，PT depth=2 才是同口径），且受 1 spp 方差地板限制；改用带误差棒的偏差估计。
4. **`J` 背面拒绝的实跑覆盖不足**：算术层由启动期 CPU 自检覆盖（重合 `J=1`、`d_r=2d_q → J=0.25`、不对称构型 `J=0.7071`），但"真实背面连接被拒"的计数在现有场景恒为 0（需要一个双面材质或折射路径穿过面的场景）。
5. **多光源路径只做过自洽**：Phase B 之后 NEE 的灯表 = 场景 XML `<light>`，所以 `resources/restir_gi2_multilight`
   现在只有 1 盏灯（9 块发光板里其余 8 块不再是光源，只是几何体，符合 Phase B 语义）。多灯覆盖改用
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
