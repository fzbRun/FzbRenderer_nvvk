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
`RESTIR_GI2_RESIZE_AT_FRAME` + `RESTIR_GI2_RESIZE_SIZE`（脚本化 resize，测试用）、`RESTIR_GI2_GPU_TIMING`。

## 冻结基线

`veach-ajar`、1280×720、`J_t=1`、`k=3`、`SPATIAL_VISIBILITY=1`、`ACCUMULATE=0`、`maxFrames=512`、
**不设任何 env**、`SAVE_FRAME=1,2,3,7,31,32`：

```
f1  AFF4CA8AB745CAE5EF09DCB46A69B7E35FADE54C86AA3ADD7FDBFAB1CA84E912
f2  93610CD5D0DF334AABB3353E37A6441F7190A8618F85C027CFA716A5EF61C912
f3  F972F867920143EE10E90A14DA1E509911B5BE6F2C4665DB23F840A0608A81DE
f7  7FB8B53F11C4EEA550F87BADF3BCD5D5F5F5DE3F432625A9E2DF5B05221BC187
f31 170716177745109C9435FC531904D37D71B9FA2A4068B0C9709EE4BCB05C60C9
f32 B5F67CE81F05A82B3F9D36970E84AF0CCBA1D0F8ADE3291EE3802256B2861620
```

任何代码改动后必须重录这 6 个 SHA。参数面板/`M_cap`/多光源改动已确认不改变默认成像。

**PT 参考图的 provenance**：参考图（`maxDepth=2` / `useNEE=true` / 512 帧 / `veach-ajar`）已用**修复后的 build 重渲**，
数值与修复前**逐位一致**（`meanLum` 231.717 / 166.003）——这同时证明 **PT 是确定性的**，以及
`pathTracingNEEShaders.slang` 那 2 行是 **no-op**（默认 `useNEE=false` 时该 shader 根本不编译）。
复现时应信"重渲后"的那两张，两张相同是预期。

## 精度（同口径、等帧数 512、单灯对齐）

相对 PathTracing 参考（`maxDepth=2`、`useNEE=true`、512 帧）：
- **块中位数偏低 2.1%**（块 64×64）
- **按平均亮度计偏低 5.47% ± 0.04%**（4 个独立 `seedBase` 的 95% CI，**仅统计误差**）

> `±0.04%` 只反映采样随机性；**系统性误差未单独估计**（参考图对齐、tonemap、场景、测量谓词），
> 故该数字的实际不确定度**大于 ±0.04%**。偏差集中在亮部 HDR 尾部。

## 已知限制

1. **`M_cap` 保持 20**：矩阵实验（`{20,40,80} × J_t{0,1}`，配对 seed）显示提高 cap 不降噪（改善 ≤2%，CI 全盖 0）、lag 不可测、离 PT 更远 ⇒ 不建议提。结论**限定在当时的 build**。
2. **绝对标定未完成**：仓库里有 `resources/restir_gi2_analytic/`（1 灯 2 quad 最小场景），但**只用于相对对照**（PT vs ours 1.5%）；它**不是**解析标定 fixture（plane 默认尺寸/朝向与 `lookAt` 映射未确认，实测与闭式解差 16×）。要做绝对标定需给 dump 加 `hitPos/hitNormal` 两列。
3. **「绝对水平 vs PT ≤ X%」这个门已退休**：该量由 GI 的 Lambertian 近似与单次弹射近似主导（我们 = 直接光 + 1 跳，PT depth=2 才是同口径），且受 1 spp 方差地板限制；改用带误差棒的偏差估计。
4. **`J` 背面拒绝的实跑覆盖不足**：算术层由启动期 CPU 自检覆盖（重合 `J=1`、`d_r=2d_q → J=0.25`、不对称构型 `J=0.7071`），但"真实背面连接被拒"的计数在现有场景恒为 0（需要一个双面材质或折射路径穿过面的场景）。
5. **多光源路径只做过自洽**：`resources/restir_gi2_multilight`（9 面光）验过 `areaLightCount`、光源直方图（max/min ≈1.001）、`k=0` 逐字节、不崩不黑；**未做** PT 绝对对照（`NEE_MAX_SAMPLE_NUM=1` 使 PT 只采 `lights[0]`，灯集无法对齐）。

## 参考

- 理论：`src/renderer/ReSTIRPT/资料/ReSTIR_PT_资料整理.md`
- 工程（本仓库 API / 数据布局 / pass 图 / 已知缺陷）：`src/renderer/ReSTIRPT/资料/ReSTIR_工程落地指南.md`
- 实施手册（含重标定判据，附录 A）：`src/renderer/ReSTIRPT/资料/ReSTIR_GI_多Agent实施手册.md`

## 对比 PT 参考时的护栏（今天翻车两次的教训）

按 `instanceRef` 逐个匹配，断言 `<light>.emissive × <light>.intensity == <material>.emissive`，
并打印「功率 / 材质 emissive / 比值」。**注意**：该断言只保证"灯与材质一致"，
**不保证场景没有被整体缩放**——PT 参考图必须记录 provenance（useNEE、实际编译的 shader、灯/材质数值、帧数）。
