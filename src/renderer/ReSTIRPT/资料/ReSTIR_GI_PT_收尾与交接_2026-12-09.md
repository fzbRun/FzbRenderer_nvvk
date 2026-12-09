# ReSTIR GI / PT 收尾与交接（2026-12-09）

> **这份文档的地位**：ReSTIR GI 已收尾；ReSTIR PT **停在 M1-A 未收口**。本文是给"重新开工"的会话看的
> **唯一入口**——只写结论、状态、唯一未解决的 bug、以及怎么从零复现。
> 理论/公式不要在这里找：见同目录 `ReSTIR_PT_资料整理.md`、`移位映射与雅可比行列式.md`、
> `ReSTIR_工程落地指南.md`、`ReSTIR_PT_落地方案.md`。**不要整读那几份**，按 §9 的指针 grep。

---

## 1 结论

| 项目 | 状态 |
|---|---|
| **ReSTIR GI**（`src/renderer/ReSTIRGI2/`） | **已收尾**，代码入库、冻结基线、已知限制写在它的 README。不要再改。 |
| **ReSTIR PT**（`src/renderer/ReSTIRPT/`） | M-1 / M0 / M1-B **已 PASS**；**M1-A 未收口**（见 §4）；depth3 未开始。 |
| 工作产物 | 图片与 log 已全部删除（§7），只剩文档与脚本。 |

**为什么停在这**：M1-A 的 offset 实验发现了一个 merge 记账 bug（§4），naive 修法会打破 M1-B，
所以已 revert 回已知良好的基线。**下一步必须先定这个 bug 的修法，再谈 depth3。**

---

## 2 已验证的事实（可直接引用，不要重测）

**参考链**
- 唯一权威参考：`restir_gi2_analytic`、maxDepth=2 + NEE、4096 帧、线性域。
  M-1 实测 **PT/闭式解 = 1.000077**、**PT/GI2 = 1.000288**。
- `maxDepth=1` 的 PT **不可用**：NEE 的 MIS 分母缺 BSDF 那一半，实测偏暗 6.7%（1×1 灯）/ 48.5%（16×16 灯）。
- veach-ajar 实际只有 **1 盏** area 灯（directional 在 `sceneInfo.xml` 的注释里）；`ReSTIR_Test_Scene` 的灯
  `instanceRef` 指向被注释的实例，**不能直接用**。
- GI2 冻结基线是 **`spatialNeighbors=0` 的 6 个 SHA**（在其 README §4），回归时必须显式设 0。

**PT 的 M0（纯 BSDF、depth2 = 只直射）**
- 门1：对闭式解 **全局 1.000215**、16×16 块中位 **0.998638**（4096 帧、线性、`matIdx==1` 掩膜）。
- 门2：mode0 vs mode1 在 1 canonical + 同种子 + 同帧下**逐像素相等**（64 帧覆盖 71.72%、max rel 5.3e-7）。
- 门3：三次独立 4096 帧 run 的 PNG 与 dump SHA 完全相同。

**PT 的 M1-B（temporal，静态自像素严格版）**
- `m_prev` 中位 **0.952381**（= 20/21）、selfcheck violations = 0。
- `temporalReuse=0` 的输出与 M0 基线**逐字节相同**。
- 4096 vs 512 帧线性能量比 **1.000055** ∈ [0.99, 1.01]。

**已知未测**：camera 直击发光体分支（夹具背对相机）、非 diffuse 材质、动态物体、跨像素复用。

---

## 3 代码现状

```
src/renderer/ReSTIRPT/
  ReSTIR_PT.h / .cpp       类 + 主机侧（buffer/descriptor/dump/快照/env）
  ReSTIR_PTShaderio.h      PTReservoir(72 B) / PTDebugPixel / ReSTIR_PTPushConstant(56 B) + static_assert
  shaders/ReSTIR_PT_common.slang    BSDF/trace/可见性/目标函数
  shaders/ReSTIR_PT_initial.slang   主光线 → x1 → 一次 BSDF → 命中发光体
  shaders/ReSTIR_PT_temporal.slang  moVT 重投影 + 2 候选 Talbot merge
  shaders/ReSTIR_PT_spatial.slang   **空实现**（M2 未做，当前 `spatialNeighbors` 无效果）
  shaders/ReSTIR_PT_shade.slang     mode0 = f/p_source，mode1 = f·W
  shaders/createGBuffers.slang
```

- `PTReservoir` 字段：`radiance, pHat, weightSum, M, hitCount, rngState, pSource, matIdx, hitPos, omega`（+pad）。
  `omega` 是**被采样的世界方向**，`pSource` 是它的**立体角** pdf。
- **dump 18 列**，header `<frame> <seedBase> <w> <h> <cols>`：
  `0 x | 1 y | 2-4 hitPos | 5 matIdx | 6-8 f | 9 W | 10 p̂ | 11 hitCount | 12-14 线性色 | 15 p_source | 16 m_prev | 17 accept`
  列序**唯一真相源**是 `build/logs/restir_pt/compare_energy.py` 的文件头（该文件已随 log 保留）。
- push constant **56 B**：`screenW/H, frameIndex, maxFrameCount, spp, temporalReuse, spatialNeighbors, seedBase,
  mode, mCap, reprojOffset`；`set0` = 基类 staticDescPack（不重建），`set1` = 本渲染器（TLAS/reservoir/debug）。
- 诊断开关：`RESTIR_PT_SAVE_FRAME / _DEBUG_DUMP / _TEMPORAL_REUSE / _SPATIAL_NEIGHBORS / _MCAP / _MODE /
  _REPROJ_OFFSET / _FORCE_INVALID`（最后两个 test-only）。

---

## 4 唯一未解决的 bug：**无效候选的 M 记账**

**现象**（已实测，结论确定）
- M1-A 的 offset 曲线（把源像素从自像素换成 +offset px）：`off8 accept = 96.4%` 但 `Σours/ΣE = 0.431`、改善 −0.50。
- 判别实验（`RESTIR_PT_FORCE_INVALID=1`，只让候选无效、不动几何）：**Σours/ΣE = 0.048277 = 1/21**。
  ⇒ **丢失的能量全部来自"候选无效时 merge 仍给 canonical 打 1/(1+c) 折扣"这条路径**，与方向复用无关。
- 把它改成"无效候选不占 MIS 份额"（`m_c = 1`）后：invalid-only 的 Σ 回到 **1.000262**（这条对了），
  但混合路径**过冲**：off0 Σ = **1.112734** / 块中位 1.215732、off2/off8 Σ = 4.18/5.16，
  M1-B 的 B3 也挂（4096/512 = **0.587657**，512 帧均值 +70%）。

**根因（已定位）**
一个"候 selected = 无效"的帧，会把一份**单样本** canonical reservoir（`W = 1/pSource`）写回历史，
而 `M` 继续累加到 `c = 20` ⇒ 下一帧的有效 merge 把"1 个样本的置信度"当成 20 个用 ⇒ 过冲。

**建议修法（待开工时决定）**
`m_c / m_prev` 保持**数据无关**（不依赖"选中了谁"），但 **`M` 的累加要看候选是否有效**：
- 候选有效：`M += M_prev`；
- 候选无效：**不累加**（`M` 保持 1，因为写回的就是 1 个新样本）。
这与"数据无关"不矛盾——它依赖的是候选**有效性**，不是**选择结果**。
验证顺序：先 invalid-only 回到 1.000262，再 B3 ∈[0.99,1.01]，再 A1 在 off0/2/8 恢复，
最后重跑 offset 曲线（**只有这条曲线干净了，才能判"方向复用划不划算"**）。

> 历史：`0a046fa` 是坏修法（已 revert），`0e4bd9e` 是当前基线。

---

## 5 下一步路线（建议）

1. **修 §4 的 M 记账** → 重跑 offset 曲线 → 若 off8 的 accept>30% 且改善>0，方向复用继续；否则记"不划算"。
2. **depth3 + 重连接**（原 M2 的 spatial 不单列，已被 M1-A 的跨像素覆盖）：
   契约要点见 `build/logs/restir_pt/DEPTH3_CONTRACT.md`（若已被清理则按本文 §5 重建）：
   - reservoir append `rcPos/rcNormal/rcOutDir(ω2)/rcSuffixRad/rcMatIdx/rcFlags`，72→128 B；
   - initial 要存 x2 的 pos/normal/matIdx、ω2、Le(x3)、`pSource = p1·p2`；
   - 三种失败（被挡 / cos≤0 / 距离退化）一律 `w=0` 但**不跳过 merge**；
   - **支撑覆盖**：path tree 是有限条路径，缺支撑的症状是"收敛到偏暗的固定值"，与 1/√N 方差要分清。
3. **多跳夹具**：现有 analytic 夹具几何上没有间接（发光板 + 单接收面），depth3 的第二段永不触发，
   **不能用它当 depth3 的门**。已建 `resources/restir_pt_multibounce/`（1 盏 area 灯 40×40 + 挡板 + 墙，
   预期路径 camera→x1(floor)→x2(wall)→x3(light)），但**参考图未产出、灯功率断言未跑、未与 PT 对过** ——
   它是"可用的起点"，不是"已验证的夹具"。
4. 加 NEE 留到 depth3 之后，且 **MIS 权重自己写**，不要复用 `pathTracingCommon` / `pathTracingNEEShaders`
   （那边 depth1 缺 p_b 份额，且是公共文件不能改）。

---

## 6 从零复现基线

```powershell
# 构建
cmake --build C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\build --config Release --target FzbRenderer_nvvk

# 跑一次（M0 判定配置：关复用）
$env:RESTIR_PT_TEMPORAL_REUSE=0; $env:RESTIR_PT_SPATIAL_NEIGHBORS=0
$env:RESTIR_PT_SAVE_FRAME=4095;  $env:RESTIR_PT_DEBUG_DUMP=1
& _bin\Release\FzbRenderer_nvvk.exe 2> build\logs\stderr.txt
# 快照与 dump 落在 _bin\Release\restir_pt_snapshot.png / restir_pt_debug.txt

# 门（python 用 DSH 自带的那份）
python build\logs\restir_pt\m0_gates.py      # 闭式解 A1
python build\logs\restir_pt\m1b_gates.py     # B1/B2/B3
```

**删除产物后一定要重冻基线**：先跑一次记下 PNG 与 dump 的 SHA256，之后所有回归都对着新 SHA。
历史 SHA（**对应 `0e4bd9e` 的 build，仅供核对，文件已删**）：
- t0（关复用）PNG `36B221D8…02BFA14`
- t1（开复用）PNG `C627DD5A…48D3C8`
- t1 18 列 dump `3ECF196A…C9AEF3`

场景：`restir_gi2_analytic`，1280×720，`<renderer type="ReSTIR_PT">`（`rendererInfo.xml` 里
`maxDepth`/`useNEE` 是 `<renderer>` 的直接子节点、全局生效，切换渲染器时要一起改）。

---

## 7 已删除的产物

删除范围：`build/logs/restir_pt/**/*.png|*.txt`、`_bin/**/*.png|*.txt`。
**保留**：所有 `.md`、`.py`、`.ps1`；以及 `build/logs/restirpt_digest/`（13 份论文的抽取文本与页图，
文档大量引用，重抽一次要几小时）。**没有**删除任何源码或被 git 跟踪的文件。

重建方式：§6 的命令跑一遍即可（每个 4096 帧 run 约产 60 MB dump；不想占盘就 `DEBUG_DUMP=0`）。

---

## 8 成本纪律（这次的教训，按数据）

本地 DSH 用量记录显示：GI 三天（12-05~07）未缓存输入 14.18M、输出 10.30M；
PT 两天（12-08~09）只有 5.10M / 4.54M。**PT 的 token 更少，但"每单位进展"贵得多**——
两天只推进到 M1-B，而 GI 三天从空目录做到整套。

1. **一个里程碑换一个会话**。>50 轮的 15 个会话吃掉了全部未缓存输入的 54%（历史重发是平方增长）。
2. **子 agent 能复用就复用**：新开一个子 agent 的启动税 ≈ 110k 未缓存输入（要重读文档）。
3. **文档覆盖写，不要 append**：每轮新开的 `VERIFY/REVIEW/CONTRACT` 会被下一轮再读一次，二次收费。
4. **不要并行跑多个会话**：并行会让每步的上下文前缀不同，cache 命中率掉下来，单价涨 5–10 倍。
5. **判据写文件，汇报只回 PASS/FAIL + 一个数**（≤15 行）。

---

## 9 指针（不要整读）

| 找什么 | 去哪 |
|---|---|
| 里程碑门槛 M-1..M4 | `ReSTIR_PT_落地方案.md` §8（注意：M2 已并入 M1-A 的跨像素） |
| 参考与夹具体检 | 同上 §7（**veach-ajar 是单灯、ReSTIR_Test_Scene 灯坏了**） |
| 数据结构 / 估计器 / MIS / 判据细则 | `build/logs/restir_pt/SPEC_SUMMARY.md`（一页）→ 细节 grep `SPEC.md` |
| 每轮常驻背景 | `build/logs/restir_pt/BRIEF.md` |
| 历史决策 | `build/logs/restir_pt/M1A_DIAG.md`、`M1B_VERIFY.md`、`M0_CLOSURE_REPORT.md` |
| 论文 | `build/logs/restirpt_digest/doc01..doc13.txt`（已抽取，不要再抽） |

> ⚠️ `build/logs/restir_pt/` 下的 `.md/.py` 是**本地工作产物**（`build/` 被 gitignore，不进版本库）。
> 本文件 §2–§5 已经把**结论**抄全了；那些文件只是细节与脚本。若 `build/` 被清理，
> 本文件仍然够用，只是要重建门脚本（按 §6 的口径写，不难）。

---

## 10 六条"一次做对"（返工代价最大）

a. `set0` = 基类 staticDescPack（**不重建**）；`set1` = 本渲染器；`setLayoutCount = 2`。
b. `p_source` 是**立体角** pdf；发光体命中**不得**再乘 `cos/r²`。
c. canonical 的 `m_c` 用 `m_c(Y_c)`（不是 `1−Σm_j(Y_j)`）；canonical 的 `p̂←j(Y_c)` 也要过可见性。
d. 关掉复用时输出必须**逐字节**等于"只跑 initial+shade"。
e. 快照 `frameIndex == saveFrame + 1`；写 outImage 后、postProcess 前要有 image barrier。
f. **标量布局**（`GLSLForceScalarLayout=1`）：`float3` = 12 B，不要按 std430 补 padding；
   `CHECK_STRUCT_ALIGNMENT` = `sizeof % 8 == 0`，新字段一律 `static_assert(offsetof)`。
