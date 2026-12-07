# ReSTIR_GI2

**一句话现状**：每像素每帧 1 个 canonical 样本，方向由 **BSDF 采样**；reservoir 做时间复用（默认开）与空间复用
（**默认关**）。**只估计直接光**——不含漫反射互反射，默认也不做 NEE。

- 类型名 `ReSTIR_GI2`，继承 `PathTracingRenderer`
- 代码：`ReSTIR_GI2.h/.cpp`、`ReSTIR_GI2Shaderio.h`、`shaders/{common,initial,temporal,spatial,shade}.slang`、`shaders/createGBuffers.slang`
- 构建：`cmake --build build --config Release --target FzbRenderer_nvvk`；改 `.slang` 后**先删同名 `.spv`**

---

## 1. 默认配置

```xml
<sceneXML path = "veach-ajar" />
<renderer type = "ReSTIR_GI2">
    <neeAtX1 value="0"/> <zeroDeclaredEmitterHit value="1"/>
    <spp value="1"/> <maxFrames value="512"/> <mode value="1"/>
    <spatialNeighbors value="0"/> <spatialRadius value="20"/> <spatialVisibility value="1"/>
    <temporalJacobian value="1"/> <mCap value="20"/> <accumulate value="0"/>
</renderer>
```

**x2 的 radiance 四条规则**（`initialMain`）：NEE 光表内的 Area 光源且 `neeAtX1=1` → `0`（避免与 x1 NEE 重复计数）；
发光体（灯表内外）→ `material.emissive`；打空 → `RayMiss`；普通面 → **`0`**（不做间接光）。
`p̂ = luminance(radiance·bsdf·cos)`，四处消费者（候选权重 / 最终除法 / MIS 目标 / 拉回 `stored.pHat/J`）统一走 `giTargetFunction`。

**两个开关是正交的**：

| `neeAtX1` | 直接光来自 | 备注 |
|---|---|---|
| **0（默认）** | BSDF 采样命中发光体 | 规则 1 被短路 ⇒ `SceneInfo.lights` **不参与成像** |
| 1 | x1 的 NEE（辐射度 = `light.color*intensity`） | `zeroDeclaredEmitterHit` 只在这时才有意义 |

**已知特征（中性事实）**：默认 1 spp 预览明显更暗更噪（`veach-ajar` f31 `meanLum ≈48` vs NEE 路径 `≈105`），
**收敛值不受影响**。要平滑预览用 `RESTIR_GI2_NEE_X1=1`（NEE 路径 512 帧即收敛）。

**`accumulate` 与时间复用互斥**：`maxFrames > 1` 时 `preRender()` 会把 `accumulate` 强制改回 0
（`ReSTIR_GI2.cpp:900`，V8/D6）。想用帧平均必须 `<maxFrames value="1"/>` 并**重启**（`maxFrames` 无 env，是 init 时读的）。
当前 UI 是"点击后静默回滚"，属待修项（见 §6 U5）。

---

## 2. 正确性现状

全部 **4096 帧**、`mode=1`、对 `PT(useNEE=true, maxDepth=1)`（同跳数）：

| 配置 | 全局 `Σours/ΣPT` | 块中位数(16×16) |
|---|---|---|
| **默认 k=0** | **0.9921** | 0.9943 |
| k=1 | 1.0487 | 1.0631 |
| k=2 | 1.0858 | 1.1194 |
| k=3 | 1.1073 | 1.1519 |
| NEE 路径（`neeAtx1=1`） | 0.9951 | 1.0015 |

**头号自证**：两个**独立估计量**（BSDF 0.9921 vs NEE 0.9951）收敛到 **0.3%** 以内。两条路径的采样方式完全不同，
却不依赖任何外部渲染器约定地对上——比"对 PT 一致"更硬。

**两个口径不要混用**：

| 口径 | 配置 | 参照物 | 回答 |
|---|---|---|---|
| 正确性 | ≥4096 帧（或线性域 `TERM_STATS`/dump 的 `lr lg lb`） | PT，有真值 | 估计量对不对 |
| 回归哨兵 | 默认配置、固定 `SAVE_FRAME` | 上一版本 6 个 SHA，无真值 | 画风有没有漂 |

**`1 spp + 8bit tonemap` 的均值不能判对错**（凹映射 + 方差会系统性压低它）。

---

## 3. 唯一的未解问题：spatial 复用 `k>0` 的 **+12%**

**默认 `spatialNeighbors = 0` 就是为规避它**；显式开 `k>0` 时必须带着这条偏差报告。

- **事实**：`k3/k0 = +12.0%`（全局线性）/ **+16.8%**（块中位数）。**4096 → 16384 帧不衰减**（1.116 → 1.120）⇒ 不是收敛问题。
  逐像素 `k3/k0`：中位 **1.48**、p10 1.16、p90 1.77 ⇒ **被照亮表面普遍 ~1.5×**；直接可见发光板 ratio ≈1.0 且占能量大头，把全局稀释到 +8%。
- **已排除（实测，不是推理）**：`M` 取"有效源数"（方向相反）；除数域错误（`spatial.slang:365` 合并前已把 `pHat` 覆盖为当前域）；
  可见性（`vis=0` 无改善）；`J` 方向（`J_j` p50 = 0.9997）。
- **只能作废、不能算排除**：`p̂_j·W_j` 无界（邻域上界 ≈80，但疑似 `mCap` 副作用）；`m_c` 双算（与论文 **代数恒等**，该检查恒真）。
- **代码与论文逐字一致**：重采样权重 Eq.19 / MIS 分子分母 Eq.38 / 最终除法 Eq.22 ⇒ **不是公式选择问题**。
  空间复用按 GRIS §8.3 就是 Eq.38（defensive pairwise），**Talbot(Eq.36) 只用于时间复用**——别再"换 Talbot"。
- **首要嫌疑（未验证）**：`w_j = m_j·p̂_cur·W_j·J` 里的 `W_j = 1/p_source_邻居`，而 `m_j` 尺度不变，
  无法修正"两个接收点的采样 pdf 之比"（`ρ_j = p_source_c/p_source_j`，实测中位 ≈1.48）。
- **符号会翻转**：Phase 0（时间复用**开**、`p̂` 不含 cos）在 reservoir 项上是 **偏低 −23%**。引用必须带口径。

### 下一步（先做这两件，都不改代码）

**Step 1 — 建偏差归因阶梯**：补 `temporal on（maxFrames=512）` 这一行，凑成 2×4 表（`temporal off/on` × `k=0..3`），
全部 4096 帧，每格报**块中位数(写块大小) / 逐像素中位数 / 全局能量比**三个口径。
只有一个存在，才能把"temporal+M_cap 的偏差"与"spatial 的偏差"分开。

**Step 2 — 微测试 `w_j`**（用现有 40 列 dump，`maxFrames=1` 时所有候选 `M=1`、`m_c=1`）：
1. 断言 `W_j × p_source_j == 1`（`M=1` 时必须精确成立）。**不成立就是 bug**；成立则偏差只能来自 `ρ_j` 的期望。
2. 统计 `ρ_j` 与 `m_j` 的相关性（高 ρ 拿大 m ⇒ 选择偏向高 ρ）。
⚠ 不要再用 `Σm=1` 或 `m_c` 双算当判据，两者都是恒真。

---

## 4. 冻结基线

`veach-ajar`、1280×720、`J_t=1`、`k=0`（默认）、`VISIBILITY=1`、`ACCUMULATE=0`、`maxFrames=512`、
`SAVE_FRAME=1,2,3,7,31,32`、**`DEBUG_DUMP=0`**：

```
f1  6D8193947467685867F386F357CBE400E1633AC3B0DD284FC1F8F8C8D9514AFC
f2  2DC036C8A04D32BEFA74C14717E647B3BCF84156316A4F71F346F69724EB18FB
f3  9B4DAA48B28DBFC2B3EBB77AAC70D3B505F8D2F09D22AD3E469065C5D38009A4
f7  2E2581C01798E853D2B36A366D331D3EA7E8C5A3D521BFCF48FF234D204BBE1F
f31 C3BA0735E8FDD959E425F07A4BFC1DF227F39EDD6E20BFBD2317C0FA1B69A395
f32 069A0D631F49CA10733F593B63668FE0F1D4E34E0FE3650A024E2835E492DA0A
```

`meanLum` = 12.62 / 15.62 / 17.92 / 24.64 / 48.41 / 49.15。**六帧全在 burn-in 内** ⇒ 只作确定性门，
**不要拿 f31 当收敛值**（收敛值看 §2 的 4096 帧）。两次独立 run 逐字节相同。

> 生成/复核基线**只能**用 `DEBUG_DUMP=0` 的 run：开 dump 会差 **1 像素 × 1 LSB**（`meanLum` 相同，影响 3e-9）。

---

## 5. 护栏（每条都对应一次真实翻车）

1. **报"vs PT 的 X%"必须写清**：块大小 + 掩膜 + 是块中位数/逐像素中位数/均值比。
   同一张图三口径实测差 **8 个百分点**（0.9169 / 0.9875 / 0.9111）。本项目已因此产出过两次假结论（"k=0 低 8.3%"、"走 reservoir 丢 5.4% 能量"，均作废）。
2. **帧数分档**：BSDF 采样路径判正确性 **≥4096 帧**（或线性域）；NEE 路径 **512 帧够用**（实测 0.9950 vs 0.9951）。
   512 帧的 BSDF 读数只够判"没崩"。此前多次"12–15% 亏空"都是这条造成的。
3. **跨构建/跨渲染器比较必须同帧**：`veach-ajar` 逐帧波动 **0.7%**（f31 vs f511）。
4. **`PT_SAVE_FRAME=511` 才是"512 个样本"**（帧号 0..511）；写 `512` 是 513 个样本，参考图差 +3e-6。
5. **灯功率断言**：按 `instanceRef` 匹配 `<light>.emissive × intensity == <material>.emissive` 并打印三者。
   注意它**不保证场景没被整体缩放**；PT 参考图必须记录 provenance（`useNEE`、实际编译的 shader、灯/材质数值、帧数）。
6. **禁止动未提交的改动**：开工先 `git status --short`；不干净就停下、列文件名、等裁决。
   永不 `git checkout -- / git restore / git stash` 掉不属于本会话的改动。
7. 改 `.slang` 先删同名 `.spv`；每次跑完 grep `Error compiling` / `VUID`。

---

## 6. 待办（六条，按难易排序）

| # | 问题 | 关闭条件 |
|---|---|---|
| U1 | spatial `k>0` 的 +12% | §3 的 Step 1/2 归因后修；验收：`k=0/1/2/3` @4096 收敛值两两一致（块中位数 1.00±2%） |
| U2 | temporal `M_cap=20` 的偏差（未测） | 用 Step 1 的 `temporal on` 行与 `off` 行相减量化；≤2% 或记录为设计取舍 |
| U3 | 绝对标定未完成 | `resources/restir_gi2_analytic/` 只做过相对对照（1.5%）。要做闭式解标定，plane 尺寸/朝向与 `lookAt` 必须**从 dump 实测读取**，不能靠假设 |
| U4 | back side 拒绝覆盖不足 | 目前只在 `multilight` + `CAMERA_PAN=104` + `SAVE_FRAME=7` 上出现 21 次（0.009%），`STRIDE=2` 才看得到 |
| U5 | `accumulate` 点击静默回滚 | 改成 `BeginDisabled(maxFrames>1)` + 说明；或加 `RESTIR_GI2_MAX_FRAMES` |
| U6 | 1 spp 预览暗且噪 | 与"默认 NEE 关"一并形成书面取舍（已有逃生口 `NEE_X1=1`） |

**"任意场景与 PT 一致"的前提未解决**：PT 的 NEE 只采 `lights[0]`（`NEE_MAX_SAMPLE_NUM = 1`，
`pathTracingCommon.slang:18`），多灯场景的 PT 不是可信参考。建议方案 A（不动共享代码）：
一致性验证限定 1 盏声明灯场景，多灯用 `lightMask` 逐盏对比再加权叠加。

---

## 7. 环境变量（优先级 env > xml > 内置默认）

| 变量 | 说明 |
|---|---|
| `RESTIR_GI2_SAVE_FRAME` | 逗号列表，如 `1,2,3,7,31,32` → `restir_gi2_snapshot_f<N>.png` |
| `RESTIR_GI2_DEBUG_DUMP` + `_STRIDE` | dump 40 列文本：17 列基础量 + `matIdx/cosX1/depthX1` + 3 候选槽 × `(W_j,J_j,p̂_cur,p̂_←,m_j,visibility)` + `w_c/Σw_j` |
| `RESTIR_GI2_DUMP_ACCUM` | 1 = dump 的 `lr/lg/lb` 改为**累积（收敛）线性色** |
| `RESTIR_GI2_DUMP_AT_SAVE` | 1 = 只在 `<saveFrame>` 写 dump（4096 帧 run 用；否则 67→2.4 fps） |
| `RESTIR_GI2_NEE_X1` / `_ZERO_DECLARED_EMITTER_HIT` | §1 的两个开关 |
| `RESTIR_GI2_SPATIAL_NEIGHBORS` / `_VISIBILITY` | 空间复用 k / 可见性射线 |
| `RESTIR_GI2_MCAP` / `_TEMPORAL_JACOBIAN` | M 上限 / J_t 开关 |
| `RESTIR_GI2_ACCUMULATE` | 帧平均（受 §1 的互斥约束） |
| `RESTIR_GI2_TERM_STATS` | 逐像素写 `(direct, reservoir)`，CPU 每帧汇总；默认 0 时图逐字节不变 |
| `RESTIR_GI2_MIS_STATS` | 打印 `sumMSurviving` / `C_used/C_valid` / 近镜面守卫计数 |
| `RESTIR_GI2_AREA_SAMPLER` | 0=按 XML、1=强制均匀面积、2=强制立体角；两种采样器均值必须一致（pdf 自检门） |
| `RESTIR_GI2_SEED_BASE` / `_CAMERA_PAN(+_FRAMES)` / `_RESIZE_AT_FRAME(+_SIZE)` | 配对 seed / 脚本化平移 / 脚本化 resize |
| `RESTIR_GI2_DIRECT_ONLY` / `_LIGHT_MASK` | 调试：跳过 GI 项 / 只让指定位的灯参与 NEE |

**动态打开 `debugDump` / `saveFrame` 需要重启**：未开启时 debug buffer 只分配 1 元素占位（160 B，原 140.62 MiB 满尺寸）。

---

## 8. 参考

- 理论：`src/renderer/ReSTIRPT/资料/ReSTIR_PT_资料整理.md`（§8.3 空间=Eq38、时间=Eq36；§8.4 三个前提）
- 工程：`src/renderer/ReSTIRPT/资料/ReSTIR_工程落地指南.md`
- 实施手册（含重标定判据）：`src/renderer/ReSTIRPT/资料/ReSTIR_GI_多Agent实施手册.md`
