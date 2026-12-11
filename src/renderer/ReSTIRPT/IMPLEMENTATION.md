# ReSTIR PT（GRIS 版）实现说明

> **状态（2026-12-10，M3 交付）**：`initial` 重写为 **路径树 + NEE + 长度 RIS**；`temporal` 重写为 **D1 逆移位 + 硬编码空 reservoir 策略**（`MC_REVERSE` 默认 **1**）；`spatial` 的 `m_c(y_c)` pull 改用**邻居接收点的真实 BSDF**；`shade` 行为未动。**编译通过、16 帧 smoke 无 NaN/黑图、关复用 4096 帧锚点 `Σ/ΣE = 0.99997473`（仍在 [0.99,1.01]）**。
> 本轮**没有**做能量归因（不追 +2.2%）、没有跑 k 扫描/多 seed/A2/veach 门、没有用 PNG SHA 做回归。

---

## 1 怎么跑

```powershell
# 1) 构建（增量；不要 Rebuild）
cmake --build build --config Release --target FzbRenderer_nvvk

# 2) 关复用无偏锚点（temporal=0, spatial=0, 4096 帧，multibounce，对 d3 参考）
#    rendererInfo.xml: <renderer type="ReSTIR_PT">, <sceneXML path="restir_pt_multibounce">
$env:RESTIR_PT_SAVE_FRAME=4095; $env:RESTIR_PT_MAX_FRAMES=4096
$env:RESTIR_PT_TEMPORAL_REUSE=0; $env:RESTIR_PT_SPATIAL_NEIGHBORS=0
$env:RESTIR_PT_DEBUG_DUMP=1; $env:RESTIR_PT_EXIT_AFTER_SAVE=1
& _bin\Release\FzbRenderer_nvvk.exe 2> $env:TEMP\err.txt
# 期望：Σ/ΣE ∈ [0.99,1.01]（本轮 0.99997473）；stderr 无 Error compiling / VUID

# 3) 全开 smoke（temporal=1, spatial=4），16 帧
$env:RESTIR_PT_SAVE_FRAME=15; $env:RESTIR_PT_MAX_FRAMES=16
$env:RESTIR_PT_TEMPORAL_REUSE=1; $env:RESTIR_PT_SPATIAL_NEIGHBORS=4
```

**改 `rendererInfo.xml` 只能临时改 `type`/`sceneXML`/`maxDepth`/`useNEE` 四处，跑完必须恢复。**

---

## 2 Pass 结构与数据流

| pass | 入口 | 干什么 | 关键位置 |
|---|---|---|---|
| `initial` | `initialMain` | 每像素一条**路径树**：BSDF 链 + 每个顶点的 NEE；树内 RIS 选一条 | `shaders/ReSTIR_PT_initial.slang:97` |
| `temporal` | `temporalMain` | 用上一帧的 reservoir 与 canonical 做 Talbot merge（D1 逆移位） | `shaders/ReSTIR_PT_temporal.slang` |
| `spatial` | `spatialMain` | k 邻域 reconnection + Eq 38 defensive pairwise MIS | `shaders/ReSTIR_PT_spatial.slang` |
| `shade` | `shadeMain` | `color = f·W`（mode1）+ `1/(N+1)` 帧累积 | `shaders/ReSTIR_PT_shade.slang` |
| `createGBuffers` | — | 桩（PT 基类没有 velocity buffer） | `shaders/createGBuffers.slang` |

数据流（帧 n）：

```
initial → reservoirCur[A]  ──temporal──→ reservoirCur[A] ──spatial──→ reservoirCur[B] ──shade──→ outImage
                     ↑ (读 prev 帧的 B，prevViewProj 重投影)
```
- ping-pong 两个 parity set，按 `frameIndex & 1` 绑定；`set1 = {0 = TLAS, 1 = cur, 2 = prev, 3 = debug, 4 = neighborOffsets}`（`ReSTIR_PTShaderio.h`）。
- `temporalReuse=0` 时 temporal **不 dispatch**；`spatialNeighbors=0` 时 spatial **不 dispatch**（`ReSTIR_PT.cpp` 的 `spatialOn`）。

---

## 3 各 pass 的公式

### 3.1 `initial`：路径树 + NEE + 长度 RIS（`initial.slang:4-90` 有完整头注释）

- **长度语义**：`pathLen` = 相机之后的顶点数（1 = 相机直击发光体，2 = 直射，3 = 直射+1 弹射）。
- 每个 hop 在顶点 `cur` 做两件事，**固定 7 draw**：
  - (a) BSDF 继续：`sampleLobe_PT`(1) + `sampleBSDF_PT`(3) → 追一段；命中发光体 ⇒ 长度 `D = hop+1` 的候选（`tech=BSDF`）。
  - (b) NEE：`sampleLight0NEE`(3 = 1 reserved + 2 area) → 面积点 + 阴影线；可见 ⇒ 长度 `D = hop+1` 的候选（`tech=NEE`）。
- **目标与密度**：`pHat_i = luminance(f_i)`；`pSource_i` = **立体角**密度
  - BSDF 候选：`∏ p_bsdf`（**不乘 `cos/r²`**）
  - NEE 候选：`∏ p_bsdf · p_light_sa`，其中 `p_light_sa = p_area · r² / cos_light`（面积→立体角的 `dA/dω`）
- **技术 MIS（每段末端的平衡启发式）**：`m_BSDF = p_bsdf/(p_bsdf+p_light_sa)`、`m_NEE = 1−m_BSDF`，`f_i` 乘自己的 `m_i`。注意：**不是**按"本树 BSDF 是否碰巧命中"做门控（那会重复计能）。
- **树内 RIS**：不同长度属于不同的 `A^D` ⇒ 树内 `m_i = 1`（`资料整理` §9.3）⇒ `w_i = pHat_i/pSource_i`，蓄水池选一条，**恰好 1 draw**（数据无关）。
- **输出**（`initial.slang:437-460`）：`radiance/pHat/pSource` = **选中**那条；`weightSum = Σ_i w_i`（**RIS 归一化子**，`落地方案` §2.8: `W=Σw_i/p̂(ŷ)`）；`omega` = 首段方向；`pathFlags` = `tech | pathLen<<8 | hasSecond`；`rc*` 只在 `D=3` 且 "x2 非发光→x3 发光" 时写（x2 的 instance/prim/bary、`rcWi`=x2→灯、`rcRadiance`=Le(x3)、`rcSeed`）。

### 3.2 `temporal`：D1（`temporal.slang` 头注释 `:1-100`）

```
空源：previous.weightSum <= 0 || previous.pHat <= 0  ⇒ 不 merge（canonical 原样、M=1、不 carry、不加 M_prev）
c      = min(previous.M, mCap)
pC     = canonical.pHat
pPc    = p̂_prev(T^{-1}(y_c))        // 逆移位，见下
pP     = previous.pHat              // = p̂_prev(y_p)
pCur   = p̂_cur(y_p)                 // forward 重算（现有）
m_c    = pC / (pC + c*pPc)          // MC_REVERSE=1（默认，数学正确侧）
m_prev = c*pP / (pCur + c*pP)       // 各自在自己的 y 上（Eq 36）
wC     = m_c    * canonical.weightSum     // initial 的 Σw_i 口径
wPrev  = m_prev * pCur * W_prev           // W_prev = previous.weightSum/previous.pHat
weightSum = wC + wPrev ; 选择 1 draw ; M = min(1+previous.M, mCap) ; Finalize
```
**逆移位 `pPc`**（`temporal.slang:116-215`）：
- `prevPixel == 本像素`（且未被 fallback 改写）⇒ `pPc = pC`（**恒等 early-out**）。
- 否则用 `makeStaticPrimaryRayPT(prevPixel)` + `traceSurfacePT` 重建**源接收点**（`srcSurf`），然后：
  - `pathLen==2`：沿 `canonical.omega` 追，命中发光 ⇒ `f = bsdf(srcSurf)·cos·Le`，否则 `pPc=0`；
  - `RcHasSecond`（D=3）：`omega`→`x2'`（命中发光/miss ⇒ `pPc=0`）→ `canonical.rcWi`→`x3'`，命中发光 ⇒ `f = bsdf1*cos1*bsdf2*cos2*Le`；
  - `pathLen==1`（相机直击哨兵，`omega=0`）或 `pathLen>=4` ⇒ `pPc = 0`。
- **不消费 RNG**（只用存储方向 + 几何查询）。
- `RESTIR_PT_MC_REVERSE` 保留：`1`（默认）= `pC/(pC+c*pPc)`；`0` = 旧式 `1−mPrev`，只在 `p̂_prev(y_c)=p̂_cur(y_p)` 时精确（A/B 臂）。
- **B1 自检**保留：`expected = c/(1+c)`，仅在 premise `P_prev==P_cur` 且非 cross-pixel 时检查；`RESTIR_PT_MIS_FORCE != 0` 时关闭（C++ 打 `DISABLED`）。
- **文件头已声明**：时间复用 + M-cap 是**有偏设计**（GRIS §6.5）；正确性锚点 = 关时间复用 + 帧累积。

### 3.3 `spatial`：reconnection + Eq 38（`spatial.slang`）

```
k = pushConst.spatialNeighbors ; C = 1 + k ; 每 slot 即使被拒也占一位
gather: 邻居 nb = reservoirSrc[np] ; 需要 nb.pathFlags & RcHasSecond
        J = Eq52(y1, nb.hitPos, x2, n2)    // 带符号 cos 拒绝、比值取 abs
        d_min / alpha / V / J∈[Jmin,Jmax] 全判，失败 ⇒ rejected++（不跳过 merge）
        接受 ⇒ candJ/candPhat(=p̂_cur(y_j))/candPj(=nb.pHat)/candW(=nb.weightSum/nb.pHat)
m_j(y_j) = (k/C) * pjPull / (candPhat + k*pjPull) ,  pjPull = candPj / candJ
w_j      = m_j * candPhat * candW * candJ                       // Eq 19
m_c(y_c) = (1 + pullSum)/C ,  pullSum = (k-accepted) + Σ_accepted p_c/(p_c + k*pull)
pull     = phatPre / Jp ,  Jp = cT*dB2/(cB*dC2)
weightSum = m_c*canonical.weightSum + Σ w_j
```
**本轮的关键改动**：`phatPre` 的 BSDF/法线**用邻居接收点**（`spatial.slang:257-290`）：
`makeStaticPrimaryRayPT(np)` + `traceSurfacePT` 重建 `nbSurf`（**不消费 RNG**），`cos1Pre = dot(nbSurf.hitNormal, dirPre)`，`bsdf1Pre = getBSDF(nbSurf.material, ...)`。重建失败 ⇒ 该 slot `term = 1`（份额回 canonical）。
`spatialMis` 负控制保留：`5 = J:=1`、`6 = canonical only`、`1 = temporal 的 c/(1+c)`、`7 = 1/J`，**默认 0**。

### 3.4 `shade`

`mode1: color = r.radiance * (r.weightSum/r.pHat)`；`maxFrameCount>1 && frameIndex>0` 时 `lerp(old, color, 1/(frameIndex+1))`。**不额外加 directLight**（NEE 已在 initial 里）。`temporalReuse=0` 时这是无偏锚点。

---

## 4 RNG 契约（硬）

| 位置 | 每帧/每 hop 的 draw 数 | 说明 |
|---|---|---|
| `initial` 每 hop | **7** = 1(lobe) + 3(BSDF) + 3(NEE) | 失败也抽满；`rngOverflow/quotaOverflow` 必须为 0 |
| `initial` 树内 RIS | **1** | 无条件 |
| `temporal` | 1（替换选择）+ 每条候选 1（现有 `rand(randomSeed)`） | 逆移位**不抽** |
| `spatial` | 1（起点 offset）+ 每 accepted 候选 1（选择） | pull 重建**不抽** |

`outRes.rngState` = **所有 hop 跑完、树内 RIS 之前**的状态（`initial.slang:42-45` 有定义）；`initRandomSeed` = 路径根。

---

## 5 结构体与 dump

- `ReSTIR_PTShaderio.h`：`PTReservoir` 128 B、`PTDebugPixel` **232 B**、`ReSTIR_PTPushConstant` **112 B**（≤256 ✓），全部字段有 `static_assert(offsetof)`；`float3 = 12 B / 4 B 对齐`（`GLSLForceScalarLayout=1`）。
- dump = **33 列**（append-only，header 写 33）：

| col | 名称 | 含义 |
|---|---|---|
| 0-1 | x,y | 像素坐标 |
| 2-4 | hitPos | x1 |
| 5 | matIdx | x1 材质 |
| 6-8 | f | 选中样本的 `f`（含 `m_t`） |
| 9 | W | `weightSum/pHat` |
| 10 | pHat | `luminance(f)` |
| 11 | hitCount | 该像素累计命中发光体次数（诊断） |
| 12-14 | linearColor | **4096 帧累积线性图**（不是单帧！） |
| 15 | p_source | 选中样本的立体角生成密度 |
| 16 | m_prev | temporal 的 `m_prev`（save 帧） |
| 17 | accept | temporal 候选是否被接受（0/1） |
| 18 | hit2 | 该帧 canonical 是否有第二段（0/1） |
| 19 | J | spatial 选中候选的 `candJ`（0 = canonical） |
| 20 | \|omega\| | 存储方向的模长（应 ≈1） |
| 21 | m_c | temporal 的 `dbg.mC`（save 帧） |
| 22 | p_pc | temporal 的逆移位目标 `pPc` |
| 23-28 | wC, sumWj, Jsel, wSel, candPjSel, candWSel | spatial 的 weightSum 分解与选中候选因子 |
| 29-32 | mC_spatial, pullNonZero, accepted, pullSum | spatial 的 `m_c`、pull 非零计数、accepted 数、`pullSum` |

> **口径提醒**：`cols 12-14` 是 4096 帧累积图；其余列是 **save 帧快照**。两者**不能相加**比较（`VERIFY_S0_6.md` §1.1）。

---

## 6 参考锚点

| 场景 | 配置 | 期望 |
|---|---|---|
| analytic 直射 | `restir_gi2_analytic`，`temporal=0, spatial=0`，4096 帧 | `Σ/ΣE ≈ 0.9997`（M0 冻结） |
| multibounce | `restir_pt_multibounce`，同上，对 `build/logs/restir_pt/s0/pt_reference_multibounce_bsdf-d3.txt` | **本轮 0.99997473**，块中位 1.000507 |

参考图（M0 冻结，**不要动**）：`build/logs/restir_pt/pt_reference_{analytic_bsdf-d2, veachajar_bsdf-d3, veachajar_bsdf-d4}.*`，以及本轮新增的 `s0/pt_reference_multibounce_bsdf-d3.*`。
生成参考的硬规则：`PathTracing` + `useNEE=false` + `maxDepth=3` + `PT_SAVE_FRAME`（4095 或 16383）+ `PT_SAVE_LINEAR=1`，跑前过 `tools/check_ref_config.ps1`。

---

## 7 TODO(debug) 清单（按"影响正确性 > 影响性能"排序）

> 每条：现象 / 怀疑点 / 依据 / 先查什么。**本轮不做任何能量补偿**，下面全是"可能不对、需要人判断"的地方。

### T1 `pPc` 不含技术 MIS 因子（影响 `m_c`）
- **现象**：`m_c = pC/(pC+c*pPc)` 里的 `pPc` 是"逆移位后的**裸 target**"，没有乘 `m_t`；而 `pC`/`pHat` 是**含 `m_t`** 的。NEE 主导的像素上 `m_c` 会偏保守（偏大或偏小取决于 `m_t`）。
- **依据**：`temporal.slang:44-70`、`initial.slang` 的 `m_t` 分支（`m_BSDF=p_bsdf/(p_bsdf+p_light_sa)`）。
- **先查**：NEE-only 场景下 4096 帧的 `Σ/ΣE` 与 `col21/col22` 的分布；若要精确，逆移位需要同时重算 `p_light_sa`（同一灯点可算）与 `p_bsdf`（未存，需加字段）。

### T2 `D >= 4` 的时间复用在当前实现中被关闭
- **现象**：`pathLen >= 4` 时 `pPc = 0` ⇒ `m_c = 1`，逆移位被**静默关闭**；这些样本在 temporal 里只当 canonical 用。
- **理论**：D≥4 **可以**复用——在 `k` 处存**整个 suffix** 的入射辐亮度 `L_k`（不是最后一段 `Le`），suffix 在 base/offset 间不变时直接复用 `(ω_k, L_k)`；只有 temporal 跨帧且 suffix 在移动实例上才用 `suffixSeed` 重放。同帧 spatial 永远复用，不受 `DYNAMIC` 影响。当前的“不能复用”是 initial 只存了 `Le` 的实现限制，不是理论限制。
- **依据**：`temporal.slang:56-61,213-215`；`ReSTIR_PTShaderio.h` 的 `RcHasSecond` 只覆盖 `D=3`。
- **先查**：`pathFlags` 的 `pathLen` 直方图（dump 没有这一列，需要临时加）。当前默认 `maxPathLength=3` ⇒ 只有 D=2/3，**默认可达路径都在覆盖内**。

### T3 temporal 选中候选时未搬 `pathFlags`/`rc*`
- **现象**：`候选被选中` 时只搬 `radiance/pHat/omega/pSource`，`pathFlags` 与 `rc*` 仍是 canonical 的；spatial 随后读 `nb.pathFlags & RcHasSecond` 与 `nb.rc*`，可能与样本的 `omega` **不配对**。
- **依据**：`temporal.slang` 的替换分支（搜 `merged.radiance = candidateSample.radiance`）。
- **先查**：`col18 (hit2)` 与 `col19 (J)` 的交叉；再查 spatial 的 `rcInstanceID/rcBary` 重建是否与 `omega` 一致。

### T4 `MC_REVERSE=0` 的 A/B 臂语义已变
- **现象**：`m_c = 1−mPrev`、`mPrev = c*pP/(pCur+c*pP)`；当候选无效（`pP=0`）时 `mPrev=0 ⇒ m_c=1`，但 `wPrev=0` ⇒ 整帧只剩 `wC`，若 `wC` 也为 0 则整帧被 Finalize 清空。旧臂在新 initial 下会明显偏暗。
- **依据**：`temporal.slang` 的 `mPrev/mC` 分支。
- **先查**：该臂 4096 帧的 `Σ/ΣE`（预计 <1）。**默认已是 1，不要为了让它"看起来对"改公式。**

### T5 spatial pull 失败复用 `rejNoSuffix` 计数
- **现象**：邻居接收点重建失败也计入 `rejNoSuffix`，`VERIFY_S0.md` 的负控制计数会被抬高（负控制的"应当恰好 = k×帧数×有色像素"不再严格等于）。
- **依据**：`spatial.slang:263-266`。
- **先查**：负控制的 `rejNoSuffix` 增量是否恰等于 pull 失败数。

### T6 `emptySkip` 字段已无消费者
- **现象**：空 reservoir 策略改成**硬编码**（`temporal.slang:33-40`），`RESTIR_PT_EMPTY_SKIP` 不再影响任何东西；push constant 的 `emptySkip` 槽位仍占 4 B（不能删，会改 `sizeof`）。
- **依据**：`ReSTIR_PTShaderio.h` 的 push constant、`ReSTIR_PT.cpp` 的 env 读取。
- **先查**：无（只是别再拿它做 A/B）。

### T7 `initial` 的 S1b-1 replay 自检已失效
- **现象**：`replayPath_PT` 只重放**纯 BSDF** 流（每 hop 4 draw），而新 `initial` 是每 hop **7 draw** 的交错流 ⇒ `RESTIR_PT_REPLAY_CHECK=1` 时的 R2/R1 自检不再有意义（默认 0，不影响生产）。
- **依据**：`ReSTIR_PT_common.slang` 的 `replayPath_PT`、`initial.slang` 的 replay 块。
- **先查**：要么把 replay 改成重放整棵树（大改），要么删掉这个 self-check。

### T8 NEE 只采 `light[0]`、均匀面积
- **现象**：`sampleLight0NEE` 只对 `light[0]` 均匀面积采样，忽略 `SphericalRectangleSample` 与多灯（`NEE_MAX_SAMPLE_NUM=1` 的公共限制）。无偏但方差偏高，多灯场景会漏灯。
- **依据**：`initial.slang:285`、`pathTracingCommon.slang` 的 `NEE_MAX_SAMPLE_NUM`。
- **先查**：`numLights > 1` 的场景下暗部是否偏暗（本轮夹具 `numLights=1`）。

### T9 体积/环境光未支持
- 无 environment / sky term（miss 记 0）、无介质。与 M0 一致。

### T10 NEE 最后顶点的 J / 测度
- **两种等价写法**：面积测度（`pSource=p_A`、`target=f·G·Le`、**J=1**）或立体角测度（`pSource=pLightSa`、`target=f·Le`、**J=Eq52**）；**J 与 target/`pSource` 必须同测度**，不能混。
- **当前实现**：选立体角 + Eq52；4096 self-pixel `Σ/Σref=0.9996`、跨像素 1.0045；**不要**再把 NEE 强行改成 J=1（会差 `G`）。
- **不要用 `rcJ` 当 J**：它是 Eq 6.15 的 `cos/‖x_k−x_{k−1}‖²` 分量，不是完整 J。

### T11 spatial k>0 的已知偏差（未收口，2026-12-11 决定停）
- **现象**：`temporal=0`，k=1/2/4 对 d3 参考 = **+0.83/+1.57/+2.46%**（T1 后 k=4 **+1.98%**）；块中位 k=4 +1.1%；无 firefly；不是噪声。
- **已排除**：候选 `w_j` 的输入 oracle 全过（`candPj`、`pjPull=candPj/J`、`mJ` 用 `k`、`wSel`、`candPhat` 含 m_t、`candW=weightSum/pHat`）；J 方向、k/C、T1 都不是根因。
- **剩余**：`m_c=1` 占 98.78%（`pull>0` 仅 1.22%），`Σw_j` 加在 canonical 全份额上；剩余在 Eq38 的**支撑/记账**（或邻居 tree W 的多候选复用）。
- **决策**：停止追；默认 `spatialNeighbors=0`；参考/默认图用 k=0；**不宣称 spatial 无偏**；不要为这 2% 改 Eq38 公式。
- **T1 状态**：`SPATIAL_TECH_MIS` 补 m_t 是真缺陷，但默认 0（只削 0.48pp）；不要宣称已修。

### T12 4096 帧不可位复现
- **现象**：同一二进制连跑两次 k=0，PNG 不同、`hitCount` 24 px ±1、单像素 maxabs 1.1e-3；能量在 1e-8 量级稳定。
- **规则**：逐字节只对 16 帧/固定 seed；4096 只报统计（`Σ/Σref`、块中位），不要用 4096 PNG 做逐字节判据。

---

## 8 已知偏差（不是 bug，是设计/近似）

1. **时间复用 + M-cap 是有偏设计**（GRIS §6.5）：正确性只用"关时间复用 + 帧累积"锚点判。
2. **spatial 的 `m_c(y_c)` pull**：现在用邻居真实 BSDF（本轮修好），但**邻居的 `x2/null` 仍从 canonical 的 `rc*` 重建**，跨像素的支撑判断仍是近似的（`VERIFY_S0_6` §3 实测 `pullNonZero>0` 只占 accepted 像素的 1.27%）。
3. **hybrid shift 已实现**：前缀 replay + 唯一重连 + 静态 suffix 复用 `(ω_k,L_k)`；dynamic 分支用 PSS replay；D≥3 且无可连 BSDF 顶点时仍走 direction-identity fallback（`J=1`，合法；k=D 光源端点未做）。
4. **spatial k>0 的已知偏差**：k=1/2/4 = +0.83/+1.57/+2.46%（T1 后 k=4 +1.98%）；输入 oracle 全过，剩余在 Eq38 支撑/记账；**2026-12-11 决定停止追**，默认 `spatialNeighbors=0`，参考用 k=0；详见 T11。
5. **4096 帧不可位复现**：逐字节只对 16 帧/固定 seed；4096 只报统计；详见 T12。

---

## 9 本轮验收记录

| 项 | 结果 |
|---|---|
| `cmake --build … --target FzbRenderer_nvvk` | **exit 0**（仅历史 C4828/LNK4098） |
| `slangc` 逐 shader（initial/temporal/spatial） | 全 **exit 0** |
| 16 帧 smoke（multibounce，`temporal=1, spatial=4`） | finite=True、nan/inf=0、`linearColor>0` 56.83%、`[SlangCompile]`×6、**无 `Error compiling`/`VUID`**；`m_prev selfcheck violations=0`、`max\|diff\|=3.28e-7`；`s0a quota fails: rngOverflow=0 quotaOverflow=0` |
| 16 帧 smoke（`temporal=0, spatial=0`） | 同上，`linearColor>0` 56.91% |
| **4096 帧关复用锚点** | **`Σ/ΣE = 0.99997473`**，16×16 块中位 **1.000507**（n=2053），逐像素中位 1.000219 |
| 空 reservoir 率（诊断） | `pHat>0` 的像素从 M0 的 37395 升到 **502768**（NEE 让绝大多数像素有样本） |
| smoke 产物 | `build/logs/restir_pt/impl_smoke_on.png`、`impl_smoke_off.png`、`impl_anchor_off_4096.png`（tonemap，仅作"没崩"） |
| `rendererInfo.xml` | 进入/退出同一 SHA `687B6B37…89C98D0E` |
