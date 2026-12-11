# ReSTIR PT 特性清单（hybrid / D≥4 / dynamic / visibility reuse）

> **状态（2026-12-10，本轮）**
>
> | 特性 | 状态 | 开关（默认 0） | 一句话 |
> |---|---|---|---|
> | **hybrid shift** | **已实现，已知偏差** | `RESTIR_PT_HYBRID` | temporal/spatial 都接上了 `evalPathTarget`；**静态分支目前偏暗 3.0×**，根因是 `J` 缺 pdf 比（见 TODO-1） |
> | **D≥4 复用** | **已实现** | 同上（`hybrid=1`） | 存 `L_k`（整个 suffix 的入射辐亮度）⇒ 长度不再限制复用；`maxPathLength=4` 自检 `D4 checks=133337 violations=0` |
> | **动态 velocity** | **未实现** | `RESTIR_PT_HYBRID_DYNAMIC`（只有 suffix replay 那半） | 没有 velocity buffer / 上一帧 TLAS；`dynamic=1` 只把 suffix 用 `suffixSeed` 重放，顶点仍按**本帧** TLAS 重建 ⇒ 移动几何下是有偏近似 |
> | **可见性复用** | **未实现** | （无开关） | `vis` 字段已预留，没有缓存/跳过阴影线的代码 |
>
> 本轮验收：build exit 0；三组 16 帧 smoke 全 finite / 无 NaN / 无编译错误；**关复用 4096 锚点 `Σ/ΣE = 0.99997473`**（与上一轮逐位相同）。**hybrid=0 的 16 帧 dump 与本轮改动前逐字节相同**（`1081C06D…`）。

---

## 1 数据布局（P0，已落地）

`PTReservoir` **128 → 168 B**，原有字段偏移**一个未动**（append-only）。新增（`ReSTIR_PTShaderio.h`，逐字段 `static_assert(offsetof)`）：

| off | 字段 | 含义 |
|---|---|---|
| 128 | `rcNormal` (float3) | 重连顶点 `x_k` 的几何法线 |
| 140 | `rcMatIdx` | `x_k` 材质 |
| 144 | `rcLobeKm1` | `x_{k-1}` 上被采样的 lobe |
| 148 | `rcLobeK` | `x_k` 上被采样的 lobe |
| 152 | `rcJ` | 基路径一侧预计算的 J 项（Eq 6.15 几何部分：`cosθ^x_k / ‖x_k−x_{k-1}‖²`） |
| 156 | `suffixSeed` | 从 `x_k` 重放 suffix 的 RNG state（**只给动态**） |
| 160 | `vis` | 可见性缓存位（预留，未接） |
| 164 | `rcLightPdf` | 被拷贝那一段的 light pdf（`m_t` 重算用；占掉原计划的 `pad_`，仍是 168 B） |

**语义变更**（重要）：
- `rcWi` = **`ω_k`** = `x_k → x_{k+1}` 的方向。
- `rcRadiance` = **`L_k`** = **整个 suffix 在 `x_k` 的入射辐亮度**（含 suffix 各段的 `f·cos/p` 因子、最后乘 `Le`、含该段的 `m_t`）——**不再是"最后一段的 `Le`"**。两种情形（`initial.slang:398-410`）：
  - `x_{k+1}` 就是光顶点 ⇒ `L_k = Le`；
  - `x_k` 之后还有 BSDF 顶点 ⇒ `L_k = Π_{i>k}(f_s cos/p) · Le · m_t(last)`（`suffixThr` 在到达 `x_{k+1}` 时重置为 1，所以 `x_k` 段不重复计）。
- `pathFlags` 的 `rcId`（bits 12-19）= **k**，`0xFF` = 不可连（**显式写入**；旧代码留 0 会被读成 k=0）。`RcHasSecond` 只在 `rcId != 0xFF` 时置位，仅供旧读者。
- `PTDebugPixel` 232 → **256 B**（+4 个 log-only 自检计数器，**dump 仍 33 列**，脚本未改）；push constant 112 → **128 B**（`targetSelfcheck`/`padTarget`/`hybridShift`/`hybridDynamic`）。

---

## 2 统一 target helper（P0.5，已落地）

`ReSTIR_PT_common.slang:1045`
```slang
struct PTPathEval { float3 f; float pHat; float pSource; bool valid; };
PTPathEval evalPathTarget(CallablePayload receiver, const PTReservoir base, uint maxPathLength,
                          bool allowSuffixReplay = false);
```
- 返回 `f/pSource == F(Y)`（**贡献**，不是裸 `p̂`）；`pHat = luminancePT(f)`。
- `allowSuffixReplay == false`（**spatial 恒传 false**）→ `evalPathTargetStatic`（`:606`）：
  1. **前缀 replay** hops 1..k−2（`base.initRandomSeed`，PSS ⇒ `J_prefix = 1`，每 hop 固定 7 draw，**不消费全局 RNG**）；
  2. **重连**：`y_k := x_k`（`reconstructVertexPosition` `:137`，与 trace 同算术序）；判 `d_min`（两侧）、`isDeltaMaterial`、`visibleSegmentPT`（`:219`）；
  3. `y_k` 段用**拷贝的** `ω_k` 重算 `f_s/cos/p`，按 `tech` 取 p（BSDF pdf 或 `base.rcLightPdf`）并乘 `m_t`；
  4. 乘存储的 **`L_k`**（**不 replay suffix**）。
- `allowSuffixReplay == true` → `evalPathTargetByReplay`（`:840`）：整条重放（动态分支 + 自检参照）。
- `light0SolidAnglePdf`（`:410`）与 `initial` 的 NEE pdf **同源**；`sampleLobe_PT`（`:296`）现在返回 lobe 索引（**当前恒 0**，见 TODO-4）。

**自检**（`RESTIR_PT_TARGET_SELFCHECK=1`，默认 0）：对同一接收点重放一次，比较 `f/pSource`；另有"静态复用 vs 整条重放"的守恒自检。
实测：`checks=618850 violations=0`；`maxPathLength=4` 时 `checks=716041 violations=0`（`D3 582704/0 | D4 133337/0`）。

---

## 3 hybrid shift（P1.5/P2，已接）

### 3.1 开关
| env | 字段 | 默认 | 作用域 |
|---|---|---|---|
| `RESTIR_PT_HYBRID` | `pc.hybridShift`（`ReSTIR_PTShaderio.h:324`） | 0 | temporal + spatial |
| `RESTIR_PT_HYBRID_DYNAMIC` | `pc.hybridDynamic`（`:326`） | 0 | **只有 temporal**；`spatial.slang` 里零引用 |

`ReSTIR_PT.h:113/116`（默认 0）、`ReSTIR_PT.cpp:121-122`（env）、`:167`（启动日志）、`:1050-1051`（push 填充）。

### 3.2 公式（`资料/RESTIR_PT_资料整理.md` §9.10 L2155）
```
F(Y) = β · m_t(ω^y_k) · [f_s,ω^y_{k-1}(y_k) / p_ω^y_{k-1}(y_k)] · [f_s,ω^y_k(y_{k+1}) / p_ω^y_k(y_{k+1})] · L
```
静态场景下第二个分式与 `L` 合并成预存的 **`L_k`**（`§9.10 L2164`），所以只剩 `β · m_t · [f_s/p at y_k] · L_k`。

### 3.3 temporal（`shaders/ReSTIR_PT_temporal.slang`）
- 入口 `:575`；`evalPathTarget` 调用 `:252`，按 `pushConst.hybridDynamic` 选 `static / dynamic`（`:253`）。
- `pPc` 走对称调用（`:528/:533` → `:283`）——**不是** hybrid `T` 的真逆，见 TODO-3。
- `wPrev *= J` 在 `:796`；T3 的字段搬运在 `:861`（选中候选时搬 `pathFlags/rc*/rcNormal/rcMatIdx/rcLobe*/rcJ/suffixSeed/vis`）。
- **`hybrid=0` 走旧代码原封不动**（逐字节验证过）。

### 3.4 spatial（`shaders/ReSTIR_PT_spatial.slang`）
- 入口 `:132`；`evalPathTarget(surface, nb, maxPathLength, /*allowSuffixReplay=*/false)` `:209`；`J` 用 `eq52Jacobian` `:174`。
- `candPhat = ev.pHat`、`candW = nb.weightSum/nb.pHat`、`pjPull = candPj/J`、`mJ = (k/C)·pjPull/(candPhat + k·pjPull)`、`w = mJ·candPhat·candW·J`（**Eq 19，未改**）。
- `m_c(y_c)` 的 pull 仍是"邻居真实 BSDF"（上一轮的实现），未动。

### 3.5 实测（16 帧，multibounce）
| 组 | `linearColor` 总量 | 相对 legacy | finite |
|---|---|---|---|
| `hybrid=0`（legacy） | 967342 | 1.000 | ✓ |
| `hybrid=1, dynamic=0` | **326533** | **0.338（偏暗 3.0×）** | ✓ |
| `hybrid=1, dynamic=1` | 885844 | 0.916（偏暗 8%） | ✓ |

三组的 `frac(linearColor>0)` 都 ≈ 0.568（形状没坏，只有量级差）。**偏暗的根因见 TODO-1（J 缺 pdf 比）**。

---

## 4 四组 smoke 怎么跑

```powershell
# xml: <renderer type="ReSTIR_PT">, <sceneXML path="restir_pt_multibounce">
$env:RESTIR_PT_SAVE_FRAME=15; $env:RESTIR_PT_MAX_FRAMES=16
$env:RESTIR_PT_TEMPORAL_REUSE=1; $env:RESTIR_PT_SPATIAL_NEIGHBORS=4
$env:RESTIR_PT_DEBUG_DUMP=1; $env:RESTIR_PT_EXIT_AFTER_SAVE=1

# 组 1（旧路径）：hybrid=0, dynamic=0
# 组 2：hybrid=1, dynamic=0
# 组 3：hybrid=1, dynamic=1
# 组 4（可见性复用）：**尚不可跑**，开关未实现（见 §5）
& _bin\Release\FzbRenderer_nvvk.exe 2> $env:TEMP\err.txt
```
产物：`build/logs/restir_pt/feat_smoke_{legacy,hybrid,hybrid_dyn}.png`。

---

## 5 未实现（本轮明确不做）

1. **动态 velocity buffer（P3）**：没有 `createGBuffers` 光栅 pass、没有 velocity 图、没有 `vpMatrix_lastFrame / tansfromMatrix_lastFrame` 的 push constant。`temporal` 仍只用 `prevViewProjMatrix` 求 `prevPixel`。
   - 要接的话：把 `ReSTIRGI2/shaders/createGBuffers.slang` 搬成 `ReSTIRPT/shaders/createGBuffers.slang`（当前是桩），在 `preRender` 里 initial 之前 dispatch，`SceneInfo` 用 `cameraInfo_lastFrame`，`temporal.slang` 的 `prevPixel` 优先用 velocity、失效回退 `prevViewProj`。
2. **上一帧 TLAS**：`RayTracingManager` 没有现成的上一帧 AS ⇒ `dynamic=1` 的 suffix replay 仍在**本帧几何**上追。**移动几何下 previous path 的顶点会用错几何，是有偏近似**（`TODO(dynamic-as)`）。
3. **可见性复用（P4）**：`vis` 字段已预留但没有读写；没有 `RESTIR_PT_VISIBILITY_REUSE` 开关。任何可见性复用都会引入偏差（Course S8 p.47），接的时候默认必须是 0 且只作性能选项。
4. **hybrid 的 lobe 拷贝**：`sampleLobe_PT` 恒返回 0，`rcLobeK/rcLobeKm1` 全 0 ⇒ "拷贝 `ℓ_{k-1}`、不存在则失败"（CN Eq 6.12 后一段）目前是空转。
5. **Eq 6.7 的 `α_min`**：用 `isDeltaMaterial` 作粗代理（`common.slang:747` 谓词），没有 per-lobe roughness。

---

## 6 TODO(debug)（按影响排序）

### TODO-1（正确性，最高）**[已由 §3.6 判定]** `J` 不是 3× 的原因；真因是 D=2 无 carry + `rcJ` 量纲错
- **现象**：`hybrid=1, dynamic=0` 的 `Σ` 是 legacy 的 0.338；`dynamic=1` 是 0.916。
- **怀疑点**：`rcJ` 现在只存 Eq 6.15 的**几何项** `cosθ^x_k / ‖x_k−x_{k-1}‖²`（量纲 1/m²），而 PSS 的完整 J 是
  `J = J_reconnect × (p^y_{k-1}/p^x_{k-1}) × (p^y_k/p^x_k)`（CN Eq 6.16–6.18）。**pdf 比这一半没有数据**（reservoir 只存乘积 `pSource`，没有逐段 pdf）。
- **依据**：`temporal.slang:233`（J 计算）、`spatial.slang:191`、`ReSTIR_PTShaderio.h:150-160`（只存 pSource 乘积）。
- **现状的权宜**：`temporal.slang:257` 有一个 `[JMin, JMax]` **拒绝窗**（拒绝、不 clamp）。**这是占位闸，不是修法**：它把 13k 个 merge 像素之外的候选全拒了，所以偏暗。**不要靠调窗宽去凑能量。**
- **先查**：dump 的 `col9 (W)` / `col19 (J)` 分布；给 `PTReservoir` 加"每跳 pdf 积"（或在 `rcCached` 里存 `p^x_{k-1}, p^y_{k-1}, p^x_k, p^y_k` 四个数）后再算完整 J。

### TODO-2（正确性）`pPc` 不是 hybrid `T` 的真逆
- **现象**：temporal 的 `m_c` 用 `evalPathTarget(canonical → 上一帧域)` 的对称调用（`temporal.slang:528/:533`），但 hybrid 的移位映射不是自逆的。`m_c` 可能偏保守。
- **依据**：`temporal.slang:265`、`:528`。
- **先查**：`col21/col22` 分布 + `RESTIR_PT_TARGET_SELFCHECK=1`。

### TODO-3（正确性）`D=2`（`rcId=0xFF`）在静态 hybrid 下 `w_prev=0`
- **现象**：`evalPathTarget` 对 `rcId=0xFF` 返回 `invalid` ⇒ `w_prev=0`（`dynamic=1` 的 replay 分支可覆盖）。这解释了 `dynamic=0` 比 `dynamic=1` 更暗的一部分。
- **依据**：`initial.slang:289`（D=2 不写 rc）、`temporal.slang` 的 `!valid ⇒ w=0`。
- **先查**：`pathFlags` 的 `rcId` 直方图（dump 无此列）。**不要**为了"看起来对"给 D=2 加回退——D=2 没有可连顶点，按契约就是 `w=0`。

### TODO-4（正确性）lobe 标签空转
`sampleLobe_PT`（`common.slang:296`）恒返回 0 ⇒ "重连必须拷贝 `ℓ_{k-1}`，否则 shift 失败"（CN Eq 6.12）未实现。多 lobe 材质下 hybrid 的合法性判据不完整。

### TODO-5（正确性）粗糙度条件用 `isDeltaMaterial` 代理
CN Eq 6.7 的 `α_min`（`min(α_{x_{k-1}}, α_{y_{k-1}}, α_{x_k}) ≥ α_min`）没有 per-lobe roughness。光滑非 delta 材质可能被错误接受。

### TODO-6（正确性）`spatial` 的 J 用 `eq52Jacobian` 而非 `nb.rcJ`
k=2 时二者几何项一致（FD 验证过），k≥3 直接拒绝（`maxPathLength=3` 时不可达）。等 TODO-1 修好后统一成一个。

### TODO-7（偏差）`dynamic=1` 是 `TODO(dynamic-as)`
suffix replay 仍在**本帧** TLAS 上追（没有上一帧 AS）。移动几何下有偏。

### TODO-8（一致性）`pSource` 未按 J 调整
`temporal.slang:791` 有 TODO：替换候选时 `pSource` 没有除以 J。temporal=0 时不触发（锚点不受影响），但 temporal-on 的 `pSource` 语义可能与 `spatial` 的 `pSource/J` 约定不一致。

### TODO-9（工程）两处 Finalize 追加了 `!isfinite`
`temporal.slang:890`、`spatial.slang:480` —— 防止 inf 进 dump。`hybrid=0` 逐字节不变 ⇒ 该分支在旧路径上永不触发。

---

## 7 验收记录（本轮）

| 项 | 结果 |
|---|---|
| `cmake --build … --target FzbRenderer_nvvk` | **exit 0** |
| `slangc` initial/temporal/spatial/shade/createGBuffers | 全 **exit 0** |
| 16 帧 `hybrid=0` | finite、nan/inf=0、`frac>0=0.5683`、`Σ=967342`、`[SlangCompile]`×6、0 `Error compiling`/`VUID`、`rngOverflow=0 quotaOverflow=0` |
| 16 帧 `hybrid=1, dynamic=0` | 同上，`Σ=326533`、`pHat>0=507512` |
| 16 帧 `hybrid=1, dynamic=1` | 同上，`Σ=885844`、`pHat>0=520898` |
| **4096 帧关复用锚点** | **`Σ/ΣE = 0.99997473`**，块中位 **1.000507**（n=2053） |
| `hybrid=0` 的 16 帧 dump | 与本轮改动前**逐字节相同**（`1081C06D…`） |
| `rendererInfo.xml` | 进入/退出同一 SHA `687B6B37…89C98D0E` |
| `RESTIR_PT_TARGET_SELFCHECK=1`（16 帧） | `checks=618850 violations=0`；`maxPathLength=4` 下 `D4 checks=133337 violations=0` |

---

## 3.6 J 的参数化判定（2026-12-11 实测，推翻了"3× = J 错"的假设）

**结论：静态分支确实是路径空间 ⇒ 公式该用 Eq 52；但 3× 不是 J 造成的。**

### 3.6.1 三个重连顶点材质类的 J 对照（4096 帧，`hybrid=1, dyn=0`，dump 的 `col33-36`）

| 类（`rcMatIdx`） | n | 代码 `J = previous.rcJ` | **Eq 52 的 J** | J_code 落进 `[0.5,2]` 的比例 |
|---|---|---|---|---|
| 1 = Floor | 50001 | med **1.143**（0.00057 … 1780） | med **1.000000**（0.999153 … 1.000164） | 65.2% |
| 2 = Wall | 23876 | med **1.065**（0.0016 … 1511） | med **1.000000**（0.999738 … 1.000608） | 52.1% |
| 3 = Baffle | 648 | med **0.0364**（0.0023 … 0.078） | med **1.000000**（0.999997 … 1.000001） | **0%** |

- **`J_eq52 ≡ 1`**：这是静态、静态相机、自像素夹具 ⇒ 基准路径与 offset 路径重合（`y_k=x_k`、`y_{k-1}=x_{k-1}`），Eq 52 的 cos 比与距离比都恒为 1。所以**本夹具上 Eq 52 没有判别力**，不能靠它解释 3×。
- **`rcJ` 不是 Eq 52**：它是 Eq 6.15 的基路径几何项 `cosθ^x_k/‖x_k−x_{k−1}‖²`，**量纲 1/m²**，跨 6 个数量级（0.0006 … 1780）。拿它当 shift Jacobian 是**量纲错误**，而且它把 35%–100% 的真重连候选踢出 `[0.5,2]` 窗。
- `JpssDbg = -1`（**不可得**）：reservoir 只存 `pSource` 乘积，没有 base 的逐段 pdf，无法算 `p^y/p^x` 比值。

### 3.6.2 换成 Eq 52 后能量反而更暗 ⇒ 3× 不在 J

| 臂（4096 帧，`temporal=1, spatial=0`，multibounce） | `Σ/Σref` | finite | `m_prev==1` 占比 | `W` 中位 | `W` p99 |
|---|---|---|---|---|---|
| `hybrid=0`（legacy） | **1.694762** | ✓ | 1.7% | 0.2333 | 3.96 |
| `hybrid=1, jStatic=0`（J=rcJ） | **8.7e34** | **✗ 77 个非有限元胞，`W` 到 inf** | **88.9%** | 0.0117 | 5.1e33 |
| `hybrid=1, jStatic=1`（J=Eq52） | **0.223575** | ✓ | **64.4%** | 0.0165 | 12.97 |

（对照：关复用的无偏锚点是 `0.99997473`，所以 legacy 的 1.69 本身就是 **M-cap 时间复用 + NEE 后的有偏/瞬态**，不是"正确基准"。）

### 3.6.3 归因（一句话）

**3×（乃至 7.6×）来自 `m_prev==1` ⇒ `wPrev=0` ⇒ carry 全丢**：`evalPathTargetStatic` 在 `rcId==0xFF` 的样本上返回 `valid=false`，而 NEE 让 **D=2（`x1→light`，没有可连顶点）成为主要样本群**（4096 帧实测只有 **8%** 的像素有可用的静态 hybrid 候选，`rcMatIdx>=0 && Jcode>0` 的行 74525/921600）。legacy 对 D=2 用 **direction-identity**（重打 `previous.omega`）所以有 carry；hybrid 没有回退 ⇒ `W` 从 0.233 掉到 0.0117（≈20×）。

### 3.6.4 下一步（本轮不做，已确认的修法）

1. **D=2 回退到 direction-identity**（`rcId==0xFF` 时重打 `previous.omega`、`J=1`，即 legacy 的那套；这是一类合法的 shift，不是补偿）。这样 hybrid 只对 `rcId!=0xFF` 生效，D=2 的 carry 不丢。
2. **J 仍然要修**（但改法与能量无关）：静态分支改用 **Eq 52**（`jStatic=1`），并且**去掉 `[JMin,JMax]` 占位窗**——它现在会踢掉 35%–100% 的合法候选；动态分支保留 PSS（Eq 6.16–6.18），两条分支**不共用 J 函数**。
3. **`jStatic=0` 臂必须先修掉爆炸**（77 个非有限元胞）：`J=rcJ` 在 1/m² 量纲下让 `wPrev` 无界。
4. `p^y/p^x` 的 pdf 比要算的话，需要给 reservoir 补 base 侧的逐段 pdf 积（本轮实测**不可得**）。
---

## 3.7 D=2 / 无 BSDF 可连顶点：光源端点重连（2026-12-11 修完）

### 3.7.1 三种 shift 的分派（`hybridShift==1`）

| 条件 | 分支 | `J` | 位置 |
|---|---|---|---|
| `rcId == 0xFF` | **direction-identity**（fallback：光源点不可表示/连接失败） | `J = 1` | `temporal.slang:365`（forward）/ `:457`（reverse） |
| `rcId == D` | **光源端点重连**（`x_k = rcCached`，GI2 式） | `J = Eq52`（`n_k` = 光源法线）；退化时回退 fallback | `temporal.slang:370` / `:459`；target 在 `common.slang:634` |
| 其余（`rcId != 0xFF && rcId != D`） | **BSDF 顶点重连**（`k=2`） | `J = Eq52` | `temporal.slang:384` |

`initial` 现在对**每条候选**都写 `rcCached = 光源顶点位置`（NEE `initial.slang:476`、BSDF 命中 `:529`），选中后在 `:626/:633/:652` 转写。`rcCached` 只被光源端点分支读（`common.slang:656`、`temporal.slang:279/291`）。

### 3.7.2 测度选择（**不能混**）

- **本轮采用：立体角测度 + `J = Eq52`**。因为 `initial` 的 `pSource` 是 `pLightSa`（立体角）。
- 另一支（**未采用**）：面积测度 ⇒ `pSource = p_light_area`、`target = f·G·Le`（`G = cos_rec·cos_light/r²`）、**`J = 1`**。要换就必须**同时**换 `pSource` 与 `target`，否则测度混用。
- 两者的关系：`J=1` 只对"NEE 最后顶点复用同一个光源点"在**面积测度**下成立（PSS 里 `∂ū_xk` 项被丢、light pdf 的立体角换算 × Eq6.15 相消）。
- 注释已写进 `common.slang:625-632`。`rcJ`（Eq6.15 的 `cos/‖x_k−x_{k−1}‖²`）**不是**任何一支的 J，已不再使用。

### 3.7.3 四个数（4096 帧，`temporal=1, spatial=0`，multibounce）

| 指标 | 修复前（D=2 invalid） | direction-identity 版 | **光源端点版（最终）** | legacy 对照 |
|---|---|---|---|---|
| `Σ/Σref` | 0.223575 | 0.999625 | **0.999625** | 1.694762 |
| `m_prev==1`（分母 = `pHat>0` 行） | 64.4% | 0.0097% | **0.0097%**（`attempted` 分母 0.00802%） | 1.7% |
| `W` 中位 | 0.016533 | 0.274284 | **0.274285** | 0.2333 |
| 非有限元胞 | 0（j1）/ 77（j0） | 0 | **0** | 0 |

> `temporal=1` + M-cap 有偏 ⇒ `Σ/Σref` **不作 PASS/FAIL**。仅记录：hybrid 臂落在无偏锚点（0.999975）附近，而 legacy 臂是 1.69。
> 关复用锚点仍是 **0.999975**（37 列构建，`temporal=0, spatial=0`）；`hybrid=0` 的 16 帧 PNG 与修复前逐字节相同（`36B4B875…223B`），前 33 列 diff = 0。

### 3.7.4 非退化 J 测试（`REPROJ_OFFSET=2` + `ALLOW_CROSS_PIXEL=1`，16 帧）

`col35 (Jeq52)`（跨像素、n=521797 有效行）：**min 2.91e-8 / median 1.000550 / max 54.825**，`frac(≠1) = 99.94%` ⇒ Eq52 **确实非退化**（自像素上 `Eq52≡1` 不能算验证）。同臂 `Σ/Σref = 1.009014`（16 帧噪声级）、全 finite、无爆炸。

### 3.7.5 本轮新增/遗留的 TODO(debug)

1. **`D≥3` 且"没有可连 BSDF 顶点"时的 `k=D` 光源端点未实现**：契约要求的 target/J 需要 `x_{k-1}`（reservoir 只有 `hitPos = x1`）且不含 prefix replay；目前该情形落到 direction-identity（`J=1`）。夹具中可忽略（`maxPathLength=3` 且非 delta 材质下几乎不出现）。
2. **`rcMatIdx = -1`**：`shaderio::Light` 拿不到材质索引；光源端点分支不依赖它。
3. **J 只有几何 Eq52，缺 pdf 比**；shifted 样本的 `pSource` 仍沿用 base（自像素相等、跨像素不等）。属既有遗留。
4. **`rcNormal` 用 `+sceneInfo.lights[0].direction`**（不是任务书原写的 `-direction`）：仓库约定 `light.direction` 已是出射面朝外（`cosLight = dot(direction, -wi) > 0`），取反会让所有光源端点 `cos < 0`。已在注释写明。
### 3.7.6 4096 帧跨像素验证（静态 J 的**非退化**证据，2026-12-11）

配置：`temporal=1, spatial=0, hybrid=1`，multibounce，4096 帧；对照两臂 `REPROJ_OFFSET=0`（自像素）与 `=2 + ALLOW_CROSS_PIXEL=1`（跨像素，**源像素平移探针**，不是相机移动）。

| 指标 | `offset=0`（自像素） | `offset=2`（跨像素） |
|---|---|---|
| `Σ/Σref` | 0.999625 | **1.004512** |
| 16×16 块中位 | 1.000536 (n=2053) | 1.001725 (n=2053) |
| `Jeq52` min / p1 / med / p99 / max | 1 / 1 / 1.000000 / 1 / 1（**恒 1**） | **4e-08 / 0.9584 / 1.000525 / 1.019 / 30.59** |
| `frac(\|J−1\|>0.1)` | 0.0000 | **0.0055** |
| `frac(J>10)` | 0 | 0.00001 |
| 非有限元胞 / 最大单像素亮度 | 0 / 2.783 | **0 / 6.671**（p99.9 = 2.686，与自像素臂同） |
| `frac(>10×mean)`（firefly 指标） | 0.00000 | 0.00000 |
| `m_prev==1`（`pHat>0` 分母） | 0.0097% | 0.0831% |
| `W` 中位 | 0.274285 | 0.270727 |

**判读**（按任务书口径，不设 PASS/FAIL）：
- 自像素臂 `Jeq52 ≡ 1`（min=med=p99=max=1）⇒ 该臂**只验证 carry/MIS，不验证 J**；跨像素臂 `frac(|J−1|>0.1)=0.55%`、p99=1.019 ⇒ J 分布**非退化且可解释**（99% 落在 ±2%）。
- 4096 跨像素 `Σ/Σref = 1.004512`，与 16 帧的 1.009 **同量级**（±0.5%）⇒ **静态 `J=Eq52` 视为通过**。
- `J` 的 30.59 长尾**不是漏判**：Eq52 = `|cos^y/cos^x|·d_base²/d_cur²`，`d_cur ≥ d_min = 0.02` ⇒ 比值上界 ≈ `(d_base/0.02)²`（`d_base ~ 0.1` 时 ≈ 25），与实测同量级。守卫都在：`eq52StaticJ:305`、`eq52StaticJLightEndpoint:337`、`evalPathTargetLightEndpoint:669`（`dCur2 >= d_min²`），`isDeltaMaterial` 在 `:511-512`。
- 没有 firefly（最大单像素 6.671 vs 自像素 2.783，p99.9 相同）；**没有**用任何 clamp / J 窗。

**`pSource` 消费者核查**（本轮只读）：它只用于 ① 有效性闸（`>0`）、② **initial 的树内 RIS** `w = pHat/pSource`（那里的生成密度）、③ **shade 的 mode 0**（`radiance/pSource`）、④ 随样本传递（`merged.pSource`）与 spatial 的 `cand[i].pSource/candJ`。**mode 1（生产）的权重是 `weightSum/pHat`，pSource 不进权重**（`temporal.slang:1028` 明确写了"只作复用闸、不成像"）。⇒ **不要**为 `pSource` 往静态 J 里加 pdf 比；pdf 比只属于 dynamic/PSS 分支。
---

## 3.8 Step 0 审计：`rcMatIdx = -1` 与 `rcNormal = +light.direction`（2026-12-11，只读）

### 3.8.1 `rcMatIdx = -1`（光源端点类）：**文档化，不改**

| 事实 | 位置 |
|---|---|
| 光源端点类写 `rcMatIdx = -1`，注释明确"nothing in this class reads it" | `shaders/ReSTIR_PT_initial.slang:636-637` |
| 读 `rcMatIdx` 的只有 BSDF 顶点类（`rcId != D`），且有兜底 | `shaders/ReSTIR_PT_common.slang:770`、`:1099`（随后 `if (xkMatIdx < 0) xkMatIdx = sceneInfo.instances[rcInstanceID].materialIndex`，见 `:655-657` 同构） |
| 另一处读只写进 dump 列 | `shaders/ReSTIR_PT_temporal.slang:798-801` |

**结论**：光源端点分支的 target 只用 `rcCached`（光源点位置）、`rcNormal`、`rcRadiance`（`Le`）与 `light0SolidAnglePdf`，**不需要光源材质**。`-1` 不会被 `getBSDF`/`materials[]` 消费 ⇒ **不伪造索引、不改**。

### 3.8.2 `rcNormal = +sceneInfo.lights[0].direction`：**正确，不改**

- 仓库约定：PT 的 NEE 用 `cosLight = dot(light.direction, -wi) > 0` 判光源朝向 ⇒ `light.direction` 已经是**出射面朝外**的法线（M0 日志：`light[0] … direction = (-0.000000, 0.000000, -1.000000)`，即 `-z`，与 rotate-180-about-Y 的平面几何法线一致）。
- `initial.slang:123` 的注释本来就写的是 "light[0] **outward** normal (`light.direction` / hit normal)"。
- **实证**：4096 帧里光源端点分支实际求值 **75.0%** 的行、只有 **51 行（0.013%）** 因 Eq52 退化回退 fallback（`eq52StaticJLightEndpoint` 要求两个带符号 cos > 0）。若 `rcNormal` 取反，`cosK = dot(n_k, -wiK)` 会几乎全负 ⇒ 回退率会是 ~100%，而不是 0.013%。
- ⇒ `+direction` 正确；**若改成 `-direction` 会全拒**。本轮不改 J 公式。

### 3.8.3 Step 3（上一帧 AS）的结论：**没有**

- `src/common/RayTracingManager/**` 里 **0 处** `lastFrame` / `previous` / `prevTlas` / `secondTlas` ⇒ 没有可用的上一帧 TLAS。
- `src/common/Scene/Scene.cpp:459-472` 只提供 `cameraInfo_lastFrame.{cameraPos,viewMatrix,projMatrix}` 与 `sceneInfo.prevViewProjMatrix`（相机级），**没有几何级的历史**。
- ⇒ 动态/移动几何下 previous 路径的顶点只能用**当前** AS 重放，这是**有偏近似**，记为 `TODO(dynamic-as)`。**不改 `src/common/**`。**
---

## 3.9 velocity G-buffer + 时间重投影（Step 1/2，2026-12-11）

### 3.9.1 数据流

| 阶段 | 做什么 | 位置 |
|---|---|---|
| **写** | 每帧 `render()` **最前面**（initial 之前）逐 instance 带深度测试的光栅化；RGBA32F `velocityImage` 是唯一 color attachment，depth 是渲染器自建的 `velocityDepthImage` | `ReSTIR_PT.cpp:1309`（调用）、`:581-662`（pass）、`:444-509`（图像） |
| **内容** | `fragmentMain` 写 `screenPos_Cur - screenPos_Last`（[0,1] 屏幕空间、y 向下） | `shaders/createGBuffers.slang:1-111`（GI2 的 vertex+fragment port） |
| **合成** | `vpMatrix_lastFrame = cameraInfo_lastFrame.projMatrix * cameraInfo_lastFrame.viewMatrix`；`tansfromMatrix_lastFrame = instanceSet ? instanceSet->transform_lastTime : instances[i].transform` | `ReSTIR_PT.cpp:581-662`（照 `ReSTIR_GI2.cpp:2779-2802`） |
| **读** | temporal 的 set 1 新绑定 `eVelocityImage`（binding 5，`STORAGE_IMAGE`，`GENERAL`）；`prevUV = uv - v` ⇒ `prevPixel` | `ReSTIR_PTShaderio.h:97`、`ReSTIR_PT_temporal.slang:104,639-709` |
| **回退** | velocity 为 0 / NaN / 越界 / `hybridDynamic==0` ⇒ 回退 `prevViewProjMatrix`（原有路径） | `ReSTIR_PT_temporal.slang:639-709` |

- `spatial.slang` **不读** velocity、**不读** `hybridDynamic`（`spatial` 永远静态复用 `(ω_k, L_k)`）。
- 静态场景 velocity ≡ 0 ⇒ 走回退 ⇒ `hybrid=0` 的 `dyn0/dyn1` PNG **逐字节相同**（实测 `36B4B875…`）。dynamic 分支在 velocity 有效时不被 cross-pixel guard 丢弃（否则开关恒 no-op）；`dynamic=0` 时 guard 逐字节不变。
- `ReSTIR_PT.h:26,36-43,158-166`（`resize` 覆写 + velocity 资源/`VkShaderEXT` 成员）、`ReSTIR_PTShaderio.h:381-392`（`CreateGBufferPushConstant_ReSTIR_PT` 144 B，标量布局 + 断言）。

### 3.9.2 已知近似（**必须读**）

- **`TODO(dynamic-as)`**：`RayTracingManager` 没有上一帧 TLAS（`src/common/RayTracingManager/**` 0 处 `lastFrame/prevTlas`）。移动/形变实例的 previous 路径顶点仍用**当前**几何 ⇒ `dynamic=1` 是**数据流预览，不是无偏估计**。标注在 `shaders/createGBuffers.slang:13-21`、`ReSTIR_PT_temporal.slang:12-16,643-645`。
- 动态场景下 `m_prev selfcheck` 会出现少量违例（静态前提不成立）。实测 `veach-ajar-dynamic` 16 帧：`hybrid=0` 14 例（max\|diff\| 0.141）、`hybrid=1, dyn=1` **0 例**。这是**预期诊断**，不是判据失败。
- `hybrid=0` 的 PNG 逐字节不变、静态锚点不变 ⇒ velocity 的加入**没有**触碰任何已有权重路径。

### 3.9.3 验收（本轮实测）

| 项 | 结果 |
|---|---|
| 构建 | exit 0；每次运行 stderr 6 条 `[SlangCompile]`、`Error compiling`/`VUID` = 0 |
| 4 组 16 帧（`temporal=1, spatial=0, multibounce`） | `hyb0/dyn0` 与 `hyb0/dyn1` 均 `36B4B875…`（静态回退）；`hyb1/dyn0` `4300FCEF…`；`hyb1/dyn1` `547B8650…`；全 finite、nonfinite=0、`rngOverflow=0 quotaOverflow=0` |
| 静态锚点（`temporal=0, spatial=0`，4096） | **`Σ/Σref = 0.999974733`**（与 velocity 之前逐位相同） |
| `hybrid=0` 16 帧 PNG | **`36B4B87578DC82CA…223B` 逐字节不变** |
| velocity 活跃性 | `veach-ajar-dynamic` 16 帧：`dyn0` PNG `EBD98351…` vs `dyn1` `F0F7BD63…`（不同、全 finite、quota 0/0）⇒ 通路真实生效 |
| `rendererInfo.xml` | 进入/退出同一 SHA `687B6B37…89C98D0E` |
---

## 3.10 可见性复用（方案 A：缓存 bit，2026-12-11）

> **任何可见性复用都会引入偏差（Course S8 p.47）。`RESTIR_PT_VISIBILITY_REUSE` 默认 0，只作性能选项。** `visReuse=0` 时行为与不含该功能时**逐字节相同**（16 帧 PNG `36B4B875…`、dump 全列 maxAbsDiff = 0）。

### 3.10.1 数据流

| 环节 | 内容 | 位置 |
|---|---|---|
| 写 | `initial` 对**选中候选**的连接段可见性写 `c.vis=1`（NEE 用 `neeVisible`、BSDF 用命中结果），`:621` 转写 `outRes.vis`；D=1/相机直击保持 0 | `initial.slang:467,499,553,621`（:256 清零） |
| 写（刷新） | temporal 在替换候选且 `visReuse!=0` 时写 1 | `temporal.slang:1164` |
| 读（跳过） | **唯一跳过条件（7 条全成立）**：`visReuse!=0`、`sceneDynamic==0`、该像素 `velocity` 有限且 `\|v\|<=1e-6`、`previous.vis==1`、世界点同一点 `all(surface.hitPos==previous.hitPos)`、几何 key 可表示（BSDF `rcId==2&&D>=3` 的 instance/prim；light `rcId==D==2` 的 `rcCached/rcNormal`） | `temporal.slang:405-432`（eps `:143`；velocity 在 `:732-733` **无条件**读取），传入 `:438/:454` |
| 计数 | `dbg` 里 `visHits/visMisses`（`PTDebugPixel` 末尾 +2 float，**dump 仍 37 列**），save frame 打一行 | `ReSTIR_PT.cpp:1109`：`visibility reuse: hits = %llu, refreshes = %llu, hitRate = %.4f` |
| 开关 | `RESTIR_PT_VISIBILITY_REUSE` → `pc.visReuse`（`ReSTIR_PTShaderio.h:399-409`，`sizeof = 136`；`ReSTIR_PT.cpp:128,183,1374`） | — |

- **`V=0` ⇒ 该候选 `w=0`**；`vis==0` 一律照常打线，不存在"跳过 V 但保留权重"。
- **`spatial` 永不跳过**（跨像素重连段是新几何），只随样本搬运 `vis`；`spatial.slang` 里没有 `visReuse` 的跳过逻辑。
- **刷新**：样本被替换 / 被 shift / `hybridDynamic==1` ⇒ 不沿用。动态臂实测 `hits = 0`（`veach-ajar-dynamic`，`hybrid=1, dyn=1, vis=1`，PNG 与 `vis=0` 逐字节相同）。

### 3.10.2 静态臂实测（`hybrid=1, dyn=0, temporal=1, spatial=0`，multibounce，4096 帧）

| 指标 | `vis=0` | `vis=1` |
|---|---|---|
| `Σ/Σref`（同一二进制） | 0.999625449 | 0.999625648 |
| 16×16 块中位 | 1.000536 (n=2053) | 1.000536 (n=2053) |
| **Δ = +1.99e-07 · Σref**；mean\|pixel diff\| = 3.6e-07；max = 0.125；changed 33.1% | — | — |
| 命中率 | — | **90.2%**（hits 1.93e9 / refreshes 2.10e8；coder 复跑 98.6%） |
| 非有限 / rng/quota | 0 / 0·0 | 0 / 0·0 |

- 关复用锚点（`temporal=0, spatial=0`）**0.999974730**（冻结值 0.999974733，Δ 3e-9）。
- **偏差量级 2e-7（静态臂）且方向为正**；来源是极少数"重构 `x_k` 的数值假遮挡"（`vis=1` 而原射线会误报遮挡），没有任何 clamp/系数补偿。
- **命中率非退化**（90–99%），不是"全 refresh 等于没开"。

### 3.10.3 已知偏差与 TODO

- **移动几何 + `hybridDynamic=0` 的偏差未测**（本轮只做静态臂）。dynamic 一律不沿用缓存，所以 `TODO(dynamic-as)` 的偏差仍由"用当前 AS 重放 previous 路径"主导，与本特性无关。
- **实现偏离白名单（已确认必要性）**：连接段的阴影线物理上在 `common.slang` 里，若不引入 `skipConnectionVis` 参数就无法跳过。改动仅：`PTPathEval` +2 bool（`:606-607`）、两处可见性门拆成"跳过或打线"（`:691-696`、`:890-895`；`skip=false` 时语义与原式逐字等价）、3 个入口 +1 默认参数（`:639/:734/:1297`）。**未触碰 Eq52 / J / m_j / m_c。**
- B 臂（Course S4 p.49 单候选 visibility pass）**未做**。
- 日志是"save frame 打累计值"而非每帧 reduce（每帧回读 debug channel 会造成 ~90 GB PCIe）。
### 3.10.4 动态门控修复（2026-12-11，**本轮主验证**）

**问题**：原跳过条件用 `pushConst.hybridDynamic == 0` 当"场景静态"。`hybridDynamic` 只表示"不做动态 suffix replay"，**动态场景也可以是 0** ⇒ 会复用陈旧 `vis`。

**修法**（`temporal.slang:405-432`）：跳过必须**全部成立**——`visReuse!=0`、**`sceneDynamic==0`**、该像素 `velocity` 有限且 `|v|<=1e-6`（eps `:143`，velocity 在 `:732-733` 无条件读，不改变 `visReuse==0` 的取值路径）、`previous.vis==1`、**世界点同一点** `all(surface.hitPos==previous.hitPos)`、几何 key 可表示。`hybridDynamic` 只留在 shift 分支 `:393`，**不再进 vis 判断**。

**`sceneDynamic`**（host）：`ReSTIR_PT.cpp:46-62 sceneHasAnimatedInstance()`，按与 createGBuffers 相同的 instance→InstanceSet 映射判 `transform_lastTime != transform`；**找不到映射的实例（随机动画）直接返回 1**（保守：无法证明静止就不许跳过）。每帧 `render():1380` 重算、`:1421` 填 `pc.sceneDynamic`；`ReSTIR_PTShaderio.h:413-416`（off 136/140，`sizeof` 136→**144**）；`ReSTIR_PT.h:136` 默认 0。

**验收（4096 帧）**

| 臂 | 结果 |
|---|---|
| `vis=0, hybrid=0` 16 帧 | PNG **`36B4B87578DC82CA…223B` 逐字节不变** |
| 关复用锚点（`temporal=0, spatial=0`） | **`Σ/Σref = 0.999974728`** |
| 静态臂 `hybrid=1, dyn=0, vis=1` | hitRate **0.9855**、`sceneDynamic = 0`、`Σ/Σref = 0.999625466`（门控**没有**把静态臂关掉） |
| **`veach-ajar-dynamic`, `hybridDynamic=0`, `vis=1`** | **`hits = 0`, `refreshes = 1.85e9`, `hitRate = 0`, `sceneDynamic = 1`**；日志 `visibility reuse DISABLED by sceneDynamic=1 (frame 1; hitRate would be ~0)`；nonfinite = 0 |
| 同上 `vis=0` 对照 | `Σ(vis1)/Σ(vis0) = 1.004550`；逐像素 `max\|diff\| = 150.9`, `mean = 4.07e-3`, nonzero 220284/921600 |

**关于那个 residual**：它**不是**门控漏的。同配置 `vis=0` 自己重跑两次的差是 `max 150.87 / mean 4.16e-3 / nonzero 220352` —— 与 `vis=1 vs vis=0` 的差**同量级同形状**（该场景是按时间驱动的动画，跨运行不可复现）。判据以 **`hits = 0`** 为准，**没有放宽任何容差**。

**遗留**：启动行打的是 init 时的 `sceneDynamic`（此时 `transform_lastTime` 尚未分叉），真实门控每帧重算并在 frame 1 打 DISABLED；要让启动行就正确需要 `Scene` 暴露动画标志（改 `src/common/**`，本轮不做）。
---

## 待办总表（`FEATURES §3.6–3.10` + `IMPLEMENTATION T1–T9` 合并，按"正确性 > 性能"）

### A. 正确性（会改变图像预期，优先）

| # | 事项 | 现象/影响 | 依据 |
|---|---|---|---|
| A1 | **`TODO(dynamic-as)`**：没有上一帧 TLAS | 移动/形变实例的 previous 路径顶点用**当前**几何 ⇒ `dynamic=1` 不是无偏估计 | `createGBuffers.slang:13-21`、`temporal.slang:12-16,643-645`；`RayTracingManager` 0 处 `prevTlas` |
| A2 | **`D>=3` 且无可连 BSDF 顶点的 `k=D` 光源端点**未实现 | 该情形落到 direction-identity fallback（合法但不如光源端点） | `common.slang:639`（只接受 `D==2`）、§3.7.5-1 |
| A3 | **dynamic/PSS 分支缺 Eq6.16–6.18 的 pdf 比** | 静态路径空间不需要（已证，§3.7.6）；PSS 需要 | `temporal.slang` 的 dynamic 臂；§3.7.5-3 |
| A4 | **`pSource` 未按 shift 重算** | 不进 mode-1 权重（已核实），但跨像素语义不一致 | `temporal.slang:1026-1040` |
| A5 | **lobe 标签空转**（`sampleLobe_PT` 恒返回 0） | CN Eq6.12 的"重连必须拷贝 `ℓ_{k-1}`、否则失败"未生效 | `common.slang:296`、§3.7.5 |
| A6 | **粗糙度用 `isDeltaMaterial` 代理**，无 per-lobe `α_min` | 光滑非 delta 材质可能被错误接受（Eq 6.7） | `common.slang` 谓词、`temporal.slang:511-512` |
| A7 | `mcReverse=0` 臂语义已变 | 无效候选 ⇒ `weightSum=0`；只作 A/B，别当生产 | `temporal.slang` 的 `mC` 分支 |
| A8 | `initial` 的 `RESTIR_PT_REPLAY_CHECK` 自检失效 | 每 hop 7 draw 的交错流，`replayPath_PT` 只重放纯 BSDF | `common.slang:297+` |
| A9 | NEE 只采 `light[0]`、均匀面积；无环境光/多灯 | 无偏但方差高，多灯场景漏灯 | `initial.slang:483`、`NEE_MAX_SAMPLE_NUM` |
| A10 | 动态场景下 `m_prev selfcheck` 少量违例 | 静态前提失效的**预期诊断**（静态臂 0 例） | `veach-ajar-dynamic` 实测 |

> 已审计、**确认不需要修**的两条：`rcMatIdx=-1`（光源端点不读它，§3.8.1）、`rcNormal=+light.direction`（仓库约定朝外，取反会全拒，§3.8.2）。`rcJ` 不是任何一支的 J（j0 臂已删）。

### B. 性能 / 工具

| # | 事项 | 现状 |
|---|---|---|
| B1 | 可见性复用 **A 臂** | 已实现，默认 0；静态臂偏差 **+2e-7**、命中率 98.5%；动态场景 `hits=0`（§3.10） |
| B2 | 可见性复用 **B 臂**（Course S4 p.49 单候选 visibility pass） | **未做**，作为 A 的性能对照 |
| B3 | velocity / 时间重投影 | 已实现（§3.9）；静态场景 velocity≡0 ⇒ 回退 `prevViewProj`，逐字节不变 |
| B4 | `sceneDynamic` 启动行 | 打的是 init 值；真实门控每帧重算（§3.10.4 遗留） |
| B5 | 诊断列 33–36 | `rcMatIdx / Jcode / Jeq52 / Jpss`（`Jpss=-1` 不可得）；dump 37 列，脚本接受 33/37 |
| B6 | 日志口径 | 都是 save-frame 的 run-cumulative 值，不是每帧 reduce（每帧回读会造成 ~90 GB PCIe） |
---

## 3.11 可见性 B 臂（单候选 visibility pass）对照 —— **结论：保留 A，B 不稳定且更慢**

### 3.11.1 实现（已完成接线，但**不要启用**）

- `visMode = RESTIR_PT_VISIBILITY_REUSE`：**0 = off，1 = A（cache bit），2 = B（visibility pass）**；`RESTIR_PT.cpp:153-158` 解析、`:219-227` 日志、push `visReuse` 值即 mode（字段名/偏移不变）。
- ~~新 pass：`shaders/ReSTIR_PT_visibility.slang`（compute）~~ —— **已于 2026-12-11 删除**（见 §3.11.6）。
- B 不新打阴影线：`w = vis * cur.W`（`vis` 是 `initial` 已写的那一位），一次 RIS（1 个 rand），保留/清零；`sceneDynamic != 0` 或 velocity 非零时透传。
- A 的 temporal 侧门控收窄为 `visReuse == 1`（这样 `visMode=2` 不会同时跳射线），A 行为不变。

### 3.11.2 实测（multibounce，`temporal=1, spatial=0, hybrid=1`，4096 帧）

| 臂 | `Σ/Σref` | 16×16 块中位 | hitRate / acted | **墙钟（4096 帧）** | finite |
|---|---|---|---|---|---|
| off（`visMode=0`） | **0.999626272** | 1.000536 | — | **97.6 s**（1.00×） | ✓ |
| **A（`visMode=1`）** | **0.999625610** | 1.000536 | hitRate **0.9873** | **95.4 s**（**0.98×**） | ✓ |
| B（`visMode=2`） | **1.1188e+36** ❌ | 9.8e+34 | acted 2.13e9 / keep 1.93e9 / clear 1.98e8（visOneKeepRate 0.9071） | **141.8 s**（**1.45×**） | ❌ 非有限，最大单像素 3.66e36 |

- 关复用锚点（`visMode=0, temporal=0, spatial=0`）：**0.999974732** ✓；`hybrid=0` 16 帧 PNG **`36B4B875…` 逐字节不变** ✓。
- A 相对 off 的偏差 **−6.6e-7**（与上一轮 +2e-7 同量级，本夹具的数值假遮挡量级）；开销 **0.98×**（A 只跳射线、不加 pass）。

### 3.11.3 B 为什么会炸（根因）

`w = p̃_vis·cur.W` 后把 **`weightSum := w` 写回同一个 reservoir 槽**，而下一帧 temporal 的 carry 又把它当 `W_prev` 乘进 `weightSum` ⇒ **每帧乘一次 `p̃_vis` 的几何级反馈**，4096 帧后放大到 1e36（增长因子 ≈ 每帧 ×1.02–1.03）。这是**设计错误**，不是数值噪声。
正确做法（若将来还要 B）：
1. **写到 shade-only 的独立缓冲**，不回灌 temporal 的 carry；或
2. **只做 0/1 掩码**（`vis==0` ⇒ `weightSum=0`），**不重加权**已可见的样本——这样 `W` 不会被反复放大；或
3. 明确的 `W_prev` 归一化（记录 B 已经乘过几次）。

**在修好之前：`visMode=2` 是 foot-gun，不要用。** 默认 `0`，A 是 `1`。

### 3.11.4 动态臂（`veach-ajar-dynamic`，`visMode=2`，16 帧）

`acted = 8349 / (acted+passthrough) = 0.06%`（passthroughRate 0.9994，`sceneDynamic=1`）、`visOneKeepRate 0.3291`、**finite、无花非**。前几帧 `sceneDynamic` 还是 init 值 0，所以有 8349 次 `acted`；门控生效后全透传。

### 3.11.5 决策

**保留 A（`visMode=1`）作为唯一受支持的可见性复用臂**：偏差 2e-7~6e-7、命中率 98.7%、开销 0.98×。**B 不启用**：它既不稳定（1e36）又慢 45%，且没有可测量的偏差收益。若将来要 B，先按 §3.11.3 的 1/2 修掉反馈再测。
---

## 3.12 spatial（Eq38）在 NEE 之后复测 —— **+2.46% 仍在**（2026-12-11）

配置：`temporal=0, spatial ∈ {0,1,2,4}`, `maxPathLength=3`, 4096 帧, multibounce, 参考 `s0/pt_reference_multibounce_bsdf-d3.txt`。

| k | `Σ/Σref` | 16×16 块中位 | **vs k=0** | 非有限 | 最大像素 | `W` 中位 |
|---|---|---|---|---|---|---|
| 0 | 0.99997474 | 1.000507 | — | 0 | 2.79 | 0.226565 |
| 1 | 1.00831433 | 1.005300 | **+0.8340%** | 0 | 2.79 | 0.230114 |
| 2 | 1.01572369 | 1.007965 | **+1.5749%** | 0 | 2.80 | 0.233044 |
| **4** | **1.02458896** | **1.011043** | **+2.4615%** | 0 | 2.80 | 0.236709 |

- **`+2.2%` 没有消失**：k=4 现在是 **+2.46%**（历史 S0 是 +2.18%，差别来自 `initial` 换成 path tree + NEE 后样本分布变了）。块中位也 +1.1%，说明是**广域偏置**、不是少数像素。
- 无 firefly（最大像素 2.8，与 k=0 持平）、无非有限。

### 3.12.1 分解（按 S0.5/S0.6 的口径）

| k | `ΣwC` | `Σw_j` | **`w_j/wC`** | `frac(w_j>0)` | `m_c`（非加权均值） | `m_c`（W 加权） | 实测偏差 | 仅用 `w_j/wC` 预测 | 残差 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 800119.1 | 7555.8 | **0.9443%** | 1.82% | 0.999071 | 0.999255 | +0.8340% | +0.9443% | −0.1104% |
| 2 | 799529.5 | 14264.6 | **1.7841%** | 3.53% | 0.998406 | 0.998670 | +1.5749% | +1.7841% | −0.2092% |
| **4** | 798968.8 | 21992.3 | **2.7526%** | 6.57% | 0.997758 | 0.998017 | **+2.4615%** | +2.7526% | −0.2911% |

- 逐行恒等式 `col9·col10 == col23+col24` 在 k=1/2/4 上 **max rel ≤ 1.65e-7**（k=0 无 spatial，`col23/24` 恒 0，不参与）⇒ **`W` 与目标的算术是对的**，不是"目标/W"算错。
- **偏差 ≈ `Σw_j/ΣwC`**（k=4 时 2.75%），再被 `m_c<1` 拉回 ~0.29%（`m_c` 加权均值 0.9980）。也就是说：**canonical 保留 ≈1 的份额，候选的 `w_j` 额外加上去** —— 与 S0.6 的结论一致（`pullNonZero>0` 只占 accepted 的 1.27%，`m_c` 因此在 98.7% 的像素上恒为 1）。
- **判定：偏置在 Eq38 的权重记账（支撑判断），不在目标/W。** 按任务书要求**停下报数，不改公式**。

### 3.12.2 若要继续查（不在本轮）

1. 先测 `pull` 的真实分布（dump 没有 `x2c`/邻居位置；需要临时列或 CPU 复算）——若 `p̂_{←j}(y_c)` 本该非零而被判 0，`m_c` 就会偏高，`Σm>1`。
2. 或按 S0.6 §3.6.4 的思路：`m_c` 的支撑判断要用**邻居接收点的真实 BSDF**（已在 B 轮之前实现）逐 chunk 复核，确认 `pull=0` 不是数值判死。
3. `spatialMis=6`（canonical only）作对照：若它也 ≈ k=0，说明偏差确实只来自 `w_j`；若不同，说明 `m_c` 侧也有问题。
---

## 3.13 T1 先验（spatial 的 `candPhat`/pull 缺 `m_t`）—— **真缺陷，但不是 +2.46% 的根因**

### 3.13.1 实现（test-only 开关 `RESTIR_PT_SPATIAL_TECH_MIS`，默认 **0**）

`spatial.slang:336-354`（重连后的 target）：
- `pLight = nb.rcLightPdf`（重连不动 `x2`、光点不变 ⇒ 拷贝值，`:339`）；
- `pBsdf = bsdfPdfPT(mat2, nb.rcWi, n2, wy, TBN2)`（`:344`，`wy` = 我们 `y1`→`x2` 的**新入射方向**，重算）；
- `m_t = (tech==NEE) ? pLight/(pBsdf+pLight) : (pLight>0 ? pBsdf/(pBsdf+pLight) : 1)`；`tech==NEE && pLight<=0 ⇒ m_t=0`；
- `f *= m_t`（`:354`）、`phatPre *= m_t`（`:452`，`m_c` 的 pull 同样补上）、`candPj` **未动**（initial 已含 `m_t`）。
- push `spatialTechMis`@144（+pad，`sizeof` 144→**152**）、env `RESTIR_PT_SPATIAL_TECH_MIS`、日志 `:237`、默认 0（`ReSTIR_PT.h:137`）。

### 3.13.2 A/B（k=4, 4096, `temporal=0`, multibounce；lead 复跑，与 coder 数一致）

| 臂 | `Σ/Σref` | 块中位 | **vs k=0** | `Σw_j/ΣwC` | `m_c`（W 加权） | 非有限 |
|---|---|---|---|---|---|---|
| k=0（spatial off） | 0.99997473 | 1.000507 | — | — | — | 0 |
| **k=4 `techMis=0`** | 1.02458895 | 1.011043 | **+2.4615%** | 2.7525% | 0.998017 | 0 |
| **k=4 `techMis=1`** | 1.01974625 | 1.009803 | **+1.9772%** | 2.2313% | 0.998084 | 0 |
| k=0 `techMis=1`（健全性） | 0.99997473 | 1.000507 | 0 | — | — | 0 |
| **k=4 `spatialMis=6`（canonical only）** | 0.99760046 | 0.998303 | **−0.2374%** | 0 | 0.998017 | 0 |

### 3.13.3 判定

1. **T1 不是根因**：补 `m_t` 只把 +2.4615% 降到 **+1.9772%**（削掉 ~0.48pp，约 20%），**远未达到 ≤0.5% 的判据** ⇒ 按任务书**不把默认设为 1**（保持 0）。
2. **`spatialMis=6` 只 −0.24%** ⇒ **canonical 侧的 `W` 是对的**（那 0.24% 就是 `m_c≈0.998` 的效应）；**+2.46% 几乎全部来自 `w_j` 项本身**（1.0246 vs 0.9976 ≈ +2.7%）。
3. T1 仍然是**真实的 `m_t` 遗漏**（候选目标被高估 ~`1/m_t`），值得修；但**在剩下的 1.98% 解释清楚之前**，打开它只会引入一个未解释的 0.5% 变化，所以本轮保持默认 0、留作 A/B。
4. 0 路径与 k=0 均未受影响：16 帧 `hybrid=0` PNG `36B4B875…` 逐字节不变、`techMis=1` 的 k=0 仍是 0.99997473、锚点 0.99997473 ∈ [0.9999747,0.9999748]。

### 3.13.4 下一轮（按任务书 §3 的前置条件已经满足）

T1 与 `spatialMis=6` 都解释不了剩下的 1.9772% ⇒ **下一步做 `pull` 的真实分布**：
- 临时列或 CPU 复算 `p̂_{←j}(y_c)`，确认 98.7% 的 `pull=0` 是**真支撑外**而不是数值判死；
- 若是判死，`m_c` 会偏高、`Σm>1`，那才是剩余 2% 的来源；若确认是真 0，则剩余 2% 属于 **Eq38 在 `|R|=1` + 大 `k` 下的固有记账**（`Σm>1`），只能靠改支撑判断或接受。
- 仍然**不许** clamp/能量凑；**不许**先改 Eq38。
---

## 3.14 候选侧 oracle：`w_j` 的每个输入都自洽 ⇒ 剩余 +1.98% 是 **Eq38 记账**

### 3.14.1 instrument（37 → **49** 列，append-only）

`PTDebugPixel` 280→**328 B**；新增列（`Jsel==0` 时全 0）：37 `candPhat`、38 `pjPull`、39 `candPj`、40 `candW`、41 `J`、42 `mJ`、43 `wSel`、44 `tech`、45 `nb.pHat`、46 `nb.pSource`、47 `m_t`、48 `rcLightPdf`。header/`line[1536]`/格式串/日志 `cols = 49`；三个脚本白名单接受 33/37/49。**加列未改任何算法**：16 帧 `hybrid=0` PNG 仍 `36B4B875…`、k=0 锚点 **0.9999747287**、k=4/4096 复现 **1.0245889515**（Σw_j/ΣwC 2.7526%）、tm1 **1.0197462507**（2.2313%）。

### 3.14.2 内层一致性（lead 独立复跑 19881 个选中行）

| 检查 | 违例 | max rel |
|---|---|---|
| `candPj == nb.pHat` | **0** | 0 |
| `pjPull == candPj / J`（方向正确；`candPj*J` 不成立） | **0** | 1.4e-7 |
| `mJ == (k/C)·pjPull/(candPhat + k·pjPull)`，`k=4`（**不是 `accepted`**；换成 accepted 会 19876 行不成立） | **0** | 2.1e-7 |
| `wSel == mJ·candPhat·candW·J` | **0** | 1.5e-7 |
| `candPhat == col10 == lum(f)`（f 已含 m_t ⇒ 无二次乘 m_t） | **0** | 0 |
| `candW == nb.weightSum/nb.pHat`（在邻居本帧未被改写的 14662 行上） | **0** | 1.5e-7 |

- 关于 `candW == 1/nb.pSource`：**这个前提是错的**（15331/19881 不成立）——`initial` 的 `weightSum` 是树内 RIS 归一化子 `Σ_i pHat_i/pSource_i`（`initial.slang:54-58`），不是 `pHat_sel/pSource_sel`（中位比 1.55）。用**真恒等式**验证后 0 违例。
- `m_t`：tm1 里 `candPhat_tm1/candPhat_tm0 ≡ m_t`（18767 行 0 违例 / 2.2e-7）；`m_t` 中位 **0.9493**、p1 0.0506、`frac<0.5 = 4.6%`；`tech==NEE` 占 **95.4%**；`J` 中位 **0.9993**。

### 3.14.3 单改一项 ⇒ Σw_j 的变化（判决数据）

| 替换 | tm0 | tm1 |
|---|---|---|
| `candPhat → candPhat·m_t`（= T1） | **−21.77%**（与实测 wSel 比一致） | —（tm1 已含，再乘掉 13.4%） |
| `pjPull → candPj·J`（换 J 方向） | **+0.14%** | +0.13% |
| `candW → 1/nb.pSource`（前提无效） | −49.91% | −46.04% |
| 分母 `k → accepted`（仅分母） | **+91.46%** | +135.9% |
| `k → accepted`（因子+分母） | −45.92% | −34.06% |

**判读**：J 的方向对权重只值 0.14%（本夹具 `J≈1`）；分母用 `k=4` 是 Eq38 的槽位数（换成 `accepted` 会把权重放大 ~2×，是错的）；`candW` 的"替代值"前提不成立。**没有一项能把 +2% 解释掉。**

### 3.14.4 判定（按任务书 §3）

**`w_j` 的每个输入都自洽 ⇒ 剩余的 +1.9772%（tm1）不是输入错误，是 Eq 38 的记账**：
`mC_spatial == 1` 占 **98.78%**（`pull>0` 仅 1.22%）⇒ canonical 保留**全份额**，`Σw_j` 再**加在上面**；残余 ≈ `Σw_j/ΣwC`（tm1 2.2313%）被 `m_c<1` 收到 **1.9772%**。与 §3.12/§3.13 完全一致。

**因此：停下报数（不改公式、不 clamp）。** 下一步是**二选一**（需用户决策）：
- **(i) 接受为已知偏差**：Eq 38 防御式在 `|R|=1`、`k=4` 下的固有记账，`≈ Σw_j/ΣwC` 随 `k` 增长（k=1/2/4 实测 +0.83%/+1.57%/+2.46%）；文档化，不动公式。
- **(ii) 改支撑判断 / 换 MIS 变体**：① 用 **uniform pairwise（Eq 37，α=M/|R|−1）**——它不给 canonical 免检份额，理论上把这 2% 消掉，但要改 Eq38 主公式；② 让 `m_j` 在 `y_c` 上求值（需要支持感知的邻居求值），同样是公式变更。**两者都需要明确授权，本轮不做。**

### 3.14.5 未做

**3 个像素的几何复算（`candPhat` 的独立重算）没做**：dump 不含邻居接收点（`x2/n2/rcWi/rcRadiance`）、本站法线/出射方向/材质 BSDF，CPU 无法从 dump 重建 `candPhat`；要做需再加 ~15 列并重跑 4096 帧。**没有编造。**（`wSel` 最大的三点 tm0：(609,548)=3.409、(742,497)=3.278、(759,507)=3.224，留给下次。）