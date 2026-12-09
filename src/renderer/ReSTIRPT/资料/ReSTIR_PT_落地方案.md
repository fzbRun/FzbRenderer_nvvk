# ReSTIR PT 落地方案（面向下一个执行会话）

> **状态（2026-12-09）**：本文的 §1–§6 是"设计依据"，具体状态与下一步以
> `ReSTIR_GI_PT_收尾与交接_2026-12-09.md` 为准。**仍然有效的是 §7（夹具检体）与 §8（里程碑门槛）**。
> 不要整读本文：读 §7 + §8 即可（约 10 KB）。

> 状态：2026-12-09 起草。基线 `RT_02` @ `150e389`。
> 读者：一个**新会话**的 coder/orchestrator，要在 `src/renderer/ReSTIRPT/` 里从零实现 ReSTIR PT。
> 定位：**不是论文复述**，是"在这个仓库里、用 GI2 已有的骨头，第一步到第四步各做什么、判 PASS 靠什么数"。
>
> 记号约定：本文的"权重"全部用 GRIS 的记号（`w_i` 重采样权重、`m_i` 重采样 MIS、`W` 无偏贡献权重、`M` 置信度）。
> GI2 的 README 与代码沿用 `weightSum/W/M/pHat`，两边对应关系见 §3.4。
>
> **依据标记**：`[论文 Eq x.y]` = GRIS/Course Notes 原式；`[本仓库实测 <位置>]` = 本仓库已有可复现读数；
> `[推断]` = 本文的工程判断，**不构成依据**，全部汇总在 §11。

---

## 0 一句话

GI 那一轮已经把"方向空间 + 第二跳命中点"的复用做对（闭式解偏差 ≤0.2%，`spatialNeighbors=4` 默认，
`src/renderer/ReSTIRGI2/README.md` §3；下文所有 `README.md:NNN` 均指这一份）；PT 要换的不是渲染器骨架，而是**样本的定义**：从"一个方向 + 一个命中点"换成
"一条带 lobe 标签、可在任意可连顶点重连的路径"，并因此引入 **hybrid shift / PSS 记账 / 逐顶点可行域**。
骨架、验收脚本、夹具、开关、dump 全部可复用。

---

## 1 可复用资产（可直接抄，不要重造）

| 资产 | 位置 | 能直接用什么 | 必须改什么 |
|---|---|---|---|
| 类骨架 + 生命周期 | `ReSTIR_GI2.h/.cpp`（`class ReSTIR_GI2 : public PathTracingRenderer`） | 继承 `PathTracingRenderer` 拿 TLAS/SBT/`ptContext`；`init/clean/resize/preRender/render/uiRender` 的调用顺序 | 加 pass 数与 buffer |
| G-buffer（只写速度） | `shaders/createGBuffers.slang`；`Feature::createGBuffer(true,true,eImgTonemapped)` | 原样复制。速度来自**几何两次投影**，在归一化屏幕空间；`hitPos/hitNormal/materialIndex` 由 compute 里 RayQuery 打主光线得到 | 无。PT 需要多跳顶点**不要**塞 MRT |
| 光表 | `SceneInfo.lights[]`（`rendererInfo.xml` 的 `<light>`）+ `evalNEE` / `sampleSphericalRectangle` / `isPosOnNeeLightList`（`ReSTIR_GI2_common.slang:700/557/662`） | 单灯/双灯场景直接可用 | 发光三角形（PT 刚需）要先补，见 §7.3 |
| 共享结构体 + 断言约定 | `ReSTIR_GI2Shaderio.h`：`GIReservoir` 64 B（`:76-95`），逐字段 `static_assert`（`:368-431`），`sizeof(ReSTIR_GI2Constant)==136`（`:430`） | 照抄"一个结构体 + 全字段 offsetof 断言"的写法 | PT reservoir 自己定字段（§3） |
| 标量布局 | `Application.cpp:231-234` 强制 `GLSLForceScalarLayout=1` | `float3` = 12 B / 4 B 对齐，**不要按 std430 补 padding** | 无 |
| MIS 三件套 | `MakeGIReservoir:142` / `CombineGIReservoirs:167`（Chao 流式合并）/ `FinalizeGIResampling:202` | 直接复用；GI2 已把 `m_c(Y_c)` 的求值点修对 | PT 的"候选"是路径，`Make` 的入参要扩 |
| 目标函数 | `giTargetFunction:111` = `luminance(radiance·bsdf·cos)`，四处消费者统一 | 思路复用 | PT 的 `f` 是整条路径贡献（§5.4） |
| Shift Jacobian | `shiftJacobian:282`（带符号余弦，背面/距离/非有限四类拒绝码 `:258-261`） | 重连段那一次可直接用 | PT 还要乘 replay 段的 PSS 项（§5.3） |
| 可见性 | `visibleToSample:326` | 直接复用 | 每个**顶点连接**都要 V（§5.5） |
| 邻域 | 预烘偏移表 `ReSTIR_GI2_NeighborOffsetCount = 8192`（`Shaderio.h:19`），半径 20 px（xml `:82`，改半径要重启） | 直接复用 | 无 |
| 开关 | `temporalReuse` / `spatialNeighbors` / `spatialVisibility` / `mCap` / `seedBase` / `accumulate` | 语义照抄（§4.3） | 加 `dMin` / `alphaMin` / `maxPathLength` |
| 快照 + dump | `saveFrame` 判定 `preRender` 内 `frameIndex == saveFrame + 1`（`ReSTIR_GI2.cpp:856` 附近）；命名 `restir_gi2_snapshot(_f<N>).png`（`:2753-2756`）；dump 61 列（`// Columns` 注释 `:2480-2510`，写文件 `:2561-2585`） | 快照与 dump 读回框架整体复用 | 列定义要按 PT 重排 |
| 验收脚本 | `build/logs/restir_gi2/{shot.ps1,shot3.ps1,shot4.ps1,stat.py,cmp_reuse.py,canv_check.py}` | 直接复用（改 png 名与列号） | 无 |
| 冻结基线机制 | `README.md:174-191`：6 个 SHA、`DEBUG_DUMP=0` 才能逐字节比、两次独立 run 相同 | **机制**照抄：PT 也要先冻结自己的 6 帧 SHA 再改算法 | 数值要重取 |
| 绝对参考夹具 | `resources/restir_gi2_analytic{,_f90,_rough}`：1 盏面光 + 2×2 漫反射接收面，闭式解已建（`资料/ReSTIR_GI2_spatial偏差_分析与现状.md` §2.2） | 作为 M0 的**直射项**锚点 | PT 多跳需另建（§7.4） |

> **不要复用**：`src/renderer/ReSTIRGI/`（旧基线，D1–D6 缺陷，只对 `ReSTIR_Test_Scene` 有效）；
> SIByL 的结构体（S1–S6 缺陷）。这两个只当"这个功能长什么样"的参考。

---

## 2 与 GI 的差异清单

| 维度 | GI 现在怎么做 | PT 要改成什么 | 依据 |
|---|---|---|---|
| 积分域 | 可见点周围的方向球 `Ω(x1)`，样本 = 一个方向 + 第二跳命中点 `x2` | 路径空间 `∪_D A^{D-1}`，样本 = **整条带 lobe 标签的路径** | `[论文 Eq 49-51]` |
| 候选来源 | 1 个 BSDF 方向（+ 可选 x1 NEE） | **1 棵 path tree**：从相机到每个顶点收尾的所有路径；不同长度属于不同 `A^D`，互不相交 ⇒ 树内 `m_i=1` | `[论文 §7.6 / Eq 6.12]` |
| 复用边界 | 只复用 `[x2]`，`x2` 之后折叠进 `L_o`（**有偏**） | 复用 `[x2..xD]` 全段；`x_k` 之后按 base path 贡献重算 | `[论文 §7.4]` |
| 移位 | 只有重连（新接收点 → `x2`） | **hybrid**：前缀 random replay + **唯一**重连顶点 `x_k` + lobe 索引拷贝 | `[论文 §7.4/§7.5]` |
| Jacobian | 一个立体角比值 `cos' d²/(cos d'²)` | PSS 下 = **只有重连那一步非平凡**；replay 段 ≡1 | `[论文 Eq 52-54]`、`[论文 Eq 6.16-6.18]` |
| 参数化 | 立体角即可 | **必须 PSS**（否则 replay 的逐顶点 Jacobian 要连乘） | `[论文 §8.1]` |
| lobe | 无 | 每顶点带 `ℓ_j`；重连必须拷贝 `ℓ_{k-1}`，否则破坏双射 | `[论文 Eq 6.12 / §7.6]` |
| 支持集 | 整个半球（每帧重采样） | **有限条路径** ⇒ 可能真的出现支撑缺口（§9.1） | `[论文 Def 5.2]` |
| 存储 | 64 B reservoir，无顶点 | ~96 B reservoir + **不存顶点**（一个重连顶点 + 两个种子） | `[论文 Alg.1]` |

---

## 3 数据结构

### 3.1 `PTReservoir`（建议初版，96 B）

```cpp
// ReSTIR_PTShaderio.h —— 标量布局（不要按 std430 补 padding）
struct PTReservoir {
    float3 rcRadiance;      //  0  base path 在重连顶点之后的入射辐亮度 L（含后续所有弹射）
    float3 rcWi;            // 12  从 x_{k-1} 指向 x_k 的方向（动态场景用它找 y_{k+1}）
    uint   rcInstanceID;    // 24
    uint   rcPrimitive;     // 28
    float2 rcBary;          // 32  重连顶点的重心坐标（重算位置/法线/UV/BSDF 用）
    uint   pathFlags;       // 40  [0:7] 路径长度 D  [8:15] 采样技术 t  [16:23] ℓ_{k-1}  [24:31] ℓ_k
    uint   initSeed;        // 44  主命中点 x1 的随机状态（replay 起点）
    float  M;               // 48  置信度（受 mCap）
    float  W;               // 52  无偏贡献权重
    float  weightSum;       // 56  Σ w_i（流式阶段，Finalize 前）
    float  pHat;            // 60  p̂(Y) 在**当前接收点**的目标值（Finalize 的分母）
    float4 rcCached;        // 64  (cosθ_k^x, cosθ_k^y, 光源采样 pdf, J 的基路径部分)
    uint   rcSeed;          // 80  重连顶点处重放后续路径的随机状态（动态场景）
    uint   flags;           // 84  bit0 有效 / bit1 有 delta 顶点 / bit2 环境图终点
    uint   _pad0;           // 88
    uint   _pad1;           // 92
};
static_assert(sizeof(PTReservoir) == 96, "PTReservoir sizeof");
static_assert(offsetof(PTReservoir, rcRadiance) == 0,  "rcRadiance");
static_assert(offsetof(PTReservoir, rcWi)       == 12, "rcWi");
static_assert(offsetof(PTReservoir, rcInstanceID) == 24, "rcInstanceID");
static_assert(offsetof(PTReservoir, rcPrimitive)  == 28, "rcPrimitive");
static_assert(offsetof(PTReservoir, rcBary)      == 32, "rcBary");
static_assert(offsetof(PTReservoir, pathFlags)   == 40, "pathFlags");
static_assert(offsetof(PTReservoir, initSeed)    == 44, "initSeed");
static_assert(offsetof(PTReservoir, M)           == 48, "M");
static_assert(offsetof(PTReservoir, W)           == 52, "W");
static_assert(offsetof(PTReservoir, weightSum)   == 56, "weightSum");
static_assert(offsetof(PTReservoir, pHat)        == 60, "pHat");
static_assert(offsetof(PTReservoir, rcCached)    == 64, "rcCached");
static_assert(offsetof(PTReservoir, rcSeed)      == 80, "rcSeed");
static_assert(offsetof(PTReservoir, flags)       == 84, "flags");
```

- 字段集合对齐 GRIS Alg.1（88 B），多出的 8 B 是 `weightSum`/`pHat` 这两个 GI2 约定（把"流式权重和"与"当前接收点的目标值"显式存下来，`W·pHat == weightSum` 才能当不变量）。
  `[论文 Alg.1]`、`[本仓库实测 ReSTIR_GI2Shaderio.h:76-95]`
- **不存整条路径**：hybrid shift 只需要"一个重连顶点 + 两个种子"，replay 时按种子重走。
  `[论文 §7.4 "only requires constant storage per pixel"]` `[推断]`（本仓库的路径生成是否能在给定种子下逐位复现，需在 M0 用 i→i 自检确认）
- **每顶点存什么**：**什么都不存**。顶点由 `(x1, initSeed)` 重新 trace 得到；lobe 标签由同一条随机数序列自然复现。只有重连顶点的 `ℓ_{k-1}/ℓ_k` 存进 `pathFlags`，因为它们是双射判定的输入。

### 3.2 每像素数据

`PixelData_PT`（照 `PixelData_ReSTIR_GI2` 168 B 的结构）：`hitPos/hitNormal/outgoing/emissive/materialIndex/texCoords` + `reservoir` + `pixelData_lastFrame` 双缓冲。
`[本仓库实测 ReSTIR_GI2Shaderio.h:99-121]`

### 3.3 顶点数上限

- `maxPathLength` 是**采样参数**（path tracer 的 depth 上限），**不进 reservoir**。
- 建议首版 `maxPathLength = 8`（含 x1），可调 4–12。
  `[论文 Fig.15 的 max length 列给出 5–11]` `[推断]`（本仓库场景更小，8 够）

### 3.4 与 GI 的命名对照

| GI2 代码 | GRIS 记号 | 说明 |
|---|---|---|
| `weightSum` | `Σ_j w_j` | 流式累加，Finalize 前 |
| `W` | `W_Y` | `= weightSum / pHat` |
| `M` | `M`（置信度） | 合并相加，出口 `min(M, mCap)` |
| `pHat` | `p̂(Y)` | **当前接收点**的目标值，是除数 |
| `pHatCur`（邻居候选） | `p̂(Y_c)` / `p̂(Y_j)` | 见 §5.2，**求值点不同** |

---

## 4 Pass 分解

### 4.1 五个 dispatch（照 GI2 现有布局）

| # | pass | 输入 | 输出 | RNG 消费点 | 关掉时 |
|---|---|---|---|---|---|
| 1 | `createGBuffers`（光栅） | 场景几何 | 速度 `RGBA32F` | 无 | — |
| 2 | `initial` | G-buffer、光源、`initSeed` | 1 棵 path tree → canonical 路径 `Y_c` + reservoir | 主光线抖动、每顶点 BSDF/NEE 选择、光源采样 | 永远开 |
| 3 | `temporal` | 当前 reservoir + 上一帧（motion vector 重投影） | 合并后 reservoir | 只消费"选谁"的 1 个随机数（replay 用 base 的） | `temporalReuse=0`：整 pass 跳过 |
| 4 | `spatial` | 当前 + k 个邻居 reservoir | 合并后 reservoir（读 A 写 B） | 邻居槽选择、每候选的 replay | `spatialNeighbors=0`：整 pass 跳过 |
| 5 | `shade` | reservoir | `F(Y)·W` + 直接项 | 无（或可见性） | 永远开 |

`[本仓库实测 ReSTIR_GI2.cpp:1637-1702 的 5 个 compileSlangShader；uiRender 的 4 个 CollapsingHeader + 顶部 spp]`

### 4.2 每 pass 的 RNG 契约（最重要的一条纪律）

- **replay 必须逐位复用 base path 的随机数**：中间任何一个分支多吃一个随机数，同一个 `u` 就对应不同路径，PSS 下 `J≡1` 立即失效。
  `[论文 Eq 54]`
- 因此随机数**只允许**在三个地方消费：① 主光线抖动（每帧每像素一次）；② base path 的顶点采样（由 `initSeed` 决定，replay 时不重新抽）；③ **合并时**"选谁"的那一个（`CombineGIReservoirs`）。
- 邻居槽选择用**独立**的种子（不能与路径种子共用，否则平移相机会导致相关性）。`[本仓库实测 ReSTIRGI2 的 `seedBase` 机制]`

### 4.3 开关的语义（照抄 GI2，别用参数冒充）

| 开关 | 关掉后的行为 | **不等价于** |
|---|---|---|
| `temporalReuse=0` | temporal pass **完全不读**上一帧：`M` 保持 1，`weightSum` 只有 canonical | ≠ `maxFrames=1`（那仍合并一帧）；≠ `mCap=0`（那是出口钳制） |
| `spatialNeighbors=0` | spatial pass 不跑 | ≠ 把 k 设成 1（那还合并 1 个邻居） |
| `spatialVisibility=0` | 空间连接**不打** shadow ray | **不是优化**：`f` 丢 `V` ⇒ 阴影边界漏光，有偏，只作 A/B 诊断 |
| `accumulate=1` | 帧平均 | 与 `maxFrames>1` **互斥**（GI2 会强制关掉） |

`[本仓库实测 ReSTIR_GI2.cpp:606-608、:676-678；rendererInfo.xml:81/85]`

---

## 5 MIS 与 shift 的落地式

### 5.1 三个分支，三种求值点

$|R|=1$ 时 defensive pairwise（Eq 38）展开成：

```
C      = 1 + k                      // 候选槽位数（含被拒槽，见 §5.6）
m_c    = 1/C + (1/C)·Σ_j  p̂(Y_c) / ( p̂(Y_c) + (C−1)·p̂_{←j}(Y_c) )
m_j    = ((C−1)/C)·      p̂_{←j}(Y_j) / ( p̂(Y_j) + (C−1)·p̂_{←j}(Y_j) )
```

**注意两行的 `y` 不同**：canonical 的每一项都在 **`Y_c`** 上；每个 reuse 候选在**自己的 `Y_j`** 上。
`[论文 Eq 38 / Eq 7]`

### 5.2 会踩的坑（GI 这一轮踩过，代价是 2 天）

1. **不要用 `m_c = 1 − Σ_j m_j(Y_j)`**。`Σ_i m_i = 1` 是"同一个 y"的恒等式；各候选在自己的 `Y_j` 上求值时它不成立，`1−Σ` 会把"无效邻居的份额"塞给 canonical。
   本仓库的实测后果：k=1/2/3 偏差 +23.7/+42.5/+53.9%（闭式解夹具），修复后 −0.15/−0.14/−0.08%。
   `[本仓库实测 README.md:123；根因见 :109-121]`
2. **`p̂_{←j}(Y_c)` 必须用"邻居接收点 + canonical 路径"重算**：即用 `y_{k-1}` = 邻居的像素首次命中点，去连 canonical 的 `x_k`，并且 `wi` 要改成 `normalize(x_k^c − neighborHitPos_j)`，`J*` 也要用 `shiftJacobian(receiverCur, neighborHitPos_j, x_k^c, canonicalNormal)` **重新算**，不能复用候选自己的 `J_j`。
   `[本仓库实测 README.md:118-121]`
3. **canonical 项的可见性**：`p̂_{←j}(Y_c)` 也必须过 `V(x1_j, x2_c)`。漏了它，被挡的移位仍给出正目标值，把份额从 `m_c` 里扣走，而它自己的 `w_j=0` ⇒ 那块能量无人认领。
   本仓库实测：漏 V 只让全图能量低 0.83%，但影响 `p̂(Y_c)>0` 像素的 37.4%，**受影响像素反而比平均更亮**。
   `[本仓库实测 README.md:131-138]`
4. **PT 里这条 V 是逐顶点连接**，不只重连段：任何 `x_i ↔ x_{i+1}` 的连接都要 V，包括 replay 出来的段（因为 replay 不保证不穿墙）。
   `[论文 App.B "always considers visibility between vertices"]`

### 5.3 Shift 与 Jacobian

- **重连段**：`J = cosθ' d² / (cosθ d'²)`，**余项带符号**，`cos ≤ 0` 判失败（不是取绝对值——那是 ReSTIR GI Eq 11 的写法，会漏光）。
  `[论文 Eq 52]`、`[本仓库实测 ReSTIR_GI2_common.slang:282-320 的四类拒绝码]`
- **replay 段**：PSS 下 `J ≡ 1`。**这不是近似，是定义**——同一个 `u` 生成同一个方向序列。
  `[论文 Eq 53-54]`
- **hybrid 的 PSS 总 Jacobian**：`|∂ū^y/∂ū^x| = |∂ū^y_{k-1}/∂ū^x_{k-1}| · |∂ū^y_k/∂ū^x_k|`，第一项 = `(p^y_{k-1}/p^x_{k-1})·|∂ω^y/∂ω^x|`，第二项 = `p^y_k/p^x_k`。
  `[论文 Eq 6.16-6.18]`、`[本仓库实测 doc04.txt:3201/3266/3281 与 `资料/ReSTIR_PT_资料整理.md` §9.7 逐项一致]`
- **自查**：① `y1 = x1` 时 `J=1`；② 交换新旧接收点重算，两次之积 = 1；③ `x_k = y_k` 是光顶点时丢掉第二项。
  `[资料/移位映射与雅可比行列式.md §9.1]`

### 5.4 路径贡献 `F(Y)`

```
F(Y) = β · m_t(ω_k) · f( y_{k-1} → y_k )/p(ω^y_{k-1}) · f( y_k → y_{k+1} )/p(ω^y_k) · L
```
`β` = offset 子路径 `[y2..y_{k-1}]` 的吞吐（随 replay 边走边乘）；`m_t` 是光源采样技术的 MIS 权重（`y_{k+1}` 不是光顶点时为 1）。
`y_k` 自己是光顶点时去掉第二个分式，`m_t(ω^y_{k-1})`。
`[论文 p.33 的 F(Y) 与脚注 10]`

**与 GI 的差别**：GI 的 `f = bsdf·cos·radiance`（radiance 是烘焙的第二跳入射），PT 的 `f` 是**整条前缀的乘积累加**，不能再"烘焙一个 radiance"了事。

### 5.5 什么时候必须判失败（`w=0`，不是跳过）

| 情形 | 判据 | 依据 |
|---|---|---|
| 重连顶点不可连 | 距离 < `d_min` 或粗糙度 < `alpha_min`（三个顶点都要过） | `[论文 Eq 6.6-6.11]` |
| 存在更早的可连顶点 `k' < k` | 双射被破坏 | `[论文 §7.5]` |
| 背面 | `cos ≤ 0` | `[论文 Eq 52 的符号]` |
| lobe 不存在 | `ℓ_{k-1}` 在 `y_{k-1}` 上不存在 | `[论文 §7.6]` |
| 落到 `p̂` 支撑外 | `p̂(Y)=0` | `[论文 §4.3 的 w>0 条件]` |
| 顶点被遮挡 | `V=0` | `[论文 App.B]` |

失败时该候选**以 `w=0` 参与合并**，`C` 仍加 1（`C` 不允许依赖样本内容，否则偏差随场景变化）。
`[本仓库实测 README.md / 指南 §8.2 的 C=1+k 口径]`

---

## 6 参数与默认值

| 参数 | 首版值 | 依据 | 备注 |
|---|---|---|---|
| `mCap` | 20 | `[论文 §8.3]`、`[本仓库实测 GI2 默认 20]` | 有偏设计，不要当正确性旋钮 |
| `spatialNeighbors` | 4 | `[本仓库实测 939dbe6，GI 上偏差 ≤0.2%]` | 论文实时版是 3；4 是本仓库实测过的值 |
| `spatialRadius` | 20 px | `[论文 §8.3]` | 改半径要重启（偏移表在 init 烘） |
| `d_min` | 场景尺寸的 1%–5% | `[论文 §8.3]` | 绝对值必须按场景调；先给 1% |
| `alpha_min` | 0.2（per-lobe GGX roughness） | `[论文 §8.3]` | 本仓库没有 GGX `alpha` 的直接读数，需从材质 `roughness` 映射 `[推断]` |
| `maxPathLength` | 8 | `[推断]` | 见 §3.3 |
| canonical 样本数 $\lvert R\rvert$ | 1 | `[论文 §8.3]`（"两者都取 1"） | 树内多长度候选靠不相交自动 `m=1` |
| 初始 path tree 数 | 1 | `[论文 §8.3 实时版]` | 离线才 32 |

---

## 7 验收：绝对参考从哪来（本节最关键）

### 7.1 先修参考可信度，否则后面全是自欺

**三个已知坏点，按危害排序**（2026-12-09 M-1 实测结论）：

1. **`maxDepth = 1` 的 PT 不是"同跳数参考"**。NEE 的 MIS 分母 `p_nee + p_bsdf` 里，BSDF 那一半要**第 2 个 segment** 才存在（`pathTracingNEEShaders.slang:107/224`），所以 `maxDepth=1` 时权重退化、系统性偏暗：实测 **−6.7%**（1×1 灯）/ **−48.5%**（16×16 灯）。
   ⇒ **PT 参考必须 `maxDepth = 2`**。这也意味着本仓库历史上任何"对 `maxDepth=1` 的 PT"做的绝对比较都带这一项偏差，引用时要重判。
2. **`NEE_MAX_SAMPLE_NUM = 1`**（`pathTracingCommon.slang:18`）：PT 的 NEE 只采 `lights[0]`（`lightNum = min(numLights, 1)`）。
   ⇒ 多灯场景的 PT 参考会**丢灯**，不能当绝对真值。单灯场景不受影响。
3. **`veach-ajar` 其实是单灯**：`sceneInfo.xml:373` 只有一盏 area 在生效，那盏 directional 在 `:379-385` 的 `<!-- -->` 里。
   ⇒ 它**不受**第 2 条影响，可以作为单灯参考（但仍要过第 1 条与灯功率断言）。
   ⚠️ 本文旧版写"veach-ajar 2 灯"是把注释块数进去了——**数灯必须排除 `<!-- -->`**。

`[本仓库实测 pathTracingCommon.slang:18；resources/veach-ajar/sceneInfo.xml:369-386；build/logs/restir_pt/VERIFY_M-1.md]`

### 7.2 候选夹具逐个体检

| 场景 | 活跃灯数（实测，**已排除注释块**） | 有遮挡 | 有闭式解 | 能当 PT 绝对参考吗 |
|---|---|---|---|---|
| `restir_gi2_analytic` | **1**（area） | 否（2 块面正交） | **是**（直射项，k=0 实测 0.998） | **能**（M-1 实测 PT/闭式解 1.000077） |
| `restir_gi2_analytic_f90` | 1（area） | 否 | 直射项同上 | 能（交叉验证用；M-1 实测 0.999583） |
| `restir_gi2_analytic_rough` | 1（area） | 否 | 否（roughConductor） | 只能判"k/k0 < 0.2%"这类相对量 |
| `ReSTIR_Test_Scene` | 1（area）**但坏**：`<light>` 的 `instanceRef` 指向被注释掉的实例（`<light>` 在 `:413-418`，`:417` 的 `instanceRef id="Light_white"` 指向 `:371-379` 的实例，而那个实例落在 `:370-406` 的注释块里）⇒ 功率断言 = inf | 是（地板 + 多物体） | 否 | **不能直接用**——要先修场景或换场景 |
| `simpleTest` | 1（area） | 弱 | 否 | 只做 smoke |
| `nvvk` | 1，但是 **`type="point"`** | 否 | 否 | **不建议**：点是 delta 灯（`pdf=1`），PT 与 GI 两侧都支持（`pathTracingCommon.slang:341`、`ReSTIR_GI2_common.slang:781`），但两边走的是**同一套 delta 采样**，"一致"几乎是同义反复，且没有闭式解 ⇒ 只能当 smoke |
| `veach-ajar` | **1**（area；directional 在 `:379-385` 注释里） | 是 | 否 | **能**——单灯 + 有遮挡，是最接近真实场景的参考；前提是 `maxDepth=2` + 线性域 |
| `restir_gi2_multilight` | 1（名字误导，实测 1 area） | — | 否 | 只做命名坑提醒 |
| `restir_gi2_multilight_dim` | **2**（area） | — | 否 | 只能配合 `lightMask` 逐盏对比（**不能**当绝对参考，§7.1 第 2 条） |

`[本仓库实测：逐 sceneInfo.xml 数活跃 <light>（剔除 `<!-- -->`），并用启动日志的 numLights 交叉核对]`

### 7.3 必须先造的两样东西

1. **发光三角形光表**（PT 刚需）。`SceneInfo.lights[]` 上限 `LIGHT_COUNT = 2`，路径终点若停在发光三角形上却没被采样，`p̂` 与 pdf 对不上。
   首版可以**先不做**发光三角形，但那样只能跑 analytic 系列（`ReSTIR_Test_Scene` 的灯引用是坏的，见 §7.2）。
   要做，方案 A（均匀 + 别名表，面积 pdf → 立体角 pdf 换 `cos/r²`）是无偏且最简单的。`[推断]`
2. **一个"多跳 + 单灯 + 有遮挡 + 灯合法"的夹具**（§7.2 里没有一个同时满足"灯合法 + 有遮挡"）。
   首选**修 `ReSTIR_Test_Scene`**（把 `:370-406` 的注释块解开，或在 `:417` 改指向一个活实例）；
   若不想动既有场景，就**新建** `resources/restir_pt_*`（新目录不算改既有资源，见 §12）。新场景必须先过灯功率断言（§7.5）。

### 7.4 绝对参考的**三级链条**（这是 M-1 的核心）

```
闭式解（analytic 直射项）
   ↑ 已验证到 −0.2%（k=0，GI2）
GI2（k=0，spatialNeighbors=0，maxFrames=1+ACCUMULATE=1）
   ↑ 待建：PT 与 GI2 在同一场景、同一帧数下必须一致
PT（useNEE=true，单灯场景）
```

- 第 1 级已有：`0.998`（`README.md:95`）。
- 第 2 级已有：GI2 k=0 对闭式解 −0.2%。
- **第 3 级是本轮要建的**：在单灯场景上，PT(4096 spp) 与 GI2(无偏锚点) 的**线性能量比**必须落在 ±2%。两者都不完美，但它们的**采样路径完全不同**（PT 走整路径，GI 走 x2 烘焙），一致就是强证据。
  `[推断]`（±2% 的门限来自 GI2 的实测漂移：同帧跨构建 0.7%、口径差最多 8pp，所以 2% 是"能分辨结构性错误"的下限）

### 7.5 参考图的硬约束（照抄 GI2 的护栏）

- **`maxDepth = 2`**：`maxDepth=1` 时 NEE 的 MIS 分母缺 BSDF 那一半，实测偏暗 6.7%（1×1 灯）/ 48.5%（16×16 灯）。参考图必须用 `maxDepth=2`。`[本仓库实测 VERIFY_M-1.md]`
- **灯功率断言**：按 `instanceRef` 配 `instanceRef` 断言 `<light>.emissive × intensity == <material>.emissive`，打印三者，不一致就退出。本仓库因漏了这条踩过 8× 与 10× 两次。
  `[README.md:204-205]`
- **帧数**：`PT_SAVE_FRAME=511` 才是"512 个样本"（帧号 0..511）。`[README.md:203]`
- **线性域**：能量比对必须用 `PT_SAVE_LINEAR` 的 RGBA32F 文本，不能用 8bit tonemapped。`[本仓库实测 PathTracingRenderer.cpp:488-499]`
- **provenance**：参考图必须记录 `useNEE`、实际编译的 shader、灯/材质数值、帧数。`[README.md:205]`
- **权威参考固定为** `build/logs/restir_pt/pt_reference.png`（`restir_gi2_analytic`，127,142 B）与其 `pt_reference_linear.txt`；两个文件在 `build/logs/restir_pt/runs/PT_REF_ana_*` 有同 hash 副本。
- **`_bin/Release` 下的同名 `pt_*` 不是 M-1 参考**：那是 veach-ajar 的 4096 帧件（2026-12-09 已改名为 `pt_reference_veachajar.png` / `pt_linear_veachajar.txt`），不要拿它来对。

---

## 8 每个里程碑的门槛

> 通用规则：**"视觉正确"不算判据**。每条都要给"绝对判据 + 门限 + 反例"。上一轮的反面教材是"看起来还行但收敛到错的地方"。

### M-1 参考可信（0 行渲染器代码，只做夹具与基线）

| 判据 | 门限 | 反例（算 FAIL） |
|---|---|---|
| 场景单灯 | 启动日志 `numLights == 1` 且 == 场景 `<light>` 数 | 日志 `numLights=2` 还继续 |
| 灯功率一致 | 三者比值 == 1（±1e-6） | 差 8×/10× |
| PT 参考图存在且非黑 | `pt_reference.png`，`meanLum > 5.1`（0–255 量纲） | 文件缺失 / 全黑 |
| 三级链条第 3 级 | `PT(4096)` vs `GI2(锚点)` 线性能量比 ∈ [0.98, 1.02] | 差 > 5% |

### M0 1 spp 路径，无复用

| 判据 | 门限 | 反例 |
|---|---|---|
| 与参考一致 | 闭式解直射项 ∈ [0.98, 1.02]（analytic） | 平台在 0.9 或 1.1 |
| 自洽 | `\|W·pHat − weightSum\| / weightSum < 1e-6` 全像素 | 有 NaN / 1e-3 级 |
| 与 GI 一致 | 与 GI2 k=0 同帧线性能量比 ∈ [0.98, 1.02] | 差 > 5% |
| 无复用退化 | `temporalReuse=0 ∧ spatialNeighbors=0` 两次独立 run 逐字节相同（SHA256） | 不同 ⇒ 有未初始化/竞态 |

### M1 temporal

| 判据 | 门限 | 反例 |
|---|---|---|
| 静态 Talbot 自检 | `m_prev == c/(1+c)`，c=min(M,mCap) | 偏差 > 1e-6 |
| 收敛 | 4096 帧 vs 512 帧的线性能量比 ∈ [0.99, 1.01] | 漂移 > 2% |
| 关掉等价 | `temporalReuse=0` 的输出 == M0 输出（逐字节） | 不同 ⇒ 关不干净 |
| **M-cap 是设计性偏差** | 记录 4096 帧的平台偏移与支撑率，**不判 PASS/FAIL** | 拿它当回归门 |

### M2 spatial（重连-only，J 强制真实值）

| 判据 | 门限 | 反例 |
|---|---|---|
| canonical 指纹 | `E[m_c]` 按 `q_c=0/1/2/3` 分组 == `1/C+q_c/C²`（`C=1+q_c`），偏差 < 1% | 用 `1−Σm_j` 算出来的指纹（会整体偏高） |
| 绝对偏差 | analytic k=1..4 对闭式解 ≤ 0.5% | > 2% |
| k=0 退化 | `spatialNeighbors=0` 与 M1 逐字节相同 | 不同 |
| 关掉等价 | `spatialVisibility=0` **不参与**判据（有偏） | 拿它当优化证明 |

### M3 hybrid shift（replay + 重连 + lobe 标签）

| 判据 | 门限 | 反例 |
|---|---|---|
| 双射自检 | `i→i` 恒等 shift：`J=1`（<1e-4）、lobe 序列逐位相同 | lobe 序列不同 ⇒ 没拷 `ℓ_{k-1}` |
| 互逆 | 交换新旧接收点，两次 `J` 之积 == 1（<1e-4） | 0.5 或 2 |
| 拒绝分类 | 四类拒绝码（背面/距离/非有限/空）各自计数 > 0 且可解释 | 全落进"其它" |
| 画质 | 与 M2（纯重连）比，glossy 夹具的能量变化 ≤ 2% 且**方向可解释** | 整体变亮 > 5% |

### M4 PSS 记账

| 判据 | 门限 | 反例 |
|---|---|---|
| replay ≡1 | 在 replay-only 段上算 PSS Jacobian，恒 == 1（<1e-6） | 0.97 之类 |
| 全式一致 | `J_total`（Eq 6.16-6.18）与"逐顶点连乘"实现互相一致（<1e-5） | 差 1% |
| 端到端 | analytic/`ReSTIR_Test_Scene` 上 k=1..4 的绝对偏差 ≤ 0.5% | 仍随 k 单调增大 ⇒ 还有份额错 |
| 回归 | 6 个 SHA（`spatialNeighbors=0`）不变；`spatialNeighbors=4` 与 M3 同帧比 ≤ 2% | SHA 变了 |

---

## 9 风险清单

### 9.1 支撑覆盖（PT 特有的真风险）

GI 的 canonical 每帧在整个半球重采样，`p̂=0` 只是命中率问题（方差）。**PT 的候选是有限条路径**，
`supp p̂` 若不被 `∪ T_i(supp X_i)` 覆盖，就会**收敛到偏暗的固定值**。
- 判别法：帧数 ×10，若还收敛到同一点 ⇒ 支撑缺口；若残差按 1/√N 掉 ⇒ 只是方差。
  `[本仓库实测指南 §8.2 的判别句；README.md:139-143]`
- 必须做：树里**每个长度 D 至少一条**候选（否则该长度的路径空间整段不可达）。

### 9.2 M-cap 的设计性偏差

`M ≤ 20` 是有偏设计（GRIS §6.4 明确列在有偏列）。它会限制旧样本的话语权，也会限制**近似误差的累积长度**。
不要为了"更准"把它调大——GI 那一轮已证明提升到 80 没有降噪收益（`M_cap` 矩阵负结果）。

### 9.3 公共 shader 的 NEE 上限

`NEE_MAX_SAMPLE_NUM = 1` 是**公共代码**（`pathTracingCommon.slang:18`），改它会影响所有 PathTracing 系渲染器。
- **第一版不动它**：把验收限定在单灯场景。
- 要多灯，用 `lightMask` 逐盏对比再加权叠加（README 建议的方案 A）。

### 9.4 GBK 文件不能整文件重写

`src/renderer/Renderer.cpp`、`src/common/Scene/*`、`src/feature/*` 多数是 GBK。只做最小范围替换，新增文件用 UTF-8。
`[AGENTS.md]`

### 9.5 `.spv` 缓存是伪命题

现行渲染器走 `compileSlangShader(path, {})`（`ReSTIR_GI2.cpp:1637-1702`），**每次从源码编译、不读不写 `.spv`**。
"改 shader 没效果"的首查项是 **stderr 里的 `Error compiling`**，不是删 `.spv`。编译失败不中断，表现为黑图/花屏。
`[本仓库实测 Shader.cpp:8-32；AGENTS.md 已同步]`

### 9.6 其它

- **replay 的确定性**：若路径 trace 里用了任何"帧相关"的量（如 `Application::time`、上一帧缓冲），replay 就不逐位可复现，PSS 记账全盘失效。M0 的 i→i 自检就是查这个。
- **reservoir 体积**：96 B × 2 缓冲 × 1080p ≈ 400 MB（外加 G-buffer 2×33 MB）。显存不够时先降分辨率，别先砍字段。
- **`float3` 不是 16 B**：按 std430 补 padding 会让 C++ 与 Slang 偏移分叉，症状是"参数怎么调都没反应"。用 `static_assert(offsetof)` 钉死。

---

## 10 不做的事（第一版边界）

| 不做 | 为什么 | 什么时候做 |
|---|---|---|
| 降噪（SVGF/FLIP） | 会把有偏掩盖成"看起来好" | 偏差验证通过之后 |
| 自适应采样 / ReGIR / 光源 BVH | 与正确性正交 | 性能阶段 |
| 体积介质 | 需要 volumetric shift map，论文明确列为 future work | 不做 |
| 多 canonical（$\lvert R\rvert>1$） | 公式要换成通用形式，收益未验证 | 不做 |
| 发光三角形光表 | 见 §7.3；第一版用解析面光场景代替 | 需要跑任意场景时 |
| 改 `NEE_MAX_SAMPLE_NUM` | 影响全局 | 若必须，单独一轮 |
| 多 pass 空间复用（>1 轮） | 需要额外缓冲，收益未验证 | 不做 |

---

## 11 `[推断]` 汇总

以下全部是本文的工程判断，**没有**论文或本仓库实测支撑，不得当结论引用：

1. §1：PT reservoir 96 B 的字段划分与大小。
2. §3.3：`maxPathLength = 8`（论文给 5–11，本仓库未测）。
3. §5.1-5.2 里"PT 也要把 canonical 项拉到 `Y_c` 上重算邻居目标值"——GI 已实测必要，PT 是同理外推。
4. §7.4："±2% 门限能分辨结构性错误"这个具体数字（来自 GI2 的 0.7% 漂移与 8pp 口径差，取值是判断）。
5. §7.4 第 3 级链条本身（PT vs GI2 一致 ⇒ PT 可信）是**推理**，不是已证事实；GI2 本身也只在直射项上有闭式解。
6. §9.1：树里"每个长度 D 至少一条候选"能避免支撑缺口——未实测。
7. §6：`alpha_min` 从材质 `roughness` 映射到 GGX `alpha` 的具体换算（本仓库没有现成读数）。

---

## 12 编辑边界（硬约束）

**默认：只允许修改 `src/renderer/ReSTIRPT/` 下的文件。** 这条是硬约束，不是建议——跨目录改动的连带影响
（别的渲染器、公共 shader、CMake、xml 默认值）在这个仓库里已经造成过多次"改了 A 坏了 B"。

### 12.1 唯一例外：注册新渲染器必须碰的两个公共文件

| 文件 | 允许改什么 | 谁改 | 怎么改 |
|---|---|---|---|
| `src/renderer/Renderer.cpp` | **只新增 4 行 ASCII**：`#include`、enum 成员、`RendererTypeMap` 一项、`switch` 一个 case | **orchestrator 独占**（coder 不准碰） | 它是 **GBK**：只做最小范围插入，绝不整文件重写 |
| `rendererInfo/rendererInfo.xml` | **只新增一个 `<ReSTIR_PT>` 块**（`spp` / `maxFrames` / `mode` / `saveFrame` / 复用开关 / `mCap`） | **orchestrator 独占** | 不改其它渲染器的块、不调 `<resolution>` 与 `<sceneXML>`（换场景用 env，或临时改后立刻还原） |

除此之外**一律不动**，尤其：

- `src/renderer/ReSTIRGI/`、`src/renderer/ReSTIRGI2/`（前者是缺陷样本，后者是 PT 的骨架参照，都只读）；
- `src/common/**`、`src/feature/**`（含 `pathTracingCommon.slang` 的 `NEE_MAX_SAMPLE_NUM`）；
- `third_party/**`、`.gitignore`、`CMakeLists.txt`（根 CMake 是 `GLOB_RECURSE`，新增文件不用改）；
- 其它渲染器目录、`resources/**` 的既有场景（要造夹具就**新建** `resources/restir_pt_*`）。

### 12.2 机械检查（每个 gate 都要跑，不靠自觉）

```powershell
git -C C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk status --short
git -C C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk diff --name-only
```

判据：**出现的路径要么在 `src/renderer/ReSTIRPT/` 下，要么恰是上表那 2 个文件**。出现第三个路径 = FAIL，
立即停并报告，不要"顺手改回来"（那会掩盖问题）。

verifier 在 `VERIFY_M<n>.md` 里必须贴这两条命令的输出，reviewer 独立复核一次。

### 12.3 例外怎么用才不出事

1. **一次性**：4 行注册 + 1 个 xml 块在**同一个 commit** 里做完，之后不再回到这两个文件。
2. **与功能改动分开提交**：注册那次 commit 不含任何算法改动，方便 `git revert` 单独回退。
3. **先注册、后写 pass**：M0 之前就把名字占上（`ReSTIR_PT` 当前未被占用），后面所有调试都对着真实入口。
4. 如果某一步**确实**需要动白名单外的文件（例如非改 `NEE_MAX_SAMPLE_NUM` 不可），**停下问人**，
   不要自己开例外——这正是审计里 C1/C6 那类"一处改动、十处文档失效"的源头。

> M-1（参考可信度）**天然满足**这条约束：本轮 0 行渲染器代码，产出全在 `build/logs/restir_pt/`。

---

## 附录 A 与现有文档的分工

| 文档 | 回答什么 |
|---|---|
| `ReSTIR_PT_资料整理.md` | 理论：RIS/GRIS 为什么对、Eq 36/37/38/52/53/54 怎么推 |
| `移位映射与雅可比行列式.md` | 只讲移位与 Jacobian（§4 重连推导、§5 PSS、§6 记账、§9 自检） |
| `ReSTIR_工程落地指南.md` | 仓库里长什么样：API、数据布局、pass 图、MIS 落地式、已知缺陷 |
| `ReSTIR_GI_多Agent实施手册.md` | 怎么组织多 agent 做（角色/权限/交接物/里程碑） |
| **本文** | **PT 这一轮从哪开始、每步判什么** |

**本文不重复**：Eq 38 的推导（见指南 §8）、hybrid shift 的形式定义（见理论 §9.4）、PSS Jacobian 的逐项（见理论 §9.7 与移位映射 §5）、多 agent 流程（见手册）。
