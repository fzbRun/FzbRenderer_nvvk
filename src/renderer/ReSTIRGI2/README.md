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
    <spatialNeighbors value="4"/> <spatialRadius value="20"/> <spatialVisibility value="1"/>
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

**已知特征（中性事实）**：默认 1 spp 预览明显更暗更噪（`veach-ajar` f31 的 **8bit tonemapped `meanLum`** ≈48 vs NEE 路径 ≈105），
**tonemapped 收敛值不受影响**（线性 HDR 能量比是另一回事，见 §2）。要平滑预览用 `RESTIR_GI2_NEE_X1=1`（NEE 路径 512 帧即收敛）。

**`accumulate` 与时间复用互斥**：`maxFrames > 1` 时 `preRender()` 会把 `accumulate` 强制改回 0
（`ReSTIR_GI2.cpp:900`，V8/D6）。想用帧平均必须 `<maxFrames value="1"/>` 并**重启**（`maxFrames` 无 env，是 init 时读的）。
当前 UI 是"点击后静默回滚"，属待修项（见 §6 U5）。

**无偏锚点只有一条**：`maxFrames=1 + ACCUMULATE=1`（逐帧独立 + 显式均值）。
时间复用下 `accumulate` 被强制关掉（V8）；**即使放开，平均的也是"有偏的单帧估计"，不构成无偏锚点**。
`k=0/1/2/3` 的"收敛值两两一致"验收**只能在这条锚点上做**（依据 `资料整理.md:1640` GRIS §6.5：
无偏列 = 关闭时间复用 + 显式均值，"实时 M-cap 限制记忆"在**有偏**列）。

---

## 2. 正确性现状

全部 **4096 帧**、`mode=1`、对 `PT(useNEE=true, maxDepth=1)`（同跳数）。
**下表是 8bit tonemapped 均值比（`meanLum` 之比），不是线性能量比**：同一批数据在线性 HDR 下
`k=0` 是 **1.1136**（全部像素）/ 1.1194（16×16 块掩膜，块内像素和）、`k=3` 是 **1.2046**（见 §3）。
旧标签 `Σours/ΣPT` 会让人误读成能量比，已更正。

| 配置 | **tonemapped 均值比**（8bit `meanLum` 之比，旧标签 `Σours/ΣPT`） | **块中位比**（16×16，tonemapped） |
|---|---|---|
| **默认 k=0** | **0.9921** | 0.9943 |
| k=1 | 1.0487 | 1.0631 |
| k=2 | 1.0858 | 1.1194 |
| k=3 | 1.1073 | 1.1519 |
| NEE 路径（`neeAtx1=1`） | 0.9951 | 1.0015 |

（块中位比的掩膜沿用旧归档脚本：**PT 参考块中位 > 2 灰度、跳过双方饱和 ≈254.5**；这几格未在本轮重新生成。
线性域的对应值见 §3，口径不同不可互换。）

**头号自证**：两个**独立估计量**（BSDF 0.9921 vs NEE 0.9951，同为 tonemapped 口径）收敛到 **0.3%** 以内。两条路径的采样方式完全不同，
却不依赖任何外部渲染器约定地对上——比"对 PT 一致"更硬。
**注意**：它只证明两条采样路径在 tonemapped 统计上一致；**不能**当成线性 HDR 能量一致性的证据
（BSDF 路径 k=0 的线性能量比是 1.1136，NEE 路径的线性值未测）。

**两个口径不要混用**：

| 口径 | 配置 | 参照物 | 回答 |
|---|---|---|---|
| **绝对正确性** | **无偏锚点（`maxFrames=1` + `ACCUMULATE=1`）** | **闭式解 fixture（解析值）** | **绝对偏差，不依赖 PT 的灯集/跳数/帧数/tonemap 约定** |
| 正确性（相对） | ≥4096 帧（无偏锚点优先） | PT，有真值但有约定风险 | 估计量对不对 |
| 回归哨兵 | 默认配置、固定 `SAVE_FRAME` | 上一版本 6 个 SHA，无真值 | 画风有没有漂 |

**`1 spp + 8bit tonemap` 的均值不能判对错**（凹映射 + 方差会系统性压低它）。

---

## 3. spatial 复用 `k>0` 的偏差（**已修复 2026-12-08**；修复前线性块中位 **+51.5%** / 线性全局 **+8.2%**）

**默认值已翻回 `spatialNeighbors = 4`**（`rendererInfo.xml`，commit `939dbe6`）：修复后 k=1/2/3 的偏差 ≤0.2%，
`k>0` 剩下的代价只是性能。下面保留修复前的实测数字与排除过程，作为历史与方法记录。

- **事实（按域分开，别混用）**：`k3/k0` = **+11.6%（tonemapped 全局）** / +15.9%（tonemapped 块中位）/
  **+8.2%（线性全局，1.1136→1.2046）** / **+51.5%（线性块中位，0.9908→1.5012）**。
  旧文档的「+12.0%（全局线性）」其实是 tonemapped 全局，标签错误。
  **4096 → 16384 帧不衰减**（tonemapped 1.116 → 1.120）⇒ 不是收敛问题。
  逐像素 `k3/k0`（**线性域、累积 dump**）：中位 **1.48**、p10 1.16、p90 1.77 ⇒ **被照亮表面普遍 ~1.5×**；直接可见发光板 ratio ≈1.0 且占能量大头，把**线性全局**稀释到 +8.2%。
- **绝对锚点（2026-12-07，闭式解）**：`restir_gi2_analytic`（1 灯 + 2×2 接收面，几何从 dump 的 `hitPos` 与
  log 的 `light[0]` **实测**）：k=0 对闭式解 = **0.998**（−0.2%，2% 门 PASS）、k=1/2/3 = **1.234/1.422/1.536**
  （相对 k=0：+23.7% / +42.5% / +53.9%）⇒ spatial 偏差被**绝对参考**确认，且是**全局乘性增益**
  （按期望值 E 四分位分箱 1.48–1.54，近/远 1.50/1.54）。
- **已排除（实测，不是推理）**：`M` 取"有效源数"（方向相反）；除数域错误（`ReSTIR_GI2_spatial.slang:359-361`
  合并前已把 `pHat` 覆盖为当前域）；
  可见性（`vis=0` 无改善）；`J` 方向（`J_j` p50 = 0.9997）。
- **只能作废、不能算排除**：`p̂_j·W_j`（**线性**）无界（邻域上界 ≈80，但疑似 `mCap` 副作用）；`m_c` 双算（与论文 **代数恒等**，该检查恒真）。
- **代码与论文逐字一致**：重采样权重 Eq.19 / MIS 分子分母 Eq.38 / 最终除法 Eq.22 ⇒ **不是公式选择问题**。
  空间复用按 GRIS §8.3 就是 Eq.38（defensive pairwise），**Talbot(Eq.36) 只用于时间复用**——别再"换 Talbot"。
- **Step 2 已验证（2026-12-07）**：`W_j·p_source_j = 1` 精确成立（max 1.96e-7，n=54,458）⇒ **W 定义与 pdf 口径无问题**；
  `ρ_j` 与 `m_j` 无关（Spearman −0.082，ρ 十分位的 mean `m_j` 0.192→0.184）⇒ **「高 ρ 拿大 m」不成立**；
  但 mean `W_j` 随 ρ 从 0.31 涨到 14.3、`m_j` 不补偿 ⇒ 尾部由 **W 的尺度不变性缺口**主导（`w_j ∝ ρ`）。
- **符号会翻转**：Phase 0（时间复用**开**、`p̂` 不含 cos）在 **线性** reservoir 项上是 **偏低 −23%**。引用必须带口径。

### 机制（2026-12-08，最终）：canonical 的 MIS 权重求值口径错误

- 现行 A：`misWeightCur = clamp(1 − Σ_j m_j(Y_j), 0, 1)`（各邻居在自己的 `Y_j` 上求值）。它不是 `m_c`
  在任何 y 上的值：Eq 38 的 canonical 分支要 **`m_c(Y_c)`**（同一 y = canonical 的样本）：
  `1/C + (1/C)Σ_j p̂(Y_c)/(p̂(Y_c)+(C−1)p̂_←j(Y_c))`。差别只在“某邻居无效”时暴露：邻居无效时 A 给 1
  （吸收了无效邻居的份额），B 给与邻居有效性无关的 `m_c(Y_c)`。
- A 的解析偏差：命中帧恒输出 `L_e`（与有效邻居数无关）⇒ `bias = (1−F_C)·k²/(k+1)²`（两个夹具实测一致）；
  B 的 `m_c` 随 canonical 项有效数 `q_c` **递减**（`C = 1+q_c` 时 `m_c = 1/C + q_c/C²`），空帧补不回来 ⇒ **无偏**。
  注意这是 `m_c` 的关系，不是整像素 `E[v]` 的关系：`v = weightSum` 还含 `Σ_j w_j`，方向相反（见下）。
- **修复（2026-12-08）**：对每个邻居补一次 `p̂_j(T_j^{-1}(Y_c))`（邻居接收点 + canonical radiance + 邻居
  material/normal/outgoing/TBN，`wi*=normalize(x2_c−neighborHitPos_j)`）与 `J*=shiftJacobian(receiverCur,
  neighborHitPos_j, x2_c, canonicalNormal)`（不复用 `candidate.jacobian`），用同一 y 求 `m_c`；
  `p̂(Y_c)==0` 早退（`m_c=1/C`，`w_c` 恒 0）。`m_j(Y_j)/w_j/J/W` 未动。
- **验收（`build/logs/restir_gi2/VERIFY_canonical_mis.md`）**：`analytic_f90` k=1/2/3 从 +2.58/+4.59/+5.81%
  → **+0.001 / −0.0004 / +0.0007%**；`analytic` 从 +23.7/+42.5/+53.9% → **−0.15 / −0.14 / −0.08%**；
  roughConductor k/k0 <0.2%；`spatialNeighbors=0` 的 6 个基线 SHA 不变。
- **指纹（判据 3，2026-12-08 重做）**：按 `pLeftCanon>0` 的个数 `q_c` 分组（dump 的 `m_c` 列，`analytic` k=3），
  实测 `E[m_c] = 1.0000 / 0.7516 / 0.5576 / 0.4381`（`q_c` = 0/1/2/3，n = 7/169/641/6640），
  闭式解 `1/C + q_c/C²` 为 `1 / 3/4 / 5/9 / 7/16`（该 run 里每个槽位的 canonical 项都有效，
  故 `C = 1+q_c`），最大偏差 0.36%（p̂ 各处略不等）
  ⇒ **canonical 分支确实在同一 y = Y_c 上求值**。
  注意：不能用 `E[v]` 或 `1−Σ_j m_j` 做这个判据——前者的方向是反的（`v` 含 `Σ_j w_j`），后者正是被否掉的量。
- **canonical 项的可见性（2026-12-08 补，12-09 已验证）**：`p̂_j(T_j^{-1}(Y_c))` 原来没做 `V(x1_j, x2_c)`，
  被挡的移位仍给正的目标值 ⇒ 它把份额从 `m_c` 里扣走，而它自己的 `w_j` 是 0（第一轮的 `visible` 门已经拒了）
  ⇒ 那块能量无人认领。现在这条移位也过 `visibleToSample`（同一个 `spatialVisibility` 开关），被挡的单独记
  `rejCanonicalOccluded`，写在 `canonMis.w`（dump 第 61 列）。
- **量级（veach-ajar，同一二进制只换 shader，k=4）**：`canonMis.w > 0` 的像素占全图 **0.311%**，但在
  `pHatCanonical > 0` 的像素里占 **37.4%**；全图 `sum(lum)` 只涨 **+0.83%**；受影响像素的中位亮度 43.2
  （`pc>0` 全集 31.4，全图 0）⇒ **它修正的是亮像素上的份额记账，不是可见亮度**。别拿它解释"遮挡区偏黑"：
  受影响的恰恰是比平均更亮的像素。
- **支撑集是完整的**：`pHatCanonical == 0` 出现在 97.95% 的像素上（veach-ajar），其中 94.46% 连邻居也没有
  有效目标（`weightSum == 0`）。这是**单帧命中率**：默认 `neeAtX1 = 0`，直射光只来自"BSDF 射线命中发光体"，
  该场景单样本命中率约 1%，5 个样本全不中的概率 ≈ 94.5%（与实测吻合）。canonical 每帧在整个半球重采样，
  所以这是**方差**（累积 N 帧残差 ~1/√N），不是支撑缺口。真缺口只会在"丢弃 `p̂=0` 的 canonical 样本"或
  "canonical 被限制成有限条路径（PT 的 path tree）"时出现，症状是收敛到偏暗的固定值。
- **默认值**：修复后实测偏差 ≤0.2% ⇒ 已翻回 `spatialNeighbors = 4`（`rendererInfo.xml`，commit `939dbe6`）。
  冻结基线仍是 `spatialNeighbors=0` 的 6 个 SHA，跑回归时要**显式设 0**，别用默认值。

### 已完成与下一步

- **Step 1/2（已做，2026-12-07）**：2×4 归因表 + Step 2 微测试的结果在
  `build/logs/restir_gi2/VERIFY_attrib.md`。要点见上两条：W/pdf 已排除；temporal-on 的 k=0 是
  50% 支撑缺口的**有偏设计取舍**（U2），不能当收敛值。
- **绝对锚点（已做，2026-12-07）**：闭式解 fixture 见 `build/logs/restir_gi2/VERIFY_anchor.md`。
  `restir_gi2_analytic` 现在是可二分 spatial 的测试床（场景小、几何实测、答案已知）。
- **spatial 二分（已做，2026-12-07）**：B1 自复用 = **1.000**（合并算术/Eq.38 在"候选=canonical"极限下恒等；
  仅覆盖 3.653% 带非零候选的像素）；B2/B3 因夹具 J≈1、B3 的设定不一致，**不作排除依据** ⇒
  **J 与 W_j 尚未被干净排除**。B4（成对换 `W_j` 与 `p̂_←`）回到 **1.000**，但退化（`sumWj>0` 仅 0.27–0.70%）。
  干净事实：p̂ 两估值差 ±2.5–5%；采样方向分布与 `getPdf` 匹配（cos 均值 0.6670 vs 2/3）。
  一个可检验的定量关系：`bias ≈ (1−F_C)·k²/(k+1)²`（预测 +24.1/+42.8/+54.2%，实测块中位 +23.4/+42.2/+53.6%）。
  见 `build/logs/restir_gi2/VERIFY_bisect.md`。
- **F 扫描（已做，2026-12-07）**：灯移到 z=3、居中、按 S 放大（F_C = **4.04 / 8.31 / 15.37 / 30.39%**，
  接收面上 F 均匀到 ±11%），k=0..3 各一列；`bias/c` 对 `F_C` 回归：block slope **−0.983 / −1.002 / −1.002**、
  intercept **0.987 / 0.992 / 0.993**、残差 **1.45 / 0.91 / 0.84pp**（k=1/2/3；归一化后 k=1 为 1.01pp）；
  pixel/global 残差 1.8–3.6pp。⇒ **经验律 ∝(1−F_C)·k²/(k+1)² 成立（slope ≈ −1），但它是现象压缩，不是机制**；
  p̂ 差 ±2.5–5% 记为小偏差源，采样分布与 `getPdf` 匹配**排除**。见 `build/logs/restir_gi2/VERIFY_fsweep.md`。
- **修法实验（负结果，2026-12-08）**：`RESTIR_GI2_MIS_RENORM_EMPTY`（空 canonical 时 `m_c=0`、邻居 `m_j` 归一化到 1）
  在 f4 夹具上把块中位从 1.2363/1.4225/1.5350 推到 **1.9539/2.8708/3.7487**（k=1/2/3；预测 `1+(1−F_C)` 逐格吻合）
  ⇒ **方向错：“空样本占 MIS 份额”的解释撤回，代码已回退**。机制记为**未知**；在出现同时解释
  (i) 均匀乘性 (ii) ∝(1−F_C) (iii) ∝k²/(k+1)² (iv) B1 平凡时为零 (v) 与 J/W_j 无关 的**同一个机制**之前，不改加权公式。
- **下一步**：在 `restir_gi2_analytic` 上用无偏锚点（`maxFrames=1`+`ACCUMULATE=1`）定位 spatial 的
  +23.7%/+42.5%/+53.9%（相对闭式解）。这是唯一一条有绝对参考的路径；不要再用 PT 做完整 GI 口径的验收。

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

**8bit tonemapped `meanLum`** = 12.62 / 15.62 / 17.92 / 24.64 / 48.41 / 49.15。**六帧全在 burn-in 内** ⇒ 只作确定性门，
**不要拿 f31 当收敛值**（收敛值看 §2 的 4096 帧）。两次独立 run 逐字节相同。

> 生成/复核基线**只能**用 `DEBUG_DUMP=0` 的 run：开 dump 会差 **1 像素 × 1 LSB**（`meanLum` 相同，影响 3e-9）。

---

## 5. 护栏（每条都对应一次真实翻车）

1. **报"vs PT 的 X%"必须写清**：块大小 + 掩膜 + 纳块条件 + 是块中位数/逐像素中位数/均值比 + 是**线性 HDR 还是 8bit tonemapped**。
   同一张图三口径实测差 **8 个百分点**（**8bit tonemapped**：块中位比 0.9169 / 逐像素中位比 0.9875 / 均值比 0.9111）。本项目已因此产出过两次假结论（"k=0 低 8.3%"、"走 reservoir 丢 5.4% 能量"，均作废）。
   纳块条件也能差 0.3–0.5%（本轮 827 vs 800 块）。
2. **帧数分档**：BSDF 采样路径判正确性 **≥4096 帧**（或线性域）；NEE 路径 **512 帧够用**（**tonemapped 全局**实测 0.9950 vs 0.9951）。
   512 帧的 BSDF 读数只够判"没崩"。此前多次"12–15% 亏空"都是这条造成的。
3. **跨构建/跨渲染器比较必须同帧**：`veach-ajar` 的 **tonemapped `meanLum`** 逐帧波动 **0.7%**（f31 vs f511）。
4. **`PT_SAVE_FRAME=511` 才是"512 个样本"**（帧号 0..511）；写 `512` 是 513 个样本，参考图 **tonemapped `meanLum`** 差 +3e-6。
5. **灯功率断言**：按 `instanceRef` 匹配 `<light>.emissive × intensity == <material>.emissive` 并打印三者。
   注意它**不保证场景没被整体缩放**；PT 参考图必须记录 provenance（`useNEE`、实际编译的 shader、灯/材质数值、帧数）。
6. **禁止动未提交的改动**：开工先 `git status --short`；不干净就停下、列文件名、等裁决。
   永不 `git checkout -- / git restore / git stash` 掉不属于本会话的改动。
7. 改 `.slang` 先删同名 `.spv`；每次跑完 grep `Error compiling` / `VUID`。
8. **多帧全分辨率 dump 前先存 1 帧**：确认统计量（零比例/中位/均值）是否随帧变化，再决定帧数与 stride。
   上一轮 temporal-on 每格 8 帧 × 全分辨率 × 46 列（1.5–2.8 GB/格）后发现 8 帧零掩膜完全相同，全部白存。

---

## 6. 待办（六条，按难易排序）

| # | 问题 | 关闭条件 |
|---|---|---|
| U1 | ~~spatial `k>0` 的偏差~~ **已修复（2026-12-08）**：根因是 canonical 的 MIS 权重用了 `1−Σ_j m_j(Y_j)`（各邻居自己的 y）而非 Eq 38 的 `m_c(Y_c)`；A 的解析偏差 `(1−F_C)·k²/(k+1)²` 保留作历史 | 修复后闭式解 k=1/2/3 ≤0.15%、roughConductor <0.2%、6 基线 SHA 不变；指纹 `E[m_c]` 按 `q_c` 分组四项全中 `1/C+q_c/C²`（`VERIFY_canonical_mis.md` §4.1）；canonical 的 `V` 已在 veach-ajar 上 A/B 验证（`w>0` 占 `pc>0` 的 37.4%，全图能量 +0.83%，是份额记账修正、不是可见亮度）；默认值已翻为 4（`939dbe6`），但**冻结基线仍是 `spatialNeighbors=0` 的 6 个 SHA**，回归时显式设 0 |
| U2 | **M-cap 有偏量级（只量不修）** | canonical 未命中时 `W_new = (20/21)·W_prev`，约 200 帧几何衰减到 0 ⇒ 50% 黑像素；这是**设计取舍**。只量：记录 4096 帧的偏差量级与支撑率，不修 |
| U3 | 绝对标定（完整 GI 未做） | `restir_gi2_analytic` 的**直射**闭式解标定已完成（k=0 0.998，几何从 `hitPos` dump 实测）；完整 GI/多跳仍无绝对参考 |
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
| `RESTIR_GI2_DEBUG_DUMP` + `_STRIDE` | dump 文本，**当前 61 列**。下面 0–48 的分区沿用旧版（1-based）描述，**49–61 是新增的**：0–19 = 17 列基础量 + `matIdx/cosX1/depthX1`；20–37 = 3 候选槽 × `(W_j,J_j,p̂_cur,p̂_←,m_j,visibility)`；38–39 = `w_c/Σw_j`；40–45 = 每候选 `p_source_j / M_j`；46–48 = x1 世界坐标；**50 = `p̂(Y_c)`，51–54 = 四个槽的 `p̂_←j(Y_c)`，55–57 = 三槽 `J*`，58–61 = `canonMis.xyzw`**（`Σmis@Y_c` / `p̂(Y_c)==0` 早退标志 / 被拒项数 / 仅因 `V` 被拒数）。**以 `ReSTIR_GI2.cpp` 中 dump 写文件函数的格式串为准**（那行上方的 `// Columns (60)` 注释也是旧的） |
| `RESTIR_GI2_DUMP_ACCUM` | 1 = dump 的 `lr/lg/lb` 改为**累积（收敛）线性色** |
| `RESTIR_GI2_DUMP_AT_SAVE` | 1 = 只在 `<saveFrame>` 写 dump（4096 帧 run 用；否则 67→2.4 fps） |
| `RESTIR_GI2_NEE_X1` / `_ZERO_DECLARED_EMITTER_HIT` | §1 的两个开关 |
| `RESTIR_GI2_SPATIAL_NEIGHBORS` / `_VISIBILITY` | 空间复用 k / 可见性射线 |
| `RESTIR_GI2_DIAG_SELF_NEIGHBOR` / `_FORCE_JACOBIAN_ONE` / `_FORCE_W_OWN` / `_FORCE_PAIR_OWN` | **诊断开关（默认 0，只用于二分定位，别同时开）**：邻居=自身 / J 恒 1（保留背面/距离拒绝）/ 候选 W_j 用当前像素的 `1/p_source_c` / **成对**把 `W_j` 与 `p̂_←` 换成 canonical 的。结论见 `build/logs/restir_gi2/VERIFY_bisect.md` |
| `RESTIR_GI2_MCAP` / `_TEMPORAL_JACOBIAN` | M 上限 / J_t 开关 |
| `RESTIR_GI2_ACCUMULATE` | 帧平均（受 §1 的互斥约束） |
| `RESTIR_GI2_TERM_STATS` | 逐像素写 `(direct, reservoir)`，CPU 每帧汇总；默认 0 时图逐字节不变 |
| `RESTIR_GI2_MIS_STATS` | 打印 `sumMSurviving` / `C_used/C_valid` / 近镜面守卫计数 |
| `RESTIR_GI2_AREA_SAMPLER` | 0=按 XML、1=强制均匀面积、2=强制立体角；两种采样器均值必须一致（pdf 自检门） |
| `RESTIR_GI2_SEED_BASE` / `_CAMERA_PAN(+_FRAMES)` / `_RESIZE_AT_FRAME(+_SIZE)` | 配对 seed / 脚本化平移 / 脚本化 resize |
| `RESTIR_GI2_DIRECT_ONLY` / `_LIGHT_MASK` | 调试：跳过 GI 项 / 只让指定位的灯参与 NEE |

**动态打开 `debugDump` / `saveFrame` 需要重启**：未开启时 debug buffer 只分配 1 元素占位（**208 B**，满尺寸 921600×208 ≈ **191.7 MB**）。

---

## 8. 参考

- 理论：`src/renderer/ReSTIRPT/资料/ReSTIR_PT_资料整理.md`（§8.3 空间=Eq38、时间=Eq36；§8.4 三个前提）
- 工程：`src/renderer/ReSTIRPT/资料/ReSTIR_工程落地指南.md`
- 实施手册（含重标定判据）：`src/renderer/ReSTIRPT/资料/ReSTIR_GI_多Agent实施手册.md`
