# ReSTIR PT（GRIS 版）落地方案

> **状态**：2026-12-10 重写。取代 2026-12-09 的旧版（旧版已被删除，可从 `git show HEAD:src/renderer/ReSTIRPT/资料/ReSTIR_PT_落地方案.md` 取回对照）。
> **读者**：下一个要在 `src/renderer/ReSTIRPT/` 里继续做 ReSTIR PT 的 lead / coder / reviewer / verifier。
> **定位**：不是论文复述，是"在**这个仓库**里，用现有 GI2 与 PT 的骨头，按 GRIS 的无偏形式，第一步到第五步各改什么、判 PASS 靠哪个数"。
> **配套**：理论查 `ReSTIR_PT_资料整理.md`（只 grep）；定位用 `资料查询.md`；开工前过 `会话执行前的必读清单.md`。
>
> **依据标记**：
> - `[GRIS Eq x, p.N]` = 论文原式（主文连续编号 1–67，p.N 是刊页 = PDF 物理页）；
> - `[CN Eq x.y, p.N]` = 2023 Course Notes 原式（印刷页 = PDF 物理页 − 7）；
> - `[代码 文件:行]` = 本仓库可复现的现状；
> - `[实测 build/logs/...]` = 本仓库已有读数；
> - **`[推断]`** = 工程判断，不构成依据，集中列在 §12。

---

## 0 一页结论

### 0.1 目标：什么叫"GRIS 版"

**GRIS 版 = 每个候选都按 Eq 19 计权、每个 `m_i` 都在同一个 `y` 上按 Eq 20 单位分解、canonical 覆盖支撑、M-cap 只当置信度钳制。**
它**不做**这四件事（这四件正是 ReSTIR GI 与"实时偷懒版"的偏差来源）：

1. 不假设重连点 Lambertian（GI 的折叠近似）；
2. 不用 `1 − Σ_j m_j(Y_j)` 冒充 `m_c`（必须在 `Y_c` 上重算 `p̂_{←j}(Y_c)`）；
3. 不省略时间复用里 canonical 的**逆移位**项（`p̂_prev(y_c)`）；
4. 不用"复用可见性并写回历史"来省阴影线。

### 0.2 当前实现到哪

`ReSTIR_PT` 已注册、5 个 pass 在跑、128 B reservoir、有 dump / 快照 / 门脚本；`initial` 是**单条纯 BSDF 路径**（无 NEE），
`temporal` 是"方向恒等复用"（`J≡1`）+ 可选的 k=2 重连，`spatial` 是本帧方向复用（`J≡1`）＋ Eq 38。
最近一次收口停在 **S1b-2**（k=2 重连已实现，重连臂 / 关复用 = 1.0249、块级离散度 1.256、相对方向搬运臂 +2.44%，三项均未过，
`RC_MODE` 默认仍是 0）。`[git log 7a4fac0/805e89b；HEAD 版 VARIABLE_PATH_LENGTH_CONTRACT.md §S1b-2（工作区已删，可 git show 取回）]`

### 0.3 三个必须先修的断点（本方案的判断）

| # | 断点 | 一句话证据 | 后果 |
|---|---|---|---|
| **D1** | **时间复用的 `m_c` 求值点错了**：`mC = 1 − mPrev`，而 `mPrev` 是在**上一帧的样本**上求值的 | `[代码 ReSTIR_PT_temporal.slang:471-505]`；GI2 在**空间**上踩过同一个坑，修复后 k=1/2/3 从 +23.7/+42.5/+53.9% 降到 ≤0.15% `[代码 ReSTIRGI2/README.md:109-124]` | 只在**源域接收点 ≠ 当前接收点**时暴露（跨像素 / 遮挡 / 动态）；正确的静态时间重投影下 `pPc=pC`，`1−mPrev` 是**恒等式**。所以 off0 测不出 D1；`REPROJ_OFFSET` 是跨像素探针，不是相机运动 |
| **D2** | **canonical 大量为空**：纯 BSDF 单样本命中发光体的概率 ~1%，`weightSum=0` 的像素占绝大多数 | `[实测 ReSTIRGI2/README.md:139-143；build/logs/restir_pt/MERGE_BOOKKEEPING.md §6.1]` | 空 reservoir 携带 `M=20` 的置信度却没有样本 ⇒ 1/21 固定点、各种 carry/EMA 补丁；**根因是缺 NEE，不是记账** |
| **D3** | **没有 path tree**：一条 BSDF 路径只给一个长度 ⇒ 每个 `D` 的路径空间靠运气覆盖 | `[代码 ReSTIR_PT_initial.slang:151-238]`；GRIS 实时版是"**one path tree** sampled with path tracing" `[GRIS §8.3, p.15]` | 长度维度支撑不全（§9.1 的暗部固定点），且 temporal/spatial 只能搬"一个方向"，做不了 hybrid shift |

D1 是**数学错误**，改起来只动 temporal 的一个表达式 + 一次反向求值；D2/D3 是**结构性缺口**，需要加 NEE 与路径树。
**顺序必须是 D1 → D2 → D3**：D1 不修，D2/D3 做完还是会被同一个求值点错误污染；D2 不做，D3 的树里一半候选是空的。

### 0.4 推荐的里程碑（详见 §7）

| 里程碑 | 改什么 | 一句话判据 |
|---|---|---|
| **M0** | 不改算法，只固化参考与基线 | PathTracing(`useNEE=false`) 的 d3/d4 参考就位，provenance 齐 |
| **M1** | **D1**：时间 Talbot 的 canonical 逆移位项 | off0 **恒等**（`mC==1−mPrev`、`pPc==pC`）+ 帧数无关；跨像素属 M4/M5，不作 M1 门 |
| **M2** | **D2**：initial 加 NEE（先 NEE-only），canonical 不再空 | 空 reservoir 率 <1%；关复用臂对参考 ±1% |
| **M3** | **D3**：path tree + 长度间 RIS | d3/d4 的**每个长度**都有候选；关复用臂对 d4 参考 ±1% |
| **M4** | 空间 defensive pairwise（Eq 38）在重连顶点上 | k=0/1/2/3 对参考 ≤0.5%，canonical 指纹 `E[m_c]=1/C+q/C²` |
| **M5** | hybrid shift（replay 前缀 + 唯一重连 + lobe 拷贝 + PSS J + **静态 suffix 复用 `(ω_k,L_k)`**；suffix 跨帧变化才 replay，spatial 永远复用） | `i→i` 恒等 `J=1`；互逆积 = 1；相对 M4 能量变化 ≤2% 且方向可解释 |

> **M4 状态（2026-12-11）**：`temporal=0` 的 k=1/2/4 = +0.83/+1.57/+2.46%（T1 后 k=4 +1.98%），**未过 ≤0.5%**；候选 `w_j` 的输入 oracle 全过，剩余在 Eq38 支撑/记账。决定停止追，默认 `spatialNeighbors=0`，参考用 k=0；**不宣称 spatial 无偏**。详见 `IMPLEMENTATION.md` T11。

### 0.5 不做的事（第一版）

降噪、体积介质、动态实例（velocity buffer）、多 canonical（`|R|>1`）、发光三角形光表、可见性复用、有偏 MIS 近似。
理由分别见 §11。

---

## 1 范围与判据哲学

### 1.1 本方案要交付的能力

1. 任意长度 `D ∈ [2, maxPathLength]` 的**无偏**路径复用（先 surface-only）；
2. 时间复用 + 空间复用的**链式** GRIS（GRIS §6.3 的四步）；
3. 三种 shift：`direction-identity`（现有）、`reconnection`（`J` 按 Eq 52）、`hybrid`（replay + 唯一重连）；
4. 可判定：每一步都有绝对锚点、失败码、dump 列和反例。

### 1.2 四条判据纪律（违反其中一条，数就不可信）

1. **绝对锚点优先**：能对闭式解就不对 PT，能对高 spp PT 就不对单帧。相对比较必须写清"和谁比、几帧、什么测度"。
2. **线性 HDR**：能量比只用线性域；8bit tonemapped 均值只能当"没崩"的哨兵。
3. **一次只开一层复用**：`temporalReuse`、`spatialNeighbors` 分别开关，关掉时必须与上一层**逐字节相同**（RNG 流未变时）；RNG 流变了就用"统计等价 + 结构等价"并写明。
4. **判据先写、数后看**：门限、掩膜、帧数、反例写进任务书，不许看到数再改门限。

### 1.3 与"参考图硬规则"的关系

参考图一律 `PathTracing` + `useNEE=false`（用户令，见 `会话执行前的必读清单.md` §R1）。
**这不等于实现里不能用 NEE**：参考是"真值"，实现是"估计器"，估计器允许用任何采样技术，只要无偏。
反过来说，**实现里加了 NEE 之后，参考图仍然必须是 `useNEE=false`**——否则参考的阶数会整体 +1，比较失去意义。

---

## 2 理论最小集（只列要写进代码的）

### 2.1 五个量

| 量 | 定义 | 本仓库字段 |
|---|---|---|
| `p̂(y)` | 目标函数，**未归一化**；本文取 `luminance(f(y))`（`f` 是整条路径的贡献） | `PTReservoir.pHat` |
| `f(y)` | 路径贡献（BSDF×cos×…×Le，含技术 MIS） | `PTReservoir.radiance` |
| `W` | 无偏贡献权重；**`W = weightSum / p̂(y_sel)`，没有 `/M`、没有 `/Z`** `[GRIS Eq 22, p.7 + footnote 6]` | 派生量，不存 |
| `w_i` | 重采样权重 `w_i = m_i(T_i(X_i))·p̂(T_i(X_i))·W_i·\|∂T_i/∂X_i\|` `[GRIS Eq 19, p.7]` | 流式累加进 `weightSum` |
| `M` | **置信度**（confidence weight，历史上叫 M），不是样本数 | `PTReservoir.M` |

`p_source` 是**生成样本的 pdf**（立体角测度）；canonical 的 `W_c = 1/p_source`。
PSS 下 `p_U=1`、`W=1`，但**本仓库在路径空间记账**（`pHat/pSource`），不要混用两套测度 `[资料整理 §9.3, L1758]`。

### 2.2 三条不变量（写完代码要能逐条断言）

1. `m_i ≥ 0`，且对**同一个 y**：`Σ_i m_i(y) = 1`，求和只含能生成 y 的 i `[GRIS Eq 20, p.7]`。
   **⚠️ 这个 1 只在同一个 y 上成立**：时空复用里每个候选在自己的 `Y_i` 上求 `m_i`，把这些数跨样本相加**一般 ≠1**；
   `m_c = 1 − Σ_j m_j(Y_j)` 是本仓库重复犯错的地方，**禁止**。详见 `资料整理 §9.8.1`。
2. `W = Σ_i w_i / p̂(y_sel)`；`w_i > 0 ⟺ X_i ∈ D(T_i) 且 p̂(Y_i) > 0` `[GRIS Eq 19/22]`。
3. `M_new = min(M_cap, M_c + M_prev)`（对**有样本**的输入无条件相加，含移位失败/目标为 0 的候选；**空 reservoir 不参与 merge**）`[GRIS §6.2, p.11]`。

### 2.3 求值点规则（D1 的理论依据）

**MIS 权重是"一个 y 的函数"，不是"一个候选的属性"** `[CN Tip 3.5, p.12]`。
所以：

- 候选 i 的重采样权重用 `m_i(Y_i)`（它自己的样本）；
- canonical 的重采样权重用 `m_c(Y_c)`，其中 `p̂_{←j}(Y_c)` **必须单独求一次**；
- 时间复用的 `j = prev`：`p̂_{←prev}(Y_c)` 就是"把当前帧的 canonical 路径**逆移位回上一帧**，在上一帧的域里算目标"。

**`p̂_←` 的精确定义（写错方向就全盘错）**：

```
p̂_←i(y) = p̂_i( T_i^{-1}(y) ) · |∂T_i^{-1}(y)/∂y|
           └─ 回原像素 i 的域求 ─┘   └─ "当前 → 原像素"的逆映射 Jacobian ─┘
```

三句话：① 先把 y 逆 shift 回**原像素**得 `x_i`，在**原域**求 `p̂_i(x_i)`（不是 `p̂_cur(y)`）；
② 再乘**当前→原像素**的逆映射 J；等价写法 `p̂_i(x_i)/|∂T_i/∂x_i|`（正向 J 放分母），**二选一，不能混**；
③ 逆映射失败 ⇒ `p̂_←=0`、`w=0`，不跳过 merge。三种写错法（J 方向反、忘了回原域、重连段只乘一半）见 `资料整理 §9.8.1` 错误 2。

**这是 D1 的全部内容**：`m_c = 1 − m_prev` 只有在
`p̂_prev(T^{-1}(y_c)) / p̂_cur(y_c) = p̂_prev(y_p) / p̂_cur(y_p)`
时才成立；自像素静态夹具里两边都等于 1，所以测不出来；跨像素/重连时立刻破。

### 2.4 时间复用：两个候选的 Talbot（Eq 36 / CN Eq 4.7）

记 canonical（当前帧，`M_c=1`）与 previous（上一帧，置信度 `c = min(M_prev, mCap)`）。
在**各自的 y** 上：

```
// y_c = 当前帧 canonical 路径；y_p = 上一帧路径经 T 搬到当前帧后的路径
p_c    = p̂_cur(y_c)                      // = canonical.pHat
p_pc   = p̂_prev(T^{-1}(y_c))             // ★ D1：逆移位项（当前样本在上一帧域的目标）
p_p    = p̂_prev(y_p)                     // = previous.pHat（已存）
p_cp   = p̂_cur(y_p)                      // 在当前接收点重算（现有 pHatCurPrev）

m_c = p_c  / (p_c  + c * p_pc)           // [GRIS Eq 36 / CN Eq 4.7 在 y_c 处]
m_p = c*p_p / (p_cp + c * p_p)           // 在 y_p 处

w_c = m_c * p_c  / p_source_c            // W_c = 1/p_source_c
w_p = m_p * p_cp * W_prev * J            // W_prev = prev.weightSum / prev.pHat
W   = (w_c + w_p) / p̂(y_sel)
M   = min(mCap, 1 + prev.M)
```

两条自检（前者**恒等**，后者是静态特例）：

- `m_c(y_c) + m_p(y_c) = 1`，其中 `m_p(y_c) = c·p_pc/(p_c + c·p_pc)`；
- 自像素静态 + `p_pc = p_c` 时退化为 `m_c = 1/(1+c)`、`m_p = c/(1+c)`，与现有实现**数值等价**。
  （不要求逐字节：`1/(1+c)` 与 `1−c/(1+c)` 有 1 ulp 差；要逐字节就得保留旧式分支，那是自欺。）

### 2.5 空间复用：defensive pairwise（Eq 38，`|R|=1`）

`C = 1 + k`（**含被拒槽**，`C` 不许依赖样本内容）：

```
m_c(Y_c) = 1/C + (1/C) * Σ_j  p_c / (p_c + (C-1) * p_←j(Y_c))
m_j(Y_j) = ((C-1)/C) * p_←j(Y_j) / (p_c + (C-1) * p_←j(Y_j))
```

- `p_←j(Y_c) = p̂_j(T_j^{-1}(Y_c))·|J_j^{-1}|`：用**邻居的接收点 + canonical 的路径**重算，且**要过可见性 `V`**；
  被挡/失败时 `p_← = 0`，该项在 `m_c` 里变成 1（份额回到 canonical），这是 Eq 38 规定的行为，不是 bug。
- 本仓库已在 GI2 上验证过这套（k=1/2/3 ≤0.15%，canonical 指纹 `E[m_c] = 1/C + q_c/C²`）`[代码 ReSTIRGI2/README.md:109-130]`。
  **PT 的空间 pass 必须复用同一份实现**（`ReSTIR_PT_spatial.slang` 已有 Eq 38 的 C 与 r 推导，`:63-66`），不要重写。

### 2.6 置信度与 M-cap

- 新样本 `c=1`；合并 `c = min(M_cap, c_1 + c_2)`；`M_cap=20` `[GRIS §6.2/§8.3]`。
- `M_cap=∞` ⇒ 失去全部收敛保证 `[GRIS §6.4, p.11–12]`；**不要为了"更准"调大**。
- **`M` 不是样本数**：不要用 `M` 去摊薄 `W`（没有 `1/M`），也不要用 `M·p̂` 当 `W` 的分母。

### 2.7 三种 shift 与 Jacobian

| shift | 定义 | `J` | 何时用 |
|---|---|---|---|
| **direction-identity** | 只换接收点 `x1`，保留世界方向 `ω`；`x2` 由 `trace(x1,ω)` 重算 | **`J=1`**（`(x1,ω)` 空间里只有平移） | 单段路径；M1 的过渡形态 |
| **reconnection** | `y_k = x_k`（重连到 base 的第 k 个顶点），前缀 replay | `J = \|cosθ^y_k/cosθ^x_k\|·‖x_k−x_{k−1}‖²/‖x_k−y_{k−1}‖²` `[GRIS Eq 52, p.15]`；**比值取绝对值，符号单独判**（任一带符号 cos ≤0 ⇒ 拒绝） | 粗糙场景；M4 |
| **hybrid** | 前缀 random replay（PSS，`J≡1`）+ **唯一**重连点 + **后缀静态复用 `(ω_k,L_k)`**（suffix 跨帧变化才用 `ξ2` replay） | PSS 总 `J = J_reconnect × (p^y_{k−1}/p^x_{k−1}) × (p^y_k/p^x_k)` `[CN Eq 6.16–6.18, p.33]`；`J≡1` 的 replay 段不乘；静态后缀不贡献 `J` | 默认；M5 |

三条硬约束：

1. 重连点必须是 base path 上**最小的**满足距离+粗糙度条件的 `k≥2`；offset 侧若发现更小的 `k'` 也满足 ⇒ **shift undefined**（`w=0`）`[GRIS §7.4/§7.5]`。
2. 重连必须**拷贝 `ℓ_{k−1}`**；`y_{k−1}` 上不存在该 lobe ⇒ shift 失败 `[CN Eq 6.12 后一段]`。
3. 距离下界两侧都要判（`‖x_k−x_{k−1}‖` 与 `‖x_k−y_{k−1}‖`）；单侧判会破坏可逆性。GRIS 原文把这个下界叫 `d_max`（命名与语义相反），Course Notes 叫 `d_min`；本文统一 `d_min`。

> **后缀不是 replay（判据是“suffix 有没有变”，不是“场景叫不叫动态”）**：同帧 spatial **永远**直接复用 `(ω_k, L_k)`；temporal 在静态场景、或 suffix 落在静态物体上时也直接复用；只有 **temporal 跨帧且 suffix 在移动实例上**才用 `ξ2` 重放（有 per-instance transform 时可 transform）。`ω_k` 是 `x_k→x_{k+1}` 的方向，`L_k` 是**整个 suffix** 在 `x_k` 的入射辐亮度（不是最后一段的 `Le`）。因此 D≥4 的复用只需要把 `L_k` 存全；`IMPLEMENTATION.md` 的 T2（当前实现关闭了 D≥4 复用）是只存 `Le` 的实现限制，**不是理论限制**。

**按 k 的位置与最后一段技术分 J**（2026-12-11 补，NEE 最容易错）：

| k 的位置 | 最后一段技术 | 复用的变量 | 路径空间 J | PSS J |
|---|---|---|---|---|
| 中间 BSDF 顶点 | — | 连接方向（立体角） | **Eq 52** | Eq 6.16（两个 PDF 比 × Eq 6.15） |
| 最后一个顶点，BSDF 命中光源 | BSDF | 方向（立体角） | **Eq 52** | Eq 6.17（BSDF PDF 比 × Eq 6.15） |
| 最后一个顶点，NEE 光源点 | NEE | **光源面积点** | **1** | **1**（$\partial\bar u_{x_k}$ 项丢掉；light PDF 的立体角换算 × Eq 6.15 相消） |

> **NEE 的 `J=1` 必须与测度一致**：面积测度用 `target = f·G·Le`、`pSource = p_A`（或 `pLightSa·cos_light/r²`）；若保留立体角的 `pSource=pLightSa`、`target=f·Le`，则 `J` 是 Eq 52，不是 1。二选一，不能混。`rcJ`（Eq 6.15 的 `cos/‖x_k−x_{k−1}‖²`）既不是完整 J，也不是 NEE 的 J。

### 2.8 path tree 与长度分层

一棵 path tree = 一条 BSDF 主路径 + 每个顶点上的一次光源连接（NEE）。
于是 `D=2`（x1 直接连灯）、`D=3`（x1→x2 连灯）、…、`D=maxPathLength` 每层**至多两条**候选（NEE 一条、BSDF 命中发光体一条；都可能缺席），且不同 `D` 属于不同的 `A^D`、**互不相交** ⇒ 树内跨长度的 `m_i = 1`；同一 `D` 的两种技术由 `m_t` 分账。
RIS 在这些（至多 `2(maxPathLength−1)` 条）候选里选一条：`w_i = p̂(y_i)·W_i`（`W_i=1/p_source_i`），`W = Σw_i/p̂(y_sel)`。

- 只用 NEE 收尾（"NEE-only"）时，`m_t=1`，实现最简单；代价是丢掉 BSDF 直接命中发光体的镜面链。
- 同时允许 BSDF 命中发光体时，最后一段要做技术 MIS（`m_BSDF = p_bsdf/(p_bsdf+p_light)`，`m_NEE = 1−m_BSDF`），并且把 `m_t` 吃进 `f`。
  **二选一，不能混**；M2 先做 NEE-only，M3 再加 BSDF 命中。

---

## 3 现状审计（代码级）

### 3.1 可复用资产

| 资产 | 位置 | 状态 |
|---|---|---|
| pass 骨架 / 生命周期 / descriptor / dump / 快照 / env | `ReSTIR_PT.cpp/.h` | 可直接用 |
| 128 B reservoir + 逐字段 `static_assert` | `ReSTIR_PTShaderio.h:75-108` | 可扩展；标量布局已对 |
| fixed-quota 采样器（1 lobe + 3 BSDF 补齐） | `ReSTIR_PT_common.slang:213-252` | **必须保留**：PSS replay 的机械前提 |
| `replayPath_PT` + R1/R2 自检 | `ReSTIR_PT_common.slang:297-368` | 可复用，M5 的底座 |
| `eq52Jacobian`（带符号余弦） | `ReSTIR_PT_common.slang:279-290` | 可复用 |
| 空间 Eq 38（C、r、m_c） | `ReSTIR_PT_spatial.slang:63-66` | 可复用 |
| GI2 的 reservoir / merge / J / V | `ReSTIRGI2_common.slang:142-220, 282-322, 326-353` | **只读参照**；PT 里是拷贝，不是 include |
| 门脚本 / dump / 场景护栏 | `build/logs/restir_pt/*.py`、`tools/check_ref_config.ps1` | 可复用 |

### 3.2 与 GRIS 的七个差距（D1–D7）

| # | 差距 | 证据 | 后果 | 修在哪 |
|---|---|---|---|---|
| **D1** | 时间 `m_c` 求值点 | `ReSTIR_PT_temporal.slang:471-505`（`mC = 1 − mPrev`） | 跨像素/重连臂系统性偏差，帧数不衰减 | M1 |
| **D2** | 无 NEE，canonical 常空 | `ReSTIR_PT_initial.slang:151-238`（整条路径只 BSDF） | 1/21 固定点、carry/EMA 补丁 | M2 |
| **D3** | 无 path tree / 长度分层 | 同上；`pathFlags` 只有 len 位 | 长度支撑不全 | M3 |
| **D4** | 重连顶点是"用时才发现"，不是 base 预计算的最小 k；且只支持 k=2 | `ReSTIR_PT_temporal.slang:355-382`；`rcMode` | 双射/唯一性无保证，k>2 不可用 | M4/M5 |
| **D5** | 无 per-vertex lobe 标签（`pathFlags` 的 tech 位是整条路径的） | `ReSTIR_PTShaderio.h:82` | hybrid 无法拷 `ℓ_{k−1}`，双射破坏 | M5 |
| **D6** | `M` 的记账依赖"候选是否有效"的历史补丁（空槽 fallback、carry 已删/已加反复） | `MERGE_BOOKKEEPING.md` §6.2–6.4 | 行为随场景漂，判据难稳定 | M2（NEE 后自然消失） |
| **D7** | `rcDensityScale` 恒 1 的死乘子 | `ReSTIR_PT_temporal.slang:323` | 注释骗人，容易以为在起作用 | M1 顺手删/注明 |

### 3.3 旧实验里仍然有效的结论（别重测）

- **`1/(1+c)` 是摊销速率，不是丢能量**（off0 1.000268 + B3 0.999223 为证）；但它在"连续空槽"里退化成 1/21 —— **空槽问题不是存款权重能修的** `[MERGE_BOOKKEEPING §6.2–6.4]`。
- **"空槽给 canonical 满权重 + `M=1`"已否决**：carry 的样本是命中条件化的，重启后 `m_prev=1/2` 会 2× 过冲，B3 0.534。
- **E2（`m_c=0` / `m_prev=1`）是无效判据**：它冻结样本，9.62× 是退化配置的产物 `[VARIABLE_PATH_LENGTH_CONTRACT.md:123]`。
- **`rcDensityScale` 恒 1**，四条路径都没赋值 `[同上:125-129]`。
- **canonical 的 `m_c` 必须在 `Y_c` 上**：这是 GI2 已修的、**同类**错误；PT 的空间 pass 已经照做，时间 pass 没有。

### 3.4 与 ReSTIRGI2 的关系：抄什么、不抄什么

GI2 是"光路长度 3（camera→x1→x2=灯）、只重连最后一个顶点、只复用 x2"的有偏 ReSTIR；它的**骨架与护栏可以抄，样本语义不能抄**。

| 类别 | 内容 | 结论 |
|---|---|---|
| **直接抄（已在 PT 里抄过）** | `MakeGIReservoir` / `CombineGIReservoirs`（先加后测 + 无条件消费随机数）/ `FinalizeGIResampling`（`W=weightSum/pHat`）`[ReSTIR_GI2_common.slang:142-220]` | 保留 |
| 直接抄 | `shiftJacobian`（带符号余弦拒绝 + abs 比值）`:282-322`、`visibleToSample` `:326-353`、`IsValidNeighbor` `:231-241` | 保留；PT 的 `eq52Jacobian` 是同一件事的特化 |
| 直接抄 | 邻居偏移表（8192 预烘）、dump/快照框架、门脚本形态 | 保留 |
| **不能抄** | 样本 = "一个方向 + 一个 x2"；`x2` 之后折叠进 `L_o`（GI 的 Lambertian 近似） | PT 的样本是**整条带 lobe 标签的路径**；折叠会引入偏差 `[GRIS footnote 12, p.14]` |
| **不能抄** | 时间复用只在自像素上用 `m_prev=c/(1+c)`、`m_c=1−m_prev` | PT 必须算**逆移位**的 `p̂_prev(Y_c)`（D1） |
| **不能抄** | 单条 BSDF 路径 + 命中灯才算贡献 | PT 需要 path tree（NEE 逐顶点收尾）才能覆盖所有长度（D3） |
| **要记住的教训** | GI2 的空间 `m_c` 曾用 `1−Σm_j(Y_j)`，实测 +23.7/+42.5/+53.9%，改成 `m_c(Y_c)` 后 ≤0.15% `[ReSTIRGI2/README.md:109-130]` | PT 的时间 pass 正在重演同一个错误 |
| **要记住的教训** | 判据必须带口径（线性/tonemap、块/像素、帧数）；GI2 的 README §5 是被两次假结论换来的 | 见 §1.2 |

---

## 4 数据结构

### 4.1 `PTReservoir`：128 B → 建议 144 B

现有 128 B 够 M1（D1 不需要新字段：逆移位用 `previous.hitPos/matIdx` + 当前 `omega` 就能算）。
M3/M5 需要新增：

| 新字段 | 类型 | 用途 | 何时加 |
|---|---|---|---|
| `rcLobeKm1` / `rcLobeK` | `uint8`×2（塞进 `pathFlags` 的空位） | 重连点前后 lobe 标签 | M5 |
| `rcJ` | `float` | 预计算的 base 侧 Jacobian 项 `[资料整理 §9.2, L1736]` | M5 |
| `treeRngRoot` | `uint` | path tree 的 replay 根（现在 `initRandomSeed` 兼任） | M3 |
| `lightPdf` | `float` | 最后一段的光源采样 pdf（技术 MIS 用） | M3（BSDF 命中臂） |

原则：

- `float3` = 12 B / 4 B 对齐（`GLSLForceScalarLayout=1`），**不要按 std430 补 padding**；
- 新字段一律 `static_assert(offsetof(...) == N)`；`sizeof % 8 == 0`；
- **不存整条路径**：只存"一个重连顶点 + 两个种子"（GRIS 的常数存储结论）`[GRIS §7.4, p.13]`。

### 4.2 `pathFlags` 位域（现状 + 建议）

```
bit  0      : RcHasSecond（现有：第 3 段命中发光体）
bits 4-7    : tech（现有：0=BSDF）
bits 8-11   : pathLen（段数 D，现有）
bits 12-19  : rcId（现有）
bits 20-23  : ℓ_{k-1}（新增，M5）
bits 24-27  : ℓ_k（新增，M5）
bits 28-31  : 保留
```

改位域必须同步改 `ReSTIR_PTShaderio.h` 的注释与所有消费者；**不要复用已占用的位**。

### 4.3 上一帧数据

- 静态相机/静态场景：`prevViewProjMatrix` + 重打主光线即可重建上一帧接收点（现有 `makeStaticPrimaryRayPT`）。
- **反向求值 `p̂_prev(T^{-1}(y_c))` 需要"上一帧那个像素的接收点"**：用 `prevPixel` 打一条主光线，得到 `x1_prev / n_prev / mat_prev / TBN_prev`，再沿 `ω_c` 打一条光线得到 `x2'`。
  两条光线都**不消费 RNG**（`traceSurfacePT` 内部不调 `rand`），所以不会破坏逐字节回归。
- 动态实例不支持：写 TODO，并在 provenance 里写死"static camera + static scene"。

### 4.4 对齐与断言范本

照 `ReSTIR_GI2Shaderio.h:368-431` 的写法：一个结构体 + 全字段 `offsetof` 断言 + `sizeof` 断言。
`CHECK_STRUCT_ALIGNMENT` 只要求 `sizeof % 8 == 0`；不要自己发明 16 B 对齐。

---

## 5 Pass 设计

### 5.1 总览

| # | pass | 读 | 写 | RNG | 关掉时 |
|---|---|---|---|---|---|
| 1 | `createGBuffers`（光栅） | 场景 | 速度 | 无 | — |
| 2 | `initial` | G-buffer、灯、`initSeed` | path tree → 1 条 canonical + reservoir | 主光线 jitter、每顶点 BSDF、NEE | 永远开 |
| 3 | `temporal` | 当前 + 上一帧 reservoir | 合并后 reservoir | 只消费"选谁"的 1 个 | `temporalReuse=0`：整 pass 跳过 |
| 4 | `spatial` | 当前 + k 邻居 | 合并后 reservoir（读 A 写 B） | 邻居槽选择 | `spatialNeighbors=0`：跳过 |
| 5 | `shade` | reservoir | `f(Y)·W` | 无 | 永远开 |

**RNG 契约（最重要的一条）**：replay 必须逐位复用 base path 的随机数；任何"按几何/样本内容决定是否多抽一个"的分支都会让 PSS 的 `J≡1` 失效。
现有 `sampleLobe_PT` + `sampleBSDF_PT` 的固定配额就是为此存在的，**M2/M3 不许绕过它去直接调 `BSDF_SAMPLE`**。

### 5.2 initial：path tree + NEE + RIS 选路

```text
seed      = hash(pixel, frame); jitter = (frame==0 || temporalReuse) ? center : (r1,r2)
primary   = cameraRay(pixel + jitter)
hit x1    → payload surface; initRandomSeed = seed_after_jitter
tree      = {}   // 每个 D 一条候选
for hop = 1 .. maxPathLength-1:
    // (a) 当前顶点做一次 NEE：得到 D = hop+1 的候选
    (lightPos, lightPdf, Le) = sampleLight(vertex)          // 固定消耗
    y = path(x1..vertex, lightPos)
    f = beta * bsdf * cos * Le * m_t                       // m_t：技术 MIS（NEE-only 时 =1）
    tree.add(y, f, pSource = pdfProd * lightPdf, D = hop+1)
    // (b) BSDF 继续下一跳
    sampleLobe_PT + sampleBSDF_PT                          // 固定 1+3 消耗
    trace vertex -> next
    if next is emissive:
        // BSDF 命中发光体：M2 先丢弃（NEE-only），M3 再按 m_t 计入 D=hop+1
        break
    if miss or depth limit: break
// RIS：树内不同 D 互不相交 ⇒ m_i = 1
select Y by w_i = p̂(Y_i) / pSource_i                       // WRS，消费 1 个随机数
reservoir = { Y, pHat = p̂(Y), weightSum = Σw_i, M = 1, pathFlags = {...} }
```

要点：

- **每个候选的 `pSource` 必须和它的 `f` 匹配**（NEE 的 pdf 要换算到立体角：`p_light_area · cos/r²`）。
- `m_t` 只在"同一长度的两种技术"之间分配；NEE-only 时恒 1。
- 树里**每个 D 至少一条**候选，这是 D3 的验收点，不是可选项。

### 5.3 temporal：正/反向求值 + merge

```text
if frame==0 or no receiver: 透传
prevPixel = project(x1, prevViewProj)                      // 现有 MA4
prev = reservoirPrev[prevPixel]
if prev has no sample (M==0 or pHat<=0 or weightSum<=0):
    透传 canonical（M=1）                                   // 空样本不参与 merge（见 §6.4）
else:
    c  = min(prev.M, mCap)
    // 正向：把 prev 的样本搬到当前域，重算目标与 pdf
    y_p = shift(prev, x1)          // direction-identity 或 reconnection
    p_cp = p̂_cur(y_p);  J = ...
    // 反向：把 canonical 搬到上一帧域，只求目标（不选样本）
    x1_prev = primaryRay(prevPixel)
    p_pc = p̂_prev(T^{-1}(y_c))     // ★ D1
    // 权重
    m_c  = p_c / (p_c + c*p_pc)
    m_p  = c*p_p / (p_cp + c*p_p)
    w_c  = m_c * p_c / pSource_c
    w_p  = m_p * p_cp * W_prev * J
    // merge（先加后测；M 无条件加）
    weightSum = w_c + w_p;  M = min(mCap, 1 + prev.M)
    select by w_p/weightSum（消费 1 个随机数）
    W = weightSum / pHat_sel
```

- `p_cp == 0` 时 `m_p=1` 但 `w_p=0`；`m_c` 仍按 `p_c/(p_c+c·p_pc)` 算（**不要**因为"候选没命中"就把 `m_c` 设 1）。
- 失败（shift undefined / J≤0 / 非有限）⇒ `w_p=0`、`m_p=0`、`m_c=...` 照算；**不跳过 merge**。
- 空样本不参与 merge：`m_c=1`、`M=1`、canonical 满权重。**不要 carry 上一帧的 `weightSum`**（EMA）。

### 5.4 spatial：邻居 + 双向求值 + pairwise

```text
if k==0: 透传
gather k 个邻居（预烘偏移表；只看 G-buffer，绝不看样本内容）
C = 1 + k
for j in 1..k:
    if neighbor invalid (法线/深度/无样本): p_←j(y_c)=0, w_j=0, r++
    else:
        // 反向：邻居接收点 + canonical 路径
        p_←j(y_c) = p̂_j(T_j^{-1}(y_c)) * |J_j^{-1}|   // 要过 V
        // 正向：canonical 接收点 + 邻居路径
        y_j = shift(neighbor, x1); p_j = p̂_cur(y_j); J_j = ...
        w_j = m_j(y_j) * p_j * W_j * J_j
m_c = 1/C + (1/C) * Σ_j p_c/(p_c + (C-1)*p_←j(y_c))
merge：weightSum = m_c*p_c/pSource_c + Σw_j; M = min(mCap, 1 + ΣM_j)
select by w_j/weightSum
```

现成实现：`ReSTIR_PT_spatial.slang:63-66` 已经推导了 `C` 与 `r` 的闭式；**先跑通 k=1**，再开 k=3/4。

### 5.5 shade

`out = f(y_sel) * W`，`W = weightSum / pHat_sel`。渐进累积照基类：`frame 0` 覆盖，`frame N` 用 `1/(N+1)` lerp。
**不要**在这里再加 directLight 项（NEE 已经进了 `f`）。

### 5.6 RNG 契约（逐条）

1. 主光线 jitter：每像素每帧一次；`temporalReuse != 0` 时固定像素中心（现有静态控制）。
2. 每个顶点：`sampleLobe_PT`（1）+ `sampleBSDF_PT`（3）= 4 个 draw，**与材质无关**。
3. NEE：每顶点固定 draw 数（灯采样用固定 2 个 + 条件分支不许改变消耗）。
4. merge：每个候选 1 个"选谁"的 draw，**无条件消费**。
5. 邻居槽选择：独立种子，不与路径种子共用。

---

## 6 估计器细节（最容易错的地方）

### 6.1 时间 merge 的完整式子

见 §2.4。**四个容易错的点**：

1. `W_prev = prev.weightSum / prev.pHat`，不是 `prev.W`（本仓库不存 `W`）；
2. `w_p` 里乘的是 `p_cp`（当前域的目标），不是 `p_p`；
3. `m_c` 的分母里是 `c * p_pc`，`p_pc` 来自**上一帧接收点**；
4. `pSource` 要跟着样本走：重连时 `pSource_new = pSource_prev / J`（J 出现两次：`w_p` 里乘、`pSource` 里除）。

### 6.2 空间 merge 的完整式子

见 §2.5。四个点：

1. `C` 含被拒槽；
2. `p_←j(Y_c)` 要过 `V`；
3. `m_c` 的求和项分母是 `p_c + (C−1)p_←j`，不是 `p_c + p_←j`；
4. 邻居的 `p̂_j` 是**邻居像素自己的目标函数**（同一条 `luminance(f)` 公式，但接收点/材质不同）。

### 6.3 失败语义

| 情形 | 判据 | 处理 |
|---|---|---|
| 重连距离 < `d_min` | 两侧任一 | shift undefined，`w=0` |
| 背面 | **带符号** cos ≤ 0（比值本身仍取 abs） | `w=0` |
| `J` 非有限/≤0 | — | `w=0` |
| 被遮挡 | `V=0` | `w=0` |
| 落到 `p̂` 支撑外 | `p̂=0` | `w=0` |
| lobe 不存在 | `ℓ_{k−1}` 不在 `y_{k−1}` | shift undefined |
| 更早的可连顶点 `k'<k` | 双射破坏 | shift undefined |

**统一规则：失败 ⇒ 该候选以 `w=0` 参与 merge，`C`/`M` 照加，不跳过。**

### 6.4 空 reservoir 与无效候选

- **空 reservoir（`Y=∅`）没有样本可重采样** ⇒ 不参与 merge（`m_c=1`、`M=1`）。
  注意现有 `Finalize` 清空时**保留了 M**（`ReSTIR_PT_temporal.slang:574-581` 只清 `weightSum/pHat/radiance/omega/pSource`），
  这就是"有置信度、没样本"的 1/21 记账源头。修法二选一：清空时把 `M` 也清 0，或在 merge 入口把空 reservoir 的 `M` 当 0。
- **有样本但当前域目标为 0**（`p̂_cur(y_p)=0`）⇒ 参与 merge、`w_p=0`、`m_p` 按公式（通常是 1）。
- **不要**用"上一帧的 `weightSum`"当 carry：那是 EMA，不是 MIS `[MERGE_BOOKKEEPING §6.4]`。
- D2 修好后（有 NEE），空 reservoir 应该 <1%；如果还很高，说明 NEE 没生效或灯采样失败。

### 6.5 数值保护

- `p̂`、`W`、`J` 逐项 `isfinite` 检查；`p̂<=0` ⇒ `w=0`。
- `weightSum<=0` 或 `pHat<=0` ⇒ 出口清空（`M` 保留），**不要**产生 `0/0`。
- `J` 的上下界：`J∈[1e-4, 1e4]` 之外拒绝 `[推断]`（GRIS 只给了距离条件，这是工程保护）。

---

## 7 里程碑与门

> 通用规则：每条都要"绝对判据 + 门限 + 反例"。**"看起来对"不算判据。**

### M0 参考与基线（0 行算法代码）

| 判据 | 门限 | 反例 |
|---|---|---|
| 参考图存在且合法 | `PathTracing` + `useNEE=false` + 文件名 `_bsdf-d3/_bsdf-d4` | 文件名无后缀 / `useNEE=true` |
| 阶数正确 | d3 = 直射+1 弹射；d4 = 直射+2 弹射 | 用 `maxDepth=2` 当 d3 |
| 灯合法 | 启动日志 `numLights == 1`，功率断言通过 | `ReSTIR_Test_Scene`（灯引用坏） |
| 基线冻结 | 关复用 4096 帧的 PNG/dump SHA 记录 | 没记 SHA 就改代码 |
| **旧基线已作废** | `build/logs/restir_pt/**` 与 `_bin/**` 的旧 dump/图/日志已于 2026-12-10 清空 | 拿旧 SHA / 旧 `pt_reference.png` 判回归 |

产物：`build/logs/restir_pt/VERIFY_M0.md` + 参考 PNG/linear txt + provenance 五行。

### M1 D1：时间 canonical 逆移位（scope 2026-12-10 修正）

**改**：`ReSTIR_PT_temporal.slang` 的 `mC` 与 `p_pc`；加一个 test-only 开关 `RESTIR_PT_MC_REVERSE`（0 = 旧式 `1−mPrev`，1 = 新式）。

**scope（重要）**：`pPc` 只有在**源域接收点 ≠ 当前接收点**时才偏离 `pC`（跨像素 / 遮挡-去遮挡 / 动态几何）。
正确的静态时间重投影（含相机运动、静态几何）里 `T^{-1}(y_c)` 与 `y_c` 是同一个世界点与方向
⇒ `pPc=pC` ⇒ `mC=1/(1+c)=1−mPrev`，D1 **恒等**。所以：

- off0（以及任何正确的静态时间重投影）**测不出 D1**；off0 的偏差只能来自 W/M 记账（§6.4）。
- `REPROJ_OFFSET` 平移的是**源像素索引**（`temporal.slang:247`），不是相机；它制造的是**跨像素/空间**复用，
  生产路径被 `allowCrossPixel=0` 挡掉。**不能拿它当"相机运动/时间复用"的证据。**
- D1 的真正用武之地是 M4/M5（空间/重连）与动态场景。

| 判据 | 门限 | 反例 |
|---|---|---|
| **off0 恒等** | `mC == 1−mPrev`（≤1e-6）、`pPc==pC`；能量/块中位与 rev0 **统计等价**（不是逐字节） | `mC` 偏离 ⇒ 恒等 early-out 没生效 |
| 帧数无关 | 512 vs 4096 的比 ∈ [0.99,1.01] | 漂移 >2% ⇒ W/M 瞬态没修好（不是 D1） |
| 跨像素（**诊断，不作 M1 门**） | 只报 `pPc>0` 占比与能量；A2 归 M4/M5 | 拿 off2/off8 当时间复用证据 |

**如果 off0 变了**：先查 `prevPixel == index` 的恒等 early-out 是否生效（`pPc` 应直接等于 `pC`）；
再查新的主光线是否用了不同的 jitter/seed。

**如果 off2/off8 仍不在门内**：那不是 M1 的失败——它是**跨像素方向复用**（`J=1` 的近似 + 支撑/目标不匹配），
按 M4/M5 处理；不要为了它回退 D1，也不要调 `m_c`。

### M2 D2：initial 加 NEE（NEE-only）

| 判据 | 门限 | 反例 |
|---|---|---|
| 空 reservoir 率 | <1%（dump 统计 `weightSum==0`） | 仍 ~90% |
| 关复用臂对 d3 参考 | 线性全局 ±1%，块中位 ±2% | 差 >2% |
| 与旧纯 BSDF 臂的关系 | 两者都应收敛到同一参考 | 只对上一个、另一个偏 |
| 采样自检 | 每顶点 draw 数单值（`rngOverflow=quotaOverflow=0`） | 非 0 |

### M3 D3：path tree + 长度 RIS

| 判据 | 门限 | 反例 |
|---|---|---|
| 每个长度都有候选 | `D=2..maxPathLength` 的候选计数 >0（逐像素） | 某长度恒 0 ⇒ 支撑缺口 |
| 关复用臂对 d4 参考 | 线性全局 ±1% | 差 >2% |
| 长度直方图 | 与 `maxPathLength` 单调、无空洞 | 全挤在 D=2 |
| 与 M2 的 d3 一致性 | d3 配置下与 M2 逐字节或 ≤0.1% | 变了 ⇒ 树改变了 d3 的采样 |

### M4 空间 pairwise（重连顶点）

| 判据 | 门限 | 反例 |
|---|---|---|
| canonical 指纹 | `E[m_c]` 按 `q_c` 分组 == `1/C+q_c/C²`，偏差 <1% | 用 `1−Σm_j` 会整体偏高 |
| 绝对偏差 | 对参考 k=1..3 ≤0.5% | >2% |
| k=0 退化 | 与 M3 逐字节相同 | 不同 |
| 可见性 A/B | 关 `V` 只作诊断，**不判 PASS** | 拿它当优化证明 |

### M5 hybrid shift

| 判据 | 门限 | 反例 |
|---|---|---|
| `i→i` 恒等 | `J=1`（<1e-4）、lobe 序列逐位相同 | lobe 不同 ⇒ 没拷 `ℓ_{k−1}` |
| 互逆 | 交换新旧接收点两次 `J` 之积 == 1（<1e-4） | 0.5 / 2 |
| replay ≡1 | replay-only 段的 PSS `J` 恒 == 1（<1e-6） | 0.97 |
| 与 M4 比 | 能量变化 ≤2% 且方向可解释 | 整体变亮 >5% |
| 拒绝码 | 四类拒绝（backside/distance/J/vis）各自 >0 且可解释 | 全落"其它" |

---

## 8 夹具与参考图

### 8.1 参考硬规则

见 §1.3 与 `会话执行前的必读清单.md` §R1。补充：

- 参考图必须有**同帧、同分辨率、同场景**的 provenance；文件名 `_bsdf-d<N>` 的 N = `maxDepth`（`d3` = 直射+1 弹射，`d4` = 直射+2 弹射）；
- 帧数：`PT_SAVE_FRAME=4095` 才是 4096 个样本；
- 线性域文本用 `PT_SAVE_LINEAR`，比较前确认两份都是线性。

### 8.2 现有夹具体检

| 场景 | 活跃灯 | 有遮挡 | 能测到几跳 | 能否当绝对参考 |
|---|---|---|---|---|
| `restir_gi2_analytic` | 1 area | 否 | 只直射（几何上没有间接） | 能（直射闭式解） |
| `restir_gi2_analytic_f90` | 1 | 否 | 只直射 | 能（交叉验证） |
| `veach-ajar` | 1 area | 是 | d3 = 直射+1 弹射 | 能（相对 d4 参考） |
| `restir_pt_multibounce` | 1 area | 是 | 设计上 d4 | **未验证**（参考未产出、灯断言未跑） |
| `ReSTIR_Test_Scene` | 1 但坏 | — | — | **不能** |

### 8.3 新建/修复 multibounce 夹具（M3 的前置）

要求：

1. 1 盏合法 area 灯（`<light>.instanceRef` 指向活实例，功率断言通过）；
2. 几何上强制 `camera→x1(floor)→x2(wall)→x3(light)`，即 x1 看不到灯、x2 能看到；
3. 无镜面（先用 diffuse/rough），避免 NEE-only 的 delta 问题；
4. 提供 `pt_reference_bsdf-d4.png` + linear txt（PathTracing，`useNEE=false`，≥16384 spp）；
5. 提供"只直射"的解析锚点（x1 的 NEE 项），用来分段验证。

### 8.4 参考生成命令（模板）

```powershell
# 改 rendererInfo.xml：type=PathTracing, maxDepth=3/4, useNEE=false, scene=...
pwsh -File src\renderer\ReSTIRPT\tools\check_ref_config.ps1   # 硬门：useNEE=false；d4 会出现 maxDepth≠3 的 WARN，属预期
$env:PT_SAVE_FRAME=4095; $env:PT_SAVE_LINEAR=1
& _bin\Release\FzbRenderer_nvvk.exe 2> build\logs\stderr.txt
# 产物改名成 pt_reference_<scene>_bsdf-d<N>.png / .txt，并写 provenance
```

---

## 9 诊断与 dump

### 9.1 dump 列（当前 23 列，append-only）

| col | 含义 | 用于 |
|---|---|---|
| 0-1 | x, y | 像素坐标 |
| 2-4 / 5 | hitPos / matIdx（x1） | 闭式解掩膜 |
| 6-8 / 9 / 10 / 11 | f(z) / W / pHat / hitCount | 能量与诊断 |
| 12-14 | linearColor（save 帧累积线性图） | 能量门 |
| 15 / 16 / 17 | p_source / m_prev / accept | M1 / 接受率 |
| 18 / 19 / 20 | hit2 / J / \|omega\| | depth3 / 重连 |
| **21 / 22** | **m_c / p_pc**（M1 新增） | D1 诊断 |
| 计划（M3/M4） | pathLen / rejectCode | 追加，不插队 |

**列序真相源**：实际 writer（`ReSTIR_PT.cpp:571-578`）＋ `build/logs/restir_pt/compare_energy.py` 文件头，两者必须同步。
**不要为了凑计划列改 writer**（会作废已冻结的 dump）。

### 9.2 探针（test-only，默认 0）

| 探针 | 作用 | 注意 |
|---|---|---|
| `RESTIR_PT_MC_REVERSE` | 0 = 旧 `1−mPrev`，1 = 新逆移位 | D1 的 A/B；**off0 下两者恒等** |
| `RESTIR_PT_REPROJ_OFFSET` | **平移源像素索引**（`temporal.slang:247`），不是相机；制造**跨像素/空间**复用 | 生产被 `allowCrossPixel=0` 挡掉；**不能当相机运动/时间复用证据**；只作 M4/M5 空间探针 |
| `RESTIR_PT_FORCE_INVALID` | 强制候选无效 | **只用于诊断，不判 PASS** |
| `RESTIR_PT_FORCE_EMPTY_SRC` | 强制空源 | 同上 |
| `RESTIR_PT_NEE_ONLY` | 只 NEE 收尾 | M2 A/B |
| `RESTIR_PT_LEAK_CHECK` | 逐顶点 `f` 求和 vs 图像能量 | 查漏 |

**offset ≠ 相机运动（2026-12-10 记录）**：`prevPixel.x += reprojOffset` 只改**查表位置**；相机、投影、当前 x1 都不动。
真实相机运动由 `Scene.cpp:472` 的 `prevViewProjMatrix` 处理（`prev = 上一帧 viewProj`）。
正确的静态时间重投影下 `T^{-1}(y_c)` 与 `y_c` 是同一个世界点 ⇒ `pPc=pC`、`mC=1/(1+c)`，**D1 恒等**；
D1 的可观测范围只有：跨像素、遮挡/去遮挡、动态几何。

### 9.3 判据脚本

- `m0_gates.py`：门 1/2/3（闭式解、mode0/mode1、SHA）；
- `m1b_gates.py`：B1/B2/B3；
- `m1a_gates.py`：A1–A4（**跨像素 offset 曲线，空间探针，不属 M1 门**）；
- `m1c_reverse.py`（计划）：M1 的 off0 恒等（`mC==1−mPrev`、`pPc==pC`）+ 能量/块中位统计等价 + 帧数无关；
  **不要**把 off2/off8 当 M1 门。
- 所有脚本必须带 `--selftest`（喂合成 dump，验证判据本身会 FAIL）。

---

## 10 风险清单

1. **D1 修完 off0 不变**：如果变了，先怀疑新的主光线改动了 jitter/seed，或浮点顺序变了（`p_pc` 的计算路径）。
2. **NEE 改变 RNG 流**：M2 之后，d3 的旧 SHA 全部作废；**重冻基线**，不要拿旧 SHA 判回归。
3. **路径树的支撑缺口**：树里每个 D 只有一条候选，若某个 D 的 `p̂` 支撑没被覆盖，会收敛到偏暗的固定点。判别法：帧数 ×10 后仍不降 ⇒ 缺口。
4. **`m_c` 的 `p_pc` 需要上一帧 BVH**：本仓库静态场景可以用当前 BVH；动态场景会失效（写 TODO，不要假装支持）。
5. **lobe 标签与位域**：M5 改 `pathFlags` 时，所有 dump/脚本的位解释都要同步，否则数会"莫名其妙"变。
6. **重连点的唯一性**：base 预计算的最小 k 与 offset 重新判断的 k 必须一致；不一致 ⇒ undefined。不要"挑一个能连的"。
7. **J 的方向**：`J` 出现两次（`w_i` 乘、`pSource` 除）；只乘不除会让能量随距离漂。
8. **公共文件**：`pathTracingCommon.slang` 的 `NEE_MAX_SAMPLE_NUM=1` 不要改；多灯场景用单灯夹具 + `lightMask`。
9. **GBK**：`Renderer.cpp` 等只做最小替换。
10. **判据依赖 dump 列**：改列 = 改脚本；脚本与 shader 必须同一 commit。

---

## 11 不做的事（第一版边界）

| 不做 | 为什么 | 何时做 |
|---|---|---|
| 降噪（SVGF/FLIP） | 会把有偏掩盖成"看起来好" | 偏差验证通过后 |
| 体积介质 | 需要 volumetric shift map，论文列为 future work | 不做 |
| 动态实例 | 需要 velocity buffer + 上一帧 AS | 静态版稳定后 |
| 多 canonical `\|R\|>1` | 公式要换通用形式，收益未验证 | 不做 |
| 发光三角形光表 | 先用解析面光 + 单灯夹具 | 跑任意场景时 |
| 可见性复用 | Course S8 p.47「Any visibility reuse introduces bias」 | 只在 decoupled shading 里做 |
| 有偏 MIS 近似 | 先要有一个无偏的基线 | 性能阶段 |

---

## 12 编辑边界与协作

### 12.1 目录边界

默认只改 `src/renderer/ReSTIRPT/**`。例外只有注册用的 `Renderer.cpp`（4 行 ASCII）与 `rendererInfo.xml`（一个 `<ReSTIR_PT>` 块），一次性。
不改 `src/common/**`、`src/feature/**`、`ReSTIRGI2/**`、其它渲染器、`third_party/**`、既有 `resources/**`。

### 12.2 三个角色的分工

- **lead**：定契约、拆任务、写判据、跑/看数、裁决；**不写码**。
- **coder**：只按任务书改指定文件；交付 patch 摘要 + 自检命令与数。
- **reviewer**：只读，逐条对照依据；输出 `文件:行 + 触发条件 + 后果 + 建议 + 置信度`。
- **verifier**：只跑脚本/读 dump；报 PASS/FAIL + 一个数；不改任何东西。

### 12.3 提交粒度

- 一次提交只做一件事：D1 一个 commit、NEE 一个、path tree 一个、hybrid 一个。
- 每个 commit 的 message 必须带：改了什么、判据是什么、哪条数从多少到多少。
- 判据没过不许提交"实验性"改动；实验放 `build/logs/`，不进 git。

---

## 附录 A 与旧方案的差异（为什么重写）

| 旧版（2026-12-09） | 本版 | 原因 |
|---|---|---|
| 把 M1-A 的"空槽记账"当唯一未解 bug | 把 D1（求值点）列为头号，空槽降为 D2 的症状 | `1−mPrev` 与 GI2 已修的 A 式同构；空槽是缺 NEE 的表现 |
| 认为 M-cap 是"有偏设计、只量不修" | 保留 M-cap=20，但要求 `M` 无条件相加、不 carry | `M` 是置信度不是样本数；carry 是 EMA |
| 没有 path tree，只有单路径 | path tree 是 M3 的核心 | GRIS 实时版就是一棵树；长度支撑必须靠它 |
| 参考链条止于 analytic 直射 | 增加 d3/d4 的纯 BSDF 参考与 multibounce 夹具 | analytic 几何上没有间接，测不了 PT |
| 没有明确"求值点"纪律 | §2.3 单独成节，M1 有 A/B 探针 | 这是最贵的一类错误 |

## 附录 B 术语

| 术语 | 含义 |
|---|---|
| canonical | 域 = 当前像素、恒等 shift、覆盖 `p̂` 支撑的输入样本 |
| confidence / `M` | 水库的置信权重，不是样本数；`M_cap` 钳制它 |
| `p̂_{←i}` | 把域 i 的目标函数拉回当前域：`p̂_i(T_i^{-1}(y))·\|∂T_i^{-1}/∂y\|` |
| PSS | primary sample space；`p_U=1`，replay 的 `J≡1` |
| hybrid shift | random replay 前缀 + 唯一重连点 + lobe 拷贝 |
| `d_min` / `α_min` | 重连距离下界 / per-lobe GGX 粗糙度下界（GRIS 原文叫 `d_max`） |
| empty reservoir | `Y=∅` / `weightSum=0`，没有样本可重采样 |

## 附录 C 一页速查（打印用）

```
时间：m_c = p_c/(p_c + c·p_pc)      ← p_pc 是"当前样本在上一帧域的目标"
      m_p = c·p_p/(p_cp + c·p_p)
      w_c = m_c·p_c/pSource_c ; w_p = m_p·p_cp·W_prev·J
空间：C = 1+k
      m_c = 1/C + (1/C)Σ p_c/(p_c+(C−1)p_←j(y_c))
      m_j = ((C−1)/C)·p_←j(y_j)/(p_c+(C−1)p_←j(y_j))
      p_←j(y) = p̂_j(T_j^{-1}(y))·|J_j^{-1}|   （过 V）
出口：W = weightSum/pHat_sel；M = min(20, 1+M_prev)
失败：w=0，不跳过，C/M 照加

铁律：Σm=1 只在【同一个 y】上成立；不同样本的 m 不能相加（禁止 1−Σ）
      p_← = 原像素域的 p̂ × "当前→原像素"的逆 J（等价：正向 J 放分母）
```
