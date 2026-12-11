# ReSTIR PT 实现参考手册——从 RIS 到 ReSTIR Path Tracing

> **用法（2026-12-10）**：本文是 **约 250 KB 的论文整理库**，**只 grep、不整读**（整读 ≈ 80k token，
> 而且之后每步重发）。查公式编号/页码用 `grep "Eq 38"` 这类；命中的位置读 ±20 行。
> 查什么去哪：先看 `资料查询.md`（公式/概念 → 本文与方案的行号索引）。工程方案见 `ReSTIR_PT_落地方案.md`；
> 读码/写码的规矩见 `会话执行前的必读清单.md`。

面向在 `src/renderer/ReSTIRPT/` 里从零实现 ReSTIR Path Tracing（Vulkan + Slang，参考 nvpro_core2）的工程师。本文不是论文翻译，而是把 13 份资料（合计 448 页）重新组织成「照着写代码」的顺序：先立符号与估计器，再逐级搭到 hybrid shift 的 Jacobian 与 reservoir 布局。

## 0 阅读导引

### 0.1 13 份资料清单与目录错位警告

> ⚠️ **动工前必读：资料目录命名与实际内容不一致。**
> - `ReSTIR GI\ReSTIR.pdf` 实际是 **ReSTIR 2020 原始论文**（Bitterli et al.，动态直接光照），17 页；
> - `ReSTIR PT\ReSTIR PT.pdf` 实际是 **ReSTIR GI 2021**（Ouyang et al.，HPG 2021），13 页；
> - **真正讲 ReSTIR PT 的是** `GRIS\Generalized Resampled Importance Sampling Foundations of ReSTIR.pdf`（Lin et al.，SIGGRAPH 2022，23 页）+ `GRIS_supplemental.pdf`（12 页）。
> 
> 换句话说：**目录里叫「ReSTIR PT」的那份不是 ReSTIR PT**。按目录名找论文的人一定会找错。

| 编号 | 实际文件（相对 `src/renderer/ReSTIRPT/资料/`） | 真实标题 | 作者 / 年份 | 页数 | 一句话内容 |
|---|---|---|---|---|---|
| doc01 | `GRIS\Generalized Resampled Importance Sampling Foundations of ReSTIR.pdf` | *Generalized Resampled Importance Sampling: Foundations of ReSTIR* | Lin et al. / SIGGRAPH 2022 | 23 | **ReSTIR PT 本体**：GRIS 理论（无偏贡献权重、移位映射、三类 MIS 权重）+ 实现细节 + 结果 |
| doc02 | `GRIS\GRIS_supplemental.pdf` | GRIS 补充材料（Supplemental Material） | 同上 | 12 | 定理证明（Thm A.1–A.4）、MIS 权重推导（§S.1）、PSS 形式（§S.3）、参数探索（§S.6） |
| doc03 | `GRIS\详细教程\12023ReSTIR_Course_Welcome.pdf` | *A Gentle Introduction to ReSTIR* — Course Welcome | Wyman 等 / SIGGRAPH'23 | 10 | 课程开场：动机、时间表、四条 takeaway、2.4 ms vs 7.8 ms 对比图 |
| doc04 | `GRIS\详细教程\2023ReSTIR_Course_Notes.pdf` | 同上 — **Course Notes（全文）** | 同上 | 61 | 全套课程笔记：RIS→WRS→ReSTIR DI→跨域→ReSTIR PT→优化，含 7 份伪代码 |
| doc05 | `GRIS\详细教程\22023ReSTIR_Course_Preliminaries.pdf` | 同上 — Preliminaries | 同上 | 17 | MC / 支撑集 / MIS / 无偏贡献权重四件预备知识 |
| doc06 | `GRIS\详细教程\32023ReSTIR_Course_RIS.pdf` | 同上 — Resampled Importance Sampling | 同上 | 52 | RIS 的五步流程、新旧权重写法对照、UCW 的来源 |
| doc07 | `GRIS\详细教程\42023ReSTIR_Course_DirectLight_and_Spatiotemporal.pdf` | 同上 — Direct Lighting and Spatiotemporal Reuse | 同上 | 68 | ReSTIR DI 全流程：pass 划分、蓄水池、时空复用、可见性 pass |
| doc08 | `GRIS\详细教程\52023ReSTIR_Course_ReuseBetweenDomains.pdf` | 同上 — Reusing Between Domains | 同上 | 41 | 跨域复用的合法性：双射、Jacobian、反向 shift 求 MIS |
| doc09 | `GRIS\详细教程\62023ReSTIR_Course_ExtendingReuse.pdf` | 同上 — Extending Reuse（ReSTIR Path Tracing） | 同上 | 63 | ReSTIR PT：path tree RIS、hybrid shift、PSS、reservoir 布局 |
| doc10 | `GRIS\详细教程\72023ReSTIR_Course_AlgorithmicOptimizations.pdf` | 同上 — Algorithmic Optimizations | 同上 | 19 | $O(M^2)$ 问题与四套解法（常数 MIS / debiasing / 邻居拒绝 / pairwise MIS） |
| doc11 | `GRIS\详细教程\82023ReSTIR_Course_LowLevelOptimizations.pdf` | 同上 — Low-Level Optimizations | 同上 | 52 | GPU 工程：缓存发散、光源子集、分层 RIS、拆 kernel、可见性复用的警告 |
| doc12 | `ReSTIR GI\ReSTIR.pdf` | *Spatiotemporal Reservoir Resampling for Real-Time Ray Tracing with Dynamic Direct Lighting* | Bitterli et al. / SIGGRAPH 2020 | 17 | ReSTIR DI 原始论文：蓄水池合并、偏差定理、有偏/无偏两版 |
| doc13 | `ReSTIR PT\ReSTIR PT.pdf` | *ReSTIR GI: Path Resampling for Real-Time Path Tracing* | Ouyang et al. / HPG 2021 | 13 | 路径复用：可见点/样本点、立体角 Jacobian、样本验证 |

页数逐份核对过（PDF 内 `/Type /Page` 计数），13 份相加 **448 页**。

### 0.2 真正讲 ReSTIR PT 的是哪份

ReSTIR PT ≠ ReSTIR GI。三者的关系必须一次分清：

- **ReSTIR DI**（doc12）= 在**全局光源表面**上复用样本，复用不需要移位映射（光源空间与像素无关）。
- **ReSTIR GI**（doc13）= 在**着色点局部方向球**上复用，第一次引入移位映射与立体角 Jacobian，但**复用只覆盖相机路径前两个顶点**，$x_2$ 之后的路径被折叠进 $L_o$，且为了性能做了「出射辐亮度沿新方向不变」的近似 → **有偏**。
- **ReSTIR PT**（doc01 §7–§8）= 把 GRIS 理论套到**任意长度的路径**上：路径空间按长度分层、每顶点带 lobe 标签、移位映射可以停在任意可连接顶点、MIS 权重通过**反向 shift** 求值。目标是**无偏**。

所以对照阅读的优先级是：**doc01 §4–§8 是理论主干**（§4 广义 RIS、§5 收敛与 MIS 权重、§6 图像上的摊还/ReSTIR 链、§7 移位映射设计、§8 实现），doc09（slides）与 doc04 §6 是同一批内容的另一种讲法（更直观、带页图），doc13 只作为「有偏前身」的对照材料。

**关于 GRIS 的节号，必须提醒一句**：本文从 `doc01` 原文里逐个核出的章节标题是

> 4 GENERALIZED RIS · 5（收敛性 / MIS 权重：5.1、5.4、5.6、5.7）· **6 AMORTIZATION OVER AN IMAGE WITH RESTIR** · **7 DESIGNING SHIFT MAPPINGS** · **8 IMPLEMENTATION**（8.1 Jacobian 汇总、8.2 Reservoir Storage、8.3 参数）· **9 RESULTS AND DISCUSSION** · 10 CONCLUSION

所以**移位映射在 §7、实现在 §8、结果在 §9**；doc01 引言里「Section 7 designs shift mappings / Section 8 discusses ReSTIR PT」这句话是**正确**的。本手册统一用这套实际节号。有些资料摘录会把移位映射记作 §6——那是漏掉了标题带 ★ 的 §5（`CONVERGENCE AND VARIANCE ANALYSIS ★`）之后整体前移一位的结果，**引用时以原文标题为准**，详见附录 F.2。


### 0.3 两套阅读顺序

**第一遍：建立心智模型（约 3 小时，读 4 份）**

| 顺序 | 读什么 | 目标 |
|---|---|---|
| 1 | 本文 §1–§4 | 知道「候选从哪来、蓄水池怎么维护」 |
| 2 | doc04 §4.2–4.4（p.15–21） | 一帧 ReSTIR 的四个阶段，能默写 `update()` |
| 3 | doc08 全篇（41 页幻灯片，图多） | 双射与 Jacobian 为什么必须存在 |
| 4 | doc09 p.2–p.23 | hybrid shift 的构造与四条判据 |
| 5 | doc01 §4.2–§4.4、§5.6（p.5–10） | 把上面的直觉换成可证明的约束 |

**实现时查（按问题跳转）**

| 我要写…… | 查 |
|---|---|
| RIS / 蓄水池的逐行伪代码 | doc04 Algorithm 1/2/3（p.10/16/20，本文 §3.4、§4.2） |
| ReSTIR DI 的三阶段与 MIS | doc12 Alg. 5/6（p.148:6/9）+ doc04 §4.3（p.18） |
| 跨域权重的 $\lvert T'\rvert$ 放哪里 | doc04 §5.1.2（p.23）+ doc01 Eq. 13/18 |
| hybrid shift 的逐顶点判据 | doc04 §6.6（p.30–31）+ doc09 p.16–p.31 |
| hybrid shift 的 Jacobian | doc04 §6.6（p.32–33）+ doc01 Eq. 52–54（p.15） |
| reservoir 里存哪些字段 | doc01 Alg. 1（p.5，88 B）+ doc04 Alg. 6（p.33–34） |
| 参数取值 | doc01 §8.3（p.15）+ doc04 §4.4（p.19） |
| 为什么图变暗 / 有荧光点 | doc01 §9（p.16–18）与 App. B（p.23）+ doc10 全篇 |
| 为什么跑得慢 | doc11 全篇 |

### 0.4 符号约定（详见附录 A）

| 记号 | 含义 | 首次出现 |
|---|---|---|
| $\bar x$、$\mathbf{x}_i$ | 一条路径；路径上第 $i$ 个顶点（$\mathbf{x}_0$ 在相机，$\mathbf{x}_1$ 首次命中） | §0.4 |
| $\Omega_i$ / $\Omega$ | 第 $i$ 个候选的来源积分域 / 当前像素（目标）的积分域 | §6.1 |
| $T_i$、$\lvert\partial T_i/\partial x\rvert$ | 移位映射（shift mapping）及其 Jacobian 行列式（取绝对值） | §6.2 |
| $X_i$、$Y$ | 输入候选样本；RIS 选中的输出样本 | §3.1 |
| $\hat p$ / $\bar p$ | 未归一化目标函数 / 归一化目标 PDF（$\bar p=\hat p/\int\hat p$） | §2.1 |
| $W_i$、$W_Y$ | 无偏贡献权重（unbiased contribution weight）：$\mathbb{E}[W\mid X]=1/p_X(X)$ | §2.4 |
| $w_i$ | 重采样权重（resampling weight），决定「选谁」 | §3.1 |
| $c_i$ / $m_i$ | 贡献 MIS 权重 / 重采样 MIS 权重（两者都是单位分解，作用不同） | §3.5 |
| $M$ / $c$ | 候选数或置信度（confidence weight，历史名 $M$）；本手册用 $c$ 指置信度、$c_{cap}$ 指其上界 | §4.2 |
| $\ell_j$ | 顶点 $\mathbf{x}_j$ 上被采样 BSDF lobe 的索引；$\ell=N_{\mathrm{lobe}}$ 表示该顶点由 NEE 采到 | §9.4 |
| $d_{\min}$ / $\alpha_{\min}$ | hybrid shift 的距离阈值 / 粗糙度阈值 | §9.4 |

### 0.5 每条论断的出处写法

- 论文公式：`（GRIS Eq. 13）`、`（GRIS Eq. 52–54）` —— Eq 编号是原文编号。
- 讲义公式：`（Course Notes Eq 6.6）`、`（Course Notes §6.6, p.30）` —— **p. 是印刷页码**（PDF 物理页 = 印刷页 + 7）。
- 幻灯片：`（Course S6, p.16）` —— S6 = doc09，页码是幻灯片页码。
- ReSTIR 2020 用 `（ReSTIR 2020 §3.2, p.148:5）`（原文页码格式 `148:N`）；ReSTIR GI 用 `（ReSTIR GI 2021 §4.3, p.6）`。
- **所有非原文的工程建议一律加 `【推断】`**；原文没有给数值、只给了符号的，写 `待确认`。
- 章节引用 `§x.y` 默认指**本文档**的章节，指外部资料时会带资料名。

---

## 1 全局视野：从路径追踪到 ReSTIR PT

### 1.1 问题的真正形状：不是「采样不够快」，是「样本之间不共享」

实时光线追踪的预算被钉死在个位数 spp 上。资料里给出的锚点数字：

| 数字 | 含义 | 出处 |
|---|---|---|
| 16 ms / frame（30 或 60 Hz） | 单帧总预算 | Course Notes p.1（§1；30/60 Hz 见 p.i Abstract） |
| ≤ **8 rays/pixel** | ReSTIR 2020 全篇的设计约束 | ReSTIR 2020 Abstract |
| 15 ms（Zero Day）/ 50 ms（Amusement Park）@1920×1080 | 原始论文实测帧时间 | ReSTIR 2020 Fig. 1 图注 |
| **4×** | 噪声幅度减半所需的样本倍数（⇒ 想把噪声压 10× 需要 100× 样本） | Course Notes p.2 |
| 2.4 ms vs 7.8 ms | 同一场景、同为 1 spp：路径追踪 1 path/px 极其噪（2.4 ms）vs ReSTIR PT 1 sample/px 基本干净（7.8 ms）——**ReSTIR PT 更贵，但质量高一个量级**；不要读成加速比 | Course Welcome p.1 |
| 2.1 ms → 10.0 ms | 另一场景的同一对比 | Course Welcome p.3 |
| 100× – 10,000× | 作者自称的「样本数倍增器」，并自注 "Exact multiplier is hard to measure; handwavy" | Course Welcome p.3 |

关键点不是「ReSTIR 更快」，而是**同样 1 spp 的预算下，画面质量高一个量级**，代价是每像素的多趟重采样与额外的光线（Course Notes p.1）。原始论文把这件事讲得更直接：ReSTIR **复用的是「采样概率」而不是「颜色」**，所以它能无偏，而降噪器不能（ReSTIR 2020 §1）。

### 1.2 演进链条：每一步解决了什么、又欠下了什么

| 阶段 | 核心机制 | 解决了上一步的什么 | 又引入了什么新问题 |
|---|---|---|---|
| **路径追踪 PT** | 独立采样，$\langle I\rangle=f(X)/p(X)$ | — | 每像素样本独立，方差随 spp 缓慢下降 |
| **RIS**（Talbot 2005） | 从 $M$ 个候选里按 $w_i$ 抽 1 个，用 $W_Y$ 修正 | 用「便宜的代理分布」$\hat p$ 逼近「理想的但不能采样的」目标分布；$M$ 个候选的统计被聚进一个样本 | 候选必须**同域、同分布**；$M$ 越大越贵；PDF 未知时无法算 $w_i$ |
| **ReSTIR DI**（2020） | 把「上一个 pass / 邻居像素的蓄水池」当作新候选喂进 RIS | 跨像素、跨帧复用，样本成本被摊薄（$n$ 轮复用等效 $k^nM$ 个候选） | 候选来自**不同源 PDF** → 需要 MIS；$M$ 无界增长；只覆盖相机路径第 1 顶点；跨域需要移位映射与 Jacobian |
| **ReSTIR GI**（2021） | 复用「可见点→样本点」这一段，带立体角 Jacobian | 把复用推进到第 2 顶点，能处理一次间接弹射 | 复用期间假设出射辐亮度不变（**有偏**，镜面失效）；只覆盖 $x_1\to x_2$ |
| **GRIS / ReSTIR PT**（2022） | 把 RIS 推广到「相关样本 + 不同源域 + 任意移位映射」，路径空间按长度分层、带 lobe 标签 | 让任意长度的路径复用**重新变得可证明无偏**；能处理 glossy/折射 | 必须做反向 shift 求 MIS（要能对「上一帧/邻居帧」的域求值）；实现复杂度上一个台阶 |

一句话叙述：**ReSTIR 家族的每一次进步，都是把「候选集合」的边界往外推一格**——从本像素的 $M$ 个光源候选，到邻居与历史的蓄水池，再到整条路径的任意子段。每推一格就要多付一次「合法性证明」的成本：DI 付的是 MIS，GI 付的是 Jacobian，PT 付的是 MIS + Jacobian + 可逆性。

### 1.3 四份核心文献的贡献与依赖关系

- **ReSTIR 2020**（doc12）：定义了蓄水池合并的**数学等价于拼接输入流**，并给出偏差定理 $\mathbb{E}[W]=\frac{1}{p(y)}\frac{|Z(y)|}{M}$——**偏差方向恒为变暗**（ReSTIR 2020 Eq. 19）。
- **ReSTIR GI 2021**（doc13）：定义了**可见点 / 样本点**的分离，把方向球上的复用转成「表面点 + 出射辐亮度」，并给出跨像素的立体角 Jacobian（Eq. 11）。
- **GRIS**（doc01+doc02）：把 Talbot 的 RIS 推广到 **$\Omega_i\neq\Omega$、PDF 未知、样本相关**三件事同时成立的情形，给出无偏积分器的三个约束（support 覆盖 / 单位分解 / 权重有界）。
- **2023 课程**（doc03–doc11）：不是新算法，而是把上面三篇讲成**可执行的工程纪律**——7 份伪代码 + 24 条 pitfall + 性能优化取舍。

依赖关系（箭头 = 「依赖 / 推广自」）：

```text
                    Talbot RIS 2005
                    (w_i, W_Y 的雏形)
                          │
                          ▼
  ReSTIR 2020 (doc12) ────────► ReSTIR GI 2021 (doc13)
  蓄水池合并 / 偏差定理           可见点-样本点 / 立体角 Jacobian
        │                              │
        │                              │  （有偏：复用期假设辐亮度不变）
        └──────────┬───────────────────┘
                   ▼
        GRIS / ReSTIR PT (doc01+doc02)
        三个约束 + m_i + 反向 shift + lobe 扩展
                   │
                   ▼
        2023 Course (doc03–doc11)
        伪代码 / pitfall / 优化取舍
```

### 1.4 统一视角：所有变体都是「候选 + 蓄水池 + 移位 + MIS」

这句话是全文的主线，后面每章都会回扣：

> **每一个 ReSTIR 变体 = 一组候选样本 $X_i$ + 一个蓄水池 + 一个把 $X_i$ 搬到当前域的移位映射 $T_i$ + 一套 MIS 权重 $m_i$。**
> 变体之间的差别只在两个问题上：**候选从哪来？移位怎么做？**

| 变体 | 候选从哪来 | 移位 $T_i$ | MIS $m_i$ | 有偏？ |
|---|---|---|---|---|
| 基础 RIS | 本像素独立采样 $M$ 个 | 恒等（同域） | $1/M$（合法，因同分布） | 无偏 |
| ReSTIR DI | 本像素 32 个光源候选 + 上一帧 + $k$ 个邻居 | **无**（光源空间与像素无关，只重加权） | 有偏版 $1/M$；无偏版 $1/\lvert Z\rvert$ | 两版都有 |
| ReSTIR GI | 本像素 1 条路径 + 上一帧 + 邻居 temporal 蓄水池 | 复用 $[x_2,\dots,x_D]$，只改 $x_1$，乘立体角 Jacobian | 时间无 $m$；空间 $1/Z$ | 有偏（辐亮度不变假设） |
| ReSTIR PT | 本像素 path tree（多长度候选）+ 上一帧 + 3 个邻居 | **hybrid**：random replay 前缀 + 唯一重连点 + lobe 拷贝 | **防御版 pairwise MIS**（空间）+ generalized Talbot MIS（时间），$\lvert R\rvert=1$ | 可做到无偏 |

把这张表记住，后面每一章都只是在填其中的一格。

---

## 2 数学基础（Course Notes §2）

这一章的东西在普通路径追踪里几乎自动成立，但在 ReSTIR 里每一条都会**被复用机制破坏**。所以不要跳。

### 2.1 蒙特卡洛的三个层次

均匀采样（Course Notes Eq 2.2）：

$$\langle I\rangle=|\Omega|\,\frac1M\sum_{i=1}^{M}f(X_i)$$

一般形式（Eq 2.3），**每个样本可以用自己的 PDF**：

$$\langle I\rangle=\sum_{i=1}^{M}\frac1M\frac{f(X_i)}{p_i(X_i)}$$

单样本（Eq 2.4）：$\langle I\rangle=f(X)/p(X)$。

原文特意强调 $p_i$ 可以互不相同（Course Notes p.5）：

> "Notice that the probability density function $p_i$ can be different for each sample. Though it is commonplace to use the same PDF for all samples, combining samples with different PDFs is a crucial component of ReSTIR."

三个必须能背的性质：

- **无偏**：$\mathbb{E}[\langle I\rangle]=I$；
- **一致（consistent）**：$M\to\infty$ 时依概率收敛（Def 2.1.2, p.4）；
- **完美 PDF**：$f(x)/p(x)=\text{const}$ 时一个样本即零方差（p.5）——「ReSTIR 的全部努力就是让有效 PDF 尽量接近完美 PDF」。

### 2.2 PDF、support、以及支撑匹配原则

- 函数支撑集 $\mathrm{supp}(f)=\{x:f(x)\neq0\}$；随机变量支撑集 $\mathrm{supp}(X)$ = $X$ 能取到的值；连续情形 $\mathrm{supp}(X)=\mathrm{supp}(p)$（Def 2.2.1/2.2.2, p.5）。
- **无偏的唯一条件**（Eq 2.5）：$\mathrm{supp}(f)\subseteq\mathrm{supp}(X)$，原文叫「$X$ covers $f$」：

$$\mathbb{E}[\langle I\rangle]=\int_{\mathrm{supp}(X)}\frac{f(x)}{p(x)}p(x)\,\mathrm{d}x=\int_{\mathrm{supp}(X)}f(x)\,\mathrm{d}x$$

- 传统写法 $p(x)>0$ 若 $f(x)>0$，原文评论：这在实践中「很少成为问题，通常也不参与算法设计」（p.6）。

紧接着就是全文最重要的一句警告（Course Notes p.6）：

> "However, ReSTIR-derived techniques differ from the norm and easily run afoul of this requirement. Because ReSTIR mixes samples from many distributions (neighboring or past pixels, etc.) that do not necessarily cover the integrand, we need to take extra care to ensure unbiasedness."

**实现含义**：普通 PT 里支撑集几乎自动满足；一旦开始跨像素/跨帧复用，**支撑集就变成一个必须显式管理的对象**。这条原则在后续会以三种面貌反复出现：canonical 样本（§3.6）、shift 失败取 0（§6.3）、可见性只做门控（§10.7）。

### 2.3 多重重要性采样（MIS）

估计量（Eq 2.6）：

$$\langle I\rangle=\sum_{i=1}^{M}m_i(X_i)\frac{f(X_i)}{p_i(X_i)}$$

无偏的两个条件（p.6）：

1. $\sum_i m_i(x)=1$ 对所有 $x\in\mathrm{supp}(f)$（**单位分解**）；
2. $m_i(x)=0$ 若 $x\notin\mathrm{supp}(X_i)$（**支撑外权重为零**）。

balance heuristic（Eq 2.7）：

$$m_i(x)=\frac{p_i(x)}{\sum_{j=1}^{M}p_j(x)}$$

原文称它在方差意义上「最优」（脚注 6：前提是 $m_i\ge0$；允许负权重可以更好）。**朴素的 $1/M$ 只是 $m_i=1/M$，仅当所有 $X_i$ 都覆盖 $f$ 时才无偏**（p.6）——这一句后面会变成 P1 号 pitfall。

power heuristic 在 13 份资料里只在 doc12 的 MIS 回顾中出现（ReSTIR 2020 §2.2 只给 balance heuristic 的形式 $w_s=N_sp_s/\sum_jN_jp_j$），**没有给出 $\beta$ 参数的完整讨论**；工程上若要用 power heuristic，属于本文档之外的常规做法。

### 2.4 无偏贡献权重 $W$（UCW）：全书最重要的一节

问题：Woodcock tracking、photon mapping、以及 RIS 本身，**根本算不出 $p(X)$**（RIS 的输出 PDF 是一个维数逐级增长的高维积分）。

答案（Course Notes Eq 2.8）：只要存在随机变量 $W_X$ 满足

$$\mathbb{E}[W_X\mid X]=\frac1{p(X)}$$

就可以用 $\langle I\rangle=f(X)\,W_X$ 无偏地估计 $I$。原文自己都觉得意外："It is very surprising that there should be simple formulas allowing such $W_X$ to be evaluated even when $p(X)$ cannot!"（p.7）

**Definition 3.0.1（Course Notes p.8，逐字）**：

> "*An unbiased contribution weight $W_X$ is a random variable such that $\mathbb{E}[f(X)W_X]=\int_\Omega f(x)\,\mathrm{d}x$ regardless of $f$.*"

**Tip 3.1（p.8，P2 号 pitfall 的出处）**：

> "We write $W_X$ instead of $W(X)$: **this is not a function since it cannot be evaluated at arbitrary $X$. Do not use in MIS weights!**"

GRIS 把同一件事提升为定义与定理（GRIS Def. 4.1 / Eq. 8）：

$$\mathbb{E}\big[f(X)W\big]=\int_{\mathrm{supp}(X)}f(x)\,\mathrm{d}x\qquad\text{（对任意可积 }f\text{）}$$

并且给出**等价性**（Eq. 9 与 Thm A.1）：

$$\mathbb{E}\big[W\,\big|\,X\big]=\frac1{p_X(X)}$$

> "Any unbiased estimator for the reciprocal marginal PDF (Equation 9) is an unbiased contribution weight (Equation 8) and vice versa (Theorem A.1)."

**为什么 $W$ 比 $1/p(X)$ 更一般**：$1/p$ 要求 $p$ 可解析求值；$W$ 只要求「在条件期望意义上等于 $1/p$」。于是任何「能算出一个期望正确的倒数密度」的过程（RIS、photon map、蓄水池合并）都能当 $W$ 用。**这正是 ReSTIR 能跨域复用的合法性基础**：你不需要知道被复用样本的 PDF，只要它的 `W` 满足 Eq. 9。

### 2.5 统一估计器形式

由上面两条，全文所有估计器都长成同一形状：

$$\boxed{\;\langle I\rangle \;=\; f(Y)\;W_Y\;}$$

| 场景 | $f(Y)$ | $W_Y$ | 出处 |
|---|---|---|---|
| 普通 MC | 被积函数 | $1/p(Y)$（解析） | Course Notes Eq 2.4 |
| RIS | 被积函数 | $\frac{1}{\hat p(Y)}\sum_j w_j$ | GRIS Eq. 22 |
| ReSTIR DI（合并后） | 直接光被积函数 | $\frac{1}{\hat p(Y)}\cdot\frac{w_{sum}}{c}$ | ReSTIR 2020 Eq. 6′ |
| ReSTIR PT | PSS 路径贡献 $F(Y)$ | $\frac{1}{\hat p(Y)}\sum_j w_j$ | GRIS Eq. 22 / Course Notes Alg. 6 |

一句话：**ReSTIR 的全部工程复杂度都花在「怎么算出一个可信的 $W_Y$」上，而 $f$ 永远是那个平凡的、可分析的被积函数**。这也解释了为什么调试 ReSTIR 时几乎所有错误都表现为「能量不对」而不是「形状不对」。

---

## 3 重采样重要性采样 RIS

### 3.1 朴素 RIS（Talbot 2005）

动机（Course Notes p.8）：理想 PDF 常常没有解析形式；即便有，也常常无法按它采样。RIS 的办法是拿 $M$ 个候选 $(X_1,\dots,X_M)$，给每个算一个重采样权重 $w_i$，**按 $w_i$ 比例随机选一个输出**。

$$\Pr[\text{选中 }i]=\frac{w_i}{\sum_{j=1}^{M}w_j}\qquad\text{（Course Notes Eq A2 / S2 p.9）}$$

talbot 原始形式（ReSTIR 2020 Eq. 5 / Course Notes Eq 3.1）：

$$w_i=\frac{\hat p(X_i)}{p(X_i)},\qquad W_Y=\frac{1}{\hat p(Y)}\,\frac1M\sum_{j=1}^{M}w_j$$

**关键洞察**（Course Notes p.8）：「$X$ 是一个样本，但某种意义上代表了很多个」——这句话在 p.9 再次出现：*"While $X$ is one sample, it in a sense represents many; this representation is encoded into its improved PDF, and reflected in the unbiased contribution weight $W_X$."*

现代写法（GRIS Eq. 1、Eq. 7 / Course Notes Eq 3.2）把 $1/M$ 挪进 $w_i$：

$$w_i=\frac1M\frac{\hat p(X_i)}{p(X_i)},\qquad W_X=\frac{1}{\hat p(X)}\sum_{i=1}^{M}w_i$$

原文给的理由（p.9，逐字）：

> "We follow the generalized formulation [4] that moves the $1/M$ factor into the resampling weights $w_i$. This is equivalent, but gives simpler math and algorithms. **As we will see, the job of the $1/M$ is a resampling MIS weight. It is not there to average of the $w_i$ weights**, as suggested by Equation 3.1."

> ⚠️ **易错点 (a)：$1/M$ 的身份。**
> 现代 RIS 写法里 $w_i$ 内部的 $1/M$ **是一个 MIS 权重**（$m_i=1/M$），不是「对 $M$ 个权重求平均」的因子。GRIS 的广义 $W_Y$（Eq. 22）里**没有额外的 $1/M$**——因为 $1/M$ 已经并进 $w_i$ 了。对照自己代码时必须先问一句：**我的 $m_i$ 里有没有 $1/M$？** 有，就直接用 $W_Y=\frac{1}{\hat p(Y)}\sum_j w_j$；没有，就要补。这两套写法差一个常数倍，混用就是 100% 的能量错误。

### 3.2 权重、归一化因子与 $W_Y$ 的推导

设选择索引 $s$ 的 PMF 为 $p_s(i)=w_i/\sum_j w_j$。给每个候选配一个贡献函数 $g_i$，只有 $s=i$ 时计入（GRIS Eq. 10）：

$$\mathbb{E}\!\left[\frac{g_s(X_s)W_s}{p_s(s)}\right]=\sum_{i=1}^{M}\int_{\mathrm{supp}(X_i)}g_i(x_i)\,\mathrm{d}x_i$$

取 $g_i=\frac1M f$（同域、同支撑、$w_i>0$），即退回基本 RIS（GRIS Eq. 11–12）：

$$W_Y=\frac1M\frac{\sum_{j=1}^{M}w_j}{w_s}W_s$$

对照 Def. 4.1 立刻认出这就是 Eq. 8 的一个特例。**推导只用了三件事**：选择概率的定义、条件期望的展开、$g_i$ 的选取。GRIS 后面所有推广（任意域、任意移位、任意 MIS）都是在这三步上加东西。

归一化因子视角（Course Notes Tip 3.3 / GRIS Eq. 24）：

$$\sum_{i=1}^{M}w_i=\hat p(X)W_X,\qquad \mathbb{E}\!\left[\sum_{i=1}^{M}w_i\right]=\int_\Omega\hat p(x)\,\mathrm{d}x=\|\hat p\|$$

**所以 $\sum_i w_i$ 就是「$\hat p$ 的归一化因子」的估计量**。这一句话后面会变成 GRIS 全部收敛性分析的支点（§8.6）。

### 3.3 无偏性条件

RIS 无偏当且仅当（Course Notes p.10）：

1. **$\hat p>0$ 处 $f\neq0$ 必须有 $\hat p>0$**：原文 "the target function $\hat p$ must be positive whenever $f$ is non-zero"；若 $\hat p(x)=0$，$x$ 永远不会被选中；
2. **候选的并集覆盖 $f$ 的支撑集**：

$$\mathrm{supp}(X)=\Big(\bigcup_{i=1}^{M}\mathrm{supp}(X_i)\Big)\cap\mathrm{supp}(\hat p)\qquad\text{（Course Notes 脚注 2, p.10）}$$

3. **$W_{X_i}$ 在该有值的地方有值**（$\mathbb{E}[W_{X_i}\mid X_i]=1/p_i(X_i)$，Eq 3.3）。

于是（Eq 3.5，脚注 3）：

$$\mathbb{E}[f(X)W_X]=\int_{\mathrm{supp}(X)}f(x)\,\mathrm{d}x$$

注意右边是 $\mathrm{supp}(X)$ 而不是 $\Omega$——**这是 all 后面「能量丢失」类 bug 的数学源头**：支撑集少一块，积分就少一块，而且是无偏地少。

**空样本（null sample）纪律**（Course Notes p.10–11，逐字）：

> "If all $w_i$ are zero and no sample can be chosen, return a *null sample*, $\varnothing$, with $W_\varnothing=0$. As usual, **do not replace the null sample by immediately drawing another, as that causes bias—it is what it is.** If passing a random variable with null sample realization to RIS, include it in other samples' MIS weights as usual: a null sample realization does not invalidate the distribution."

三条实现要求：返回 $\varnothing$ 且 $W_\varnothing=0$；**绝不重抽到非空**（那是对样本空间做条件化）；$\varnothing$ 传给下一级时照常参与别的样本的 MIS 权重，只是 $f(\varnothing)=\hat p(\varnothing)=0$。此外 **Tip 3.14（p.14）**：$m_i(\varnothing)=0$ 恒成立，这条是为了避免 $0/0$ 出 NaN（P6 号 pitfall）。

### 3.4 为什么 $M$ 越大越好

「$M$ 越大，输出分布越接近 $\bar p$」，论证链如下（每条都有出处）：

1. 输出 $X$ 的 PDF 是「按 $w_i$ 加权的候选混合」（p.9 引言 + p.11 Example 3.1.1）；
2. $\mathbb{E}[\sum_i w_i]=\int\hat p$（Tip 3.3）；
3. **当 $\mathrm{Var}[\sum_i w_i]\to0$ 时，输出 PDF 趋于 $\bar p=\hat p/\int\hat p$**（p.9，引自 GRIS [4]）；
4. 此时 $W_X$ 也趋于 $1/\bar p(X)$（p.9），估计量**零方差**；
5. 取 $\hat p=f$ 时 RIS 在极限下变成零方差估计器（p.9）。

但**上限很硬**（p.9）："The returned sample $X$ can be *at best* as good for integration as the candidates $X_1,\dots,X_M$ combined." 也就是说 RIS 不能凭空创造信息，只能把已有候选的统计**聚焦**。

这也给出了后面所有优化的正确期待：**加候选是在提高「归一化因子的准确度」；换 $\hat p$ 才是在降低「模型错配」**。两者不能互相替代（GRIS §5.2 的 key takeaway，A 笔记 p.8 引原文）。

### 3.5 两类 MIS 权重：$c_i$ 与 $m_i$

这是全文最容易混的一对概念，必须在动手前分清。

| | 贡献 MIS 权重 $c_i$ | 重采样 MIS 权重 $m_i$ |
|---|---|---|
| 出现在 | 贡献函数 $g_i$ 里（最终像素值的那一侧） | 重采样权重 $w_i$ 里（选择概率那一侧） |
| 数学约束 | $\sum_{i:\,y\in T_i(\mathrm{supp}X_i)}c_i(y)=1$（GRIS Eq. 17） | $\sum_{i:\,y\in T_i(\mathrm{supp}X_i)}m_i(y)=1$（GRIS Eq. 20） |
| 决定什么 | **这块像素值算谁的账**（无偏性） | **选中概率**（分布收敛性） |
| 谁提出 | 前作（Bitterli 2020 等）的「那个 MIS」 | **GRIS 新引入** |
| 实现代价 | 只需在**被选中的样本**上求值 → $O(M)$ | 需要在每个候选上求值 → 与复杂度直接挂钩 |

一句话：**$w_i$ 是「选择用的分数」，$m_i$ 是「选择分数的分账系数」，$W_i/W_Y$ 是「把选中结果换算成积分的换算率」**（GRIS §5 的权重体系，见本文 §8.5 的完整表）。

两者的分工在 Course Notes §7.1.2 被一句话钉死（p.39）：

> "**convergence of sample distribution to the target PDF can only be achieved with proper resampling MIS weights $m_i$** … debiasing with only contribution MIS weights … can **add excessive noise**."

即：**$m_i$ 管分布收敛，$c_i$ 管无偏**。只补 $c_i$ 能去掉偏差，但噪声不会随时间变好（P1/vs S7 "debiasing" 方案）。

**Tip 3.4（p.12，规则）**："Use $1/M$ weights if and only if all inputs are identically distributed." 补充理由：即使各输入各自都覆盖 $\hat p$、$1/M$ 技术上无偏，它仍可能产生极端的离群值；而 "**If even one input has zero PDF anywhere where $\hat p\neq0$, the $1/M$ weights result in a biased $W_X$**"。

**Tip 3.5（p.12，P3 号 pitfall）**：

> "A MIS weight is a function of **one $x$**. A weight that mixes PDFs or other functions **at different input realizations $x_j$** is most likely wrong."

正文对应句：MIS 权重关心其它输入的**分布**，但**不关心它们的实现值**（"it does not care about their realized values"）。

### 3.6 输入 PDF 未知时：canonical 样本与广义 balance heuristic

当输入本身就是 RIS 的产物（没有 PDF，只有 $W_{X_i}$），做法是给每个输入关联一个**目标函数** $\hat p_i$ 作为未知 PDF 的代理，得到**广义 balance heuristic**（Course Notes Eq 3.11，p.14）：

$$m_i(x)=\frac{\hat p_i(x)}{\sum_{j=1}^{M}\hat p_j(x)}$$

**Tip 3.11（p.14）**：RIS 产出的样本与它的目标函数同支撑集，$\mathrm{supp}(p_i)=\mathrm{supp}(X_i)=\mathrm{supp}(\hat p_i)$，且输入越多越接近目标 PDF。

**Canonical 样本**（简单版，Def 3.2.1，p.12）：

> "*An input $X_i$ to RIS is called **canonical** if it covers $\hat p$ (i.e., $\mathrm{supp}\,\hat p\subset\mathrm{supp}\,X_i$).*"

$\hat p_i$-MIS 版（Def 3.4.1，p.14）：canonical = 「用 $\hat p_i=\hat p$ 且覆盖 $\hat p$」。作用是 Eq 3.8：

$$\mathbb{E}[f(X)W_X]=\int_{\mathrm{supp}(\hat p)}f(x)\,\mathrm{d}x$$

原文的支撑集原则（p.12）："With correctly-computed MIS weights, the supports of individual distributions no longer must all cover the support of $\hat p$. **Instead their union must cover $\hat p$.**" ——但实践上这很难保证，"unless we have at least one candidate $X_i$ designed to directly target $\hat p$".

**Tip 3.13（p.14，外来样本的准入条件）**：非 RIS 产出的样本 $X_i$ 想参与 $\hat p_i$-MIS，必须（a）被赋予目标函数 $\hat p_i$；（b）覆盖 $\mathrm{supp}(\hat p_i)$；（c）**在 $\hat p_i=0$ 时替换为 $\varnothing$**。

### 3.7 完整例子：在 BSDF 采样与 NEE 之间做 RIS

设定 $M_1$ 个 BSDF 采样候选（PDF $p_1$）、$M_2$ 个光源采样候选（PDF $p_2$）。**第一步必须换算到同一测度**（Tip 3.7, p.13）："Area PDFs can be converted to solid angle by multiplying by the geometry term, and solid angle PDFs to area PDFs by dividing by it."

balance heuristic（Eq 3.9）：

$$m_i(x)=\frac{p_1(x)}{M_1p_1(x)+M_2p_2(x)}$$

重采样权重与输出权重：

$$w_i=\Big(\frac{p_1(X_i)}{M_1p_1(x)+M_2p_2(x)}\Big)\hat p(X_i)\frac{1}{p_1(X_i)},\qquad W_X=\frac{1}{\hat p(X)}\sum_{j=1}^{M_1+M_2}w_j$$

```text
// RIS between BSDF sampling and NEE（按 Course Notes §3.3, p.13 与 Alg. 1, p.10 拼装）
// 依赖：G-buffer 的着色点与法线；光源采样器（面积测度）与 BSDF 采样器（立体角）
1  function resampleBetweenBSDFandNEE(x1, n1):
2      w_sum ← 0 ; best ← ∅ ; M ← 0
3      for i ← 1 to M1:                       // BSDF 候选
4          wi_dir ← sampleBSDF(x1, n1)        // 立体角抽样
5          X      ← trace(x1, wi_dir)         // 得到命中点或环境
6          pHat   ← f(X)                      // 完整被积函数（含可见性，Tip 3.8）
7          p1     ← pdfBSDF(wi_dir)           // 立体角测度
8          p2     ← pdfLightToSolidAngle(X)   // 光源 PDF 换算到立体角（Tip 3.7）
9          m      ← p1 / (M1*p1 + M2*p2)      // Eq 3.9
10         w      ← m * pHat / p1
11         reservoirUpdate(best, w_sum, X, w) // Alg. 2 第 5–8 行
12     for i ← 1 to M2:                       // NEE 候选
13         X      ← sampleLightPoint()        // 面积测度
14         pHat   ← f(X)
15         p1     ← pdfBSDFToArea(X)
16         p2     ← pdfLightArea(X)
17         m      ← p2 / (M1*p1 + M2*p2)
18         w      ← m * pHat / p2
19         reservoirUpdate(best, w_sum, X, w)
20     W ← w_sum / pHat(best)                 // Alg. 2 第 15 行
21     return best, W
```

三条 Tip 必须照做（p.13）：

- **Tip 3.8**："Start simple during implementation. Use the full integrand $f$ as $\hat p$ and **explicitly test and include visibility terms**. Only optimize for performance once everything works!"
- **Tip 3.9**（反讽，但是真话）："Do you love difficult, very frustrating debugging? Implement all performance optimizations simultaneously, rather than starting with a baseline implementation."
- **Tip 3.10**（可用来做白盒自检）：当 $\hat p=f$ 时

$$f(X)W_X=\sum_{i=1}^{M}m_i(X_i)f(X_i)W_{X_i}\qquad\text{（Eq 3.10）}$$

> "which **does not depend on the chosen candidate**, and equals the Monte Carlo estimate with the same candidates."

**这是最强的一条单元测试**：固定随机种子，把「RIS 输出 $\times W$」与「同一批候选的直接 MC 估计」对比，必须逐位（或到浮点精度）相等。如果不等，问题一定在 $m_i$ 的归一性或 $W$ 的重算上，而不是在采样上。

最后原文也提醒（p.13）：在 BSDF/NEE 例子中用 $1/(M_1+M_2)$ **并不会引入偏差**（两种 PDF 都覆盖全部直接光贡献），但 "**the noise level would be as if evaluating direct illumination with only BSDF sampling—terrible**"。所以「无偏」不是唯一标准，方差同样重要。

---

## 4 蓄水池（Reservoir）的工程化

### 4.1 加权蓄水池采样（WRS）为什么只要 $O(1)$ 内存

问题（Course Notes p.15）：Algorithm 1 的 RIS 需要**先把 $M$ 个候选全部生成并存储**，然后第二遍选。在 GPU 上这很讨厌。

WRS 的定义（p.15）：「在数据流的**单趟**遍历中，不存储数据地抽取一个（或多个）元素」。机制：顺序处理输入流，维护一个「当前选中样本」；在流的任意时刻以某个概率用新样本替换池中样本，使得池中样本服从「到目前为止所有元素」上的目标分布；流结束时返回池。

原文还留了一句给未来：WRS 可以维护**多个**样本，"We refer to Chao [30] and Bitterli et al. [1] for details"（p.15）——本手册不展开。

### 4.2 字段表

Algorithm 2（Course Notes p.16，已逐行核对）：

```text
Algorithm 2: Reservoir Resampling
1  class Reservoir
2      Y, W_Y ← ∅, 0        // The output sample
3      w_sum ← 0            // The sum of weights
4      function update(X_i, w_i)
5          w_sum ← w_sum + w_i
6          if rand() < (w_i / w_sum) then
7              Y ← X_i
8  function Resample(M)
9      Reservoir r
10     for i ← 1 to M do
11         generate X_i
12         w_i ← m_i(X_i) p̂(X_i) W_{X_i}
13         r.update(X_i, w_i)
14     if r.Y ≠ ∅ then
15         r.W_Y ← (1/p̂(r.Y)) · r.w_sum
16     return r
```

| 字段 | 语义 | 更新时机 | 数值范围 |
|---|---|---|---|
| `Y` | 当前选中的样本 | `update` 里以 $w_i/w_{sum}$ 概率替换 | 任何合法样本或 $\varnothing$ |
| `w_sum` | $\sum_i w_i$：已见候选的重采样权重和，**也是 $\hat p$ 归一化因子的估计** | 每个候选无条件累加（**先加后判**） | $[0,\infty)$，可能很大 |
| `c` | 置信度（confidence weight，历史名 $M$） | 每个候选无条件累加 $c_i$；出口 `min(c, c_cap)` | $[0,c_{cap}]$ |
| `W_Y` | 无偏贡献权重 | **出口**统一重算 $W_Y=w_{sum}/\hat p(Y)$ | $[0,\infty)$，$\hat p(Y)\to0$ 时可能爆炸 |

**两个极易读错的地方**：

- 第 6 行的 $w_i/w_{sum}$ 用的是**更新后**的 $w_{sum}$（第 5 行先加）。写成「更新前的和」概率会偏大，于是新样本被过度保留——这是「不收敛/抖动」类 bug 的常见来源。
- 第 15 行只在 $Y\neq\varnothing$ 时算，避免除零。

**$M$ 的三重身份**（Course Notes §4.4 的整理，p.19 脚注 7）：① `Resample(M)` 的参数 = 本轮候选数；② 置信度的历史别名（原文："For historical reasons related to WRS, the confidence weight in the reservoirs is often stored with variable name $M$, and confidence capping is called $M$-capping. We adopt the convention of denoting confidence by $c$ and its cap by $c_{cap}$."）；③ 语义上「这个池代表了多少个候选」。**本手册统一用 $c$ 表示置信度，$M_c$/$c_{cap}$ 表示其上限**；读到老代码里的 `M` 要先判断是哪一个。

### 4.3 merge 两个蓄水池的准确规则

课程笔记没有单独给 merge 伪代码，而是把「从邻居取样本」当作 `Resample` 循环里的一次 `generate X_i`（Alg. 2 第 11 行是抽象的）。下面是课程笔记未明写、但从已给公式直接推得的等价形式（【推导】，与 doc12 Alg. 4/6、doc13 Alg. 1 一致）：

设邻居蓄水池 $r_j$ 已产出 $(Y_j,W_{Y_j},w_{sum,j},c_j)$，且 $W_{Y_j}=w_{sum,j}/\hat p(Y_j)$。把它当作一个候选喂进当前池：

$$w_j=m_j(Y_j)\,\hat p(Y_j)\,W_{Y_j}\,\lvert T_j'(X_j)\rvert \;=\; m_j(Y_j)\cdot w_{sum,j}\cdot\lvert T_j'(X_j)\rvert$$

**同域复用（$T_j=\mathrm{id}$）时 $\hat p(Y_j)$ 精确抵消**，只剩

$$w_j=m_j(Y_j)\cdot w_{sum,j}$$

这个「$\hat p$ 抵消」是整份资料里最省事的一条实现简化：**蓄水池只需要存 $w_{sum}$ 和 $c$，同域合并时不用重算候选的 $\hat p$**。只有在跨域（要 $\lvert T'\rvert$）或要 MIS 分母里的 $\hat p_j(\cdot)$ 时才需要重算——这正是 Algorithm 6 把 $J$ 单列一个字段的原因（§9.2）。

```text
// 把一个邻居/历史蓄水池并进当前蓄水池 r
1  function mergeInto(r, rj, m_j, jacobian):
2      w_j ← m_j * rj.w_sum * jacobian        // 同域时 jacobian = 1
3      r.w_sum ← r.w_sum + w_j
4      r.c     ← r.c + rj.c                    // 置信度永远相加
5      if rand() < w_j / r.w_sum then          // 用更新后的 w_sum
6          r.Y ← rj.Y
7      // r.W_Y 留到出口统一重算：r.W_Y = r.w_sum / pHat(r.Y)
```

三条纪律：

1. **$c$ 无条件相加**（它记录「这个池一共聚合了多少候选」），而 $Y$ 只在被选中时替换。
2. **$w_{sum}$ 相加，不是取 max**；$M$ 的合并同样是**加法**（ReSTIR GI Alg. 1：`M ← M_0 + r.M`）。
3. `c_cap` 作用在**每一次 `Resample` 的出口**，不在 `update` 里（Course Notes Alg. 3 第 18 行）。

### 4.4 历史长度 / 置信度 $c$：为什么必须钳制

问题（Course Notes p.19）："the temporal reuse assigns **equal weights** to the previous frame's sample and the new sample. This is not ideal, since it **loses roughly 50% of the accumulated history each frame**."

解法：给样本一个置信度 $c_j$，进 MIS（Eq 4.7，已看图核对）：

$$m_i(x)=\frac{c_i\,\hat p_i(x)}{\sum_{j=1}^{M}c_j\,\hat p_j(x)}$$

> **求值点警告（2026-12-10 补）**：式中的 $x$ 是**被加权的那一个候选自己的样本**。时间复用里 canonical 的
> $m_c$ 必须写成 $m_c(Y_c)=\dfrac{\hat p_{cur}(Y_c)}{\hat p_{cur}(Y_c)+c\,\hat p_{prev}(Y_c)}$，其中
> $\hat p_{prev}(Y_c)$ 要把**当前帧的样本逆移位回上一帧**再求值（Course S7 p.19 原文："Requires shifting the
> current frame's sample to the previous frame"，本文 §10.3）。用 $m_c=1-m_{prev}(Y_{prev})$ 只在
> $\hat p_{prev}(Y_c)/\hat p_{cur}(Y_c)=\hat p_{prev}(Y_{prev})/\hat p_{cur}(Y_{prev})$ 时才精确——自像素静态
> 夹具恰好成立，跨像素/重连时会系统性偏。本仓库 GI2 的空间复用踩过同构的坑（$1-\sum_j m_j(Y_j)$，k=1/2/3
> 偏差 +23.7/+42.5/+53.9%），修复与证据见 `src/renderer/ReSTIRGI2/README.md` §3。

语义（p.19，逐字）：

> "The more we trust a random variable, the higher its confidence $c_i$ should be. If one of the inputs corresponds to **7** independent samples of a kind, while another corresponds to **2** similar samples, the confidences should be **7** and **2**, making MIS favor the more trustworthy sample."

这个概念叫 **effective sample count**（有效样本数）。但 RIS 里混的是不同分布，「有效样本数很难跟踪」，所以原文选择**近似**：`c = Σ c_j`，并明确说这是 "an **upper bound** of the effective sample count"（p.19）。

**为什么必须钳制**（p.19，P9 号 pitfall 的出处）：

> "Over multiple frames, these confidences would grow **exponentially**, each spatial reuse multiplying the confidences. However, only a limited number of new samples are truly added to the pool each frame. Summing confidences is a **drastic overestimate** and means giving new samples **exponentially decreasing relative weights**, leading to **convergence to a wrong result** if not tackled. In practice, the sample confidence is **capped** to a constant that defines the balance between noise and correlation in the final image. **Capping the confidence weights is vital to combat the correlations in ReSTIR** [4]."

具体数值（脚注 6/7, p.19）："We commonly cap the sample confidence to somewhere **between 5–30**. **Starting with a cap of 20 is usually good.**"

初始化与重置（p.20）：

| 情形 | $c$ |
|---|---|
| 一个新的独立样本 | 1 |
| 从 $M$ 个新样本里 RIS 选一个 | $M$ |
| 相机移动导致新像素入场（无时间前驱） | 重置为 0 |
| 检测到遮挡/去遮挡、motion vector 无效 | 重置或衰减 |

**"Resetting confidence is allowed only if it can be done based on examining (changes to) the G-buffer; resets depending on sample details leads to bias."**（p.20，P10 号 pitfall）——因为「按样本细节决定是否忘记历史」等于对历史做条件化。

### 4.5 数值稳定性

| 风险 | 现象 | 处理 |
|---|---|---|
| $w_{sum}$ 无界增长（$c$ 不钳制时） | 新样本相对权重指数衰减，画面「冻结」在旧解 | $c\leftarrow\min(c,c_{cap})$，$c_{cap}$ 从 20 起调（p.19） |
| $W_Y=w_{sum}/\hat p(Y)$ 中 $\hat p(Y)\to0$ | 荧光点（firefly） | 让 $\hat p\approx f$ 且含可见性（Tip 4.3）；必要时对 $W$ 做 clamp，但**要承认这是引入偏差**【推断】 |
| 所有 $w_i=0$ | `0/0` → NaN，且 NaN 会沿时间复用扩散到全屏 | Alg. 1 第 4 行 `if w_s > 0`；Alg. 2/3 在 $w_{sum}=0$ 时直接返回；出口 `if (r.Y != ∅)`（P24） |
| 空样本的 MIS 权重没置 0 | $0/0$ | `m_i(∅)=0`（Tip 3.14，Alg. 5/7 末尾的 Note） |
| 半精度/定点打包 | 精度损失 | 见 §4.6 |

**关于「clamp $W$」的诚实说法**：资料里没有任何一份给出「$W$ 的数值上限」或「clamp 到多少」。Course Notes §7.1.4 讨论的是**MIS 权重**的近似（可分析偏差），不是 $W$ 的硬 clamp。所以「clamp $W$」属于实现者的工程决定，需要标【推断】并单独量测偏差。

### 4.6 工程打包

资料里能给的确切数字只有两个：

- **ReSTIR PT：88 bytes/path**（GRIS §8.2 正文 p.15 + §S.4 Algorithm 1，未压缩）。原文："Our reservoirs … consume **88 bytes per path** while supporting our hybrid shift." 并注明 "our reservoir data structure is **unoptimized and highly compressible**—real-time use would allow lossy compression for increased performance, but our prototype implementation does not do it."
- **ReSTIR GI：48 bytes/reservoir**，1080p 下 reservoir 相关显存 **475 MB**，每帧 **570 MB 读 + 285 MB 写**（ReSTIR GI 2021 §5, p.8）。

**打包的具体方案，13 份资料里没有一份给全**：Course Notes 只提了一句目标「Minimize size of intermediate buffers（如 reservoir size）」（p.43），低层优化那一讲（doc11）讲的是光源子集与拆 kernel，**不是位域压缩**。所以下面这些只能是【推断/建议】：

- 法线：octahedral 编码 2×16 bit 或 8+8+8；重心坐标：2×16 bit 定点；
- `triId`：32 bit（若场景三角形 < 65536 可用 16 bit + instance 16 bit）；
- `w_sum`：半精度常常不够（跨帧累积到 $10^3$ 量级），建议 fp32 或 fp16 + 指数；
- `c`：只需 5–8 bit（因为上限 ~20），可与其他字段打包；
- $J$ 与 $\hat p$ 相关项：**建议存 log**，因为它们的动态范围跨数量级。

代价必须说清：**任何量化都引入偏差**，而且量化误差会沿时间复用累积。doc11 没有给「量化到多少 bit 才安全」的实验，**待确认**。

---

## 5 ReSTIR 直接光照（ReSTIR 2020 + Course Notes §4）

ReSTIR PT 的骨架就是 ReSTIR DI 的骨架换了一套候选与移位，所以这一章要读到能默写。

### 5.1 整体流水线

每帧的自然顺序（Course Notes p.17，逐字）：

> "One natural order of these steps, per frame, is **initial candidate generation** followed by **temporal reuse**, followed by **spatial reuse**, followed by **integration** with the selected sample as $\langle I\rangle=f(X)W_X$."

ReSTIR 2020 的实际 GPU 一帧（Alg. 5 + §5 细节）：

```text
[0] G-buffer 光栅化（位置 / 法线 / 材质）              —— 1–2 ms，不计入（ReSTIR 2020 §6）
[1] 初始候选：每像素 M=32 个光源候选，RIS 抽样          → 该像素的蓄水池 r
[2] 可见性 pass：对 r.y 打一条 shadow ray；被遮挡则 W ← 0
[3] 时间复用：motion vector 找上一帧像素，combine(当前, 上一帧)
[4] 空间复用：抽 k 个邻居，combine 其蓄水池；重复 n 轮
[5] 着色：Image[q] = f_q(r.y) · r.W
[6] 蓄水池写回 image-sized buffer，供下一帧使用
```

对应原文伪代码（ReSTIR 2020 Alg. 5, p.148:6）：`reservoirReuse()` 依次做 initial candidates → visibility → temporal → spatial（$n$ 轮）→ shade。

| 阶段 | 输入 | 输出 | MIS |
|---|---|---|---|
| Initial candidates | 光源采样器 | 本像素蓄水池（$c=32$） | 输入同分布 → $m_i=1/M$ |
| Visibility | 蓄水池 + 阴影光线 | $W$ 被清零的蓄水池 | **只做门控，不做重采样** |
| Temporal | 当前 + 上一帧（motion vector） | 合并后蓄水池 | 需要上一帧的 $\hat p$（可能要上一帧 BVH） |
| Spatial | 当前 + $k$ 个邻居 | 合并后蓄水池 | 需要广义 balance heuristic / pairwise |
| Shade | 蓄水池 | 像素值 $f(Y)W$ | — |

> ⚠️ **多 pass 的隐含要求**：Alg. 5 的时间复用与空间复用**都在读 `reservoirs` 数组**，而 `reservoirs[q]` 正在被写。GPU 实现必须**双缓冲 / ping-pong**，否则同一 dispatch 内的读写竞态让结果不可复现。ReSTIR 2020 没显式说这一点，但 ReSTIR GI 明确说了（见 §7.8）。这是【推断】，依据是 Alg. 5 第 16–20 行同时读 `reservoirs[q']` 与写 `reservoirs[q]`。

### 5.2 目标函数 $\hat p$ 的完整定义

直接光 = 长度 3 的路径 $[\mathbf{x}_0,\mathbf{x}_1,\mathbf{x}_2]$，$\mathbf{x}_2$ 落在发光面集合 $A$ 上。$\mathbf{x}_0,\mathbf{x}_1$ 随机化后视为常量，于是积分只是 $\mathbf{x}_2$ 的函数（Course Notes Eq 4.2）：

$$L(\mathbf{x}_1\to\mathbf{x}_0)=\int_A f_s(\mathbf{x}_2\to\mathbf{x}_1\to\mathbf{x}_0)\,G(\mathbf{x}_1\leftrightarrow\mathbf{x}_2)\,V(\mathbf{x}_1\leftrightarrow\mathbf{x}_2)\,L_e(\mathbf{x}_2\to\mathbf{x}_1)\,\mathrm{d}\mathbf{x}_2$$

**推荐的目标函数**（Course Notes Eq 4.4，p.18；ReSTIR 2020 §3.1 用同一个但不含 $V$）：

$$\hat p(x)=f_s(x)\,G(x)\,V(x)\,L_e(x)$$

四项逐个说：

| 项 | 含义 | 实现注意 |
|---|---|---|
| $f_s$ | BSDF。原文用统一材质模型："a dielectric GGX microfacet layer atop a diffuse Lambertian substrate"（ReSTIR 2020 §5, p.148:9） | 若 BRDF 太贵，原文允许用近似（"approximations to the BRDF may be used"） |
| $G$ | 几何项 = 距离平方反比 + 两个余弦 | **原文没给显式公式**，只说 "containing inverse squared distance and cosine terms"；标准形式 $G=\frac{\lvert\cos\theta_x\rvert\lvert\cos\theta_y\rvert}{\lVert x-y\rVert^2}$ 是【推断·通用定义】，不是论文原文 |
| $V\in\{0,1\}$ | 相互可见性 | 唯一需要一条光线的项 |
| $L_e$ | 光源出射辐亮度 | 与 $p(x)\propto L_e(x)$ 共用同一套功率采样 |

**为什么把 $V$ 从 $\hat p$ 里拆出去**（ReSTIR 2020 §2/§3.2，p.148:3–6），四条理由：

1. 直接按 $f$ 采样不可行，"in part due to the visibility factor $V(x)$"；
2. $V$ 的代价等于一条光线，而 $\hat p$ 要被评估「候选数次 + 每次复用再来一遍」，每次打 shadow ray 会直接爆炸；
3. **无偏性不要求 $\hat p=f$**：只需要 $\hat p>0$ 在 $f\neq0$ 处成立。$V\in\{0,1\}$ 所以去掉 $V$ 后 $\hat p$ 在遮挡处**仍为正**，正性要求满足，只是浪费候选 → **无偏性保住，代价是方差**；
4. $V$ 只在最后一刻算一次（$N$ 条 shadow ray）。

**代价的量化**（ReSTIR 2020 §3.2, p.148:6）：

> "In practice, p̂ is usually set to the unshadowed path contribution, meaning that as M grows large, noise due to visibility starts to dominate."

这是 ReSTIR 2020 明确承认的噪声下限，也是「可见性复用」存在的动机——而可见性复用是有偏的（见 §10.7）。

**关于 $V$ 的两种立场**（Course Notes p.18，P11 号 pitfall 出处）：

> "Talbot et al. [6] **drops the visibility term** from the target function $\hat p$ for performance reasons … This **worsens the theoretical limit distribution and requires guaranteeing additional conditions to remain correct**, but may lead to better efficiency in practice."
> 
> **Tip 4.3**："We *strongly* recommend first **including visibility in your target function**. Correcting an optimized method is exponentially harder than retaining correctness while optimizing."

GRIS 附录 B 把这件事讲得更狠（doc01 Appendix B，p.23）：

> "neglecting visibility makes maintaining convergence guarantees tricky, as it creates paths with positive $\hat p_i$ that never get sampled as $X_i$ due to occlusion. This implies $\mathrm{supp}\,\hat p_i\not\subset\mathrm{supp}\,X_i$, making $X_i$ non-canonical."

注意这里的层次：**去掉 $V$ 会让「中间分布」不收敛（$X_i$ 不再是 canonical），但最终估计量仍可无偏**（只要 $c_i$ 正确覆盖了 $f_i$ 的定义域）。这是「无偏 ≠ 收敛」的另一个实例。

### 5.3 时间复用：合并即拼接输入流

**核心机制**（ReSTIR 2020 §3.2, p.148:5，逐字）：

> "To combine two reservoirs, we treat each reservoir's y as a fresh sample with weight w_sum, and feed it as input to a new reservoir. The result is **mathematically equivalent to having performed reservoir sampling on the two reservoirs' combined input streams**."

这是「常数时间合并」的理论基础，也是 GPU 上只存 4 个字段的原因。

**为什么喂进去的权重是 $\hat p_q(r.y)\cdot r.W\cdot r.M$**——原文最精妙的一步推导：邻居像素 $q'$ 的蓄水池是按 $\hat p_{q'}$ 重采样的，直接拿来会「在 $q'$ 过采样的区域在 $q$ 处欠采样」，所以要乘重加权因子

$$\underbrace{\frac{\hat p_q(r.y)}{\hat p_{q'}(r.y)}}_{\text{域变换重加权}}\cdot\,r.w_{sum}$$

而 $r.w_{sum}=r.W\cdot r.M\cdot\hat p_{q'}(r.y)$（由 $W$ 的定义反解），代入得

$$\frac{\hat p_q(r.y)}{\hat p_{q'}(r.y)}\cdot r.w_{sum}=\hat p_q(r.y)\cdot r.W\cdot r.M$$

> **这一步是 ReSTIR 能从「单像素」变成「跨像素」的全部秘密**：我们不需要知道 $\hat p_{q'}$（那个昂贵的、含可见性的真 PDF），只需要邻居已经存好的 $W$ 和 $M$。

**时间复用的两个实现事实**：

- **一帧实际合并了之前所有帧的候选**："a frame combines candidates not just with those of the previous frame, but all previous frames in the sequence, which dramatically improves image quality."（ReSTIR 2020 §3.2, p.148:6）
- **必须钳制**："we simply clamp the previous frame's M to at most **20×** of the current frame's reservoir's M, which both stops unbounded growth of M and bounds the influence of temporal information."（§5, p.148:10）即 `M_prev = min(M_prev, 20 * M_curr)`。这 20× 是实现必须抄的参数。

时间复用的**正确性代价**（P17 号 pitfall，Course Notes p.19）：

> "Correctness again requires proper MIS weights, with the potential challenge that **the advanced MIS weights require evaluating last frame's $\hat p$, which may require the ability to perform visibility queries in the previous frame's scene (and hence storing the previous frame's ray acceleration structure)**."

三条出路：存上一帧 AS（贵）；用当前帧 AS 近似（偏，可分析）；把跨帧做成显式 shift mapping（脚注 8：把顶点「粘」到运动物体上，匹配两帧的三角形索引与 UV）。

### 5.4 空间复用

- 每轮抽 $k$ 个邻居，把「自己的蓄水池 + $k$ 个邻居的蓄水池」合并；**可以重复多轮**，用上一轮的输出当输入。
- 复杂度（ReSTIR 2020 §3.2, p.148:6）："Per pixel costs are O(k + M), but each pixel effectively sees k · M candidates. … Performing n iterations requires O(nk + M) computation, but effectively yields $k^n M$ candidates per pixel."
- 收益有上限："The benefit is not indefinite; eventually, iterative reuse incorporates all candidates from nearby pixels and image quality stops improving."（p.148:6）

**邻居怎么选**（这是工程细节最多的一处）：

| 决策 | 资料给的答案 | 出处 |
|---|---|---|
| 采样方式 | **随机**，不要确定性选邻居 | ReSTIR 2020 §5："deterministically selected neighbors (e.g. in a small box around the current pixel) lead to distracting artifacts, and we instead sample k = 5 … random points in a 30-pixel radius." |
| 半径 | 30 px | 同上 |
| 低差异序列 | 是（"sampled from a low-discrepancy sequence"） | 同上 |
| 拒绝阈值（法线） | **25°** | ReSTIR 2020 §5, p.148:9 |
| 拒绝阈值（深度） | 当前像素深度的 **10%** | 同上 |
| 允许看什么 | **只能看 G-buffer**（法线/深度/材质/ID），**绝不能看邻居蓄水池里的样本或权重** | Course Notes Tip 4.1, p.16 |

**Tip 4.1（p.16，P8 号 pitfall 出处，逐字）**：

> "**Do not choose which spatial neighbors to reuse based on the random samples stored at these neighbors, as this causes bias!**"

理由在 Course Notes §7.1（p.37）说得最清楚：

> "Heuristics for skipping reuse are unbiased **if they do not look at individual samples or weights**. Reasoning about their domains is fine, but making decisions on specific samples generally **conditions them, moving reuse into conditional probability spaces**."

**空间复用的 MIS**（Course Notes Eq 4.5 / 4.6, p.18）：

$$m_i(x)=\frac{\hat p_i(x)}{\sum_{j=1}^{M}\hat p_j(x)}\;\overset{\hat p=f}{=}\;\frac{f(x\to\mathbf{x}_{i,1}\to\mathbf{x}_{i,0})}{\sum_{j=1}^{M}f(x\to\mathbf{x}_{j,1}\to\mathbf{x}_{j,0})}$$

语义：**同一个 $\mathbf{x}_2$，在当前像素的相机/主命中点下评估一次，在所有复用来源 $j$ 的相机/主命中点下各评估一次**。分母里每个 $j$ 都需要把 $x$ 接到 $\mathbf{x}_{j,1}$ 上——这正是「需要额外追阴影光线」的地方（Course Notes §7.1.4）。

**用 $1/M$ 的后果**（p.18，P1 号 pitfall）：

> "Using $1/M$ weights generally leads to **non-convergence to $\hat p$ distribution, and, bias**."
> 脚注 5："The bias from $1/M$ weights **can be removed** with contribution MIS weights (see Section 7.1.2)."

### 5.5 有偏版本：省掉了什么、偏差从哪来、能量损失多大

ReSTIR 2020 的偏差定理（Eq. 19，p.148:7）是全篇的「定理」：

$$\mathbb{E}_{x_z=y}\big[W(\mathbf{x},z)\big]=\frac{1}{p(y)}\cdot\frac{\lvert Z(y)\rvert}{M},\qquad Z(y)=\{i\mid p_i(y)>0\}$$

原文解读：

> "If all candidate PDFs are non-zero wherever the target function is non-zero, then $\lvert Z(y)\rvert=M$, and the RIS weight becomes an unbiased estimator of the inverse RIS PDF. If, however, some of the PDFs are zero for part of the integrand, then $\lvert Z(y)\rvert/M<1$, and the inverse PDF is consistently **underestimated**. This means the expected value is **biased to be darker** than the true integral."

**偏差 = 少算的候选比例 $\lvert Z(y)\rvert/M$，方向恒为变暗**（因为 $\lvert Z\rvert\le M$）。物理来源两条（§4.4, p.148:9）：

1. **半球朝向不同**：邻居法线不同，某个 $y$ 在邻居处被丢弃（$\hat p_{q'}=0$），但在当前像素有贡献 → 少算 $M$ → 变暗；
2. **遮挡不同**：可见性复用把被遮挡候选丢弃（等价于 PDF 置 0），但该候选在邻居处可能可见。

> "The biased algorithm introduces darkening whenever neighbors (temporally or spatially) have different occlusion or surface orientation."（p.148:9）

**能量损失的量级**：论文没有给单一百分比，只给定性 + 图：

> "In all scenes, our biased method has considerably less variance, at the cost of some energy loss and image darkening. The energy loss is most pronounced in regions with difficult lighting, e.g. shadow boundaries, sharp highlights and complex geometry such as trees."（§6, p.148:10）

**加速比**（Abstract）：无偏 **6×–60×**、有偏 **35×–65×**（等误差）。交叉点在 **~1 s**：

> "In all scenes, our biased spatiotemporal reuse has the lowest error at interactive render times, usually by a significant margin. However, as render time increases, the error due to bias dominates, so our unbiased spatiotemporal reuse eventually exhibits lower error (usually at around 1 s)."（§6, p.148:10）

**选型结论**：交互帧率（<100 ms）用有偏，>1 s 用无偏。ReSTIR PT 的目标是「实时且无偏」，所以**必须**用 GRIS 的正确 MIS（§8.5），不能用 ReSTIR DI 的有偏近似。

### 5.6 完整伪代码（三阶段逐行）

课程笔记**没有**给「DI 主循环」的完整伪代码（它把 DI 拆散在 §4.2–4.4 的文字里，伪代码只到 Alg. 2/3 这一层）。下面是按 p.16–20 文字 + Alg. 2/3 拼出的骨架，每行标依据；**不是原文伪代码**。

```text
Per frame，对每个像素 p：
 1  r ← new Reservoir
 2  // ---- 阶段 A：初始候选（p.18 "Initial candidates"）----
 3  for i ← 1 to M_init:                      // ReSTIR 2020: M_init = 32
 4      x2 ← sampleLightPoint()               // 面积测度：先按功率选三角形，再均匀取点
 5      w  ← (1/M_init) · p̂_p(x2) · (1/p_light(x2))
 6      r.update(x2, w, c=1)                  // Alg. 3 第 5–9 行
 7  r.W ← r.w_sum / p̂_p(r.Y)                  // Alg. 2 第 15 行
 8  r.c ← min(r.c, c_cap)                     // Alg. 3 第 18 行
 9  // ---- 阶段 B：可见性门控（p.148:6）----
10  if shadowed(r.Y) then r.W ← 0             // 只清 W，不清 c（原文如此）
11  // ---- 阶段 C：时间复用（p.19）----
12  q ← motionVector(p)
13  if prevReservoir[q] valid:
14      w_prev ← m_prev(prev.Y) · prev.w_sum  // 同域；§4.3 的推导
15      r.update(prev.Y, w_prev, prev.c)
16      r.c ← min(r.c, c_cap)
17  // ---- 阶段 D：空间复用，可重复 n 轮（p.16/18）----
18  for k ← 1 to n:
19      for each j in pickNeighbors(p, k=3..5, radius=30px):   // 只看 G-buffer
20          w_j ← m_j(nb.Y) · nb.w_sum
21          r.update(nb.Y, w_j, nb.c)
22      r.c ← min(r.c, c_cap)
23  // ---- 阶段 E：积分（p.17）----
24  out[p] ← f(r.Y) · r.W
25  storeReservoir(p, r)                     // 双缓冲，供下一帧
```

**随机数用途**（据 Alg. 1/2 与 §4.4）：

| 位置 | 用途 | 出处 |
|---|---|---|
| Alg. 2 第 6 行 | 按 $w_i/w_{sum}$ 决定是否替换（每候选 1 个） | p.16 |
| 邻居选择 | 选邻居像素索引 | p.16 |
| 初始候选 | 光源/发光面采样 | p.18 |
| 时间复用 | 无额外随机数（确定性 motion vector 匹配） | p.19 |
| sample tiling | 每帧选光源子集、每 tile 选子集 | p.44 |

### 5.7 实现细节清单

**参数总表**（可直接当默认值）：

| 参数 | 有偏版 | 无偏版 | 出处 |
|---|---|---|---|
| 初始候选数 $M$ | 32 | 32 | ReSTIR 2020 §5, p.148:9 |
| 环境贴图候选占比 | 25% | 25% | 同上 |
| 空间邻居数 $k$ | 5 | 3 | 同上 |
| 邻居半径 | 30 px | 30 px | 同上 |
| 空间复用轮数 $n$ | 2 | 1 | §5, p.148:10 |
| 每像素评估样本数 $N$ | 4（存 4 个蓄水池） | 1 | 同上 |
| 时序 $M$ 钳制 | $M_{prev}\le20M_{curr}$ | 同 | §5, p.148:10 |
| 法线阈值 | 25° | — | §5, p.148:9 |
| 深度阈值 | 10% | — | 同上 |
| 光线/像素上限 | 8 | 8 | Abstract |

> "**different parameters for biased and unbiased such that they have approximately equal cost**"（§5, p.148:9）——这就是为什么 $k$ 和 $n$ 不同：无偏版每次复用要额外打 $k$ 条 shadow ray，于是把 $k$ 从 5 降到 3、$n$ 从 2 降到 1。

**光源采样的数据结构**：**alias table**，不是 BVH（ReSTIR 2020 §5, p.148:9）：

> "Importance sampling for both triangles and environment map locations is accelerated using an alias table [Walker 1974]."

这是与 Moreau 光 BVH 的根本区别：alias table 的更新是 amortized $O(1)$（只改两个桶），BVH 需要 rebuild/refit，所以 ReSTIR 能处理 **340 万动态发光三角形**。原文还给了两个**负面结果**：预生成 VPL 列表「higher performance at the cost of some visual artifacts」；用更好的初始候选（Moreau 的数据结构）「this proved to significantly increase runtime in our preliminary tests」。

**G-buffer 需要的通道**（原文没给清单，只说光栅化 1–2 ms；以下是【推断】）：

1. 世界位置（或深度 + 逆投影）——motion vector、距离比较；
2. **着色法线**——25° 拒绝、半球判定；
3. 材质参数（至少 diffuse albedo、specular F0/roughness）——评估 $\rho$；
4. motion vector（或位置 + 上一帧 VP 矩阵）。

**非交互渲染的时间累积**："we simply average images of independent executions of our algorithm"（§5, p.148:10）——注意不是 TAA。

---

## 6 跨域复用：shift mapping 与 Jacobian

从这一章开始，样本不再「换个权重就能用」，而要**被搬过去**。搬运的合法性只有一条：**双射 + 换元行列式**。

### 6.1 domain（积分域）为什么是 ReSTIR 的核心抽象

原文的动机（Course Notes §5, p.22）：

> "More advanced sample reuse often requires that samples are **modified** at reuse. The scene changes between frames, and different pixels see different path spaces. Simply reusing vertices without modification **does not allow reuse through mirrors or glass**. **The law of ideal reflection must be obeyed**, and paths need to be modified to allow effective reuse."

把「域」当一等公民的理由有三条，缺一不可：

1. **数学上**：每个像素的积分是 $\int_{\Omega_i}f$，$\Omega_i$ 是「对该像素有贡献的路径集合」。不同像素的 $\Omega_i$ **不同**（GLOSSY 表面上尤其不同），所以「共享样本」这个词在集合意义上本来就不成立——除非你提供一个集合间的映射。
2. **算法上**：RIS 的全部结论都建立在「候选来自同一个 $\Omega$」；一旦 $\Omega_i\neq\Omega$，选择概率、归一化因子、$W$ 的定义全都要重写（这就是 GRIS §4 干的事）。
3. **工程上**：把「域」显式化之后，**支撑集管理、MIS 求值、缓存布局**都变成可以逐域审计的东西；反之（把域当隐含的）就会写出「看起来能跑，但阴影边缘慢慢变亮」的代码。

ReSTIR 里域的具体形态：

| 变体 | 域 $\Omega_i$ 是什么 | 换域需要什么 |
|---|---|---|
| ReSTIR DI | 光源表面（面积测度），**与像素无关** | 不需要 shift，只需重加权 $\hat p_q/\hat p_{q'}$ |
| ReSTIR GI | 着色点局部方向球 → 落在样本点上 | 立体角 Jacobian（换「球心」） |
| ReSTIR PT | 长度为 $D$ 的路径空间 $\bar\Omega_D$（含 lobe 标签） | 逐顶点 shift + 局部 Jacobian 连乘 |

### 6.2 移位映射 $T_i$ 与 Jacobian 行列式

**Definition 4.2（GRIS p.6，逐字）**：

> "*A shift mapping $T_i$ from $\Omega_i$ to $\Omega$ is a **bijective** function from a subset $\mathcal{D}(T_i)\subset\Omega_i$ to its image $\mathcal{I}(T_i)\subset\Omega$.*"

原文解释为什么只要求「子集到像」的双射：

> "Since a map from $\Omega_i$ to $\Omega$ changes the variables of integration, it must be bijective. Mappings between complicated domains can be non-trivial to construct, so we settle for a bijection from a subset of $\Omega_i$ to its image in $\Omega$."

课程笔记把它拆成五条可检查的性质（Course Notes §5.1.1, p.22–23）：

1. shift mapping 是**确定性**的；
2. 一条路径最多 shift 到目标域的**一条**路径；
3. **两条路径不能 shift 到同一条**；逆 shift 必须存在；
4. 逆 shift 必须搬回原路径；
5. **不是所有路径都需要可 shift**。

并且给了一条最容易被忽略的对称性要求（p.23）：

> "Invertibility is also required for **undefined shifts**: if $x$ cannot be shifted with $T_{i\to j}$, then **no path $y$ in the target domain is allowed to shift to $x$**."

即：**失败也必须对称**。这一条是 P13 号 pitfall 的核心。

**Jacobian 的两条记账规则**（Course Notes Eq 5.2 / 5.3，p.23）：

$$p_Y(Y)=\frac{p_X(X)}{\lvert T'(X)\rvert},\qquad W_Y=W_X\,\lvert T'(X)\rvert$$

等价形式（Eq 5.4）：$W_{X_i}\lvert T_i'(X_i)\rvert=W_{Y_i}$。

原文明确 Jacobian 要出现**两处**（p.23）：

> "The Jacobian determinants … are numbers, usually given by relatively simple formulas, that **must be included here and there, for example the resampling weights $w_i$ and MIS weights $m_i$**, to retain correctness and help protect from outliers."

> ⚠️ **易错点 (b)：Jacobian 的方向与参数化（两条规则别混）。**
>
> **规则一 · 互逆移位的 Jacobian 互为倒数**：若 $T$ 与 $T^{-1}$ 是一对互逆移位，则 $\lvert {T^{-1}}'(y)\rvert=1/\lvert T'(x)\rvert$。正向 $\lvert T_i'(X_i)\rvert$ 进 $w_i$（把密度搬到目标域），反向 $\lvert {T_i^{-1}}'(y)\rvert$ 进 MIS 分母（把目标域的 $y$ 拉回源域求值）。
>
> **规则二 · 同一移位的两种参数化不是「互为倒数」，而是换元**：GRIS Eq. 53 与 Eq. 54 **不是**互逆移位，而是 random replay 移位的**立体角形式**与 **PSS 形式**：
> - Eq. 53（立体角）：$\dfrac{\partial\omega_i^y}{\partial\omega_i^x}=\dfrac{p_{\omega_i^x}(x_{i+1})}{p_{\omega_i^y}(y_{i+1})}$
> - Eq. 54（PSS）：$\dfrac{\partial\bar u_i^y}{\partial\bar u_i^x}=\dfrac{p_{\omega_i^y}(y_{i+1})}{p_{\omega_i^x}(x_{i+1})}\cdot\dfrac{\partial\omega_i^y}{\partial\omega_i^x}\equiv 1$
>
> 把 Eq. 53 代入 Eq. 54 恰好得 **1**，这正是原文那句：*"The Jacobian for random replay in the PSS parametrization is always 1, and solid-angle Jacobians can be converted into primary-sample space by dividing by the right-hand-side of Equation 53."*（GRIS §8.1, p.15）
>
> 所以 Eq. 53 与 Eq. 54 看上去像互为倒数，**实际是「立体角 ↔ PSS」的换算**；「互为倒数」只适用于**同一参数化下的互逆移位**（规则一）。把 Eq. 54 当成 Eq. 53 的倒数，就会在 PSS 下多乘/少乘一次 $p_\omega$，后果**不是噪声，而是系统性的亮暗梯度**（在重连段长度/角度变化剧烈处最明显）。
>
> 物理自检方法：取 $x_2$ 处一小块面积 $\mathrm{d}A$，它在 $x_1^q$ 处张开 $\mathrm{d}\omega_q=\lvert\cos\phi_2^q\rvert\mathrm{d}A/\lVert x_1^q-x_2^q\rVert^2$，在 $x_1^r$ 处张开 $\mathrm{d}\omega_r=\lvert\cos\phi_2^r\rvert\mathrm{d}A/\lVert x_1^r-x_2^q\rVert^2$，两者相除即得你该用的比值——**用这个办法确认你的约定，不要靠记公式**。
>
> **绝对值与符号要分开处理（2026-12-10 更正）**：GRIS Eq 52 与 CN Eq 6.15 的余弦**比值外面本来就有绝对值**（`|cosθ^y/cosθ^x|`，500 dpi 页图复核），这不影响正确性。合法性的**符号**必须另判：两侧**带符号**的 cos 都要 $>0$，否则 shift 直接失败、$w=0$。只取绝对值不判符号 → 背面连接被当合法样本 → **漏光**；只判符号而比值不取绝对值 → 行列式可能为负。口诀应为「**比值取绝对值，符号单独判**」；实现范式见 `ReSTIR_GI2_common.slang:301-313`（先判 signed cos，再在比值里取 abs）。

### 6.3 复用合法性的三个条件

GRIS 的骨架就是这三条，每条都给「数学形式 → 直觉 → 违反后果 → 实现里怎么保证」。

**(a) support 覆盖（GRIS Eq. 15）**

$$\mathrm{supp}\,Y=\mathrm{supp}\,\hat p\cap\bigcup_{i=1}^{M}T_i(\mathrm{supp}\,X_i)$$

后面假设 $\mathrm{supp}\,\hat p\subset\mathrm{supp}\,Y$，从而 $\mathrm{supp}\,Y=\mathrm{supp}\,\hat p$。

- **直觉**：移位后的样本只能覆盖「某个源样本确实能到」的区域与「$\hat p$ 非零」的交集。任何一个 $y$ 若不在任何 $T_i(\mathrm{supp}X_i)$ 里，就**永远采不到**。
- **违反后果**：$f$ 的那部分支撑被永久丢弃 → **系统性变暗（能量丢失）**，且是无偏地丢失（每次都少同一块）。
- **实现保证**：候选集合里**至少一个 canonical 样本**（域就是 $\Omega$、恒等移位、覆盖 $\mathrm{supp}\hat p$）。ReSTIR 里这就是「每像素每帧 1 spp 的新样本」，绝对不能省（P7）。

**(b) 贡献 MIS 权重构成单位分解（GRIS Eq. 17）**

$$\sum_{i:\,y\in T_i(\mathrm{supp}X_i)}c_i(y)=1\qquad\text{对所有的 }y\in\mathrm{supp}\,Y$$

且 **$c_i\ge0$ 才能链式串联多个 pass**。原文："In principle, negative values of $c_i$ work, but later we find that only $c_i\ge0$ allow chaining multiple passes of GRIS."

- **直觉**：多个源域映射到同一个 $\Omega$ 时它们的像会**重叠**（GRIS Fig. 4 的 "Partial overlaps"）；不加权就会重复计入，结果偏大。$c_i$ 是「这块区域由谁负责出钱」的分账。
- **违反后果**：重复计入 → 变亮；漏计 → 变暗。
- **实现保证**：任何一次「把别的像素/上一帧的 reservoir 汇进来」，都要给该 reservoir 一个 $c_i$；**取 $c_i=m_i$ 最省事**（此时式 22 成立，见 §8.3）。

**(c) 重采样权重 $w_i$ 的正性约束（GRIS §4.3 的假设）**

> "We assume weights $w_i$ are arbitrary non-negative random variables related to target function $\hat p$ as follows: **$w_i>0$ iff $X_i\in\mathcal{D}(T_i)$ and $\hat p(Y_i)>0$**."

- **直觉**：只有「移位成功」且「落到 $\hat p$ 支撑集里」的候选才有资格被选中。
- **违反后果**：选中一个 $w_i>0$ 但 $Y_i\notin\mathrm{supp}\hat p$ 的样本 → $W_Y$ 除以 0 或除以极小值 → 荧光点。
- **实现保证**：shift 失败一律 $w_i=0$（**不是跳过**），这样 $c_i$ 的累加与 MIS 分母仍然正确（Course Notes Alg. 4 第 6 行注）。

### 6.4 跨域 MIS：$\hat p_{\leftarrow i}$ 与广义 balance heuristic

问题（Course Notes p.24）：广义 balance heuristic 需要 $\hat p_i$ 当 PDF 代理，但 $\hat p_i$ **无法在移位后的 $Y_i\in\Omega$ 上求值**——它定义在 $\Omega_i$ 上。

推导路线：

1. 若知道源 PDF $p_i$，跨域 balance heuristic 是 $m_i(y)=p_{Y_i}(y)/\sum_jp_{Y_j}(y)$（Eq 5.7）；
2. PDF 变换：$p_{Y_i}(y)=p_{X_i}(x_i)/\lvert T'(x_i)\rvert$，其中 $y=T_i(x_i)$；
3. $x_i$ 从哪来？**把 $y$ 逆 shift 回 $\Omega_i$**：$x_i=T_i^{-1}(y)$；除掉的 $\lvert T'\rvert$ 用逆映射的 Jacobian 补上（反函数定理，Eq 5.8）：

$$p_{Y_i}(y)=p_{X_i}\!\left(T_i^{-1}(y)\right)\left\lvert {T_i^{-1}}'(y)\right\rvert$$

4. 把 $p_{X_i}$ 换成 $\hat p_i$，得 **"来自 $i$ 的 $\hat p$"（GRIS Eq. 35 / Course Notes Eq 5.9）**：

$$\hat p_{\leftarrow i}(y)=\begin{cases}\hat p_i\!\left(T_i^{-1}(y)\right)\left\lvert {T_i^{-1}}'(y)\right\rvert, & y\in T_i(\mathrm{supp}\,X_i)\\[2mm] 0, & \text{otherwise}\end{cases}$$

> **这是全篇最容易被忽略、但对实现最关键的一点**：式子里用的是 **$T_i^{-1}$**。所以「双射」不只是为了换元，而是因为 **MIS 权重必须在「别人拉过来」的方向上求值**。这解释了为什么 GRIS 允许 shift 直接返回 undefined——**丢掉不可逆的部分只是缩小了 $\mathcal{D}(T_i)$，不会引入偏差**（$w_i=0$ 时该样本不参与）。
>
> **读法（三句话，写错就查这里）**：① 先把 $y$ **逆 shift 回原像素**得 $x_i=T_i^{-1}(y)$，在**原域**求 $\hat p_i(x_i)$；② 再乘**「当前 → 原像素」这个逆映射**的 Jacobian 行列式 $|\partial T_i^{-1}(y)/\partial y|$（等价写法：正向 J 放分母，$\hat p_i(x_i)/|\partial T_i/\partial x_i|$，二选一）；③ 逆映射失败 ⇒ $\hat p_{\leftarrow}=0$。这三种写错法在本仓库都出现过，见 §9.8.1 错误 2。

**广义跨域 balance heuristic**（Eq 5.10 / 5.11）：

$$m_i(y)=\frac{\hat p_{\leftarrow i}(y)}{\sum_{j=1}^{M}\hat p_{\leftarrow j}(y)},\qquad m_i(y)=\frac{c_i\,\hat p_{\leftarrow i}(y)}{\sum_{j=1}^{M}c_j\,\hat p_{\leftarrow j}(y)}$$

归一性（Eq 5.12）：$\sum_{i:\,y\in T_i(\mathrm{supp}X_i)}m_i(y)=1$。

**实践简化**（p.25）："When the candidates come from RIS, we can simplify this test into **'if cannot shift, return 0'**, since we recursively guarantee $\hat p_i=0$ exactly when $p_{X_i}=0$, by giving a canonical sample to RIS if $\mathrm{supp}(\hat p)$ is not otherwise covered."

**Algorithm 5（Generalized Balance Heuristic，Course Notes p.26，已逐行核对）**：

```text
Algorithm 5: Generalized Balance Heuristic
Input : y ∈ Ω where m_i(y) is evaluated.
Input : Original x ∈ Ω_i that yielded y. We assume y = T_i(x).
Input : Jacobian determinant |T_i′(x)| of the shift y = T_i(x).
Output: Generalized balance heuristic weight m_i(y).

 1  function pHatFrom(j, y)                      // p̂_{←j}(y) for generic y ∈ Ω
 2      x_j, Jx_j ← T_j^{-1}(y), |T_j^{-1}′(y)|  // Shift y into Ω_j and eval Jacobian
 3      if x_j ≠ ∅ then                          // If shift succeeded
 4          return p̂_j(x_j) · Jx_j               // p̂_j(T_j^{-1}(y)) |T_j^{-1}′(y)|
 5      return 0

 6  function pHatFrom_opt(j, x, |T_j′(x)|)       // p̂_{←j}(y) optimized for y = T_j(x)
 7      return p̂_j(x) / |T_j′(x)|                // ≡ p̂_j(T_j^{-1}(y)) |T_j^{-1}′(y)|

 8  function GenBalanceHeuristic(i, y; x, |T_i′(x)|)
 9      m_num ← c_i · pHatFrom_opt(i, x, |T_i′(x)|)
10      m_den ← m_num                             // Case j = i
11      for j ← 1 to M; j ≠ i do
12          m_den ← m_den + c_j · pHatFrom(j, y)
13      return m_num / m_den
Note: Return 0 if y is a null sample; this avoids 0/0. See Tip 3.13.
```

两个工程要点：

1. **`pHatFrom_opt` 是白送的优化**：对自己（$j=i$）不需要逆 shift，因为 $y=T_i(x)$ 已知，直接 $\hat p_i(x)/\lvert T_i'(x)\rvert$ 即可。
2. **`pHatFrom` 内部必须先逆 shift 到 $x_j$ 再算 $\hat p_j(x_j)$**，不是「在 $y$ 上算 $\hat p_j$」。这是跨域 MIS 与同域 MIS 的唯一区别，也是最容易写错的地方（P18）。

代价（p.25）："The generalized balance heuristic is good for a small numbers of candidates, but becomes slow for large numbers due to the total of $O(M^2)$ $\hat p_{\leftarrow j}$ terms." → 生产实现必须换 pairwise MIS（§10.2）。

**Tip 5.2（p.25）**："Slow down to speed up! We recommend first implementing a **correct, principled and slow** version of ReSTIR. **Not because bias is always bad, but because this saves a lot of time.**"

### 6.5 常见陷阱

| 陷阱 | 现象 | 根因 | 检查方法 |
|---|---|---|---|
| **域重叠导致重复计数** | 整体偏亮，且亮的地方集中在邻居域重叠区（例如法线相近的大平面） | $\sum_i c_i(y)\neq1$；常见于「把同一个样本既当 canonical 又当 reused」 | 断点统计某个 $y$ 上所有 $c_i$ 之和，必须恒为 1 |
| **Jacobian 漏乘 / 乘错方向** | 亮暗条纹，在重连段长度变化剧烈处最明显（地板接墙根） | $w_i$ 里漏 $\lvert T'\rvert$，或 MIS 里用了正向而非逆 Jacobian | 跑 $i\to i$ 恒等 shift，$f$ 必须逐位相等、$\lvert T'\rvert$ 必须为 1（Tip 5.1） |
| **support 不覆盖** | 系统性变暗，且只在「邻居看不到、我能看到」的方向上丢能量 | 候选集合里没有 canonical 样本 | 强行只留 1 个复用候选，看是否变暗 |
| **不可逆的 shift** | 局部过亮/过暗 + 无法归因 | 只做了单向检查（$x\to y$ 成功就认为合法），或用了「折射→全反射」这种有方向的决策 | 反向 shift 必须能搬回来；失败必须**双向**失败 |
| **shift 成功但落到 $\hat p$ 支撑外** | 荧光点 | $w_i>0$ 但 $\hat p(Y_i)=0$ | 按 GRIS §4.3 的假设加断言 |

---

## 7 路径复用与 ReSTIR GI

### 7.1 路径积分与顶点参数化

采样空间是「所有长度路径的并集」$\bigcup_{D=2}^{\infty}A^{D-1}$，$A$ 是所有场景表面。完整积分（Course Notes Eq 6.1，p.27）：

$$L(\mathbf{x}_1\to\mathbf{x}_0)=\sum_{D=2}^{\infty}\int_{A^{D-1}}\Big(\prod_{j=1}^{D-1}f_s(\mathbf{x}_{j+1}\to\mathbf{x}_j\to\mathbf{x}_{j-1})\,G(\mathbf{x}_j\leftrightarrow\mathbf{x}_{j+1})\,V(\mathbf{x}_j\leftrightarrow\mathbf{x}_{j+1})\Big)L_e(\mathbf{x}_D\to\mathbf{x}_{D-1})\,\mathrm{d}\mathbf{x}_2\cdots\mathrm{d}\mathbf{x}_D$$

长度 $D-1$ 次反弹的路径样本（Eq 6.2）：$[\mathbf{x}_0,\mathbf{x}_1,\dots,\mathbf{x}_D]$。

工程上必须补一个「参数化」的视角，否则后面算不了 Jacobian：

| 参数化 | 变量 | 优点 | 缺点 |
|---|---|---|---|
| **顶点 / 面积测度** | $\mathbf{x}_i$（表面点） | 直观，几何项显式 | 镜面顶点上测度退化 |
| **立体角** | $\omega_i$（从 $\mathbf{x}_i$ 出发的方向） | Jacobian 好写（余弦 + 距离平方） | 需要逐顶点换算 |
| **主样本空间 PSS** | $\bar u$（随机数序列） | $p(\bar u)=1$；**random replay 的 Jacobian ≡ 1** | 需要能重放随机数 |

Course Notes §6.6（p.32）选择 PSS 的两条理由，值得原样记住：

> 1. "Path integrands can be expressed as **sampled path throughput** (product of '$f/p$' terms at each bounce), which can be **directly provided by a path tracer**. And **initial candidate path PDF is always 1**. This also **prevents potential floating point number overflows** by tracking $f$ and $p$ separately."
> 2. "PSS is the more convenient choice for the shift mapping. **The random replay part of the shift mapping has an identity Jacobian determinant. Only the reconnection phase computes terms for the Jacobian of the full shift.** (If not using PSS, **each** random replayed path vertex needs to compute terms for the Jacobian.)"

PSS 下的路径积分（Eq 6.14）：$I=\sum_{D}\int_{U^D}F(\bar u)\,\mathrm{d}\bar u$，$F(\bar u)=\bar f(X(\bar u))/p(X(\bar u))$，$U^D=[0,1]^{N(D)}$。

### 7.2 对路径树做 RIS：候选是什么

每个路径顶点都做 NEE 时，路径追踪器产生一棵**路径树**。要从整棵树里用 RIS 挑一条路径（Course Notes §6.2, p.27–28）。

设同一棵树里长度 $1..k$ 的路径为 $x^1,\dots,x^k$，仍用 $w_i=m_i(x^i)\hat p(x^i)W_{x^i}$，则：

> "Note that **$m_i(x^i)=1$ here**, since each path sample is responsible for a **different path subspace** and **different path subspaces are disjoint** (a sampling technique for one subspace will have zero PDF for any sample outside the subspace)."

并且 "It is common to set $\hat p(x^i)=f(x^i)$, the path contribution [2, 4]. And it is easy to know that $W_{x^i}=1/p(x^i)$, the reciprocal of path PDF. Both $f(x^i)$ and $p(x^i)$ are easily obtained from a path tracer."（p.27）

**同时用 NEE 与 BSDF 命中时**（p.28，P21 号 pitfall 出处）：

> "It is common for a path tracer to MIS NEE light sample with light samples found by next hits of scattered rays (BSDF sampling). To account for this in RIS, **both NEE and BSDF light samples are used as candidate paths, doubling the candidate samples**. Each $m_i(x^i)$ now accounts for the other light sampling technique of the same length and is **generally less than 1**."

脚注 1 给了替代做法：把路径积分按两种采样技术**拆成两个积分**，把光源采样 MIS 权重并进各自的 $f(x^i)$，从而**保持 $m_i=1$**。

> ⚠️ **两种自洽选择，不能混**：
> (a) 两种技术各作候选，$m_i<1$；(b) 把光源采样 MIS 权重吃进 $f$，保持 $m_i=1$。
> **既在 $f$ 里乘了 MIS 权重、又用 $m_i<1$ → 双重折扣 → 变暗偏差**（P21）。

### 7.3 ReSTIR GI 的做法：只搬运 $[x_2,\dots,x_D]$

最简单的复用移位（Course Notes Eq 6.3, p.28，面积测度）：

$$T\big([\mathbf{x}_0,\mathbf{x}_1,\mathbf{x}_2,\dots,\mathbf{x}_D]\big)=[\mathbf{y}_0,\mathbf{y}_1,\mathbf{x}_2,\dots,\mathbf{x}_D]$$

> "the whole sequence of vertices $[\mathbf{x}_2,\dots,\mathbf{x}_D]$ is reused. **This shift mapping is used by ReSTIR GI [2].**"

代价（p.28）："A proper implementation requires **connecting from $\mathbf{y}_1$ to $\mathbf{x}_2$**, which involves the **re-evaluation of two BSDFs, a geometry factor, and shooting a shadow ray**."

ReSTIR GI 自己的形态化更窄（论文只显式处理到 $x_2$，更深的弹射被折叠进 $L_o$）：

- **可见点（visible point）** $x_v\equiv x_1$：G-buffer 里那个点，每像素一个；
- **样本点（sample point）** $x_s\equiv x_2$：从 $x_v$ 沿随机方向 $\omega_i$ 打到的最远/最近交点。

原文的理由（ReSTIR GI 2021 §4, p.3–4）：

> "Because this representation must support both spatial and temporal reuse at different points in space, unit vectors on the local hemisphere of directions are an inconvenient representation. We therefore associate points on surfaces with the radiance they scatter back along an incident ray."

即：方向 $\omega_i$ 是**相对于 $x_v$ 的局部量**，换个像素就没意义；而「表面点 $x_s$ + 它朝 $x_v$ 散射的辐射亮度 $L_o$」是世界空间的量，可以跨像素复用。

**目标函数**（ReSTIR GI 2021 Eq 9 / Eq 10, p.5）：

$$\hat p=L_i(x_v,\omega_i)\,f(\omega_o,\omega_i)\,\langle\cos\theta_i\rangle=L_o(x_s,-\omega_i)\,f(\omega_o,\omega_i)\,\langle\cos\theta_i\rangle\qquad\text{(Eq 9)}$$

$$\hat p=L_o(x_s,-\omega_i)\qquad\text{(Eq 10, 简化版)}$$

**为什么简化版反而更好**（§4.2, p.5）：

> "While this is a suboptimal target function for a single pixel, we have found that it is helpful for spatial resampling in that it **preserves samples that may be effective at pixels other than the one that initially generated it**."

这是 ReSTIR GI 与 ReSTIR 2020 在「$\hat p$ 怎么选」上的根本分野：**DI 追求「单像素最优」，GI 追求「跨像素可迁移」**。BSDF 是强视角依赖的，保留它会让样本「只在生成它的像素有效」。代价是方差更高（§6, p.10："only using outgoing radiance (Equation 10) … gives a more stable result, though with higher variance"）。

### 7.4 什么是「好的移位映射」

判据的推导（Course Notes §6.4, p.28–29）：假设复用前每个像素都有质量相当的采样器，从 $i$ 到 $j$ 的 shift 应使 $y=T(x)$ 的分布「和像素 $j$ 自己的采样器一样好」。若每个像素对目标函数都有低方差的重要性采样器（$p_X\approx\bar p$），理想条件是

$$\bar p_j\big(T(x)\big)\left\lvert\frac{\partial T}{\partial x}\right\rvert\approx\bar p_i(x)\qquad\text{（Eq 6.4）}$$

若进一步假设 $\hat p\approx f$ 且相邻像素归一化因子相近，可等价检验为（Eq 6.5）：

$$f_j\big(T(x)\big)\left\lvert\frac{\partial T}{\partial x}\right\rvert\approx f_i(x)$$

> "which is the same condition used by **gradient domain rendering** [39]. This means that shift mappings developed for gradient domain rendering can also be used for path resampling."（p.29）

Lin et al. 提出**更强但不必要**的条件（脚注 2）：$\hat p_j(T(x))\approx\hat p_i(x)$ 且 $\lvert\partial T/\partial x\rvert\approx1$。

**何时成立 / 何时失效**（p.28–29）：

| 情形 | 结论 |
|---|---|
| 复用远处漫反射表面上的 $\mathbf{x}_2$ | identity shift 很可能成立 |
| $\mathbf{x}_1/\mathbf{y}_1$ 或 $\mathbf{x}_2$ 在镜面上 | $\bar p_j$ 与 $\bar p_i$ 差异巨大，甚至贡献为 0（Course Notes Fig. 6.1） |
| 全漫反射但重连段 $\mathbf{x}_2\mathbf{y}_1$ 与原段 $\mathbf{x}_2\mathbf{x}_1$ 长度悬殊 | 几何项比值巨大/极小 → Eq 6.4 失效 |

结论（p.29）：

> "A good shift mapping should avoid these two scenarios, which means **all vertices should not be simply reused**. **Still, we want to reuse as many vertices as possible** for the reason that **shifted path segments that are coincident with the corresponding original segments yield identity Jacobians and equal terms in $\hat p$**."

**这条工程直觉很重要**：尽量多复用「与基路径重合的段」——那些段的 Jacobian 是 1、$\hat p$ 项相等，等于白送。

### 7.5 常见移位映射与它们的 Jacobian

| 名称 | 构造 | Jacobian | 优点 | 缺点 |
|---|---|---|---|---|
| **Vertex copy / reconnection（重连）** | 一有机会就让 offset 接到 base：$\mathbf{y}_{i+1}=\mathbf{x}_{i+1}$ | 立体角比值（见下） | 便宜（只存一个顶点）；对漫反射好 | 高光/近镜面失效；短重连段产生奇异性 |
| **Half-vector copy（半程向量复制）** | 把 base 的 half-vector 变换到 offset 的局部切空间，复制后按反射/折射方向重追 | 逐顶点连乘 | 保持近镜面透射率 | 可能破坏双射（折射→全反射不可逆）；累积发散 |
| **Direction copy（方向复制）** | 复制全局坐标下的出射方向再重追 | 逐顶点 | 环境贴图常用 | 对曲面偏移大 |
| **Random replay（随机数重放）** | 复制 base 的**随机数**，用相同方法重追下一顶点 | **PSS 下 ≡ 1** | 决策与原路径类似；Jacobian 免费 | 单独用不便宜（每次都重追） |
| **Manifold exploration** | 因奇异性无法重连时，找下一个可重连顶点、复制之，中间用 manifold exploration | 复杂 | 质量最高 | 代价高 |

（reconnection / half-vector / direction / replay 的构造见 GRIS §7.1–7.2 与 Course Notes §6.5；manifold exploration 见 GRIS 对 Lehtinen et al. [2013] 与 Jakob & Marschner [2012] 的描述。）

**重连的立体角 Jacobian**（GRIS Eq. 52 / Course Notes Eq 6.15）：

$$\left\lvert\frac{\partial\omega_i^y}{\partial\omega_i^x}\right\rvert=\left\lvert\frac{\cos\theta_2^y}{\cos\theta_2^x}\right\rvert\frac{\lVert\mathbf{x}_{i+1}-\mathbf{x}_i\rVert^2}{\lVert\mathbf{x}_{i+1}-\mathbf{y}_i\rVert^2}$$

$\theta_2^{\bullet}$ 是 $\omega_i^{\bullet}$ 与 $\mathbf{x}_{i+1}(=\mathbf{y}_{i+1})$ 处几何法线的夹角。

**random replay 的立体角 Jacobian**（GRIS Eq. 53）：

$$\left\lvert\frac{\partial\omega_i^y}{\partial\omega_i^x}\right\rvert=\left\lvert\frac{\partial\omega_i^y}{\partial\bar u_i^y}\right\rvert\left\lvert\frac{\partial\bar u_i^y}{\partial\bar u_i^x}\right\rvert\left\lvert\frac{\partial\bar u_i^x}{\partial\omega_i^x}\right\rvert=\frac{p_{\omega_i^x}(\mathbf{x}_{i+1})}{p_{\omega_i^y}(\mathbf{y}_{i+1})}$$

> "i.e., the ratio of the solid angle sampling probabilities of the next vertices, given the paths up to vertex $i$."

**PSS 下的 replay Jacobian**（GRIS Eq. 54）：

$$\left\lvert\frac{\partial\bar u_i^y}{\partial\bar u_i^x}\right\rvert=\left\lvert\frac{\partial\bar u_i^y}{\partial\omega_i^y}\right\rvert\left\lvert\frac{\partial\omega_i^y}{\partial\omega_i^x}\right\rvert\left\lvert\frac{\partial\omega_i^x}{\partial\bar u_i^x}\right\rvert=\frac{p_{\omega_i^y}(\mathbf{y}_{i+1})}{p_{\omega_i^x}(\mathbf{x}_{i+1})}\left\lvert\frac{\partial\omega_i^y}{\partial\omega_i^x}\right\rvert$$

**全路径 Jacobian = 各顶点 Jacobian 的乘积**（局部决策 ⇒ 连乘）：

> "As we use local shift decisions, the Jacobian of the full path shift is the product of Jacobians from each vertex."（GRIS p.15）

**ReSTIR GI 的 Jacobian**（ReSTIR GI 2021 Eq 11, p.6，已裁剪放大核对）：

$$\lvert J_{q\to r}\rvert=\frac{\left\lvert\cos\phi_2^{r}\right\rvert}{\left\lvert\cos\phi_2^{q}\right\rvert}\cdot\frac{\left\lVert x_1^{q}-x_2^{q}\right\rVert^{2}}{\left\lVert x_1^{r}-x_2^{q}\right\rVert^{2}}$$

符号（原文）：$x_1^q,x_2^q$ 是被复用路径的前两个顶点，$x_1^r$ 是目标像素的可见点，$\phi_2^q,\phi_2^r$ 是 $x_1^q-x_2^q$、$x_1^r-x_2^q$ 与 **$x_2^q$ 处法线**的夹角。

> **注意余弦用的是「样本点 $x_2^q$ 的法线」**，不是可见点法线。这一点很容易搞错，而且用错后 Jacobian 的方向看起来「差不多对」，只在掠射角处爆掉。

不做 Jacobian 的后果（ReSTIR GI Fig. 7 图注）："**Top: ignoring the Jacobian results in lighting discontinuities on the floor and overestimated lighting at the base of the wall.** Middle: including the Jacobian corrects these artifacts." ——**地板上的亮带、墙根过亮**是第一个能肉眼发现的 bug 信号。

### 7.6 ReSTIR GI 的完整算法

Dataflow（ReSTIR GI 2021 §4–§5）：**三个 image-sized buffer**，不是两个——

| Buffer | 内容 |
|---|---|
| Initial sample buffer | 每像素 1 个 `SAMPLE` |
| Temporal reservoir buffer | 「本像素历史样本」WRS 的结果 |
| Spatial reservoir buffer | 「邻居样本」WRS 的结果 |

分开的理由在 §4.3 末（p.7）：

> "Another way to reduce the bias from spatial reuse is for **spatial reservoirs to only operate on temporal reservoirs from nearby pixels and not spatial reservoirs**, as was done in Algorithm 4. In this way, bias does not accumulate due to multiple passes of resampling biased samples. However, newly disoccluded pixels may not be able to collect enough samples if only temporal reservoirs are used … In this case, we allow spatial reservoirs with low input sample counts to reuse nearby spatial reservoirs."

`SAMPLE` 结构（Fig. 3, p.4）：

```text
struct SAMPLE
    float3 x_V, n_V      // Visible point and surface normal
    float3 x_S, n_S      // Sample point and surface normal
    float3 L_o           // Outgoing radiance at sample point in RGB
    float3 Random        // Random numbers used for path
```

`Random` 不是可选项：它是**样本验证**（§7.7）能重算 $L_o$ 的前提。

合并（Alg. 1, p.4）：

```text
1  procedure UPDATE(SAMPLE S_new, w_new)
2      w ← w + w_new
3      M ← M + 1
4      if random() < w_new / w then z ← S_new
5  procedure MERGE(RESERVOIR r, p̂)
6      M_0 ← M
7      UPDATE(r.z, p̂ · r.W · r.M)
8      M ← M_0 + r.M
```

**空间复用主循环**（Alg. 4, p.6，带 `Z` 无偏修正）：

```text
// ReSTIR GI 空间复用（Alg. 4，p.6）
 1  Rs ← new RESERVOIR
 2  for n ← 1 to k:                       // k 个邻居
 3      Rn ← temporalReservoir[qn]
 4      if |normal(x_v) - normal(x_v^n)| > 25° or |depth差| > 0.05: continue
 5      p̂'_q ← p̂_q(Rn.z) / |J_{qn→q}|    // ← Jacobian 在这里
 6      if Rn.z 的样本点对当前 x_v 不可见: p̂'_q ← 0
 7      Rs.MERGE(Rn, p̂'_q)
 8  // 无偏修正：只统计"真正能产出 Rs.z"的源
 9  Z ← 0
10  for each qn: if p̂_{qn}(Rs.z) > 0 then Z ← Z + Rn.M
11  Rs.W ← Rs.w / (Z · p̂_q(Rs.z))
```

三处必须照抄的细节：

1. 第 5 行的 Jacobian **除**在 $\hat p'$ 上（因为密度变换是 $p_r=p_q/\lvert J\rvert$）；
2. 第 6 行的可见性测试是**从当前像素的 $x_v$ 打一条 shadow ray 到 $x_2$**，遮挡则把 $\hat p'$ 置 0——不是「两个着色点都看到 $x_2$」；
3. 第 10 行的 `Z` 只累加「$\hat p_{q_n}(R_s.z)>0$」的源（ReSTIR 2020 Alg. 6 的同一思想，多一个 Jacobian 因子）。

**参数**（§5, p.8–9）：

| 参数 | 值 |
|---|---|
| 时序 $M$ 上限 | **30** |
| 空间 $M$ 上限 | **500** |
| `maxIterations`（单 dispatch 内合并次数） | 样本数 < 上限一半时 **9**，否则 **3** |
| 搜索半径 | 初值 = 图像分辨率的 **10%**；失败则减半，下限 **3 px** |
| 法线阈值 | **25°** |
| 归一化深度阈值 | **0.05**（注意：ReSTIR 2020 用的是「相对深度 10%」，不是同一个量） |
| 样本验证间隔 | 每 **6** 帧 |
| 多弹射像素比例 | **25%**，按 **64×32** tile 做俄罗斯轮盘 |
| 蓄水池大小 | **48 B**；1080p 共 **475 MB**；每帧 570 MB 读 / 285 MB 写 |

初始采样的方向分布选型有个反直觉结论（§6 末, p.10）：

> "We found that using **uniform hemisphere sampling** for initial samples causes **lower variance** than cosine-weighted sampling, especially for light from grazing angles."

并且 `L_o` 的弹射数与 GI 阶数的对应关系是："Following n path-traced bounces corresponds to n + 1 bounce global illumination"（p.4–5）——即 `L_o` 里做 1 次间接弹射 ⇒ 2-bounce GI。

### 7.7 ReSTIR GI 的局限

1. **偏差来自「复用期假设出射辐亮度不变」**（§5, p.8，逐字）：

> "For efficiency, our implementation **neglects the directional variation in scattered radiance at the sample point**. Instead, the scattered radiance in the direction to the original visible point is used for all directions, corresponding to **Lambertian scattering**. Thus, when a sample point is connected to a visible point that is different than the visible point that originally generated it, error may be introduced if the sample point's BSDF is not purely diffuse."

   注意这段的精确边界：它**不要求**可见点是朗伯，**也不要求**间接路径后续顶点是朗伯；只有**样本点的 BSDF 方向性**被忽略。

2. **只覆盖第 2 顶点**。更深弹射靠每帧路径追踪 + 时序累积，不复用。
3. **偏差集中在阴影区，glossy 会放大**（Fig. 9 图注 + §6, p.10）："the glossy floor worsens bias around the chair legs because the target function includes glossy reflection and tends to place more samples around the specular reflection direction."
4. **几何相似性测试抓不住这类偏差**："Comparing geometric similarity cannot discard these reservoirs."（§6, p.10）
5. **时间偏差 + lag**（§5, p.8）：蓄水池倾向长期保留高亮样本（WRS 的正确行为），光照突变后会「记住」旧光照。
6. **输出是相关样本，会干扰降噪器**（§6.1）："many spatio-temporal denoisers assume their input to be independent. For example, the popular SVGF denoiser calculates first and second moments … Correlated input may cause artifacts due to an inexact estimate of variance."
7. **屏幕空间表示的根本缺陷**：快速移动时新暴露像素样本不足；完美镜面物体的「可见点」应定在第一个非镜面物体上。
8. **降分辨率会不稳**：细节法线贴图下空间复用不稳（§6.1）。

**样本验证（sample validation）**是 GI 独有的偏差抑制手段（§5, p.8）：

> "**Every few frames** we re-trace the rays to recompute the outgoing radiance for all reservoir samples and check if the resulting radiance is in a given tolerance range, clearing the reservoir if it is not. (In this stage **it is important that the same random numbers are used** for random sampling as were used when the samples were originally generated.)"

三个实现要点：默认每 6 帧；**必须重用原始随机数**（这就是 `SAMPLE.Random` 的用途）；**复用初始采样 pass** 做验证，因此几乎没有额外开销。

### 7.8 与 ReSTIR DI 的对照

| 维度 | ReSTIR 2020（直接光） | ReSTIR GI 2021（间接光） |
|---|---|---|
| 采样域 | 全局光源表面（面积测度） | 着色点局部方向球 → 落到样本点 |
| 每帧新样本 | $M=32$ 个光源候选 | **1 条**路径 |
| 源 PDF $p$ | $p(x)\propto L_e(x)$（功率 + 面积均匀两级采样） | 均匀半球 / cosine / BSDF（**实测均匀半球最好**） |
| 目标 $\hat p$ | $\rho L_eG$（无阴影） | $L_o$（Eq 10，推荐）/ $L_o f\langle\cos\rangle$（Eq 9） |
| 移位映射 | **不需要** | **需要**：屏幕空间重投影 + 立体角 Jacobian |
| MIS $m$ | 有偏 $1/s.M$；无偏 $1/\lvert Z\rvert$ | 时间**无** $m$；空间 $1/Z$ |
| $M$ 合并 | $s.M=\sum_ir_i.M$（**覆盖**，易错） | $M\leftarrow M_0+r.M$（**累加**） |
| $M$ 钳制 | 时序 $M_{prev}\le20M_{curr}$ | 时序 **30**、空间 **500** |
| 空间复用结构 | $n=2$/$n=1$ 轮 **多 pass** | 单 pass 内 `maxIterations`=9 或 3 |
| 缓冲 | 1 个 reservoir buffer | **3 个** + 双缓冲（1 帧延迟） |
| 偏差表现 | 变暗（阴影边界/树/高光） | 阴影区偏差（glossy 放大）+ lag |
| 实测改善 | 6×–60×（无偏）/ 35×–65×（有偏），等误差 | 9.3×–166×（无偏）/ 14.6×–141×（有偏），等时间 MSE |

最后一行的差别必须讲清：ReSTIR 2020 报的是**等误差加速比**（RMAE 对时间），ReSTIR GI 报的是**等时间 MSE 改善**（每帧 1 条路径 + 复用开销 ≈ 1 spp 路径追踪的时间）。**两者的数字不可直接比较。**

---

## 8 GRIS 理论：让复用重新变得可证明

这一章是全文理论最硬的地方。目标不是背下证明，而是知道**每一个约束在代码里对应哪一行**。

### 8.1 问题陈述：顺序复用破坏了 RIS 的什么假设

Talbot 的 RIS 有三条前置假设，ReSTIR 每一条都破坏（GRIS §3.3, p.5，逐字）：

> "Talbot's RIS theory assumes **independent samples $X_i$ lying in a shared domain $\Omega$**. ReSTIR stretches these assumptions, so it may not retain any theoretical convergence guarantees. In fact, with seemingly innocuous algorithmic modifications, **correlated reuse can cause convergence to a wrong result**."

| 假设 | RIS 需要它来做什么 | ReSTIR 怎么破坏它 | 后果 |
|---|---|---|---|
| 样本**独立** | 方差可加、大数定律 | 邻居/历史样本彼此相关（同一个样本被多个像素复用） | 方差公式失效；误差界不再成立 |
| 共享**同一个域** $\Omega$ | 换元不需要 Jacobian | 每个像素的路径空间不同 | 必须引入移位映射与 Jacobian |
| 源 PDF **已知** | 算 $w_i=\hat p/p$ | 输入本身是 RIS 的输出，PDF 是高维积分 | 只能用 $W_i$ 与 $\hat p_i$ 代理 |

论文给的「必须做到的 5 件事」（§1, p.2 的浓缩版，A 笔记归纳）：无偏性、收敛性、支持集覆盖、权重有界、以及**能在 GPU 上实现**。本章的每一个约束都服务于其中一条。

**最刺眼的证据是 Fig. 2（p.2）的两像素反例**：两个像素互相复用对方的蓄水池，样本数指数增长，但收敛到**错误**的结果。这不是「噪声大」，是**分布错了**。理解这一点比记住任何公式都重要。

### 8.2 记号与目标：重采样权重 Eq 7 逐项

$$\boxed{\;w_i=m_i\big(T_i(X_i)\big)\;\hat p\big(T_i(X_i)\big)\;W_i\;\cdot\left\lvert\frac{\partial T_i}{\partial X_i}\right\rvert\;}\qquad\text{（GRIS Eq. 7）}$$

五个因子，逐个说清「为什么必须在这里」：

| 因子 | 作用 | 漏掉会怎样 |
|---|---|---|
| $m_i(T_i(X_i))$ | **重采样 MIS 权重**，在**移位后**的位置求值 | 不同分布的候选被等权对待 → 偏差 + 分布不收敛（P1） |
| $\hat p(T_i(X_i))$ | 目标函数，在**目标域**求值 | 无法按目标分布加权，等于均匀选 |
| $W_i$ | 输入样本的无偏贡献权重（$\mathbb{E}[W_i\mid X_i]=1/p_i(X_i)$） | 无法把「单位权重」换算成积分 |
| $\lvert\partial T_i/\partial X_i\rvert$ | 换元 Jacobian | 密度错一个局部缩放 → 亮暗条纹 |
| $T_i(X_i)$ 而非 $X_i$ | **所有求值都在移位之后** | 在源域上算目标函数 → 完全错的量 |

注意 $m_i$ 的自变量是 $T_i(X_i)$ 而**不是** $X_i$——这是 GRIS 与旧写法最容易看错的一处排版细节（对照 ReSTIR 2020 的 $w_i=\hat p(x_i)/p_i(x_i)$，那里没有移位）。

**$w_i$ 的正性约束**（§4.3 的假设，本文 §6.3(c)）：$w_i>0$ **当且仅当** $X_i\in\mathcal{D}(T_i)$ 且 $\hat p(Y_i)>0$。这一条把「shift 失败」与「落到 $\hat p$ 支撑外」两种情况统一成「权重取 0」，是全篇实现最省事的一条约定。

### 8.3 通用无偏积分器：$g_i$ 与 $W_Y$

把「选一个样本」变成「积一个函数」的关键是给每个候选配一个**贡献函数**（GRIS Eq. 13）：

$$g_i(x)=c_i(y_i)\,f(y_i)\left\lvert\frac{\partial T_i}{\partial x}\right\rvert,\qquad y_i\equiv T_i(x)$$

其中 $c_i$ 是**贡献 MIS 权重**（任意单位分解 $\sum_ic_i(y)=1$）。原则上

$$\sum_{i=1}^{M}\int_{\Omega_i}g_i(x)\,\mathrm{d}x=\int_{\Omega}f(x)\,\mathrm{d}x\qquad\text{（Eq. 14）}$$

但要小心：Eq. 13 在 $x\notin\mathcal{D}(T_i)$ 无定义，故**规定 $g_i(x)=0$ 当 $x\notin\mathcal{D}(T_i)$**，并相应调整 $c_i$。

把 Eq. 13 代进 Eq. 10 的左边，得到（Eq. 16）：

$$\mathbb{E}\!\left[c_s(Y)f(Y)\left\lvert\frac{\partial T_s}{\partial X_s}\right\rvert\frac{\sum_{j=1}^{M}w_j}{w_s}W_s\right]=\int_{\mathrm{supp}(Y)}f(x)\,\mathrm{d}x$$

对照 Def. 4.1 立刻读出**移位后的无偏贡献权重**（Eq. 18）：

$$\boxed{\;W_Y=c_s(Y)\,W_s\left\lvert\frac{\partial T_s}{\partial X_s}\right\rvert\frac{\sum_{j=1}^{M}w_j}{w_s}\;}$$

**推导思路（四步，每步只需一句理由）**：

1. **展开选择事件**：$\mathbb{E}[g_sW_s/p_s(s)]=\sum_i g_i(X_i)W_i$——这一步只用了选择概率的定义（Eq. 10）。
2. **换元**：$\int_{\Omega_i}g_i\,\mathrm{d}x=\int_{\Omega}c_i(y)f(y)\,\mathrm{d}y$，因为 $g_i$ 里带 $T_i$ 的 Jacobian——这一步只用了换元公式。
3. **用单位分解把 $i$ 求和塌掉**：$\sum_i\int_\Omega c_if\,\mathrm{d}y=\int_\Omega f\,\mathrm{d}y$——这一步**只**依赖 Eq. 17。
4. **读出 $W_Y$**：与 Def. 4.1 逐项对照。

**这就是 GRIS 的全部魔法**：它没有发明新的估计器，只是证明了「只要 $c_i$ 是单位分解，移位后的 RIS 仍然无偏」。

进一步取 $m_i$ 进 $w_i$（Eq. 19）：

$$w_i=\begin{cases}m_i(T_i(X_i))\,\hat p(T_i(X_i))\,W_i\left\lvert\dfrac{\partial T_i}{\partial X_i}\right\rvert, & X_i\in\mathcal{D}(T_i)\\[2mm] 0, & \text{otherwise}\end{cases}$$

代进 Eq. 18 得一般形式（Eq. 21）：

$$W_Y=\frac{c_s(Y)}{m_s(Y)}\cdot\frac{1}{\hat p(Y)}\sum_{j=1}^{M}w_j$$

$W_Y$ 有两个方差源：$\sum_jw_j$（随输入 $X_j$ 变）与 $c_s/m_s$（随索引 $s$ 变）。**取 $c_i(y)=m_i(y)$ 让后者恒为 1**，于是得到最终形式（Eq. 22）：

$$\boxed{\;W_Y=\frac{1}{\hat p(Y)}\sum_{j=1}^{M}w_j\;}$$

脚注 6 明确解释了为什么这里没有 $1/M$：

> "The unbiased contribution weights in Equation 22 **skip the division by $M$** often seen in RIS and ReSTIR formulas, as our weights $w_j$ already include this factor **in the resampling MIS weights $m_i$** (Equation 19); selecting $m_i=1/M$ gives the prior formulations."

**这就是 §3.1 那条易错点的原文依据**：$1/M$ 是 MIS 权重，不是平均因子；广义形式里没有额外 $1/M$。

### 8.4 三个约束：数学形式 → 直觉 → 违反后果 → 实现保证

#### 约束 (a)：support 覆盖（Eq. 15）

$$\mathrm{supp}\,Y=\mathrm{supp}\,\hat p\cap\bigcup_{i=1}^{M}T_i(\mathrm{supp}\,X_i)$$

- **直觉**：移位后的样本只能覆盖「某个源样本确实能到」与「$\hat p$ 非零」的交集。原文在 §5.5 说得最直接："If a subset of $\mathrm{supp}\,\hat p$ is covered by this stream only finitely many times, $p_Y$ can not generally converge to $\bar p$ in this subset."
- **违反后果**：**中间分布永不收敛**（不是最终估计有偏——两者要分开看）。若同时连 canonical 覆盖都没有，就升级成真正的能量丢失。
- **实现保证**：每帧每像素至少 1 个 canonical 样本（Def 5.2）；shift 失败取 $w_i=0$ 而不是「找一个替代样本」。

#### 约束 (b)：贡献 MIS 权重构成单位分解（Eq. 17）

$$\sum_{i:\,y\in T_i(\mathrm{supp}X_i)}c_i(y)=1\qquad\text{对所有的 }y\in\mathrm{supp}\,Y$$

- **直觉**（GRIS §4.3, p.7 逐字）："Interpret this as: every realizable $y$, possibly from multiple $\Omega_i$, must be covered **exactly once** in total (see Figure 4 for an illustration)." 即 Fig. 4 的 "Partial overlaps"——多个源域的像会重叠，重叠区域必须**恰好分一次账**。
- **违反后果**：重复计入 → 变亮；漏计 → 变暗。两者都是**逐像素**的、与场景几何相关的偏差，所以看起来像「光照泄漏」而不像 bug。
- **实现保证**：① 取 $c_i=m_i$（式 22）；② **$c_i\ge0$** 才能链式串联多 pass（原文：negative values work, but only $c_i\ge0$ allow chaining）；③ 每个 incoming reservoir 都必须有一个 $c_i$，包括「自己」。

#### 约束 (c)：$m_i$ 的约束与权重有界（Eq. 20 + Thm A.4）

$$\sum_{\substack{i=1\\ y\in T_i(\mathrm{supp}\,X_i)}}^{M}m_i(y)=1$$

并且额外要求 **$m_i(y)>0$ 只要 $c_i(y)\neq0$**（否则 $c_i$ 的单位分解会被 $m_i$ 破坏，证明见 §S.7.3）。因为 $w_i\ge0$ 且 $w_i$ 要归一化成选择概率，故 $m_i\ge0$、$W_i\ge0$（§S.7.2）。

**权重有界定理（Theorem A.4, p.23）**：设 $w_i$ 由 Eq. 19 给出，$R$ 为 canonical 索引集且 $\lvert R\rvert\ge1$，$m_i$ 取 Eq. 36/37/38 之一，且样本对积分 $\hat p_i$ 合理分布（$\hat p_i(X_i)W_i\le C_i$），则

$$w_i\le\frac{C_i}{\lvert R\rvert}\qquad\text{（Eq. 39 / 67）}$$

- **直觉**：**每个样本的重采样权重被 canonical 样本数「摊薄」**。canonical 样本越多，单个 reused 样本的权重上限越低。
- **违反后果**：$w_i$ 无界 ⇒ $\mathrm{Var}[\sum w_i]$ 不收敛 ⇒ 分布不收敛 + 荧光点。
- **实现保证**：检查你的 $\hat p$、$W$、Jacobian 是否可能无界。GRIS §5.4（p.9）列了四个会破坏 $\sum w_i$ 均匀性的来源，逐条对照：

  1. 某些 $y$ 只有**有限个** $T_i$ 能到达（即使取极限）；
  2. $m_i$ 可能**远大于** $1/M$；
  3. $\hat p(T_i(X_i))W_i$ 的乘积可能**无界**；
  4. **Jacobian 可能无界**（重连段长度趋于 0 时正是如此 → 这就是距离条件的动机）。

**三个约束的关系**可以一句话概括：**(a) 保证「能到」、(b) 保证「不重不漏」、(c) 保证「不爆」**。缺任何一个，无偏性或收敛性立刻失效。

### 8.5 新的重采样 MIS 权重 $m_i$：为什么只靠 $c_i$ 不够

**为什么只靠 $c_i$ 不够**（§5.7, p.10，逐字）：

> "Constant resampling MIS weights $m_i(y)=1/M$ are very cheap to evaluate. But such MIS weights **only sometimes fulfill the constraints of $m_i$ (Equation 20)**, i.e., when any realizable sample $X_i$ could have been sampled from all other domains $\Omega_j$ with positive PDF. This is generally not true … If constant weights are still used in the general case, **convergence to $\bar p$ is lost along with our convergence and variance results**. Bias can still be removed by using proper contribution MIS, as proposed by Bitterli et al. [2020]."

即 $m_i=1/M$ 只在「任意可实现样本都能被其它所有域以正 PDF 采到」时合法。一般情形下它破坏的是**收敛性**（不是无偏性）。这与 §5.5 的 ReSTIR DI 偏差定理是同一件事的两种看法：那边看偏差（$\lvert Z\rvert/M$），这边看收敛。

**新的 $m_i$ 需要什么额外信息？答：其它域的 $\hat p$ 在 $y$ 上的值**，而那必须通过**逆移位**求值（Eq. 35，见 §6.4）。这就是「双射」的第二个用途。

**三套权重**（§5.6, p.9–10；推导见 §S.1）：

**(i) Generalized Talbot MIS（Eq. 36）**

$$m_i(y)=\frac{\hat p_{\leftarrow i}(y)}{\sum_{j=1}^{M}\hat p_{\leftarrow j}(y)}$$

> "This MIS family is analogous to the **balance heuristic** [Veach 1998] between possible sources of sample $Y$."

特点：逐像素差、低方差；但每次求值要遍历所有 $j$ → $O(M^2)$。

**(ii) Generalized pairwise MIS —— uniform 变体（Eq. 37）**

$$m_i(y)=\begin{cases}\dfrac{1}{M-\lvert R\rvert}\displaystyle\sum_{j\notin R}\frac{\hat p(y)}{\lvert R\rvert\hat p(y)+(M-\lvert R\rvert)\hat p_{\leftarrow j}(y)}, & i\in R\\[3mm] \dfrac{\hat p_{\leftarrow i}(y)}{\lvert R\rvert\hat p(y)+(M-\lvert R\rvert)\hat p_{\leftarrow i}(y)}, & i\notin R\end{cases}$$

> "The key benefit of pairwise MIS is a significant cost reduction from $O(M^2)$ to $O(M\lvert R\rvert)$."

**(iii) Generalized pairwise MIS —— defensive 变体（Eq. 38）★ ReSTIR PT 实际使用**

$$m_i(y)=\begin{cases}\dfrac1M+\dfrac1M\displaystyle\sum_{j\notin R}\frac{\hat p(y)}{\lvert R\rvert\hat p(y)+(M-\lvert R\rvert)\hat p_{\leftarrow j}(y)}, & i\in R\\[3mm] \dfrac{M-\lvert R\rvert}{M}\cdot\dfrac{\hat p_{\leftarrow i}(y)}{\lvert R\rvert\hat p(y)+(M-\lvert R\rvert)\hat p_{\leftarrow i}(y)}, & i\notin R\end{cases}$$

> "and a slightly less efficient but often more robust **defensive** variant, which always gives canonical samples higher MIS weights than non-canonical samples."

**ReSTIR PT 的具体选择**（GRIS §8.3 的 "Resampling MIS" 段，p.15，逐字）：

> "We use the **defensive variant of pairwise MIS (Equation 38)** for spatial reuse. The real-time variant additionally uses **generalized Talbot MIS (Equation 36)** for temporal reuse. For both, **$\lvert R\rvert=1$**."

$\lvert R\rvert=1$（只有当前像素一条 canonical 路径）时，Eq. 38 化简得非常干净：

$$m_{\text{canon}}(y)=\frac1M+\frac1M\sum_{j\notin R}\frac{\hat p(y)}{\hat p(y)+(M-1)\hat p_{\leftarrow j}(y)},\qquad m_{\text{reused},i}(y)=\frac{M-1}{M}\cdot\frac{\hat p_{\leftarrow i}(y)}{\hat p(y)+(M-1)\hat p_{\leftarrow i}(y)}$$

**推导逻辑**（§S.1，可直接照抄的七步）：

1. 目标：让 Eq. 19 的 $w_i$ 有有限上界；
2. 用前提 $\hat p_i(X_i)W_i\le C_i$ 放大：$w_i\le m_i(Y_i)\frac{\hat p(Y_i)}{\hat p_i(X_i)}C_i\lvert\partial Y_i/\partial X_i\rvert$；
3. 要求上式 $\le\tilde C_i$ 等价于对 $m_i$ 的一个上界；
4. 若 $j$ 是 canonical 索引，则 $\hat p(Y_i)=\hat p_j(T_j^{-1}(Y_i))\lvert\partial T_j^{-1}/\partial Y_i\rvert$，分子分母开始同形；
5. 为**对称**把分母对所有 $j$ 求和、取 $\tilde C_i=C_i$ → 式 (36)；
6. pairwise 变体：只把「自己那一项」加进分母、配正系数 $\alpha_i$，剩下均匀分给 canonical；
7. **定 $\alpha$**：考虑所有输入 i.i.d.、$\hat p_i=\hat p$ 的平凡情形，此时应退化为 $m_i=1/M$，解出

$$\alpha=\frac{M}{\lvert R\rvert}-1\qquad\text{（S.19）}$$

把 $\alpha=M/\lvert R\rvert-1$ 代回，得到 uniform 变体（Eq. 37）；若再引入一个插值参数 $\kappa$，就得到 defensive 变体（Eq. 38）。

**补充材料的统一参数化（§S.1.2，doc02 p.2–3）**：记 $\alpha_i=\alpha$、$\beta_i=\tilde C_i/C_i$，并令
$$\kappa=\sum_{i\notin R}\frac{\beta_i}{\alpha_i}=\frac{(M-\lvert R\rvert)\beta}{\alpha},$$
则这族 MIS 权重可写成 $\kappa$ 在 $[0,1]$ 上的线性插值（Eq. S.13/S.14）：$\kappa=0$ 退化为「只在 canonical 样本里均匀选」（$m_i=1/\lvert R\rvert$ 当 $i\in R$，否则 0），$\kappa=1$ 是 fundamental MIS。在 $\alpha=M/\lvert R\rvert-1$ 下，canonical 的 $m_i$ 不小于 $(1-\kappa)/\lvert R\rvert$、非 canonical 的不超过 $\kappa/(M-\lvert R\rvert)$；令两者相等即 $(1-\kappa)/\lvert R\rvert=\kappa/(M-\lvert R\rvert)$，解得
$$\kappa=\frac{M-\lvert R\rvert}{M},$$
这就是 defensive 变体（Eq. 38，等价于补充材料的 S.22/S.23）：canonical 的权重**永远不低于**非 canonical，原文称它 *"slightly less efficient but often more robust"*。

ReSTIR PT 的具体选择是：**空间复用用 Eq. 38（defensive pairwise MIS）**，实时变体的**时间复用用 Eq. 36（generalized Talbot MIS）**，两者都取 $\lvert R\rvert=1$（GRIS §8, p.16）。

**三套权重的上界统一**为 $w_i\le C_i/\lvert R\rvert$（S.28 / S.32 / S.38）——这正是 Theorem A.4。

> ⚠️ **`Σ_i m_i(y)=1` 只在同一个 `y` 上成立**。时空复用里每个候选在自己的 `Y_i` 上求 `m_i`，这些数**不能相加**，更不能拿 `1−Σ_j m_j(Y_j)` 当 canonical 的权重。本仓库为此重复踩坑，见 §9.8.1 错误 1。

**Tractable PDF 变体**（§5.6 末 + §S.1.4）：若输入的 PDF **可解析**，可把 $\hat p_i$ 换成 $p_i$：

$$p_{\leftarrow i}(y)=p_i\big(T_i^{-1}(y)\big)\left\lvert {T_i^{-1}}'(y)\right\rvert\qquad\text{（S.39）}$$

但 pairwise 里的裸 $\hat p(y)$ 归一化可能很怪，原文建议换成固定的 canonical 采样器 PDF $p_c$（$\hat p(y)\le C_cp_c(y)$），此时统一上界变成 $w_i\le\frac{1}{\lvert R\rvert}\max_{j\in R}C_j$（S.58）。

### 8.6 方差分析：为什么误差只与归一化因子的方差有关

由 Eq. 22，立刻有（Eq. 24）：

$$\mathbb{E}\!\left[\sum_{i=1}^{M}w_i\right]=\mathbb{E}\big[\hat p(Y)W_Y\big]=\int_{\mathrm{supp}\,Y}\hat p(y)\,\mathrm{d}y=\lVert\hat p\rVert$$

$$\mathrm{Var}\!\left[\sum_{i=1}^{M}w_{M,i}\right]\xrightarrow{M\to\infty}0\qquad\text{（Eq. 23）}$$

$$W_Y=\frac{1}{\hat p(Y)}\sum_{j=1}^{M}w_j\approx\frac{\lVert\hat p\rVert}{\hat p(Y)}=\frac{1}{\bar p(Y)}\quad\text{for large }M\qquad\text{（Eq. 25）}$$

**读法**：$\sum_iw_i$ 就是 $W_Y$ 的分子，也就是这次重采样的**归一化因子**。它若收敛到常数 $\lVert\hat p\rVert$，则 $W_Y$ 精确等于 $1/\bar p(Y)$，估计量在 $\hat p\propto f$ 时零方差。**整个 GRIS 的收敛性都寄生于这一个标量的方差。**

**有限样本的显式方差界（Theorem 1, §5.3, p.8）**：

$$\mathrm{Var}\big[f(Y)W_Y\big]\le\mathrm{Var}\!\left[\frac{f(X)}{\bar p(X)}\right]+b\qquad\text{（Eq. 29）}$$

$$\boxed{\;b=C_f^2\sqrt{\mathrm{Var}\!\left[\sum_{i=1}^{M}w_i\right]}\left(\lVert\hat p\rVert+2\sqrt{\mathrm{Var}\!\left[\sum_{i=1}^{M}w_i\right]}\right)\;}\qquad\text{（Eq. 30）}$$

> "Theorem 1 says resampling converges to $\bar p$ by decreasing $\mathrm{Var}[\sum_{i=1}^{M}w_i]$, which acts as **a concrete proxy for the current convergence state**. As $\mathrm{Var}[\sum_{i=1}^{M}w_i]$ approaches zero, remaining variance stems from potential mismatches between $\hat p$ and $f$."

**这是全篇最值得写进实现文档的一句话**：$\mathrm{Var}[\sum w_i]$ 是**收敛状态的具体代理指标**。做实验时可以直接监测它（在 GPU 上就是统计 $w_{sum}$ 的空间方差）。

**两个方差源的分离**（Eq. 31–32）：

$$\mathrm{Var}[f(Y)W_Y]=\mathrm{Var}\!\left[\frac{f(Y)}{p_Y(Y)}\right]+\mathbb{E}\big[f(Y)^2\mathrm{Var}[W_Y\mid Y]\big]\qquad\text{（Eq. 31）}$$

或当 $f=C_f\hat p$ 取等号时精确地：$\mathrm{Var}[f(Y)W_Y]=C_f^2\,\mathrm{Var}[\sum_iw_i]$（Eq. 32）。

- 源 (a)：$\hat p$ 与 $f$ 的**错配**——只能靠换 $\hat p$ 解决；
- 源 (b)：$W_Y$ 的**波动**——靠增加/规范化样本解决。

**这条分解直接解释了「为什么加候选有上限」**：加样本只压 (b)；想让噪声真正趋零，必须让 $\hat p\propto f$。

**渐近结果（Theorem A.3, p.23）**：若 $0\le f\le C_f\hat p$，则

$$\mathrm{Var}\big[f(Y)W_Y\big]\xrightarrow{M\to\infty}\mathrm{Var}\!\left[\frac{f(X)}{\bar p(X)}\right]\qquad\text{（Eq. 28 / 65）}$$

并且**若 $\hat p(x)\propto f(x)$，则方差趋于 0**（Eq. 66）。

### 8.7 Canonical 样本：为什么它同时解决了覆盖与方差

**Definition 5.2（p.9，逐字）**：

> "*An input sample $X_i\in\Omega_i$ is canonical if its domain is $\Omega$, it uses the identity shift map $T_i(x)=x$, and covers $\operatorname{supp}\hat p\subset\operatorname{supp}X_i$.*"

课程笔记的通俗版（Def 5.3.1, p.25）：canonical = 「$\Omega_i=\Omega$、用恒等移位、用 $\hat p_i=\hat p$、且覆盖 $\hat p$」的输入。

**它有四重作用，实现时要分开理解**：

| 作用 | 机制 | 出处 |
|---|---|---|
| **① 覆盖（support coverage）** | 按定义满足 $\mathrm{supp}\hat p\subset\mathrm{supp}X_i$，保证 $p_Y$ 在 $\hat p$ 全域有正密度 | Def 5.2 + §5.5 |
| **② 锚定 MIS 归一化** | 对 $i\in R$ 有 $\hat p_{\leftarrow i}=\hat p$（恒等移位），于是式 36/37/38 的分母里有一个归一化正确的项，pairwise 里那个「裸 $\hat p(y)$」才有意义 | §5.6 + §S.1 |
| **③ 摊薄权重上界** | $w_i\le C_i/\lvert R\rvert$ → $\mathrm{Var}[\sum w_i]\lesssim C^2M/(4\lvert R\rvert^2)$ | Thm A.4 + 式 41 |
| **④ 保证 $\gamma>0$** | $\lvert R\rvert/M\ge\gamma$ 让式 43 的常数有界，配合 M-cap 使 $b_k$ 几何衰减 | §5.7 |

**方差"消失"的机制**（把 ③④ 串起来）：由 Popoviciu 不等式（$0\le w_i\le C_i/\lvert R\rvert$）得

$$\sum_{i=1}^{M}\mathrm{Var}[w_i]\le\sum_{i=1}^{M}\frac14\frac{C_i^2}{\lvert R\rvert^2}\qquad\text{（式 41）}$$

若再有统一上界 $C$，则 $\mathrm{Var}[\sum_iw_i]\le C^2\frac{M}{4\lvert R\rvert^2}$。**只要 $\lvert R\rvert$ 比 $\sqrt M$ 增长得快**（$\lvert R\rvert/\sqrt M\to\infty$）这一项就趋于 0（§5.7, p.10）：

> "guaranteeing convergence to zero if $\lvert R\rvert$ grows faster than $\sqrt M$ such that $\lvert R\rvert/\sqrt M\to\infty$. For example, $\lvert R\rvert\approx cM^{0.5001}$ for some $c>0$ converges (slowly) in the limit. But more practically, we may ensure **the ratio of canonical samples, $\lvert R\rvert/M$, never falls below some constant $\gamma>0$** for large enough $M$; this guarantees a worst-case convergence rate of $O(1/M)$ in terms of variance."

**Fig. 8（p.16）是这条定理的反例图**：固定 $\lvert R\rvert=1$（只有中心像素 canonical），让窗口内 $M$ 不断增大，方差**先降后升**。"Breaking $\lvert R\rvert>O(\sqrt M)$ loses convergence guarantees." 这就是「复用窗口越大越好」的直觉失效的原因：远处像素与当前像素的路径空间差异大，多出来的样本只会稀释中心样本。

**【推断】对实现的含义**：每帧每像素必须产生至少 1 个针对自己 $\hat p$ 的 canonical 样本（这就是「1 spp 新样本」绝不能省的数学理由）；M-cap 把 $M$ 压到 20 左右，于是 $\lvert R\rvert/M=1/21=\gamma>0$ 恒成立。

### 8.8 马尔可夫链视角：ReSTIR 到底是什么

GRIS §6（p.11–12）把每像素积分写成独立问题：

$$I_i=\int_\Omega h_i(\bar x)f(\bar x)\,\mathrm{d}\bar x\qquad\text{（Eq. 44）}$$

因为一条路径一般只对少数像素有贡献，可以只对「直接贡献给 $i$ 的路径域 $\Omega_i$」积分：

$$I_i=\int_{\Omega_i}f(\bar x)\,\mathrm{d}\bar x\qquad\text{（Eq. 45）}$$

> "and **sharing paths between domains $\Omega_i$ and $\Omega_j$ is impossible without path modification**. We aim to more efficiently share paths between integrals by incorporating shift mappings into our resampling."

即：**不修改路径就不可能跨域共享**——这是移位映射存在的第一性理由。

**Reservoir 作为加权 GRIS**（§6.2，p.11）：合并 $r_1,r_2$ 得到 $r_m$ 时，$X_{r_m}$ 由 $X_{r_1},X_{r_2}$ 以**重采样 MIS 权重** $m_{r_i}(y)=M_{r_i}/(M_{r_1}+M_{r_2})$ 重采样得到，$M_{r_m}=M_{r_1}+M_{r_2}$。原文对 $M_r$ 的解释极其重要：

> "The interpretation of $M_r$ as a sample count is **too strict** for ReSTIR … **The meaning of $M_r$ in this context is relative weight for the corresponding sample.** Since we use the $X_r$ for estimating an integral and the $M_r$ define the relative weights of these samples, we refer to the $M_r$ as **confidence weights**. In fact, ReSTIR even caps $M_r$ to a constant $M_c$, limiting confidence on old samples, **invalidating the old interpretation as a sample count**."

**所以 `M` 从来不是「样本数」，是「相对权重」**。这解释了 M-cap 为什么合法：它不是在「丢掉样本」，而是在「限制旧样本的话语权」。

**ReSTIR 作为链式 GRIS**（§6.3，p.11）的四阶段：

1. **(Initial candidates)** 为每个像素 $i$ 生成独立样本 $X_i^t$ 并算 $W_{X_i^t}$；
2. **(Temporal reuse)** 用 GRIS 在 $Y_i^{t-1}$ 与 $X_i^t$ 之间重采样得 $Z_i$（像素对应可由 motion vector 确定）；
3. **(Spatial reuse)** 每个像素随机选若干邻居 $j$，用 GRIS 在 $Z_i$ 与 $Z_j$ 之间重采样得 $Y_i^t$；可重复多次；
4. **(Estimate)** $I_i^t\approx f_i(Y_i^t)W_{Y_i^t}$。

**顺序复用 = 非马尔可夫链**（§6.5，p.12）。三块必须完整保留：

**(a) 单个状态、永不回头**

> "This gives us an intriguing interpretation of ReSTIR: with state defined as one path $X_i$ for each pixel, ReSTIR produces an **unbiased, explorative non-Markovian chain** whose PDF approximates $f$ better with more input samples. **Averaging images of this chain converges in a still scene.** In real-time, we display **single states** of the unbiased chain, updated in time by sampling, shifting and resampling paths."

为什么是「非马尔可夫」：下一个状态同时依赖上一帧状态、上一帧的邻居状态、本帧新样本、以及随机的邻居选择——**状态空间不只是当前路径**，还牵扯被复用的历史与邻域。

**(b) 只探索一个像素的路径空间**

> "Assume that we hypothetically resample, with $\hat p=f_i$, for pixel $i$ a path from one of past frames … Its PDF now approaches $f_i/\lVert f_i\rVert$, the variance of its contribution converges to zero, and the said contribution is the mean of the ReSTIR frames, $f_i(Y)W_Y=\frac{f_i(Y)}{\hat p(Y)}\sum_{t=1}^{T}\frac1T\cdot f_i(Y_i^t)W_{Y_i^t}$."

**【推断】** 实质是：每像素只保留 1 条路径（1 spp），**整条链在同一时刻只在一个路径上**，所以它对路径空间的探索是「逐帧随机游走」，而不是同时持有多个样本。这正是「指数增长的有效样本数」是幻觉的原因（Fig. 2）。

**(c) 静止场景收敛 / 实时只拿到一个状态 / 跨帧相关对离线是负担**

静止场景：帧平均收敛（上面 a、b）。实时：只显示单帧，单帧噪声靠 TAA/降噪或人眼平均。离线：跨帧相关是**负担**：

> "Temporal path reuse reduces current frame variance but **correlates samples temporally**. This slows convergence when temporally accumulating in a progressive renderer (Figure 9b). Instead, we propose rendering **independent frames with spatial-only GRIS**. This speeds convergence."

离线的两遍法：**第一遍**做一轮或多轮跨像素 GRIS 复用，**第二遍**直接平均产生的图像。"GRIS with proper MIS weights remains unbiased despite the correlations, and … the contributions of GRIS with a fixed number of spatial reuse passes remain bounded. Hence, averaging independently sampled frames converges."

**颜色噪声与两种估计式**（Eq. 46–47）：

$$f_i(Y)W_Y=\frac{f_i(Y)}{\lvert f_i(Y)\rvert}\cdot\sum_{t=1}^{T}\frac1T\left\lvert f_i(Y_i^t)\right\rvert W_{Y_i^t}\qquad\text{（46）}$$

$$\bar I_i=\frac1T\sum_{t=1}^{T}f_i(Y_i^t)W_{Y_i^t}\qquad\text{（47）}$$

> "which may include **color noise**. However, in the offline context we assume budget for multiple samples, and thus we recommend the **explicit mean formula (47)** as it removes color noise."

**【推断】** 式 46 是「只沿用亮度、色度重算」的写法（省内存、会有色噪）；式 47 是逐帧独立估计再平均（推荐给离线）。

还有一条容易被忽略的限制（p.12）："Strictly speaking, the above convergence is true only for **scalar** functions $f_i$. In practice, $f_i$ is vector-valued, and we use e.g., a grayscale $\hat p_i=\lvert f_i\rvert$." —— 所以严格说收敛性是对亮度成立的，颜色是「搭便车」；这也是为什么 ReSTIR PT 的主误差指标用 MAPE 而非 MSE（§12.4）。

### 8.9 有偏 vs 无偏：完整对照

| 维度 | 无偏（GRIS 目标） | 有偏（工程常用近似） | 出处 |
|---|---|---|---|
| 重连顶点的散射 | 用真实 BSDF（任意 lobe） | 假设重连顶点是 Lambertian（ReSTIR GI） | GRIS 脚注 12 / ReSTIR GI §5 |
| 空间复用的 $\hat p$ | 含可见性 $V$ | ReSTIR DI 的空间复用用不含遮挡的 $\hat p_i^{-V}$ 降本 | GRIS App. B |
| 时间复用的 MIS | 用能正确求值的移位映射（需评估前后两帧路径） | 忽略可见性 / 用当前帧 BVH | GRIS App. B + Course Notes §7.1.4 |
| 时间累积 | 离线关闭时间复用，逐帧独立 + 显式均值（式 47） | 实时用 M-cap 限制记忆 | GRIS §6.5 |
| 估计式 | 显式均值 | 亮度复用（式 46，有色噪） | GRIS §6.5 |
| $m_i$ | 防御版 pairwise / generalized Talbot | 常数 $1/M$ | GRIS §5.7 |
| 分布收敛 | 有（$p_Y\to\bar p$） | **无**（debiasing 类方案） | Course Notes §7.1.2 |

GRIS 附录 B 关于可见性的那段必须原样理解（p.23）：

> "**On Visibility.** … ReSTIR DI [Bitterli et al. 2020] used a target $\hat p_i$ **without** the visibility term $V(\mathbf{x}_1\leftrightarrow\mathbf{x}_2)$. Our ReSTIR PT **always considers visibility between vertices**. In fact, neglecting visibility makes maintaining convergence guarantees tricky, as it creates paths with positive $\hat p_i$ that never get sampled as $X_i$ due to occlusion. This implies $\mathrm{supp}\,\hat p_i\not\subset\mathrm{supp}\,X_i$, making $X_i$ non-canonical. … In path tracing, ignoring visibility requires **much more engineering**, as typical path samplers never select occluded paths with $V(\mathbf{x}_i\leftrightarrow\mathbf{x}_{i+1})=0$."

**分层理解**：去掉 $V$ → $X_i$ 非 canonical → 中间分布不收敛；但**最终估计量仍可无偏**（只要 $f_i$ 的定义域被覆盖）。这是「无偏 ≠ 收敛」最典型的实例，也是为什么 ReSTIR DI 可以「有偏地省光线」而 ReSTIR PT 不建议。

---

## 9 ReSTIR PT：完整算法

### 9.1 算法总览

原文（§8 开头, p.14）：

> "We apply our GRIS theory in a proof-of-concept path tracing algorithm we call **ReSTIR path tracing (ReSTIR PT)**. We build on the Falcor GPU rendering framework, and implement ReSTIR PT as **chained GRIS passes**, per Section 6.3."

> "ReSTIR PT can use **any** shift map to reuse paths between pixels, but we implement the two from the previous section: a **hybrid shift** combining random replay and reconnection with our lobe-specific improvements, and a simpler **reconnection shift** that always reconnects to the first indirect vertex."

> "Like many path tracers, ours only evaluates the sampled BSDF lobe for BSDF-sampled vertices and evaluates **all lobes for NEE-sampled vertices**. We treat lobe selections as **additional path parameters**, using the **sampled lobe roughness** to choose between reconnection and random replay."

> "Our ReSTIR PT implementation handles **full surface-to-surface** light transport. **Volumetric media requires a volumetric shift map**… finding fast volumetric shifts for resampling remains interesting future work."

> "**We use ReSTIR DI [Bitterli et al. 2020] for direct lighting.**"

Pass 划分与数据依赖：

| Pass | 输入 | 输出 | 依赖的 G-buffer / 缓冲 |
|---|---|---|---|
| 0 G-buffer | 场景 | 位置/法线/深度/材质/uv/motion | — |
| 1 Initial candidates | G-buffer + 光源采样器 + 路径追踪器 | 每像素 1 条路径 + reservoir | 主命中点、随机种子 |
| 2 Temporal reuse | 当前 reservoir + 上一帧 reservoir | 合并后 reservoir | **motion vector**；理想情况下还要上一帧 AS/几何 |
| 3 Spatial reuse（1 轮） | 当前 reservoir + 3 个邻居的 reservoir | 合并后 reservoir（双缓冲） | 邻居索引、重连顶点信息、可见性光线 |
| 4 Shade | reservoir | `f(Y)·W` | 重算 BSDF/几何/可见性 |
| 5（可选）Denoise | 颜色 + G-buffer | 最终图 | — |

### 9.2 Reservoir 里存什么

**Algorithm 1（GRIS §S.4, p.5；正文 §8.2, p.15）——"Content of the reservoir struct (88 bytes)"**：

```c
struct Reservoir {              // 88 bytes / path
    float  M;                   // Confidence weight (for e.g., M-capping).
    float  W;                   // Unbiased contribution weight.
    float3 F;                   // Cached integrand value of the sample.
    uint   pathFlags;           // Path length, technique type, reconn. vertex id, etc.
    uint   initRandomSeed;      // Random state at primary hit x̄1.
    // Information about the reconnection vertex (rc):
    uint   rcVertexRandomSeed;  // Random state at reconn. vertex.
    uint   rcVertexInstanceID;  // Hit point information:
    uint   rcVertexPrimitiveIndex;
    float2 rcVertexBarycentrics;
    float3 rcVertexWi;          // Direction to next vertex of base path.
    float3 rcVertexRadiance;    // Incident radiance from next vertex.
    float4 rcVertexCachedValues;// Various partial terms for evaluating the Jacobian
                                // at reconnection. Light sampling PDF for the MIS
                                // weight is also stored here.
};
```

原文的关键解读：

> "A key takeaway is that **most of the storage is used for enabling a reconnection to the base path's vertex**: reconnection requires evaluating offset path's visibility to the reconnection vertex and the BSDF towards base path's next vertex. Note that our reservoir data structure is **unoptimized and highly compressible**—real-time use would allow lossy compression for increased performance, but our prototype implementation does not do it."

课程笔记的表述更贴近「实现要点」（Algorithm 6, p.33–34）：

```text
class Reservoir                      // The path sample
    struct Y
        struct RcVertex
            ω, L, (Δ, λ₁, λ₂), ℓ_{k−1}, ℓ_k
        RcVertex, ξ₁, ξ₂, k, J
    Y, W_Y ← ∅, 0
    w_sum ← 0
    c     ← 0
```

| 字段 | 含义 | 备注 |
|---|---|---|
| $\omega$ | 入射方向（$=\omega_k^x$） | 动态场景里用它找 $\mathbf{y}_{k+1}$ |
| $L$ | 该方向上的辐亮度估计 | 复用时的「辐亮度」载体 |
| $(\Delta,\lambda_1,\lambda_2)$ | 重连顶点的**三角形 id + 重心坐标** | 用于重算位置/法线/UV/BSDF；课程 slides 的 `Δ` 尚需确认（应为 `triId`） |
| $\ell_{k-1},\ell_k$ | 重连点前后两个顶点的 lobe 索引 | 重连时必须**拷贝** $\ell_{k-1}$ |
| $\xi_1$ | RNG seed，生成 offset 子路径 $[\mathbf{y}_2,\dots,\mathbf{y}_{k-1}]$ | 对应 throughput $\beta$ |
| $\xi_2$ | 第二个 seed | 「Needed for dynamic scenes」（Course S6, p.45）：**跨帧且 suffix 会动**时用它生成 $\mathbf{y}_{k+1}$ 之后的路径；同帧/静态不用 |
| $k$ | 重连顶点索引 | $k\ge2$ |
| $J$ | **预计算的 Jacobian 项** | $J=p_{\omega^x_{k-1}}(\mathbf{x}_k)\cdot\lvert\cos\theta^x_k\rvert/\lVert\mathbf{x}_k-\mathbf{x}_{k-1}\rVert^2\cdot p_{\omega^x_k}(\mathbf{x}_{k+1})$ |

**$J$ 的语义最值得单独说**（p.34，逐字）：

> "Note that the reservoir stores the part associated with the base path ($J=p_{\omega^x_{k-1}}(\mathbf{x}_k)\cdot\lvert\cos\theta^x_k\rvert/\lVert\mathbf{x}_k-\mathbf{x}_{k-1}\rVert^2\cdot p_{\omega^x_k}(\mathbf{x}_{k+1})$) which is **updated after each RIS to avoid the duplicated effort of re-computing it in the next resampling**."

即：$J$ 是**基路径一侧**的 PDF 乘积（含立体角↔面积测度换算因子 $\lvert\cos\theta\rvert/\lVert\cdot\rVert^2$）。下一轮做 MIS 时别人要用 $T^{-1}$ 把 $y$ 拉回你的域，$J$ 就是那个「拉回后分母」的现成材料。**缓存它是纯优化，不缓存就要每轮重算**。

**存储上限与降级策略**：资料**没有**给「路径最长的存储上限」或「超长路径怎么办」。课程 notes 明确说存储是**每像素常数**（"only requires **constant storage per pixel** – only a reconnection vertex and a random-number-generating seed in addition to other reservoir data"，p.30）。所以「路径长度」本身不需要存进 reservoir——它由 $k$、$\ell$、和随机种子隐式确定。【推断】如果你要限制最大弹射数，那是一个**采样**参数（path tracer 的 max depth），不是 reservoir 的字段。

### 9.3 初始候选：canonical path 怎么生成

实时配置（§8.3, p.15，逐字）：

> "For real-time rendering, we resample the path from **only one path tree** sampled with path tracing. A single spatial reuse pass selects **three random neighbors in a 20-pixel radius**; this keeps spatial reuse costs low and relies more on temporal reuse to improve distributions. We cap $M$ with $M_c=20$, i.e., the prior frame confidence is at most 20× that of new samples."

离线配置：

> "For offline rendering, we sample **32 initial path trees** for each pixel via path tracing, and resample one path with RIS. The selected path gets reused over **three iterations of spatial reuse**. All reuse passes resample from the current pixel and **six neighbors selected from a 10-pixel radius via a low-discrepancy sequence**. We found this a near-optimal configuration for offline rendering."

**候选是什么**：一棵 path tree 的所有「从相机到某个顶点收尾」的路径（不同长度 ⇒ 属于不同的 $\mathcal{A}^D$ ⇒ 互不相交 ⇒ $m_i=1$，见 §7.2）。同一树里若同时对 NEE 与 BSDF 命中做候选，则同长度之间需要 MIS（$m_i<1$），或把光源 MIS 权重吃进 $f$ 保持 $m_i=1$——**二选一，不能混**。

**初始候选的 PDF 恒为 1**（PSS 的直接结果，p.32）："**initial candidate path PDF is always 1**"。这是 PSS 记账的一个巨大简化：主样本空间里 $p_U=1$，故 $W_{X_i}=1/p_U=1$，于是初始候选的 $w_i=m_i\hat p W_i$ 就是 $m_i\hat p$。**注意这里的 PDF 指的是 PSS 下的 $p_U$，不是路径空间的 PDF**（路径空间 PDF 一般不为 1，否则 $\hat p$ 与 $f/p$ 的记账会自相矛盾）。

### 9.4 移位映射设计：reconnection 与 hybrid

#### (1) 通用框架

$$T(\{\mathbf{x}_0,\mathbf{x}_1,\mathbf{x}_2,\mathbf{x}_3,\dots\})=[\mathbf{y}_0,\mathbf{y}_1,\mathbf{y}_2,\mathbf{y}_3,\dots]\qquad\text{（GRIS Eq. 48）}$$

> "Vertex $\mathbf{y}_0$ is normally specified on the sensor and $\mathbf{y}_1$ comes from tracing through pixel $j$, accounting for depth-of-field parameters."

设计自由度在 $\mathbf{y}_2$ 之后，目标是

$$f_k(T_k(\bar x))\approx f_j(\bar x)\quad\text{and}\quad\lvert\partial T_k/\partial\bar x\rvert\approx1$$

**局部决策（local decisions）**（GRIS §7.1）：$\mathbf{y}_{i+1}$ 由 $\mathbf{x}_{i-1},\mathbf{x}_i,\mathbf{x}_{i+1}$ 与 $\mathbf{y}_{i-1},\mathbf{y}_i$ 共同决定。

**双射性**（GRIS §7.1，逐字）：

> "Sequential construction of offset paths sometimes halts abruptly: e.g., in **half-vector copy, local decisions can map a refraction into total internal reflection, but the reverse never happens, breaking bijectivity**. Bijectivity is not always achievable throughout the path space, but **that poses no big problem**: not all paths need belong to the shift mapping domain. The shift may, after trying to shift a path, simply **return "undefined"**. This marks the path as not belonging in the shift's domain. Any successful shift must be invertible … **Removing paths from a path's domain may cause noise and waste computation, but neglecting bijectivity introduces significant bias.**"

**这是全章最可操作的结论**：`return undefined` 是可以接受的（丢样本、多一点噪声/浪费）；**破坏双射是不可接受的**（引入偏差）。

#### (2) Reconnection shift（简单版）

$$\mathbf{y}_2=\mathbf{x}_2\quad\text{即总是连到第一个间接顶点}$$

> "The reconnection shift [Lehtinen et al. 2013] sets $\mathbf{y}_2=\mathbf{x}_2$ to always connect at the first indirect vertex. This works well for mostly diffuse scenes. **ReSTIR GI implicitly uses this choice but trades correctness for performance.**"（GRIS §7.4, p.13）

实现极简："it only requires **storing the reconnection vertex** and re-evaluating the path contribution."（p.13）

#### (3) Hybrid shift（ReSTIR PT 默认）

三步构造（Course Notes §6.6, p.30；GRIS §7.4）：

1. **预先在 base path 上算出唯一的重连顶点 $\mathbf{x}_k$**，并用 **random replay** 搬更早的路径段，从而**不必存整条 base path**；
2. **距离条件**（类似 Manzi et al.）避免产生很短的连线；
3. **只用采样 lobe 的粗糙度**给顶点分类，优化多层材质上的重采样。

**random replay 是什么**（p.30，逐字）：

> "Random replay **copies the base path's random numbers at each bounce** to re-trace the next bounce with the method used by the base path. It usually makes decisions similar to copying the half-vector or direction (depending on the BSDF type), or a light source's position in the case of next-event-estimation."

**存储代价**（p.30，全篇最重要的工程结论之一）：

> "this shift mapping … **only requires constant storage per pixel – only a reconnection vertex and a random-number-generating seed** in addition to other reservoir data like the unbiased contribution weight."

**GRIS §7.4 的实现取舍**（p.13，逐字，两段都值得抄）：

> "The reconnection shift is easy to implement efficiently … Implementing the hybrid shift efficiently is **non-trivial**: random replay is not efficient without reconnections, but due to potential reconnection postponing, **all base path vertices need to be stored as candidates for reconnection**. This is not ideal since GPU ray tracing is often **memory-bound**."

> "We minimize memory use by letting the base path select a **single** potential reconnection vertex; we precompute the first base path vertex $\mathbf{x}_j$ that satisfies the connectivity condition for $\mathbf{x}_j$ and $\mathbf{x}_{j+1}$. **Reconnection must happen at this vertex, or it does not happen.** This only requires storing vertex $\mathbf{x}_{j+1}$ instead of the full path."

> "This constraint is reasonable. For useful path reuse, the base and offset paths should be relatively similar; if similar enough, they should also agree on the reconnection index. Further, **our bijectivity requirement forces this guarantee**: when building $\bar y$, if we find it disagrees on the earliest possible reconnection vertex, the shift must return 'undefined' as it would not be invertible."

**“只存 $\mathbf{x}_{j+1}$”怎么读**：存的是重连点 $\mathbf{x}_k$ 的几何（instance/prim/bary）**加上**下一顶点的方向与入射辐亮度 $(\omega_k, L_k)$，不是整条 suffix。suffix 在 base 与 offset 之间不变时（**同帧 spatial 永远成立**；**temporal 静态场景，或 suffix 落在静态物体上**也成立），**直接复用 $(\omega_k, L_k)$，不需要 replay**；`rcVertexRandomSeed`（$\xi_2$）只服务**跨帧且 suffix 会动**的 temporal（移动实例），用来重放 suffix。

#### (4) 可逆性的三个条件（Eq 6.6–6.11）

**基路径上 $\mathbf{x}_k$ 可连接（connectable）需要**：

- **距离条件**（Eq 6.6）：

$$\min\big(\lVert\mathbf{x}_k-\mathbf{x}_{k-1}\rVert,\ \lVert\mathbf{x}_k-\mathbf{y}_{k-1}\rVert\big)\ \ge\ d_{\min}$$

> **符号提醒**：GRIS 原文把同一个**下界**记作 $d_{\max}$（"we only allow reconnection to $\mathbf{x}_{i+1}$ if $\lVert\mathbf{x}_{i+1}-\mathbf{x}_i\rVert \ge d_{\max}$"，§7.5 p.14），Course Notes 记作 $d_{\min}$。命名与语义相反，但两类资料说的是同一件事：**太短的连线不许重连**（几何项奇异）。本文统一用 $d_{\min}$，不要因为符号叫 max 就写成上界。

- **粗糙度条件**（Eq 6.7）：

$$\min\big(\alpha_{\mathbf{x}_{k-1}}(\ell_{k-1}),\ \alpha_{\mathbf{y}_{k-1}}(\ell'_{k-1}),\ \alpha_{\mathbf{x}_k}(\ell_k)\big)\ \ge\ \alpha_{\min}$$

其中 $\ell_{k-1},\ell_k,\ell'_{k-1}$ 分别是 $\mathbf{x}_{k-1},\mathbf{x}_k,\mathbf{y}_{k-1}$ 上被采样的 lobe；$\alpha_{\mathbf{x}}(\ell)$ 度量 lobe 的粗糙度，**specular 材质通常在 $[0,1]$，diffuse 可设成大值**。

**多 lobe 顶点怎么办**（p.31）："Some vertices in the sampled path may contain more than one lobe (like vertices that samples lights for NEE and evaluates all lobes). In that case, **ReSTIR PT picks the lobe $\ell$ that maximizes $\alpha(\ell)$**."

**重连顶点的选择规则**（p.31）：基路径初次追踪时，把满足

$$\lVert\mathbf{x}_k-\mathbf{x}_{k-1}\rVert\ge d_{\min}\ \text{（6.8）},\qquad \min(\alpha_{\mathbf{x}_{k-1}}(\ell_{k-1}),\alpha_{\mathbf{x}_k}(\ell_k))\ge\alpha_{\min}\ \text{（6.9）}$$

的**最小 $k$（$k\ge2$）**存为 reconnection vertex。

**shift 时的对称条件**（Eq 6.10 / 6.11）：

$$\lVert\mathbf{x}_k-\mathbf{y}_{k-1}\rVert\ge d_{\min}\ \text{（6.10）},\qquad \min(\alpha_{\mathbf{y}_{k-1}}(\ell_{k-1}),\alpha_{\mathbf{x}_k}(\ell_k))\ge\alpha_{\min}\ \text{（6.11）}$$

（脚注：$\ell_{k-1}$ 被拷贝到 offset path，故 $\ell'_{k-1}=\ell_{k-1}$。）

**最强的可逆性约束**（p.31，逐字）：

> "Importantly, there **cannot be a $k'<k$ that satisfies the same conditions** … Otherwise, the offset path could have computed a different $k$ (had it been the base path) and **the invertibility is broken. Non-invertible samples get zero weight in RIS.**"

**实现含义**：offset path 必须**用同样的规则、从最小的 $k$ 开始**重新判断，而不是盲目沿用基路径的 $k$。一旦发现更小的 $k'$ 也满足条件，这条 shift 必须判为失败（$w=0$）。

**为什么需要这两个条件**（Course Notes Fig. 6.2 与 GRIS §7.5）：

- **距离条件**：面积形式的渲染方程里几何项在短线段处奇异（墙角最明显）。原文："Area formulations of the rendering equation include geometry terms that become singular for short path segments, e.g., in corners. … Similar singularities appear when reconnecting nearby vertices, causing increased noise near geometry edges."（p.13）——这也直接限制了 Jacobian 的无界性（§8.4 的第 4 条坑）。
- **粗糙度条件**：避免连到近镜面顶点上（那里 $\hat p$ 是 delta 状，Eq 6.4 的比值可以任意大）。

#### (5) 论文报告的性能与效果

| 对比 | 数字 | 出处 |
|---|---|---|
| Cornell Box 光滑盒变体（roughness 0.15），1 spp | reconnection shift **5 ms**，hybrid shift **12 ms** | GRIS Fig. 6（p.15） |
| 同场景（slides 版，RTX 4090） | naïve reconnection **7.3 ms** vs hybrid **9.4 ms** | Course S6, p.15（按 7.3/9.4 计算，hybrid 慢约 29%） |
| 多 lobe 材质：全 lobe vs 随机 lobe | All Lobes MAPE **0.316** @51.7 ms（平均路径长 2.3）；Random Lobe **0.297** @38.7 ms（1.3） | GRIS Fig. 12（p.17） |
| hybrid 相对纯重连的画质收益 | "significantly improve the quality of glossy and refractive material" | Course Notes §6.6, p.30（GRIS §9.3, p.18 有同类表述） |

注意 Fig. 6 与 slides 的绝对时间差别很大（5/12 ms vs 7.3/9.4 ms）——不同场景、不同分辨率、不同实现，**不要横向比**。

### 9.5 「实时友好的移位映射」优化

GRIS 在 §7.4「Shift Mappings Optimized for Real-Time Rendering」与 §7.5「Connectability Conditions」里给了两处原创改进，原文说 "we find these to often result in a **significant noise and artifact reduction**"。

**改进 1：距离条件（distance condition）**

> "Area formulations of the rendering equation include geometry terms that become singular for short path segments, e.g., in corners. In unidirectional path tracing, this singularity stems from next-event-estimation but is eliminated by standard MIS. Similar singularities appear when reconnecting nearby vertices, causing **increased noise near geometry edges**."

> "We propose reducing this problem by **skipping reconnections that introduce short segments**. This is similar to Manzi et al.'s [2014] distances test, but instead of spawning a manifold walk, **we postpone reconnection by performing random replay**. More concretely, we only allow reconnection to $\mathbf{x}_{i+1}$ if $\lVert\mathbf{x}_{i+1}-\mathbf{x}_i\rVert\ge d_{\max}$ 〔原文符号如此，语义是下界；Course Notes 记作 $d_{\min}$〕. **By symmetry**, the offset path must fulfill $\lVert\mathbf{x}_{i+1}-\mathbf{y}_i\rVert\ge d_{\max}$."

两个不等式必须**同时**成立（对称性），否则拒绝重连、退回 random replay。

**改进 2：lobe-specific connectivity**

> "Kettunen et al. [2015] test reconnection feasibility by ensuring roughness values of $\mathbf{x}_i$, $\mathbf{x}_{i+1}$, and $\mathbf{y}_i$ all exceed a given threshold. But since BSDFs often sum multiple separate lobes, **such tests are ambiguous**, e.g., on a material with a bottom diffuse layer and a top clear coat. … Any single strategy likely mistreats at least one layer."
> 
> "Unidirectional path tracers often optimize sampling by decomposing and evaluating only one BSDF lobe per vertex. **We propose the same for shift mappings: we examine the roughness of just the selected lobe.**"

具体规则（GRIS §7.5 的 "Lobe-specific connectivity"，p.14）：

> "we test if vertex $\mathbf{x}_j$ is sufficiently rough by examining the roughness of the lobe $\ell_j$ chosen to sample vertex $\mathbf{x}_{j+1}$. **We treat NEE-sampled vertices as rough if at least one of their BRDF lobes is sufficiently rough. All light vertices are treated as rough.** If all three reconnection vertices ($\mathbf{x}_j$, $\mathbf{x}_{j+1}$ and $\mathbf{y}_j$) pass the roughness and distance conditions, we execute the reconnection; otherwise we sample $\mathbf{y}_{j+1}$ via random replay."
> 
> "When using random replay, base and offset paths **typically select the same BRDF lobes**, as reusing random numbers over nearby paths gives similar per-vertex choices. **A reconnection shift copies the lobe index from the base path vertex.** In both cases, path contribution is likely preserved. **Separating BRDF lobes frequently increases efficiency of our hybrid shift significantly** (see Figure 12)."

**为什么 random replay 被引入**（动机链，三句）：

1. 纯重连（$\mathbf{y}_2=\mathbf{x}_2$）在 glossy/镜面顶点上会把路径接到「几乎不贡献」的方向（Course Notes Fig. 6.1）；
2. half-vector copy 能保住近镜面透射率，但会随弹射数发散、且可能破坏双射；
3. random replay 的决策「与原路径类似」（因为复用随机数），**且 PSS 下 Jacobian ≡ 1**——这是它相对 half-vector copy 的决定性优势（§9.6）。

### 9.6 把路径空间扩展到 lobe 维（为什么必须带标签）

**为什么要标签**（p.31）："To have a **unique mapping between path space and primary sample spaces** (for the random number sequence)."

**Eq 6.12（扩展路径样本）**：

$$\bar x=[\mathbf{x}_0,(\mathbf{x}_1,\ell_1),(\mathbf{x}_2,\ell_2),\dots,(\mathbf{x}_{D-1},\ell_{D-1}),\mathbf{x}_D],\qquad 0\le\ell_j\le N_{\mathrm{lobe}}$$

> "Specially, when the light is sampled by NEE, the lobe tag $\ell_{D-1}=N_{\mathrm{lobe}}$ is set to indicate the case, and **all lobes are contained in $\mathbf{x}_{D-1}$**."

作用："With these lobe and technique tags, **random replay can produce the exact same (sub)path produced by a path tracer**."

**重连时的强制要求**（p.31，逐字）：

> "When reconnecting to $\mathbf{x}_k$, **it is important to copy the lobe index $\ell_{k-1}$ to ensure bijection. If such lobe does not exist on $\mathbf{y}_{k-1}$, then the shift fails.**"

> ⚠️ **实现检查点**：重连只拷顶点、不拷 lobe 索引，是最隐蔽的双射破坏——**路径看起来接上了，但 $T^{-1}$ 找不到原路径**，表现为 MIS 权重系统性偏差（通常偏亮，因为分母里的 $\hat p_{\leftarrow}$ 变少了）。**测试方法**：随机取一条 reservoir，做 $i\to i$ 恒等 shift，断言 lobe 序列逐位相同。

**带标签的路径积分**（Eq 6.13）：

$$I=\sum_{D=1}^{\infty}\sum_{\bar\ell\in\mathcal{L}_D}\int_{A^D}m_t(x)\,f_{\bar\ell}(x)\,\mathrm{d}x$$

其中 $m_t(x)$ 是**光照采样技术**的 MIS 权重（$t\in\{0,1\}$：光顶点由 BSDF 还是 NEE 采到，由 $\ell_{D-1}$ 决定），$f_{\bar\ell}(x)$ 是只评估各顶点所采 BSDF 的**部分**路径贡献。所以

$$\bar f(\bar x)=m_t(x)f_{\bar\ell}(x)$$

**内含光照采样 MIS 权重、只用部分贡献**——这两点决定了 §9.10 里 $F(Y)$ 的写法。

**GRIS 版的 lobe 空间形式**（Eq. 49–51）：标准路径积分按「$N$ 种策略、每个长度 $d$」拆开

$$I=\sum_{d=1}^{\infty}\sum_{n=1}^{N}\int_{\Omega_d}\omega_n(\bar x)f(\bar x)\,\mathrm{d}\bar x\qquad\text{（49）}$$

取 $N=2$（NEE + BSDF）时 $\omega_n$ 就是 balance heuristic。再把 lobe 索引序列并进去，得到扩展路径空间 $\bar\Omega_d$ 上的积分（50/51）：

$$I=\int_{\bar\Omega}\omega_{n(\bar\ell)}(\bar x)f_{\bar\ell}(\bar x)\,\mathrm{d}\bar x$$

> "This formulation allows use of shift mappings that **reason about the BSDF lobes**, which is not possible in vertex-based path spaces."

**【推断 / 实现含义】** 这是「lobe-specific connectivity」形式化落地的地方：**路径的采样决策（选了哪个 lobe）必须作为路径状态的一部分被一并复用**，否则移位映射无法判断「该 lobe 是否足够粗糙」。

### 9.7 PSS 下 hybrid shift 的 Jacobian

记号（p.32）：$\omega^x_{k-1}$ = 从 $\mathbf{x}_{k-1}$ 指向 $\mathbf{x}_k$ 的单位向量；$\bar u^x_{k-1}$ = 从 $\mathbf{x}_{k-1}$ 走到 $\mathbf{x}_k$ 的随机数。

**立体角下的重连 Jacobian**（Eq 6.15）：

$$\left|\frac{\partial\omega^{y}_{k-1}}{\partial\omega^{x}_{k-1}}\right|=\left|\frac{\cos\theta^{y}_k}{\cos\theta^{x}_k}\right|\frac{\lVert\mathbf{x}_k-\mathbf{x}_{k-1}\rVert^2}{\lVert\mathbf{x}_k-\mathbf{y}_{k-1}\rVert^2}$$

其中 $\theta^{\bullet}_k$ 是 $\omega^{\bullet}_{k-1}$ 与 $\mathbf{x}_k(=\mathbf{y}_k)$ 处几何法线的夹角。

**PSS 下 hybrid shift 的 Jacobian**（Eq 6.16）——**只有重连那一步有非平凡 Jacobian，random replay 部分是恒等**：

$$\left\lvert\frac{\partial\bar u^{y}}{\partial\bar u^{x}}\right\rvert=\left\lvert\frac{\partial\bar u^{y}_{k-1}}{\partial\bar u^{x}_{k-1}}\right\rvert\cdot\left\lvert\frac{\partial\bar u^{y}_{k}}{\partial\bar u^{x}_{k}}\right\rvert$$

（当 $\mathbf{x}_k=\mathbf{y}_k$ 是光顶点时丢掉第二项，因为 $\mathbf{x}_{k+1}$ 不存在。）

两个因子进一步分解为「PDF 比 × 立体角 Jacobian」（Eq 6.17 / 6.18）：

$$\left\lvert\frac{\partial\bar u^{y}_{k-1}}{\partial\bar u^{x}_{k-1}}\right\rvert=\frac{p_{(\omega,\ell)^{y}_{k-1}}(\mathbf{y}_k)}{p_{(\omega,\ell)^{x}_{k-1}}(\mathbf{x}_k)}\left\lvert\frac{\partial\omega^{y}_{k-1}}{\partial\omega^{x}_{k-1}}\right\rvert\qquad\text{（6.17）}$$

$$\left\lvert\frac{\partial\bar u^{y}_{k}}{\partial\bar u^{x}_{k}}\right\rvert=\frac{p_{(\omega,\ell)^{y}_{k}}(\mathbf{y}_{k+1})}{p_{(\omega,\ell)^{x}_{k}}(\mathbf{x}_{k+1})}\qquad\text{（6.18）}$$

其中 $p_{(\omega,\ell)^{x}_{k-1}}(\mathbf{x}_k)=p_{\omega^{x}_{k-1}}(\mathbf{x}_k)\cdot p_{\ell^{x}_{k-1}}$ 是「采样 lobe $\ell^x_{k-1}$ 与方向 $\omega^x_{k-1}$」的**立体角测度联合 PDF**（PDF 与 PMF 可依赖其它顶点，如 $\mathbf{x}_{k-2}$）。

**关键观察**（p.33，逐字）：

> "Note that $\omega^x_k=\omega^y_k$ and $\ell^x_{k-1}=\ell^y_{k-1}$ by our reconnection definition (assuming the scene is static). **Although $\omega^x_k=\omega^y_k$, their sampling PDFs are different**, due to different outgoing directions towards the previous path vertices."

即：**方向相同，但「从哪来」不同，所以采样 PDF 不同**——这就是为什么 Eq 6.17/6.18 里的比值不能省。

**slides 给的紧凑形式**（Course S6, p.38，与上面等价，只是把项合起来写）：

$$\left\lvert\frac{\partial T}{\partial\bar u}\right\rvert=\frac{p^y_{k-1}\,G^y_k\,p^y_k}{p^x_{k-1}\,G^x_k\,p^x_k},\qquad G^{\bullet}_k=\frac{\lvert\cos\theta^{\bullet}_k\rvert}{\lVert\mathbf{x}_k-\mathbf{x}^{\bullet}_{k-1}\rVert^2}$$

> ✅ **已与文本对读核对（2026-12-08）**：这一段在 `doc04` 的抽取文本里**是完整的**，Eq 6.15 在 `doc04.txt:3179`、6.16 在 `:3201`、6.17 在 `:3266`、6.18 在 `:3281`，与本手册的写法**逐项一致**（含"$\mathbf{x}_k=\mathbf{y}_k$ 是光顶点时丢掉第二项"那句）。之前"抽取严重错行、搜不到可用文本"的判断是因为用错了关键字（这几页含大量公式，抽出来是纯符号）。
>
> 仍然建议对这段写代码时**不要只看公式**：Eq 6.17/6.18 的分子分母各是"新/旧接收点"的量，`doc04` 的抽取把上下标打散，直接读容易把 $y$ 与 $x$ 对调。核对办法见《移位映射》§9.1 的"互逆积必须为 1"。

**光顶点 / NEE 的特例（2026-12-11 补，很容易错）**：当 $\mathbf{x}_k=\mathbf{y}_k$ 是**光顶点**、且最后一段是 **NEE 采样**时，Eq 6.16 的第二项 $\partial\bar u^y_k/\partial\bar u^x_k$ 被丢掉（$\mathbf{x}_{k+1}$ 不存在）；剩下的 Eq 6.17 中，光采样 PDF 要换成**立体角测度**（脚注 8）：

$$p^y_{\omega}(\mathbf{y}_k)=p_A\frac{r_y^2}{\cos\theta^y_k},\qquad p^x_{\omega}(\mathbf{x}_k)=p_A\frac{r_x^2}{\cos\theta^x_k}$$

同一个光源点 ⇒ 面积 PDF $p_A$ 相同。与 Eq 6.15 相乘：

$$\frac{p^y_\omega}{p^x_\omega}\left|\frac{\partial\omega^y_{k-1}}{\partial\omega^x_{k-1}}\right|=\frac{r_y^2\cos\theta^x_k}{r_x^2\cos\theta^y_k}\cdot\frac{\cos\theta^y_k}{\cos\theta^x_k}\frac{r_x^2}{r_y^2}=1$$

所以 **NEE 光源点的净 $J=1$**；这正是“面积测度下同一个光源点的 $\mathrm{d}A$ 不变”。三条注意：

- 这个 1 只在**面积测度**下成立：target 要含 $G=\cos\theta_{rec}\cos\theta_k/r^2$、`pSource` 要是 $p_A$（或 `pLightSa` 转面积）；若 target/`pSource` 仍用立体角，则 $J$ 是 Eq 52，不是 1。
- 最后一段是 **BSDF 命中光源**时，PDF 比是 BSDF PDF 比，**不会**与 Eq 6.15 相消；路径空间 $J=$ Eq 52，PSS 用 Eq 6.17。
- $\mathbf{x}_k=\mathbf{y}_k$ 是光顶点时，$F(Y)$ 用脚注 10 的 reduced terms：$\beta\cdot m_t(\omega^y_{k-1})\cdot f_{s,\omega^y_{k-1}}(\mathbf{y}_k)/p_{\omega^y_{k-1}}(\mathbf{y}_k)\cdot L$，$L=L_e$。

### 9.8 MIS 权重选择

> **两条 GI 阶段用血换来的落地约束，写 PT 之前必须知道**（详见《工程落地指南》§8.2 与《落地方案》§5）：
> 1. **canonical 分支必须与 `m_j` 落在同一个 `y = Y_c` 上**：Eq 38 的 `m_c` 要写成
>    `1/C + (1/C)Σ_j p̂(Y_c)/(p̂(Y_c)+(C−1)p̂_{←j}(Y_c))`，每一项都要用**邻居接收点 + canonical 路径**重算；
>    用 `1 − Σ_j m_j(Y_j)` 会在"邻居无效"时把份额塞给 canonical，本仓库实测 k=1/2/3 偏差 +23.7/+42.5/+53.9%（修复后 ≤0.15%）。
> 2. **canonical 的那条 `p̂_{←j}(Y_c)` 也要过可见性 `V`**：漏了它，被挡的移位仍给正目标值、把份额从 `m_c` 里扣走，
>    而它自己的 `w_j` 是 0 ⇒ 那块能量无人认领（本仓库 veach-ajar $k=4$：全图能量 −0.83%，影响 37.4% 的有效像素）。
> 3. **时间复用同样适用**：canonical 的 `m_c` 必须含**逆移位**项 `p̂_prev(Y_c)`，即
>    `m_c = p̂_cur(Y_c)/(p̂_cur(Y_c)+c·p̂_prev(Y_c))`；用 `m_c = 1−m_prev` 只在
>    `p̂_prev(Y_c)/p̂_cur(Y_c)=p̂_prev(Y_p)/p̂_cur(Y_p)` 时精确（自像素静态夹具恰好如此）。
>    公式见 §10.3（p.19 的"Requires shifting the current frame's sample to the previous frame"），完整推导见 §4.4 的求值点警告。

**ReSTIR PT 的实际选择**（GRIS §8.3, p.15）：

- **空间复用**：防御版 pairwise MIS（Eq. 38）；
- **时间复用**（实时版）：generalized Talbot MIS（Eq. 36）；
- 两者都用 $\lvert R\rvert=1$。

**为什么是 pairwise 而不是 balance heuristic**（Course Notes §7.1.3 + GRIS §9.1）：

- balance heuristic 要求每个候选评估 $M$ 个目标函数 → $O(M^2)$，而 $\hat p$ 在 ReSTIR PT 里是一次完整的 BSDF×几何×可见性求值，常数不小；
- pairwise 把 $M$ 元平衡启发式拆成 $M-1$ 个「canonical vs 第 $i$ 个」的二元平衡，每个 $m_i$ 只需要 $\hat p(y)$ 与 $\hat p_{\leftarrow i}(y)$ → $O(M)$，且**单位分解依然成立**（所以无偏）；
- 实测（GRIS §9.1, p.16）：**pairwise MIS 达到同样方差比 generalized Talbot 便宜 6–7×**；
- Course Notes 的结论（p.40，逐字）："ReSTIR PT [4] observes the **$O(M)$ pairwise MIS gives comparable convergence behavior as the $O(M^2)$ balance heuristic** and adopts the **defensive form as the default choice for spatial resampling in GRIS**."

**为什么时间复用用 Talbot 而空间用 pairwise**【推断】：

- 时间复用的候选只有 2 个（自己 + 上一帧），$O(M^2)=4$ 次求值，pairwise 的复杂度优势用不上；而 Talbot 形式在这种情况下**逐像素更准**（它是真正的 balance heuristic），方差更低。
- 空间复用有 1 + 3 或 1 + 6 个候选，且每个 $\hat p_{\leftarrow}$ 需要一次逆 shift（贵），pairwise 的 $O(M)$ 才划算。
- 这一条是【推断】：原文只说「用了哪个」，没说「为什么分开用」。

**Course Notes Algorithm 7（Defensive Pairwise MIS）里的一个坑**（p.41）：

```text
12      for j ← 1 to M; j ≠ c do                   // Σ_{j≠c} ...
13          m_den ← m_num + (c_tot − c_c) · pHatFrom(j, y)
```

第 13 行字面意思是**每次循环都重算** `m_den`。此处判断这是伪代码排版从简，**实际实现应累加**（`m_den += …`），并以 GRIS 论文的算法为准。**待确认**——但由于「重算」会得到错误结果（丢掉除最后一项外的所有项），实现时必须按累加写。

#> **实现层已知偏差（2026-12-11，别把它当 Eq38 公式问题）**：本仓库 spatial k>0 的 +0.83/+1.57/+2.46%（k=1/2/4；T1 后 k=4 +1.98%）在候选 `w_j` 输入 oracle 全过后，剩余在支撑/记账（`m_c=1` 占 98.78%）。决定停止追；默认 `spatialNeighbors=0`，参考用 k=0；详见 `IMPLEMENTATION.md` T11。**不要为这 2% 改 Eq38 主公式。**

### 9.8.1 两条本仓库反复踩过的错（2026-12-10 立此存照）

> 这两条不是"论文里的一句话"，是**同一类 bug 在本仓库出现过多次**。写任何 `m_i` 之前先默念一遍。

**错误 1：把 `Σ_j m_j(y) = 1` 当成"不同样本的 m 加起来等于 1"。**

`Σ_j m_j(y)=1`（Eq 20）的前提是**同一个 y**：同一个样本 y 可能由多个策略生成，这些策略的 MIS 权重在 y 上单位分解。
时空复用时，每个候选是在**自己的样本 `Y_i`** 上求 `m_i`；把 `m_j(Y_j)` 跨不同 y 相加，**没有理由等于 1**。

| 写法 | 对不对 | 说明 |
|---|---|---|
| `m_c = 1 − Σ_{j≠c} m_j(Y_j)` | ❌ | 右端是不同 y 上的值；无效邻居的份额会被 canonical 吞掉 |
| `m_c = m_c(Y_c)`，其中 `p̂_←j(Y_c)` 逐个另算 | ✅ | Eq 38 / Alg 7 的原意 |
| `Σ_i m_i(y) = 1`（固定 y） | ✅ | 这是恒等式本身，别拿它去跨 y 用 |

本仓库证据（空间版）：GI2 用 `1−Σ_j m_j(Y_j)` 时 k=1/2/3 偏差 **+23.7/+42.5/+53.9%**，改成 `m_c(Y_c)` 后 **≤0.15%**。
判据：按"有效邻居数" `q_c` 分组，`E[m_c]` 应满足 `1/C + q_c/C²`；`1−Σ` 不满足。

**错误 2：`p̂_←` 的求值域或 Jacobian 方向写反。**

$$\hat p_{\leftarrow i}(y)=\hat p_i\big(T_i^{-1}(y)\big)\cdot\left|\frac{\partial T_i^{-1}(y)}{\partial y}\right|$$

读法（三句话）：

1. **先回原像素的域**：`x_i = T_i^{-1}(y)`，在原域求 `p̂_i(x_i)`；**不是**在当前域求 `p̂_i(y)`。
2. **再乘"当前 → 原像素"这个逆映射的 Jacobian 行列式**；等价写法是 `p̂_i(x_i) / |∂T_i/∂x_i|`（正向 J 在分母），两种写法只能选一种，不能混。
3. 逆映射不存在（shift 不可逆/失败）⇒ `p̂_←=0`，该候选 `w=0`，**不跳过** merge。

三种常见写错：

- 用了正向 `|∂T_i/∂x|` 却放在分子（方向反了）；
- 把 `p̂_cur(y)` 当 `p̂_i(x_i)`（忘了回原域）；
- 重连段只乘了 `cos` 比或只乘了 `d²` 比，漏了另一半（Eq 52 是**交叉配对**：分子 `cos^y·d_base²`、分母 `cos^x·d_cur²`）。

**一句话记忆**：`Σm=1` 是"同一个 y 的不同策略"，`p̂_←` 是"同一个样本换到原域再乘逆 J"。

**scope（2026-12-10 补）**：`p̂_←i(y)` 与 `p̂_cur(y)` 只有在**源域接收点是同一个世界点**时才相等。
正确的静态时间重投影（包括相机运动、静态几何）满足这一点 ⇒ `p̂_prev(y_c)=p̂_cur(y_c)`、`m_c=1/(1+c)`，
旧的 `1−m_prev` **精确**。此时用 `REPROJ_OFFSET`（只平移源像素，`temporal.slang:247`）制造出来的差异属于
**跨像素/空间**复用，**不是**时间复用的证据。D1 的可观测范围是：跨像素、遮挡/去遮挡、动态几何。

### 9.9 有偏/无偏两个版本的实现差异

| 维度 | 无偏版 | 有偏版（可接受的近似） | 差异的实现代价 |
|---|---|---|---|
| 重连顶点的散射 | 用真实 BSDF（任意 lobe） | 假设 Lambertian（ReSTIR GI 式） | 省 1–2 次 BSDF 求值 |
| 空间复用的 $\hat p$ | 含 $V$ | 不含 $V$ | 每候选省 1 条阴影线 |
| 时间复用的 MIS | 需要**能在上一帧求值的移位映射** | 用当前帧 BVH / 忽略可见性 | 省掉上一帧 AS 与一次遍历 |
| 时间累积 | 离线关时间复用 | 实时 M-cap | — |
| 估计式 | 显式均值（Eq 47） | 亮度复用（Eq 46） | 省色度重算 |

GRIS 自己的立场（§8, p.14）："We have two prototypes, targeting **unbiased** real-time and offline light transport, though neither is performance optimized. This contrasts with Ouyang et al. [2021], a **biased** optimized precursor." 并且脚注 12：

> "Ouyang et al. [2021] explain some key sources of bias such as **assuming Lambertian scattering at reconnection vertices**; **following our GRIS theory removes all bias**."

**实践建议**（【推断】）：先做**无偏 + 纯重连**（最慢但最可信），再开 hybrid shift、再开近似。每一步都对着 ground truth 平均到收敛——这是 Course Notes §9 第 1 条纪律。

### 9.10 逐 pass 伪代码

下面这份流程的**结构性内容**（pass 顺序、字段、判据、MIS 选择）全部来自 GRIS §6.3 / §7 / §8 + Course Notes §6；**具体控制流细节**（例如 rc 顶点选择放在 pass 的哪一步）带【推断】标记。

```text
每帧 t，每像素 i：

===== Pass 1: Initial candidates（canonical sample）=====
 1  为像素 i 生成 1 棵 path tree（path tracer，NEE + BSDF 采样）
 2  用 RIS 从树里挑一条路径 X_i（不同长度 m_i=1；同长度 NEE/BSDF 二选一）
 3  p̂(X_i) = 灰度路径贡献 |f_i(X_i)|（含可见性）
 4  W_X = 1/p_source(X_i)              // 路径空间测度；改用 PSS 记账时 W_X = 1/p_U = 1（两套测度不能混，见 §9.3 末）
 5  初始化 reservoir:
      M = 1 ; W = W_X ; F = f_i(X_i)
      pathFlags = { 路径长度, 采样技术, rcVertexId }
      initRandomSeed = 主命中点 x̄1 的随机状态
      rcVertex* = 该路径上"第一个满足 Eq 6.8/6.9 的 (x_j, x_{j+1})"的信息
      rcVertexCachedValues = 重连 Jacobian 需要的各项 + 光源采样 PDF
      J = p_{ω^x_{k-1}}(x_k)·|cosθ^x_k|/||x_k-x_{k-1}||²·p_{ω^x_k}(x_{k+1})   // 缓存

===== Pass 2: 可见性门控（可选，见 §10.7）=====
 6  对 r.Y 打 shadow ray；被遮挡则 W ← 0     // 只清 W，不清 c

===== Pass 3: Temporal reuse（仅实时版；MIS = Eq 36）=====
 7  用 motion vector 找上一帧对应像素的 reservoir r_prev
 8  把 r_prev 的路径用 temporal shift 双射地搬到当前帧
      - 搬不动（不可逆 / 顶点不存在）→ 该候选 w = 0
 9  对每个候选求 m_i(y)：generalized Talbot MIS（Eq 36），|R| = 1
10  w_i = m_i * p̂(y) * W_i * |∂T_i/∂X_i|
11  合并进当前 reservoir；c = min(c_cap, c_prev + c_cur)
12  W = w_sum / p̂(Y)                    // Eq 22（注意没有 1/M）

===== Pass 4: Spatial reuse（1 轮，3 个邻居，20 px 半径）=====
13  选 3 个随机邻居 j（只看 G-buffer；绝不看邻居 reservoir 里的样本/权重）
14  对每个邻居：
      a. 从 y_1（像素 i 的首次命中）开始，用 random replay 逐顶点构造 offset path
      b. 在候选重连顶点 k 处检查：
           - 距离：||x_k - x_{k-1}|| >= d_min  且  ||x_k - y_{k-1}|| >= d_min   （Eq 6.8/6.10）
           - 粗糙度：min(α_{x_{k-1}}(ℓ_{k-1}), α_{y_{k-1}}(ℓ'_{k-1}), α_{x_k}(ℓ_k)) >= α_min （Eq 6.7/6.11）
           - 多 lobe 顶点取 argmax_ℓ α(ℓ)；NEE 顶点若任一 lobe 够粗即算"粗"；光源顶点恒"粗"
           - 断言：不存在 k' < k 同时满足上述条件（否则双射破坏 → 失败）
           - 全部通过 → reconnection: y_{k+1} = x_{k+1}，并拷贝 lobe 索引 ℓ_k
             否则     → random replay: 用 base path 的随机数重追 y_{k+1}
           - 若移位不可逆 → 返回 undefined，该候选 w = 0（不是跳过）
      c. 计算 Jacobian：PSS 下 = 重连那一步的局部 Jacobian（Eq 6.16–6.18）；
         random replay 部分恒等；不可用 PSS 时按 Eq 52（重连）/ Eq 53（replay）逐顶点连乘
      d. 计算 m_i(y)：防御版 pairwise MIS（Eq 38），|R| = 1
      e. 计算 w_i = m_i * p̂(y) * W_i * |∂T_i/∂X_i|
15  用 WRS 流式合并所有候选（Chao 1982）：
      w_sum += w_i ; c += c_i
      以概率 w_i / w_sum 替换当前存留样本
16  c = min(c, c_cap) ; W = w_sum / p̂(Y)

===== Pass 5: Shade =====
17  out[i] = F(Y) * W_Y
      // F(Y) = β · m_t(ω^y_k) · f_{s,ω^y_{k-1}}(y_k)/p_{ω^y_{k-1}}(y_k)
      //        · f_{s,ω^y_k}(y_{k+1})/p_{ω^y_k}(y_{k+1}) · L
      // （y_k 自己是光顶点时去掉第二个分式，用 m_t(ω^y_{k-1})）
18  写回 reservoir（双缓冲），供下一帧

===== 离线版本 =====
 - Pass 3 关闭（不做时间复用）
 - Pass 1 采 32 条初始路径做初始 RIS
 - Pass 4 做 3 轮空间复用，每轮 6 个邻居，10 px 半径（低差异序列选点）
 - 逐帧独立，最后对 T 帧求显式均值（Eq 47）
```

**重连后的路径贡献 $F(Y)$**（p.33，逐字）：

> "the reconnected PSS path contribution can be evaluated as
> $$F(Y)=\hat p(Y)=\beta\cdot m_t(\omega^y_k)\,\frac{f_{s,\omega^y_{k-1}}(\mathbf{y}_k)}{p_{\omega^y_{k-1}}(\mathbf{y}_k)}\cdot\frac{f_{s,\omega^y_k}(\mathbf{y}_{k+1})}{p_{\omega^y_k}(\mathbf{y}_{k+1})}\cdot L$$
> where $m_t(\omega^y_k)$ is the MIS weight for sampling $\omega^y_k$ using technique $t$ ($t\in\{0,1\}$ indicates BSDF or NEE, inferred from the lobe index). $m_t(\omega^y_k)=1$ if $\mathbf{y}_{k+1}$ is not a light vertex, and is the traditional light sampling MIS weight otherwise."

$\mathbf{y}_k$ 自己是光顶点时的简化式（脚注 10）：

$$F(Y)=\beta\cdot m_t(\omega^y_{k-1})\,\frac{f_{s,\omega^y_{k-1}}(\mathbf{y}_k)}{p_{\omega^y_{k-1}}(\mathbf{y}_k)}\cdot L$$

**$\beta$ 是什么**：offset 子路径 $[\mathbf{y}_2,\dots,\mathbf{y}_{k-1}]$ 的吞吐率（throughput），由 $\xi_1$ 重放得到。这是 PSS 记账的核心：**前缀用「$f/p$ 连乘」随走随算，后缀只算两个顶点**，所以存储与路径长度无关。

**判据不是“场景静态/动态”，而是“suffix 在 base 与 offset 之间是否还是同一组世界点、同一份辐射”**：

- **spatial（同帧邻居）**：suffix 就是当前帧的，**永远直接复用** $(\omega_k,L_k)$，即使场景是动画的；
- **temporal（静态场景，或 suffix 落在静态物体上）**：世界点不变 ⇒ 直接复用；
- **temporal（动态场景，suffix 在移动实例上）**：suffix 跨帧会动，$L_k$ 是旧配置 ⇒ 用 $\xi_2$/`rcVertexRandomSeed` **replay** suffix（或有 per-instance transform 时做 transform），不能直接拷。

存 $(\omega_k, L_k)$：$\omega_k$ = $\mathbf{x}_k\to\mathbf{x}_{k+1}$ 的方向，$L_k$ = **整个 suffix** 到达 $\mathbf{x}_k$ 的入射辐亮度。hybrid 便宜是因为只有前缀在 replay，后缀在“不变”时是拷贝。当前实现只给 D=3 存了最后一段的 `Le`，D≥4 看起来"不能复用"；把 $L_k$ 存全即可——**T2 是存储限制，不是理论限制**。`DYNAMIC`/`ξ2` 只约束 temporal，不要让它改 spatial 的行为。

**随机数用途汇总**：

| 随机数 | 用途 | 出处 |
|---|---|---|
| `initRandomSeed` | 从主命中点重放整条 base path | GRIS Alg. 1 |
| `rcVertexRandomSeed` | 在重连顶点处重放后续路径（跨帧动态：suffix 在移动实例上） | GRIS Alg. 1 |
| $\xi_1$ | 生成 offset 子路径 $[\mathbf{y}_2..\mathbf{y}_{k-1}]$ | Course Notes Alg. 6 / p.33 |
| $\xi_2$ | **跨帧且 suffix 会动**时生成 $\mathbf{y}_{k+1}$ 之后的路径（同帧/静态不用） | Course Notes Alg. 6 / p.45 |
| reservoir 替换判定 | $w_i/w_{sum}$ | Alg. 2 第 6 行 |
| 邻居选择 | 3 个随机邻居（20 px 半径） | GRIS §8.3 |

### 9.11 需要的场景数据

GRIS **没有**给 G-buffer 字段清单，只给了 reservoir 字段（Alg. 1）和一句「reconnection 需要评估 offset path 到重连顶点的可见性、以及朝向 base path 下一顶点的 BSDF」。下面按需要的量反推（【推断】）：

| 用途 | 需要的数据 | 依据 |
|---|---|---|
| 相机射线 / 像素对应 | 深度、法线（或直接重算） | 【推断】 |
| 时间复用的像素对应 | **motion vector**（或前后帧相机矩阵） | GRIS §6.3："Pixel correspondences may be identified via motion vectors" |
| 重连判定 | 重连顶点的 **instance id + primitive index + 重心坐标**（重算位置/法线/UV/BSDF） | Alg. 1 的 `rcVertexInstanceID/PrimitiveIndex/Barycentrics` |
| 重连 Jacobian | $\lVert\mathbf{x}_{k}-\mathbf{x}_{k-1}\rVert^2$、$\lVert\mathbf{x}_{k}-\mathbf{y}_{k-1}\rVert^2$、$\cos\theta_k^x,\cos\theta_k^y$、光源采样 PDF | Eq 6.15–6.18；`rcVertexWi`、`rcVertexRadiance`、`rcVertexCachedValues` |
| random replay | 主命中点随机种子 + 重连顶点随机种子（第二个仅跨帧动态） | Alg. 1 的两个 seed |
| lobe-specific 连通性 | 每顶点的「被选中 lobe 索引」与粗糙度 | GRIS §7.5–7.6，Eq 6.12 的标签 |
| MIS | 需要能对上帧/邻居的路径**双射地**求值（$\hat p_{\leftarrow i}$ 用 $T^{-1}$） | §5.6、Eq 35、App. B |

**结论【推断】**：ReSTIR PT 的 G-buffer 需求并不比 ReSTIR GI 多很多，真正的成本在 **reservoir 里那套重连顶点信息（88 B/路径）**与 **为了求 MIS 而必须能反向求值的移位映射**。

---

## 10 工程优化

优化的评价标准只有一个（Course Notes p.37）：**sampling efficiency**——把样本成本与质量合成一个数。优化分两类：**sampler optimization**（换邻居、换 MIS 形式）与 **low-level optimization**（缓存、发散、kernel 拆分）。

**一个常被忽略的前提**（Course Notes p.37，逐字）：

> "An easily overlooked, but important point is that **combining estimators with MIS is not guaranteed to improve sampling quality**. Generally, combining BSDF and light samples is almost always a win, so it is easy to forget this point. But when reusing neighbor pixel samples, it is **fairly easy to select neighbors that are horrible estimators** for your current pixel."

例子是 Fig. 7.1 的海葵：邻居法线可能几乎相反，"The set of paths that contribute to both these neighbors is largely empty… **such reuse typically increases noise**."

### 10.1 采样器优化：随机数怎么给

资料里**能确认**的三条（其余属于资料未覆盖，见附录 F）：

1. **random replay 复用 base path 的随机数**——不是「类似」而是**逐位相同**："Random replay **copies the base path's random numbers at each bounce** to re-trace the next bounce with the method used by the base path."（GRIS §7.2；等价表述见 Course Notes p.30）这是 hybrid shift 的**定义性要求**：PSS 下两者共用同一随机数序列，Jacobian 才恒为 1。
2. **邻居用低差异序列（low-discrepancy sequence）选点**（ReSTIR 2020 §5, p.148:9；GRIS §8.3 的离线配置同样用它）。
3. **tile 内均匀选光源**：$1/N$，$N$ 为 tile 内光源数（Course Notes p.44，见 §10.4）。

**资料里没有的**（不要编）：① 分层采样（stratification）在 ReSTIR 里的具体配方；② 蓝噪声（blue noise）的使用；③ 每像素随机序列的初始化/推进策略（如 Sobol / PCG / hash 的选择与偏移）。Course Notes §7 讲的是「省 MIS 求值」与「缓存」，**不是采样图案**。这三项属于实现者自选，参考资料之外。

**【推断】可用的自检**：随机数质量在 ReSTIR 里的症状很特殊——**相关性**（相邻像素用同一序列）会表现为低频斑块，且**不会被加样本消除**。测试方式：把随机种子按像素坐标 hash（而非线性递增），看斑块是否消失。

### 10.2 贡献 MIS 与 pairwise MIS：怎么省、代价是什么

**贡献 MIS（Course Notes §7.1.2, p.38–39）的核心结论**：**只对「被选中的样本」求 MIS 权重，仍然无偏**。

设 $M$-样本 GRIS，重选权重 $w_i=m_i(T_i(X_i))\hat p(T_i(X_i))W_i\lvert\partial T_i/\partial X_i\rvert$，选中索引 $s$，则（Course Notes Eq 7.1，**已看图核对：没有 $1/M$**）：

$$W_Y=\left[\frac{c_s(Y)}{m_s(Y)}\right]\cdot\frac{1}{\hat p(Y)}\sum_{j=1}^{M}w_j$$

只要（Eq 7.2）$\sum_{i:\,y\in T_i(\mathrm{supp}X_i)}c_i(y)=1$。

> "Each $m_i$ can pretty much be an arbitrary function as long as it guarantees that $w_i>0$ iff $X_i\in\mathcal{D}(T_i)$ and $\hat p(Y_\cdot)>0$. **If $m_i$ satisfies the same equation (Equation 7.2) as $c_i$, it is a proper resampling MIS weight and cancels $c_i$**, yielding the familiar unbiased contribution weight equation."

Bitterli et al. 的选择：$m_i=1/M$（常数），$c_i$ 用广义 balance heuristic。"Since $c_i$ is **not** in $w_i$ and only $c_s$ needs to be evaluated, **the cost is reduced to $O(M)$**."

**代价**（p.39，逐字）：

> "Although debiasing with only contribution MIS weights performs reasonably well in direct lighting, it can **add excessive noise** to a selected sample's contribution if the difference between domains is large, which is **especially noticeable in participating media**. In addition, **convergence of sample distribution to the target PDF can only be achieved with proper resampling MIS weights $m_i$**."

即：**$O(M)$ 的无偏 ≠ 有用的无偏**。分布不收敛意味着噪声不随时间变好。

**pairwise MIS（Course Notes §7.1.3, p.39–41）**：把 $M$ 元平衡启发式拆成 $M-1$ 个二元平衡。原始形式（Eq 7.3）：

$$m_i(x)=\frac{1}{M-1}\frac{p_i(x)}{p_i(x)+p_c(x)}\ (i\neq c),\qquad m_c(x)=\frac{1}{M-1}\sum_{j\neq c}\frac{p_c(x)}{p_j(x)+p_c(x)}$$

**问题**：给 canonical 的权重过大——若所有技术相同（$p_i=p_j$），$m_c$ 会是其它的 $M-1$ 倍。**修正**（Eq 7.4）：把 $p_c$ 的系数改成 $p_c/(M-1)$：

$$m_i(x)=\frac{1}{M-1}\frac{p_i(x)}{p_i(x)+p_c(x)/(M-1)}\ (i\neq c),\qquad m_c(x)=\frac{1}{M-1}\sum_{j\neq c}\frac{p_c(x)/(M-1)}{p_j(x)+p_c(x)/(M-1)}$$

**用 $\hat p$ 作代理**（Eq 7.5，形式同上）；**防御形式**（Eq 7.6，加 1 保护 canonical）：

$$m_i(x)=\frac{1}{M}\frac{\hat p_i(x)}{\hat p_i(x)+\hat p_c(x)/(M-1)}\ (i\neq c),\qquad m_c(x)=\frac{1}{M}\Big(1+\sum_{j\neq c}\frac{\hat p_c(x)/(M-1)}{\hat p_j(x)+\hat p_c(x)/(M-1)}\Big)$$

> **公式来源（2026-12-10 校对）**：Eq 7.3 取自 Course Notes 印刷 p.39（PDF 46）原图，Eq 7.4/7.5/7.6 取自 p.40（PDF 47）原图。
> 之前这里把 `1/(M−1)`、`1/M` 的位置写错了（漏掉外层系数、把 `p̂_c/(M−1)` 挪到分母），照旧式实现会得到不满足
> $\sum_i m_i=1$ 的权重。Eq 7.7/7.8（带 confidence 与 shift）见原图 p.40；其 defensive 版就是 ReSTIR PT 实际用的空间 MIS。

带 confidence 与 shift 的形式（Eq 7.7/7.8）用 $c_i$ 替代 $M$、用 $\hat p_{\leftarrow i}$ 替代 $\hat p_i$。

> **落地注意（本仓库 2026-12-08 实测，最易错的一处）**：上面所有 $m_i(y)$、$m_c(y)$ 的自变量是
> **同一个 $y$**。但按 Eq 7 的 $w_i=m_i(T_i(X_i))\,\hat p(T_i(X_i))\,W_i\,|\partial T_i/\partial X_i|$，
> 序列实现里每个候选只在自己的样本 $Y_i$ 上求值，所以第一遍只拿到 $m_i(Y_i)$；$m_c$ 要的是 $m_c(Y_c)$，
> 必须把每个邻居的 $\hat p_{\leftarrow j}(Y_c)=\hat p_j(T_j^{-1}(Y_c))/|J_j^{*}|$ **另算一遍**（仍是 $O(M)$，
> 用邻居的接收点 + canonical 的辐射亮度，$J_j^{*}$ 在 canonical 的样本点上求），**且这条移位同样要过
> 可见性 $V(x_{1j},x_{2c})$**（见本节上方引的 "On Visibility"：不加 $V$ 会让 $\hat p$ 的支撑大于样本的支撑）。
> 若图省事用 $1-\sum_j m_j(Y_j)$ 当 $m_c$，Eq 7.2 的 $\sum_i m_i=1$ 在被混用后失效：无效邻居的那一份
> 被 canonical 吞掉，偏差 $\propto(1-F_C)\,k^2/(k+1)^2$——本仓库实测 k=1/2/3 = **+23.7/+42.5/+53.9%**，
> 改成"同一 $y$"后降到 **≤0.15%**。

**实现差异（Course S7 p.18，很适合直接抄）**：

```text
Balance Heuristic MIS                       Pairwise MIS
For i from 1 to M:                          For i from 2 to M:
    For j from 1 to M:                          Shift pixel i's sample to current domain
        Shift pixel i's sample to j's domain    Compute MIS weight for i (m_i)
        Accumulate MIS weight for i             Update Reservoir with pixel i
        Update Reservoir with pixel i's sample  Shift current sample to pixel i's domain
                                                Accumulate MIS weight for canonical (m_1)
                                                Update reservoir with the canonical sample
```

三点差异：① 双层循环 → 单层；② shift 方向从「把候选 $i$ 送到每个 $j$」改为「把 $i$ 送到当前域」+「把当前样本送到 $i$ 的域」（一次反向 shift 为了算 $\hat p_i$ 在 canonical 样本上的值）；③ 最后单独把 canonical 样本更新进 reservoir。

**实测对比**（Course S7 p.16，ReSTIR DI）：`Constant+Debias` **28.0 ms** vs `Pairwise` **27.8 ms**——**几乎同价，但 pairwise 无偏且质量更好**。所以「pairwise 很贵」是误解；它的价值在无偏 + 质量，不在省时间。

### 10.3 故意有偏的 MIS 权重：生产级偷懒的代价

动机（Course Notes §7.1.4, p.41）：balance heuristic 需要 $p_i(X_j)$ 与 $p_j(X_i)$（**在别人的像素上重算我的样本**）。

> "Very concretely, if our samples $X$ are rays or paths, reevaluating them at a neighbor requires **tracing new rays**!"

时间复用更糟：

> "then $p_j(X_i)$ requires taking candidate $X_i$, generated during the current frame $i$, and reevaluating its path using **the previous frame's data**. This includes using the **prior frame BVH** ray acceleration structure, which is obviously unappealing."

**偏差方向的判据**（p.42，P16 号 pitfall，原文三条）：

| 近似 | 后果 |
|---|---|
| $\tilde p_j(X_i)>p_j(X_i)$ | 降低 $m_i(X_i)$ → **变暗** |
| $\tilde p_j(X_i)=p_j(X_i)$ | 无偏 |
| $\tilde p_j(X_i)<p_j(X_i)$ | 提高 $m_i(X_i)$ → **变亮** |

> "approximations $\tilde p_j$ are not limited to always be greater than or less than the correct probability density. For some $X_i$, $\tilde p_j>p_j$ and for others $\tilde p_j<p_j$. This can cause **both darkening and brightening biases** in different parts the image."

**最值得警惕的具体情形**（p.42）：假设 $p_j(X_i)=0$（「本帧生成的样本不可能在上一帧被选中」）。

> "This is clearly not (always) true, especially in static scenes. **Some such samples were likely selected last frame and forwarded via spatiotemporal reuse to the current frame.** Because of this simplistic assumption, **these samples are over-represented in our sample pool; this means we overcount, giving a brightening bias.**"

其他可选项（p.42）：用**当前帧 BVH** 代替上一帧 BVH；假设 $p_j(X_i)=0$；用上一帧数据重算但**假设可见性不变**。

**什么时候可以接受**（Course S7 p.19 的总结）：

> "- Use **current frame's BVH** in place of the previous frame's BVH → might add darkening or brightening bias
> - **Ignore visibility test** → adds slight darkening bias
> - **Bias can be analyzed**
> - **Lower camera/scene animation speed: less bias**"

即：**偏差可分析、且随动画速度下降**。所以这类近似适合做**带开关的性能选项**，不适合做默认。

时间复用的近似 MIS 公式（Course S7 p.19）：

$$\text{MIS weight of the current sample}=\frac{c_{cur}\hat p_{cur}(X_{cur})}{c_{cur}\hat p_{cur}(X_{cur})+c_{prev}\hat p_{prev}(X_{cur})}$$

红色下划线的重点是分母第二项：**"Requires shifting the current frame's sample to the previous frame"**。

### 10.4 样本平铺（sample tiling）

**问题**（Course Notes §7.2.1, p.43）：

> "Our Amusement Park has **over 3 million emissive triangles** and just picking random light candidates took **up to 25 milliseconds**, without any fancy spatiotemporal reuse!"

**根因**：

> "as lighting complexity increased, so did our memory access costs. Essentially, we were **thrashing our memory caches**. Each random light sample selected a light residing in a **different cache line**."

**算术**（p.44）："In a 1920×1080 image, we have around **2 million pixels**. If each pixel selects one light (via ReSTIR) to shade, we **at most use two thirds of the lights** for shading each frame!"——这顺带说明「每帧只用一部分光源」本身不丢光，因为跨帧复用。

**三级想法**：

1. 轮换子集：每帧只用 $1/4$ 光源，"if frames alternate which 1/4 of the lights are sampled, over time we could pick from any light. And because ReSTIR reuses samples spatiotemporally, **very important lights selected two or three frames ago can still impact lighting this frame**."
2. 但 $1/1000$ 就 "not obviously still useful"。
3. 关键一步：**只在屏幕小块内考虑**——"if only considering sampling for a small image region, say a **16×16 pixel tile**? If each pixel in that tile selected a random light via ReSTIR, that tile needs **at most 256 unique lights**. Perhaps we could pick that set of samples from a **subset of 1024 or 2048 scene lights**?"

**算法（p.44，原文三步）**：

1. 每帧生成若干光源子集 $S$，每个是全体光源的随机采样；**选光源时沿用原本的 PDF $p$**（如按强度）；
2. 每个屏幕 tile（如 **8×8 或 16×16** 像素）选一个本帧的子集 $S_i$；
3. tile 内每个像素从 $S_i$ 里选所需候选，**在 tile 内均匀**（每个 $1/N$）。

**参数与开销**（p.44）：

> "Usually, generating **128 light subsets each containing 1024 light samples** is sufficient across a wide variety of scenes … However, for simple scenes with few lights (i.e., **$\ll128{,}000$**) the overhead of building these tiles (**under 0.1 ms**) may overwhelm any caching benefits."

**理论定位**（p.44–45，重要）：

> "It turns out that this **precomputed sample tiling is a degenerate form of resampled importance sampling** … where the **target function of this RIS step is $p$**." 并且 "This degenerate sample tiling is a way of using RIS to reorganize sampling to be more cache coherent. **This is an extremely powerful idea, and can be used in more complex sampling scenarios than direct lighting.**"

课程 slides 的版本（Course S8 p.28–35）把同一件事讲成 **light subsets**：每帧预选随机子集、像素簇共用同一子集、"**Artifacts disappear after spatiotemporal reuse**"、"**With up to 50× lower cost for candidate selection**"。

> ⚠️ **视觉后果**：tiling 会在**单帧**产生明显的方块状 artifact（Course S8 p.34 就是这么示范的），依赖时空复用把它洗掉。**如果你关掉复用做对比测试，tiling 必须同时关掉**，否则你会误判「关掉复用后画质崩了」的原因。

### 10.5 多种解析光源类型

问题（Course Notes §7.2.2, p.45）：sphere / quad / cylinder / triangle / envmap / line / point / spot / mesh 各有采样代码，"If each pixel selects a different analytic type to sample, you likely inject both **execution divergence** and **cache thrashing** into the per-pixel sampling code."（同一个 warp 里三种不同类型 → 串行）

解法：

> "By first creating **buffers of presampled locations on each type of emissive**, and then feeding these buffers as input to the **sample tiling** in Section 7.2.1, this execution divergence can be moved **out of the inner loop**."

即：每帧一次**相干地**做昂贵的 per-primitive 采样，然后内层循环只对「结构相同的点光源」采样。

**分层 RIS 的推广**（Course S8 p.37–38）：把「先选光源类型（三角/球/胶囊）→ 再选具体光源 → 再选光源上的点」做成**级联 RIS**，每一级都是 $O(1)$ 的蓄水池更新，且每级只碰一小块连贯内存。原文的 key observation：

> "- **Each step is another iteration of RIS**
> - **RIS can hide memory divergence (improving caching)**
> - **RIS can hide execution divergence (e.g., different light samplers)**"

代价：每级都要维护 $M$、$W$，MIS 权重需要跨级组合。【推断】对 ReSTIR PT 而言，第一级（路径长度/lobe 选择）已经天然是级联结构，可以把光源类型选择并进初始候选的 RIS 里。

### 10.6 混合 shift 的加速与耗时

**症状**（Course Notes §7.2.3, p.45）：

> "A naive implementation directly following Algorithm 7 usually results in **inflated shader time**."

两个原因：

1. "A shader that contains multiple complex procedures that are dependent on each other or have a nested structure often **very high register usage**, lowering the **warp occupancy**, and potentially causes **register spilling** to inflate memory cost."
2. "Having **large execution divergence** across threads can lower the effective computation throughput. **A small percentage of pixels having path tracing work can be as expensive as all pixels doing path tracing.**"

**两个优化**（p.45–46）：

1. **拆 kernel**："have a dedicated **random replay kernel** that only does path tracing and a dedicated **reconnection kernel** that performs BSDF re-evaluation and visibility ray tests."
2. **stream compaction**："map threads only to non-empty ray tracing tasks … performing path tracing in a compact way avoids having idle threads running within the warp doing nothing."

**收益与代价**（p.46，数字）：

> "because the RIS step happens after the complete evaluation of the target function $\hat p$, **intermediate results of random replay (containing partial path throughput) need to be written to global memory** at the end of the random replay shader and read from global memory in the reconnection shader. But the additional memory overhead is usually small compared to overall reduced shader time. **Using the Veach Ajar scene for example, with the first optimization, we have observed about 40% reduction in shader time related to spatiotemporal resampling. The second optimization further reduces 40% of shader time on top of the first optimization.**"

**关于「把 ms 数字列出来」这件事，必须诚实**：

- GRIS **没有**给逐 pass 的耗时分解。它能给的只有端到端数字（§9, p.15 起，RTX 3090 @1920×1080）：Fig. 6 的 reconnection **5 ms** / hybrid **12 ms**（1 spp，Cornell Box 光滑盒），以及 Fig. 15 的等时对比（见附录 C）。
- Course Notes **也没有**给 pass 级分解，只有 `40%`/`40%` 这两个相对数字与 p.46 的「额外内存开销通常很小」。
- slides 给的端到端数字（RTX 4090）：PT 4 spp **10.5 ms** vs ReSTIR PT 1 spp **9.4 ms**；PT 1 path/px **3 ms** vs ReSTIR PT **10 ms**（浴室）；**2 ms** vs **9 ms**（珠宝）；另有 15 / 26 / 17 ms 三个场景（17 ms 那次注明 `Cost due to heavy texture reads in path tracing`）。

**所以「逐 pass 分解」这一项是资料空缺，需要自己 profile**（待确认，见附录 F）。

### 10.7 底层优化清单

**低层优化目标（Course Notes §7.2, p.42–43，原文 11 条）**：

- 最小化每像素 shadow ray 数（Bitterli 等的原始目标，面向百万光源场景）
- 最小化路径追踪数量
- 最大化样本复用（路径贵，尽量多复用）
- **最小化最终着色的相关性，让降噪器表现更好**
- 最大化并行与流式复用（如用 WRS）
- 最小化中间缓冲大小（如 reservoir size）
- 最小化内存带宽
- 最小化 execution divergence（warp 内活跃线程数最大）
- 最小化 memory divergence（避免 cache thrash）
- **最小化帧时间**："ReSTIR benefits significantly from temporal reuse, so overall quality may improve by **reducing the quality gained per-frame** if you can instead reuse across frames much more quickly."
- 其他传统目标（如寄存器用量）

**ReSTIR 为什么「反缓存」**（Course S8 p.4–5）：

> "- We **randomly pick lights**, **randomly combine neighbors**, **randomly shoot rays**
> - Essentially, **ReSTIR aims for peak incoherence**
> - We had **high memory divergence and high execution divergence**"

> "It is easy to get a **32× slowdown** by serializing threads in a warp — With just **five `if` statements using random predicates**"

**但 ReSTIR 也能改善缓存**（Course S8 p.16–20）：

> "In fact, ReSTIR can **improve cache coherency!**" 原因是 "**ReSTIR focuses samples; outputs typically more coherent than inputs**" 且 "**Important lights / paths tend to change relatively slowly (coherently)**".

实测（Course S8 p.13）：5 个场景 × 5 档候选数（32/16/8/4/2），`Arcade`/`Bistro` 命中 L1 全部 < 1.5 ms；`Subway`/`Emerald Square` 命中 L2，2–4 ms；`Amusement Park` 完全错过 L2，最高约 **13 ms**，标注 **"25× or more difference in cost!!"**。

**按光追边界拆 kernel**（Course S8 p.40–43）：ReSTIR 的执行序列是

```text
[Pick candidates][Reweight][Select one][Trace ray(s)][Lookup neighbors][Reweight][Select one][Trace ray(s)][Shade]
```

"**Boundaries with ray tracing are super important!**" 三条理由：BVH 遍历会扰动缓存；在这些边界排序线程（或加间接）有成本；硬件相关行为「sometimes unexpected ways」。结论：**先把 kernel 按光追边界拆开**（`generateSamples` / `visibility` / `temporal` / `spatial` / `shade` 各自 dispatch），即使不是最优；"splitting kernels here is often beneficial, to start, even if not optimal"。

**可见性复用：整份资料里唯一的红字警告**（Course S8 p.45）：

> "**\*\* Warning: Very tricky; the easiest way to get unknown error is visibility reuse"

> "Why is this tricky? — **Any visibility reuse introduces bias**"
> 
> "**Best approach:** — **Only reuse visibility if bias can not feed forward to future frames** — I.e., **visibility "reused" for one frame, then discarded**"
> 
> "These results come from [Wyman & Panteleev 2021] — Using **"decoupled shading"** — **One completely new ray** used to generate future reservoirs — **Up to two visibility tests reused, but only when shading this frame's pixels**"

> ⚠️ **易错点 (c)：可见性只能做门控，不能写回历史。**
> 代价对比很诱人（Course S8 p.45–46 演示 `2 / 1.75 / 1.5 / 1.25 / 1` rays per pixel，p.46 明确标 "Can reuse **spatial** neighbor visibility in exchange for **fading contact shadows**"——橙色箭头正指着接触阴影消失处），但**一旦把复用来的可见性写进 reservoir / 历史缓冲，偏差就沿时间累积**，症状是「接触阴影逐渐消失」。
> 原话是 "the easiest way to get unknown error"，因为这类偏差**没有任何单帧异常**，只在长时间观察时才明显。
> **纪律**：调试期永远用真实可见性；把可见性复用做成**最后一步、带开关、只在本帧着色时临时用、用完即丢**。

**内存布局与 warp 并行**：资料给的原则就是上面 11 条；具体到「$w_{sum}$ 该放 SoA 还是 AoS」「reservoir 该不该按 tile 分块」等，**13 份资料都没有给方案**（待确认）。

---

## 11 落地经验

### 11.1 集成中实际遇到的问题

**先说一件必须澄清的事**：Course Notes §8「Experiences in game integration」**只有一段指路文字**（p.47）：

> "Please see **Pawel and Giovanni's slides** from SIGGRAPH 2023, available on our course webpage, which discuss some of their key experiences and take-aways from integrating ReSTIR into CD Project Red's **Cyberpunk 2077** as part of its RT Overdrive Mode and recent Phantom Liberty expansion."

**13 份资料里没有任何 Cyberpunk 集成的技术细节**（那部分幻灯片不在本目录内）。所以本节改为：把散落在 Course Notes §7/§9、GRIS 附录 B、ReSTIR GI §6.1、Course S8 里的**踩坑记录**按「现象 → 原因 → 解法」重排。这才是这些资料的真正价值。

| # | 现象 | 原因 | 解法 | 出处 |
|---|---|---|---|---|
| 1 | 画面整体变暗，阴影边界/树/高光处最明显 | 候选分布不同却用 $1/M$；$\sum m_i<1$ | 换广义 balance heuristic / pairwise | Course Notes §4.3 p.18、§7.1.4 p.41–42 |
| 2 | 复用后**更噪**（海葵例子） | 邻居法线相反，贡献路径集合近乎空 | 用法线/深度/材质拒绝；接受「复用不是白拿」 | Course Notes §7.1 p.37 + Fig. 7.1 |
| 3 | 地板/墙根出现亮带 | Jacobian 漏乘或方向装反 | 补 $\lvert T'\rvert$；用 $i\to i$ 自检（$\lvert T'\rvert=1$） | §5.1.2 p.23、Tip 5.1 p.22 |
| 4 | 阴影慢慢消失（接触阴影） | 复用了邻居可见性并写回历史 | 只在当前帧着色时用，用完即丢 | Course S8 p.45–47 |
| 5 | 画面「冻结」在几秒前的解 | $c$ 指数增长，新样本相对权重指数衰减 | $c\leftarrow\min(c,c_{cap})$，从 20 起 | §4.4 p.19 |
| 6 | 换分辨率/换场景后整体偏亮或偏暗 | 用近似 $\tilde p_j(X_i)$ 算 MIS，方向不一致 | 先无偏验证，再逐项替换并量化 | Course Notes §7.1.4 p.41–42 |
| 7 | 动态场景里物体移动后局部亮暗错 | 时间复用用当前帧 BVH 评估上一帧 $\hat p$ | 存上一帧 AS，或做显式跨帧 shift | Course Notes §4.3 p.19、§7.1.4 p.42 |
| 8 | 接触处发黑 / 缺间接光 | shift 质量差（重连段太短、连到镜面顶点） | hybrid shift 的 distance/roughness 条件 | Course S6 p.15–23、Course Notes §6.6 p.30–31 |
| 9 | 荧光点（firefly） | Jacobian 无界、$\hat p\to0$、距离条件缺失 | 距离条件；$\hat p\approx f$ 且含可见性 | Course Notes §6.5 p.30、GRIS §5.4 p.9 |
| 10 | 新暴露像素极噪 | 屏幕空间表示 + 空间蓄水池不吃空间蓄水池 | 低样本数时允许吃邻居 spatial 蓄水池 | ReSTIR GI §4.3 p.7 |
| 11 | 降噪器拖影/振铃 | ReSTIR 输出是相关样本，SVGF 假设独立 | 限制 $c_{cap}$、限制复用轮数；不要指望降噪器修偏差 | ReSTIR GI §6.1、Course Notes p.43 |
| 12 | 单个 NaN 扩散到全屏 | 空样本 MIS 权重未置 0 / $w_{sum}=0$ 除法 | `m_i(∅)=0`；出口判空 | Tip 3.14 p.14、Alg. 2/3 |
| 13 | 世界空间网格共享 reservoir 后出现无法归因的偏差 | 「reservoir 只在点上有效」，网格化复用会放大相关性 | 用屏幕空间 sample tiling，不要用世界网格 | Course Notes §9 p.48、§7.2 p.43 |
| 14 | 出图很慢，但候选数并不多 | 缓存未命中（光源列表、env map 太大） | 光源子集 / env map LoD / 拆 kernel | Course S8 p.21–43 |
| 15 | 加了复用反而收敛更慢（离线） | 时间复用引入跨帧相关 | 离线关闭时间复用，逐帧独立 + 显式均值 | GRIS §6.5 p.12 |

### 11.2 上手建议（Course Notes §9；p.48–49，共 9 条）

1. **"Start with a simple ground-truth Monte Carlo path tracer."** "No need to have fancy importance sampling, but it needs to **run in the same code, on the same scenes** where you plan to use ReSTIR. You do not want to spend months debugging … only to discover, at the very end, that it is **biased in some unacceptable way**. (This has happened.) **You want to discover this bias when you introduce it. Compare to ground truth. Frequently.**"
2. **"Start simple, with basic RIS."** "Talbot's basic RIS is fairly straightforward to implement without bias. … If RIS will not converge to ground truth, neither will your experiments with spatiotemporal reuse."
3. **"Think about rendering bias."** "Most real-time engineers without an offline rendering background never worry about bias… Now, we have all concluded that **managing bias is super important, even in game. With spatiotemporal sample reuse, bias spreads around the screen extremely quickly. And with multi-bounce paths, it shows up in extremely odd ways. Your art director may disapprove.**"
4. **"Spatial reuse alone is easier to debug; combining with temporal reuse gives better quality."** "Spatial reuse should give clearly visible improvement. **But move on quickly after validating that spatial reuse works correctly, since interleaving spatial and temporal reuse improves quality much more significantly than spatial reuse alone.**"
5. **"Don't try to get too clever too fast."** "If you grab RTXDI, there are a ton of options. **Checkerboarding, sample permutations, boiling suppression**, etc. **Many were never intended to be unbiased, and options may not have been tested in all permutations.**"
6. **"Basic ReSTIR gives you probability distributions at a point. Generally, a reservoir is not valid over, say, an entire voxel."** "You can store and use reservoirs that way, but it is **very difficult to avoid adding bias** (and magnifying correlations within the voxel)."
7. **"Reuse visibility very carefully."** "An original appeal of ReSTIR was the ability to reduce ray budgets by reusing visibility samples. **Visibility reuse also causes many problematic biases people have great difficulty debugging. (Arguably, it causes most difficult-to-debug biases.)** Consider **always using visibility in your target functions and MIS weights until you have validated your code works with full visibility. Only then accelerate your algorithm by incrementally starting to reuse ray queries.**"

§9 的第 8、9 条（p.49）：

> "ReSTIR accelerates in multiple ways. One is by **amortizing sample costs across pixels. This benefit remains, even when not reusing visibility.**"

> "**Think a bit about ReSTIR as subsampling the integration domain.** If doing environment lighting using a light probe, an obvious way to gain performance is to **coarsen the probe texture**. Now, if your integration domain isn't a hemisphere of incident colors, but rather a **high-dimensional path space**, how do you 'coarsen' that domain? **Perhaps you could reuse samples rather than tracing new independent ones all the time?**"

**GRIS 自己的实现检查清单**（把上面所有约束翻成「你写代码时必须确认的事」）：

1. 每个候选的 $W$ 是否满足 $\mathbb{E}[W\mid X]=1/p_X(X)$？（Eq. 9）
2. $c_i$ 是否是单位分解？（Eq. 17）—— 重叠区不能重复计入，也不能漏。
3. $m_i\ge0$、$\sum m_i=1$、且 $m_i>0$ 只要 $c_i\neq0$？（Eq. 20 + §S.7.3）
4. $w_i$ 是否有界？（Thm A.4：$w_i\le C_i/\lvert R\rvert$）—— 检查 $\hat p$、$W$、Jacobian 是否可能无界（§5.4 四条坑）。
5. 每帧是否至少产生 1 个 canonical 样本？（Def 5.2）
6. $M$ 是否被 cap 住？（§6.4，实时 $M_c=20$）
7. $\hat p$ 是否对 $f$ 合理（$f\le C_f\hat p$）？（Def 5.1）—— 否则 firefly 爆掉，界失效。
8. 移位映射是否双射 / 不可逆时是否返回 undefined？（GRIS §7.1）
9. MIS 是否用到了 $T^{-1}$？（Eq. 35）
10. Jacobian 的方向是否与换元方向一致？（Eq. 52/53/54）
11. 时间复用是否**评估了前后两帧**的路径？（App. B）
12. 离线是否关掉了时间复用并用显式均值？（Eq. 47）

---

## 12 给 FzbRenderer 的行动指南

> **⚠️ 整章属于【推断】/【建议】。** 本章**不是**任何论文的结论，而是把前面 11 章的内容映射到本仓库的 Vulkan + Slang 实现上。所有参数、结构、顺序都是**起点**，必须自己量测后调整。凡与前面章节冲突，**以前面章节为准**。

### 12.1 数据结构建议（C++ / Slang 共享）

**【推断】** 建议先用「正确但大」的版本，跑通再压缩。依据 GRIS Alg. 1（88 B）与 Course Notes Alg. 6 的字段集：

```cpp
// ReSTIRPTShaderio.h —— 建议初版（92 B 字段 + 4 B 尾部补齐 = 96 B；本仓库是标量布局，见下）
struct ReservoirPT {
    float  M;                 // confidence weight（沿用 GRIS/Alg.1 的命名，注释写明不是样本数）
    float  W;                 // unbiased contribution weight
    float3 F;                 // cached integrand（灰度路径贡献或完整 RGB）
    uint   pathFlags;         // [0:7]=路径长度  [8:15]=采样技术  [16:31]=rcVertexId
    uint   initRandomSeed;    // 主命中点随机状态
    uint   rcVertexRandomSeed;
    uint   rcInstanceID;
    uint   rcPrimitiveIndex;
    float2 rcBarycentrics;
    float3 rcWi;              // 指向 base path 下一顶点的方向
    float3 rcRadiance;        // 来自下一顶点的入射辐亮度
    float4 rcCachedValues;    // x: |cosθ^x|, y: |cosθ^y|, z: 光源采样 PDF, w: J
    uint   _pad;              // 补齐到 8 B 的倍数
};
```

**对齐：本仓库不是 std430。** `src/common/Application/Application.cpp:231-234` 给 Slang 编译器强制加了 `GLSLForceScalarLayout = 1`，所以：

- `float3` 就是 **12 B、4 B 对齐**，**没有** std430 的 16 B 对齐；`float2` 是 8 B、4 B 对齐。上面那个结构体按字段顺序就是 92 B，没有隐式空洞。
- **不要**为了"满足 std430"手动补 padding。补出来的字节 Slang 侧不存在，会导致 C++ 与 Slang 的偏移表分叉——症状是"参数怎么调都没反应"或"画面随机错位"，极难查。
- 真正该做的是：shader 侧沿用现有的 `ScalarDataLayout` 写法，C++ 侧用 **`static_assert(offsetof(...) == N)` 逐字段钉死**。本仓库 `ReSTIR_GI2Shaderio.h:335-419` 有 30 多行这样的断言，照抄那个格式。
- `AGENTS.md` 里"注意 std430 / vec3 对齐"这句话与现行编译选项不符，按本节为准（那里是上一轮遗留的说法）。

**路径历史上限**：资料里**没有**给。**【推断】** 建议把 max path length 作为**采样参数**（path tracer 的 depth 上限，实时 5–11，见 GRIS Fig. 15 的 max length 列），**不要**在 reservoir 里存长度以外的历史。理由：hybrid shift 的设计目标就是「只存一个重连顶点 + 种子」，见 §9.2。

### 12.2 pass 与时序

**【推断】** 最小可行管线（每一步都能单独出图对比）：

| # | Dispatch | 读 | 写 | 备注 |
|---|---|---|---|---|
| 1 | `gbuffer` | 场景 AS | pos/normal/uv/matId/motion | 也可用现成的 `PathTracing` 渲染器 |
| 2 | `initialCandidates` | G-buffer、光源采样器、AS | reservoirA | 1 棵树，RIS 挑 1 条 |
| 3 | `temporalPass`（开关名 `temporalReuse`） | reservoirA、prevReservoir | reservoirB | 读上一帧的双缓冲 |
| 4 | `spatialReuse` | reservoirB、邻居 reservoirB | reservoirC | 需要双缓冲或用「读 B 写 C」 |
| 5 | `shade` | reservoirC | HDR color | `f(Y)·W` |
| 6 | `denoise`（可选） | HDR + G-buffer | 最终图 | SVGF 等 |

**双缓冲策略**：

- **时间复用与空间复用之间必须换 buffer**，否则同一 dispatch 内的读写竞态（§5.1 的警告）。
- 空间复用内部如果做多轮，**每轮都要额外一份缓冲**（或用「原地 + 随机顺序」接受轻微偏差——**这是有偏的**【推断】）。
- ReSTIR GI 的实测代价（1080p）：3 个 buffer × 48 B ≈ **475 MB**，每帧 **570 MB 读 + 285 MB 写**（ReSTIR GI §5, p.8）。ReSTIR PT 的 88 B 版本在最坏情况下会是这个数字的 1.8 倍——**【推断】** 1080p 下约 800–900 MB 量级，**必须在第一版就考虑压缩或按需分配**。

### 12.3 参数速查表

| 参数 | 建议初值 | 出处 / 依据 |
|---|---|---|
| 实时：初始路径树 | **1** | GRIS §8.3, p.15 |
| 实时：空间复用轮数 | **1** | 同上 |
| 实时：邻居数 | **3** | 同上 |
| 实时：邻居半径 | **20 px** | 同上 |
| 实时：$M_c$（$c_{cap}$） | **20** | 同上；Course Notes p.19 说 5–30、从 20 起 |
| 离线：初始路径树 | 32 | GRIS §8.3 |
| 离线：空间复用轮数 / 邻居数 / 半径 | 3 / 6 / 10 px | 同上 |
| $\lvert R\rvert$ | **1** | 同上（"For both, $\lvert R\rvert=1$"） |
| 粗糙度阈值（per-lobe GGX） | **0.2** | GRIS §8.3（"generally works well"） |
| 距离阈值 $d_{\min}$ | **场景尺寸的 1%–5%** | GRIS §8.3（"scene scale affects…"，需按场景调） |
| 空间 MIS | defensive pairwise（Eq. 38） | GRIS §8.3 |
| 时间 MIS | generalized Talbot（Eq. 36） | GRIS §8.3 |
| max path length | 实时 5–11（按场景） | GRIS Fig. 15 的 max length 列 |
| 法线阈值（拒绝邻居） | 25° | ReSTIR 2020 §5 / ReSTIR GI §4.3 |
| 深度阈值 | ReSTIR 2020：相对深度 **10%**；ReSTIR GI：归一化深度 **0.05** | 两篇**不是同一个量**，不要混 |
| 光源候选数（DI 部分） | 32 | ReSTIR 2020 §5 |
| 环境图候选占比 | 25% | 同上 |

> **没有任何资料给出**：$d_{\min}$ 的绝对值、$\alpha_{\min}$ 的绝对值（只有 0.2 这个 GGX roughness 建议值）、空间复用轮数与 $c_{cap}$ 的最优组合、超长路径的裁剪策略。这些是**经验值/待调**。

### 12.4 调试与验证

**【推断】** 按「便宜的测试在前」排序：

| # | 测试 | 判据 | 依据 |
|---|---|---|---|
| 1 | **RIS 白盒**：固定种子，比较 `f(X)W` 与同批候选的普通 MC 估计 | 逐位/浮点精度相等 | Course Notes Eq 3.10（Tip 3.10） |
| 2 | **Alg.1 vs Alg.2 等价**：同种子下 RIS 与蓄水池版本结果一致 | 逐位相同 | Tip 3.10 的更强检验 |
| 3 | **$i\to i$ 恒等 shift**：把像素自己的样本 shift 回自己 | $f$ 不变、$\lvert T'\rvert=1$、lobe 序列逐位相同 | Tip 5.1, p.22 |
| 4 | **关掉复用的对照**：只保留 initial candidates | 与 PT 参考图在**均值**上一致（噪声大但无偏） | §11.2 第 1–2 条 |
| 5 | **收敛测试**：静止场景累积 N 帧求均值 | 与 ground truth 的误差随 N 下降（不是趋于常数） | GRIS §6.5 |
| 6 | **偏差方向测试**：只开空间复用 / 只开时间复用 / 都开 | 三者均值一致；若只开空间偏暗，查 $c_i$ 与 $\hat p_{\leftarrow}$ | §6.5、§10.3 |
| 7 | **逐 pass 可视化**：$c$、$w_{sum}$、$\lvert R\rvert$、shift 成功率的热图 | $c$ 满屏 ≈ $c_{cap}$ 说明 cap 生效；shift 成功率过低说明阈值太严 | 【推断】 |
| 8 | **残差监测**：$\mathrm{Var}[w_{sum}]$ 的空间分布 | 应随复用轮数下降；不降说明归一化因子没在收敛（GRIS Thm 1） | GRIS Eq. 30 |

**关于「怎么判断估计器有没有偏」**，最可靠的办法仍是**同一场景、同一代码的 ground truth 路径追踪器**（§11.2 第 1 条），而不是任何单帧指标。**MAPE 比 MSE 更抗 firefly**（GRIS 脚注 13, p.18）："more resistant to occasional fireflies in sample-reuse algorithms"，这也是 GRIS 用 MAPE 做主指标的原因。

### 12.5 常见错误结果 → 排查方向

| 现象 | 优先排查（按可能性排序） |
|---|---|
| **全黑** | ① reservoir 为空却没做判空；② $\hat p(Y)=0$ 导致 `W=inf/NaN` 被 clamp 成 0；③ 初始候选的路径长度与 max depth 冲突；④ 光源采样返回无效点 |
| **整体过亮** | ① $1/M$ 用了两次（$m_i$ 里一次 + $W$ 里又一次）；② $c_i$ 单位分解的和 $>1$（重叠区重复计入）；③ Jacobian 方向装反（该除的乘了）；④ 同时用了 NEE 与 BSDF 候选却仍取 $m_i=1$ |
| **整体过暗** | ① 缺 canonical 样本（支撑集不覆盖）；② $1/M$ 用在了「不同分布」的候选上（$\lvert Z\rvert/M<1$）；③ shift 失败被当成「跳过」而不是「权重 0」，导致 MIS 分母少算；④ 光源 PDF 没换算到面积/立体角同一测度 |
| **能量丢失（局部发黑）** | ① shift 成功率过低（距离/粗糙度阈值太严）；② 重连段太短导致几何项奇异被 clamp；③ $\hat p$ 不含可见性 + 可见性门控把有效样本清零 |
| **接触阴影慢慢消失** | **复用可见性并写回历史**（易错点 c）。立刻关掉可见性复用验证 |
| **闪烁 / 低频斑块** | ① 邻居选择用了确定性图案；② 每像素随机序列相关；③ sample tiling 的 tile 边界在动；④ $c$ 未 clamp |
| **条纹 / 亮暗带（沿几何边缘）** | Jacobian 漏乘或方向错（尤其重连段长度剧烈变化处） |
| **荧光点** | ① Jacobian 无界（缺距离条件）；② $\hat p\propto f$ 但 $f$ 有 delta 成分；③ $W$ 未做数值保护 |
| **画面「冻结」** | $c$ 指数增长未 clamp |
| **半边黑 / 半球判定错** | 法线朝向；$\hat p_j(y)=0$ 的判定用了错误法线 |
| **NaN 扩散全屏** | 空样本 MIS 权重未置 0；$w_{sum}=0$ 时除法；`sqrt`/`log` 定义域 |

---

## 附录 A 符号总表

以 GRIS Table 1（p.3）为准，补充 Course Notes p.54 与 ReSTIR 两篇的记号。

| 符号 | 含义 | 首次出现 |
|---|---|---|
| $x,y$ | 函数的一般输入 | GRIS Table 1 |
| $\bar x$、$\mathbf{x}_i$ | 一条路径；路径上第 $i$ 个顶点（$\mathbf{x}_0$ 在相机，$\mathbf{x}_1$ 首次命中） | GRIS Table 1 |
| $\Omega_i$ | 第 $i$ 个候选样本的来源积分域 | GRIS Table 1 |
| $\Omega$ | 目标像素的积分域 | GRIS Table 1 |
| $\bar\Omega_D$ | 长度为 $D$ 的扩展路径空间（含 lobe 标签） | GRIS Eq. 50–51 |
| $X_i$ | 输入候选样本 | GRIS Table 1 |
| $Y$ | 被 RIS 选中的样本（$Y=X_s$ 或 $Y=T_s(X_s)$） | GRIS Table 1 |
| $M,N$ | 输入样本数 / 输出样本数 | GRIS Table 1 |
| $p_X(\cdot)$、$p(\cdot)$ | 随机变量 $X$ 在某点的概率密度（简写） | GRIS Table 1 |
| $\hat p(\cdot)$ | **未归一化**目标分布（ReSTIR 里常取 $f$ 或 $f$ 的廉价代理） | GRIS Table 1 |
| $\bar p(\cdot)$ | 归一化目标 PDF，$\bar p=\hat p/\lVert\hat p\rVert_1$ | GRIS Table 1 |
| $f(\cdot)$ | 被积函数（路径贡献） | GRIS Table 1 |
| $g_i(\cdot)$ | 域 $\Omega_i$ 上对 $f$ 的贡献函数（Eq. 13） | GRIS Table 1 |
| $W_i$ | 无偏贡献权重（unbiased contribution weight） | GRIS Def. 4.1 |
| $W_Y$ | 输出样本的无偏贡献权重（reservoir 里存的 `W`） | GRIS Eq. 18/22 |
| $w_i$ | 重采样权重（resampling weight），决定「选谁」 | GRIS Eq. 7 |
| $c_i$ | 贡献 MIS 权重（contribution MIS） | GRIS Eq. 13/17 |
| $m_i$ | 重采样 MIS 权重（resampling MIS，**GRIS 新引入**） | GRIS Eq. 19/20 |
| $m_t(\cdot)$ | 光源采样技术的 MIS 权重（$t\in\{0,1\}$：BSDF / NEE） | Course Notes Eq 6.13 |
| $T_i(\cdot)$ | 移位映射（shift mapping） | GRIS Def. 4.2 |
| $\mathcal{D}(T_i)$、$\mathcal{I}(T_i)$ | 移位映射的定义域子集 / 像 | GRIS Def. 4.2 |
| $\left\lvert\partial T_i/\partial x\right\rvert$ | 移位映射的 Jacobian 行列式（取绝对值） | GRIS §4.3 |
| $\hat p_{\leftarrow i}(\cdot)$ | "$\hat p$ from $i$"：$\hat p_i(T_i^{-1}(y))\lvert\partial T_i^{-1}/\partial y\rvert$ | GRIS Eq. 35 |
| $C_i$、$C$ | 单样本贡献上界 $\hat p_i(X_i)W_i\le C_i$；统一上界 $C=\sup_iC_i$ | GRIS Thm A.4 / §5.7 |
| $C_f$ | $\hat p$ 对 $f$ 的合理常数（$f\le C_f\hat p$） | GRIS Def. 5.1 |
| $R$、$\lvert R\rvert$ | canonical 样本索引集及其个数 | GRIS Def. 5.2 |
| $\gamma$ | canonical 比例下界 $\lvert R\rvert/M\ge\gamma$ | GRIS §5.7 |
| $b_k$ | 相关系数上界（$\rho_{i,i+k}\le b_k$，$b_k\to0$） | GRIS §5.7 |
| $M_c$ / $c_{cap}$ | confidence weight 的上限 | GRIS §6.4 / Course Notes p.19 |
| $d_{\min}$ | 最小重连段长度 | Course Notes Eq 6.6/6.8 |
| $\alpha_{\min}$、$\alpha_{\mathbf{x}}(\ell)$ | 最小粗糙度阈值；顶点 $\mathbf{x}$ 上 lobe $\ell$ 的粗糙度 | Course Notes Eq 6.7/6.9 |
| $\ell_j$、$N_{\mathrm{lobe}}$ | 顶点 $\mathbf{x}_j$ 上被采样 lobe 的索引；场景 lobe 总数（$\ell=N_{\mathrm{lobe}}$ 表示 NEE） | Course Notes Eq 6.12 |
| $\omega^\bullet_{k-1}$、$\bar u^\bullet_{k-1}$ | 从 $\mathbf{x}_{k-1}$ 到 $\mathbf{x}_k$ 的方向；生成该步的随机数 | Course Notes §6.6, p.32 |
| $\xi_1,\xi_2$ | ReSTIR PT reservoir 里的两个 RNG seed | Course Notes Alg. 6 |
| $J$ | 预计算的 base path 一侧 Jacobian 项 | Course Notes p.34 |
| $\beta$ | offset 子路径的吞吐率 | GRIS §8 的 $F(Y)$ 式 |
| $I_i$、$h_i$ | 像素 $i$ 的积分；图像滤波核 | GRIS Eq. 44 |
| $Z(y)$ | 能产出 $y$ 的候选索引集 $\{i\mid p_i(y)>0\}$ | ReSTIR 2020 Eq. 16 |
| $\lVert\cdot\rVert$ | 不带下标时表示 1-范数（脚注 2） | GRIS Table 1 |
| $[\cdot]$ | Iverson 括号 | GRIS §S.7.1 |
| $\mathrm{supp}(\cdot)$ | 支撑集 | Course Notes Def 2.2.1 |

---

## 附录 B 公式速查表

### B.1 GRIS（doc01）

| 编号 | 公式 | 名称 / 用途 | 页 |
|---|---|---|---|
| Eq. 1 | $w_i=\frac1M\hat p(X_i)W_i,\ W_i=\frac{1}{p(X_i)}$ | 基本 RIS 权重 | p.4 |
| Eq. 2 | $W_Y=\frac{1}{\hat p(Y)}\sum_{i=1}^{M}w_i$ | RIS 的 $W_Y$（同域） | p.4 |
| Eq. 6 | $w_i=m_i(X_i)\hat p(X_i)W_i$ | 不同 PDF 的 RIS 权重 | p.5 |
| **Eq. 7** | $w_i=m_i(T_i(X_i))\,\hat p(T_i(X_i))\,W_i\,\lvert\partial T_i/\partial X_i\rvert$ | **重采样权重（核心）** | p.5 |
| **Eq. 8** | $\mathbb{E}[f(X)W]=\int_{\mathrm{supp}(X)}f\,\mathrm{d}x$ | **无偏贡献权重定义（Def. 4.1）** | p.5 |
| **Eq. 9** | $\mathbb{E}[W\mid X]=1/p_X(X)$ | **UCW 的等价刻画（Thm A.1）** | p.6 |
| Eq. 10 | $\mathbb{E}[\frac{g_sW_s}{p_s(s)}]=\sum_i\int g_i\,\mathrm{d}x_i$ | 选择期望展开 | p.6 |
| Eq. 11–12 | $W_Y=\frac1M\frac{\sum_jw_j}{w_s}W_s$ | 基本 RIS 的 $W_Y$ | p.6 |
| **Eq. 13** | $g_i(x)=c_i(y_i)f(y_i)\lvert\partial T_i/\partial x\rvert,\ y_i=T_i(x)$ | **贡献函数** | p.6 |
| **Eq. 15** | $\mathrm{supp}\,Y=\mathrm{supp}\,\hat p\cap\bigcup_iT_i(\mathrm{supp}X_i)$ | **支撑集关系** | p.6 |
| Eq. 16 | $\mathbb{E}[c_s(Y)f(Y)\lvert\frac{\partial T_s}{\partial X_s}\rvert\frac{\sum_jw_j}{w_s}W_s]=\int f$ | 多域无偏性 | p.6 |
| **Eq. 17** | $\sum_{i:\,y\in T_i(\mathrm{supp}X_i)}c_i(y)=1$ | **贡献 MIS 单位分解** | p.7 |
| **Eq. 18** | $W_Y=c_s(Y)W_s\lvert\frac{\partial T_s}{\partial X_s}\rvert\frac{\sum_jw_j}{w_s}$ | **移位后 $W_Y$** | p.7 |
| Eq. 19 | Eq. 7 的**分段形式**（$X_i\notin\mathcal{D}(T_i)$ 时取 0） | 重采样权重（带定义域分支） | p.7 |
| Eq. 20 | $\sum_i m_i(y)=1$ | 重采样 MIS 单位分解 | p.7 |
| Eq. 21 | $W_Y=\frac{c_s(Y)}{m_s(Y)}\frac{1}{\hat p(Y)}\sum_jw_j$ | 一般 $W_Y$ | p.7 |
| **Eq. 22** | $W_Y=\frac{1}{\hat p(Y)}\sum_jw_j$（$c_i=m_i$） | **最终 $W_Y$（无额外 $1/M$）** | p.7 |
| Eq. 23–25 | $\mathrm{Var}[\sum w]\to0$；$\mathbb{E}[\sum w]=\lVert\hat p\rVert$；$W_Y\approx1/\bar p$ | 收敛核心 | p.8 |
| Eq. 26–27 | $f\le C_fp$；$f(X)W_X\le C_f$ | 合理分布（Def. 5.1） | p.8 |
| Eq. 28 | $\mathrm{Var}[fW_Y]\to\mathrm{Var}[f/\bar p]$ | 渐近方差（Thm A.3） | p.8 |
| Eq. 29–30 | $\mathrm{Var}[fW_Y]\le\mathrm{Var}[f/\bar p]+b$；$b=C_f^2\sqrt V(\lVert\hat p\rVert+2\sqrt V)$ | **有限样本方差界（Thm 1）** | p.8 |
| Eq. 31–32 | 全方差分解；等式情形的精确方差 | 方差来源 | p.8 |
| **Eq. 35** | $\hat p_{\leftarrow i}(y)=\hat p_i(T_i^{-1}(y))\lvert\partial T_i^{-1}/\partial y\rvert$ | **反向 shift 的 $\hat p$** | p.9 |
| **Eq. 36** | $m_i(y)=\hat p_{\leftarrow i}/\sum_j\hat p_{\leftarrow j}$ | **Generalized Talbot MIS** | p.9 |
| Eq. 37 | （见 §8.5(ii)） | Uniform pairwise MIS | p.9 |
| **Eq. 38** | （见 §8.5(iii)） | **Defensive pairwise MIS（ReSTIR PT 用）** | p.10 |
| Eq. 39/67 | $w_i\le C_i/\lvert R\rvert$ | 权重上界（Thm A.4） | p.10/p.23 |
| Eq. 41 | $\sum_i\mathrm{Var}[w_i]\le\sum_i\frac14C_i^2/\lvert R\rvert^2$ | Popoviciu 界 | p.10 |
| Eq. 42–43 | $\mathrm{Var}[\sum w]=\sum\mathrm{Var}+2\sum\mathrm{Cov}$；Cov 界 | 相关样本收敛 | p.10 |
| Eq. 44–45 | $I_i=\int_\Omega h_if\,\mathrm{d}\bar x$；$=\int_{\Omega_i}f\,\mathrm{d}\bar x$ | 每像素积分 | p.11 |
| Eq. 46–47 | 亮度复用式；显式均值式 | 离线估计 | p.12 |
| Eq. 48 | $T(\{\mathbf{x}_0,\dots\})=[\mathbf{y}_0,\dots]$ | 通用移位映射 | p.12 |
| Eq. 49–51 | 策略分解 / lobe 扩展路径空间 / 扩展积分 | §7.6（shift 设计，lobe 扩展） | p.14 |
| Eq. 52 | $\left\lvert\frac{\partial\omega_i^y}{\partial\omega_i^x}\right\rvert=\left\lvert\frac{\cos\theta_2^y}{\cos\theta_2^x}\right\rvert\frac{\lVert\mathbf{x}_{i+1}-\mathbf{x}_i\rVert^2}{\lVert\mathbf{x}_{i+1}-\mathbf{y}_i\rVert^2}$（**余弦比带绝对值**；符号另行判定，见 §6.2） | **重连（立体角）Jacobian** | p.15 |
| Eq. 53 | $\lvert\frac{\partial\omega_i^y}{\partial\omega_i^x}\rvert=\frac{p_{\omega_i^x}(\mathbf{x}_{i+1})}{p_{\omega_i^y}(\mathbf{y}_{i+1})}$ | replay（立体角）Jacobian | p.15 |
| Eq. 54 | $\lvert\frac{\partial\bar u_i^y}{\partial\bar u_i^x}\rvert=\frac{p_{\omega_i^y}(\mathbf{y}_{i+1})}{p_{\omega_i^x}(\mathbf{x}_{i+1})}\lvert\frac{\partial\omega_i^y}{\partial\omega_i^x}\rvert$ | **PSS 下 replay Jacobian** | p.15 |
| Eq. 55–61 | Thm A.1 / A.2 | 附录 A | p.22–23 |
| Eq. 62–66 | Thm A.3 | 渐近方差 | p.23 |
| S.19 | $\alpha=M/\lvert R\rvert-1$ | pairwise 参数 | p.2（补充材料） |
| S.39–S.40 | tractable PDF 版 $p_{\leftarrow i}$ / Talbot MIS | §S.1.4 | p.3 |
| S.58 | $w_i\le\frac{1}{\lvert R\rvert}\max_{j\in R}C_j$ | tractable PDF 上界 | p.4 |
| S.69–S.77 | PSS 路径积分 | §S.3 | p.5 |
| S.106 | $\frac{KSL}{SL+\eta(K-1)}$ | 采样效率模型 | p.9 |

### B.2 Course Notes（doc04）

| 编号 | 公式 | 用途 | 页 |
|---|---|---|---|
| 2.3 | $\langle I\rangle=\sum_i\frac1M\frac{f(X_i)}{p_i(X_i)}$ | MC | p.5 |
| 2.5 | $\mathbb{E}[\langle I\rangle]=\int_{\mathrm{supp}(X)}f\,\mathrm{d}x$ | 支撑集匹配 | p.5 |
| 2.6 | $\langle I\rangle=\sum_im_i(X_i)\frac{f(X_i)}{p_i(X_i)}$ | MIS | p.6 |
| 2.7 | $m_i(x)=p_i(x)/\sum_jp_j(x)$ | balance heuristic | p.6 |
| 2.8 | $\langle I\rangle=f(X)W_X$，$\mathbb{E}[W_X\mid X]=1/p(X)$ | UCW | p.7 |
| Def 3.0.1 | $\mathbb{E}[f(X)W_X]=\int_\Omega f\,\mathrm{d}x$ | UCW 定义 | p.8 |
| 3.1 | $w_i=\frac{\hat p(X_i)}{p(X_i)}$，$W_X=\frac{1}{\hat p(X)}(\frac1M\sum_iw_i)$ | 旧写法 | p.9 |
| **3.2** | $w_i=\frac1M\frac{\hat p(X_i)}{p(X_i)}$，$W_X=\frac{1}{\hat p(X)}\sum_iw_i$ | **现代写法** | p.9 |
| 3.5 | $\mathbb{E}[f(X)W_X]=\int_{\mathrm{supp}(X)}f\,\mathrm{d}x$ | RIS 无偏 | p.10 |
| 3.8 | $\mathbb{E}[f(X)W_X]=\int_{\mathrm{supp}(\hat p)}f\,\mathrm{d}x$ | 有 canonical 时 | p.13 |
| 3.9 | $m_i=\frac{p_1}{M_1p_1+M_2p_2}$ | BSDF/NEE MIS | p.13 |
| **3.10** | $f(X)W_X=\sum_im_i(X_i)f(X_i)W_{X_i}$ | **自检恒等式** | p.13 |
| **3.11** | $m_i(x)=\hat p_i(x)/\sum_j\hat p_j(x)$ | **广义 balance heuristic** | p.14 |
| 4.4 | $\hat p=f_s\,G\,V\,L_e$ | 直接光目标函数 | p.18 |
| 4.5/4.6 | $m_i=\hat p_i/\sum_j\hat p_j$；$=\frac{f(x\to\mathbf{x}_{i,1}\to\mathbf{x}_{i,0})}{\sum_jf(\cdots)}$ | 空间 MIS | p.18 |
| **4.7** | $m_i(x)=\frac{c_i\hat p_i(x)}{\sum_jc_j\hat p_j(x)}$ | **带 confidence 的 MIS** | p.19 |
| 5.1 | $T_{i\to j}([\mathbf{x}_{i,0},\mathbf{x}_{i,1},\mathbf{x}_2,\dots])=[\mathbf{x}_{j,0},\mathbf{x}_{j,1},\mathbf{x}_2,\dots]$ | reconnection shift | p.22 |
| **Tip 5.1** | $T_{i\to i}(x)=x$，$f(T_{i\to i}(x))=f(x)$，$\lvert T'_{i\to i}(x)\rvert=1$ | **$i\to i$ 自检** | p.22 |
| 5.2/5.3 | $p_Y(Y)=p_X(X)/\lvert T'(X)\rvert$；$W_Y=W_X\lvert T'(X)\rvert$ | PDF/Jacobian 变换 | p.23 |
| 5.4/5.5 | $W_{X_i}\lvert T_i'\rvert=W_{Y_i}$；$w_i=m_i(Y_i)\hat p(Y_i)W_{Y_i}$ | 跨域权重 | p.24 |
| 5.8 | $p_{Y_i}(y)=p_{X_i}(T_i^{-1}(y))\lvert{T_i^{-1}}'(y)\rvert$ | 逆映射 PDF | p.25 |
| **5.9** | $\hat p_{\leftarrow i}(y)=\hat p_i(T_i^{-1}(y))\lvert{T_i^{-1}}'(y)\rvert$ | **跨域 MIS 核心** | p.25 |
| 5.10–5.12 | 跨域 balance heuristic + 归一性 | §5.3 | p.25 |
| **6.4** | $\bar p_j(T(x))\lvert\partial T/\partial x\rvert\approx\bar p_i(x)$ | **好的 shift 的判据** | p.28 |
| 6.5 | $f_j(T(x))\lvert\partial T/\partial x\rvert\approx f_i(x)$ | 与梯度域渲染同构 | p.29 |
| **6.6 / 6.10** | 6.6：$\min(\lVert\mathbf{x}_k-\mathbf{x}_{k-1}\rVert,\lVert\mathbf{x}_k-\mathbf{y}_{k-1}\rVert)\ge d_{\min}$；6.10：$\lVert\mathbf{x}_k-\mathbf{y}_{k-1}\rVert\ge d_{\min}$ | **距离条件**（6.6 是合并式，6.10 是 offset 侧单侧式） | p.30/p.31 |
| **6.7 / 6.11** | 6.7：$\min(\alpha_{\mathbf{x}_{k-1}},\alpha_{\mathbf{y}_{k-1}},\alpha_{\mathbf{x}_k})\ge\alpha_{\min}$；6.11：$\min(\alpha_{\mathbf{y}_{k-1}}(\ell_{k-1}),\alpha_{\mathbf{x}_k}(\ell_k))\ge\alpha_{\min}$ | **粗糙度条件**（6.11 只含 offset 侧两个顶点） | p.30/p.31 |
| 6.8/6.9 | base path 上取最小 $k\ge2$ 满足两条件 | 重连顶点选择 | p.31 |
| **6.12** | $\bar x=[\mathbf{x}_0,(\mathbf{x}_1,\ell_1),\dots,(\mathbf{x}_{D-1},\ell_{D-1}),\mathbf{x}_D]$ | **扩展路径样本** | p.31 |
| 6.13 | $I=\sum_D\sum_{\bar\ell}\int_{A^D}m_t(x)f_{\bar\ell}(x)\,\mathrm{d}x$ | 带标签路径积分 | p.32 |
| 6.14 | $I=\sum_D\int_{U^D}F(\bar u)\,\mathrm{d}\bar u$ | PSS 积分 | p.32 |
| **6.15** | $\left\lvert\frac{\partial\omega^y_{k-1}}{\partial\omega^x_{k-1}}\right\rvert=\left\lvert\frac{\cos\theta^y_k}{\cos\theta^x_k}\right\rvert\frac{\lVert\mathbf{x}_k-\mathbf{x}_{k-1}\rVert^2}{\lVert\mathbf{x}_k-\mathbf{y}_{k-1}\rVert^2}$（**余弦比带绝对值**；符号另行判定，见 §6.2） | **重连 Jacobian（立体角）** | p.32 |
| **6.16** | $\lvert\frac{\partial\bar u^y}{\partial\bar u^x}\rvert=\lvert\frac{\partial\bar u^y_{k-1}}{\partial\bar u^x_{k-1}}\rvert\cdot\lvert\frac{\partial\bar u^y_k}{\partial\bar u^x_k}\rvert$ | **PSS hybrid Jacobian** | p.33 |
| 6.17/6.18 | 两个因子的 PDF 比 × 立体角 Jacobian | 分解形式 | p.33 |
| — | $F(Y)=\beta m_t(\omega^y_k)\frac{f_{s,\omega^y_{k-1}}(\mathbf{y}_k)}{p_{\omega^y_{k-1}}(\mathbf{y}_k)}\frac{f_{s,\omega^y_k}(\mathbf{y}_{k+1})}{p_{\omega^y_k}(\mathbf{y}_{k+1})}L$ | 重连后贡献 | p.33 |
| — | $J=p_{\omega^x_{k-1}}(\mathbf{x}_k)\frac{\lvert\cos\theta^x_k\rvert}{\lVert\mathbf{x}_k-\mathbf{x}_{k-1}\rVert^2}p_{\omega^x_k}(\mathbf{x}_{k+1})$ | 缓存的 Jacobian 项 | p.34 |
| **7.1/7.2** | $W_Y=[\frac{c_s(Y)}{m_s(Y)}]\frac{1}{\hat p(Y)}\sum_jw_j$（**无 $1/M$**）；$\sum c_i=1$ | 贡献 MIS 版 | p.38 |
| 7.3/7.4 | pairwise 原始 / 修正（$p_c/(M-1)$） | pairwise MIS | p.39–40 |
| 7.5/7.6 | 广义 pairwise（$\hat p$）/ 防御版（+1） | pairwise MIS | p.40 |
| 7.7/7.8 | 带 confidence + shift 的 pairwise | 生产版 | p.40–41 |
| 7.9/7.10 | $m_i(X_i)=\frac{p_i(X_i)}{p_i(X_i)+p_j(X_i)}$ | 两技术对比 | p.41–42 |

### B.3 ReSTIR 2020（doc12）与 ReSTIR GI 2021（doc13）

| 来源 | 编号 | 公式 | 用途 |
|---|---|---|---|
| ReSTIR 2020 | (2) | $f(x)=\rho(x)L_e(x)G(x)V(x)$ | 直接光被积函数 |
| ReSTIR 2020 | (5) | $p(z\mid\mathbf{x})=\frac{w(x_z)}{\sum_iw(x_i)},\ w=\frac{\hat p}{p}$ | RIS 选择概率 |
| ReSTIR 2020 | (6) | $\langle L\rangle_{\mathrm{ris}}^{1,M}=\frac{f(y)}{\hat p(y)}\frac1M\sum_jw(x_j)$ | RIS 估计器 |
| ReSTIR 2020 | (6′) | $W=\frac{w_{sum}}{M\hat p(y)}$ | 概率权重 |
| ReSTIR 2020 | (9)/(10) | $P_{\text{replace}}=\frac{w(x_{m+1})}{\sum_j^{m+1}w(x_j)}$；WRS 不变式 | WRS 正确性 |
| ReSTIR 2020 | (19) | $\mathbb{E}[W]=\frac{1}{p(y)}\frac{\lvert Z(y)\rvert}{M}$ | **偏差定理（变暗）** |
| ReSTIR 2020 | (20)/(21) | $W=\frac{1}{\hat p}[m\sum_iw_i]$；$\mathbb{E}[W]=\frac{1}{p(y)}\sum_{i\in Z}m(x_i)$ | 通用修正 |
| ReSTIR 2020 | (22) | $m(x_z)=\frac{p_z(x_z)}{\sum_ip_i(x_z)}$ | balance heuristic MIS |
| ReSTIR 2020 | Alg. 4 | `s.update(r.y, p̂_q(r.y)·r.W·r.M)`；`s.M=Σr_i.M` | 有偏合并 |
| ReSTIR 2020 | Alg. 6 | 同上，但 $Z=\sum_{i:\hat p_{q_i}(s.y)>0}r_i.M$；`s.W=1/p̂_q(s.y)·(1/Z·s.w_sum)` | 无偏合并 |
| ReSTIR GI | (6)(7)(8) | $\hat L=\frac{f(z)}{\hat p(z)}\frac1M\sum_j\frac{\hat p(y_j)}{p(y_j)}$；$W(z)=\frac{1}{\hat p(z)M}\sum_j\frac{\hat p(y_j)}{p(y_j)}$ | 估计器 |
| ReSTIR GI | (9) | $\hat p=L_o(x_s,-\omega_i)f(\omega_o,\omega_i)\langle\cos\theta_i\rangle$ | 完整目标函数 |
| ReSTIR GI | (10) | $\hat p=L_o(x_s,-\omega_i)$ | 简化目标函数（更稳） |
| ReSTIR GI | (11) | $\lvert J_{q\to r}\rvert=\frac{\lvert\cos\phi_2^r\rvert}{\lvert\cos\phi_2^q\rvert}\frac{\lVert x_1^q-x_2^q\rVert^2}{\lVert x_1^r-x_2^q\rVert^2}$ | **立体角 Jacobian** |
| ReSTIR GI | Alg. 1 | `M_0←M; UPDATE(r.z, p̂·r.W·r.M); M←M_0+r.M` | MERGE |
| ReSTIR GI | Alg. 3 | 时间：`R.W ← R.w/(R.M·p̂(R.z))` | 时间复用 |
| ReSTIR GI | Alg. 4 | `p̂' ← p̂_q(R_n.z)/‖J‖`；遮挡则 0；`Z=Σ_{n:p̂_{qn}>0}R_n.M` | 空间复用 |

---

## 附录 C 数字与结果汇总

### C.1 论文报告的数字

**GRIS 实时主结果（Fig. 15, p.20；RTX 3090 @1920×1080；MAPE 越低越好）**

| 场景 | max len | 各方法 spp | PT(direct+indirect) | PT + ReSTIR DI | PT **Reconnection** | PT **Hybrid** |
|---|---|---|---|---|---|---|
| Bistro Interior | 11 | PT 8 / Recon 2 / Hybrid 1 | 1.0079 @79.8 ms | 0.4808 @78.3 ms | **0.3276** @70.2 ms | **0.2999** @65.9 ms |
| Kitchen | 5 | PT 9 / Recon 3 / Hybrid 1 | 1.1409 @36.6 ms | 0.9576 @33.9 ms | 0.3248 @33.2 ms | 0.3933 @31.4 ms |
| VeachAjar | 9 | PT 9 / Recon 3 / Hybrid 1 | 1.1472 @43.3 ms | 1.1817 @41.4 ms | 0.3192 @45.3 ms | 0.2974 @38.8 ms |
| Zeroday | 5 | PT 7 / Recon 2 / Hybrid 1 | 0.9145 @75.3 ms | 0.8618 @70.9 ms | 0.5332 @68.1 ms | 0.5765 @68.1 ms |
| SanMiguel | 5 | （spp 标注**待确认**） | 0.9404 @74.2 ms | 0.7725 @75.2 ms | 0.5847 @70.6 ms | 0.5451 @55.3 ms |

> **Bistro 行只认 0.3276（reconnection）/ 0.2999（hybrid）**。网络上流传的 0.3070 / 0.3248 属于错配——0.3248 其实是 **Kitchen 行的 reconnection** 值。本表的 MAPE/时间经 400 dpi 逐格核读确认。

**GRIS 其它数字**

| 出处 | 内容 | 数字 |
|---|---|---|
| Fig. 1（p.1） | 等时 80 ms，路径长度 10 | Carousel MAPE：PT **1.63** / ReSTIR GI **0.45** / ReSTIR PT **0.39**；Opera House：**1.28 / 0.39 / 0.33** |
| Fig. 6（p.15） | Cornell Box 光滑盒（roughness 0.15），1 spp | reconnection **5 ms**，hybrid **12 ms** |
| Fig. 12（p.17） | 多 lobe 材质，全 lobe vs 随机 lobe | All Lobes MAPE **0.316** @**51.7 ms**（平均路径长 **2.3**）；Random Lobe **0.297** @**38.7 ms**（**1.3**） |
| Fig. 13（p.18） | glass bunny / San Miguel（仅间接光），等时 | **25 ms** / **60 ms** |
| Fig. 14（p.18） | Kitchen 未裁切，等时 | PT 0.958 / BPR 0.898 / Ours **0.325**，**33 ms** |
| §9.1（p.16） | 固定复用窗口 | pairwise MIS 达到同方差比 generalized Talbot **便宜 6–7×** |
| §9.3（p.18） | vs PT（含 ReSTIR DI） | MAPE 低 **24%–75%** |
| §9.3（p.18） | vs ReSTIR GI（Fig. 1 两场景） | MAPE 低 **16%** |
| §9.3（p.18） | 等 MAPE 加速 | BPR 最高 **2.8×**；ReSTIR PT（recon）**14.4×**；（hybrid）**10×** |
| Fig. 16（p.21） | 离线，等时 **5 s** | VeachAjar：PT 0.1587 / BPR 0.1432 / ReSTIR GI 0.1308 / Recon 0.0925 / Hybrid **0.0706**；Zeroday：PT 0.2320 / BPR 0.2511 / ReSTIR GI 0.4657 / Recon 0.1951 / Hybrid 0.2098 |
| 补充 Fig. 3（p.9） | Kitchen 等时 60 s，dense vs random | Dense MSE 2.45e-7 / MAPE 0.0571；Random MSE 2.37e-7 / MAPE **0.0502** |
| 补充 §S.6 | dense 最优参数 | $S=32$，$K=49$（$7\times7$）近最优 |
| 补充 §S.6.2 | sparse 选定参数 | 离线 10 px / 3 轮 / 6 邻居；实时 20 px / 1 轮 / 3 邻居 |
| §8.3 | 实时参数 | 1 条初始路径、1 轮空间、3 邻居、20 px、$M_c=20$、$\lvert R\rvert=1$ |
| §8.3 | 阈值 | per-lobe GGX roughness ≥ **0.2**；距离 ≥ 场景尺寸 **1%–5%** |
| §8.2 | reservoir 大小 | **88 B/path**（未压缩） |

**ReSTIR 2020（等时间，RMAE，越低越好）**

| 场景 | 发光三角形 | 基线 Talbot | 无偏 | 有偏 |
|---|---|---|---|---|
| Bistro (day) | 20,638 + env | 0.70 @29.8 ms | 0.42 @28.5 ms | **0.26** @24.6 ms |
| Burger Restaurant | 7,517 | 1.11 @16.1 ms | 0.51 @13.0 ms | **0.34** @10.9 ms |
| Subway | 23,452 | 1.16 @20.2 ms | 0.45 @18.8 ms | **0.25** @16.7 ms |
| Zero Day | 10,973 | 0.75 @18.8 ms | 0.56 @15.8 ms | **0.34** @15.2 ms |
| Bistro (night) | 20,638 | Moreau 0.87 @30.6 ms | 0.66 @26.9 ms | **0.39** @23.6 ms |
| Amusement Park（1 s 预算） | 3.4 M | 1.02 @1019.5 ms | 0.15 @978.2 ms | **0.14** @996.7 ms |

等误差加速比：无偏 **6×–60×**，有偏 **35×–65×**（Abstract）。

其它：8 rays/pixel 上限；15 ms（Zero Day）/ 50 ms（Amusement Park）@1080p；G-buffer 1–2 ms；流式 RIS 比非流式快 **20%–30%**；有偏/无偏误差交叉点 **~1 s**；Subway 候选选择耗时 $M$=16/64/256/1024/4096 → **1.0 / 2.5 / 10.1 / 42 / 168 ms**（Moreau 8 rays 总耗 48 ms）；$M$=32, $k$=5, $n$=2, $N$=4（有偏）vs $M$=32, $k$=3, $n$=1, $N$=1（无偏）；时序 $M$ 钳制 **20×**；深度 10% / 法线 25°；环境图候选 25%。

**ReSTIR GI 2021（等时间，MSE，RTX 3090，2-bounce）**

| 场景 | 路径追踪 | 有偏 | 无偏 |
|---|---|---|---|
| Modern Office | 0.265 @8.0 ms (1 spp) | 0.0175 @8.9 ms（**15.1×**） | 0.0224 @9.6 ms（11.8×） |
| House Interior | 3.10 @10.4 ms (1 spp) | 0.0599 @11.2 ms（**51.7×**） | 0.118 @11.4 ms（26.3×） |
| Cluttered Hallway | 3.25 @18.9 ms (2 spp) | 0.0230 @16.0 ms（**141×**） | 0.0195 @18.0 ms（**166×**） |
| Bathroom | 0.449 @8.2 ms (1 spp) | 0.0260 @8.8 ms（**17.3×**） | 0.0306 @9.6 ms（14.7×） |

区间：无偏 **9.3×–166×**，有偏 **14.6×–141×**。另有：UE4 集成每帧额外 **8–18 ms** @1080p；1-bounce/2-bounce 初始采样 **3.2 / 4.2 ms**（+32%）；复用 **4.6 ms**；2-bounce PT 参照 **6.9 ms**；整帧 **14 ms**；时序/空间 $M$ 上限 **30 / 500**；蓄水池 **48 B**、1080p **475 MB**、每帧 **570 MB 读 + 285 MB 写**；参照图 **8192 spp**；结果图 32 帧累积。

### C.2 课程举例的数字

| 数字 | 语境 | 出处 |
|---|---|---|
| 16 ms / frame，30 或 60 Hz | 实时预算 | Course Notes p.1 |
| 噪声减半需 **4×** 样本 | 加 spp 的收益上限 | Course Notes p.2 |
| **2.4 / 7.8 ms** | PT 1 path/px vs ReSTIR PT 1 spp（RTX 4090） | Course Welcome p.1 |
| **2.1 / 10.0 ms** | 另一场景的同一对比 | Course Welcome p.3 |
| **100× – 10,000×** | 样本数倍增器（作者自称 handwavy） | Course Welcome p.3 |
| **5–30，建议 20** | $c_{cap}$ | Course Notes p.19 |
| 约 **50%** | 无 confidence 时每帧丢失的历史比例 | Course Notes p.19 |
| **7 / 2** | 解释 confidence 语义的例子 | Course Notes p.19 |
| **32** | Bitterli 等的候选光源数 | Course Notes p.20 |
| $O(M^2)$ / $O(M)$ | balance heuristic / pairwise·contribution MIS | Course Notes p.12/25/39 |
| **3 million+** | Amusement Park 发光三角形 | Course Notes p.43 |
| **25 ms** | 仅「随机挑光源候选」的耗时 | Course Notes p.43 |
| 1920×1080 ≈ **2 million** | 像素数 | Course Notes p.44 |
| **2/3** | 每帧最多被用到的光源比例 | Course Notes p.44 |
| **1/4**、**1/1000** | 轮换子集比例 / 「不再有用」的子集比例 | Course Notes p.44 |
| **16×16 → 256** | tile 尺寸与其最大唯一光源数 | Course Notes p.44 |
| **1024 / 2048** | 每 tile 可选的场景光源子集大小 | Course Notes p.44 |
| **8×8 或 16×16** | 推荐 tile 尺寸 | Course Notes p.44 |
| **128 子集 × 1024 光源** | 推荐 tiling 参数（≈13.1 万，占 3 M 的 4.4%） | Course Notes p.44 / Course S8 p.31 |
| **< 0.1 ms** | tile 构建开销 | Course Notes p.44 |
| **≪128,000** | tile 不划算的简易场景光源数阈值 | Course Notes p.44 |
| **40%** + **再 40%** | 拆 kernel / stream compaction 的 shader time 降幅（Veach Ajar） | Course Notes p.46 |
| **32×** | 一个 warp 里 5 个随机 `if` 造成的串行化减速 | Course S8 p.5 |
| **25× or more** | 五个场景间同候选数的成本差 | Course S8 p.13 |
| 0–14 ms；32/16/8/4/2 candidates | 实测柱状图的坐标与档位 | Course S8 p.13 |
| **50×** | 光源子集带来的候选选择成本下降 | Course S8 p.35 |
| **7.3 / 9.4 ms** | naïve reconnection vs hybrid（RTX 4090） | Course S6 p.15（hybrid 慢约 29%，按 7.3/9.4 计算） |
| **10.5 / 9.4 ms** | PT 4 spp vs ReSTIR PT 1 spp | Course S6 p.49 |
| **3 / 10 ms**、**2 / 9 ms** | PT 1 path/px vs ReSTIR PT 1 sample/px（浴室 / 珠宝） | Course S6 p.57/p.59 |
| **15 / 26 / 17 ms** | 更多场景（17 ms 那次注明纹理读取开销） | Course S6 p.60 |
| **~140 ms** | Volumetric ReSTIR 等时对比（RTX 3090） | Course S6 p.63 |
| **28.0 / 27.8 ms** | ReSTIR DI 上 Constant+Debias vs Pairwise | Course S7 p.16 |
| **2 / 1.75 / 1.5 / 1.25 / 1** rays/px | 可见性复用实验 | Course S8 p.45–46 |
| **180 min** | 课程总时长 | Course Notes p.ii |

---

## 附录 D 术语中英对照（51 条）

| 英文 | 中文 | 一句话 |
|---|---|---|
| reservoir | 蓄水池 | 单趟流式地维护「当前选中样本 + 权重和 + 置信度」的结构 |
| reservoir resampling | 蓄水池重采样 | RIS 的流式实现（Alg. 2） |
| weighted reservoir sampling (WRS) | 加权蓄水池采样 | 蓄水池的算法族，$O(1)$ 内存 |
| resampling weight $w_i$ | 重采样权重 | 决定「选谁」的分数 |
| unbiased contribution weight (UCW) $W$ | 无偏贡献权重 | 满足 $\mathbb{E}[W\mid X]=1/p(X)$ 的随机变量 |
| contribution MIS weight $c_i$ | 贡献 MIS 权重 | 决定「这块像素值算谁的账」 |
| resampling MIS weight $m_i$ | 重采样 MIS 权重 | 决定「选中概率」的分账系数（GRIS 新引入） |
| balance heuristic | 平衡启发式 | $m_i=p_i/\sum_jp_j$ |
| power heuristic | 幂启发式 | balance 的幂次推广（本资料未展开） |
| generalized balance heuristic (GBH) | 广义平衡启发式 | 用 $\hat p_i$ / $\hat p_{\leftarrow i}$ 代替 $p_i$ |
| pairwise MIS | 成对 MIS | 拆成 canonical vs 第 $i$ 个的二元平衡，$O(M)$ |
| defensive variant | 防御变体 | 给 canonical 样本额外常数项，防其权重被压 |
| debiasing | 去偏（法） | 只用 $c_i$ 补偏差，$O(M)$，但分布不收敛 |
| target function $\hat p$ | 目标函数 | **未归一化**的形状函数 |
| target PDF $\bar p$ | 目标 PDF | $\hat p/\int\hat p$ |
| support | 支撑集 | 函数/随机变量非零的集合 |
| support matching | 支撑集匹配 | $\mathrm{supp}f\subset\mathrm{supp}X$ |
| canonical sample | 规范样本 | 域=目标域、恒等移位、覆盖 $\hat p$ 的样本 |
| null sample $\varnothing$ | 空样本 | 无候选可选时的输出，$W=0$，**不可重抽** |
| domain | 域 / 积分域 | 一个像素能被哪些路径贡献 |
| shift mapping $T$ | 移位映射 | 域之间的双射 |
| base path / offset path | 基路径 / 偏移路径 | 被搬的路径 / 搬出来的路径 |
| reconnection | 重连 | 让 offset 接到 base 的某个顶点 |
| random replay | 随机数重放 | 复制 base 的随机数重追下一跳 |
| hybrid shift | 混合移位 | replay 前缀 + 唯一重连点 + lobe 判据 |
| half-vector copy | 半程向量复制 | 复制 BRDF half-vector 后重追 |
| direction copy | 方向复制 | 复制世界空间出射方向后重追 |
| manifold exploration | 流形探索 | 沿镜面流形移动顶点的高质量方法 |
| Jacobian determinant | Jacobian 行列式 | 换元的局部体积缩放因子 |
| bijection / invertibility | 双射 / 可逆性 | 移位映射的合法性前提 |
| partition of unity | 单位分解 | $\sum_ic_i(y)=1$ |
| history length / confidence weight $c$ | 历史长度 / 置信度 | 「这个池代表了多少候选」的上界估计 |
| $M$-capping / $c_{cap}$ | 置信度钳制 | 防止 $c$ 指数增长 |
| effective sample count | 有效样本数 | $c$ 的真实语义（$c$ 是其上界） |
| initial candidates | 初始候选 | 每帧本像素自己生成的样本 |
| temporal reuse | 时间复用 | 与上一帧对应像素合并 |
| spatial reuse | 空间复用 | 与邻居像素合并 |
| visibility reuse | 可见性复用 | 复用别人的可见性结果（**有偏**） |
| path tree | 路径树 | 每个顶点都做 NEE 形成的树 |
| primary sample space (PSS) | 主样本空间 | 用随机数序列参数化路径 |
| extended path sample | 扩展路径样本 | 带 lobe/技术标签的路径 |
| lobe / lobe index $\ell$ | （BSDF）lobe / lobe 索引 | 顶点上被采样的那个 BRDF 分量 |
| distance condition | 距离条件 | 重连段不得短于 $d_{\min}$ |
| roughness condition | 粗糙度条件 | 重连相关 lobe 不得光滑于 $\alpha_{\min}$ |
| sample tiling | 样本平铺 | 屏幕 tile 共用光源子集以改善缓存 |
| light subset | 光源子集 | 每帧抽出的候选光源集合 |
| stream compaction | 流压缩 | 把活跃线程压紧，减少 warp 内空转 |
| kernel splitting | 拆 kernel | 按光追边界把 pass 拆成多个 dispatch |
| firefly | 荧光点 | 极少见但极亮的样本 |
| MAPE / RMAE | 平均绝对百分比误差 / 相对 MAE | 比 MSE 更抗 firefly 的指标 |
| bias vs variance | 偏差 vs 方差 | ReSTIR 里必须分开度量的两件事 |

---

## 附录 E 参考文献

**13 份资料本身**（第 1–4 条的著者与 DOI 已从 PDF 首页核对，其余按资料中的标题给出）：

1. **ReSTIR 2020** — Benedikt Bitterli（Dartmouth College）, Chris Wyman, Matt Pharr, Peter Shirley, Aaron Lefohn（NVIDIA）, Wojciech Jarosz（Dartmouth College）. *Spatiotemporal Reservoir Resampling for Real-Time Ray Tracing with Dynamic Direct Lighting.* ACM Transactions on Graphics（SIGGRAPH 2020），`0730-0301/2020/7-ART148`，DOI `10.1145/3386569.3392481`. 17 pp. = `doc12`（`ReSTIR GI\ReSTIR.pdf`）。
2. **ReSTIR GI 2021** — Y. Ouyang, S. Liu, M. Kettunen, M. Pharr, J. Pantaleoni（均为 NVIDIA）. *ReSTIR GI: Path Resampling for Real-Time Path Tracing.* High-Performance Graphics（HPG）2021，*Computer Graphics Forum* Vol. 40（2021）No. 8（Guest Editors: N. Binder, T. Ritschel）. 13 pp. = `doc13`（`ReSTIR PT\ReSTIR PT.pdf`）。
3. **GRIS** — Daqi Lin（University of Utah）, Markus Kettunen（NVIDIA）, Benedikt Bitterli（NVIDIA）, Jacopo Pantaleoni（NVIDIA）, Cem Yuksel（University of Utah）, Chris Wyman（NVIDIA）. *Generalized Resampled Importance Sampling: Foundations of ReSTIR.* SIGGRAPH 2022. 23 pp. = `doc01`；补充材料 12 pp. = `doc02`。
4. **2023 Course** — Chris Wyman, Markus Kettunen, Daqi Lin, Benedikt Bitterli, Cem Yuksel, Wojciech Jarosz, Pawel Kozlowski, Giovanni De Francesco. *A Gentle Introduction to ReSTIR: Path Reuse in Real-Time.* SIGGRAPH 2023 Course. DOI `10.1145/3587423.3595511`，课程页 `https://intro-to-restir.cwyman.org`. = `doc03`–`doc11`（Welcome 10 pp.、Course Notes 61 pp.、Preliminaries 17 pp.、RIS 52 pp.、DirectLight+Spatiotemporal 68 pp.、ReuseBetweenDomains 41 pp.、ExtendingReuse 63 pp.、AlgorithmicOptimizations 19 pp.、LowLevelOptimizations 52 pp.）。

> 注：GRIS 的合著者里**没有** Wojciech Jarosz（虽然课程作者名单里有他）——这两个名单容易记混，上面的 GRIS 名单是从 `doc01` 首页抄的。

**资料中引用、但不在 13 份内的工作**（下列条目按 13 份资料中的引用形式列出；**本手册未独立核对完整书目信息**，需要精确引用时请回原文参考文献表）：

| 文献 | 在资料中的作用 |
|---|---|
| Talbot et al. 2005, *Importance Resampling for Global Illumination* | RIS 的原始论文（Course 的 [6]） |
| Veach & Guibas 1995（MIS） | balance heuristic / MIS 的源头（[32]） |
| Wyman & Panteleev 2021, *Rearchitecting Spatiotemporal Resampling for Production* | 无偏 $Z$ 修正、pairwise MIS、可见性复用结论（[5]） |
| Bitterli 2022 博士论文 | pairwise MIS 与 debiasing 的系统整理（[7]） |
| Lin et al. 2021, Volumetric ReSTIR | 体渲染扩展（[3]） |
| Kettunen et al. 2015（梯度域路径追踪） | half-vector shift 的来源（[39]） |
| Manzi et al. 2014 | 重连距离测试（[42]） |
| Lehtinen et al. 2013 | reconnection shift（[43]） |
| Jakob & Marschner 2012, *Manifold Exploration* | 流形探索（[44]） |
| Hua et al. 2019 | random replay + reconnection 的 hybrid（GRIS §7.3 采用其框架） |
| Szécsi et al. 2003 | 「每顶点只评估一个 BSDF lobe」的来源 |
| Walker 1974 | alias table（ReSTIR 2020 的光源采样加速） |
| Chao 1982 | 加权蓄水池采样 |
| Popoviciu 不等式 | $[0,B]$ 上随机变量的方差上界 |
| Bartle 2014 | 测度论，GRIS 补充材料的证明工具 |

**官方实现**：GRIS 论文脚注给出 `https://github.com/DQLin/ReSTIR_PT`（本文档的所有「实现」结论均来自论文文字与 Algorithm 1，**未阅读该代码**）。

---

## 附录 F 疑点、待确认与资料互相矛盾之处

### F.1 资料组织层面的问题

| # | 问题 | 影响 | 处理 |
|---|---|---|---|
| F1 | **目录命名错位**：`ReSTIR GI\ReSTIR.pdf` = ReSTIR 2020；`ReSTIR PT\ReSTIR PT.pdf` = ReSTIR GI 2021；真正的 ReSTIR PT 在 `GRIS\` 下 | 会找错论文、把 ReSTIR GI 的有偏结论当成 PT 的结论 | 已在 §0.1 显著提示 |
| F2 | **GRIS 节号的「差 1」问题**：部分资料摘录把移位映射记为 §6、实现记为 §7，并称「引言写 7/8、实际排版 6/7」。**本手册从 `doc01` 原文逐个核出实际标题**：`4 GENERALIZED RIS`、`5 CONVERGENCE AND VARIANCE ANALYSIS ★`（含 5.1/5.4/5.6/5.7）、`6 AMORTIZATION OVER AN IMAGE WITH RESTIR`、`7 DESIGNING SHIFT MAPPINGS`、`8 IMPLEMENTATION`（含 `8.2 Reservoir Storage`）、`9 RESULTS AND DISCUSSION`、`10 CONCLUSION` | 那些摘录漏掉了标题带 ★ 的 §5（收敛与方差分析），于是整体前移一位；**引言里「Section 7 designs shift mappings / Section 8 discusses ReSTIR PT」其实是对的** | 本手册统一用**实际节号**：移位映射 = §7、实现 = §8、结果 = §9、马尔可夫链/M-cap = §6，**不需要任何换算** |
| F3 | **页数合计**：早期复核曾记为 447 页，逐份计数相加实为 **448 页** | 无技术影响 | 以 448 为准（本手册 §0.1） |
| F4 | Course Notes §8「Experiences in game integration」**只有一段指路文字**（p.47），Cyberpunk 集成细节不在 13 份资料内 | 无法从资料写「游戏集成经验」 | §11.1 改为从 Course Notes §7/§9、GRIS App. B、ReSTIR GI §6.1、Course S8 重排踩坑记录，并说明这一空缺 |
| F5 | 32-bit reservoir 打包 / 压缩：**13 份资料都没有给方案**（Course Notes 只有一句「Minimize size of intermediate buffers」） | §4.6 只能给【推断】 | 标【推断】；量化误差的容忍度**待确认** |
| F6 | 分层采样 / 蓝噪声 / 每像素随机序列：**资料未覆盖** | §10.1 内容偏薄 | 明确写「资料未覆盖」 |
| F7 | 逐 pass 的耗时分解：**GRIS 与 Course Notes 都没给** | §10.6 只能给端到端数字 | 标「待确认」 |

### F.2 公式与编号层面

| # | 疑点 | 现状 | 建议 |
|---|---|---|---|
| F8 | **重采样权重的编号**：本手册正文写作 **GRIS Eq. 7**；另有笔记记为 **Eq. 19** | **两个都对**：`doc01` 原文 §4.1（概览）给出 $w_i=m_i(T_i(X_i))\hat p(T_i(X_i))W_i\cdot\lvert\partial T_i/\partial X_i\rvert$ 并标 **(7)**；§4.4 给出同一公式的**分段形式**（含「否则取 0」）并标 **(19)**，且原文正文自引为 "by setting $w_i$ with **Equation 19**" | 本手册正文统一写 **Eq. 7**（一般形式），需要「shift 失败取 0」的分段语义时引用 Eq. 19；附录 B 两条都列 |
| F9 | **hybrid shift Jacobian 的文本抽取会错行**（上下标/分式被打散），但**原文并没有缺** | 2026-12-09 已与 `doc04` 文本对读核对（见 G.2 第 2 条）：Eq 6.15 在文本 p.32、6.16 在 p.33，逐项一致；2026-12-10 又用页图复核过 | **实现前仍建议对照 PDF 物理页 39–40 的页图**：`pdftotext` 会把 $y$/$x$ 上下标打散，直接读容易把新/旧接收点对调。自检用"互逆积 = 1"，不要只靠读公式 |
| F10 | GRIS Eq. 3 左侧微分符号：原文写作 $\int_\Omega f(x)\,\mathrm{d}y$ | 上下文应为 $\mathrm{d}x$ | 判为原文排印错误（低风险），引用时用 $\mathrm{d}x$ |
| F11 | GRIS Eq. 10 内层因子写成 $\frac{p_s(i)}{p_s(i)}$（恒等于 1） | 看图确认原文确系如此 | 建议直接写成 $\sum_i g_i(X_i)W_i$ |
| F12 | Course Notes Eq 6.4 的绝对值符号：文本抽取为 `p¯j(T(x)) ∂T/∂x ≈ p¯i(x)`，**没有绝对值**，且该页未逐张渲染确认 | 本手册按惯例补了 $\lvert\cdot\rvert$ | **待确认**（但数学上 Jacobian 行列式必须取绝对值） |
| F13 | Course Notes Algorithm 7 第 13 行：`m_den ← m_num + …` 在循环体内，字面意思是「每次重算」 | 本手册判断为伪代码排版从简，实际应**累加** | 实现必须按累加写（否则结果错）；**待确认**原文意图 |
| F14 | Course Notes p.28–29 的 shift 判据脚注说 Lin et al. 提的条件是 $\hat p_j(T(x))\approx\hat p_i(x)$ 且 $\lvert\partial T/\partial x\rvert\approx1$，而 GRIS 正文只说 $f_k(T_k(\bar x))\approx f_j(\bar x)$ 且 $\lvert\partial T_k/\partial\bar x\rvert\approx1$ | 两处表述不完全一致（$\hat p$ vs $f$） | 引用时以 GRIS 正文的 $f$ 版为准，并注明课程笔记的 $\hat p$ 版 |
| F15 | GRIS 补充材料 S 节编号与正文 Theorem A.x 的对应关系（如 §S.1 与 Thm A.4） | 已按内容对齐（S.28/S.32/S.38 ↔ Thm A.4） | 引用时以**定理编号**为准，不用 S 编号 |

### F.3 数据与参数层面

| # | 疑点 | 现状 |
|---|---|---|
| F16 | **GRIS Fig. 15 的 SanMiguel 行 spp 标注**：PDF 该处文字层缺失，400 dpi 裁切也只看到场景名 | 其余四行（Bistro 8/2/1、Kitchen 9/3/1、VeachAjar 9/3/1、Zeroday 7/2/1）已逐字核读；**SanMiguel 待确认** |
| F17 | $d_{\min}$、$\alpha_{\min}$ 的**具体推荐值**：GRIS 只给「roughness 0.2」「场景尺寸 1%–5%」 | 绝对距离值**必须自己按场景调**（待确认） |
| F18 | NEE 顶点与 lobe 粗糙度分类的交互：p.31 说多 lobe 顶点取 $\max_\ell\alpha(\ell)$，又说 NEE 时「all lobes are contained in $\mathbf{x}_{D-1}$」 | 两条如何同时满足（NEE 顶点的 $\alpha$ 取哪个 lobe）资料未明说，**待确认**；本手册采用 GRIS §7.6 的「任一 lobe 够粗即算粗」 |
| F19 | 「$\xi_2$ 为什么存在 reservoir 里而不是仅存在顶点上」 | **已澄清**：suffix 在 base/offset 间不变时直接复用 $(\omega_k,L_k)$，不需要 $\xi_2$；$\xi_2$ 只用于**跨帧且 suffix 会动**的 temporal（移动实例，$L_k$ 失效）。同帧 spatial 永远复用。见 §9.4(3) 与 §9.10 |
| F20 | Course S6 p.46 结构体里的 `(Δ, λ₁, λ₂)`：`Δ` 是模糊小字，据 p.39 同位置判断为 `triId` | **待确认**（依据 p.39 同位置标的是 `(triId, λ₁, λ₂)`） |
| F21 | §9.1 的「pairwise MIS 比 generalized Talbot 便宜 **6–7×**」：原文只说 "can achieve similar variance 6-7× cheaper" | 语义已确认（同方差更便宜），但「cheaper」具体指时间还是别的，原文未进一步量化（**量纲表述需谨慎**） |
| F22 | ReSTIR GI Eq 9 与 Eq 10 在 Fig. 8/13 的实测中**具体用了哪个** | §6 明确讨论 trade-off，但**没有逐图标注**；Fig. 9 图注听起来像 Eq 9，§4.2 又说 Eq 10 更好 → **前后不一致，待核实** |
| F23 | 「低样本数时允许空间蓄水池复用邻居的空间蓄水池」的具体阈值 | §4.3 只说 "low input sample counts"，**无数字** |
| F24 | ReSTIR GI 的 `maxIterations`（单 pass 内循环 9/3 次）是否与 ReSTIR 2020 的 $n$ 轮 pass 等价 | 本手册判断**不等价**（前者单 pass 内循环，后者多 pass 有全局同步），但论文未直接对比 |
| F25 | GRIS Fig. 8 的横轴（Neighbor Count，$10^0$–$10^3$）曲线点值 | 只引用定性结论（方差先降后升），**未逐点读出** |
| F26 | Course Welcome 的 2.4/7.8 ms 与 2.1/10.0 ms 分属哪两个场景 | 看图确认是两张不同幻灯片、不同场景，但**无法从文本确定场景名** |
| F27 | Course S2 p.5/p.7 的公式笔误：幻灯片确写 $p_i(X_i)=s\,f(X_i)$ / $p_i(X_i)=I\,f(X_i)$（200 dpi 裁剪复核确认不是分式） | 结论正确、写法有误，正确应为 $p_i=f/I$ |
| F28 | Course S2 p.11 的输出 PDF 分母 $\bar p(X)=\hat p(X)/\int_\Omega\hat p(X)$ **漏写 $\mathrm{d}X$** | 按上下文补上 |
| F29 | Course S4 p.62 的置信权重 MIS 公式：该页为渐显态，公式叠在旧文字上，分母尾部只看到 `…v(x)` | 本手册按 GRIS 形式推测为 $c_i\hat p_i/(\sum_jc_j\hat p_j+\tilde p_{cur})$，**标【推断】**，请以 Course Notes 为准 |
| F30 | 「复用不同分布的样本且用 $1/M$ → **变亮或变暗**」的方向 | 单个样本的 $m_i$ 变化不必然导致全图变亮/变暗；原文本人也是这么简化叙述的（"This can cause both darkening and brightening biases in different parts the image"）。本手册沿用原文表述，但**因果链是原文的简化** |
| F31 | §7.1.4 的 brightening/darkening 判据与 S7 p.6 的「常数 MIS → 变暗」是否一致 | 两者角度不同：S7 p.6 讲 $\sum m_i<1$（虚增分母）→ 变暗；§7.1.4 讲近似 $\tilde p_j$ 的方向 → 可亮可暗。**不矛盾，但不是同一机制**，不要混用 |

### F.4 本手册自己的推断（明确标注，便于审查）

| # | 【推断】内容 | 依据 |
|---|---|---|
| I1 | 多 pass 之间必须双缓冲（ReSTIR 2020 未明说） | Alg. 5 第 16–20 行同时读 `reservoirs[q']` 写 `reservoirs[q]` |
| I2 | 每帧每像素至少 1 个 canonical 样本 ⇒ $\lvert R\rvert/M=1/21$ | GRIS Def 5.2 + M-cap=20 |
| I3 | 时间复用用 Talbot、空间用 pairwise 的**理由** | 原文只给「用了哪个」，未给理由 |
| I4 | reservoir 打包的具体位域方案 | 资料只给 88 B 与「可压缩」 |
| I5 | 1080p 下 ReSTIR PT 的显存量级（800–900 MB） | 88 B vs GI 的 48 B × 3 buffer 推算 |
| I6 | §10.1 的随机数相关性自检方法 | 工程经验 |
| I7 | §12 全章的参数、pass 划分、调试顺序 | 工程判断 |
| I8 | 「超长路径的裁剪」应作为采样参数而非 reservoir 字段 | 由「每像素常数存储」推出 |
| I9 | ReSTIR PT 的 G-buffer 通道清单 | GRIS 未给清单，按 Alg. 1 反推 |
| I10 | 「clamp $W$」的取舍 | 资料无任何 $W$ 上限建议 |

---

## 附录 G 修订记录

**2026-12-08 全量复核**：把本文所有公式、参数、页码与 13 份资料重新对读了一遍（文本取自 `build/logs/restirpt_digest/doc01–doc13.txt`，逐条回原文行号）。结论：**公式层面没有抄错**（Eq 7/13/15/17/18/19–22/35/36/37/38/39/52/53/54、Def 4.2/5.2、Course Notes Eq 5.2/5.9/6.6–6.18 与 ReSTIR GI Eq 11 全部一致），改的是下面三处表述：

| # | 位置 | 原文 | 已改为 | 为什么 |
|---|---|---|---|---|
| 1 | §6.2 自检式、附录 B 的 Eq. 52 | 余弦上加了绝对值 | **~~附录 B 的 Eq. 52 去掉余弦的绝对值~~（2026-12-10 撤回：这句判断错了，原文有绝对值，见 G.3 #13）**；保留"符号要单独判"的要求 | ~~原文都没有余弦绝对值~~ → 500 dpi 页图复核：Eq 52 与 6.15 的余弦**比值外面有绝对值**。真正必须带符号的是"合法性判定"，不是比值。本仓库 `ReSTIR_GI2_common.slang:301-313` 先判 signed cos、再在比值里取 abs，仍是对的 |
| 2 | §9.7 末尾 | "doc04 抽取严重错行，搜不到可用文本，请对照 PDF 页图（待确认）" | 改为"已与文本对读核对"，并给出 `doc04.txt:3179/3201/3266/3281` 四个位置 | 抽取其实是完整的，之前的判断是关键字选错。Eq 6.15–6.18 与本手册逐项一致 |
| 3 | §12.1 | "std430，含 padding""`vec3` 按 16 B 对齐""手动补 padding" | 改为"本仓库强制 `GLSLForceScalarLayout=1`（`Application.cpp:231-234`），`float3` = 12 B / 4 B 对齐，**不要补 padding**，用 `static_assert(offsetof)` 钉住" | 按 std430 补出来的 padding 在 Slang 侧不存在，C++/Slang 偏移会分叉。`ReSTIR_GI2Shaderio.h:335-419` 的 30 余行 `static_assert` 是现成范式 |

**顺带确认、不必再怀疑的**（复核时逐条查过，省得下一个会话重复劳动）：

- Eq 36/37/38 三项与 `doc01.txt:1456-1536` 逐字符一致；两式的单位分解 $\sum_im_i=1$ 我独立验过。
- 补充材料的 $\kappa$ 参数化（S.13/S.14/S.19/S.22/S.23）与 `doc02.txt:371-425` 一致：原文确实先定义 $\kappa=\sum_{i\notin R}\beta_i/\alpha_i=(M-\lvert R\rvert)\beta/\alpha$，再在 $\alpha=M/\lvert R\rvert-1$ 下由"等界"解出 $\kappa=(M-\lvert R\rvert)/M$，两步之间 $\beta\neq1$。$\S8.5$ 的写法是忠实的。
- 实时/离线参数、阈值（GGX 0.2、距离 1%–5%）、88 B、Fig 6 的 5/12 ms、6–7×、24%–75%、16%，全部在原文（`doc01.txt:2371-2393`、`:2419`、`:2437-2439`、`:2483`、`:3303-3360`）。
- 目录错位警告正确：`doc12`=ReSTIR 2020（`doc12.txt:1`）、`doc13`=ReSTIR GI 2021（`doc13.txt:7`）。
- GRIS 节号正确：§4 `:618`、§5★ `:1173`、§6 `:1748`、§7 `:1964`、§8 `:2237`、8.2 `Reservoir Storage` `:2417`。
- 附录 C 抽样命中：Bistro 1.0079/0.3276/0.2999、Zeroday 0.5332/0.5765、Fig 12 的 0.316@51.7 / 0.297@38.7。

### G.2 2026-12-09 增量修订（审计后）

| # | 位置 | 改了什么 | 为什么 |
|---|---|---|---|
| 4 | §9.8 开头 | 加了两条落地约束的引用块（canonical 分支必须同一个 `y`、canonical 项也要过 `V`） | 这两条是本仓库 GI 阶段实测出来的，PT 会以同样的形式踩；理论文档原先没有入口 |
| 5 | §12.2 pass 表 | pass 名 `temporalReuse` → `temporalPass`（开关名仍叫 `temporalReuse`） | `d7dc7e0` 之后 `temporalReuse` 已是 0/1 开关字段，一词两义会让读者找错东西 |

> 审计报告：`build/logs/restir_pt/AUDIT_MDS.md`（不入库）。

### G.3 2026-12-10 修订（按 13 份 PDF 重新取证）

本轮把 13 份 PDF 重新抽成带页码的文本（`build/logs/pdf_text/`），并逐条回原图核对；下面是改掉的地方与"核过、不用再怀疑"的清单。

| # | 位置 | 改了什么 | 为什么 |
|---|---|---|---|
| 6 | §10.2 Eq 7.3 / 7.4 / 7.6 | **重写三个分式**：`1/(M−1)`、`1/M` 提到分式外；`p̂_c/(M−1)` 放回分母；Eq 7.6 补上外层 `1/M` | 旧写法漏了外层系数、把 `p̂_c/(M−1)` 挪错位置，不满足 `Σm_i=1`；照旧式实现 pairwise 会得到错的权重。已对照 Course Notes 印刷 p.39–40（PDF 46–47）页图逐项核对 |
| 7 | §4.4（Eq 4.7 之后） | 新增**求值点警告**：canonical 的 `m_c` 要用 `m_c(Y_c)`，含逆移位项 `p̂_prev(Y_c)`；`1−m_prev` 只在自像素静态特例精确 | 这是本仓库 PT 时间复用当前唯一没修的**同类**错误（GI2 的空间版本已修）；不写进理论文档，下一个会话还会照旧式写 |
| 8 | §9.4 Eq 6.6 | 加 `d_max` / `d_min` 命名提醒 | GRIS 原文叫 `d_max`（下界），Course Notes 叫 `d_min`；符号相反容易写成上界 |
| 9 | §9.10 第 4 行 | `W_X` 注释改成"路径空间测度 / PSS 测度二选一" | 旧注释把 `1/p_source` 与"PSS 下 PDF=1"混在一句里，读者会以为两者同时成立 |
| 10 | §11.2 标题 | 「原文 7 条」→「共 9 条（p.48–49）」 | 正文本来就列了 7+2；但页分布也不对：**p.48 有 5 条、p.49 有 4 条**（第 5 条跨页），标题不该写成"7+2" |
| 11 | 附录 F 的 F9 | 从"抽取严重错行、待二次确认"改成"文本会错行但原文没缺；已核过，实现前仍建议看页图" | 与 G.2 第 2 条自相矛盾；本轮又用 p.32–33 页图复核了一遍 |
| 12 | 文首"用法" | 指向新文件 `资料查询.md`、`ReSTIR_PT_落地方案.md`、`会话执行前的必读清单.md` | 原来指向的 `ReSTIR_GI_PT_收尾与交接_2026-12-09.md`、`如何访问信息.md` 已删除 |
| **13** | §6.2 注、§9.7 Eq 6.15、附录 B Eq 52/6.15、G.1 #1 | **更正"余弦不带绝对值"**：GRIS Eq 52 与 CN Eq 6.15 的余弦**比值外面有绝对值**（500 dpi 页图复核）；"符号"只用于**合法性判定** | G.1 #1 的"原文没有余弦绝对值"是错的；照它去改会误导实现。正确写法是「比值取绝对值，符号单独判」（GI2 的 `shiftJacobian` 正是这样） |
| **14** | 附录 B 的 6.10 / 6.11 两行、§9.4 的 GRIS §7.5 引文 | 6.10 改成 offset 侧单侧距离式、6.11 改成只含 `α_{y_{k-1}}, α_{x_k}` 的两项式；引文里的 `d_min` 改回原文的 `d_max` | 旧表把 6.10/6.11 写成了 6.6/6.7 的合并式；直接引文必须与原文一致 |

**本轮核过、不用再怀疑的**：

- 目录错位：`ReSTIR GI\ReSTIR.pdf` = ReSTIR 2020（17 页）、`ReSTIR PT\ReSTIR PT.pdf` = ReSTIR GI 2021（13 页）；页数合计 448。
- GRIS 主文公式连续编号 1–67、补充材料 S.1–S.138；**没有** `Eq 4.7 / 6.6–6.11 / 6.16–6.18` 这些编号（它们是 Course Notes 的）。
- GRIS Eq 52 / CN Eq 6.15 的余弦**比值带绝对值**（`|cosθ^y/cosθ^x|`，500 dpi 页图核对）；合法性靠**带符号** cos 单独判。Eq 53 = `p_{ω^x}(x)/p_{ω^y}(y)`；Eq 54 = `p_{ω^y}(y)/p_{ω^x}(x)·∂ω^y/∂ω^x`，故 PSS 下 replay `J≡1`（p.15 页图核对）。
- Course Notes 印刷页 = PDF 物理页 − 7；正文止于印刷 p.54（PDF 61）；§8 只有一段"去看 slides"，优化全在 §7。
- Algorithm 1（88 B reservoir）在**补充材料** §S.4（s.p.5），不在主文；主文 §8.2 只有一句 "88 bytes per path"。
- 置信度在 GRIS 里叫 `M_r`（§6.2 散文，无公式编号），`M_rm = min(M_c, Σ M_rj)`；`c_i` 在 GRIS Table 1 里是 **contribution MIS 权重**，不是置信度。

> 取证笔记（含每份资料的公式清单、算法逐行转写、抽取损坏清单）：`build/logs/pdf_notes/*.md`（本地产物，不入库）。
