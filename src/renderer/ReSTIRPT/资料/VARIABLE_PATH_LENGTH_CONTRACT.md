# 变长路径契约（纯 BSDF，min=2 / max=8）— 只写契约，不写代码

依据：`资料整理` §9.2（L1688-1708 常数存储、L1744 不存长度、L1798 replay 复制随机数、
L1064/L1942/Eq53-54 PSS 下 replay 的 J≡1、L1806-1810 重连顶点唯一且预计算、L1870-1884 d_min/roughness 退回 replay）。
NEE 本轮不引入；不碰 initial 主循环、不改 reservoir 布局、不碰 MIS/spatial。

**S0b 语义（2026-12-10 定稿）**：push constant 的 `depth3`(0/1) 换成 `maxPathLength`（段数，默认 3，
保持现基线；范围 2..8）。camera→x1 是第 1 段，因此 **BSDF 跳数 = maxPathLength − 1**
（`maxPathLength=2` ≡ 原 `depth3=0`，`=3` ≡ 原 `depth3=1`）。`depth3` 降级为派生标志
（`maxPathLength >= 3`），temporal/spatial 读它不变。`rcPos/rcNormal/rcOutDir/rcSuffixRad` 与
`RcHasSecond` **只在第 3 段命中发光体（恰好一个间接顶点）时写入**；其它终止形状（直击、更深命中、
miss、长度截断）`rcFlags = 0`、`rc*` 不写。

## 1 PSS 可行性清单（决定 replay 能不能成立）

| # | initial 里"用方向/几何做决策"的点 | 现状 | 改成"用随机数决策"的方案 | 可行性 |
|---|---|---|---|---|
| P1 | `initial.slang:95` x1 命中发光体 ⇒ 当场返回（哨兵） | 几何决定是否继续 | 改成"记录 + 固定消耗本跳随机数后返回"；是否继续只由 `bounceDepth < maxDepth` 决定 | **可做**（改一行分支） |
| P2 | `initial.slang:132/140` x2 命中发光体 vs 继续到 x3 | 几何分支 | 同上：两者都走同一跳、消耗同一组随机数，只在末尾按 hit 决定填 F | **可做** |
| P3 | `BSDF_SAMPLE`（`pathTracingCommon.slang:1400`）内部按材质类型分支（Diffuse/GGX/Mirror/Dielectric），且 `rand()` 调用次数随类型变化 | **变长消耗** | 每跳预取固定配额（例如 8 个 u32）作为该跳的 stream；BSDF_SAMPLE 只从该跳 stream 取数 | **可做，但要改采样器**（代价：一次 BSDF_SAMPLE 重构 + 全渲染器回归） |
| P4 | mirror/dielectric（δ 分布）：方向**确定**，不决策 | 确定性 | 无需改 | **天然可 replay** |
| P5 | roulette | **当前不存在**（grep 无命中） | 若将来加：必须用固定配额并在同一点消耗 | 无（现在不阻塞） |
| P6 | `traceSurfacePT` 的 hit/miss | 几何 | 不需要改（replay 时同一 origin+seed ⇒ 同一 ray） | **天然可 replay** |
| P7 | depth3 的 `pushConst.depth3` 开关 | 编译期/推送常数分支 | 换成 `bounceDepth` 循环上界 | **可做** |

**结论**：唯一阻塞项是 **P3**——`BSDF_SAMPLE` 的随机数消耗量随材质变化，导致"同 seed 从不同 origin
重放"无法逐位复现。所以**必须先改采样器（每跳固定配额 / stream split），再往上叠深度**；
P1/P2/P7 是局部改写，P4/P6 天然成立，P5 现在不存在。

**边界约束（2026-12-10 追加）**：`BSDF_SAMPLE` 在 `pathTracingCommon.slang`，属**公共文件、编辑边界外**，
**不能改**。因此修法只能是**在 `ReSTIR_PT_common.slang` 里实现 PT 自己的 fixed-quota 采样器**：
- `sampleLobe_PT(payload, state)`：lobe 选择（Diffuse/GGX/Mirror/Dielectric 里选一），固定消耗 1 个随机数；
- `sampleBSDF_PT(payload, state)`：方向采样，固定消耗 3 个随机数（与公共函数同语义，代码重复 ~150 行）；
- 每跳三个**显式显存计数器**：`lobeCounter / dirCounter / lightCounter`（各一个 `uint`），
  每跳开头重置为该跳的基值，**不用全局递增**——这是 replay 的机械前提。


## 2 新 reservoir 字段表（常量存储，与路径长度无关）

S1a 实际布局 = **112 B paper 表 + 16 B dump-only 尾巴 = 128 B**（`ReSTIR_PTShaderio.h` 的
`static_assert(offsetof(...))` 是权威；本表同步）。`matIdx` 占用 paper 表的 `pad` 槽，
`hitPos/hitCount` 只为 `compare_energy.py` 的掩膜/闭式解服务，**不参与路径语义**。

| 字段 | 类型 @offset | 写入 pass | 说明 |
|---|---|---|---|
| radiance F | float3 @0 | initial / temporal / spatial | 已含全部 BSDF/几何因子 |
| weightSum W | float @12 | 同上 | 估计器 = W/p_hat |
| pHat | float @16 | 同上 | 诊断 + shade |
| pSource | float @20 | 同上 | 立体角 pdf（建议存 pSource·|J| 的换元值，见 §3） |
| M | float @24 | 同上 | 槽数（诊断；不参与颜色） |
| pathFlags | uint @28 | initial | bit0 hasSecond；bits4-7 tech（lobe，0=BSDF）；bits8-11 len；bits12-19 rcId（0xFF=无） |
| initRandomSeed | uint @32 | initial | replay 的种子根（jitter + 首跳） |
| rcSeed | uint @36 | initial | 重连顶点处的 RNG 状态（suffix replay 的种子） |
| rcInstanceID | uint @40 | initial | 重连顶点实例（0xFFFFFFFF = 无） |
| rcPrimIndex | uint @44 | initial | 重连顶点图元（triID） |
| rcBary | float2 @48 | initial | 重心坐标（`CommittedTriangleBarycentrics` 约定；**不存位置**） |
| rcWi | float3 @56 | initial | x2 处采样的方向 ω2（指向 x3；route B 的 suffix 方向） |
| rcRadiance | float3 @68 | initial | 重连顶点的出射辐亮度缓存 = Le(x3) |
| rcCached | float3 @80 | — | NEE 占位，**TODO 不实现** |
| omega | float3 @92 | 全部 | 当前复用方向（shade 需要） |
| rngState | uint @104 | 全部 | 首跳后的 RNG 状态（replay/诊断） |
| matIdx | int @108 | initial | x1 材质（dump 掩膜；paper 表的 pad 槽） |
| hitPos | float3 @112 | initial | x1 世界位置（闭式解重建） |
| hitCount | uint @124 | initial | 撞灯计数（dump col 11，只诊断） |

`sizeof = 128 B`；`static_assert(offsetof(...))` 逐字段 + `static_assert(sizeof == 128)`。
**与路径长度无关**（长度只在 `pathFlags` 的 len 位）；8 跳不增加内存。
NEE 字段（`rcCached` 及将来的 lightSample）**只占位不实现**。
`rcPos/rcNormal/rcMatIdx` 不存：由 `rcInstanceID + rcPrimIndex + rcBary` 重建
（`reconstructVertex`；S1a 自检：与 trace 结果比 max 误差 3.7e-5 < 1e-4）。

## 3 重连唯一化（最小 k≥2 的连通条件）

- 重连顶点 = **最小的 k≥2**，使得 `x_k` 与当前像素的 `y_1` 之间存在**无遮挡直线**（`visibleToSample`）、
  且两侧 cos 都 > 0、且 `d_min ≤ |x_k − y_1|`、且两次采样粗糙度都 > 阈值。
- 存在且唯一 ⇒ 用该顶点重连（此步 J 非平凡；其余 replay 的 J ≡ 1，L1064/Eq53-54）。
- 不满足（不存在/多解/退化）⇒ 该移位 **undefined**：按 L1870-1884 **退回 replay**（`rcId = 0xFFFFFFFF`），
  不计入 p̂ 支撑（该槽 m = 0）。

## 4 判据与路线图（纯 BSDF）

| 阶段 | 前置 | 判据 |
|---|---|---|
| **S0（本轮）采样器 + 变长路径、复用全关** | 边界内实现 `sampleBSDF_PT/sampleLobe_PT` + 每跳固定配额 | ① 插桩"每跳随机数消耗"是**单值分布**（replay 的机械前提）；② maxDepth=2 **逐字节** = 现 depth2；③ maxDepth=3 与现 depth3 **逐字节相同（或 ≤1%）**；④ maxDepth=8 无 NaN、无 firefly、方差随帧下降（**不设能量门**） |
| S1 replay 复用（temporal 先） | S0 ①②③④ 全过 | **D3**：**R1** 同 `(y1, initSeed, k)` 重放两次 ⇒ 逐位相同；**R2** 从 base 自己的 x1 重放 ⇒ 逐位复现 base path（PSS 的"单位元"检验）。注意：从别的 y1 重放**不会**得到 base path——只复制随机数，几何不同，方向自然不同。 |
| S1 maxDepth=2 | S0 | **D1**：画面逐字节等于现 depth2（PNG SHA 相同） |
| S2 replay 复用（spatial 接 replay） | S1 过 | **D2**：与现 depth3 逐字节相同（或 ≤1%），证明变长化没改语义 |
| S3（并入 S0 的 ④） | S0 | **D4**：无 NaN、无 firefly（top 0.1% 像素 < 5% 能量）、方差随帧下降；**不设能量门** |

**S0a ① 口径（2026-12-10 定稿）**：① 验证的是**闭环存在**——每跳固定消耗 3(BSDF) + 1(lobe) = 4 个
draw（`sampleBSDF_PT` 先回读 `BSDF_SAMPLE` 的实际消耗再补齐到 3；`sampleLobe_PT` 固定 1），
**不是**验证配额表正确。配额表仅作文档/人工核对，**不在生产路径里**：

| material.type | 是否 δ 分支 | draw 数 | 来源 |
|---|---|---|---|
| Diffuse | 非 δ | 2 | hop 标记实测（单值） |
| Conductor | δ | 0 | 公共采样器源码 |
| Dielectric | δ（TIR） | 0 | 公共采样器源码，**从未实测命中** |
| Dielectric | 非 δ | 1 | 公共采样器源码，**从未实测命中** |
| RoughConductor | 非 δ | 2 | hop 标记实测（单值） |
| RoughDielectric | δ（TIR） | 2 | 公共采样器源码，**从未实测命中** |
| RoughDielectric | 非 δ | 3 | 公共采样器源码，**从未实测命中** |
| RoughPlastic | 非 δ | 3 | hop 标记实测（单值） |

机器判据：`initial` 的两枚 fail 计数 `rngOverflow`（回读不出消耗，>8 draws）/ `quotaOverflow`
（实际消耗 > 3）在 dump 时求和打印，二者**恒为 0**；非 0 说明配额 3 不够，要上调并同步改上表。
（2026-12-10 的旧 `s0a_k.txt` 第 19 列会被第二跳覆盖，按 x1 matIdx 分组看到的 {2,3} 是污染，
表必须用 hop 标记重测。）

**S1b-2 状态（2026-12-10）**：k=2 重连已实现（Eq 52 抽成 `eq52Jacobian`，与 spatial 共用一份；
d_min / delta 不过 → `replayPath_PT` 兜底并计 `failReplay`）。temporal 的 shift-domain `p̂←j(y_c)` **未实现**，
保守取 0（不叠加 spatial 的 +1.2%）；这是已知缺口，不在 S1b-2 补。实测（veach-ajar、L=3、4096 帧、
自像素）：重连臂 / 关复用 = **1.0249**、块级 p50 离散度比 **1.256**、相对方向搬运臂 **+2.44%**，
三项均未过；方向搬运对照臂 = 1.0005 / 1.023。故 `RESTIR_PT_RC_MODE` 默认仍为 0（方向搬运），
重连臂在 `=1` 下可用，待 shift / M 记账修正后再设默认。
**已否掉的写法 / 判据（2026-12-10）**
- 把 Talbot 归一化直接套到重连臂上（m_prev 用 candPhat、m_c 用 canonical.pHat）⇒ 对照臂也被改坏、
  能量 +31%、块级离散度 5.13×；怀疑 confidence 双重计入（weightSum 已含 c_prev，m_prev 又乘 c）。
  结论：候选本身是否无偏未验证前，不改 m 的分配形式。
- **scalar carry（EMA）已删除**：无有效候选时旧代码给 `m_prev = c/(1+c)` 且 `w_prev = m_prev·weightSum`，
  等于把上一帧整幅估计当成一个新候选。按 Eq 36 归一化，`p̂_prev = 0 ⇒ m_prev = 0、m_c = 1`；
  旧写法是时间平滑（EMA），不是 MIS，会焊死时间相关性（离散度 1.69× 的来源之一）。
- **E2（m_c=0 / m_prev=1）是无效判据**：m_c=0 使新样本永远拿不到权重，reservoir 冻结在第一帧的样本上，
  9.62× 是退化配置的产物，**不能**用来指控候选的 p̂·W。以后不要再用它下结论。
**rcDensityScale 取值表（2026-12-10 审计）**：`ReSTIR_PT_temporal.slang:323` 声明 `float rcDensityScale = 1.0f;`，
**全文件没有任何赋值**，只在 :511 作为 `wPrev` 的乘子。因此自像素 / 跨像素 / 重连(route B) / replay
四条路径**全部恒为 1.0**（注释里写的 "E2 only: p2_old/p2_new" 从未实现）。它是**死乘子**：不要以为它在起作用；
代码注释已标明是 reserved hook（要么将来实现 p2 比值，要么删除）。E2 的
`W_new = wPrev/merged.pHat = W_prev·rcDensityScale` 因此严格等于 `W_prev`。
每阶段都必须先过前一阶段的判据；D1/D2 是回归门，D3 是结构性门，D4 只查健康度。
纯 BSDF 下 depth≥4 的贡献约 1e-6（每跳乘 πF），**不要指望 depth 8 改变画面**。

## 5 纪律（复述，防再犯）

- m_* 表达式必须逐项标注 p̂ 求值点，且同一 m_i 内同一个 y。
- 不用 `Σm>1` 解释偏差（逐 y 单位分解，L233）。
- 评估某一层复用必须关其它层，以关复用臂为基线。

**S0 范围（写死）**：只交付"任意深度"这个能力；**不做任何复用**；reservoir **不改布局**（112 B 字段表留到 S1），
S0 只加 `pathFlags.len` 用于内部循环。S1 的前置就是 S0 的 ①②③④ 全过。
