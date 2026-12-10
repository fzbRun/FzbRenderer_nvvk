# S0A 状态（交接）

## a 分支 / HEAD / 工作区
- 分支 `RT_02`；HEAD = 最近一次提交（见文末），工作区干净。
- 未提交的 `kActual` 插桩已 **revert**（做不到"默认关闭且零影响"：写 `debugBuffer[index].jSaveBits`
  会改 dump 第 19 列的内容，其它配置下无法保证零影响）。测量方法见 d。

## b S0 判据状态（2026-12-10 收口）
| 判据 | 状态 |
|---|---|
| S0a ① 每跳固定 3(BSDF)+1(lobe) | **PASS**：闭环回读实际消耗再补齐；`rngOverflow=quotaOverflow=0`（veach 64、analytic 4096、L=8 512/4096） |
| S0a ② 能量比 ∈[0.995,1.005] | **PASS**：0.999693（块中位 0.998394，analytic 关复用 4096 帧） |
| S0a ②b mode0/mode1 逐像素相等 | **PASS**：analytic 4096 帧，线性色 max_rel=3.75e-7（<1e-5）、采样列 6-10/15 逐位相同；PNG 仅 2 px 差 1 LSB（8bit 量化） |
| S0b maxPathLength=2/3 | **PASS**：analytic 4096 帧均为 `07B2983A…`（S0a 基线）；veach d2 仍 `DD1226…` |
| S0b maxPathLength=8 | **PASS**：无 NaN/Inf、top 0.1% = 2.109%（<5%）、HF 残差 512→4096 比 1.953（降噪） |

## c 实测数据（veach-ajar，关复用，4096 帧，按 matIdx 分组实测 BSDF 消耗）
> **2026-12-10 更正：下面这段结论作废。** 该 dump 的第 19 列会被第二跳覆盖（last-hop-wins），
> 按 x1 matIdx 分组看到的 {2,3} 是污染；hop 标记重测后每型单值。正确表见
> `VARIABLE_PATH_LENGTH_CONTRACT.md` §4「S0a ① 口径」。
13 个材质：**matIdx 3 / 9 = {2}**；**其余 11 个 = {2,3}**；**matIdx 15 = {0,2}**；并集 **{0,2,3}**。
⇒ **消耗量由 (material.type, 是否 δ 分支) 共同决定**：`{0,2}` 的材质是"δ 分支 0 个 / 非 δ 2 个"，
`{2,3}` 是"非 δ 2 个、某些命中点 3 个"。**配额表必须是二维的**，现在的 `bsdfSampleQuota`
（只按 type、按首跳统计）确认是错的。

## d 数据位置与续用
- `build/logs/restir_pt/s0a_k.txt`（~116 MB，在 build/ 下，**不进 git**）。
- 格式：第 1 行 = `frame seedBase W H cols=21`；此后每行一个像素 21 列：
  `0:x 1:y 2-4:hitPos 5:matIdx 6-8:radiance 9:W 10:pHat 11:matIdx2 12-14:linear RGB 15:pSource
   16:accept 17:pathDepth 18:hit2Save 19:jSaveBits(=实测 kActual 的 bit-cast float，按 uint32 读)
   20:|omega|`。
- 读法：`bits = a[:,19].astype(np.float32).view(np.uint32)`，再按 `a[:,5]`(matIdx) 分组取集合。
- **下一个会话要继续用它，不要删**（删了要重跑 4096 帧才拿得回来）。

## e 下一步
S1a（reservoir 换 112 B schema + initial 填 rcVertex）→ S1b（temporal replay）→ S1c（重连唯一化）。

## f 之后
S1 的验证边界：纯 BSDF 路径以撞灯结束，深度 4+ 撞灯概率 ~1e-6 ⇒ **L=8 的 replay 无法验证**。
S1 范围：L=3 做真正的 replay 验证（有信号）；L=4 只在大灯场景做结构验证；L=8 不验。

## g 三条教训
1. **判据不能是"构造上成立"**——"总量 = 实际 + padding" 只有在表正确时才恒等，是循环论证。
2. **配额表必须由实测数据建**，不能按"首跳一次统计"外推；同一材质的不同分支消耗不同。
3. **会改变随机流位置的改动不能拿"逐字节"当判据**；要改用统计等价（能量比）或结构等价
   （同种子逐像素相等）。

## h 已修 bug（S0b，2026-12-10）
- **症状**：`BSDF_SAMPLE` 早期返回（非法 GGX 微法线 / 背面半程向量 / G2<=0）时只写 `bsdf=0, pdf=1`，
  **不写 `incidence`**；旧 initial 直接拿 `surface.incidence` 的未初始化值 `normalize` 后继续 trace，
  等于沿一条陈旧方向采光。
- **影响**（veach-ajar / depth3 / 64 帧）：x1=roughConductor 的 4154 px `omega` 差 ~1e-7；
  52 px 产生 ≤0.49 的**伪间接能量**（旧 radiance>0，新=0）。
- **修法**：S0b 循环里把 `cur` / `next` 的 `bsdf/pdf/incidence` 显式清零；无效样本 → NaN 方向 → 终止路径。
- **归因证据**：把"清零"只加在**旧 depth3 代码**上，PNG 与新循环**逐字节相同**（`FB4B7D2C…`），
  证明差异只来自这次未定义读，不是循环化/循环 rewritten 的副作用；analytic 基线 `07B2983A…` 两版一致。
