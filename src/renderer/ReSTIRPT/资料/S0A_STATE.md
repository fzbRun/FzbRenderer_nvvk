# S0A 状态（交接）

## a 分支 / HEAD / 工作区
- 分支 `RT_02`；HEAD = 最近一次提交（见文末），工作区干净。
- 未提交的 `kActual` 插桩已 **revert**（做不到"默认关闭且零影响"：写 `debugBuffer[index].jSaveBits`
  会改 dump 第 19 列的内容，其它配置下无法保证零影响）。测量方法见 d。

## b S0 判据状态
| 判据 | 状态 |
|---|---|
| S0a ① 每跳消耗单值 {3} | **FAIL**（实测全集 {0,2,3}） |
| S0a ② 能量比 ∈[0.995,1.005] | **PASS**：0.999693（块中位 0.998394，analytic 关复用 4096 帧） |
| S0a ②b mode0/mode1 逐像素相等 | **未跑**（mode 开关未接到运行脚本） |

## c 实测数据（veach-ajar，关复用，4096 帧，按 matIdx 分组实测 BSDF 消耗）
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

## e 下一步（只有一件）
从该 dump 推出 **(material.type, 是否 δ 分支) → 消耗数** 的二维表，改 `bsdfSampleQuota`（改成二维查表），
重跑 ①（要求每个材质集合 = {3}）。

## f 之后
②b（mode0/mode1 逐像素相等）→ S0b（循环化，maxDepth 由 pushConst 控制）→ S0c（maxDepth=8：
无 NaN / top0.1% <5% 能量 / 方差随帧下降）。

## g 三条教训
1. **判据不能是"构造上成立"**——"总量 = 实际 + padding" 只有在表正确时才恒等，是循环论证。
2. **配额表必须由实测数据建**，不能按"首跳一次统计"外推；同一材质的不同分支消耗不同。
3. **会改变随机流位置的改动不能拿"逐字节"当判据**；要改用统计等价（能量比）或结构等价
   （同种子逐像素相等）。
