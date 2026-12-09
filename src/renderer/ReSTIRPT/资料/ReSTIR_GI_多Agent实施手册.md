# ReSTIR GI 多 Agent 实施手册

> **这是系列第三份文档，三份分工不要搞混：**
>
> | 文档 | 回答的问题 |
> |---|---|
> | [ReSTIR_PT_资料整理.md](ReSTIR_PT_资料整理.md) | **理论**：RIS/GRIS 为什么对、公式怎么推、MIS 权重怎么来 |
> | [ReSTIR_工程落地指南.md](ReSTIR_工程落地指南.md) | **工程**：这个仓库里代码长什么样、数据布局、pass 图、API、已知缺陷 |
> | **本文** | **怎么组织多个 agent 把它一步步做出来** |
>
> 本文只写"怎么干"，不重复理论与代码细节；遇到公式查第一份，遇到 API 查第二份。

> **记号差异（跨文档阅读必看）**：理论文档用 $c$ 表示**置信度**、$c_{cap}$ 表示其上界，用 $M$ 表示**本轮候选数**；工程指南与本文沿用 ReSTIR 的历史写法，统一用 $M$（受 $M_{cap}$ 限制）。这是**同一个量的两种命名传统，不是三个量**。看到老代码里的 `M` 时先判断它指哪一个——判据：**合并时无条件相加的是置信度**。

---

## 0.0 状态声明（2026-12-08 修订，先读这一节）

**GI 那一轮已经做完了。** 代码在 `src/renderer/ReSTIRGI2/`，注册名 `ReSTIR_GI2`，已入库并通过验证（`README.md` 里有当前状态、冻结基线、已知限制）。本文的 M0–M5 与附录 A 的判据是**那一轮跑出来的**，因此：

- 文中所有标着"实测 PASS / 0.9701 / SHA256 …"的数值都是 **GI 的历史基线**，**不是 PT 的准入标准**，照抄会误判。
- §0 的"目录结构 / 只有一个 `.slang`"、§6.2 M0 的"注册四处还没做"、§7 的里程碑划分，都按 **GI 那一轮的状态**写的；做 PT 前请看下面的替换表。

**下一轮（ReSTIR PT）沿用同一套流程，但替换这四处：**

| 项 | 本文（GI 那一轮） | 做 PT 时改成 |
|---|---|---|
| 目标目录 | 新建 `src/renderer/ReSTIRGI2/` | `src/renderer/ReSTIRPT/`（**已存在**，里面只有 `资料/`，代码直接放进去） |
| 类型名 | `ReSTIR_GI2`（已注册） | `ReSTIR_PT`（`RendererTypeMap` 里**尚未占用**，四处注册仍要自己做） |
| shader | 单文件 `ReSTIR_GI2.slang` 两入口 | 分 pass 多文件（照 GI2 的 5 个文件：`common / initial / temporal / spatial / shade`） |
| 里程碑 | M0–M5（骨架→蓄水池→时间→空间→Jacobian→性能） | M0 骨架+GBuffer → M1 canonical 路径 + `f·W` → M2 temporal(Talbot) → M3 spatial(防pairs) → M4 hybrid shift + J → M5 shade/离线均值 → M6 性能 |
| 参考基线 | GI2 的 README 数字 | **PT 没有现成基线**，第一步就得自己建（见 §8.3 修订） |

**已经失效、别再照做的**（下面各节已就地改正，这里列清单便于检索）：

| 原条目 | 现在的事实 |
|---|---|
| "改 shader 先删 `.spv`" | GI2/PT 走 `compileSlangShader(path, {})`，**每次从源码编译、不读不写 `.spv`**；删了没有任何效果。带 mtime 缓存的那个重载目前没有调用点 |
| 日志 `_bin/Release/log_FzbRenderer_nvvk.txt` | 该文件当前**不存在**（程序启动才创建）；且 `logger.hpp:160` `m_fileFlush=false`，`Stop-Process -Force` 时尾部可能没落盘。**别把"日志里没 Error"当判据** |
| 参考图 `reference.png` | PT 的钩子存的是 **`pt_reference.png`**，触发用 `<saveFrame>` 或 env `PT_SAVE_FRAME`；`<maxFrames>` **不从 xml 解析** |
| `frameIndex == saveFrame` | 现行 GI2/PT 都是 **`== saveFrame + 1`**（LPV 那套 `==` 已过时） |
| `build/logs/restir_gi2/SPEC.md` | **`SPEC.md` 确实不存在**，必须重建；但**目录本身还在**（`build/` 被 gitignore），里面有 `VERIFY_canonical_mis.md`、`BRIEF.md`、`REVIEW.md` 与 6 个验收脚本（`shot*.ps1`、`stat.py`、`cmp_reuse.py`、`canv_check.py`），**可以直接复用**。被删的只是约 24 GB 的 png 与逐帧日志 |
| 附录 A 的判据 | 全部依赖 `RESTIR_GI2_DEBUG_DUMP=1`（dump 默认关），且只在 saveFrame 帧写。**没有这一步，所有不变量判据都拿不到数** |

---

## 0 一分钟上手

**你要做的事**：在 `FzbRenderer_nvvk` 里实现 **ReSTIR GI**（ReSTIR PT 留到下一轮）。做法是组织 1 个 orchestrator（你自己）+ 4 个 worker agent，按 6 个里程碑推进。

> 本节写于 **GI 那一轮**。如果你是在读它做 PT，先看 §0.0 的状态声明与替换表——流程和角色完全通用，**只有目录名、类型名、shader 文件划分、里程碑命名要换**。

**你现在只需要记住这五条**：

1. **任意时刻只有一个 agent 写代码**（coder），其余都是只读。这是硬规则，不是建议。
2. **每个里程碑结束必须过一次"机器判定"**（编译 / 出图 / 日志 / 像素差），不通过不进下一个。
3. **C++ 与 Slang 的共享结构体是唯一真相**，两边必须同时改；改完必须重新编译并出图，否则一定漂移。
4. **改 shader 就要看 stderr 的 `[SlangCompile]` 与 `Error compiling`**；编译失败不会中断程序，只会静默用空 module（现行 GI2/PT 每次从源码编译，不经过 `.spv` 缓存，所以"删 `.spv`"对它们无效——见 §0.0）。
5. **不碰 GBK 文件**（`Renderer.cpp` 除外，且只改 4 行 ASCII）。

**执行顺序**：

```
Phase 0  并行侦察   → spec-guard 出 SPEC.md，你出 STATUS.md
Phase 1  M0 编码     → coder
Phase 2  M0 验证     → verifier   ← gate，不过就回 Phase 1
Phase 3  M0 审查     → reviewer
         ... 对 M1..M5 重复 Phase 1-3 ...
Phase 4  收尾        → 你（orchestrator）做 diff 集成评审
```

**目标代码位置**（本手册的默认假设，见 §11.1 的替代方案）：

```
src/renderer/ReSTIRGI2/            ← 已建成（全 UTF-8），这就是 GI 那一轮的产物
    ReSTIR_GI2.h / .cpp            ← 类定义 + 主机侧（管线、描述符、env 解析、dump 读回）
    ReSTIR_GI2Shaderio.h           ← C++/Slang 共享结构体 + 30 余行 static_assert
    shaders/ReSTIR_GI2_common.slang    ← 共用函数（BSDF、光源采样、Jacobian、MIS）
    shaders/ReSTIR_GI2_initial.slang   ← Pass 1 初始候选
    shaders/ReSTIR_GI2_temporal.slang  ← Pass 2 时间复用
    shaders/ReSTIR_GI2_spatial.slang   ← Pass 3 空间复用
    shaders/ReSTIR_GI2_shade.slang     ← Pass 4 着色
    shaders/createGBuffers.slang       ← 只写速度的光栅 pass
```

> **注意**：不是本文原版的"一个 `.slang`、两个 entry point"。GI 实施过程中拆成了 5 个 pass 文件（每个一个入口），因为单文件里 pass 的 push constant 复用太容易出错。PT 照这个分法。

注册类型名 `ReSTIR_GI2`（**已完成**：`Renderer.cpp:13/:32/:50/:71` + `rendererInfo.xml:6/:69-86`）。**现有 `src/renderer/ReSTIRGI/` 保持不动**，用作同场景 A/B 对照——**但只在 `ReSTIR_Test_Scene` 上有效**：现有实现把 9×9 面光与墙面 AABB 硬编码在代码里（工程指南附录 D1），换场景它渲的是错的东西，不能当基线。

---

## 1 任务画像与失败模式

这一节解释**为什么**要这样分工。你有 6 个具体的坑，每个坑对应后面一个机制。

| # | 失败模式 | 典型症状 | 对应机制 |
|---|---|---|---|
| F1 | **上下文被吃掉** | coder 读了构建日志 + 三个大文件后，开始"忘记"前面的结构体定义，写出来的字段名对不上 | 验证交给 **verifier**（独立上下文）；coder 只做增量构建，不读全量日志 |
| F2 | **C++/Slang 结构体漂移** | 参数怎么调都没反应；或画面随机乱闪；`M` 热图恒为 0 | **单写者** + `SPEC.md` 契约 + verifier 的"字段偏移核对"步骤 |
| F3 | **理论写错** | 画面"看起来还行"但收敛到偏亮/偏暗；边缘出现亮暗梯度 | **spec-guard** 先出契约再编码，事后按契约审计 |
| F4 | **GBK 文件被写坏** | 中文注释变乱码、编译报奇怪的语法错、`git diff` 整文件红 | **文件所有权矩阵** + 只读区；`Renderer.cpp` 只做 4 行机械编辑 |
| F5 | **Slang 静默失败** | 改了 shader 完全没效果；或程序跑起来但画面全黑 | 验证清单强制查 `Error compiling` / `VUID`，并确认 **stderr** 里目标 shader 的 `[SlangCompile]` 行；改 shader 前删 `.spv` |
| F6 | **自己审自己** | coder 认为"我写对了"，其实是它理解错了理论 | 独立的 **reviewer** 只读评审，按 `SPEC.md` 逐条对照 |

**还有一条 F7：跳过验证直接往下写。** 这是最常见的死法——六个 pass 写完才发现第一个 pass 就错了，然后无法二分定位。机制：**gate 不过不许进下一个里程碑**，这是 orchestrator 的唯一硬权力。

> **为什么不用 `workflow` 工具？** 因为这条任务链**高度串行**（共享头文件、串行构建、里程碑依赖）。`workflow` 适合"多份独立工作 fan-out 到很多 agent"，而这里任意并行写代码都会破坏 F2/F4。只有 Phase 0 的两个只读任务是可并行的，用普通 `subagent` 即可。

---

## 2 角色设计

### 2.1 总表

| 角色 | 读写权限 | 输入 | 产出 | 何时使用 |
|---|---|---|---|---|
| **orchestrator** | 可写（仅 `build/logs/restir_gi2/**`、`rendererInfo.xml`） | 本文 | `STATUS.md`、派单、最终集成 | 全程 |
| **spec-guard** | **只读** | 理论 md、`doc13.txt` | `SPEC.md` + 2 次审计报告 | Phase 0；M1 前、M3 前各一次审计 |
| **coder** | **唯一写者** | 工程 md、`SPEC.md`、`STATUS.md` | 目标目录代码 | 每个里程碑一次（**新上下文**） |
| **verifier** | 只读（+写自己的报告） | exe、日志、快照 | `VERIFY_M<n>.md` | 每个里程碑一次 |
| **reviewer** | **只读** | `git diff`、`SPEC.md` | `REVIEW_M<n>.md` | 每个里程碑一次（可与下轮 Phase 0 并行） |

### 2.2 orchestrator（你）

**职责**：唯一决策者。派单、维护 `STATUS.md`、控制 gate、最后做 diff 集成评审、必要时回退。

**必须做的四件事**：
1. 每次派单**只派一个里程碑**，并在 prompt 里写清"本里程碑**只做什么**、**不做什么**"。
2. 每轮结束后**亲自看** `git status` 与 `git diff --stat`，确认 coder 没有越界改文件。
3. 维护 `STATUS.md`（模板见 §4.2），它是 coder 的唯一进度真相。
4. gate 不过时，**不要自己下场改代码**——把 `VERIFY_M<n>.md` 原样发给 coder 让它修。你自己改会让"谁改了什么"失去追溯。

**绝对不要做**：替 coder 写生产代码、凭印象宣布"应该没问题了"、跳过一个里程碑。

### 2.3 spec-guard（理论守门员）

**职责**：把理论文档翻译成**代码级契约**，并在编码后审计代码是否违反契约。它是唯一有权说"你这个 MIS 写错了"的角色。

**输入**（读这些，不要读别的）：
- 理论 md §7（路径复用与 ReSTIR GI）、§6.2（Jacobian 的两条规则）、§8（GRIS，先读 §8.1–§8.4 即可）
- `build/logs/restirpt_digest/doc13.txt` —— ReSTIR GI 2021 论文原文（核对公式用）

**产出**：`build/logs/restir_gi2/SPEC.md`，逐条给：

```
符号 | 数学定义 | 代码里叫什么 | 量纲/单位 | 取值范围 | 不变量 | 常见错法 | 依据（论文 Eq 号）
```

必须覆盖的符号（缺一不可）：`p̂`、`p̂_{←i}`、`w_i`、`W`、`M`、`weightSum`、`m_i`、`|R|`、`J`、`cos`、`d`、`radiance`、`throughput`、`f`。

**两次审计**（都只读）：
- **审计 A（M1 后）**：蓄水池语义与归一化。重点：`weightSum` 的双重身份、`FinalizeGIResampling` 的分母、无效样本是 0 权重还是跳过。
- **审计 B（M3 后）**：MIS 与 Jacobian。重点：`m_i` 用的是哪一族、几何项用的哪个接收点、`J` 的分子分母方向。

**禁令**：不写代码、不改任何文件（除自己的 `SPEC.md` 与审计报告）。

### 2.4 coder（唯一的写者）

**职责**：按里程碑写代码。

**每个里程碑都是一个新 coder 实例**（新上下文），输入固定四样：工程 md 的对应章节 + `SPEC.md` + `STATUS.md` + 你要它改的**具体文件清单**。

**它必须遵守的输出纪律**（写进 prompt）：
1. 先读要改的文件**再**改；改动用最小 diff。
2. **C++ 与 Slang 共享结构体必须同一轮改完**，并在回复里列出"改了哪几个字段、两边是否一致"。
3. 改完 `.slang` **必须删掉同名 `.spv`**。
4. 自测构建（**用绝对路径，别依赖 cwd**）：`cmake --build C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\build --config Release --target FzbRenderer_nvvk`（增量）。构建失败自己修，最多 3 轮；仍失败就停下报告，不要硬改架构。
5. **不碰**：`src/renderer/ReSTIRGI/**`、`src/main.cpp`、`src/common/**`、`third_party/**`、其它渲染器目录。
6. `src/renderer/Renderer.cpp` 只在 M0 改一次（4 行），且**只插入 ASCII 文本**，改完立即构建确认没坏编码。

**为什么每个里程碑换新 coder**：M0 到 M5 合计 2000+ 行代码，单实例上下文必然溢出，届时它会开始"忘记"结构体定义（F2）。用 `STATUS.md` 交接比让一个 agent 硬撑更稳。

### 2.5 verifier（验证者）

**职责**：只做"客观事实采集"，不做判断之外的修改。

**固定动作**（每个里程碑都做）：
1. **构建**（绝对路径）：`cmake --build C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\build --config Release --target FzbRenderer_nvvk`，记录是否成功。
2. **清理缓存**：若本轮改过 `.slang`，删除对应 `.spv`。
3. **运行**：设环境变量 `RESTIR_GI2_SAVE_FRAME=<帧号>`，启动 `_bin/Release/FzbRenderer_nvvk.exe`，等快照出现或超时 **90 s**，然后 `Stop-Process`。
4. **看日志**：grep `Error compiling`、`VUID`、`ERROR`。任何一条命中即**失败**。`[SlangCompile]` 是正常编译进度行、且走 stderr 不进 `log_*.txt`，**不能**当失败条件。
5. **看快照**：文件存在、尺寸对、非纯黑（平均亮度 > 阈值）。
6. **比对**（M1 起）：与参考图算平均绝对差 / 相对亮度比。
7. **写报告** `VERIFY_M<n>.md`：逐条判据 → PASS/FAIL + 证据（日志片段、数值）。

**禁令**：不改 `src/`；不"顺手修一下"；FAIL 时只报告，不尝试修复。

### 2.6 reviewer（评审者）

**职责**：独立代码审查，按 `SPEC.md` 逐条对照 + 仓库约定。

**输出格式**（沿用仓库审查规范）：
```
文件:行 | 触发条件 | 为什么现有代码会失败 | 建议改法 | 置信度 | 违反 SPEC 哪一条
```

**重点看**：理论违规（MIS 权重、Jacobian 方向、`weightSum` 语义）、GBK 越界改动、资源生命周期（buffer 重建/销毁）、描述符绑定与 shader 声明是否一致、`M` 记账。

**禁令**：只读，不改代码。

---

## 3 权限与并发规则

### 3.1 只读区 vs 可写区

| 区 | 路径 | 谁能写 |
|---|---|---|
| **只读（任何人不得写）** | `src/renderer/ReSTIRGI/**`、`src/main.cpp`、`src/common/**`、`src/feature/**`（除 `PathTracing/shaders` 只读）、`third_party/**`、两份参考 md | 无人 |
| **coder 独占** | `src/renderer/ReSTIRGI2/**` | coder |
| **coder 一次性** | `src/renderer/Renderer.cpp`（M0 的 4 行） | coder |
| **orchestrator 独占** | `rendererInfo/rendererInfo.xml`、`build/logs/restir_gi2/STATUS.md` | orchestrator |
| **各自独占** | `SPEC.md` / `VERIFY_M*.md` / `REVIEW_M*.md` | 对应角色 |

`rendererInfo.xml` 归 orchestrator 的原因：verifier 生成参考图时也要改它，如果 coder 也改就会打架。**所有 xml 改动由 orchestrator 统一做，并在完成后还原。**

### 3.2 并发规则（四条）

1. **写者唯一**：同一时刻只有 coder 能改 `src/`。spec-guard / verifier / reviewer 可与 coder **并行只读**（它们不会被写操作影响，因为读的文件此时不变）。
2. **构建串行**：MSBuild 会锁 obj 目录。规则：coder 自测构建 → 回合结束 → verifier 才构建。**不要让两个 agent 同时跑 `cmake --build`。**
3. **快照文件名唯一**：避免 verifier 读到上一轮的旧图。M0 只实现 `RESTIR_GI2_SAVE_FRAME`，输出名固定为 `restir_gi2_snapshot.png`（见 §8.1），所以每轮验证前由 verifier 先删除旧图（§8.2 就是这么做的）；以后若要保留多张，再用 `restir_gi2_snapshot_M3_a.png` 这类带后缀的名字。
4. **交接物只替换不追加**：`STATUS.md` 每轮整篇重写（不追加历史），否则 coder 会读到过期信息。

### 3.3 冲突检测（orchestrator 每轮必做）

```powershell
git -C C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk status --short
git -C C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk diff --stat
```

判定：
- 出现 `src/renderer/ReSTIRGI2/` 之外的新改动 → **coder 越界**，要求回退。
- 出现 `M` 个文件的整文件 diff（而不是局部） → **可能写坏了编码**，立即检查。
- `_bin/`、`build/` 出现改动 → 正常（构建产物），但**不要提交**。

---

## 4 交接物（4 个文件）

统一放在 `build/logs/restir_gi2/`。它们的作用是**让新实例的 coder 在 30 秒内恢复上下文**。

### 4.1 SPEC.md（spec-guard 产出）

```markdown
# ReSTIR GI 契约
## 1 符号表
| 符号 | 数学定义 | 代码变量 | 量纲 | 范围 | 不变量 | 常见错法 | 依据 |

## 2 估计器
（写清 out = ? 的完整式子，逐项标注每个量用哪个变量取）

## 3 蓄水池语义
weightSum 的两种身份分别对应哪个阶段；M 的三重身份；Finalize 的分母到底是什么。

## 4 MIS
本实现用哪一族（Talbot / uniform pairwise / defensive pairwise），给出 |R|=1 的化简式。

## 5 Jacobian
J 的公式、分子分母各是哪个接收点、正反向约定、无效判定。

## 6 违规清单
逐条列出"看到这样的代码就是写错了"的特征，供 reviewer 直接勾选。
```

### 4.2 STATUS.md（orchestrator 维护，每轮整篇重写）

```markdown
# 进度
- 当前里程碑：M2（时间复用）
- 已完成：M0 ✅ M1 ✅
- 本轮目标：接上 temporal reuse pass
- 已存在的文件与职责（一句话/个）：
  - ReSTIR_GI2Shaderio.h：GIReservoir + PixelData + 绑定枚举 + static_assert 偏移表
  - shaders/ReSTIR_GI2_common.slang / _initial / _temporal / _spatial / _shade：每个文件一个入口
  - ...
- 关键决策（不要推翻）：
  - reservoir 走 structured buffer，`static_assert` 钉死偏移（本仓库是 scalar layout，不是 std430）
  - 光源列表走 `SceneInfo.lights[]`（`areaLightsBuffer` 已删除，见工程指南修订记录）
- 已知问题 / 待确认：
  - ...
- 下一轮不要做：不要动 shade 的 tone mapping；不要改 xml 参数名
```

### 4.3 VERIFY_M<n>.md（verifier 产出）

```markdown
# M<n> 验证
| # | 判据 | 期望 | 实测 | 结论 |
|---|---|---|---|---|
| 1 | 增量构建 | 成功 | 成功 | PASS |
| 2 | 日志无 Error compiling | 0 条 | 0 条 | PASS |
| 3 | 快照存在且非黑 | 平均亮度 > 0.02 | 0.31 | PASS |
| 4 | 与参考图相对亮度差 | < 2% | 5.4% | FAIL |
## 证据
（日志片段 / 数值 / 图片路径）
## 结论
FAIL —— 判据 4 不达标，疑似 p̂ 记账错误（参考 SPEC §2）
```

### 4.4 REVIEW_M<n>.md（reviewer 产出）

```markdown
# M<n> 代码评审
## 结论
通过 / 有条件通过 / 不通过
## 问题
| 严重度 | 文件:行 | 触发条件 | 为什么失败 | 建议改法 | 违反 SPEC | 置信度 |
## 已确认正确的部分
（避免下一轮重复审）
```

---

## 5 编排时序

### 5.1 全景

> **Phase 0 的第 0 步（orchestrator 亲自做）**：先建交接物目录，否则并行派发的两个 agent 会抢着建、或写文件失败：
> ```powershell
> New-Item -ItemType Directory -Force -Path "C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\build\logs\restir_gi2" | Out-Null
> ```

```
           ┌──────────────────────────────────────────────┐
Phase 0    │ orchestrator: 建目录 + 建 STATUS.md            │
           │ spec-guard:  出 SPEC.md      （可并行）        │
           └───────────────────┬──────────────────────────┘
                               ▼
           ┌──────────────────────────────────────────────┐
Phase 1    │ coder(M0): 写代码 + 自测增量构建               │
           └───────────────────┬──────────────────────────┘
                               ▼
           ┌──────────────────────────────────────────────┐
Phase 2    │ verifier: 构建 → 清理 .spv → 跑 → 日志 → 快照 │
           │           → 写 VERIFY_M0.md                   │
           └───────┬───────────────────────┬──────────────┘
               FAIL│                    PASS│
                   ▼                       ▼
        ┌──────────────────┐   ┌──────────────────────────┐
        │ send_message 回   │   │ reviewer: 读 diff + SPEC  │
        │ 同一个 coder 修   │   │ → REVIEW_M0.md           │
        └────────┬─────────┘   └───────┬──────────┬───────┘
                 │                  高危│      无高危│
                 └──────► Phase 1 ◄─────┘          ▼
                                          ┌──────────────────┐
                                          │ 更新 STATUS.md    │
                                          │ 进入 M1（Phase 1）│
                                          └──────────────────┘
```

### 5.2 每轮的 gate 定义

| Gate | 判定者 | 通过条件 | 不过怎么办 |
|---|---|---|---|
| **G1 编译** | coder 自测 | `cmake --build` 返回 0 | coder 继续修（同一实例，最多 3 轮） |
| **G2 可运行** | verifier | 进程能起、快照文件产生、日志无 `Error compiling` / `VUID` | 回 coder；**先查 `.spv` 与结构体对齐** |
| **G3 判据达标** | verifier | `VERIFY_M<n>.md` 全 PASS | 见 §5.3 分流 |
| **G4 评审通过** | reviewer | 无"高危"问题 | 回 coder 修，修完**重新走 G2/G3** |

### 5.3 FAIL 分流决策树（重要）

verifier 报 FAIL 时，**先判断是"实现错"还是"理解错"，再决定派给谁**：

```
FAIL
├─ 编译不过 / 崩溃 / 全黑
│    → 实现问题 → send_message 回同一个 coder
│
├─ 能出图，但数值/图像不达标
│    ├─ 症状是"整体偏亮/偏暗/梯度/重复计数"
│    │    → 可能理解错 → 先让 spec-guard 做一次短审计（只读）
│    │      审计结论＝代码违反 SPEC → 回 coder 修
│    │      审计结论＝SPEC 本身含糊 → 更新 SPEC.md，再回 coder
│    │
│    └─ 症状是"噪声大/收敛慢/firefly"
│         → 通常是参数或方差问题 → 回 coder 调整，不必审计
│
└─ 判据本身测不出来（脚本/环境问题）
     → verifier 自己修验证脚本，不惊动 coder
```

**关键原则**：不要因为"看起来差不多"就放过。ReSTIR 的典型 bug 是**收敛到错的地方**，而不是画面难看。§8.4 给了收敛测试的具体做法。

### 5.4 同一实例 vs 新实例

| 场景 | 做法 | 理由 |
|---|---|---|
| verifier 报 FAIL，需要小修 | `send_message` 给**同一个 coder** | 它已有代码上下文，省掉重读 |
| 进入**下一个里程碑** | **新开 coder 实例** + `STATUS.md` | 防止上下文溢出导致 F2 |
| coder 开始"重复读同一个文件""字段名前后不一致" | 立刻换新实例 | 上下文已经漂了 |
| reviewer 报高危且涉及架构 | orchestrator 先更新 `STATUS.md` 的"关键决策"，再派新 coder | 避免新实例推翻已定决策 |

### 5.5 时间预算（参考）

| 阶段 | 单轮耗时 | 说明 |
|---|---|---|
| Phase 0（并行） | 10–20 min | 两个只读任务 |
| Phase 1 编码 | 15–40 min | 取决于里程碑 |
| Phase 2 验证 | 5–15 min | 构建占大头（增量构建通常 1–3 min） |
| Phase 3 评审 | 10–20 min | 只读 |
| **单个里程碑** | **40–90 min** | 含可能的 1–2 次返工 |

6 个里程碑整体约 5–9 小时墙钟时间。**不要试图压缩验证环节**——那是唯一能防住"六个 pass 全错"的环节。

---

## 6 可直接复制的 prompt 模板

以下是给 `subagent` 工具的 prompt。`<尖括号>` 是你要替换的变量。**每个模板都假定 agent 不共享你的上下文**，所以路径与约束必须写全。

### 6.1 spec-guard（Phase 0，只读）

```
你是一名图形学理论审校者，只读不改任何文件。

## 任务
为「在 FzbRenderer_nvvk 中实现 ReSTIR GI」产出一份代码级契约 `SPEC.md`。

## 必读（只读这些，不要读别的）
1. C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\src\renderer\ReSTIRPT\资料\ReSTIR_PT_资料整理.md
   —— 重点 §6.2（Jacobian 两条规则）、§7（路径复用与 ReSTIR GI）、§8.1–§8.4（GRIS 基础）
2. C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\build\logs\restirpt_digest\doc13.txt
   —— ReSTIR GI 2021 论文原文抽取文本，核对公式用

## 产出
写文件：C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\build\logs\restir_gi2\SPEC.md
严格按以下六节，缺一不可：
1. 符号表：符号 | 数学定义 | 代码变量 | 量纲/单位 | 范围 | 不变量 | 常见错法 | 依据(论文 Eq 号)
   必须覆盖：p̂、p̂←i、w_i、W、M、weightSum、m_i、|R|、J、cos、d、radiance、throughput、f
2. 估计器：out = ? 的完整式子，逐项标注用哪个变量取
3. 蓄水池语义：weightSum 的两种身份各对应哪个阶段；M 的三重身份；Finalize 的分母是什么
4. MIS：本实现建议用哪一族，给出 |R|=1 的化简式
5. Jacobian：公式、分子分母各是哪个接收点、正反向约定、何时判无效
6. 违规清单：逐条写"看到这样的代码就是错了"的可勾选特征（至少 12 条）

## 硬性要求
- 公式必须与论文一致；不一致的地方标注「待确认」并给出你看到的原文片段。
- 不写代码，不改 `src/` 下任何文件，只写 SPEC.md。
- 每条结论标出处（论文 Eq 号 或 理论 md 节号）。

## 汇报
说明：读了几页、共列了多少条不变量/违规项、哪些点拿不准。
```

### 6.2 coder（每个里程碑一次）

```
你是本次唯一可以写代码的 agent。请实现里程碑 M<n>。

## 项目
C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk —— Vulkan + Slang 渲染器（nvpro_core2）。
构建：cmake --build C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\build --config Release --target FzbRenderer_nvvk
产物：_bin/Release/FzbRenderer_nvvk.exe    日志：_bin/Release/log_FzbRenderer_nvvk.txt（**程序启动后才创建**；被强杀时尾部可能未落盘）

## 必读
1. build\logs\restir_gi2\SPEC.md        ← 理论契约，必须严格遵守
2. build\logs\restir_gi2\STATUS.md      ← 当前进度与已定决策，不要推翻
3. src\renderer\ReSTIRPT\资料\ReSTIR_工程落地指南.md 的以下章节：
   §2（基座 API）、§3（reservoir 布局）、§4（pass 图）、§5（场景数据），再按里程碑加读：
   M1 加 §3.5（M 的语义）与 §11.1（模式开关）；M2 加 §7.2（GI Jacobian）、§9.2（邻域检验）；
   M3 加 §8（MIS 三族）；M4 加 §7.3（拒绝/clamp）、§9.3（bias correction）；M5 加 §10（性能工程）
4. 要改的文件本身（先读再改）

## 本里程碑做什么
<在此粘贴 §7 对应里程碑的「做什么」>

## 本里程碑不做什么
<在此粘贴「不做什么」>

## 输出纪律（必须遵守）
1. 最小 diff；不要顺手重构、不要改命名、不要动其它渲染器。
2. **C++ 与 Slang 共享结构体必须同一轮改完**，并在汇报里列出改了哪些字段、两边是否一致。
3. 改完 .slang 不需要删 `.spv`（现行 GI2/PT 走 `compileSlangShader(path, {})`，每次从源码编译）；但**必须**把 stderr 重定向到文件，确认里面没有 `Error compiling`——编译失败不中断程序，只会静默用空 module。
4. 自测增量构建，失败自己修最多 3 轮；仍失败就停下报告，不要改架构。
5. 绝不整文件重写 GBK 文件；`src/renderer/Renderer.cpp` 只允许插入 4 行 ASCII。
6. 不碰：src/renderer/ReSTIRGI/**、src/main.cpp、src/common/**、third_party/**、其它 renderer 目录。

## 汇报
- 改了哪些文件（逐个列出，附一句话说明）
- 共享结构体的两边一致性确认
- 构建结果
- 你拿不准的地方（写"待确认"，不要猜着写）
```

### 6.3 verifier（每个里程碑一次，只读）

```
你是验证者，只读。不要修改 src/ 下任何文件，不要"顺手修一下"。

## 任务
验证里程碑 M<n> 是否达到验收判据，产出 build\logs\restir_gi2\VERIFY_M<n>.md
（项目根 = C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk；下文相对路径都相对它）

## 固定流程
1. 构建：cmake --build C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\build --config Release --target FzbRenderer_nvvk
2. 启动 exe 时**把 stderr 重定向到文件**（`2> build\logs\stderr.txt`）——`[SlangCompile]` 与 `Error compiling` 只走 stderr，不进 `log_*.txt`
3. 删除旧的快照文件，避免读到旧图
4. 设环境变量 RESTIR_GI2_SAVE_FRAME=<帧号，通常 30>，
   启动 _bin\Release\FzbRenderer_nvvk.exe，
   轮询等待快照 png 出现（最多 90 秒），然后 Stop-Process 杀掉进程
5. 读日志 `_bin\Release\log_FzbRenderer_nvvk.txt`（**跑过一次之后才存在**）+ 上一步的 stderr 文件：
   grep `Error compiling`、`VUID`、`ERROR`；任何一条命中即为 FAIL
   （日志是 `m_fileFlush=false` 的缓冲写，Stop-Process 可能丢尾部——**以 stderr 为准**，
     或改用 `CloseMainWindow()` 让它自己退出）
6. 检查快照：存在、尺寸 = `rendererInfo\rendererInfo.xml` 的 `<resolution>`（当前 1280×720）、平均亮度 > 0.02（非纯黑）
7. <M1 起> 与参考图比较：用 PowerShell + System.Drawing 计算平均绝对差与相对亮度比
8. <M2 起> 收敛测试：按 §8.4 对 N = 16/32/64/128/256 各跑一次（每轮重启 exe、用 `RESTIR_GI2_SAVE_FRAME` 指定帧），看 MSE 是否单调下降

## 验收判据（逐条判 PASS/FAIL）
<粘贴 §7 该里程碑的判据>

## 报告格式
| # | 判据 | 期望 | 实测 | 结论 |
+ 证据（日志片段、数值、图片路径）
+ 结论（PASS / FAIL + 一句话定位建议）

## 禁令
- 不改 src/
- 不因为"差一点点"就判 PASS
- FAIL 时不要尝试修复，只报告
```

### 6.4 reviewer（每个里程碑一次，只读）

```
你是独立代码评审者，只读，不改代码。

## 任务
评审里程碑 M<n> 的改动，产出 build\logs\restir_gi2\REVIEW_M<n>.md
（项目根 = C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk；下文相对路径都相对它）

## 必读
1. build\logs\restir_gi2\SPEC.md（契约，逐条对照）
2. `git -C C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk diff` 与 `git -C C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk status --short`
3. src\renderer\ReSTIRPT\资料\ReSTIR_工程落地指南.md 的 §3（对齐）、§8（MIS）、附录 D（已知缺陷）

## 重点检查
- 理论违规：MIS 权重用的是哪一族、几何项用的哪个接收点、Jacobian 方向、weightSum 语义
- C++ / Slang 结构体字段与偏移是否一致（逐字段核对）
- 资源生命周期：buffer / image 的创建、重建、销毁是否配对
- 描述符绑定号与 shader 里 [[vk::binding(N)]] 是否一致
- 是否越界改了只读区（src/renderer/ReSTIRGI/**、main.cpp、common/**）
- 是否整文件重写了 GBK 文件
- M 的记账是否自洽（合并时 M 相加、cap 是否生效）

## 输出格式（每条问题）
文件:行 | 触发条件 | 为什么现有代码会失败 | 建议改法 | 违反 SPEC 哪一条 | 置信度
不确定的标「待确认」，不要当事实上报。

## 结论
通过 / 有条件通过 / 不通过 + 最严重的 3 条
```

### 6.5 追问/返工模板（`send_message` 给已有实例）

```
验证没通过。报告在 build\logs\restir_gi2\VERIFY_M<n>.md，请只看"结论"与"证据"两部分。

要求：
1. 先复述你理解的失败原因（一句话），再动手。
2. 只改与本问题相关的代码，不要顺手改别的。
3. 改完自测增量构建，并说明"为什么这次会通过"。
4. 如果判断问题出在 SPEC.md 本身（理论上理解错了），停下来告诉 orchestrator，不要自己改 SPEC。
```

---

## 7 里程碑 M0–M5

每个里程碑都按同一个骨架写：**目标 / 做什么 / 不做什么 / 验收判据 / 失败回退**。派单时把「做什么 / 不做什么 / 验收判据」三段原样贴进 coder 的 prompt。

> 各里程碑的验收判据以**附录 A（2026-12-06 重标定版）**为准；下文各节的判据表为历史记录，绝对阈值部分已降级为「观察」。

---

### M0 骨架：能出图

**目标**：一个最小可跑的 ReSTIR GI 渲染器——光栅速度 pass + 初始 GI 样本 pass + 着色 pass，光源从场景自动收集。此时**还没有任何复用**，数学上等价于"每帧 1 spp 的 NEE 直接光"，用来验证管线与数据流。

**做什么**（全部在 `src/renderer/ReSTIRGI2/`；做 PT 时换成 `src/renderer/ReSTIRPT/`）：
1. `ReSTIR_GI2Shaderio.h`：`GIReservoir`（per SPEC §3）、`PixelData_ReSTIR_GI2`、`ReSTIR_GI2Constant`（≤256 B）、绑定枚举，以及**逐字段 `static_assert(offsetof)`**（scalar layout，不是 std430）。
2. `ReSTIR_GI2.h/.cpp`：继承 `PathTracingRenderer`，实现 `init/clean/uiRender/resize/preRender/render/createDescriptorSetLayout/createPipelineLayout/compileAndCreateShaders/createSourceData`。
   - `createSourceData()`：**从场景自动收集发光实例并写进 `SceneInfo.lights[]`**（不要硬编码 9×9，见工程指南 §5.1）。⚠️ **不要再建 `areaLightsBuffer`**：GI2 已把它删掉（`ReSTIR_GI2.cpp` 里 `createSourceData()` 的注释原文 "no areaLightsBuffer any more (the NEE light list lives in SceneInfo.lights[])"），灯表统一走 `SceneInfo.lights[]`。另外建 `pixelDataBuffer` / `pixelDataBuffer_lastFrame`。
   - 描述符：set0 = 贴图 / 输出图 / `pixelData` / `velocityImage` / `pixelData_lastFrame`；set1 = `eTlas_PT`（照 `ReSTIR_GI2.cpp` 的现行写法，**不要照抄 `ReSTIR_GI.cpp:311-366`**——那份还带着 `eAreaLights`）。
3. `shaders/createGBuffers.slang`：光栅速度（照抄现有实现）。
4. `shaders/ReSTIR_GI2_initial.slang` + `_shade.slang`：`initialMain`（主光线 + BSDF 采样 + 第二跳 NEE → 建 reservoir）与 `shadeMain`（`out = emissive + radiance * W`）。**分文件，不要学原版的"单文件多入口"**。
5. **快照钩子**：`<saveFrame value="-1"/>` + 环境变量 `RESTIR_GI2_SAVE_FRAME` 覆盖，在指定帧 `vkDeviceWaitIdle` + `saveImageToFile`（照 `ReSTIR_GI2.cpp` 的实现，**不要照 `LPV.cpp`**——LPV 用 `frameIndex == saveFrame`，GI2/PT 用 `frameIndex == saveFrame + 1`，差一帧）。
6. **`useReservoir` 开关**（M0 就要有）：`<mode>` 参数，`0 = 直接 NEE 着色（不经 reservoir）`、`1 = 经 reservoir 着色`。两条路径用**同一个样本、同一个随机种子**，这样判据 4 才有可比的 baseline。这个开关之后一直保留，作为**工程指南 §11.1** 所述的 A/B 手段。
7. 注册：`Renderer.cpp` 4 行（include `:12-13` 区 / enum `:19` 区 / map `:39` 区 / switch `:62` 区）+ `rendererInfo.xml` 一个 `<ReSTIR_GI2>` 块（`spp` / `maxFrames` / `mode` / `saveFrame`；`spatialReuseRadius` 等空间复用参数留到 M3 再加）。**GI2 这一套已全部完成**；做 PT 时同样这 4 行，类型名用 `ReSTIR_PT`（尚未占用）。

**不做什么**：不做时间/空间复用、不做 Jacobian、不做 MIS 分族、不碰现有 `ReSTIRGI`、不做发光三角形采样、不加 `spatialReuseRadius` 之类还没用上的参数。

**验收判据**：
| # | 判据 | 期望 |
|---|---|---|
| 1 | 增量构建 | 成功 |
| 2 | 日志 | 无 `Error compiling`、无 `VUID` |
| 3 | 快照 | 存在、尺寸 = xml 的 `<resolution>`（当前 1280×720）、平均亮度 > 0.02 |
| 4 | 与纯 NEE 等价 | 同一帧号、**分两次运行**（`mode=0` / `mode=1`）各取一张快照，`\|relLumDiff\|` < 2%。因为随机种子只依赖 `pixel + frame`，两次运行是确定可比的 |
| 5 | `W` 的数量级 | 采样点 `W` 与 `1/p` 的相对差 < 1e-3（此阶段 reservoir 里只有 1 个 canonical 样本，必须严格相等） |

**失败回退**：若第 4/5 条不达标，先查 `W` 是否真的等于 `1/p`、`p` 是否用了正确的光源采样 pdf（工程指南 §5.3 的两级密度）；再查 C++/Slang 结构体是否对齐。若 `mode=0` 本身就不对，说明 NEE 基线错了，先修 NEE 再看 reservoir。

---

### M1 蓄水池正确：估计器无偏

**目标**：把蓄水池的创建、合并、归一化按 `SPEC.md` 实现正确，使"只用 canonical 样本 + 帧积累"的模式与参考图收敛一致。

**做什么**：
1. `MakeGIReservoir` / `CombineGIReservoirs` / `FinalizeGIResampling`（语义严格按 SPEC §3）。
2. `p̂` 定义：`luminance(radiance * bsdf)`（在**当前接收点**求值）。
3. 无效样本（`p̂ = 0`、`J = 0`、移位失败）→ **以 0 权重参与**，不 `continue` 跳过（工程指南 §7.5）。
4. `M` 记账：合并时相加；`Finalize` 的分母用 SPEC 给的形式。

**不做什么**：不做邻居复用、不做时间复用。

**验收判据**：
| # | 判据 | 期望 |
|---|---|---|
| 1 | 单帧亮度 | 与 M0 相对差 < 2% |
| 2 | 收敛测试 | 连续 256 帧的 MSE **单调下降**，无平台 |
| 3 | `M` 热图 | 落在 [1, 20]，无 0、无爆炸 |
| 4 | 与 `PathTracing` 参考图 | 512 帧平均后，平均绝对差 < 参考图动态范围的 3% |

**失败回退**：出现"平台 + 整体偏移"就是有偏。让 spec-guard 做**审计 A**（蓄水池语义），按 `SPEC.md` 逐条对照后再改。

---

### M2 时间复用

**目标**：接上 temporal reuse，把噪声显著压下去。

**做什么**：
1. 速度重投影：`screenPos - velocity` → 上一帧像素；越界则丢弃。
2. 邻域搜索：重投影点周围 5 个采样 + 1 个"零运动"fallback（用于遮挡边缘）。
3. `IsValidNeighbor`：法线 dot > 0.5、相对深度 < 0.1（工程指南 §9.2）。
4. Jacobian：按 SPEC §5 乘进 `weightSum`；**分子用新接收点**。
5. `M = min(M, 20)`；`age++`。
6. `maxFrames` 与 `spp` 从 xml 读，动态场景强制 `maxFrames = 1`（照 `ReSTIR_GI.cpp:138`）。

**不做什么**：不做空间复用；不加 bias correction（先看 baseline 偏多少）。

**验收判据**：
| # | 判据 | 期望（可执行口径） |
|---|---|---|
| 1 | 噪声 | 32 帧累积后 MSE 比 M1 同帧数下降 ≥ 40% |
| 2 | 收敛 | 32 → 64 → 128 帧 MSE 单调下降 |
| 3 | 拖影 | 固定平移轨迹（每帧 20 px）渲 8 帧；把 M2 与 M1 的同帧图在**边缘带**（Sobel 梯度 top 5% 的像素）上比：`meanAbsLumDiff` < 2（0–255 量纲），且该带 `\|relLumDiff\|` < 1% |
| 4 | 遮挡边缘 | 在「法线夹角 > 30° 或相对深度 > 0.1」的像素掩码上，与 PT 参考图局部 `\|relLumDiff\|` < 10%，且异常像素占比 < 0.5% |

> **不想写图像处理怎么办**：把判据 3/4 退化为**固定 ROI** —— 在测试场景里手选 3 个矩形（一个边缘、一个遮挡边缘、一个大平面），坐标写死在验证脚本里，只比 ROI 内的均值。精度差一些，但可执行。

**失败回退**：拖影 → 查 `IsValidNeighbor` 阈值与 fallback 是否生效；噪声反而变大 → 查 Jacobian 是否装反（重合点 J 应为 1）。

---

### M3 空间复用 + MIS

**目标**：接上空间复用，把邻域信息也用上。

**做什么**：
1. 邻居偏移表：R2 序列 + 半径裁剪，存 `int8` 对。参考实现在
   `SIByL:Engine\Source\Addon\RestirGI\Private\SE.Addon.RestirGI.cpp:179-197`（`FillNeighborOffsetBuffer`，R=250，8192 条），
   写法与「为什么用低差异（R2）序列 + 圆盘裁剪」直接看该函数；低差异序列选邻居的理由见理论文档 §10.1，`groupshared` 邻居缓存见工程指南 §10.1 第 2 条。
2. MIS：按 SPEC §4 选定一族（建议空间用 defensive pairwise、时间用 Talbot），几何项用**正确接收点**（别重犯工程指南 D2 的错）。
3. **把本像素自己的样本作为第一个候选**参与合并（别重犯 D3）。
4. `M_sum` 只累加实际参与合并的候选（别重犯 D4）。
5. groupshared 邻居缓存（同 group 内读共享内存）。

**不做什么**：不做可见性复用；不做光源子集预采样。

**验收判据**：
| # | 判据 | 期望（可执行口径） |
|---|---|---|
| 1 | 亮度一致性 | 1 spp 与 64 spp 参考图相对亮度差 `\|relLumDiff\|` < 5% |
| 2 | 域重叠 | 法线相近的大平面区域（固定 ROI）与 64 spp PT 参考图 `\|relLumDiff\|` < 5%（原来写"无过亮"，这里量化） |
| 3 | 轮廓 | 轮廓带（Sobel top 5%）与 M2 同帧图相比 `meanAbsLumDiff` 增幅 < 10%，且与 PT 参考 `\|relLumDiff\|` < 5% |
| 4 | 收敛 | MSE 继续单调下降 |

**失败回退**：过亮 → `$c_i$` 单位分解被破坏（同一邻居被计两次）；轮廓串色 → 缺深度/法线检验；亮度整体偏移 → MIS 几何项。

---

### M4 Jacobian 与去偏

**目标**：把 Jacobian 的接收点角色彻底搞对，并可选加入 bias correction。

**做什么**：
1. 复核 `CalculateJacobian`：`newCosine/newDistance` 来自**新接收点**，`originalCosine/originalDistance` 来自**样本原本的接收者**。
2. 加一个 CPU 复算的单测/调试入口：两个接收点重合时 `J == 1`。
3. 可选：`biasCorrectionMode`（0/1/2）按工程指南 §9.3 实现。
4. 可选：`J` 的 clamp（默认**不开**，开了要记录偏差量）。

**不做什么**：不做按 `age` 丢弃（会产生偏差，见工程指南 S5）。

**验收判据**：
| # | 判据 | 期望（可执行口径） |
|---|---|---|
| 1 | `J` 自检 | 重合点 `J = 1`（误差 < 1e-4） |
| 2 | 距离梯度 | 相机沿视线法线平移 d 与 2d 两档，各取一张快照；同一材质区域（固定 ROI）的平均亮度比值与 1 的偏差 < 3% |
| 3 | 收敛 | 仍单调下降（不是"更好看但偏了"） |

**失败回退**：出现系统性亮暗梯度 = Jacobian 装反或漏乘；回到 SPEC §5 逐符号对。

---

### M5 性能与健壮性

**目标**：让它能日常用。

**做什么**：
1. 零拷贝 ping-pong（`inputBufferIndex` / `outputBufferIndex` 走 push constant），去掉 `vkCmdCopyBuffer2`。
2. 参数面板：邻域半径、邻居数、`M_cap`、`d_min`、`alpha_min`、bias correction 模式。
3. 场景/分辨率健壮性：光源收集对空场景、单光源、多光源都不崩。
4. 每 pass 加 timestamp query 或 `NVVK_DBG_SCOPE`，把耗时打出来。

**不做什么**：
- 不做 ReSTIR PT 的路径复用、lobe 标签、hybrid shift（那是下一阶段）。
- 不做可见性复用（会引入累积偏差，见工程指南 §9.4）。
- **不为了性能改算法语义**：不许把 pairwise MIS 换成常量权重、不许为了压 firefly 加 clamp 而不记录偏差。
- 不降分辨率"换帧率"——那属于参数选择，不是优化成果。

**验收判据**：
| # | 判据 | 期望（可执行口径） |
|---|---|---|
| 1 | 帧时间 | 1080p、1 spp 下记录稳定帧时间；在 **`ReSTIR_Test_Scene`**（现有 `ReSTIRGI` 唯一有效的场景）、同分辨率下与其对比，不劣于 2× |
| 2 | 场景 | 至少 3 个场景（含 `veach-ajar-2`、`ReSTIR_Test_Scene`）不崩、不出黑图（平均亮度 > 0.02） |
| 3 | 分辨率 | 640×360 / 1280×720 / 1920×1080 各出一张；把低/高档缩放到 1280×720 后与 1280×720 的图比，`\|relLumDiff\|` < 2% |
| 4 | 参数 | 面板改动立即生效，且默认值等于 SPEC / 附录 A 给出的建议值 |

**失败回退**：
- 帧时间不达标 → **先定位到 pass**（用本轮加的 timestamp 分解），再决定优化哪个；不要先降分辨率、不要先砍采样数。
- 场景/分辨率崩 → 先查 `createSourceData` 对光源数量为 0 / 极大的边界，再查 buffer 重建（`resize` 路径）。
- 参数无反应 → 查 C++/Slang 结构体同步与 `.spv` 缓存。

---

## 8 验证配方

### 8.1 快照机制（M0 就要做）

照 `ReSTIR_GI2.cpp:958-1000` 的范式（**不要照 `LPV.cpp`**，它的帧号语义差一帧），在 `preRender()` 里加：

```cpp
// 调试/自动化钩子：在指定帧把 tonemap 后的结果写成 png
// 注意是 saveFrame + 1：render() 在 frameIndex >= maxFrames 时会提前 return，
// preRender() 仍会跑，所以用 +1 才能拿到"累积了 saveFrame 帧之后"的那一帧。
if (saveFrame >= 0 && Application::frameIndex == saveFrame + 1)
{
    vkDeviceWaitIdle(Application::app->getDevice());
    std::filesystem::path path =
        std::filesystem::path(nvutils::getExecutablePath()).replace_filename("restir_gi2_snapshot.png");
    Application::app->saveImageToFile(
        gBuffers.getColorImage((uint32_t)GBuffers_ReSTIR_GI2::eImgTonemapped),
        gBuffers.getSize(), path.string());
    LOGI("ReSTIR_GI2: wrote %s\n", path.string().c_str());
    saveFrame = -1;
}
```

> 现行 GI2 还支持**逗号列表**（`RESTIR_GI2_SAVE_FRAME="1,31"`），多值时文件名是 `restir_gi2_snapshot_f<N>.png`，单值仍是 `restir_gi2_snapshot.png`（实现在 `writeSnapshot()` 里构造 `replace_filename("restir_gi2_snapshot" + tag + ".png")` 的那几行）。做基线比对时用单值，别把多值当"每轮一张"。

配合环境变量覆盖（这样不用改 xml 就能自动化）。**照抄 `LPV.cpp:121-129` 的写法**——它多了两个必要的保护：忽略空字符串（导出空变量时不会静默改设置）、以及 clamp 到合法区间：

```cpp
auto readEnvInt = [](const char* name, int& value, int minimum, int maximum) {
    const char* text = std::getenv(name);
    if (text == nullptr || text[0] == '\0') return;      // 空值忽略
    value = std::clamp(std::atoi(text), minimum, maximum);
};
readEnvInt("RESTIR_GI2_SAVE_FRAME", saveFrame, -1, MAX_FRAME);
```

### 8.2 运行 + 等快照 + 杀进程

```powershell
$root = "C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk"
$exe  = "$root\_bin\Release\FzbRenderer_nvvk.exe"
$png  = "$root\_bin\Release\restir_gi2_snapshot.png"

Remove-Item -LiteralPath $png -ErrorAction SilentlyContinue
$env:RESTIR_GI2_SAVE_FRAME = "30"

$p = Start-Process -FilePath $exe -PassThru
$deadline = (Get-Date).AddSeconds(90)
while ((Get-Date) -lt $deadline -and -not (Test-Path $png)) { Start-Sleep -Milliseconds 500 }
Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue

if (Test-Path $png) { "SNAPSHOT OK  $png" } else { "SNAPSHOT MISSING（看日志）" }
```

> 窗口会短暂弹出，正常现象。**不要**指望 `--headless`：`src/main.cpp:12-14` 里那条参数注册是被注释掉的。

### 8.3 生成参考图（ground truth）

由 **orchestrator** 操作，**用完立刻还原**：

1. 备份 `rendererInfo/rendererInfo.xml`（或记下原 `<renderer type>`）。
2. 改成 `<renderer type="PathTracing">`，设 `<spp>` 较高（如 64），并**设 `<saveFrame value="N">`（或 env `PT_SAVE_FRAME=N`）——不设就不会存图**。
3. 用同样的相机与分辨率渲一张，输出是 **`_bin/Release/pt_reference.png`**（`PathTracingRenderer.cpp:484` 里写死的名字）。
4. **还原 xml**，并 `git diff` 确认没有残留改动。

⚠️ **两条硬约束，违反就白做**：

- **`<maxFrames>` 对 PT 不生效**。`PathTracingRenderer` 不从 xml 读 `maxFrames`（`PathTracingRenderer.h:44` 默认 2²⁹，cpp 里没有读取），累积窗口由 `saveFrame` 决定。所以"设 maxFrames=512"是空设置。
- **PT 只 NEE 一盏灯**（`pathTracingCommon.slang:18` `NEE_MAX_SAMPLE_NUM 1`，`lightNum = min(numLights, 1)`）。**多灯场景上的 PT 不是可信参考**（veach-ajar 系列就是多灯）。要么选单灯场景当参考，要么先修那个 `NEE_MAX_SAMPLE_NUM`——但那是改公共 shader，别在 PT 里程碑里顺手做。
- 想要**线性 HDR** 的参考（能量比对必须用），加 `PT_SAVE_LINEAR`，它写的是 RGBA32F 文本、不是 png（`PathTracingRenderer.cpp:488-499`）。

### 8.4 收敛测试（判断有没有偏）

```
固定相机、固定场景、spp=1、maxFrames=N
取 N = 16, 32, 64, 128, 256 各一张快照（每轮重启 exe）
对每张与 pt_reference.png 算 MSE
画 MSE vs N
```

判定：
- **单调下降** → 无偏（方差在收敛）。
- **到某处不再降，且图与参考有明显亮暗差** → **有偏**。差的区域告诉你原因：
  - 边缘 → 缺几何检验
  - 暗部 → 能量丢失（support 覆盖被破坏）
  - 高光 → Jacobian
  - 整体偏亮 → 重复计数

### 8.5 像素比对脚本（PowerShell + System.Drawing）

```powershell
Add-Type -AssemblyName System.Drawing
function Compare-Img([string]$a, [string]$b, [int]$stride = 4) {
    $ia = [System.Drawing.Bitmap]::FromFile($a)
    $ib = [System.Drawing.Bitmap]::FromFile($b)
    if ($ia.Width -ne $ib.Width -or $ia.Height -ne $ib.Height) { return "size mismatch" }
    $sumAbs = 0.0; $sumA = 0.0; $sumB = 0.0; $n = 0
    for ($y = 0; $y -lt $ia.Height; $y += $stride) {
        for ($x = 0; $x -lt $ia.Width; $x += $stride) {
            $pa = $ia.GetPixel($x, $y); $pb = $ib.GetPixel($x, $y)
            $la = 0.2126*$pa.R + 0.7152*$pa.G + 0.0722*$pa.B
            $lb = 0.2126*$pb.R + 0.7152*$pb.G + 0.0722*$pb.B
            $sumAbs += [Math]::Abs($la - $lb); $sumA += $la; $sumB += $lb; $n++
        }
    }
    $ia.Dispose(); $ib.Dispose()
    "meanAbsLumDiff={0:N3}  meanLumA={1:N2}  meanLumB={2:N2}  relLumDiff={3:P2}" -f `
        ($sumAbs/$n), ($sumA/$n), ($sumB/$n), [Math]::Abs(($sumB-$sumA)/[Math]::Max($sumA,0.001))
}
Compare-Img "C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\_bin\Release\pt_reference.png" `
            "C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\_bin\Release\restir_gi2_snapshot.png"
```

`relLumDiff` 是"整体亮度相对差"（**已取绝对值**），M0/M1 的 2% 判据用它；`meanAbsLumDiff` 是结构差异，收敛曲线用它。注意 `meanLumA/meanLumB` 是 **0–255 量纲**（`GetPixel` 的返回值），而判据里的"平均亮度 > 0.02"是归一化值，等价于 `meanLum > 5.1`——写报告时统一换算，别把两个量纲混着比。

> **⚠️ 两个前置条件**（2026-12-08 实测）：
> 1. `Add-Type -AssemblyName System.Drawing` 在 **ConstrainedLanguage** 沙箱下会被拒；DSH 会话若是那种模式，先跑一行确认能加载，否则改用 Python + Pillow（`python -c "from PIL import Image; ..."`），别把整条判据卡在工具上。
> 2. 两个文件必须都存在。`pt_reference.png` 要先生成（§8.3），`restir_gi2_snapshot.png` 要先跑一次（§8.2）。**别用 `reference.png` 这个名字**——那是上一轮的手写约定，代码里没有。

### 8.6 日志该 grep 什么

```powershell
$log = "C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\_bin\Release\log_FzbRenderer_nvvk.txt"
# 该文件跑过一次才存在；不存在不是"没日志"，是"还没跑"
Test-Path $log
$exe  = "C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\_bin\Release\FzbRenderer_nvvk.exe"
# 关键：stderr 必须另存 —— [SlangCompile] / Error compiling 只走 stderr
& $exe 2> "C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\build\logs\stderr.txt"
Select-String -LiteralPath "C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\build\logs\stderr.txt" -Pattern 'Error compiling|\[SlangCompile\]'
Select-String -LiteralPath $log -Pattern 'VUID|ERROR'
```

| 关键字 | 含义 | 处理 |
|---|---|---|
| `Error compiling` | Slang 编译失败（**在 stderr**，不在日志文件） | **必须修**，否则程序用的是空 module（渲染黑/花） |
| `[SlangCompile]` | 编译进度行（`Shader.cpp:10` 的 `std::cerr`，**不在** `log_*.txt`） | 用它确认目标 shader 真的被编译、以及编译时间 |
| `VUID` | 校验层报错 | 多半是描述符/屏障问题，必须修 |
| `ERROR` | 运行时错误 | 逐条看 |

> **不要**把"日志文件里没有 Error"当判据：`logger.hpp:160` 是 `m_fileFlush=false`，`Stop-Process -Force` 会丢尾部缓冲。要么以 stderr 为准，要么让它自己退出（`CloseMainWindow()`）。

### 8.7 开关语义：别用参数冒充开关（`d7dc7e0` 之后新增）

GI2 现在有三组"看起来像同一件事、实际完全不同"的旋钮。**做对照实验时用错一个，整轮数据作废**：

| 想要的效果 | 正确做法 | **不要**用 | 为什么 |
|---|---|---|---|
| 关掉时间复用 | `temporalReuse=0`（xml `<temporalReuse>` / env `RESTIR_GI2_TEMPORAL_REUSE` / UI 勾选框） | ~~`maxFrames=1`~~、~~`mCap=0`~~ | `maxFrames=1` 仍会**合并一帧**；`mCap=0` 只是把 `M` 钳到 0。只有 `temporalReuse=0` 才是"整条 temporal pass 不读上一帧"，此时 `M` 恒为 1、`weightSum` 只有 canonical 那一份 |
| 关掉空间复用 | `spatialNeighbors=0` | ~~`spatialNeighbors=1`~~ | k=1 仍是"合并 1 个邻居"，不是"不合并" |
| 省掉空间可见性射线 | **不要省**。`spatialVisibility=0` 只作 A/B 诊断 | ~~当成性能优化~~ | 省掉 `V` 会让 `f` 在遮挡连接上保持正号 ⇒ **有偏**（阴影边界漏光、方向偏亮）。它是**有偏的**，且同时关掉 canonical 项那条 `V`（`42a5ea8`） |
| 帧平均 | `<maxFrames=1>` + `accumulate=1`（且要**重启**） | ~~`accumulate=1` 与 `maxFrames>1` 并存~~ | 两者**互斥**：`preRender()` 会在 `maxFrames>1` 时把 `accumulate` 强制改回 0（V8：在 reservoir 复用上再叠一个滑动平均 = 历史被算两次） |

> 优先级统一是 **env > xml > 内置默认**（`ReSTIR_GI2.cpp` 的构造/`init` 解析）。
> `spatialRadius` 例外：偏移表在 `init` 里烘焙，**改半径必须重启**。
> PT 阶段要照抄这套开关（`落地方案` §4.3 已按 PT 的 pass 重列了一遍）。

---

## 9 命令与坑速查

### 9.1 构建

```powershell
cmake --build C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk\build --config Release --target FzbRenderer_nvvk
```

**不要用 Rebuild Solution**（全量 + CUDA，极慢）。工程已设 `DisableFastUpToDateCheck`，Build 就是增量。

### 9.2 shader 缓存（这一节原来说错了，2026-12-08 重写）

`Shader.cpp` 有**两个**重载：

| 重载 | 行为 |
|---|---|
| `compileSlangShader(path, std::span<const uint32_t>)`（`Shader.cpp:8-32`） | 直接编译源码，**不读不写 `.spv`** |
| `compileSlangShader(path&, std::vector<uint32_t>&)`（`Shader.cpp:33-70`） | 有 `.spv` 缓存，按 **mtime** 失效 |

**现行渲染器（含 ReSTIRGI2）全部走第一个**（`ReSTIR_GI2.cpp` 的 `compileAndCreateShaders()` 里有 **5 处** `compileSlangShader(shaderSource, {})`——5 个 pass 各一处），所以：

- **改完 `.slang` 不需要删 `.spv`**，删了也没有任何效果；每次启动都会重新编译（代价是启动慢几百毫秒）。
- 第二个重载目前在渲染器里**没有调用点**，只在将来有人显式用时才需要关心 mtime。
- 判断"我的 shader 到底跑没跑"的正确方法是看 **stderr 里的 `[SlangCompile] <路径>`**，而不是看 `.spv` 时间戳。

```powershell
# 只有当你在某个渲染器里显式用了第二个重载时，才需要这条
Get-ChildItem -Path "...\shaders" -Filter *.spv | Remove-Item -Force
```

> 这条错误原本被写进"常见症状 → 首查项"（§9.5），会把排障方向整体带偏：**改 shader 没效果**的首查项应该是 stderr 里有没有 `Error compiling`，不是 `.spv`。

### 9.3 读写 GBK 文件

```powershell
# 读
[System.IO.File]::ReadAllLines($path, [System.Text.Encoding]::GetEncoding(936))
# 写（危险：只在确有必要时整文件写，且保持 GBK）
[System.IO.File]::WriteAllLines($path, $lines, [System.Text.Encoding]::GetEncoding(936))
```

`read` 工具对 GBK 会报 `invalid UTF-8`——这不是文件损坏。**新增文件一律 UTF-8。**

### 9.4 越界检查

```powershell
git -C C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk status --short
git -C C:\Users\fangzanbo\Desktop\FzbRenderer_nvvk diff --stat
```

### 9.5 常见症状 → 首查项

| 症状 | 首查 |
|---|---|
| 改了 shader 没效果 | **stderr 里有没有该 shader 的 `[SlangCompile]` 行**；有 `Error compiling` 就是没编过（程序会用空 module）。⚠️ 不是 `.spv`——现行渲染器不走缓存，见 §9.2 |
| 参数怎么调都没反应 | C++ 与 Slang 结构体字段没同步（或按 std430 补了 padding，本仓库是 scalar layout） |
| 画面随机乱闪 | 结构体偏移错位——先看 `static_assert(offsetof)` 有没有 |
| 上一帧数据偶尔读到 | 漏 `nvvk::cmdMemoryBarrier(cmd, COMPUTE, COMPUTE)` |
| 全黑 | `p̂ = 0` 全被跳过 / 光源列表为空（`SceneInfo.lights[]` 没填）/ 输出图未绑定 |
| 编译报奇怪的语法错 | GBK 文件被 UTF-8 写坏 |
| 快照没出现 | `<saveFrame>` / env 没设（默认 -1，不存图）；或帧号差一（要 `saveFrame + 1`） |
| 日志文件不存在 | 还没跑过；跑一次才有。且强杀可能丢尾部，用 stderr 兜底 |

---

## 10 反模式清单

1. **多个 agent 并行改同一批文件** → 结构体漂移、diff 互相覆盖。只允许一个写者。
2. **跳过 verifier 直接进下一个里程碑** → 六个 pass 全错时无法二分定位。
3. **让 coder 自己去"验证"** → 它会把"能编译"当成"正确"。
4. **拿现有 `ReSTIRGI` 当基线调参** → 它有 D1–D6 缺陷且只对一个场景有效，调出来的参数没意义。
5. **为了让画面好看先加 clamp / 先做有偏优化** → 之后就再也判断不了有没有偏。先无偏，再加偏差。
6. **coder 上下文已经漂了还硬撑** → 字段名前后不一致、重复读同一文件就是信号，换新实例。
7. **在 `rendererInfo.xml` 上 coder 与 verifier 抢着改** → xml 归 orchestrator 独占。
8. **用 `workflow` fan-out 来"并行加速"** → 这条任务串行性太强，fan-out 只会制造冲突。
9. **整文件重写 GBK 文件** → 中文注释全变乱码，且 diff 无法评审。
10. **把参考图生成时的 xml 改动忘在仓库里** → 下次运行类型不对，浪费一小时。

---

## 11 收尾与交接

### 11.1 若你更想原地改造现有 `ReSTIRGI`

本手册默认新建 `ReSTIRGI2`。如果你坚持复用现有目录，代价是：
- 编码混杂：`ReSTIR_GI.cpp` 是 **GBK**（每次编辑都要按 GBK 读写、只允许局部替换），而 `ReSTIR_GI.h` / `shaders/*.slang` / `ReSTIR_GIShaderio.h` 是 **UTF-8**——按 GBK 写 UTF-8 文件只会得到乱码；
- 会失去同场景 A/B 对照的基线；
- 好处是不用改 `Renderer.cpp` 与 xml。

**建议**：除非有强理由，否则走新建目录。若走原地改造，把 §3.1 的"只读区"里 `ReSTIRGI/**` 一项去掉，其余规则不变。

### 11.2 本阶段结束要交的东西

1. `STATUS.md` 终稿：M0–M5 全部 ✅，列出已知问题与未做的事。
2. `git diff --stat` 的干净评审（orchestrator 亲自看一遍完整 diff）。
3. 一组对照图：`pt_reference.png`（PT）、`M5_final.png`、以及 M1/M2/M3/M5 各一张，方便回看每一步的收益。
4. 一段"给 ReSTIR PT 阶段的交接"：哪些基础设施已就绪（G-buffer、光列表、reservoir 打包、快照钩子、验证脚本），PT 阶段可以直接复用哪些文件。

### 11.3 交接给 ReSTIR PT 的最小清单

| 已就绪 | PT 阶段怎么用 |
|---|---|
| `ReSTIRGI2` 的渲染器骨架与注册流程 | 复制成 `ReSTIRPT` 的骨架 |
| 光列表与光源采样 pdf | 直接复用（PT 的 NEE 也需要） |
| 快照 + 验证脚本 + 收敛测试 | 直接复用 |
| `combine/finalize` 的语义 | PT 的 `weightSum` 语义相同，但加 Jacobian |
| 时间重投影 + 邻域搜索 | 直接复用 |
| **还没有** | 路径历史的存储、hybrid shift、lobe 标签、PSS Jacobian —— 这些是 PT 阶段的核心新增 |

---

## 附录 A 验收判据总表

> 本附录 = **2026-12-06 重标定版**（原表已合并）；**2026-12-08 加了三处修订**，见文末「附录 D 修订记录」。
>
> **⚠️ 这张表是 GI 那一轮的实测记录，不是 PT 的准入标准。** 表中「实测」列的所有 PASS 与数值都是 GI2 在特定 build、特定场景上跑出来的历史基线；做 PT 时：
> - **判据形式（不变量 / 回归 / 观察）可以照搬**，这是这一轮最值钱的产物；
> - **「实测」列的数值不能照搬**，PT 要自己重新测、重新冻结；
> - 所有「不变量」判据都**依赖 dump**：必须先 `RESTIR_GI2_DEBUG_DUMP=1`（或 xml `<debugDump value="1">`），且只在 saveFrame 帧写。没有这一步，`W`/`M`/`p̂`/`Σm` 这些列一个都读不到。
>
> 原本这里写着"权威条文同时存在于 `build/logs/restir_gi2/SPEC.md` 附录 G"——**`SPEC.md` 确实已不存在**（`build/logs/restir_gi2/` 目录还在，但里面只有 `VERIFY_canonical_mis.md` / `BRIEF.md` / `REVIEW.md` / 脚本），相关引用已悬空。**本轮以本附录为准；下一轮必须重建自己的 SPEC.md**，否则 verifier/reviewer 没有对照物。

### A.0 三条通用规则（整表适用）

| # | 规则 | 机制（为什么） |
|---|---|---|
| G0.1 | **绝对阈值（vs PT 的百分比）降级为「参考值」，不参与 PASS/FAIL** | 那些数字来自文献/他实现，量的是本实现 GI 的 **Lambertian 近似 + 1 spp 方差地板**，不是本里程碑的贡献；实测 $k=0$ 在轮廓带上自己就差 **21.8%**（口径见下） |
| G0.2 | **PASS/FAIL 只用两类判据**：① **回归**——与**同帧、同 build 的对照**相比不劣化（例如 $k=0$、上一里程碑）；② **不变量**——$W\cdot\hat p=\texttt{weightSum}$、$k=0$ 逐字节退化、$J$ 恒等 $=1$、以及**同一个 $y$ 上的** $\sum_i m_i=1$ 等**代数/结构**性质，**永远不放宽** | 回归判据抓「改坏了」；不变量判据不依赖实现质量，是唯一无争议的硬门槛 |
| G0.3 | 每个里程碑仍要**记录**实测绝对值与文献值的差距，但记为**观察**，不是失败 | 保留可追溯性；不把「他实现的数字」当成「本实现的 KPI」 |

> **G0.1 那个 21.8% 的可复现口径**：`veach-ajar`、1280×720、4096 帧、`spatialNeighbors=0`、`mode=1`；
> "轮廓带" = 与 PT 参考的块亮度差落在最高的 5% 的 16×16 块集合（`build/logs/restir_gi2/stat.py` 的输出）。
> 该数**没有**在修复后的 build 上重测过——修复只动 `k>0` 的 canonical 项，理论上不影响 `k=0`，
> 但引用时请标"修复前"。`[推断：k=0 不受影响]`
>
> **G0.2 的修正**：`Σ_i m_i = 1` 只在**同一个 $y$** 上成立。实现里 `m_c` 落在 $Y_c$、`m_j` 落在 $Y_j$，
> 所以"逐像素检查 `m_c + Σ_j m_j == 1`"是一条**会必然误报**的判据（详见 A.4 注记）。要检查，必须
> 把两个和都重算到 $Y_c$ 上。

**A.0.1 元规则（之后每次改判据都必须同时给出三样，缺一不许改）**
1. 原判据在这类实现上**不可达的机制**（不是「实测达不到」）；
2. 新判据的**判别力论证**（它能抓住哪一类回归）；
3. 至少保留一条**不可放松的硬判据**。

### A.1 M0 —— 骨架（能出图）

| 类型 | 判据 | 判定形式 | 实测 |
|---|---|---|---|
| 不变量 | `mode0` vs `mode1` 同帧逐像素等价（同种子） | 相对差 $<10^{-5}$ | PASS |
| 不变量 | `M=1` 帧上 $\lvert W\cdot p_{source}-1\rvert$ | $<10^{-3}$ | PASS |
| 不变量 | `M ≡ 1` | 整数相等 | PASS |
| 不变量 | `areaLightCount ≥ 1` | ≥1 | PASS（注意：日志打印的是 `min(场景灯数, LIGHT_COUNT)`，`ReSTIR_GI2.cpp` 的 `init()` 里有这个 clamp 与那行 `numLights … LIGHT_COUNT` 日志；灯表现在走 `SceneInfo.lights[]`） |
| 不变量 | 快照 1280×720 且非纯黑 | 尺寸 + 非零 | PASS |
| 观察 | `relLumDiff`（vs 上一阶段参考） | — | **7.2e-8** |

### A.2 M1 —— 蓄水池 + 无复用

| 类型 | 判据 | 判定形式 | 实测 |
|---|---|---|---|
| 不变量 | `M=1` 时 $\lvert W\cdot p-1\rvert$ | $<10^{-3}$ | PASS |
| 不变量 | `M ∈ [1,20]` | 全像素 | PASS |
| 不变量 | 无 NaN/Inf | 全像素全字段 | PASS |
| 回归 | 单帧亮度不劣于 M0 | $\lvert\mathrm{relLumDiff}\rvert<2\%$ | PASS |
| 收敛 | MSE 随帧数**单调下降**（本阶段无复用，成立） | 单调 | PASS |
| 观察 | vs PT 的 `meanAbsLumDiff` | — | **6.25**（⚠️ 只对**单灯**场景有意义：PT 的 `NEE_MAX_SAMPLE_NUM=1` 只采 `lights[0]`，多灯场景的参考本身是错的，见 §8.3） |

### A.3 M2 —— 时间复用

| 类型 | 判据 | 判定形式 | 实测 |
|---|---|---|---|
| 不变量 | 静态 `m_prev ≡ c/(1+c)`（**必要条件**，不是正确性证据，见 §4.2 Q2） | 与像素内容无关 | PASS |
| 不变量 | $\lvert\sum m-1\rvert$ | $\le10^{-9}$（记账；见 §4.3(1)） | PASS |
| 不变量 | 静态 `J_t=0` 与 `J_t=1` **逐位一致** | 逐位 | PASS（恒等早退修复后） |
| 不变量 | `accumulate` 与时间复用**互锁生效** | 不许同时开 | PASS |
| 回归 | `MSE@32` 相对**无复用对照** | 下降 $\ge40\%$ | **74.7%** |
| 回归 | 拖影随帧数**单调衰减** | 单调 | PASS |
| **一级（趋势）** | $\bar d(N)$ 无单调漂移（§3.6 第 3 条，**保留为门禁**） | 见 §3.6 | PASS（$\lvert y(256)-y(32)\rvert=0.083\%$） |
| 观察 | 对 256 spp 对照的偏差 | — | **−4.5%**（Jensen / $N_{\text{eff}}$） |
| 观察 | $N_{\text{eff}}$ | — | **12.7–14.8** |

### A.4 M3 —— 空间复用

| 类型 | 判据 | 判定形式 | 实测 |
|---|---|---|---|
| 不变量 | $\max\lvert m_c(Y_c)+\sum_j m_j(Y_c)-1\rvert$（两个和都必须在 $Y_c$ 上重算，见下注） | $<10^{-6}$ | 待测 |
| 不变量 | $\max\lvert W\cdot\hat p-\texttt{weightSum}\rvert/\texttt{weightSum}$ | $<10^{-5}$ | **1.192e-07** |
| 指纹 | $m_c = 1/C+q_c/C^2$（$q_c$ = canonical 项有效数，$C$ = 槽位数；退化夹具下每个有效项 $=1/C$） | 与闭式解偏差 $<1\%$ | 见下注 |
| 不变量 | `spatialNeighbors=0` 与 M2 图 | **逐字节相同**（SHA256） | PASS（`dd43e73c…`） |
| 回归① | `MSE@32` 相对**同帧 $k=0$** | 改善 $\ge25\%$ | **——（修复前 29.6%，不可复用）** |
| 回归② | 亮度不劣于 $k=0$ **且**不劣于 M2 | $\mathrm{relLumDiff}$ 更小 | **——（修复前 5.45% < 6.52%）** |
| 回归③ | 轮廓带相对 $k=0$ 的 `meanAbsLumDiff` | 增幅 $\le10\%$ | **——（修复前 改善 16.7%）** |
| 收敛 | `meanLum` **进入平台**（相邻步长 $\le0.5\%$ 且**非单调**）；`MSE` 只作辅证 | 见左 | 平台偏移 **−0.193%**，MSE@128 见顶后回落 |
| 观察 | vs PT 亮度 / 轮廓带 / `R_plane` | — | **——（修复前 5.45% / 19.4% / 0.955%；`R_plane` 定义已失传，勿引用）** |

> **为什么回归①②③是空的**：这三个数都来自 `1−Σ_j m_j(Y_j)` 时代的实现（`99d338d` 之前），
> 修好之后偏差从 +23.7/+42.5/+53.9% 掉到 ≤0.15%，这三条回归的参照系整个变了。
> **PT 阶段必须自己重测并重新冻结**，不要把 29.6% 当准入线。`[本仓库实测 README.md:109-124]`

> **A.4 求值点注记（本仓库 2026-12-08 实测，三条都踩过）**
> 1. `m_c` 与 `m_j` 按 Eq 7/19 必须落在**各自的**样本上（$Y_c$ 与 $Y_j$），所以
>    `m_c + Σ_j m_j(Y_j)` 在**任何一帧上都不等于 1**。把它当不变量会得到假 FAIL；反过来，如果实现
>    真的让它恒等于 1，说明 `m_c` 是从 `1−Σ` 反推的——那正是 k=1/2/3 偏差 +23.7/+42.5/+53.9% 的来源。
> 2. 能验"canonical 分支真按 Eq 38 求值"的是上面的**指纹**：把 dump 的 `m_c` 按 `pLeftCanon>0` 的
>    个数 $q_c$ 分组取均值。本仓库实测 $1.0000/0.7516/0.5576/0.4381$（$q_c=0/1/2/3$）对闭式解
>    $1,\ 3/4,\ 5/9,\ 7/16$，最大偏差 0.36%。**不要用整像素值 $E[v]$ 做这个判据**：
>    $v=\texttt{weightSum}$ 还含 $\sum_j w_j$，随 $q$ 的方向是反的。
> 3. **canonical 项的移位也要过可见性**。$\hat p_j(T_j^{-1}(Y_c))$ 不做 $V(x_{1j},x_{2c})$ 时，被挡的移位
>    仍给正的目标值，把份额从 $m_c$ 里扣走，而它自己的 $w_j=0$ ⇒ 这块能量无人认领 ⇒ 折线/接触边缘/
>    半影系统性变暗（邻居全被挡时 $m_c$ 应从 $1/C$ 回到 $1$）。无遮挡夹具测不到这一项，**必须单独造一个
>    有遮挡的用例**，否则验收对它是零覆盖。

### A.5 M4 —— 时间 Jacobian

| 类型 | 判据 | 判定形式 | 实测 |
|---|---|---|---|
| 不变量 | $J$ 恒等（两接收点重合）$=1$ | 误差 $<10^{-4}$ | 待测 |
| 不变量 | $\sum m=1$（同一个 $y$ 上）；M3 全套不变量仍过 | 见 A.4 | 待测 |
| **门（回归）** | **在 `temporalJacobian=1` 下复跑 M2 / M3 全套回归判据并全部通过** | 见 A.3/A.4 | 待测 |
| **运动门（必须）** | **运动用例进矩阵**：`RESTIR_GI2_CAMERA_PAN=104`（≈19.88 px/帧，已标定）跑一次 | 报告 **$J_t\ne1$ 的像素占比** + $J_t$ 直方图 | 待测 |
| **硬门（必须）** | SPEC 附录 A1 的对称构型：$d_r=2d_q$（其余对称）→ $J=1/4$；两接收点重合 → $J=1$ | 误差 $<10^{-4}$，由 **C++ 侧复算自检打印** | 待测 |
| **反例门（必须）** | $\cos\le0$（背面连接）时该候选必须 $w=0$ | 构造用例，或日志计数「背面被拒比例 $>0$」 | 待测 |
| 观察 | 距离梯度比值（$d$ 与 $2d$ 的 ROI 亮度比与 1 的偏差） | — | 待测 |

> **为什么必须有「运动门」**：静态场景下 $x_1^r=x_1^q$ **逐位相等** ⇒ 恒等早退直接 `return 1` ⇒ $J_t\equiv1$ ⇒ 与 `J_t=0` 逐位相同。所以 M4 可以「全绿而一次非平凡 Jacobian 都没算过」——那等于没验收。三条必须（运动用例、$J=1/4$ 硬门、背面拒绝反例）分别覆盖：**非平凡路径真的被走到**、**数值正确**、**符号规则真的生效**。

### A.6 M5 —— 性能与健壮性

| 类型 | 判据 | 判定形式 | 实测 |
|---|---|---|---|
| 回归 | 3 场景不崩、3 档分辨率一致、参数面板生效、每 pass 计时存在 | 全部 | 待测 |
| 观察 | 帧时间 vs 现有 `ReSTIRGI`；`M_cap` 矩阵实验（见 A.7） | — | 待测 |

### A.7 两条机制说明（写死，避免下一轮再争）

**判据 6 为什么是 25% 而不是 40%。** 单链 + `M_cap=20` ⇒ $N_{\text{eff}}$ 有上界（实测 12.7–14.8），空间复用的收益拿不到文献值；40% 不是按本设计的能力定的。**25% 是「回归保护门槛」**：定在实测 29.6% 之下留 4.6pp 余量，用途是抓「以后改坏了」，**不是**「论文应该达到多少」的表述。若定在 40%，等于把「改到通过为止」写进判据（违反 A.0.1①）。

**`M_cap` 是参数，不是正确性。** 提升它改的是**偏差/方差权衡**，会把 M1–M3 的验收基线全部作废。留到 M5 做矩阵实验 `M_cap ∈ {20,40,80} × temporalJacobian ∈ {0,1}`，每格记录 MSE、lag（首次达稳态的帧数）、二阶偏差量级、每 pass 耗时。
- **可证伪假设**：*单链 + `M_cap=20` 限制 $N_{\text{eff}}$；若 `M_cap=80` 时噪声改善仍 $<35\%$，则假设成立、收益来自别处（例如候选质量而非记忆长度）。*

### A.8 `J_t` 联动（M4 会改 M3 的输入）

- M3 现在按 `J_t=0` 判 PASS。M4 把 `<temporalJacobian>` 默认翻成 **1** 之后，**必须复跑 M2 与 M3 的全部判据**，用 `J_t=1` 的结果作为**最终基线**；**不得**保留「基线是 0 时代」的旧数据（否则 M5 与真机对比会拿错参照）。
- 事实陈述（别再写成「论文要求」）：论文把 Jacobian 明确放在**空间复用**一节（Eq 11、Fig 7）；**时间复用那一段（Alg.3）从头到尾没有讨论 $J_t$**。所以 $J_t=1$ 是论文的**隐含简化**，本实现**显式修正**它（A/B 协议见 §4.5，验收落点见 A.5）。

---

## 附录 B 状态看板模板

```markdown
# ReSTIR GI 实施看板
| 里程碑 | 编码 | 验证 | 评审 | 状态 | 备注 |
|---|---|---|---|---|---|
| M0 骨架 | ✅ | ✅ | ✅ | 完成 | snapshot 正常，与 NEE 差 0.8% |
| M1 蓄水池 | ✅ | ❌ | - | 返工中 | 收敛出现平台，疑似 p̂ 记账 |
| M2 时间复用 | - | - | - | 未开始 | |
| M3 空间复用 | - | - | - | 未开始 | |
| M4 Jacobian | - | - | - | 未开始 | |
| M5 性能 | - | - | - | 未开始 | |

## 当前阻塞
（一句话）
## 下一步
（一句话）
## 已知问题清单
1. ...
```

---

## 附录 C 文件与路径索引

| 用途 | 路径 |
|---|---|
| 理论文档 | `src\renderer\ReSTIRPT\资料\ReSTIR_PT_资料整理.md` |
| 工程文档 | `src\renderer\ReSTIRPT\资料\ReSTIR_工程落地指南.md` |
| 移位映射专论 | `src\renderer\ReSTIRPT\资料\移位映射与雅可比行列式.md` |
| GI2 现状与已知偏差 | `src\renderer\ReSTIRPT\资料\ReSTIR_GI2_spatial偏差_分析与现状.md` |
| 本手册 | `src\renderer\ReSTIRPT\资料\ReSTIR_GI_多Agent实施手册.md` |
| 参考实现（只读，**有 D1–D6 缺陷**） | `src\renderer\ReSTIRGI\` |
| **目标代码（GI 那一轮的成品）** | `src\renderer\ReSTIRGI2\`（已建成；PT 抄它的骨架） |
| 渲染器注册 | `src\renderer\Renderer.cpp`（GBK，4 行）、`rendererInfo\rendererInfo.xml` |
| 共享 BSDF 工具 | `src\feature\PathTracing\shaders\pathTracingCommon.slang`（GBK，只 NEE 1 盏灯） |
| 共享结构体 | `src\common\Shader\shaderStructType.h` |
| 交接物目录（**每轮必须重建 SPEC**） | `build\logs\<本轮>\`。GI 的 `build/logs/restir_gi2/` **目录还在**（含 `VERIFY_canonical_mis.md` / `BRIEF.md` / `REVIEW.md` / 6 个脚本），但 `SPEC.md` 与 24 GB 原始 png/log 已删 |
| 可执行文件 | `_bin\Release\FzbRenderer_nvvk.exe` |
| 日志 | `_bin\Release\log_FzbRenderer_nvvk.txt`（跑过一次才存在，可能丢尾部） |
| **stderr（真正的排错入口）** | 自己重定向，如 `build\logs\stderr.txt`；`[SlangCompile]` / `Error compiling` 只在这里 |
| 快照（GI2 / PT 自己的） | `_bin\Release\restir_gi2_snapshot.png` / `restir_gi2_snapshot_f<N>.png` |
| 参考图（PathTracing 写的） | `_bin\Release\pt_reference.png` |
| dump 开关 | env `RESTIR_GI2_DEBUG_DUMP=1`（xml `<debugDump value="1">`），只在 saveFrame 帧写；**当前是 61 列**（第 61 列 = `canonMis.w`）。列定义见 `ReSTIR_GI2.cpp` 中 dump 写文件函数前的 `// Columns (60)` 注释块——**注释里的 60 是旧的，以格式串实际参数（61）为准** |
| 论文原文抽取 | `build\logs\restirpt_digest\doc01–doc13.txt`（**已存在，别再重新抽**） |
| 论文页图（需要时） | `build\logs\restirpt_digest\pages\`（400+ 张已渲染，含 `notes/` 子目录） |

---

## 附录 D 修订记录

**2026-12-08 复核**：把本文所有"照做会不会失败"的断言逐条对代码/仓库状态跑了一遍。改的是下面 12 处，**其中 6 处会直接让人走错路**（前 3 处最严重）。

| # | 位置 | 原文 | 现在的事实 | 已改为 |
|---|---|---|---|---|
| 1 | §0 第 4 条、§6.2 输出纪律、§8.1 流程、§9.2、§9.5 | "改完 `.slang` 必须删同名 `.spv`""没删 `.spv` 是改 shader 没效果的首查项" | 现行渲染器（含 GI2/PT）全部走 `compileSlangShader(path, {})`（`Shader.cpp:8-32`），**不读不写 `.spv`**；带缓存的重载无调用点。删了没效果 | 改成"看 stderr 的 `[SlangCompile]` / `Error compiling`"；§9.2 重写 |
| 2 | §8.1 快照代码、§8.5 首查表 | `frameIndex == saveFrame`（抄 LPV） | GI2/PT 是 **`== saveFrame + 1`**（`ReSTIR_GI2.cpp` 的 `preRender()` 里那句；`PathTracingRenderer.cpp:481`） | 改代码片段并写明为什么要 +1 |
| 3 | §8.3 参考图 | "存成 `_bin/Release/reference.png`" | PT 写死 **`pt_reference.png`**（`PathTracingRenderer.cpp:484`）；要设 `<saveFrame>` / `PT_SAVE_FRAME` 才存；`<maxFrames>` 不从 xml 读 | 改文件名、补触发条件、补"只 NEE 一盏灯"的硬约束 |
| 4 | §8.6、§6.2、§6.3 日志路径 | `Select-String _bin\Release\log_FzbRenderer_nvvk.txt` | 该文件**当前不存在**（启动后才建）；`logger.hpp:160` `m_fileFlush=false`，强杀可能丢尾部 | 补 stderr 重定向；警告"日志没 Error"不可靠 |
| 5 | 附录 A 前言 | "权威条文同时存在于 `build/logs/restir_gi2/SPEC.md`" | **`SPEC.md` 已删除**（目录还在，含 `VERIFY_canonical_mis.md` 与脚本） | 标明引用悬空，要求每轮重建 SPEC |
| 6 | 附录 A 全表 | 未提 dump | 所有不变量判据都依赖 `RESTIR_GI2_DEBUG_DUMP=1`，dump 默认关、只在 saveFrame 帧写 | 前言加"没有 dump 一个数也读不到" |
| 7 | §0 目标代码位置、§6.2 M0、附录 B 模板 | 单文件 `shaders/ReSTIR_GI2.slang`（两入口） | 实际是 **5 个 pass 文件**（common/initial/temporal/spatial/shade）+ createGBuffers | 改文件清单 |
| 8 | §6.2 M0 第 2 条、§4.3 STATUS 模板 | "构建 `areaLightsBuffer`""set0 含 `areaLights`" | GI2 已删除该 SSBO（`createSourceData()` 里的注释："no areaLightsBuffer any more"），灯表走 `SceneInfo.lights[]` | 改描述符与数据结构 |
| 9 | §6.2 M0 第 7 条、§5.3 | "注册 4 行（还没做）" | GI2 已注册（`Renderer.cpp:13/:32/:50/:71`、`rendererInfo.xml:6/:69-86`）；`ReSTIR_PT` 名字仍空闲 | 标明"GI 已完成，PT 仍需这 4 行" |
| 10 | §0 / §7 / 附录 A | "实现 ReSTIR GI，M0–M5" | GI 已完成并入库；手册的 M0–M5 与"实测 PASS"是历史基线 | 加 §0.0 状态声明 + PT 替换表；附录 A 前言标明历史基线 |
| 11 | 附录 A.1/A.2 | `areaLightCount`、`vs PT 的 meanAbsLumDiff` 直接可判 | 日志打印的是 clamp 到 `LIGHT_COUNT` 的灯数；PT 只采 `lights[0]`，多灯场景参考本身是错的 | 各加一条括注 |
| 12 | §8.5 像素比对脚本 | 直接用 `System.Drawing` | 在 ConstrainedLanguage 沙箱下 `Add-Type` 会被拒 | 加"先探一行，不行改用 Pillow"的提示 |

**顺带确认、可以放心照做的**（都实测过）：

- 构建命令：`cmake` 在 PATH；`build/` 已配置；根 `CMakeLists.txt:23-24` 带 `CONFIGURE_DEPENDS`，**新增 `.cpp` 不需要手动 reconfigure**。
- §8.2 的"启动 → 轮询 PNG → `Stop-Process`"流程仍然有效（`RESTIR_GI2_SAVE_FRAME` 在构造函数里读，跑满 `maxFrames` 后进程**不退出**，所以必须自己杀）。
- 快照尺寸 = `rendererInfo.xml` 的 `<resolution>`（当前 1280×720）；"平均亮度 > 0.02" 等价于 `meanLum > 5.1`（0–255 量纲）。
- **没有 headless**：`src/main.cpp:12-14` 那条参数注册仍是注释。
- 附录 D 的 GBK 判断正确：`ReSTIR_GI.cpp` 是 GBK；`ReSTIR_GI.h` / `ReSTIR_GIShaderio.h` / `shaders/*.slang` 是 UTF-8。
- 已跟踪的 `*.spv` 只有 7 个（`sky_simple`、`tonemapper`、FLIP×3、`rasterVoxelization`、`deferredShaders`），与本次无关，**不要顺手删**。
- 论文原文抽取 `build\logs\restirpt_digest\doc01–doc13.txt` 与 `pages\` 都还在，**别再重新抽一遍**（那一步花了好几轮）。

### D.2 2026-12-09 增量修订（审计后）

| # | 位置 | 改了什么 | 为什么 |
|---|---|---|---|
| 13 | §0.0、附录 A 前言、附录 C | "`build/logs/restir_gi2/` **目录已删除**" → "**目录还在**（含 `VERIFY_canonical_mis.md` + 6 个脚本），删掉的是 `SPEC.md` 与 24 GB 原始 png/log" | 硬事实错误：目录确实存在，照原写法会让人重建已有的东西、也不敢引用那份验证报告 |
| 14 | §6.2 M0、§8.1、§9.2、附录 A.1/A.4 共 6 处 | 指向 `ReSTIR_GI2.cpp` 的行号（`:501`/`:967`/`:974`/`:1392`/`:1578…`/`:2421-2425`）→ 改成**函数名/注释原文**描述 | `99d338d` 与 `b04f5e2` 之后行号整体漂移（最大 1800 行），照原编号会打开错的代码位置 |
| 15 | 附录 A.0 的 G0.2 | 把 `$\sum m=1$` 这条不变量改成"**同一个 $y$ 上的** $\sum_i m_i=1$" | 原写法与 A.4 注记自相矛盾：`m_c` 在 $Y_c$、`m_j` 在 $Y_j$，逐像素检查必然误报 |
| 16 | 附录 A.0 的 G0.1 | 给 21.8% 补可复现口径，并标明"修复前、未在修复后重测" | 它曾是 G0.1 元规则的唯一证据，却无夹具/帧数/掩膜 |
| 17 | 附录 A.4 的回归①②③ | 三个 PASS 值（29.6% / 5.45% / 16.7%）改成"**——（修复前 X，不可复用）**" | 都是 `1−Σ_j m_j(Y_j)` 时代的基线，修好之后参照系整个变了 |
| 18 | 新增 §8.7 | 补"开关 ≠ 参数"表（`temporalReuse=0` vs `maxFrames=1` vs `mCap=0`；`spatialVisibility=0` 是有偏的） | `d7dc7e0` 新增的两个开关在 5 份文档里**零记载**，最容易被 `maxFrames=1` 冒充 |

> 审计报告：`build/logs/restir_pt/AUDIT_MDS.md`（不入库）。


