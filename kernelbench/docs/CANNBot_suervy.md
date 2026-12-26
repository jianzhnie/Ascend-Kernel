# CANNBot 生态全面调研与使用指南

> 核对日期：2026-12-26
>
> 调研范围包括 [CANNBot 官方门户](https://gitcode.com/org/cann/cannbot/)、[CANNBot SIG 仓库清单](https://gitcode.com/cann/community/tree/master/CANN/sigs/cannbot)、七个相关仓库的公开 README、文档和发布说明。
>
> 本文把已从公开资料核实的事实、仓库设计目标和工程落地建议分开描述。仓库目录、插件迁移状态、版本号和评测口径会变化，使用时应以目标提交和链接页面的当前内容为准。

## 1. 先给结论

CANNBot 不是单一模型，也不是只负责生成代码的聊天机器人。它是一组面向 CANN 与昇腾 NPU 开发的 Agent 工具，把工作流编排、可复用技能、可追溯知识、复杂算子 DSL、统一评测和运行审计连接起来。

一次完整的 CANNBot 任务通常经过以下环节：

1. 由 [`cannbot`](https://gitcode.com/cann/cannbot) 选择插件和工作流。
2. 由 Agent 调用 [`cannbot-skills`](https://gitcode.com/cann/cannbot-skills) 中的设计、编码、调试和优化能力。
3. 由 [`cannbot-knowledge`](https://gitcode.com/cann/cannbot-knowledge) 提供带来源、版本和适用边界的 CANN 知识。
4. 需要表达复杂片上存储、数据搬运和计算流水时，使用 [`cannbot-dsl`](https://gitcode.com/cann/cannbot-dsl)。
5. 在真实设备和工具链上完成编译、运行、精度对拍与性能分析。
6. 使用 [`cann-bench`](https://gitcode.com/cann/cann-bench) 对候选结果进行统一评测。
7. 使用 [`cannbot-sentry`](https://gitcode.com/cann/cannbot-sentry) 记录 Agent 行为并支持观测、捕获、审计和评测。
8. 通过正确性、性能、审计和回归门禁后，再沉淀 Skill、知识卡、模板或实验资产。

### 1.1 核心仓库清单与证据边界

[CANNBot SIG 的公开仓库清单](https://gitcode.com/cann/community/tree/master/CANN/sigs/cannbot) 当前列出六个核心仓库，分别是 `cannbot`、`cannbot-skills`、`cannbot-knowledge`、`cannbot-dsl`、`cann-bench` 和 `cannbot-sentry`。用户提供的 [`cannbot-rsi`](https://gitcode.com/cann/cannbot-rsi) 可以作为关联扩展纳入调研，但目前没有在该公开核心清单中出现。本文因此将它标记为关联或实验性仓库，不把未经权威页面核实的目录、版本和成熟度写成既成事实。

## 2. 仓库全景

| 仓库与地址 | 主要职责 | 主要产物 | 当前公开状态 | 简单理解 |
|---|---|---|---|---|
| [`cannbot`](https://gitcode.com/cann/cannbot) | 应用入口、插件安装和工作流编排 | Plugin、Agent、Workflow、Hook、安装包 | [官方门户](https://gitcode.com/org/cann/cannbot/)提供整包和插件安装入口，插件清单持续演进 | 应用入口 |
| [`cannbot-skills`](https://gitcode.com/cann/cannbot-skills) | 可复用的领域技能和工程模板 | Skill、Agent 配置、脚本、参考资料 | README 说明部分迁移插件副本已删除或冻结，安装器将其交给 `cannbot` 发行包 | 能力模块仓 |
| [`cannbot-knowledge`](https://gitcode.com/cann/cannbot-knowledge) | 可追溯知识卡和只读检索服务 | Markdown 知识卡、索引、MCP `discover/search/read_card` | MCP 服务已公开，索引过期时采用 fail-closed 语义 | 领域知识底座 |
| [`cannbot-dsl`](https://gitcode.com/cann/cannbot-dsl) | 面向 Agent 的复杂算子 Python DSL | Host/Kernel API、算子样例、测试、wheel | [0.8.5 发布说明](https://cannbot-dsl.gitcode.com/en/release-notes/0.8.5.html)显示该版本已发布，具体工具链兼容性仍需按环境核对 | 算子编程抽象层 |
| [`cann-bench`](https://gitcode.com/cann/cann-bench) | CANN 代码任务统一评测 | 任务集、Golden、测例、评测器、报告 | [Season 2 迁移说明](https://gitcode.com/cann/cann-bench/blob/master/docs/guide/season2_migration.md)列出 60 个算子和 5 个等级，Season 1 的 53 个任务归档 | 统一评测基准 |
| [`cannbot-sentry`](https://gitcode.com/cann/cannbot-sentry) | Agent 运行观测、上下文捕获、审计和评测 | Insight、CPX、Sift、运行报告 | [公开 README](https://gitcode.com/cann/cannbot-sentry)标明仓库新建中，`insight` 与 `cpx` 正在迁入，`sift` 尚待迁入 | 质量与可观测性系统 |
| [`cannbot-rsi`](https://gitcode.com/cann/cannbot-rsi) | 递归自改进方向的关联扩展 | 可能涉及策略、记忆、沙箱和版本演进 | 未列入当前 SIG 核心清单，公开权威版本状态不足，使用前应核对仓库 README、分支和提交历史 | 持续改进方向 |

## 3. 生态架构

### 3.1 从需求到可复用资产

```mermaid
flowchart TB
    U["开发者需求"] --> APP["cannbot\n插件与工作流"]
    APP --> EXEC["Agent 执行\n调用 Skills 与 Knowledge"]
    EXEC --> NPU["工具链与真实设备\n编译、运行、Profiling"]
    NPU --> EVAL["cann-bench\n精度与性能评测"]
    EXEC --> OBS["cannbot-sentry\n观测、捕获、审计"]
    EVAL --> DEC["验收与晋级"]
    OBS --> DEC
    DEC --> ASSET["沉淀 Skill、知识卡、模板或版本"]
```

### 3.2 Plugin、Agent、Skill 三层关系

[`cannbot-skills` 的 README](https://gitcode.com/cann/cannbot-skills) 将 Agent 体系解释为三层关系：

```mermaid
flowchart TB
    P["Plugin\n应用编排层"] --> A["Agent\n角色执行层"]
    A --> S["Skill\n知识与工程能力层"]
    S --> R["CANN 工具链与真实设备"]
```

- **Plugin** 决定任务入口、角色顺序、Hook、依赖和安装方式。
- **Agent** 承担方案设计、代码开发、代码检视、测试和性能分析等角色。
- **Skill** 提供可复用知识、模板、检查器和执行步骤。
- 最终结论必须回到编译器、运行时、精度对拍和真实设备结果，不能只依据模型文本判断。

### 3.3 六个核心仓与一个关联仓

```mermaid
flowchart TB
    APP["cannbot\n编排与交付"]
    SK["cannbot-skills\n可复用能力"]
    KB["cannbot-knowledge\n可追溯知识"]
    DSL["cannbot-dsl\n复杂算子表达"]
    BENCH["cann-bench\n统一评测"]
    SENT["cannbot-sentry\n运行质量"]
    RSI["cannbot-rsi\n关联或实验性扩展"]

    APP --> SK
    APP --> KB
    APP --> DSL
    DSL --> BENCH
    SK --> BENCH
    APP --> SENT
    BENCH --> SENT
    SENT -.建议的反馈关系.-> RSI
    RSI -.候选经验.-> SK
    RSI -.候选知识.-> KB
```

虚线表示建议的反馈关系或实验性集成方向，不表示所有仓库已经提供现成的自动化接口。

## 4. 各仓库详细说明

### 4.1 `cannbot`：应用入口和插件编排

**仓库地址**  [https://gitcode.com/cann/cannbot](https://gitcode.com/cann/cannbot)

**主要来源**  [官方门户](https://gitcode.com/org/cann/cannbot/)、[应用仓 README](https://gitcode.com/cann/cannbot)

官方门户将 `cannbot` 定位为把场景插件编排成工作流，并安装到不同 Agent 客户端的应用仓。公开场景覆盖算子开发、性能调优、模型迁移和推理优化。

#### 典型目录

```text
cannbot/
├── plugins-official/       # 官方插件入口
├── plugins-community/      # 社区插件入口
├── script/                 # npm 工程、构建和统一安装器
├── vendor/                 # 锁定的共享依赖
├── docs/                   # 架构、工作流和安装文档
└── tests/                  # 构建、安装和行为验证
```

目录名称可能随分支和迁移调整，实际开发应以目标分支的 [README](https://gitcode.com/cann/cannbot) 和目录为准。

#### 官方插件入口

[官方门户插件页](https://gitcode.com/org/cann/cannbot/)当前展示的主要入口如下：

| 插件 | 典型任务 |
|---|---|
| `ops-direct-invoke` | Ascend C 直调算子开发 |
| `ops-direct-invoke-flash` | 从公式、CPU 函数或自然语言需求生成 Ascend C 核函数 |
| `ops-registry-invoke` | ACLNN 或 GEIR 注册型自定义算子开发 |
| `torch-compile` | 图模式迁移、故障诊断和性能优化 |
| `model-infer-optimize` | 模型迁移、精度对齐和推理性能优化 |
| `hccl-op-generator` | HCCL 通信算子开发 |
| `triton-op-generator` | Triton-Ascend 算子生成和调优 |
| `catlass-op-generator` | CATLASS 矩阵和注意力算子开发 |
| `ops-perf-optimize` | 已有算子的性能测量、瓶颈定位和逐用例复测 |
| `tilelang-op-orchestrator` | TileLang 算子设计、生成、测试、调优和检视 |
| `pypto-op-orchestrator` | PyPTO 算子开发、精度验证和性能调优 |

#### 安装方式

[官方 README](https://gitcode.com/cann/cannbot)给出的 npm 安装形式如下：

```bash
npx @cannbot-plugin/cannbot@latest install \
  ops-direct-invoke \
  --tool opencode
```

源码安装通常需要递归拉取 submodule，并将插件初始化到目标项目：

```bash
git clone --recurse-submodules --shallow-submodules \
  https://gitcode.com/cann/cannbot.git

cd cannbot
bash plugins-official/ops-direct-invoke/init.sh \
  project opencode /absolute/path/to/your-project
```

安装命令会随插件迁移和安装器版本变化。第一次使用时，应先查看插件目录中的 `quickstart.md`、`init.sh` 和 `plugin-install.json`。

#### 关键设计

- 通过 `plugin-sources.json` 声明插件所需的共享 Skill。
- 源码模式可以通过软链接复用 Skill，npm 构建模式将声明的 Skill 复制到自包含发行包。
- `plugin-install.json` 可声明外部依赖、初始化顺序和需要校验的路径。
- 插件仓负责编排和交付，通用 Skill 和知识正文应尽量维护在独立仓库。

### 4.2 `cannbot-skills`：可复用能力仓

**仓库地址**  [https://gitcode.com/cann/cannbot-skills](https://gitcode.com/cann/cannbot-skills)

**主要来源**  [README](https://gitcode.com/cann/cannbot-skills)、[功能目录](https://gitcode.com/cann/cannbot-skills/tree/master)

#### 当前状态

README 明确说明，`torch-compile`、`ops-direct-invoke`、`ops-direct-invoke-flash`、`ops-perf-optimize`、`model-infer-optimize`、`ascendc-port-orchestrator`、`collaborative-agent-kernel-evolution` 和 `pypto-op-orchestrator` 等插件的仓内副本已经删除，其他已迁移插件在本仓冻结并计划后续删除。`install.sh` 和 `install-helper` 会把已迁移插件交给 `cannbot` 的已发布安装包。

因此，当前使用建议是：

- 需要完整官方插件时，优先使用 [`cannbot` 安装器](https://gitcode.com/cann/cannbot)。
- 需要单独复用 Skill 时，继续使用 [Skills 安装方式](https://gitcode.com/cann/cannbot-skills)。
- 不要把迁移期的冻结目录当作长期稳定接口。

#### 目录结构

```text
cannbot-skills/
├── ops/                  # 算子 Skills
├── model/                # 模型相关 Skills
├── graph/                # 图模式 Skills
├── runtime/              # Runtime Skills
├── infra/                # 工程基础设施和协作 Skills
├── tools/                # 工具链 Skills
├── plugins-official/     # 保留或冻结的官方插件入口
├── plugins-community/    # 社区插件入口
├── scripts/              # 安装器和仓库级工具
├── docs/                 # 使用和架构文档
└── tests/                # 自动化测试
```

#### 能力范围

- Ascend C 直调和注册型算子开发
- CATLASS、PyPTO、TileLang 和 Triton-Ascend
- `torch.compile` 图模式和运行时诊断
- 模型迁移、推理优化和训练诊断
- Runtime API 适配、工具链诊断和 GitCode 协作

#### 安装单个 Skill

```bash
npx skills add https://gitcode.com/cann/cannbot-skills.git --list

npx skills add https://gitcode.com/cann/cannbot-skills.git \
  --skill ascendc-env-check --agent opencode
```

### 4.3 `cannbot-knowledge`：可追溯知识底座

**仓库地址**  [https://gitcode.com/cann/cannbot-knowledge](https://gitcode.com/cann/cannbot-knowledge)

**主要来源**  [仓库 README](https://gitcode.com/cann/cannbot-knowledge)、[MCP README](https://gitcode.com/cann/cannbot-knowledge/blob/master/mcp-server/README.md)、[MCP 工具参考](https://gitcode.com/cann/cannbot-knowledge/blob/master/mcp-server/TOOLS.md)

CANN API、编译器版本和算子调优经验经常存在版本差异。知识库的目标是把结论写成可查询、可审计、带来源和适用边界的知识卡，而不是堆积聊天记录。

#### 适合沉淀的内容

- Ascend C API 的语义、参数和限制
- PyPTO、TileLang、Triton 等编程模型
- 算子设计、Tiling、数据搬运和同步方法
- 编译、运行、精度和性能问题排查
- Runtime API 选型以及迁移候选
- 从 Agent Trace 和复现实验中提炼的 Runbook

#### 知识目录和卡片

```text
cannbot-knowledge/
├── knowledge/             # 知识正文目录
├── .agents/skills/        # Query、Ingest、Lint 和领域消费流程
├── mcp-server/            # discover/search/read_card 只读服务
├── docs/                  # 安装、设计和治理文档
└── scripts/               # 索引、检查和构建脚本
```

知识卡使用 Markdown 加 YAML Frontmatter 表达，通常记录平台、工具链版本、知识类型、来源链接、适用条件、失效边界和生命周期状态。

#### MCP 检索闭环

```mermaid
flowchart LR
    A["官方文档、固定版本源码或实验"] --> B["Ingest / Producer"]
    B --> C["Markdown 知识卡"]
    C --> D["Lint、索引和来源检查"]
    D --> E["discover / search"]
    E --> F["read_card 返回正文与来源"]
```

[MCP README](https://gitcode.com/cann/cannbot-knowledge/blob/master/mcp-server/README.md)说明服务提供只读的 `discover`、`search` 和 `read_card` 工具。推荐先 `discover` 确认端点、认证和索引，再 `search` 获取有效 `path`，最后用 `read_card` 读取正文。[TOOLS.md](https://gitcode.com/cann/cannbot-knowledge/blob/master/mcp-server/TOOLS.md)规定了参数和返回结构。索引缺失或过期时服务会 fail-closed，不应手工猜测卡片路径。

#### Agent 使用原则

1. 先确定目标平台、CANN 版本和任务场景。
2. 用问题、API 名称和错误信号进行检索。
3. 读取卡片来源和适用边界。
4. 将卡片路径、版本和关键结论写入任务证据。
5. 发现与当前头文件或实测不一致时，标记为待复核，不直接覆盖知识正文。

### 4.4 `cannbot-dsl`：复杂算子的编程抽象层

**仓库地址**  [https://gitcode.com/cann/cannbot-dsl](https://gitcode.com/cann/cannbot-dsl)

**主要来源**  [文档站](https://cannbot-dsl.gitcode.com/)、[0.8.5 发布说明](https://cannbot-dsl.gitcode.com/en/release-notes/0.8.5.html)、[源码仓](https://gitcode.com/cann/cannbot-dsl)

#### 核心模型

CANNBot-DSL 是面向昇腾复杂算子的 Python DSL。公开文档提供 `@kernel`，通常通过 `cannbotdsl` 或 `cbd` 使用，用于声明在 NPU AI Core 上运行的核函数，并使用 Host 侧代码组织调用和数据准备。编程模型覆盖：

- SIMD 向量编程
- SIMT 多线程编程
- GM、片上 Buffer 和 RingBuffer 管理
- 数据搬运、片上存储和同步
- AICPU、Cube、向量以及通信相关接口
- 按需编译、预编译、加载和 wheel 打包

`Buffer` 和 `RingBuffer` 的同步可由框架根据读写关系辅助插入，复杂流水线仍需要开发者验证数据依赖和硬件行为。

#### 公开样例

公开样例覆盖矩阵乘、量化矩阵乘、注意力、VoxelConv、PointNet 和其他复杂算子。文档站提供学习路径、环境准备、编程模型、API 参考、样例和发行说明。

#### 版本状态和兼容性

[CANNBot-DSL 0.8.5 发布说明](https://cannbot-dsl.gitcode.com/en/release-notes/0.8.5.html)显示该版本于 2026-12-04 发布到 PyPI，并增加 `BlockSync`、向量数据搬运、AICPU 和编译器诊断能力，同时提供 CPython 3.9 到 3.14 的 Linux wheel。升级时需要同时核对 CANN SDK、Kernel 启动配置和寄存器 API 调用。

DSL 能安装不代表所有样例都能在当前环境运行。执行样例前应核对：

- 编译器目标和工具链版本
- CANN Toolkit 与 DSL wheel 的版本关系
- Host API、寄存器 API 和 Kernel 启动配置
- Buffer、RingBuffer、同步原语在目标环境中的实现
- 精度、布局、性能和多核行为

### 4.5 `cann-bench`：统一评测和质量标尺

**仓库地址**  [https://gitcode.com/cann/cann-bench](https://gitcode.com/cann/cann-bench)

**主要来源**  [仓库 README](https://gitcode.com/cann/cann-bench)、[评测规范](https://gitcode.com/cann/cann-bench/blob/master/docs/spec/benchmark_spec.md)、[Season 2 迁移说明](https://gitcode.com/cann/cann-bench/blob/master/docs/guide/season2_migration.md)

#### 仓库职责

`cann-bench` 使用任务描述、Golden、测例、构建工具和评测器评估 AI 或 Agent 的 CANN 代码能力。公开资料明确区分主线题集和历史归档，成绩必须记录题集版本。

#### Season 2 题集范围

[Season 2 迁移说明](https://gitcode.com/cann/cann-bench/blob/master/docs/guide/season2_migration.md)给出的主线范围如下：

| 等级 | 名称 | 算子数 |
|---|---|---:|
| L1 | 基础 | 2 |
| L2 | 中级 | 13 |
| L3 | 高级 | 27 |
| L4 | 复杂 | 13 |
| L5 | 挑战级 | 5 |
| **合计** |  | **60** |

每题公开 case ID 为 1 到 20，共 1200 个公开用例。原 53 个任务及其 metadata 保存在 `archives/season1/tasks/`，复现旧题集时必须显式指定归档目录，Season 1 与 Season 2 的成绩不能直接混排。

#### 目录结构

```text
cann-bench/
├── tasks/                 # 当前题集、算子规格和元数据
├── archives/              # 历史题集归档
├── src/                   # 评测器和评分实现
├── examples/              # 提交工程和开发样例
├── tests/                 # 单元、集成和一致性测试
├── bench_lab/             # 实验和报告工具
├── docker/                # 容器化评测环境
├── scripts/               # 运行、打包和辅助脚本
├── docs/                  # 规范和设计文档
└── VERSION                # 框架或题集版本信息
```

#### 三层评测框架

| 层次 | 内容 | 结果 |
|---|---|---|
| 数据层 | 任务描述、接口、Golden、公开和隐藏测例、性能元数据 | 明确要实现什么 |
| 评测层 | 编译或运行正确性、精度比较和性能评分 | 明确是否正确、是否够快 |
| 应用层 | 报告、CI、排行榜和问题闭环 | 支撑模型选择、训练评估和工程改进 |

#### 当前评分口径

[评测规范](https://gitcode.com/cann/cann-bench/blob/master/docs/spec/benchmark_spec.md)为 tasks 2.x 题集定义了以下权重：

| 维度 | 符号 | tasks 2.x 权重 | 评测含义 |
|---|---|---:|---|
| 编译或运行正确性 | `w_c` | 0.05 | 提交能否编译并完成运行 |
| 精度正确性 | `w_f` | 0.20 | 每个用例是否通过 Golden 数值比较 |
| 全用例通过奖励 | `w_b` | 0.05 | 所有用例精度通过才获得 |
| 性能优化性 | `w_p` | 0.70 | 基于硬件锚定性能分 |

题集 1.x 的历史权重是 `0.20 / 0.30 / 0 / 0.50`。权重选择优先级是显式 profile，其次是 `CANN_BENCH_SCORE_WEIGHTS`，最后读取实际评测题集 `metadata/VERSION` 的大版本。复算报告必须记录最终采用的权重档，不能只写“Season 2”。

#### HAP 单用例性能分

在有效锚点且 `T_cand >= T_HW` 时，当前默认 `eq3` 公式为：

```text
HAP_i = (T_baseline,i - T_HW,i) /
        ((T_cand,i - T_HW,i) + (T_baseline,i - T_HW,i))
```

其中 `T_cand` 是候选 Kernel 实测时间，`T_baseline` 是基线实现时间，`T_HW` 是题集元数据提供的硬件下界。该公式满足：

- `T_cand = T_baseline` 时，`HAP_i = 0.5`
- `T_cand = T_HW` 时，`HAP_i = 1`
- `T_cand` 越大，性能分越接近 0

当 `T_cand < T_HW` 时，当前实现改走独立的硬件加速比奖励分支：

```text
HAP_i = min(T_HW,i / T_cand,i, PER_CASE_SCORE_CAP)
```

公开规范当前将 `PER_CASE_SCORE_CAP` 设为 3。锚点或分母非法时，该用例的性能项不能判分，不能把异常值当成有效高分。`eq3_log` 作为可选实验指标存在，默认行为仍以评测规范和实际配置为准。

#### 单算子与总分

当前规范使用如下聚合形式：

```text
EachOperatorScore = [ w_c · δ_compile/runtime
                    + w_b · δ_all
                    + Σ_i δ_precision,i · (w_f + w_p · HAP_i) / N ] · 100
```

其中 `δ_compile/runtime` 在整份提交失败时为 0，部分用例运行失败时按通过比例计算。`δ_precision,i` 表示用例精度是否通过，`δ_all` 表示所有用例精度均通过，`N` 是有效用例数。各等级得分为该等级所有算子得分之和，benchmark 总分为 L1 到 L5 的总和。

公开规范当前将 `PER_CASE_SCORE_CAP` 设为 3，将 `OPERATOR_SCORE_CAP` 设为 120。超过单算子上限的未截断值应保留在报告中，便于复核评分。

#### 评测结果必须保存

- 题集版本、任务 ID 和测试用例清单
- 候选代码的 Git commit 或提交包哈希
- 设备与工具链元数据
- 编译、运行和精度失败用例
- 原始耗时、HAP、各项权重和最终评分
- 评测报告与复现命令

### 4.6 `cannbot-sentry`：质量与可观测性

**仓库地址**  [https://gitcode.com/cann/cannbot-sentry](https://gitcode.com/cann/cannbot-sentry)

**主要来源**  [仓库 README](https://gitcode.com/cann/cannbot-sentry)、[跨包文档](https://gitcode.com/cann/cannbot-sentry/tree/master/docs)

#### 当前状态

公开 README 将仓库标记为新建中，并说明代码正从 `cannbot-skills` 的 `plugins-community/cannbot-insight` 迁入 `packages/insight` 和 `packages/cpx`。`packages/sift` 仍标记为待迁入。仓库状态不应写成完整、稳定的三包发行版，安装和包版本以当前 README 与包目录为准。

#### 四类能力

| 能力 | 主要问题 | 典型产物 |
|---|---|---|
| Observe | Agent 运行时发生了什么 | Token、成本、上下文、Turn、Tool、Skill 时间线和文件现场 |
| Capture | 实际发送了什么请求和响应 | 捕获的 LLM 上下文、脱敏后的凭据字段和请求记录 |
| Audit | 是否按声明的流程执行 | Skill、Agent、Workflow 与实际行为的证据对账 |
| Evaluate | 结果是否更好、更安全 | 静态规则、动态 A/B、版本对比、结论报告和 CI 门禁 |

#### 包结构

```text
cannbot-sentry/
├── packages/insight/      # 会话观测和现场重建
├── packages/cpx/          # 网关旁路捕获和脱敏
├── packages/sift/         # 审计、评测和质量判断，当前待迁入
├── scripts/               # 安装、测试和治理脚本
└── docs/                  # 跨包架构和安装文档
```

公开 README 强调以下原则：

- 零侵入，不修改 Agent 或宿主工具的核心工作流
- 本地优先，默认不把会话数据发送到外部服务
- API Key 在写盘前脱敏
- 多用户场景按用户隔离数据、凭据和端口
- 各包通过运行时数据格式和 CLI 协作，避免不必要的构建耦合

### 4.7 `cannbot-rsi`：递归自改进方向的关联仓

**仓库地址**  [https://gitcode.com/cann/cannbot-rsi](https://gitcode.com/cann/cannbot-rsi)

**核对来源**  [CANNBot SIG 仓库清单](https://gitcode.com/cann/community/tree/master/CANN/sigs/cannbot)、[CANNBot 官方门户](https://gitcode.com/org/cann/cannbot/)

#### 证据边界

当前官方门户和 SIG 核心仓库清单没有列出 `cannbot-rsi`，本次公开检索也没有取得足以确认其目录、版本和已交付能力的权威 README。因此，本文只把它作为 RSI 方向的关联或实验性入口，不把策略、记忆、沙箱和版本演进写成已经实现的模块。

#### 建议的 RSI 闭环

```mermaid
flowchart TB
    BASE["固定任务与基线"] --> GEN["生成候选实现"]
    GEN --> RUN["隔离构建、运行和 Profiling"]
    RUN --> SCORE["cann-bench 与回归门禁"]
    SCORE --> MEMORY["记录代码、配置、日志和结果"]
    MEMORY --> SELECT["筛选可复用经验"]
    SELECT --> NEXT["更新 Skill、知识卡或搜索策略"]
    NEXT --> GEN
```

可以按以下模型设计 RSI，但不要把这些名称当作当前仓库已经存在的模块：

| 层次 | 优化对象 | 需要的证据 |
|---|---|---|
| Artifact | Kernel、DSL 算子、Tiling 和配置 | 正确性、性能、内存和可复现日志 |
| Harness | Workflow、Prompt、Skill、检查器和路由 | 同一任务上的成功率、成本、耗时和失败类型 |
| Meta | 搜索策略、记忆筛选和评测机制 | 跨任务收益、回归风险和资源预算 |

## 5. 一次完整的 CANNBot 算子开发流程

```mermaid
flowchart TB
    A["1. 明确需求、目标平台和版本"] --> B["2. 选择插件与工作流"]
    B --> C["3. 查询 Skills 与 Knowledge"]
    C --> D["4. 生成或修改算子代码"]
    D --> E["5. 编译、精度对拍和 Profiling"]
    E --> F["6. cann-bench 标准化评测"]
    F --> G["7. Sentry 审计执行证据"]
    G --> H["8. 通过门禁后沉淀可复用资产"]
```

### 步骤 1  固化环境

记录目标平台、CANN Toolkit、驱动、固件、编译器、Python、PyTorch、运行时、DSL wheel、Agent 客户端和插件版本。

### 步骤 2  选择工作流

| 需求 | 推荐入口 |
|---|---|
| Ascend C 直调 Kernel | `ops-direct-invoke` |
| 从公式或 CPU 函数生成 Kernel | `ops-direct-invoke-flash` |
| ACLNN 或 GEIR 注册型算子 | `ops-registry-invoke` |
| Triton-Ascend | `triton-op-generator` |
| TileLang | `tilelang-op-orchestrator` |
| PyPTO | `pypto-op-orchestrator` |
| 复杂矩阵、注意力或 CATLASS | `catlass-op-generator` |
| 已有算子性能调优 | `ops-perf-optimize` |
| 图模式 | `torch-compile` |
| 模型推理迁移和优化 | `model-infer-optimize` |

插件名称和安装参数会更新，使用前应回到 [官方插件列表](https://gitcode.com/org/cann/cannbot/) 核对。

### 步骤 3  先查知识，再写代码

检索时带上目标平台、CANN 版本和算子场景。读取知识卡来源和适用边界，必要时回到固定版本头文件、官方文档或小实验确认。

### 步骤 4  本地验证

至少执行以下检查：

- 构建验证，确认没有编译器和链接错误
- Golden 对拍，覆盖 dtype、shape、边界值和异常分支
- 非公开尺寸或随机输入验证，避免对公开用例写死
- Profiling，区分 Kernel 时间、Host 开销、同步和内存搬运
- 多次运行，确认结果和性能稳定

### 步骤 5  标准化评测

使用 [`cann-bench 评测规范`](https://gitcode.com/cann/cann-bench/blob/master/docs/spec/benchmark_spec.md)，保存题集版本、任务 ID、候选代码哈希、设备和工具链元数据、精度结果、性能原始结果、评分权重和报告。

### 步骤 6  审计与沉淀

Sentry 记录 Agent 使用过的 Skill、Knowledge、Tool 和文件变更。只有经过正确性、性能、审计和回归门禁的经验，才适合沉淀到公共 Skill 或知识卡。

## 6. 通用落地路线

| 阶段 | 目标 | 验收标准 |
|---|---|---|
| P0 环境基线 | 固化目标平台和软件版本 | 保存设备、Toolkit、驱动、编译器和 Python 依赖 |
| P1 Agent 接入 | 安装 `cannbot` 和目标客户端 | 能初始化插件、Skill 和项目配置 |
| P2 Skill 适配 | 筛选目标平台可用的 Skill | 每个 Skill 有前置条件和失败处理 |
| P3 Knowledge 治理 | 增加目标平台 API、内存和编译器知识卡 | 卡片包含来源、版本、平台和失效边界 |
| P4 算子闭环 | 完成生成、构建、精度和 Profiling | 至少一个算子可以复现 |
| P5 Benchmark | 接入 `cann-bench` 或等价回归集 | 精度、性能、资源和日志全部归档 |
| P6 Sentry | 保存 Agent 行为和上下文证据 | 可重建 Skill、Tool、文件和结果时间线 |
| P7 RSI | 只晋级有证据的优化经验 | 新任务收益可复现，失败候选可回滚 |

### 常见风险

- 把未经目标平台验证的样例直接编译
- 只看 DSL 能安装，没有验证 Host/Kernel API 和编译器兼容性
- 只记录最终分数，没有保存硬件元数据和原始耗时
- 让 Agent 根据公开测例硬编码，没有隐藏或随机用例验证
- 把一次成功实验直接写入公共 Knowledge，缺少版本、来源和回归证据
- 把 Sentry 捕获日志当作评测结论，忽略真实设备的精度和性能门禁
- 把 RSI 策略改动和 Kernel 改动混在同一个不可回滚提交中

## 7. 工程治理建议

### 7.1 版本与证据

每次任务建议生成一个不可变的实验记录目录：

```text
run-record/
├── environment.json       # 平台、驱动、Toolkit、Python 版本
├── task.json              # 任务、评测集和输入约束
├── source.json            # Git commit、分支和提交包哈希
├── build.log              # 编译和安装日志
├── correctness.json       # 精度对拍结果
├── performance.json       # 原始耗时、Profiling 和评分
├── sentry-trace.jsonl     # Agent、Tool、Skill 和文件轨迹
└── decision.md            # 保留、回滚或待复核结论
```

### 7.2 安全边界

- Token、API Key 和模型凭据不得写入 Skill、知识卡和公开日志。
- Capture 组件必须在落盘前脱敏，并限制导出范围。
- 外部知识只能作为候选输入，关键结论需要来源和版本。
- Agent 生成的代码必须经过构建、精度和性能验证，不能用自然语言解释代替实测。
- RSI 只能修改明确授权的工作区，必须保留 diff、评测结果和回滚点。

## 8. 常见问题

### CANNBot 和 CANNBench 是什么关系

CANNBot 负责把需求变成可执行的 Agent 工作流，CANNBench 负责把代码结果变成可比较的评测证据。前者偏执行，后者偏测量，两者结合后才能形成可复盘的工程闭环。

### `cannbot-skills` 里的插件还应该直接安装吗

已经迁移的官方插件应优先从 [`cannbot` 应用仓](https://gitcode.com/cann/cannbot)安装。独立 Skill 可以继续使用 [`npx skills add`](https://gitcode.com/cann/cannbot-skills)安装。具体以目标分支的迁移公告和安装助手为准。

### CANNBot-DSL 是否等于 Ascend C

不是。DSL 提供更高层的 Python 编程抽象和编译、打包能力，底层仍然依赖昇腾工具链和目标硬件。它与 Ascend C、TileLang、Triton 的定位不同，应按算子类型和团队熟悉度选择。

### `cannbot-rsi` 是否已经形成完整自动闭环

当前公开权威入口不足以证明这一点。可以把它作为 RSI 方向的关联仓和实验入口，但必须以实际 README、测试、运行记录和可复现收益确认成熟度。

## 9. 参考链接

### 官方入口

- [CANNBot 官方门户](https://gitcode.com/org/cann/cannbot/)
- [`cannbot` 应用仓](https://gitcode.com/cann/cannbot)
- [CANNBot SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/cannbot)
- [`cannbot-skills`](https://gitcode.com/cann/cannbot-skills)
- [`cannbot-knowledge`](https://gitcode.com/cann/cannbot-knowledge)
- [`cannbot-sentry`](https://gitcode.com/cann/cannbot-sentry)
- [`cannbot-dsl`](https://gitcode.com/cann/cannbot-dsl)
- [`cann-bench`](https://gitcode.com/cann/cann-bench)
- [`cannbot-rsi`](https://gitcode.com/cann/cannbot-rsi)

### 关键文档

- [`cannbot` README](https://gitcode.com/cann/cannbot)
- [`cannbot-skills` README](https://gitcode.com/cann/cannbot-skills)
- [`cannbot-knowledge` MCP README](https://gitcode.com/cann/cannbot-knowledge/blob/master/mcp-server/README.md)
- [`cannbot-knowledge` MCP 工具参考](https://gitcode.com/cann/cannbot-knowledge/blob/master/mcp-server/TOOLS.md)
- [CANNBot-DSL 文档站](https://cannbot-dsl.gitcode.com/)
- [CANNBot-DSL 0.8.5 发布说明](https://cannbot-dsl.gitcode.com/en/release-notes/0.8.5.html)
- [`cann-bench` 评测规范](https://gitcode.com/cann/cann-bench/blob/master/docs/spec/benchmark_spec.md)
- [`cann-bench` Season 2 迁移说明](https://gitcode.com/cann/cann-bench/blob/master/docs/guide/season2_migration.md)
- [`cannbot-sentry` 跨包文档](https://gitcode.com/cann/cannbot-sentry/tree/master/docs)

## 10. 调研口径与局限

- Star 数、最新版本、插件列表和设备支持矩阵都属于动态信息，本文不把它们作为稳定接口。
- CANNBot 官方插件正在从 `cannbot-skills` 迁移到 `cannbot`，同名目录在不同提交中可能出现删除、冻结或迁移。
- `cannbot-sentry` 仍处于包迁移阶段，不能把规划中的 `sift` 能力写成已经发布的稳定包。
- `cannbot-rsi` 未出现在当前门户和 SIG 核心清单中，本文只保留其关联定位和验证建议，不虚构未经核实的源码目录与版本状态。
- CANNBench 的评分会随题集大版本、权重 profile 和实现版本变化，最终结果必须附带题集版本、权重和原始报告。
