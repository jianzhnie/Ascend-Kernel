# CANNBot 生态调研


## 1. 生态总览

CANNBot 是面向 CANN 和昇腾 NPU 开发的智能体基础设施。它由多个职责清晰的仓库组成。

| 仓库                | 链接                                         | 主要职责                               | 简单理解           |
| ------------------- | -------------------------------------------- | -------------------------------------- | ------------------ |
| `cannbot`           | <https://gitcode.com/cann/cannbot>           | Plugin、Agent、Workflow 和安装交付     | 应用入口           |
| `cannbot-rsi`       | <https://gitcode.com/cann/cannbot-rsi>       | 递归自改进、策略、记忆、沙箱和版本演进 | 持续改进引擎       |
| `cannbot-knowledge` | <https://gitcode.com/cann/cannbot-knowledge> | 可追溯知识卡、检索和知识治理           | 领域知识底座       |
| `cannbot-sentry`    | <https://gitcode.com/cann/cannbot-sentry>    | Agent 运行观测、审计和评测             | 质量与可观测性系统 |
| `cannbot-skills`    | <https://gitcode.com/cann/cannbot-skills>    | 可复用 Skill、模板、脚本和参考资料     | 能力模块仓         |
| `cann-bench`        | <https://gitcode.com/cann/cann-bench>        | 算子生成、精度和性能评测               | 统一评测基准       |
| `cannbot-dsl`       | <https://gitcode.com/cann/cannbot-dsl>       | 面向 Agent 的 DSL 和复杂算子示例       | 算子编程抽象层     |

## 2. 生态架构

```mermaid
flowchart TB
    U["开发者需求"]
    APP["cannbot\n应用入口与工作流"]
    SKILL["cannbot-skills\n可复用技能模块"]
    KB["cannbot-knowledge\n可追溯知识库"]
    DSL["cannbot-dsl\n算子 DSL 与示例"]
    BENCH["cann-bench\n统一评测基准"]
    SENTRY["cannbot-sentry\n观测、审计、评测"]
    RSI["cannbot-rsi\n递归自改进框架"]
    NPU["CANN / Ascend NPU\n编译、运行与性能验证"]

    U --> APP
    APP --> SKILL
    APP --> KB
    APP --> DSL
    APP --> NPU
    NPU --> BENCH
    APP --> SENTRY
    SENTRY --> RSI
    BENCH --> RSI
    RSI --> SKILL
    RSI --> KB
```

一次完整任务的逻辑链路如下：

```text
用户需求
  ↓
cannbot 选择 Plugin 和 Workflow
  ↓
加载 cannbot-skills 中的能力
  ↓
从 cannbot-knowledge 检索设计、实现和调试知识
  ↓
生成代码并在昇腾设备上编译运行
  ↓
使用 cann-bench 验证精度和性能
  ↓
使用 cannbot-sentry 记录和审计 Agent 行为
  ↓
将有效经验沉淀回 Skill、Knowledge 或 RSI 资产
```

> 上述闭环是生态的目标协作方式。当前各仓库已经存在明确的 Skill、知识库和插件关系，`cannbot-rsi` 的完整自动演进闭环仍在建设中。

## 3. cannbot

### 3.1 仓库定位

[`cannbot`](https://gitcode.com/cann/cannbot) 是 CANNBot 的应用仓和用户入口，负责：

- 组织 Plugin
- 编排 Agent
- 管理 Workflow
- 配置 Hooks
- 管理外部依赖
- 适配 OpenCode、Codex、Claude Code、TRAE、DSH、CodeArts
- 构建和发布 npm 安装包

`cannbot` 通过 Git submodule 锁定 `cannbot-skills` 的版本，再通过 `plugin-sources.json` 声明每个 Plugin 需要的 Skill。源码安装使用软链接，npm 发布时将 Skill 复制到自包含安装包中。

### 3.2 目录结构

```text
cannbot/
├── plugins-official/       # 官方 Plugin
├── plugins-community/      # 社区 Plugin
├── script/                 # npm 工程与统一安装器
├── vendor/
│   └── cannbot-skills/     # Skill Git submodule
├── tests/                  # 安装、构建和行为测试
└── docs/                   # 架构和使用文档
```

### 3.3 官方 Plugin

| Plugin                     | 功能                                  |
| -------------------------- | ------------------------------------- |
| `ops-direct-invoke`        | Ascend C 直调算子开发                 |
| `ops-direct-invoke-flash`  | 从公式、CPU 函数或文本描述生成 Kernel |
| `ops-registry-invoke`      | 通过 ACLNN 或 GEIR 注册算子           |
| `torch-compile`            | `npugraph_ex` 图模式配置、诊断和优化  |
| `model-infer-optimize`     | NPU 模型迁移、精度对齐和推理性能优化  |
| `hccl-op-generator`        | HCCL AICPU / CCU 通信算子开发         |
| `triton-op-generator`      | Triton-Ascend 算子生成和优化          |
| `catlass-op-generator`     | CATLASS 六阶段算子开发                |
| `ops-perf-optimize`        | Ascend C 算子端到端性能调优           |
| `tilelang-op-orchestrator` | TileLang 算子设计、生成、测试和调优   |
| `pypto-op-orchestrator`    | PyPTO 算子开发、精度验证和性能调优    |

### 3.4 典型工作流

```mermaid
flowchart LR
    A["选择 Plugin"] --> B["Agent 分析需求"]
    B --> C["调用 Skill 和知识库"]
    C --> D["生成或修改代码"]
    D --> E["编译、运行和测试"]
    E --> F["精度与性能验收"]
```

### 3.5 安装示例

```bash
# 使用 npm 安装指定 Plugin
npx @cannbot-plugin/cannbot@latest install \
  ops-direct-invoke \
  --tool opencode
```

源码安装：

```bash
git clone --recurse-submodules --shallow-submodules \
  https://gitcode.com/cann/cannbot.git

cd cannbot/plugins-official/ops-direct-invoke

bash init.sh project \
  opencode \
  /absolute/path/to/your-project
```

## 4. cannbot-knowledge

### 4.1 仓库定位

[`cannbot-knowledge`](https://gitcode.com/cann/cannbot-knowledge) 是 CANNBot 的公共领域知识底座，沉淀：

- Ascend C API 语义和限制
- PyPTO、TileLang、Triton 编程模型
- 算子设计、实现和优化方法
- 编译、运行、精度和性能问题排查
- Runtime API 选型和 CUDA API 替代分析
- 从 Agent Trace 中提炼出的 Runbook

知识正文必须能够追溯到官方文档、固定版本源码或可复现实验。

### 4.2 知识处理流程

```mermaid
flowchart TB
    A["官方文档\n固定版本源码\n可复现实验"]
    B["Ingest / Producer"]
    C["Markdown 知识卡"]
    D["knowledge-lint"]
    E["knowledge-query"]
    F["cannbot / 其他 Agent"]

    A --> B --> C
    C --> D
    C --> E --> F
```

知识卡采用 Markdown + YAML Frontmatter，参考 Open Knowledge Format。每张卡可记录：

- 适用平台
- 适用版本
- 知识类型
- 来源
- 生命周期
- 适用条件
- 失效边界
- Concept ID

目录示例：

```text
knowledge/
└── ops/
    └── ascendc/
        └── apis/
            └── utils_api/
                └── cpp_stdlib/
                    └── math_functions/
                        └── ceil_division.md
```

### 4.3 主要 Skill

| Skill                          | 功能                                   |
| ------------------------------ | -------------------------------------- |
| `knowledge-query`              | 查询知识卡并生成审计 receipt           |
| `ascendc-api-knowledge-query`  | 按硬件平台查询 Ascend C API            |
| `query-ascendc-capi`           | 检索 Ascend 950 C API                  |
| `runtime-api-knowledge-query`  | 比较 CANN Runtime API 和 CUDA 候选替代 |
| `knowledge-ingest`             | 导入来源并生成候选知识卡               |
| `knowledge-lint`               | 检查目录、Frontmatter、来源和导航      |
| `ops-knowledge-trace-ingest`   | 从算子开发轨迹提炼 Runbook             |
| `model-knowledge-trace-ingest` | 从模型开发轨迹提炼优化和调试知识       |
| `ops-knowledge-vv-ingest`      | 提取 Vector 或非 Cube Operator 卡      |
| `ops-knowledge-cv-ingest`      | 提取 Cube、AIC 或混合算子卡            |

仓库还提供 MCP Server，支持 `discover`、`search` 和 `read_card` 三类只读工具，可接入 Claude Desktop、Cursor 等客户端。

## 5. cannbot-sentry

### 5.1 仓库定位

[`cannbot-sentry`](https://gitcode.com/cann/cannbot-sentry) 是 CANNBot 的观测、审计和评测基础设施，关注：

- Agent 实际执行了什么
- 发送给模型的上下文是什么
- 调用了哪些 Tool 和 Skill
- 是否遵守声明的 Workflow
- 生成结果是否满足质量要求
- 不同 Skill 或版本是否带来收益

### 5.2 四项能力

| 能力     | 回答的问题           | 主要功能                                                    |
| -------- | -------------------- | ----------------------------------------------------------- |
| Observe  | 运行中发生了什么     | Token、成本、上下文、Turn、Tool、Skill 时间线和文件现场重建 |
| Capture  | 网络上实际传输了什么 | 捕获 LLM 请求和响应，并对 API Key 脱敏                      |
| Audit    | 是否按声明执行       | 对账 Skill、Agent、Workflow 的声明和实际行为                |
| Evaluate | 结果质量如何         | 静态规则检查、动态 A/B、版本对比和 CI 门禁                  |

### 5.3 目录结构

```text
cannbot-sentry/
├── README.md / README-zh.md
├── install.sh
├── scripts/                   # 治理脚本
├── docs/                      # 跨包文档
└── packages/
    ├── insight/               # 会话观测
    ├── cpx/                   # 网关和流量捕获
    └── sift/                  # 审计与评测
```

每个 `packages/` 子目录都可以独立安装。包之间不共享 import 和构建依赖，只通过运行时数据格式和 CLI 接口协作。

### 5.4 Sentry 工作流

```mermaid
flowchart LR
    A["Agent 执行任务"] --> B["Insight 记录会话"]
    A --> C["CPX 捕获上下文"]
    B --> D["Sift 审计流程"]
    C --> D
    D --> E["A/B 评测和质量报告"]
    E --> F["CI 门禁或人工复核"]
```

主要特点：

- 零侵入，不修改 Agent 工作流
- 本地优先，数据默认不离开本机
- API Key 在写入前统一脱敏
- 支持多人隔离运行
- 支持按时间戳重建文件现场
- 支持 Skill 开关对比
- 支持不同版本的 Agent 或 Skill 对比

安装示例：

```bash
npm install -g context-insight
npm install -g context-cpx

# CANNBot 品牌包
npm install -g cannbot-insight
npm install -g cannbot-proxy
```

## 6. cannbot-rsi

### 6.1 仓库定位

[`cannbot-rsi`](https://gitcode.com/cann/cannbot-rsi) 是 CANNBot 的递归自改进框架。RSI 是 Recursive Self-Improvement 的缩写，目标是让以下资产能够经过评测后持续演进：

- 算子交付产物
- Workflow
- Skill
- Knowledge
- Agent 运行策略
- RSI 自身的搜索和评估机制

### 6.2 三层递归演进

```mermaid
flowchart TB
    M["Meta-RSI\n优化搜索、记忆筛选和评估机制"]
    H["Harness-RSI\n优化 Workflow、Knowledge、Skill"]
    A["Artifact-RSI\n优化具体算子或交付产物"]

    M --> H --> A
    A -->|"评测结果和运行记忆"| H
    H -->|"策略与评估改进"| M
```

- **Artifact-RSI** 负责具体 Kernel、DSL 算子、Tiling 或模型实现的迭代。
- **Harness-RSI** 负责 Workflow、Skill、Knowledge、Prompt 和检查器的迭代。
- **Meta-RSI** 负责搜索策略、记忆筛选和评估机制本身的迭代。

### 6.3 核心组件

```text
src/rsi/
├── interface/       # 公开协议和 ComponentRegistry
├── evolution/       # 批次调度、预算和断点恢复
├── components/
│   ├── workflow/    # Workflow IR 和执行桥接
│   ├── sandbox/     # CPU 沙箱和远端设备桥接
│   ├── strategy/    # Generator / Selector 策略引擎
│   ├── memory/      # 摘要索引、外部记忆和快照
│   └── versioning/  # Git 隔离工作区和版本晋升
├── domains/
│   ├── artifact/
│   ├── harness/
│   └── meta/
└── cli/
```

设计重点包括：

- 统一迭代协议
- 组件注册器
- 隔离沙箱
- 策略生成和选择
- 本地记忆
- Git 工作区隔离
- 版本管理和回滚
- 断点恢复
- 评测套件冻结

### 6.4 当前成熟度和平台边界

根据仓库 README 的路线图：

- Artifact-RSI 的 Ascend Kernel 工具集已经具备纯 CPU 检查能力
- Knowledge-RSI 已有单元测试和示例
- Workflow 编排与回滚建议组件已经加入
- 统一 `interface` 和 `evolution` 控制内核仍在完善
- 完整 Harness-RSI 和 Meta-RSI 仍属于后续阶段

当前平台矩阵中明确列出：

| 平台                   | 状态       |
| ---------------------- | ---------- |
| Ascend 950PR           | 完整支持   |
| Ascend 950DT           | 完整支持   |
| Atlas A3 / Ascend 910B | 已实机验证 |
| 通用 CPU               | 完整支持   |

910C 没有在当前 README 平台表中单独列出。使用 `cannbot-rsi` 时，建议先补充 910C 平台探测、内存限制、编译器和工具链回归，再将结果纳入平台矩阵。

## 7. 四个仓库的协作关系

```mermaid
sequenceDiagram
    participant User as 开发者
    participant Bot as cannbot
    participant Skill as Skills
    participant KB as Knowledge
    participant NPU as Ascend 910C
    participant Bench as cann-bench
    participant Sentry as Sentry
    participant RSI as RSI

    User->>Bot: 提出算子或模型需求
    Bot->>Skill: 加载设计、调试和性能 Skills
    Bot->>KB: 查询 A2/A3 相关知识卡
    Bot->>NPU: 生成、编译并运行代码
    NPU-->>Bot: 返回精度和性能结果
    Bot->>Bench: 执行标准化评测
    Bot->>Sentry: 记录 Agent、Tool、Skill 和文件变更
    Sentry-->>RSI: 提供运行轨迹和评测结果
    RSI-->>Skill: 产生经过验证的改进版本
```

> 目前最稳定的协作链路是 `cannbot → cannbot-skills → cannbot-knowledge → CANN/NPU`。`cann-bench`、`cannbot-sentry` 和 `cannbot-rsi` 可用于构建评测、审计和持续改进闭环。

##  参考仓库

- [CANNBot 应用仓](https://gitcode.com/cann/cannbot)
- [CANNBot RSI](https://gitcode.com/cann/cannbot-rsi)
- [CANNBot Knowledge](https://gitcode.com/cann/cannbot-knowledge)
- [CANNBot Sentry](https://gitcode.com/cann/cannbot-sentry)
- [CANNBot Skills](https://gitcode.com/cann/cannbot-skills)
- [CANNBench](https://gitcode.com/cann/cann-bench)
- [CANNBot DSL](https://gitcode.com/cann/cannbot-dsl)
- [CANNBot SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/cannbot)

