# CANNBot 工具链与本地验证

只在当前任务需要时读取本文件。它说明工具如何分工、何时选择插件、如何记录知识来源，以及如何把生成结果收敛成可交付的算子。它不替代项目 `AGENTS.md`、CANNBot 官方说明或 CANNBench 当前任务契约。

## 1. 工具职责与选择边界

| 组件 | 适合解决的问题 | 不应承担的职责 |
| --- | --- | --- |
| `cannbot` | 安装官方插件、编排 Agent 工作流 | 不自动决定目标算子的公开契约 |
| `cannbot-knowledge` | 按平台、版本和来源检索 Ascend API、编译或调度知识 | 不替代当前头文件、任务规格和实测 |
| `cannbot-dsl` | 表达片上存储、搬运和流水的高层 DSL | 不等同于 Ascend C，也不保证 CANNBench 兼容 |
| `cann-bench` | 任务规格、Golden、评测器、报告和评分 | 不应被修改来迁就候选实现 |
| `cannbot-sentry` | 记录 Agent 行为和审计轨迹 | 不替代算子精度或性能证据 |
| `cannbot-rsi` | 递归自改进实验的扩展方向 | 默认不作为核心交付依赖 |

优先使用官方迁移后的 CANNBot 插件。`cannbot-skills` 中冻结、删除或未维护的副本只能作为历史参考，不能当作稳定安装接口。

## 2. 插件路线

| 算子特征 | 起始插件 | 适配重点 |
| --- | --- | --- |
| Ascend C 直调 | `ops-direct-invoke` | Host、Kernel、同步、工作区和 `cann_bench` 导出 |
| 从公式快速原型 | `ops-direct-invoke-flash` | 重新检查边界、dtype 提升、attrs 默认值和精度 |
| ACLNN / GEIR 注册 | `ops-registry-invoke` | 注册 CMake、扩展入口、构建产物和公开函数 |
| Triton-Ascend | `triton-op-generator` | 首次 JIT、缓存、Runner 依赖和 Python 包边界 |
| TileLang | `tilelang-op-orchestrator` | CANN、TileLang 版本，构建方式和运行时可用性 |
| CATLASS 矩阵或注意力 | `catlass-op-generator` | 编译时间、产物大小、设备布局和 Host Binding |
| 已有实现优化 | `ops-perf-optimize` | 先固定正确性基线，再逐变量测量并保留回滚点 |

插件安装或初始化会修改工作区、用户配置或缓存时，先确认目标目录和用户授权。尽量使用临时工作树或独立实验目录，不要让初始化器覆盖现有 `.agents`、`.opencode` 或算子源文件。

## 3. Knowledge 检索闭环

在写新的 Ascend API、Tiling、同步或编译选项前，按以下顺序使用 `cannbot-knowledge`：

1. `discover`，确认服务端点、认证状态和索引可用。
2. `search`，查询目标芯片、CANN 版本、API 名或编译错误关键词。
3. `read_card`，读取命中卡片的正文、版本、适用条件和来源。
4. 在 `decision.md` 中记录被采纳的卡片路径和为什么适用。
5. 用当前头文件、任务契约和最小实验证实关键结论。卡片与实测冲突时保留冲突记录，不能静默覆盖。

索引缺失、卡片过期或来源无法确认时 fail-closed。不要根据相似 API 名猜参数、布局或同步语义。

## 4. 生成代码后的适配检查

生成器输出只是实现草稿。适配到 CANNBench 前，逐项检查：

- `cann_bench/__init__.py` 顶层导出与任务函数同名的公开符号。
- 函数参数名、顺序、默认值、返回结构和 dtype 关系与 `proto.yaml` 完全一致。
- 代码不从提交包外的绝对路径、当前工作目录或开发机缓存加载源码。
- Triton、TileLang、torch_npu 和编译器依赖在目标 Runner 中可用且版本范围明确。
- Host 与 Kernel 使用同一布局、偏移、对齐、工作区大小和同步语义。
- 首次编译、缓存命中、分配、提交和设备执行的成本按评测口径分别记录。

## 5. 本地验证与实验记录

本地有 NPU 时，按项目和共享资源规则申请资源，并在读取结果或停止计时前同步设备。精度检查使用 `golden.py` 或独立 PyTorch 参考，至少覆盖：

- `cases.yaml` 中的全部公开 dtype、shape、attrs 和 value range；
- 小于一个 tile、非整除维度、长维度和内存边界；
- 零值、负值、极值、接近溢出和每个分支条件；
- 多次重复运行的一致性，以及需要时的输入梯度和权重梯度。

建议把证据放在包外的 `run-record/`：

```text
run-record/
├── environment.json
├── task.json
├── source.json
├── build.log
├── correctness.json
├── performance.json
├── benchmark-meta.json
├── job.json
├── logs.json
├── artifacts.json
└── decision.md
```

`source.json` 应包含源码 commit、工作树状态、提交 ZIP 的 SHA-256 和改动摘要。`decision.md` 应说明保留、回滚、待复核和下一轮实验假设。保存前脱敏 token、Cookie、路径中的个人信息、输入数据和服务端敏感字段。遵守仓库的结果文件策略，实验 JSON、CSV、日志和张量通常留在本地，不进入源代码包或 Git。

## 6. 推荐的最小闭环

先用一个公开 case 验证导出和安装，再跑完整公开集合。完整集合通过后再做非公开边界和性能实验。优化时固定输入种子、环境、计时口径和对照版本，每轮只改变一个主要变量。对同一 case 同时保留精度、P50、P95、显存、编译时间、Host 调度时间和包大小，避免用一个综合分掩盖回归。
