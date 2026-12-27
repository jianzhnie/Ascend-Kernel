# CANNBench 文档

## 文档导航

CANNBench 文档页面主要包含以下内容：

| 文档     | 入口                                                                      | 主要内容                                       |
| -------- | ------------------------------------------------------------------------- | ---------------------------------------------- |
| 提交校验 | [submission-validation](https://cannbench.com/docs/submission-validation) | ZIP 资源、路径、布局、版本、算子选择和安全扫描 |
| MCP 接入 | [mcp](https://cannbench.com/docs/mcp)                                     | 面向 AI Agent 的评测提交、状态查询和结果获取   |
| CLI 接入 | [cli](https://cannbench.com/docs/cli)                                     | 使用 Bash、`curl` 和 REST API 提交及轮询       |
| 榜单规则 | [leaderboard](https://cannbench.com/docs/leaderboard)                     | 聚合码、Tag、版本迁移、Top1 和方案管理权       |
| 提交流程手册 | [cannbench_submission_runbook](cannbench_submission_runbook.md) | wheel 命名、构建验证、提交字段、失败诊断和资源清理 |

## 本地实战指南

- [CANNBench 昇腾算子生成、提交、评测与排行榜对比全流程](cannbench_workflow_guide.md)：结合本地 `official-tasks` 规格与官网最新信息，从读规格、写算子、打包提交一直讲到评分和榜单对比。
- [CANNBench 提交流程手册](cannbench_submission_runbook.md)：针对实际 Runner 的 wheel 构建、提交参数、阶段轮询和 `compile_rc_1` 排查。
- [全等级 CANNBench 算子和 RSI 迭代计划](all_levels_rsi_plan.md)：记录 Level 1 到 Level 5 的覆盖状态、批次顺序、RSI 循环和统一门禁。
- [CANNBot 生态调研与使用指南](cannbot_survey_guide.md)：说明 Agent、Skill、Knowledge、DSL、评测与观测仓库之间的职责边界。

## 本地目录约定

`kernelbench` 是独立的 CANNBench 工作区。`official-tasks` 保留平台评测集名称，`submission_package` 是本地实现包，平台提交时包内仍必须使用 `cann_bench`。`tools/benchmarks` 放同步 benchmark，`tools/packaging` 放归档和校验脚本，`tools/rsi` 放 RSI 运行脚本。实验报告、JSON、CSV、日志和构建缓存只允许留在被忽略的本地目录。

本仓库当前的本地实验目标是按照 CANNBench 平台返回的评分配置，使聚合方案总分超过 8,000。这是项目目标，不是 CANNBench 的平台门槛。CPU smoke、离线 NPU 记录和自定义本地评分只能作为开发诊断，不能替代平台 Job 的正式分数。

CPU 全量契约对拍可运行 `python kernelbench/tools/benchmarks/validate_all_cpu.py --max-elements 5000000`。超过元素上限的 case 会明确标记为跳过，不会被算作通过。
