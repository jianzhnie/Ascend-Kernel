---
name: cannbot-cannbench-operator
description: 基于 CANNBot 生态（cannbot 插件工作流、Skills、Knowledge、DSL、Sentry）开发或优化昇腾算子，并完成 CANNBench 规格对齐、ZIP 打包、提交评测、结果解读及排行榜/方案对比的闭环流程。适用于用户指定 CANNBot 写算子、交付 CANNBench 作业、优化算子榜单成绩或做同范围方案对比的场景。
---

# 用 CANNBot 开发算子并在 CANNBench 评测与上榜

CANNBot 负责把需求转成可执行的 Agent 工作流，CANNBench 负责在昇腾 NPU 上给出可比较的评测证据。核心难点是两者之间的**交付适配**：CANNBot 插件产出的工程或 Kernel 不会天然满足 CANNBench 的 `cann_bench` 包导出、`build.sh` 构建和目录布局要求，必须经过适配层并对齐 `proto.yaml` 的函数签名。

背景依据与完整命令参考：

- 本仓库 [CANNBot 生态调研](../../../kernelbench/docs/cannbot_survey_guide.md)（插件入口、知识库、评分规范、Sentry 成熟度）。
- 本仓库 [CANNBench 全流程指南](../../../kernelbench/docs/cannbench_workflow_guide.md)（本地任务规格、打包、提交、轮询、榜单规则）。
- 按需读取本 Skill 的参考文件：
  - [CANNBot 工具链选型与本地验证](references/cannbot-toolkit.md)：选插件、装插件、Knowledge 检索、环境门禁和实验记录。
  - [CANNBench 交付、评分与榜单细则](references/cannbench-delivery.md)：两种 ZIP 布局、上传红线、CLI/MCP 参数、2.x 评分公式和榜单对比规则。

## 不可绕过的边界

1. **不伪造评测证据**：未在昇腾 NPU 上实测就不能声称 NPU 验证通过；没有真实返回的 `job_id`、耗时、得分或排名就不能编造。区分“本地静态检查”“本地 NPU 验证”“CANNBench Runner 结果”三种结论。
2. **外部提交先确认范围**：向 cannbench.com 上传 ZIP 会消耗额度并关联账户/聚合码。执行提交前向用户确认（或核对用户已给出的授权）`benchmark_slug`、版本、`target_hardware`、`aggregation_token`、`is_private` 和算子列表；默认先用私有提交（`is_private=true`）打通管线，用户明确要求公开上榜时再转公开。
3. **凭据只走环境变量**：`CANN_BENCH_TOKEN` 或 `BENCHSITE_API_TOKEN` 从环境读取，不写入代码、Skill、ZIP、提交记录或未脱敏日志。
4. **不改考纲、不写死公开测例**：不修改任务规格、Golden 或官方测例来让结果“通过”；不用固定 shape 查表或硬编码输出糊弄精度。CANNBench 有隐藏测例和反作弊规则。
5. **保护未授权改动**：CANNBot 插件初始化或生成代码前确认目标目录；先保留基线实现与原始对照结果，优化迭代一次尽量只改一类变量，保留可回滚 diff。

## 端到端流程（8 个阶段）

### 1. 固化环境与动态信息

记录昇腾硬件型号、CANN Toolkit、驱动、编译器、Python、PyTorch/`torch_npu` 和拟用后端版本。若目标是远程 CANNBench 平台而非纯本地 `cann-bench` 评测，提交前查询实时配置，不要硬编码文档快照值：

```bash
curl -fsSL https://cannbench.com/api/benchmarks
curl -fsSL https://cannbench.com/api/meta/runners
curl -fsSL https://cannbench.com/api/meta/mcp-version
```

确认 `benchmark_slug`（当前公开主集为 `official-tasks`）、`submission_version` / `accepted_submission_versions`、目标 `target_hardware`（当前为 `910c`、`950pr`、`950dt`）有在线 Runner。把响应 JSON 与后续 `job_id` 一起归档。若本地没有昇腾设备或 CANNBot 依赖，明确告知用户哪一段只能离线准备、哪一段必须在 NPU 环境执行。

### 2. 读取并锁定任务契约

优先读取本地 `kernelbench/official-tasks/<level>/<op>/` 下的 `desc.md`、`proto.yaml`、`golden.py`、`cases.yaml`；本地缺失或做其他评测集时，通过 BenchSite MCP 的 `get_benchmark_task(benchmark_slug, operator_name)` 拉取。

把以下内容写成显式契约再动手：

- 导出函数名、参数名与顺序、默认值、属性类型（严格对齐 `proto.yaml` 的 `schema`）。
- 输入/输出 dtype、`dtype_relation`（如输出与某输入同 dtype）、shape 规则、数学公式与分支条件（例如 `base <= 0` 的语义）。
- 全部公开测例的 dtype、shape、value_range 分布，以及精度阈值依据。

### 3. 选择 CANNBot 插件并准备算子代码

按算子类型选 CANNBot 官方插件（从 `cannbot` 应用仓安装已迁移插件，不要依赖 `cannbot-skills` 中已冻结的旧插件副本）：

| 任务特征 | CANNBot 插件 | 最终需适配成的 CANNBench 工程形态 |
|---|---|---|
| Ascend C 直调 Kernel | `ops-direct-invoke` | direct-launch / ACLNN 工程布局 + `cann_bench` Python 封装 |
| 从公式或 CPU 函数快速起步 | `ops-direct-invoke-flash` | 同上，生成后仍需人工核对边界与接口 |
| ACLNN / GEIR 注册型算子 | `ops-registry-invoke` | ACLNN 工程布局（`csrc/`、CMake、`build.sh`）+ `cann_bench` 导出 |
| Triton-Ascend | `triton-op-generator` | 精简 Python 布局（`build.sh`、`setup.py`、`cann_bench/<op>.py`） |
| TileLang | `tilelang-op-orchestrator` | 精简 Python 布局，确认目标 Runner 已具备对应运行时依赖 |
| 矩阵/注意力/CATLASS | `catlass-op-generator` | 按模板纳入可构建的 wheel 工程并导出 schema 同名函数 |
| 已有正确实现要提速 | `ops-perf-optimize` | 保持原接口不变，替换算子实现 |

首次安装插件或单独 Skill 的命令、Knowledge 检索顺序和工程适配清单见 [references/cannbot-toolkit.md](references/cannbot-toolkit.md)。安装命令会随官方迁移变化，执行前先核对官方 README 或插件目录的 `quickstart.md` / `init.sh`。

### 4. 先查知识，再完成接口适配

写 Ascend C API、Tiling、同步或编译选项前，用 `cannbot-knowledge` MCP 按 `discover` → `search` → `read_card` 检索带来源和适用边界的知识卡。若知识卡与当前 CANN 头文件或实测冲突，标记待复核并做小实验验证，不盲信卡片。

关键适配检查：在 `cann_bench/__init__.py` 用 `from .module import name`（或顶层 `def name(...)`）导出与 `proto.yaml` 完全一致的公开函数名。下划线开头的函数/模块不会被识别为可选算子。TileLang/Triton 路线确认 `build.sh` 产出的 wheel 安装后 `import cann_bench; cann_bench.<fn>` 立即可用，且不依赖提交包外的未声明源码路径。

### 5. 本地门禁（不过门禁不上传）

在提交或打包前逐项完成：

- **构建与安装**：实际执行 `bash build.sh`，在干净 Python 环境安装生成的 wheel，确认导入与符号签名正确。
- **Golden 对拍**：按 `cases.yaml` 的 shape、dtype、attrs 和 value_range 跑测例，与独立参考 `golden.py` 比对，覆盖所有支持 dtype 和分支条件。
- **非公开用例与边界**：额外跑非 2 幂尺寸、边界值、极端值域和随机种子输入，防止对公开 shape 过拟合。
- **性能测量规范**：读耗时或停止计时器前后同步 NPU（遵循本仓库 AGENTS.md）；区分 Kernel 耗时、Host 调度和首调用编译开销；多次复测看稳定性。
- **评分视角预判**：tasks 2.x 精度权重和全通过奖励很重要，且性能只对精度通过的测例计分；先保证全测例精度，再优化慢测例的 HAP。

### 6. 打包、提交与轮询到终态

按布局 A（ACLNN/direct-launch）或布局 B（TileLang/Triton-Ascend）整理工程并生成 ZIP。严格遵守 10 MiB 压缩上限、5000 条目、500 MiB 解压上限、无 `..`/绝对路径/符号链接等红线，同时核对当前 Benchmark `submission_rules` 的额外文件要求。完整打包树与预检清单见 [references/cannbench-delivery.md](references/cannbench-delivery.md)。

通过 CLI `curl`、MCP `submit_kernel` 或 Web 提交后：

1. 记录返回的 `job_id`、提交包 SHA-256、`job_tag`、聚合码和提交参数。
2. 每 10 秒左右轮询 `GET /api/jobs/<job_id>`（或 MCP `get_job_status`），直到进入终态（`succeeded` 或各类 `*_failed`、`timed_out`、`infra_error`、`canceled`/`cancelled`、`failed`）。
3. 下载并保存 `job.json`、`logs.json`、`artifacts.json`（或 MCP `get_job_logs` / `get_job_results`）。
4. 按失败阶段分流修复：`validation_failed` 改 ZIP/布局/算子选择；`compile_failed` / `prepare_failed` 改构建与依赖；`correctness_failed` 对照 Golden 查数值与边界；`performance_failed` 查性能门槛；长期 `queued` 先用 `list_runners` 查目标硬件在线 Runner。

注意 SHA-256 去重：内容完全相同的 ZIP 会直接返回已有提交而不重测。只有真实修改代码或构建配置后才重传；若确需重测，确认改动内容而非制造无意义字节差异。

### 7. 结果解读、Sentry 审计与实验记录

拿到结果后先看 `stage_summary`、错误码和精度通过率，再看分数。tasks 2.x 默认权重为 `w_c=0.05`、`w_f=0.20`、`w_b=0.05`、`w_p=0.70`（名义单算子 100 分，HAP 超额奖励可能使分数超过 100；当前示例算子上限 120），具体以 Job 报告中的 `perf_metric`、权重档和上限配置为准，不要把 HAP 分误读成几何平均加速比。公式细节见交付参考文件。

为每次评测保留独立 `run-record/`（环境、任务版本、源码 commit 与 ZIP 哈希、构建日志、精度/性能原始结果、评分配置、`decision.md`）。若环境已配置 `cannbot-sentry`（当前仓库仍在迁移建设中，`insight`/`cpx` 迁移中、`sift` 待迁入），保存会话观测/审计证据并确认落盘脱敏；Sentry 轨迹只证明 Agent 执行过程，不能替代 NPU 上的精度和性能门禁。

### 8. 排行榜比较与下一轮迭代

公开且非私有的通过提交才会进入公开榜，且方案修改存在异步刷新（界面显示“更新中”）：

- **对比口径一致**：比较方案时固定同一 `benchmark_slug`、版本线（榜单按前两位如 `2.1` 聚合）和 `target_hardware`。跨硬件或跨中间版本成绩不能直接混比。
- **理解聚合码**：排行榜按聚合码合并方案内各算子的最佳贡献（同一算子只保留最佳 Job 的贡献，落后贡献失效）。队友可用同一聚合码分工贡献不同算子；Tag 是公开显示名，换公开名需拆分活跃贡献到新聚合码。
- **选择工具**：网页排行榜和方案对比页（Compare，选 2–5 个同范围公开方案，可看综合得分、几何平均加速比、逐算子差异并导出 HTML）是首选；自动化查单个算子排名用 MCP `get_operator_rank`。**不要使用已退役的 `GET /api/leaderboard`（返回 410）**。需要参考前排实现时可用 `download_aggregation_snapshot` 导出小组最佳快照（受权限与私有提交规则约束）。
- **迭代决策**：展开方案逐算子贡献，优先优化“精度未全过导致丢 `w_b` 和性能项”或“HAP 明显偏低”的算子；新版本线升级触发 TOP 10 自动重评迁移时，不要拿旧版本迁移分与新实现直接比较。
