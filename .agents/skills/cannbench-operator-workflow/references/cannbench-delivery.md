# CANNBench 交付、提交与结果分析

只在当前任务涉及打包、提交、轮询或评分时读取本文件。提交前仍必须刷新服务端的 `submission_rules`、Benchmark 版本和 Runner 信息。本文中的数值和接口名称是已知工作流，不是永久平台配置。

## 1. 规范化提交布局

平台会移除所有文件共享的外层目录。归一化后至少应符合当前 `submission_rules` 的 `accepted_layouts` 和 `required_files`。常见布局如下。

### ACLNN / direct-launch

```text
submission/
├── build.sh
├── setup.py
├── CMakeLists.txt
├── requirements.txt
├── cann_bench/
│   └── __init__.py
├── cmake/
│   ├── func.cmake
│   └── ...
├── csrc/
│   ├── extension.cpp
│   └── ops/
│       ├── CMakeLists.txt
│       └── <operator>/...
└── scripts/
    └── build_wheel.sh
```

### TileLang / Triton-Ascend

```text
submission/
├── build.sh
├── setup.py
└── cann_bench/
    ├── __init__.py
    └── <operator>.py
```

以当前任务页面为准，不能因为某个示例曾经接受某个文件就推断所有版本都接受。推荐从 `cann-bench/examples` 的 `aclnn_launch_example`、`direct_launch_example`、`tilelang_cann_example` 或 `triton_ascend_cann_example` 对齐目录，而不是从一个已有提交复制无关产物。

## 2. 本地 ZIP 审计

在提交前执行本 Skill 自带的只读检查器：

```bash
python .agents/skills/cannbench-operator-workflow/scripts/validate_submission.py submission.zip
```

提交前同时运行技能和包的组合检查：

```bash
python .agents/skills/cannbench-operator-workflow/scripts/validate_skill.py \
  --archive submission.zip
```

在本仓库中，使用 `python kernelbench/tools/build_cannbench_submission.py --output /tmp/submission.zip` 从 `kernelbench/cannbench_submission/` 生成干净包。相关的契约测试和代表性 benchmark 位于 `kernelbench/tests/` 与 `kernelbench/tools/`，不要把它们复制到根目录的通用测试或 benchmark 目录。

检查器覆盖通用红线：压缩包大小不超过 10 MiB、条目不超过 5000、解压大小不超过 500 MiB、没有绝对路径或 `..`、没有符号链接、目录深度不超过 16、文件名不超过 255 个字符、扩展名在允许集合内、`.run` 文件只出现在合规的 `dist/` 路径，并且归一化后存在 `build.sh`、`setup.py` 与 `cann_bench/__init__.py`。它不能替代平台的版本级 `submission_rules`，也不能证明代码可编译或正确。

打包前从临时 staging 目录开始，排除 `__pycache__`、`.pyc`、构建缓存、源码仓库的 `.git`、本地日志、profiling 文件、张量和未声明的依赖。使用 `unzip -t` 检查 ZIP 完整性，保存包外的 SHA-256 和文件清单。不要把 token、Cookie、个人输入、远程日志或本地实验结果打进 ZIP。

## 3. 上传前动态检查

远程提交前查询当前控制面，不能复用旧的版本、硬件或配额快照：

```bash
curl -fsSL https://cannbench.com/api/benchmarks
curl -fsSL https://cannbench.com/api/meta/runners
curl -fsSL https://cannbench.com/api/meta/mcp-version
```

确认以下字段后再填提交表单：`benchmark_slug`、`submission_version` 或 `accepted_submission_versions`、`target_hardware`、`submission_rules`、所选 operator 名称、隐私设置、`job_tag`、`aggregation_token` 和可用额度。目标硬件必须和后续比较的硬件相同。多算子提交的额度口径若页面与 MCP 不一致，以当前 `get_credits` 或提交响应为准。

## 4. 提交接口

认证只使用环境中的 `CANN_BENCH_TOKEN`，命令历史和日志不得包含 token。CLI 的最小字段如下，具体字段以当前页面和 API 响应为准：

```bash
curl -sS -X POST https://cannbench.com/api/submissions \
  -H "Authorization: Bearer ${CANN_BENCH_TOKEN}" \
  -F "file=@submission.zip" \
  -F "source=cli" \
  -F "benchmark_slug=${BENCHMARK_SLUG}" \
  -F "target_hardware=${TARGET_HARDWARE}" \
  -F "job_tag=${JOB_TAG}" \
  -F "aggregation_token=${AGGREGATION_TOKEN}" \
  -F "is_private=${IS_PRIVATE}"
```

外部提交需要用户明确授权。授权范围应包含目标评测集、版本、硬件、operator 列表、私有或公开状态、job tag、聚合码和是否允许消耗评测额度。新管线优先使用私有提交。不要把示例中的占位聚合码或硬件直接用于真实提交。

非 2xx 响应先保存脱敏后的响应摘要并读取 `detail`、`message`、`msg` 和 `loc`。成功响应至少记录真实 `job_id`、包 SHA-256、提交字段和时间。相同 SHA-256 可能被平台去重，想要重测必须先确认内容真的改变或使用平台允许的重跑操作。

## 5. 轮询与终态

记录提交返回的 `job_id` 后，以约 10 秒间隔轮询，设置合理的总超时和人工停止条件。以下状态视为终态：

```text
succeeded
validation_failed
prepare_failed
compile_failed
correctness_failed
performance_failed
archive_failed
timed_out
infra_error
canceled
cancelled
failed
```

轮询结束后获取并保存包外的 `job.json`、`logs.json` 和 `artifacts.json`。使用 CLI 时通常对应：

```text
GET /api/jobs/<job_id>
GET /api/jobs/<job_id>/logs
GET /api/jobs/<job_id>/artifacts
```

如果任务长期 queued，先检查 `list_runners`、目标硬件和队列状态，不要重复提交。未到终态的任务不能被称为成功。发生网络超时先查询原 job，不能凭不完整响应创建第二个任务。

## 6. 失败分流

| 阶段 | 优先检查 | 修复边界 |
| --- | --- | --- |
| `validation_failed` / `archive_failed` | ZIP 根目录、路径、扩展名、导出符号、任务选择 | 修复包和 schema，不改任务规格 |
| `prepare_failed` | Runner 镜像、依赖、环境变量、构建入口 | 缩小依赖并使构建可复现 |
| `compile_failed` | CANN、编译器、CMake、Tiling、架构参数 | 对齐目标硬件工具链并保留编译日志 |
| `correctness_failed` | Golden、dtype、布局、边界、同步、未初始化内存 | 先修精度和契约，再谈性能 |
| `performance_failed` | 慢测例、热身、同步、Host 调度、内存搬运、编译缓存 | 通过逐 case 复测定位，不用平均分猜原因 |
| `timed_out` / `infra_error` | Runner、队列、资源、网络和服务状态 | 先确认平台状态，再决定是否授权重跑 |

保留失败证据。只有在说明代码、环境或提交参数变化后，才能把后续通过结果视为新结论。

## 7. 评分与比较

先看编译和精度通过率，再看性能分。读取 Job 返回的 `perf_metric`、评分方程、权重、硬件基线、有效锚点、每 case 分数、封顶值和未封顶总分。不要把 HAP、硬件锚定性能分、几何平均加速比和原始耗时混为同一指标。

常见 tasks 2.x 评分结构包含编译或运行、精度、全量通过奖励和性能四部分，精确权重与方程必须从当前 Job 元数据读取。候选性能通常只对精度通过的 case 计分，单个极快 case 不能抵消其他 case 的精度失败或超时。

比较方案时固定 `benchmark_slug`、版本线、target hardware、operator、case 集合、评分 profile 和时间范围。公开榜只纳入符合隐私和版本规则的提交。聚合码会合并同一方案的最佳 operator 贡献，落后贡献可能失效。不要使用已退役的 `GET /api/leaderboard`，查询单算子排名使用当前 MCP `get_operator_rank` 或网页接口。
