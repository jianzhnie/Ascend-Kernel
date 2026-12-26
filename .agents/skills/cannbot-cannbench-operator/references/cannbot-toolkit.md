# CANNBot 工具链选型、安装与本地验证参考

## 1. 生态各组件的分工与成熟度

| 仓库/组件 | 在算子任务中的作用 | 使用时的边界 |
|---|---|---|
| `cannbot` | 应用入口、官方插件安装与工作流编排 | 已迁移官方插件的优先安装来源；安装参数随版本更新 |
| `cannbot-skills` | 独立 Skill、领域模板与工具脚本 | 多个官方插件的仓内副本已删除或冻结；不要把冻结目录当稳定接口 |
| `cannbot-knowledge` | 带平台/版本/来源/失效边界的知识卡检索 | MCP 为只读 `discover` / `search` / `read_card`；索引缺失或过期时 fail-closed，不要猜路径 |
| `cannbot-dsl` | 复杂算子的高层 Python DSL（片上存储、数据搬运、流水表达） | 不等于 Ascend C；需核对 Host/Kernel API 与编译器兼容性，以及能否打包进 CANNBench 接受布局 |
| `cann-bench` | 任务规格、Golden、评测器、报告和统一评分 | Season 1（53 题归档）与 Season 2/tasks 2.x（60 题）结果不能混排 |
| `cannbot-sentry` | Agent 行为观测、上下文捕获、审计和评测 | 仓库新建迁移中；`insight`、`cpx` 迁入中，`sift` 待迁入；落盘数据必须脱敏 |
| `cannbot-rsi` | 递归自改进方向的关联扩展 | 不在 SIG 当前六个核心仓清单内，成熟度需实测核对，默认不依赖其自动化闭环 |

## 2. 安装插件与单个 Skill

从 `cannbot` npm 安装器安装指定插件到目标 Agent 客户端（示例以 OpenCode 为目标工具，Claude Code 等客户端参数按官方 README 替换）：

```bash
npx @cannbot-plugin/cannbot@latest install \
  ops-direct-invoke \
  --tool opencode
```

源码方式初始化（需先克隆官方仓并核对插件目录下的 `quickstart.md`、`init.sh`、`plugin-install.json`）：

```bash
git clone --recurse-submodules --shallow-submodules \
  https://gitcode.com/cann/cannbot.git
cd cannbot
bash plugins-official/ops-direct-invoke/init.sh \
  project opencode /absolute/path/to/your-project
```

只复用单个 Skill 而非完整插件时，可用 `cannbot-skills` 安装器：

```bash
npx skills add https://gitcode.com/cann/cannbot-skills.git --list
npx skills add https://gitcode.com/cann/cannbot-skills.git \
  --skill ascendc-env-check --agent opencode
```

安装前检查：目标项目路径是否为用户授权的工作目录、安装器是否会覆盖已有 `.agents` / `.opencode` 配置、插件声明的外部依赖是否可获取。建议在隔离工作树或独立实验分支中初始化。

## 3. 官方插件选型补充说明

| 插件 | 输入/输出特点 | 接入 CANNBench 时的典型改造 |
|---|---|---|
| `ops-direct-invoke-flash` | 从数学公式、CPU 函数或自然语言快速生成 Ascend C 核函数 | 适合原型起步；必须核对 `proto.yaml` 的 attrs 默认值、dtype 提升与精度阈值，不能直接拿原型当最终版 |
| `ops-direct-invoke` | Ascend C 直调开发全流程 | 把直调 host 包装进 wheel 扩展模块，再由 `cann_bench/<op>.py` 暴露 schema 函数 |
| `ops-registry-invoke` | ACLNN 或 GEIR 注册型自定义算子 | 保持官方 CMake/csrc 工程骨架，对齐 CANNBench `csrc/extension.cpp`、`csrc/ops/CMakeLists.txt` 与 `cann_bench/__init__.py` 导出 |
| `triton-op-generator` | Triton-Ascend Kernel 生成与调优 | 放入 `cann_bench/<op>.py`，确保首次调用 JIT 开销不污染计时（若评测口径不计编译则预热，具体看任务规范） |
| `tilelang-op-orchestrator` | TileLang 设计、生成、测试、调优、检视 | 检查 `requirements.txt` 或 `build.sh` 是否声明所需依赖，避免 Runner 离线环境缺包 |
| `catlass-op-generator` | 矩阵、融合矩阵与注意力算子 | 注意大工程编译时间和产物体积，别把大型中间目录打进 10 MiB ZIP |
| `ops-perf-optimize` | 对已有正确算子测量、定位瓶颈并逐用例复测 | 固定未改动的正确性基线；用逐用例耗时判断是否触发慢测例拖低 HAP 均值的瓶颈 |

## 4. Knowledge 检索闭环

1. 明确目标平台（如 `910c` / `950dt`）与 CANN Toolkit 版本，把它们写进检索 query。
2. 调用 `discover` 确认知识服务端点、认证和索引可用性。
3. 用具体 API 名、编译错误关键字或性能现象调用 `search` 获取有效卡片 `path`。
4. 用 `read_card` 读取正文，记录卡片路径、版本、适用条件和来源链接。
5. 将采纳的关键结论写入 `run-record/decision.md` 或设计记录；遇到卡片与实测冲突时优先相信可复现的小实验并标记待复核。

## 5. 本地验证与运行记录目录

本地有 NPU 时，按本仓库规则在读取结果或停止计时前同步设备（如 `torch.npu.synchronize()`）。精度比较采用独立参考（`golden.py` 或 PyTorch 高精度实现），覆盖：

- `cases.yaml` 全部公开 dtype、shape、attrs；
- 小尺寸（不足一个分块）、非整除尺寸、大尺寸与内存边界；
- `value_range` 极值与零值、负值、接近溢出的分支输入；
- 多次重复运行的一致性。

建议每次进入正式提交前生成如下不可变目录：

```text
run-record/
├── environment.json       # 硬件型号、驱动、CANN Toolkit、Python、PyTorch、后端版本
├── task.json              # benchmark_slug、完整版本、operator、proto schema、公开 case 清单
├── source.json            # Git commit、分支、改动 diff 说明、提交 ZIP 的 SHA-256
├── build.log              # build.sh 与 wheel 安装日志
├── correctness.json       # 逐用例精度结果、最大误差与失败输入描述
├── performance.json       # 同步后的原始耗时、Profiling 摘要
├── benchmark-meta.json    # 提交前抓取的 /api/benchmarks、runners、mcp-version 快照
├── job.json               # CANNBench 任务详情与 stage_summary
├── logs.json              # Runner 日志与阶段事件
├── artifacts.json         # Runner 产物索引
└── decision.md            # 保留 / 回滚 / 待复核结论，以及下一轮假设
```
