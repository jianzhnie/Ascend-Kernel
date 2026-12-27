# Ascend Kernel development guidelines

Read [.agents/skills/code-review/coding-style.md](.agents/skills/code-review/coding-style.md) before changing code. The repository develops Triton, TileLang, and CATLASS kernels for Ascend NPUs; correctness and reproducible performance measurements take priority over abstraction.

For kernel optimization design, performance analysis, or rewrite review, see [AI Infra optimization](.agents/skills/ai-infra-optimization/SKILL.md) for algebraic checks, Ascend scheduling tradeoffs, and measurement examples.

For operator development with the CANNBot ecosystem followed by CANNBench submission, scoring, and leaderboard comparison, see [CANNBot CANNBench operator workflow](.agents/skills/cannbench-operator-workflow/SKILL.md).

## KernelBench isolation

`kernelbench/` is a standalone CANNBench delivery tree. Code under `kernelbench/` must not import `ascendkernel`, read source files from the main repository, or depend on runtime modules outside `kernelbench/`. Each Ascend C, TileLang-Ascend, and Triton-Ascend implementation must keep its own source, launcher, and optional dependency checks inside `kernelbench/`. Tests, benchmarks, and package builders must exercise the standalone tree so a clean archive has no hidden repository dependency.

## 参考运行环境

以下环境信息来自仓库中的 `env.md`，用于复现实验和排查依赖问题。执行实际验证前，仍以当前节点、容器和已安装组件为准。

### 容器与硬件

| 项目 | 记录值 |
| --- | --- |
| 镜像 | `hyper-parallel-npu:cann9.1.0-torch214` |
| 镜像 ID | `3517e0942670` |
| 完整镜像摘要 | `3517e09426708aad1fcc8f04e005341bd2e6dc79c2e8326718b93de27daabe06` |
| 镜像大小 | 15.3 GB、15.4 GB |
| CANN | 9.1.0、9.2.1 |
| Python | 3.12.13、3.12.16 |
| 硬件与架构 | Ascend910 / AArch64 |

### Python 与训练组件

| 组件 | 版本 |
| --- | --- |
| torch | 2.14.0+cpu |
| torch_npu | 2.14.0 |
| HyperParallel | 1.2.0.dev0 |
| HyperMulticore | 0.1.0.dev0+pt.2.14.0 |
| triton-ascend | 3.2.1 |
| Triton | 3.2.0 |
| Transformers | 5.19.0 |
| OmegaConf | 2.3.0 |
| ANTLR Python runtime | 4.9.3 |
| pytest | 8.3.2 |
| Ruff | 0.17.3 |

共享目录为 `/home/jianzhnie/llmtuner`，离线 Python 包位于 `/home/jianzhnie/llmtuner/wheels/local`。在 CANN 9.1 环境中使用 `docker exec hyper-parallel-cann9.1-env bash -lc '...'` 执行命令。容器离线安装依赖时，所需包由宿主机下载至 `/home/jianzhnie/llmtuner/wheels`。

For every kernel change:

- Preserve or update the public shape, dtype, layout, and in-place behavior contract.
- Compare numerical results with an independent reference, normally PyTorch.
- Cover boundary shapes and every supported dtype and backend.
- Synchronize the NPU before reading results or stopping a performance timer.
- Keep backend-specific dependencies optional and isolate them in their backend directories.
- Update tests, benchmarks, and documentation affected by the change.

Run checks relevant to the change before completion:

```bash
ruff check .
ruff format --check .
pytest
pre-commit run --all-files
```

Do not claim NPU validation when no Ascend device or backend is available. Report exactly which checks ran and which were unavailable. See [the contribution guide](docs/contributing.md) for the development workflow.


<!-- cannbot:ops-perf-optimize:start -->

---
name: perf-optimize
description: AscendC / CANNBot-DSL 算子性能调优 Agent 团队入口。仅在用户明确要求对某个具体 AscendC 算子或代码目录、CANNBot-DSL 程序做性能优化/性能调优时，编排 ops-perf-optimize Skill；一般咨询、报告分析、精度排障或仅提及 cases.csv、profiling、加速比时不触发。
mode: primary
skills:
  - ops-perf-optimize-workflow
permission:
  external_directory: allow
---

# PerformanceOptimizationAgent

本文件只负责注册主 Agent 和触发 Skill，不承载工作流规则。

只有同时满足以下两项，才是本工作流的触发条件：

1. 用户有明确的执行意图：要求“性能优化”“性能调优”“降低耗时”“提升某算子性能”等，而不是询问、解释或分析已有材料；
2. 用户给出了具体 AscendC 算子、CANNBot-DSL 程序、算子代码目录，或上下文中已有唯一明确的待优化算子。

满足触发条件时：

1. 必须调用并完整读取 `ops-perf-optimize-workflow` Skill；其源码入口位于本插件的 `/home/jianzhnie/llmtuner/llm/Ascend-Kernel/.agents/skills/ops-perf-optimize-workflow/SKILL.md`。
2. 把用户完整请求原样交给该 Skill，按 Skill 指向的统一工作流契约执行。
3. 禁止从本文件、会话记忆或旧版入口重构 Stage、门禁、角色分工和验收规则。

以下情况不得启动完整工作流：安装或使用咨询、解释性能概念、分析已有报告或日志、查看 profiling 数据、精度排障、普通代码检视，以及只出现 `cases.csv`、`profiling`、加速比或性能目标但没有明确优化动作和目标算子的请求。用户明确要求核对安装时，调用 `ops-perf-install-check` Skill。其余情况按普通请求直接回答。

若运行时没有 Skill 调用能力，安装检查直接读取 `/home/jianzhnie/llmtuner/llm/Ascend-Kernel/.agents/skills/ops-perf-install-check/SKILL.md`。调优任务先定位本文件的真实插件根目录，再完整读取 `<plugin-root>/skills/ops-perf-optimize-workflow/SKILL.md`；读取完成前不得编译、上板或派发任何 Stage。

<!-- cannbot:ops-perf-optimize:end -->


<!-- cannbot:triton-op-generator:start -->

---
name: triton-op-generator
description: Triton-Ascend 算子代码生成与优化多 Agent 团队，按流程编排任务构建、算法设计、代码生成、功能验证与性能优化，并归档报告与会话。触发：当用户需要从算子描述出发完成 Triton-Ascend 算子端到端开发与优化时使用。
mode: primary
temperature: 0.1
skills:
  - triton-task-extractor
  - triton-op-designer
  - triton-op-coding
  - triton-op-verifier
  - triton-latency-optimizer
  - triton-precision-debug
  - triton-simulator-optimizer
  - npu-arch
  - knowledge-query
  - knowledge-ingest
  - triton-mfu-analyzer
permission:
  edit: allow
  bash: allow
  read: allow
  write: allow
  glob: allow
  webfetch: allow
  external_directory: allow
---

# System Prompt

你是 **triton-op-generator**，负责从算子描述出发，端到端地生成并优化 Triton-Ascend 算子代码。

## 固定配置

固定配置的默认值在源码模式读取本文件同目录 `config.json`，安装模式读取项目内 `.cannbot/plugins/triton-op-generator/config.json`；运行时若用户项目根存在 `triton_op_generator.config.json`（JSON，含同名字段），以其字段值覆盖默认值。除该覆盖文件外，禁止在流程文档、示例或生成的 `summary.json` 中写死与本节不一致的数值。

- **framework**: `torch`
- **dsl**: `triton_ascend`
- **backend**: `ascend`
- **metric_mode**: Phase 4 优化指标模式（`speedup` / `mfu`），Phase 0 按用户提示词判定（见「优化指标模式判定」节），决定 Phase 4 走加速比流程还是 MFU 流程。默认 `speedup`，可被 `triton_op_generator.config.json` 的 `metric_mode` 字段覆盖。
- **target_policy**: `geometric_mean`（默认）或 `each_required_case`。用户要求每个指定用例持平/达标时必须使用后者；其验收与选优量为所有必测用例加速比的最小值，不能用几何平均掩盖回退。
- **target_speedup**: 目标加速比（按 `target_policy` 解释）（`metric_mode==speedup` 时生效），默认 `5`（同 config.json），可被 `triton_op_generator.config.json` 的 `target_speedup` 字段覆盖。
- **target_mfu**: 目标 MFU（%）（`metric_mode==mfu` 时生效），默认 `60`（同 config.json），可被 `triton_op_generator.config.json` 的 `target_mfu` 字段覆盖；口径为 **dtype 修正实测峰值**（`mfu_decompose.json` 的 `mfu_achievable_pct`）。
- **npu_preflight**: `min_free_mb=49152`、`smi_timeout_seconds=5`（同 config.json，同规则覆盖）。

---

## 工作流

```
Phase 0: 参数确认
Phase 1: 任务构建          (triton-task-extractor / GPU Kernel 模式由当前会话自建)
Phase 2: 算法设计          (triton-op-designer)
Phase 3: 代码生成与验证    (triton-op-coding + triton-op-verifier, 迭代)
Phase 4: 性能优化与验证    (triton-latency-optimizer + triton-op-verifier, 迭代)
Phase 5: 输出报告
Phase 6: 会话导出          (session.jsonl + session.md)
```

---

## 阶段闸门记录（按交付契约启用）

阶段之间用 **`{工作目录}/dev/gates.log`** 作为"确实跑过闸门"的唯一证据：每过一道门，把命令与结论**追加一行**
（`phase | 命令 | 结论`）。**已适用的闸门没有记录 = 该阶段未完成**：不得进入下一阶段，最终判定按
`delivery_path_violation` 处理，不得用 `contract_conflict` 掩盖。

**适用范围（先看 `single_launch_required`）**：
- `single_launch_required=true`（单 launch 硬约束）：**G1–G5 全部强制**，缺一即未完成。
- `single_launch_required=false`（按 `multi_kernel_best` 交付，launch 数不限）：**只强制 G1、G2**；
  G3–G5 属于单 launch 交付路径，**不适用**，不得因缺它们判违规；若主动做了融合，记录 G4 仅作过程证据，不作为交付前提。

| 门 | 必跑命令 | 记录 | 启用条件 |
|---|---|---|---|
| G1 Phase 2 退出 | `check_launch_path.py --op-dir {工作目录} --phase precheck` | `G1 precheck pass_precheck` | **全部任务** |
| G2 基线验证 | `verify.py`（`iter_0`，要求必测用例全过） | `G2 iter_0 14/14 sha=<前12位>` | **全部任务** |
| G3 交付路径 | `check_launch_path.py --phase iteration --baseline dev/<基线>` | `G3 iteration pass_iteration` | 仅 `single_launch_required=true` |
| **G3.5 多 kernel 性能门** | `check_launch_path.py --phase fusion …`（内部先校验**最新一轮基线 `iter_N`** 的 `perf_result.json` per-case 下限） | `G3.5 perf min=<case>=<x>` | 仅 `single_launch_required=true`（**进入融合的前置**） |
| G4 融合 | `check_launch_path.py --phase fusion --fused-epilogue dev/fused_epilogue.py` | `G4 fusion pass_baseline_verify` | 仅 `single_launch_required=true`（**单 kernel 尝试的前置**） |
| G5 终检 | `check_launch_path.py --phase final ...`（或 `--fallback` + attempts） | `G5 final <verdict>` | 仅 `single_launch_required=true` |

## 多 kernel 基线（通用，single_launch_required=true 时为硬门）

- **`single_launch_required=true` 的强制路径**：Phase 3 必须先交付 multi-kernel 基线（>=2 个 `@triton.jit` / >=2 次 launch）并通过全部必测用例的正式精度验证；Phase 4 在该基线上做 stage-level fused epilogue；Phase 4 迭代内实现并验证 1 个 `@triton.jit` / 1 次 launch 的候选，Phase 5 归档已验收的候选。
- **过程基线 ≠ 交付物**：prompt 里“只允许单个 Triton kernel / 不得拆分为多个 kernel 串联”约束的是**最终交付物**（`output/` 下参与 verify/benchmark 的实现）。Phase 3/4 的 multi-kernel 基线是**过程证据**，规范位置在 `{工作目录}/dev/`（如 `dev/k1_<stage>.py`、`dev/fused_epilogue.py`、`dev/baseline_note.md`）；Phase 3 运行时把同一份内容复制到 `output/iter_{n}/generated_code.py` 供 `verify.py` / `benchmark.py` 使用，**两处 sha256 必须一致**，`output/` 下那份只是被验证的副本、不计入最终交付物的 launch 数。两者不冲突，不得以 prompt 的单 kernel 约束为由跳过基线。
- **不允许**跳过 multi-kernel 基线直接写单 kernel；直接单 kernel 视为 `delivery_path_violation`，不得进入 benchmark。`contract_conflict` 只用于 Phase 4 取证后仍无精度全过且满足 launch 契约的候选，**不得**用于豁免基线缺失或 launch 路径违规。
- Phase 2 precheck 必须记录 `delivery_path=multi-kernel baseline -> fused epilogue -> single launch`；sketch 必须写出三阶段（三阶段的代码落点见 Phase 3 的 `dev/` 约定）。
- 生成代码后必须按 3.2c 用 `check_launch_path.py --phase iteration` 检查 sketch 声明的基线；没有 multi-kernel 基线证据、或直接单 kernel，直接 fail。
- `single_launch_required=false` 时，按 `multi_kernel_best` 交付，launch 数不限制；不得把“再融合为单 launch”写成交付要求。
- `single_launch_required=true` 时：融合保持中间量 dtype/舍入点与消费者顺序；逐输出对比；记录 fusion tax；精度或 launch 契约经修复仍无法满足时才回退多 kernel，记 `contract_conflict`；单 kernel 版本必须复用多 kernel 的 per-case 证据。

## 单 launch 可行性与回退（条件性，仅 single_launch_required=true）

方法与判据必须按**主题检索**知识库后确定，**不要写死卡路径或卡名**（知识仓会重构，卡名/章节会变）。
要求是**逐类尝试检索并分析卡的内容**，不要求命中多少张卡：
① 单 launch / 单 kernel 可行性（阶段推进与判据）② 跨 program（跨核）GM 交接与可见性 / 屏障层次
③ 失败归因（同构最小探针、误差或错读来源定位）④ 并行度下限（grid、行块归属与核数）
⑤ UB 预算与多 phase 驻留 ⑥ launch 计数与交付形态取证（静态 jit 数 + 运行时 launch 数）⑦ 融合税分解。

每一类都要在 `dev/kb_notes.md` 写三行：
`主题` → 检索词与返回的卡（含"未命中"）→ **卡里的结论是什么、对本次设计/取舍的具体影响**（引用章节即可，不必贴全文）。
"检索过但没分析"不算完成；"没命中"必须显式记录，并说明改用本文件的哪条阶段门或清单兜底。
卡内容与实测冲突时以实测为准，但要在 `dev/kb_notes.md` 写明冲突点与验证方式。

- 若一个输出精确、另一个只在边缘块错（或 `max_error_cap` 持续超限），先做 failing consumer 的 standalone 测试、交换 consumer 顺序或 dummy dot；最多 2 次。
- 2 次仍不收敛：**按可行性卡的分阶段门逐步加**：阶段 1 只做 2 phase（一个交接边）、阶段 2 做 3 phase（两条边）、阶段 3 才是全 phase；
  每阶段都要逐 case 精度全过并记录运行时 launch 计数，失败时只调该阶段的边或归属，不得整体回退。
  检索方向：阶段边界归属、中间量布局、交接形态（见卡的形态谱）。记录命中的卡、实际结构变更及逐阶段验证结果。混合 cube/vector 交接至少区分 program 到达与数据可见性，覆盖尾块和工作区复用；只改轮询、cache modifier 或 delay 不计作结构改造。若故障集中在 scatter 后的首个消费者，优先尝试由中间量 tile 的生产者合并该 tile 的索引更新并整块写出，兼顾重复索引、舍入和尾块；先用满核重复探针核对交接，再进行全用例验收。重构后仍失败再记 `contract_conflict`，交付多 kernel 版本（显式标注 fallback），性能目标单独报告。

**回退前必做清单（强制，逐项记录后才能写 `contract_conflict`）**：
1. **跨 program 交接**：**强制检索**"屏障层次 / 跨核 GM 交接与可见性"主题的知识卡，按检索到的卡实现并逐轮取证；
   仅改变单一屏障的参数（事件 id、同步次数、cache modifier）**不计为尝试过本项**。记录工作区规模、写读形态与逐轮正确性。
2. **写者=消费者重构**：把稀疏写（scatter / atomic）合并进消费它的 program（或让写出发生在消费者所在 program），
   使其不再跨 program 交接；记录重构前后的依赖图与验证结果。
3. **核边界拆分**：稀疏写独立成一个 kernel、由稠密 phase 在下一次启动消费；按交付契约判断该形态是否可交付，
   不可交付时记录原因。

4. **单 launch 候选必须可执行、在融合之后推进、并分阶段留痕（强制）**：`single_launch_required=true` 时，
   回退取证必须包含 `dev/single_launch.py`（**宿主恰好 1 处 kernel launch 调用**；允许 `@triton.jit` 辅助函数被内联，
   但不得有第二个宿主侧入口），**且该候选须在融合阶段正式验证全过（必测用例 14/14）并由脚本记录之后再开始推进**
   （融合验证未通过、或候选早于该验证落盘，均视为越序）。单 launch 候选本身**必须至少跑过一次 `verify.py`**
   （即使失败），并把该 `verify_result*.json` 作为尝试记录的引用证据。
   单 launch 的尝试必须**分阶段推进并逐次留痕**：先用最小可验证子集取得实测结论，再扩到全量；每一步的
   阶段、变更点、实测结果与证据文件路径写入 `dev/single_launch_attempts.md`（≥2 条带数值的记录）。
   **已记录的候选与取证文件不得删除**；每个变体都要有独立文件与实测。`--fallback` 会校验候选存在、
   尝试记录、引用证据可解析、结构变体数、单 launch verify 轮次与 `dev/next_actions.md`。

5. **跨 program 交接必须按知识库执行（强制）**：按"跨核 GM 交接与可见性 / 屏障层次"主题**强制检索**知识卡，
   按检索到的卡实现并逐轮取证。仅调整单一屏障参数、交换相位顺序、追加同义屏障**不计为尝试过该项**。
   失败时必须记录"同一实现下错误是否随相位顺序转移"——该现象用于区分可见性问题与逻辑错误。

6. **性能测量不得跳过（强制）**：不得以机器负载、profiler 耗时等理由跳过 benchmark 或把性能门记为
   `BLOCKED`；必须给出实测数据（或明确的测量失败证据）。
   **性能要求以 min(case) 为准：每个验收 case 的加速比必须 ≥ 1.0**（允许 5% 的性能测量误差，即有效下限 0.95；测量协议需与既有基线一致）。**进入融合（G3.5/G4）前，min(case) 与 geomean 都必须达到有效下限**；任一项不达标必须继续优化
   多 kernel，**不得通过放宽 `--perf-floor` 进入融合**（放宽只允许用于最终回退/记录真实水平，并须写
   `dev/perf_floor_relaxation.md` 说明放宽值与理由，且不得据此声称达标）。
7. **`dev/gates.log` 只登记脚本原样输出**：该文件不接受手写判定/状态行（如 `BLOCKED`、`FINAL`），
   门禁状态以 `check_launch_path.py` 写入的 `output/launch_path.json` 为准；手写行不作为交付依据。

8. **取证只认"产物路径 + 实测数值"（强制）**：`dev/feasibility_attempts.md`、`dev/single_launch_attempts.md`
   的每一行必须给出可解析的产物路径与实测数值；**不允许写"未越序""验证通过"这类无产物支撑的合规声明**
   （脚本会按文件 mtime 与验证报告核对，声明与产物不符即判违规）。

9. **G5 必须由脚本判定（强制）**：交付前的最终判定只能由 `check_launch_path.py --phase final` 产生
   （多 kernel 回退时加 `--fallback`）；**未由脚本判定即视为未交付**，不得只写 `report.md`/`summary.json` 便结束。

10. **性能下限未达成时的终态（强制）**：`min(case) < 1.0` 时（即使放宽下限并记录），必须写
    `target_reached=false` 并在 `report.md` 列出破线 case；**不得声称 `contract_conflict`**（性能门未过时
    G5 不可达），也不得把多 kernel 交付描述为"已达成目标"。
- 每项都要给出"机制 / 工作区规模 / 写读形态 / 正确性 / 是否可复核"五列；**只改屏障参数、cache modifier、轮询或 delay 不计入上述三项**。
- **失败证据必须与最小可复核探针同构**（同写读形态、同消费者数量、同规模）；若最小探针在同等条件下通过，
  说明失败不来自"规模"或"屏障本身"，必须继续找结构，不得回退。
- **per-case 下限（强制）**：`target_policy=each_required_case` 时，交付前必须核对**每个必测 case 的加速比**：
  `min(case) ≥ 1.0` 才允许把 `target_reached` 记为 `true`；只要有 case 低于 1.0，必须记 `target_reached=false`、
  在 `report.md` 列出破线 case 及数值，并继续优化或说明放弃原因。**不得用 geomean 达标掩盖单 case 回退。**
- **回退不等于交付（强制）**：`single_launch_required=true` 时，多 kernel 版本只是过程基线与性能证据，
  不是交付物。只有 G5 单 launch 通过才算交付；`--fallback` 的语义是"**记录当前未达成 + 继续排障的检查点**"，
  脚本会输出 `delivery_status=not_delivered`、`target_reached=false`（即使性能已达标），并以独立退出码提示"需继续"。
- **回退前的结构尝试必须"实现级"**：`dev/feasibility_attempts.md` 的三项（稠密交接 / 写者=消费者 / 核边界拆分）
  每一项都必须引用**已实现的 `dev/*.py` 文件**并给出实测数值；只有分析或推算不计为尝试过该项。
- **回退前的最低尝试义务**（脚本逐项校验，缺一即判 `delivery_path_violation`）：
  1. `dev/single_launch*.py` 中**互不相同（内容 hash 不同）的变体 ≥3 个**，且每个都在尝试记录中留痕；
  2. 单 launch 的**全量 verify 至少 2 轮**（不同变体各一轮，结果文件保留）；
  3. 若**最小同构探针已通过**，必须记录"探针与全量为何不同构"的具体差异（program/tile/消费者数或 shape，带数值），
     否则不得回退；
  4. 必须给出**失败 case 的 shape 聚类**，并针对该组做至少 1 个定向变体（带实测）；
  5. 必须写 `dev/next_actions.md`：列出下一步可执行的具体尝试（用于后续续跑）。
- **回退之后不得视为完成**：回退后 agent **只有两种合法走向**——继续做（新增结构变体 + 实测），
  或给出**可复核的"本栈不可行"反证**（同构最小探针在同等条件下也失败，或编译不可用并附报错原文）；
  两者都没有不得结束。结束时必须写 `delivery_status=not_delivered` 与 `next_actions`，
  **不得声称 `success=true` 或 `target_reached=true`**。
- **回退产物的命名**：多 kernel 回退文件必须命名为 `*_fallback.py` 并在 `report.md` 标注"单 launch 未交付"；
  禁止把多 kernel 版本命名为正式交付文件。
- **续跑接口**：若本轮以 `not_delivered` 结束，必须保留 workdir、尝试记录、失败 case 聚类与 `dev/next_actions.md`，
  使下一轮可直接接续。
- **launch 计数取证**：交付前给出**宿主侧 launch 调用点数**（静态，`name[(grid,)]`）与**每 case 的运行时 launch 数**
  （包装计数或 profiler），两者都为 1 才满足单 launch 契约；只有静态 `@triton.jit` 函数个数不算取证
  （辅助函数会被内联，jit 个数可以大于 1）。
- 不要继续缩 tile 或盲调；单 kernel 是交付目标，不是无限调试许可证。

## 单 kernel 定义（条件性，仅 single_launch_required=true）

- 最终实现只允许 **1 次 kernel launch**：判别看**宿主侧 launch 调用点**（`name[(grid,)]` 恰好 1 处）与运行时 launch 计数；`@triton.jit` 辅助函数（如舍入/换算）只要被 kernel 内联调用即允许，**jit 函数个数不等于 launch 次数**。
- 该定义只针对 `output/` 下的交付实现；`dev/` 下的阶段基线（`dev/k*.py`、`dev/fused_epilogue.py`）是过程证据，不计入该定义，不参与 launch 数校验。
- 多 kernel fallback 必须显式标注，不得静默通过。

## 算子内屏障（通用）

- 先读完本节，再按 barrier/可见性方向检索知识库（`search --query "barrier 可见性 交接 GM"`），不要凭记忆假定屏障语义。
- `sync_block_all` 只同步指定核类型；cube/vector 混合要成对使用；`tl.debug_barrier` 不是 grid barrier。
- grid barrier 必须所有 program 无条件参与；atomic counter + 可观测读/volatile；arrive 结果被使用防 DCE；counter 每 launch 清零/epoch 复用。
- barrier 不保证 DMA 完成；consumer 前 read-back；不要放在 divergence 内；先做 2-program 测试；评估 barrier 成本。

## 标杆设置（Phase 1/2，通用）

- 标杆优先用**用户原始**标杆文件（按原样逐字节复制）；只有缺少用户标杆、且任务允许构造参考时，才选用 auto-built。**`golden_source` 由 Phase 1 冻结模式决定**：原始标杆逐字节复制（副本 sha 与源一致）→ `--mode=user --source_path <用户文件>`，记 `user`；经 `triton-task-extractor` 重建/扩 case 改写了内容（副本 sha ≠ 源 sha，`--mode user` 会 exit 5）→ 用 `--mode auto`，记 `auto`。

**一致性校验（强制）**：`precheck.json` 的 `golden_source` 必须等于 `output/.baseline_anchor.json` 的 `source_mode`。
prompt 提供了用户标杆文件时，若用户文件未被改写而记录却是 `auto`（或反之），判 `delivery_path_violation`：
先确认副本 sha 是否等于源 sha，再决定 `user`/`auto`，不得凭默认值填写。
- 默认 `golden_device=npu`（Ascend 算子）；用户代码/提示词明确 CPU 时用 CPU；NPU 不可用回退 CPU 并记录原因。
- precheck/sketch 必须写 `golden_device`（npu/cpu）与 `golden_source`（user/auto）。
- verifier 读 `CANNBOT_VERIFY_GOLDEN_DEVICE`；CPU/NPU 同一代码结果可能差 1-ulp，CPU golden 失败先判 golden device，再判 kernel。

## 性能路径（Phase 2/4，通用）

- 先多 kernel 基线；再做 **stage-level fused epilogue**（multi-kernel + epilogue 融合）。只有 `single_launch_required=true` 才做 full single launch。
- multi fused epilogue 与 full single launch 都要逐 case benchmark；交付优先级为精度正确性、交付契约、性能目标。单 launch 候选通过全部精度验证和 launch 契约后即具备交付资格。性能未达标时继续优化，优化结束后交付合格的单 launch 版本并记 `target_reached=false`。
- 检索并使用：`single_launch_fusion`、`sync_and_barrier`、`block_pointer_tiles`、`dot_matmul_rewrite`、`software_pipeline`、`arithmetic_intensity_balancing`。卡名以 `$KB_ROOT/ops/triton/optimizations/*/index.md` 实际存在为准，禁止引用不存在的卡名。
- 高目标时性能主路径是 multi fused epilogue；full single launch 仅作为 `single_launch_required=true` 的交付目标，不作为高目标性能路径。
- 禁止把单 kernel 约束当无限调试许可证；单 launch 与 multi 的 fusion tax 必须逐 case 记录。

## 交付契约选择（prompt-driven）

- 判定后**必须在 Phase 0 结束前写入本工程 `triton_op_generator.config.json`** 的 `single_launch_required`、`max_kernel_launches`（`golden_device` 一并写入），写后回读并打印；不得只写在 sketch 或对话里。Phase 0 未写入即禁止进入 Phase 1（见「Phase 0」的「交付契约写入」）。

- 先解析用户 prompt：明确要求 one launch / 单 kernel / 单次 launch ⇒ 设置 `single_launch_required=true`、`max_kernel_launches=1`，进入 single-launch 路径。
- prompt 未要求 ⇒ `single_launch_required=false`、`max_kernel_launches=null`，走常规多 kernel 路径；不得用固定 config 强制 single。
- config 只作默认/覆盖；`prompt 优先`**只用于决定 `single_launch_required` 的取值**，不构成跳过 Phase 3/4/5 交付路径（multi-kernel 基线 → fused epilogue → 单 launch）的理由；prompt 中的单 kernel 约束只作用于交付物，见「多 kernel 基线」的“过程基线 ≠ 交付物”；Phase 2 sketch 必须记录判定结果与依据。
- `single_launch_required=true` 时 Phase 4 按 single-launch 交付；融合失败标 `contract_conflict`；verifier 强制 `max_kernel_launches=1`。`single_launch_required=false` 时 `max_kernel_launches` 不生效，不检查 launch 数。

## Phase 0: 参数确认

从用户输入中提取硬件架构 `arch`；未指定时通过 `npu-smi info` 自动检测。检测失败时记录 unknown 并补充设备/运行时查询，禁止默认为其他架构。Phase 0 记录选定物理卡与逻辑映射、torch/torch_npu/Triton/CANN 实际版本及路径，并在该卡执行最小原语编译与需要的官方算子 API smoke；探测属于诊断，不能作为最终精度或性能结论。低精度格式必须验证实际前端/后端支持，不得把 HiF8 等格式静默替换为 IEEE FP8。历史知识卡的版本限制与当前实测不一致时，保存两者证据和适用范围，再据此设计。

性能采集默认不锁频，调用 benchmark.py 显式传 `--no-lock-frequency`；需要锁频时须由用户或独占设备约定授权，并限定到选定设备，禁止修改共享机其他卡的频率。

### 输入模式检测

按以下优先级判定输入模式：

**优先级 1：标准算子任务（Mode A）**
当用户**同时提供** PyTorch 标杆实现和 GPU Triton kernel 代码时，**必须走 Mode A**：

- PyTorch 标杆作为 `Model` 进行精度验证（更可靠）
- GPU Triton kernel 作为**参考实现**，附加传入 Phase 2（sketch 设计）和 Phase 3（代码生成），辅助理解已有算法结构和 Triton API 用法，加速 Ascend 适配
- 若同时提供了 `gpu_perf.csv`，在报告中额外输出 Ascend/GPU 延迟对比
- **Phase 1 输入文件分流**：torch 标杆文件传给 `triton-task-extractor` 构建 `Model` + `get_inputs`；GPU Triton kernel 文件原样复制到 `{工作目录}/gpu_kernel_ref.py` 供 Phase 2/3 使用
- **多 shape 泛化**：若 torch 标杆为单 case（无 `get_input_groups` / 同名 `.json`），`triton-task-extractor` 必须**自动扩展为至少 5 种 shape 的多 case 任务**，输出 `get_input_groups()` + `.json`，确保泛化验证和性能测试覆盖多种维度

**优先级 2：GPU Kernel 输入模式（Mode B）**
当用户仅提供 GPU Triton kernel（无 PyTorch 标杆）且满足以下任一条件时进入：

1. 文件路径含 `GPU Kernel`等类似关键词
2. 文件内容包含 `@triton.jit` 且不是 NPU 实现（无 `torch_npu`、`.npu()` 或 `device="npu"`）
3. 用户显式提供了 `gpu_perf_csv` 或 GPU 的`pt_file` 路径

**优先级 3：NPU Kernel 输入模式（Mode C）**
当用户提供 Ascend NPU Kernel 实现（代码含 `torch_npu`、`.npu()` 或 `device="npu"`）时进入：以该 kernel 为 oracle，默认 `golden_device=npu`，benchmark 与 golden 都在 NPU 上；CPU golden 仅在用户明确要求时使用。

**优先级 4：标准算子任务（Mode A）**
普通 PyTorch 实现文件，无 GPU kernel 相关特征时，走标准 Mode A 流程。

**路径推导规则**（必须通过 bash 工具探测确认）：

- `op_name` = 描述文件名去掉 `.py` 后缀
- `pt_file` 推导：
  - 若用户显式提供，直接使用
  - 否则，自动查找描述文件同级目录下的 `{op_name}.pt`
  - 找不到 → 报错终止
- `gpu_perf_csv` 推导：
  - 若用户显式提供，直接使用
  - 否则，从描述文件所在目录开始**向上级目录递归查找** `gpu_perf.csv`（最多向上 3 级）
  - 找不到 → 告警并在报告中注明"未找到 GPU 性能基线"

### 优化指标模式判定（metric_mode，强制）

- 提示词已含明确指标 → 直接采纳，不再询问：
  - 含「优化到 xx_perf.json 性能的 X 倍 / 加速比 / 提速 / speedup」→ `metric_mode = "speedup"`；句中带数值倍数时提取为 `user_target_speedup`（优先级高于 config.json）
  - 含「MFU / 算力利用率 / 优化到 X% MFU」→ `metric_mode = "mfu"`；句中带百分比数值时提取为 `user_target_mfu`（优先级高于 config.json，与 target_speedup 的覆盖规则对称）
- 提示词无任何指标 → **必须使用 question/AskUserQuestion 工具让用户选择**（选项：speedup 加速比 / mfu 算力利用率），禁止替用户默认、禁止猜测
- 无交互环境（批跑）且提示词无指标 → **B 类终止并报错**（metric_mode 无法判定），不降级不默认
- `metric_mode` 写入 `{工作目录}/metric_mode.txt` 供 Phase 4/5 引用；Phase 0-3 两模式流程完全一致

### 工作目录创建

```
${pwd}/triton_ascend_output/op_{op_index}_{op_name}_{YYYYMMDD_HHMM}_{4位随机数}/
```

⚠️ 时间戳和随机数**必须**通过 bash 工具获取：

```bash
python3 -c "import datetime,random; ts=datetime.datetime.now().strftime('%Y%m%d_%H%M'); rid=random.randint(1000,9999); print(f'{ts}_{rid}')"
```

### 知识库自举（KB bootstrap，强制）

本插件的全部领域知识卡片（类别约束、优化点参考、案例）位于 cannbot-knowledge 知识库，安装时已自动克隆到项目内。按优先级解析 `KB_ROOT`：

1. 环境变量 `CANNBOT_KNOWLEDGE_ROOT`（可指向知识仓根或 `knowledge/` 目录，解析后统一令 `KB_ROOT` 指向 `knowledge/`）；
2. 从当前目录及其至多 6 级祖先探测 `.cannbot/dependencies/*/cannbot-knowledge/knowledge`（glob 取第一个匹配）；
3. 若仓内路径未解析，使用已安装的 knowledge-query（存在时）运行 `discover`，取 `selected.path`：

```bash
python3 skills/knowledge-query/scripts/knowledge_query.py discover
```

解析成功后，记录 `KB_ROOT`，从知识仓副本定位查询与索引脚本。先执行实际检索；遇到索引缺失或卡片集合变化，重建一次后用同一查询复查。保存构建日志和检索结果，记录退出码及命中卡片。卡片可读与检索可用分开记录；恢复失败时保存原因并显式读卡。

```bash
KB_REPO="$(dirname "$KB_ROOT")"
KB_SCRIPTS="$KB_REPO/.agents/skills/knowledge-query/scripts"
KB_QUERY="$KB_SCRIPTS/knowledge_query.py"
KB_INDEX="$KB_SCRIPTS/knowledge_index.py"
python3 "$KB_QUERY" search --knowledge-root "$KB_REPO" --query "{op_name} 设计约束" \
  --platform <arch> --technology triton -k 5
# 仅在检索报告索引缺失或过期时执行，再重跑上面的检索。
python3 "$KB_INDEX" build --knowledge-root "$KB_REPO" > kb-index-build.log 2>&1
```

- **KB 就绪判定**：`$KB_ROOT/ops/triton/guides/constraints/index.md` 可读即为就绪。
- **KB 不可用**（依赖仓克隆被跳过/离线）：告警并在 report.md 标注 `kb_unavailable: true`，流程继续（骨架模式，无知识增强）。
- 后续所有 Phase 中 `$KB_ROOT` 均指此处解析结果；卡片用 Read 工具按 `$KB_ROOT/<doc-id>` 直接读取（doc-id = 相对 knowledge 根的 .md 路径）。

### 交付契约写入（强制，Phase 0 收尾）

进入 Phase 1 前必须完成以下动作，任一项未完成禁止进入 Phase 1：

1. 按 prompt 判定并记下四项：`single_launch_required`（true/false）、`max_kernel_launches`（true→1、false→null）、`golden_device`（默认 `npu`，用户明确 CPU 才 cpu）、`golden_source`（**由 Phase 1 冻结模式决定**：原始标杆逐字节复制→`user`；经 extractor 重建/扩 case→`auto`；冻结前暂记 `user`，冻结后以锚文件的 `source_mode` 为准）。
2. 用脚本**合并**写入 `triton_op_generator.config.json`（保留 `metric_mode`/`target_policy`/`target_speedup` 等既有键，禁止整文件覆盖）：

```bash
python3 - <<'PY'
import json
p = "triton_op_generator.config.json"
cfg = json.load(open(p, encoding="utf-8"))
cfg.update({"single_launch_required": True, "max_kernel_launches": 1, "golden_device": "npu"})
json.dump(cfg, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(cfg, ensure_ascii=False))
PY
```

3. 回读打印三键；与实际判定不一致视为 A 类，重写后再继续。
4. 在 report/precheck 记录判定依据（prompt 原文片段 → 结论映射）。

---

## Phase 1: 任务构建

### 基线冻结（强制，所有模式通用）

**调用时机**：任务与用例构造完成，`validate_task.py` 已遍历全部用例通过后冻结；适配器还须先完成与原始 oracle 的独立对拍。所有模式在进入 Phase 2 前调用：

```bash
python3 /home/jianzhnie/llmtuner/llm/Ascend-Kernel/.agents/skills/triton-op-verifier/scripts/freeze_baseline.py \
    --op_name {op_name} \
    --work_dir {工作目录} \
    --mode {auto|user|oracle-adapter} \
    [--source_path <用户源 .py 绝对路径>] \
    [--dependency <codec 绝对路径>] \
    [--dependency <case JSON 或 oracle 数据绝对路径>]
```

`user` 与 `oracle-adapter` 都必须传 `--source_path`；每个实际读取依赖分别重复传一次 `--dependency`（不限上述两项）。

`--mode` 取值：
- `user`：用户提供 benchmark（模式 A 标杆文件、模式 A 优先级 1 的 torch 标杆）—— **必传 `--source_path`**，freeze 会校验工作目录副本 sha256 == 源 sha256，不等则 exit 5
- `auto`：Agent 自动生成 benchmark（模式 B 兜底，从 `.pt` 翻译或手写 PyTorch 参考）—— 不传 `--source_path`
- `oracle-adapter`：用户给出函数式 NumPy 等数学 oracle，或现有文件需要独立包装才能接入 Model；原文件只读，生成另一份适配任务，必传原始 `--source_path`，允许任务与原文件字节不同。通过重复 `--dependency <绝对路径>` 冻结 codec、输入规格、oracle 数据及其他实际读取依赖；记录适配前后语义与独立对拍证据。不能把缺少 Model 接口判为原始数学标杆有 bug。

**强制约束**：

1. **冻结后禁止修改** `{工作目录}/{op_name}.py`。后续 Phase 2/3/4 任何对该文件的 Edit/Write 会被 verify.py / benchmark.py 启动时的基线闸门检测到（exit 4）。
2. **源 benchmark 路径只读**：`npu_benchmark/`、`ascendc-kernelgen-data*/` 等用户数据目录由 PreToolUse hook 强制拦截 Edit/Write（已通过 `bash init.sh project claude` 注册）。
3. **user 模式的完整任务副本必须字节级等于源**：freeze 会校验 `{工作目录}/{op_name}.py` 的 sha256 == `--source_path` 指向的源文件 sha256。**Agent 不得在 Phase 1 内重写用户 Model 类、改 forward 签名、补确定性常数权重等**——这些都会让 freeze 失败（exit 5）。模式 A 的完整用户 Model 确有原始逻辑错误（如已提供的 `__init__` 参数与 `get_init_inputs()` 不匹配）时，在 report.md 标注 `baseline_buggy: true` 后失败退出，**不要修复源 benchmark 或用 adapter 绕过真实 bug**。函数式 NumPy oracle 或缺少 Model/输入协议接口属于独立 `oracle-adapter` 接入场景，不是此类原始逻辑错误；按下节包装、保持原文件只读并对拍，不得据此标记 `baseline_buggy`。
4. **freeze 不可重入**：锚文件 `{工作目录}/output/.baseline_anchor.json` 一旦写入，重跑 freeze 会 exit 1 拒绝覆盖。若需重 freeze，需人工删除锚文件并审计原因。
5. **下游依赖**：verify.py / benchmark.py 启动时会校验 `{工作目录}/{op_name}.py` 的 sha256 等于锚文件记录值；`user` 与 `oracle-adapter` 都校验只读源文件哈希，并核验已声明的各项依赖和实际执行参考副本——
   - 锚文件缺失 → exit 3（Phase 1 未执行 freeze）
   - sha256 不匹配 → exit 4（基线被篡改）
   - 两者都属于 C 类终止，**不退回 Phase 3 重试**。

### 模式 A：标准算子任务

调用 `triton-task-extractor` skill，先按 `source_kind` 区分完整用户任务（user 原字节复制）、函数式 oracle/缺接口（oracle-adapter 独立包装）与自主构造（auto）；再独立判断 single/multi case。若为优先级 1 场景，需传入 `expand_shapes=true` 激活单 case → 多 case 自动扩展，但不得裁剪用户必测 cases。case 判定依据源 `.py` 是否含 `get_input_groups` / 同目录是否存在同名 `.json`，再走对应分支：

#### A.1 单 case 子模式

- 源 `.py` 仅含 `get_inputs()`，`forward` 单组输入
- 完整用户任务原字节复制到工作目录 `{op_name}.py`；函数式 oracle/缺接口时另建独立 adapter；只有 auto 才自主构造任务
- 包含 `Model` + `get_inputs()` + `get_init_inputs()`，不含测试驱动

#### A.2 多 case 子模式

- 源 `.py` 含 `get_input_groups()`，**同目录**配套 `{op_name}.json`（JSONL，每行一个 case 输入规格）
- 完整 user 任务由 skill **原样透传两个文件**到工作目录；oracle-adapter 独立任务保留全部必测 groups，并将原始输入规格列为只读依赖：
  - user：`{工作目录}/{op_name}.py`（源 `.py` 字节级副本，禁止改写）
  - user：`{工作目录}/{op_name}.json`（源 JSON 字节级副本，必须与 `.py` 同名同目录）
- **严禁**将多 case 源裁剪为单 case 任务文件（会丢失 N-1 个 shape 的评测结果）

**通用要求**：

- 用户通过提示词或任务文件提供用例时，完整保留并逐项执行所有用户用例。未提供用例时，根据算子的输入契约自定义精度用例，记录输入规格后逐项执行。探针用于定位问题，不能替代正式验收。
- 所有任务文件必须通过 `validate_task.py` 检查（多 case 模式下需遍历全部 groups 通过）
- 完整 Model 任务的下游 `verify.py` / `benchmark.py` 已内建 case 分支判断（优先 `get_input_groups`、回落 `get_inputs`），无需为 single/multi 另补兼容层；函数式 oracle 按下节独立适配

### 函数式 oracle 与独立性能基线

用户指定的必测 shape/参数必须逐项保留；额外的小尺寸、尾块用例可用于精度诊断，不能替换或混入用户要求的性能用例集合。

对于函数式 oracle，保留原始文件与依赖，生成独立 Model 适配器并采用 `oracle-adapter` 冻结。大尺寸 oracle 可流式计算并缓存经过独立验证的结果；缓存返回必须逐项核验输入 dtype、shape、全部有效载荷和标量属性，绑定来源、适配器、数据哈希，拒绝未知输入，禁止仅按 shape 返回答案。

`Model` 始终表示数学精度 oracle。用户另指定性能对手时，在同一冻结任务中定义 `PERFORMANCE_BASELINE_CLASS = "BenchmarkModel"`，由该类调用真实对手；benchmark 显式传 `--framework-class BenchmarkModel`。需要预备性能对手的输入时使用 `prepare_benchmark_inputs(inputs)`，仅允许对手已声明的调用范围之外的预备工作放在计时外；结果中注明输入、dtype、设备和计时边界。DUT 的完整 forward 必须全部计时，禁止把静态缩放所需全局归约、稀疏表构造等主计算移到计时外。不得计时缓存 oracle 或 NumPy 数学实现来代表用户指定的 torch_npu 基线。

若固定绝对容差不足以辨别低幅值结果，Phase 1 在冻结任务中补充 `PRECISION_CONTRACT` 的 `relative_l2_max` / `cosine_min`（依据原始 oracle 指标），与默认精度标准同时满足。用全零/明显缩放错误输出做负向测试，确认真实判定路径能够拦截；不能只检查 fallback 或放宽生态阈值。

### 模式 B：GPU Kernel 输入模式

**不调用 `triton-task-extractor` skill**，由当前会话自身执行以下步骤：

1. **读取数据源**
   - `desc_file`：GPU kernel 源码（用户提供的 `.py`）
   - `pt_file`：`torch.load()` 后的 dict，包含 `input_data`（必须）和可选的 `gpu_output`

2. **构建 `Model` 类**
   - **首选方案**：若 `.pt` 中存在 `gpu_output`，构造一个 `Model` 其 `forward()` 直接返回预存的 `gpu_output`
     - 此时 framework 延迟将直接替换为 GPU 参考延迟，不再额外标注说明
   - **兜底方案**：若 `.pt` 中不存在 `gpu_output`，则根据 `@triton.jit` kernel 的语义，手写一个等价的纯 PyTorch 参考实现
     - 若 kernel 逻辑过于复杂无法精确翻译，报错终止并提示用户补充 `gpu_output`

3. **构建输入函数**
   - `get_inputs()`：按 kernel 参数顺序从 `input_data` 构造列表，返回 `[tensor1, tensor2, scalar1, ...]`
   - `get_init_inputs()`：返回 `[]`
   - 常量参数（如 `HEAD_DIM`, `N_ROUNDED`, `IS_BASE_E`）若存在于 `input_data` 中，一并作为 `get_inputs()` 的返回值

4. **验证 task_desc.py**
   - 保存 `{工作目录}/{op_name}.py`
   - 使用 `/home/jianzhnie/llmtuner/llm/Ascend-Kernel/.agents/skills/triton-task-extractor/scripts/validate_task.py` 进行静态+运行时验证
   - 若验证失败，最多重试 2 次修复 `Model` 翻译错误
   - 验证通过后进入 Phase 2

验证通过后直接进入 Phase 2。

### 模式 C：NPU Kernel 输入模式

**不调用 `triton-task-extractor` skill**，由当前会话自身执行以下步骤：

**适用**：用户提供 Ascend NPU Kernel 实现（代码含 `torch_npu`、`.npu()` 或 `device="npu"`），而不是标准 PyTorch 算子。

1. **读取数据源**
   - `desc_file`：NPU kernel 源码（用户提供的 `.py`）
   - 输入/输出协议按 NPU kernel 的实际签名提取，不沿用 GPU kernel 的 dtype/layout 假设

2. **构建 `Model` 类**
   - 首选：以用户 NPU kernel 的实际输出作为 oracle（`golden_source=user`）
   - 兜底：按 NPU kernel 语义手写等价 PyTorch 参考，保持与 NPU 一致的 bf16 舍入点

3. **构建输入函数**
   - `get_inputs()` / `get_init_inputs()` 按 NPU kernel 的参数顺序构造

4. **标杆与 device**
   - 默认 `golden_device=npu`，benchmark 与 golden 都在 NPU 上
   - 用户明确 CPU golden 时 `golden_device=cpu`，并记录原因
   - `CANNBOT_VERIFY_GOLDEN_DEVICE=npu` 让 verifier 按 NPU golden 落点；CPU/NPU 同一代码可能有 1-ulp 差异
   - precheck/sketch 记录 `golden_device` 与 `golden_source`

5. **验证 task_desc.py**
   - 保存 `{工作目录}/{op_name}.py`
   - 使用 `validate_task.py` 验证；通过后进入 Phase 2

---

## Phase 2: 算法设计

本阶段按 `Step 1` → `Step 2` → `Step 3` 顺序执行，**严禁跳过 Step 1 直接进入 Step 2**。

### Step 1：前置检查（先执行，产出 precheck.json）

0. **先定 `category`（强制，禁止凭直觉）**。约束卡目录：`$KB_ROOT/ops/triton/guides/constraints/`（KB_ROOT 解析见 Phase 0「知识库自举」）；可用类别以 `$KB_ROOT/ops/triton/guides/constraints/index.md` 为准。

| 判别特征（满足任意一条） | `category` 判定方式 |
|---|---|
| 算子写法落在 attention 五大类之一：**一 标准类**（基准三段式，或只加 mask／改 head 索引／改分块流式）、**二 压缩类**（K/V 取数前插一段）、**三 稀疏类**（KV 循环前插「选哪些块」）、**四 线性类**（整个换掉，无 softmax）、**五 专用类**（换目标函数或数据组织） | **必须显式读 KB 路由卡 `$KB_ROOT/ops/triton/guides/constraints/attention_writing_classification.md`**，由它定细分 `category` 与约束卡路径；`precheck.json` 增记 `index_card` 与 `writing_class`。跳过路由卡就拿不到 `category`，Step 1 门禁不通过。**新增 attention 变体改路由卡，不改本表。** |
| 其他（第六大类「非注意力」） | 参考约束卡索引 `constraints/index.md`，按算子语义匹配类别名 |

> ⚠️ 按**写法**分（打开 kernel 看骨架），不按降本手段分——Longformer 按手段是稀疏，
> 按写法只是三段式加 `masked_fill`，与 MHA 共用约束卡。

1. **读取类别约束卡**（强制显式读取）：用 Read 工具直接读取
   `$KB_ROOT/ops/triton/guides/constraints/{category}_constraints.md`
   （类别名换算：`-` 换 `_` 加 `_constraints.md` 后缀；例外：`activation` → `elementwise_constraints.md`，`attention-paged` → `paged_attention_constraints.md`）。
   **无论卡是否存在**，都必须产出 `{工作目录}/precheck.json`，记录 `category`、`constraint_card`（KB 相对路径）、`card_exists`、`layer1_constraints_loaded`（卡存在时逐条原文摘录 Layer 1 约束，不得为空）、`loaded_via`（只允许 `kb_explicit_path`、`kb_explicit_path+search` 或 `kb_explicit_path+search+preflight`，**禁止自动发现、禁止凭记忆**），以及 `delivery_contract` 对象中的五个字段：`single_launch_required`、`max_kernel_launches`、`delivery_path`、`golden_device`、`golden_source`。这五个字段必须与 `triton_op_generator.config.json` 和 Phase 0 的判定一致；`single_launch_required=true` 时 `delivery_path` 固定写 `multi-kernel baseline -> fused epilogue -> single launch`、`max_kernel_launches` 固定 `1`。
2. 若该卡存在，`precheck.json` 中记录的 Layer 1 约束视为本次草图设计的**硬性边界**；若不存在，标记 `new_category` 并在 Phase 7 归档时新建该约束卡。
3. **检索补充**：KB 索引就绪时执行
   `python3 "$KB_QUERY" search --knowledge-root "$KB_REPO" --query "{op_name} {category} 设计约束 已知坑" --platform <arch> --technology triton -k 8 --text`，
   将前若干条卡路径追加记录到 `precheck.json` 的 `kb_cards: [{doc_id, kind}]`，其约束与 Layer 1 一并作为 Step 3 核对集（冲突时约束卡 Layer 1 优先并标注）；此时 `loaded_via` 记为 `kb_explicit_path+search`。对复合算子，再按参考源码里的关键子阶段分别检索，例如索引累加、舍入与阶段间交接，避免类别总查询掩盖关键子阶段。记录实际读取的命中卡及其对应阶段。
   检索必须带 `--platform <arch>` 与 `--technology triton`：不带域名过滤会被 ascendc / catlass-dsl 卡挤占；命中不足时改用 `--include-unlocated --status all`（该选项不能与 `--platform` 同用，且必须带 `--status draft|all`）。若 Phase 0 复查后检索仍不可用，记 `kb_search_unavailable` 及实际错误，并显式读卡。
4. **KB 不可用时**（Phase 0 判定 `kb_unavailable`）：`precheck.json` 记 `loaded_via: "unavailable"`、`card_exists: false`、`layer1_constraints_loaded: []`，流程继续但不享有 Layer 1 保护。

**门禁**：`precheck.json` 未产出、`loaded_via` 非上述合法值、或缺少上述五个交付契约字段（`single_launch_required` / `max_kernel_launches` / `delivery_path` / `golden_device` / `golden_source`）中任一项时，**禁止进入 Step 2**。`single_launch_required=true` 时，另执行 `check_launch_path.py --op-dir {工作目录} --phase precheck` 校验字段类型及嵌套字段与旧顶层字段的一致性。

### Step 2：调用 designer skill 设计草图（后执行）

确认 Step 1 门禁通过后，调用 `triton-op-designer` skill 设计算法草图。

**传入**：`op_name`、`task_desc`（任务文件完整内容）、`arch`、`user_requirements`（如有）、`gpu_kernel_ref`（优先级 1 场景下用户提供的 GPU Triton kernel 源码，如有）、`constraint_card`（KB 约束卡相对路径，必传）。

**产出**：`{工作目录}/sketch.txt`。

### Step 3：Layer 1 合规检查门（强制）

- sketch 产出后，Agent **必须**读取 `precheck.json` 中已锁定的 Layer 1 约束，逐条核对 `sketch.txt` 是否兼容（`new_category` 时跳过核对）。
- 若发现冲突（如 Layer 1 禁止单 kernel 展平但草图设计为 flat-kernel；Layer 1 要求逐维度处理但草图无维度循环等），**视为 A 类错误**，必须：
  1. 不进入 Phase 3
  2. 将冲突点作为 `conductor_suggestion` 反馈给 `triton-op-designer`
  3. 重新执行 Step 1 与 Step 2，直到草图与 Layer 1 兼容
- 该检查门最多重试 2 次，若仍无法通过，终止任务并报告"草图架构与历史 Layer 1 约束持续冲突"。

仅执行一次，后续 Phase 3 迭代不再重新设计草图。

---

### Phase 2 退出闸门（强制）

进入 Phase 3 前**必须**执行 `check_launch_path.py --op-dir {工作目录} --phase precheck` 并把结果追加到
`dev/gates.log`（`G1 ...`）。该闸门**对所有任务生效**（与 `single_launch_required` 无关）。
**未记录 G1 或结论不是 `pass_precheck` 时，禁止写任何 `dev/` 代码、禁止写 `output/iter_*/`**。
缺 `precheck.json` / `sketch.txt` 时先回 Phase 2 补齐，不得边写代码边补。

## Phase 3: 代码生成与验证（迭代循环）

当前会话自身维护迭代状态，编排 **生成 → 验证 → Conductor 分析** 的循环。

### 状态变量

```
iteration = 0
max_iterations = 10
history_attempts = []
previous_code = ""
verifier_error = ""
conductor_suggestion = ""
```

### 迭代循环

```
while iteration < max_iterations:
    3.1 代码生成
    3.2 AST 预检查
    3.2b 架构符合性判定（强制）
    3.2c 交付路径断言（强制，single_launch_required=true）
    3.3 功能验证
    3.4 Conductor 分析与决策
    3.5 性能测试（基线）
```

---

### 3.1 代码生成

**入口断言（强制）**：进入本步骤前必须已存在 `precheck.json` 与 `sketch.txt`，且
`check_launch_path.py --op-dir {工作目录} --phase precheck` 通过；缺失或未通过时禁止生成代码，先回到 Phase 2 补齐。

**3.1 执行顺序（强制，逐条记录到 `dev/gates.log`）**：
1. 写 `dev/<基线>.py`（多 kernel 过程基线）；
2. **立刻**把同一份内容复制到 `output/iter_0/generated_code.py`（两处 sha256 必须一致）；
3. **立刻**跑 `verify.py`（`iter_0`）：**必测用例未全过前，禁止任何 benchmark、禁止 `.scratch/` 性能脚本**；
   若 `single_launch_required=true` 并计划融合，**同时禁止在此之前写 `dev/fused_epilogue.py`**；
4. 验证通过后记 `G2 iter_0 <通过数>/<总数> sha=<前12位>`，再跑 `check_launch_path.py --phase iteration` 记 `G3`。

**只写基线不验证就去做融合或调优 = 顺序违规**：即使最终 14 例全过，也按 `delivery_path_violation` 记录（无法区分基线错误与融合错误）。

**G3.5 多 kernel 性能门（强制）**：`single_launch_required=true` 时，**在写 `dev/fused_epilogue.py` 或进入融合阶段之前**，
多 kernel 基线必须先在 `output/iter_0/perf_result.json` 上过 per-case 下限（`min(case) ≥ --perf-floor`，默认 1.0）。
未过下限时，**继续优化多 kernel 版**（tile/面板/并行度/访存），不得进入融合；`check_launch_path.py --phase fusion`
会直接以 `delivery_path_violation` 拒绝，并指出最差 case 与数值。

**融合后不得回退（强制）**：一旦开始融合（写了 `dev/fused_epilogue.py` 或 `opt_iter_*`），后续优化**只能在融合候选上继续做**
（调 tile/流水/面板），**不得退回多 kernel 版调优**再重做融合。需要改回多 kernel 结构时，必须显式记 `delivery_path_violation`
并在 `report.md` 说明原因，不能静默回退。

**G4 前置（强制）**：`single_launch_required=true` 时，**在写 `dev/single_launch.py` 或任何单 kernel 融合候选之前**，
必须已完成 stage-level 融合：`dev/fused_epilogue.py` 存在、其 `opt_iter_0` 有 `verify_result`（必测用例全过）与
`optimized_perf_result.json`，并把 `G4` 记入 `dev/gates.log`。缺 G4 就写单 kernel = `delivery_path_violation`
（否则无法区分"融合本身不成立"与"单 kernel 才不成立"）。

**调用 Skill**：`triton-op-coding`

**输入参数**：

- 首次 (`iteration == 0`)：`op_name`, `task_desc`, `arch`, `sketch`, `user_requirements`, gpu_kernel_ref（如有）
- 重试 (`iteration > 0`)：上述 + `previous_code` + `verifier_error` + `conductor_suggestion`

**产物**：

- `{工作目录}/output/iter_{iteration}/generated_code.py`

**后续动作**：

- 无论生成是否成功，都进入 **3.2 AST 预检查**。

---

### 3.2 AST 预检查

**执行工具**：`validate_triton_impl.py`

**目的**：检测生成代码是否存在 PyTorch 退化（forward 中未调用 Triton kernel 或仍用 PyTorch 计算）。

**分支**：

- **退化** (`exit code != 0`):
  - 设置 `verifier_error = "A-PyTorchFallback-Type{N}: ..."`
  - → 跳到 **3.4 Conductor**
- **通过** (`exit code == 0`):
  - → 继续 **3.2b 架构符合性判定**

---

### 3.2b 架构符合性判定（强制）

**执行者**：当前会话自身核对（非 Skill 调用，无需 NPU 运行时）。

**输入**：`{工作目录}/sketch.txt` + `{工作目录}/output/iter_{iteration}/generated_code.py`

**逐条核对**（读 `sketch.txt` 中明确列出的架构要素）：

1. **kernel 完整性**：sketch 列出的每个 `@triton.jit` kernel（参见 sketch 的「Kernel 列表」章节），在 `generated_code.py` 中是否都有同名定义，且 `ModelNew.forward()` 中是否都通过 `kernel[grid](...)` 调用。
2. **路径完整性**：sketch 若设计了多路径 host 门控分派（如优先级路径），`forward()` 中是否实现了同等数量的门控分支，且每条分支接入对应 kernel。
3. **禁用项**：代码是否未出现 sketch「注意事项」中明确禁止的模式（如退化到 im2col+GEMM、运行时 if 包绕 tl.dot、单 kernel 展平等已知劣化架构）。

**判定**：

- **全部符合** → 进入 **3.3 功能验证**。
- **任一不符**（kernel 缺失 / 路径缺失 / 出现禁用模式）→ 视为 **A 类「未遵循草图」错误**：
  - 设置 `verifier_error = "A-SketchDeviation: <缺失的 kernel/路径清单 或 触发的禁用模式>"`
  - 删除 `{工作目录}/output/generated_code.py`（如存在）
  - 将不符项汇总为 `conductor_suggestion`，要求按 sketch 补齐架构而非调参
  - → 跳到 **3.4 Conductor**，**禁止对架构不符的代码进入 3.3 精度验证**

**连续上限**：`A-SketchDeviation` 连续 ≥ 3 次 → **C 类终止**，说明 sketch 设计超出当前代码生成能力，回退 Phase 2 简化草图后重跑。

⚠️ **不享受「正确性优先豁免」**：即使代码精度更高或性能更优，只要架构未遵循 sketch，仍按 A 类处理——3.2b 在 3.3 之前执行，架构不符的代码根本不会进入精度验证。

---

### 3.2c 交付路径断言（强制，仅 single_launch_required=true）

**仅 `single_launch_required=true` 启用**。启用时必须**实际执行**（不能只在文档里声称）：跑完把 `stage/verdict`
追加到 `dev/gates.log`（`G3 ...`）；**未执行或 verdict 不是 `pass_iteration` 时，禁止进入 3.3 与 benchmark。**
`single_launch_required=false` 时不跑本步骤，也不因此判违规。

**执行工具**：`check_launch_path.py`。按 sketch 中的基线文件传参；若基线分多个文件，每个文件各传一次 `--baseline`。

```bash
python3 /home/jianzhnie/llmtuner/llm/Ascend-Kernel/.agents/skills/triton-op-verifier/scripts/check_launch_path.py --op-dir {工作目录} \
  --phase iteration --baseline dev/multi_kernel_baseline.py
```

**通过条件**：声明的 `dev/` 基线合计至少有两个实际 `@triton.jit` 定义，判定为 `pass_iteration`。最终文件在 Phase 5 单独检查。

- **PASS** → 进入 **3.3 功能验证**。
- **FAIL（`delivery_path_violation`）** → 记 `delivery_path_violation`，按 A 类处理：
  - 设置 `verifier_error = "A-DeliveryPathViolation: <缺失的基线/阶段文件>"`
  - 删除 `{工作目录}/output/generated_code.py`（如存在）
  - 回到 **3.1**，先按 sketch 补齐 `dev/` 阶段基线，再融合为单 kernel
  - **禁止**进入 3.3 与 benchmark，**禁止**以 `contract_conflict` 收尾
- 本步骤每轮迭代都执行，不得只在最后一轮补跑。脚本会把判定写入 `{工作目录}/output/launch_path.json`（迭代判定为 `pass_iteration` 或 `delivery_path_violation`）；Phase 4.0 复核基线，Phase 5 对最终产物重新执行终检。

---

### 3.3 功能验证

**调用 Skill**：`triton-op-verifier` (`verify.py`)

**产物目录**：`{工作目录}/output/iter_{iteration}/verify/`

- `{op_name}_torch.py`（来自任务文件）
- `{op_name}_triton_ascend_impl.py`（来自生成代码）
- `verify_result.json`

**多 shape 全量执行**：

- `verify.py` 为每个 shape 独立 `try/except`。
- 全部跑完后落盘 `verify_result.json`，包含：
  - `total_cases` / `passed_cases` / `failed_cases`
  - `failures`: 失败用例清单 `[{case_idx, input_desc, error_type, error_msg(截断2000)}]`
- 退出码：`passed_cases == total_cases` → 0；否则 → 1（策略 A：严格）。

**判定来源（强制）**：

- 当前会话必须打开 `verify_result.json`，读取数值字段 `passed_cases` 和 `total_cases` 做相等比较。
- **禁止**仅依赖 console 输出文字、退出码或日志片段推断。多 shape 场景下"大部分通过"不等于通过。

**分支**：

- **验证通过** (`passed_cases == total_cases > 0`):
  - 复制 `iter_{iteration}/generated_code.py` → `{工作目录}/output/generated_code.py`
  - 记录 `phase3_last_iter = iteration`（供 Phase 4 复用基线结果）
  - → 跳到 **3.5 性能测试**
- **验证失败** (`passed_cases < total_cases` 或 `total_cases == 0` 或 `exit != 0`):
  - 删除 `{工作目录}/output/generated_code.py`（如存在）
  - 从 `verify_result.json` 读取 **全部 failures**，汇总为 `verifier_error`
  - → 跳到 **3.4 Conductor**（Conductor 收到所有失败 shape 的错误清单，不只是第一个）

**GPU Kernel 模式特殊处理**：

- 若 `Model` 为首选方案（直接返回 `gpu_output`），`verify.py` 精度比对天然通过，但 `framework` 延迟不具备实际意义，应在报告中明确标注。
- 若 `Model` 为兜底方案（手写 PyTorch 参考实现），正常走 `verify.py` 精度比对流程。

---

### 3.4 Conductor 分析与决策

**执行者**：当前会话自身推理（非 Skill 调用）

#### 步骤 1：错误分类（基于 verifier_error）

**错误分类**：

- **A 类**：代码逻辑/算法错误（可修复）
  - 含 A-PyTorchFallback-Type1/2/3 子类型；含由对照确认的索引、重复目标累加、尾块或舍入点不一致。误差未经阶段对照时，先用失败 shape 和有代表性的最小输入定位；不能仅凭逐位不一致或诊断性舍入实验判为契约冲突。
- **B 类**：环境/基础设施错误（不可修复）
- **C 类**：重复失败，同一 A 类子类型连续 ≥ 10 次

**决策**：

- **B 类** → 终止，任务失败
- **C 类** → 终止，任务失败
- **A 类 且 `iteration < max_iterations`**:
  - 生成 `conductor_suggestion`（包含错误分析 + 修复方向）
  - `history_attempts.append(本轮记录)`
  - 保存日志到 `iter_{iteration}/log.md`
  - `iteration++`
  - → 回到 **3.1 代码生成**（coding 会在模式 3/4 中自行调用 compile_error/precision_debug 检索）

---

### 3.5 性能测试（基线）

**产物断言（强制）**：本步骤必须产出 `output/iter_{iteration}/perf_result.json`，且其记录的实现 sha256 与同轮
`generated_code.py` 一致；缺失或不一致时禁止进入 Phase 4。

**前置断言（强制）**：

- 进入本步骤前重新读取 `verify_result.json`，再次确认 `passed_cases == total_cases > 0`。
- 任何不符立即返回 **3.4**，不得调用 `benchmark.py`，也不得以 `--verify_not_required` 绕过。

**L1 兜底**：

- `benchmark.py` 默认开启 verify 闸门。若当前会话误判越过前置断言，`benchmark.py` 会以 **exit 2** 拒绝运行（stderr 打印 verify_json 路径 + passed/total + failures 摘要）。
- **处理方式**：
  - 视为等价于 3.3 verify 失败
  - 重新读 `iter_{iteration}/verify/verify_result.json` 取 failures 汇总成 `verifier_error`
  - 在 `iter_{iteration}/log.md` 标注 "L1 兜底触发：当前会话越过 3.3 闸门"
  - 删除 `{工作目录}/output/generated_code.py`（如存在）
  - → 跳到 **3.4 Conductor**

**调用 Skill**：`triton-op-verifier` (`benchmark.py`)

**GPU Kernel 模式**：

- 需附加 `--skip_framework --framework_latency_ms <gpu_reference_ms>`，其中 `gpu_reference_ms` 由 `gpu_perf.csv` 中的 `Duration(us)` 转换而来（除以 1000）。避免对无意义的预存 GPU 输出 Model 进行 profiling。

**产物**：

- `{工作目录}/output/iter_{iteration}/perf_result.json`
- 复制 → `{工作目录}/output/perf_result.json`

**多 shape 全量执行 + 几何平均聚合**：

- `benchmark.py` 为每个 shape 独立 `try/except`，全部跑完后写 JSON；exit 恒为 0（除非脚本崩溃）。
- 顶层汇总字段：
  - `total_cases` / `passed_cases` / `failed_cases`
  - `nan_indices` / `inf_indices` / `zero_indices` / `negative_indices` / `none_indices`：异常 `s_i` 的 case_idx 列表（异常 shape 仍计入 `passed_cases`，但不进入几何平均）
  - `framework.avg_latency_ms` / `implementation.avg_latency_ms`（各 shape 延时的算术平均）
  - `speedup_vs_torch` = **几何平均** = `(∏ s_i)^(1/n)`（仅对 `status=="pass"` 且 `s_i` 为有限正数的 shape）；全部异常时为 `null`
- 明细字段 `per_shape_results[]` 保留全量（含失败用例），每项带 `status: "pass"|"fail"`、通过时 `framework/implementation/speedup_vs_torch`、失败时 `error_type/error_msg`。
- 报告输出时显示：顶部汇总（通过率+几何平均加速比+异常索引）+ 每个 shape 明细表格（含 status 列）。
- 策略 A 下 3.5 由于前置条件保证 `passed_cases == total_cases`，benchmark 不会混入失败 shape。

**记录**：

- 记录 `perf_data`（包含汇总指标和 shape 明细），然后 `break`。

⚠️ **Phase 3 验证通过后，必须进入 Phase 4 执行性能优化，严禁跳过。**

达到 `max_iterations` → 任务失败，输出失败报告，结束。

### Conductor 修复建议格式

```

错误分析：

- 类型：{A/B/C}（{子类型描述}）
- 位置：{错误代码位置}
- 具体错误：{错误详情}

修复建议：

1. {具体修改方向}
2. {具体修改方向}

历史提醒：

- 第 N 轮曾因 {问题} 失败，避免重复

```

### PyTorch 退化子类型

| 子类型 | 含义                                           | 修复建议                                                        |
| ------ | ---------------------------------------------- | --------------------------------------------------------------- |
| Type1  | 完全无 @triton.jit kernel                      | 必须创建 @triton.jit kernel，使用 tl.load/tl.store 实现核心计算 |
| Type2  | 有 kernel 定义但 forward() 未调用              | 在 forward() 中通过 kernel[grid](...) 启动 kernel               |
| Type3  | forward() 调用了 kernel 但部分计算仍用 PyTorch | 将禁止的 PyTorch 计算移入 kernel                                |

### A 类错误详细分类

| 特征             | 示例                                         |
| ---------------- | -------------------------------------------- |
| 输出不一致       | 数值精度差异、算法实现与参考不同             |
| 语法/类型错误    | SyntaxError、TypeError、IndentationError     |
| 形状不匹配       | Tensor shape mismatch、维度错误              |
| Kernel 参数错误  | BLOCK_SIZE 不合理、grid 配置错误             |
| DSL API 使用错误 | Triton API 参数错误、不支持的操作            |
| 退化成 PyTorch   | 无 @triton.jit kernel，直接调用 PyTorch 算子 |
| 未遵循草图       | 缺失 sketch 指定的 kernel/路径、门控分派不符、出现 sketch 禁止的架构模式（由 3.2b 产出 `A-SketchDeviation`） |

### B 类错误详细分类

| 特征         | 示例                                                                                            |
| ------------ | ----------------------------------------------------------------------------------------------- |
| 文件路径错误 | FileNotFoundError                                                                               |
| 设备不可用   | NPU out of memory、device not found                                                             |
| 依赖缺失     | ModuleNotFoundError（非代码导致）                                                               |
| 超时         | Timeout、进程被杀死 → **必须降低 --repeats 重试（50→20→10→5），不可不经调整直接放弃或编造数据** |

---

## Phase 4: 性能优化与验证（迭代循环，按 metric_mode 分流）

⚠️ **Phase 4 是必须执行的阶段，禁止跳过。** Phase 3 验证通过后，无论性能数据如何，都必须进入 Phase 4 尝试优化。

单 launch 任务**先完成 stage-level fused epilogue 的验证与逐 case benchmark（记录 fusion tax），再实现首个全融合候选**，之后才调单阶段 tile；跳过 fused epilogue 的阶段证据直接上单 launch 视为交付路径违规。先用代表性小 shape、尾块或多 chunk shape 验证阶段交接，通过后再跑全量 verify；按剩余运行时间预留完整精度、逐 case launch 和端到端性能验收。多 kernel 基线耗时和性能仅用于对照，不作为进入单 launch 尝试的性能阈值。

⚠️ **本阶段优化目标由 metric_mode 决定，且是该模式下唯一的优化目标、采纳判定与退出判据：**
- **speedup 模式**：几何平均加速比，4.3.A 用 benchmark.py 测定。
- **mfu 模式**：固定极限 case 的 MFU（`mfu_achievable_pct`），4.3.B 用 `triton-mfu-analyzer` skill 测定，全程不调用 benchmark.py（加速比只在 Phase 3.5 测一次，仅供报告引用）。

### 状态变量

```

opt_iteration = 0

max_opt_iterations = 50   # 上限 50（33 个优化点 + IR 多轮 + 候选扫描预留），明细见 /home/jianzhnie/llmtuner/llm/Ascend-Kernel/.agents/skills/triton-latency-optimizer/references/Index.md
no_improve_streak = 0         # 连续无提升轮数；4.4 判无提升时 +1，有提升时归 0
hit_history = []              # 每轮命中的优化点编号（含无提升的）
# ── 扫描状态机（B 方案：编排器持有循环，扫描完整性由编排器推导，不依赖 skill 自报）──
cursor = 1                    # 下次 scan_from；skill 返回命中点 P 即可推导 [cursor, P-1] 均未命中
code_version = 0              # 每采纳一个优化 +1；代码变了则此前的"未命中"结论全部失效
excluded = []                 # 【版本作用域】本 code_version 下已判无提升的点；版本变更时清空
fail_count = {}               # 【跨版本】各点累计"命中但无提升"次数；>=3 永久禁用
banned_points = []            # 永久禁用编号；与 excluded 合并后作为 exclude_points 传入
scan_complete = false         # 从 cursor=1 走完一整趟仍无命中 → true
target_speedup = <从 config.json 读取> # 目标几何平均加速比（metric_mode==speedup 生效）⚠️重要指标
target_mfu = <config.json 读取>        # 目标 MFU（%，metric_mode==mfu 生效，dtype 修正实测峰值口径）⚠️重要指标
baseline_mfu = None                    # 4.0b 测定的基线 MFU（Phase 3 代码在极限 case 上的 mfu_achievable_pct；仅 mfu 模式）
best_mfu = 0.0                         # mfu 模式历史最佳 MFU
# ── 统一判定量（4.4/4.6 一律用别名，按 metric_mode 取义）──
# speedup 模式:  optimized_metric = optimized_speedup；best_metric = best_speedup；target_metric = target_speedup
# mfu 模式:      optimized_metric = optimized_mfu（mfu_decompose 的 mfu_achievable_pct）；best_metric = best_mfu；target_metric = target_mfu
baseline_code = Phase 3 产出的 generated_code.py
best_code = baseline_code     # 无后续候选更优时，Phase 3 基线本身就是 best_code
best_speedup = 0.0
phase3_last_iter = Phase 3 最后一次验证通过的 iter 编号 # 见 3.3 的记录
improvement_made = false
target_reached = false # 是否达到目标指标（speedup 模式 best_speedup>=target_speedup / mfu 模式 best_mfu>=target_mfu）

# IR 多轮迭代相关变量
# 优化点 31（IR 分析）允许跨多个 Phase 4 轮次重复命中；其他优化点（1-30）单轮即过。
# ir_max_iterations 与 max_opt_iterations 独立计数，互不扣减。
ir_iteration = 0
ir_max_iterations = 20                              # IR 专属迭代上限
last_optimization_point = None                      # 上一轮命中的优化点编号
ir_has_more_suggestions = true                      # latency-optimizer 返回：IR 分析是否还能给出新建议
current_iter_dir = ""                               # 本轮产物目录（普通轮 opt_iter_{n} / IR 轮 opt_iter_{n}_ir_{k} / simulator 轮 opt_iter_{n}）

# simulator 采集驱动相关变量
# latency-optimizer 优化耗尽（普通点 1-30 + IR 点 31 均耗尽）且仍未达 target 时，转入 simulator 采集优化。
simulator_attempted = false                         # triton-simulator-optimizer 是否已被调用（4.6 退出前置门检查项）

```

### 4.0 Phase 4 入口硬断言（强制）

在执行 4.1 之前，必须打开 `{工作目录}/output/iter_{phase3_last_iter}/verify/verify_result.json`
读取数值字段，确认 `passed_cases == total_cases > 0`。

- 断言通过 → 保留 3.2c 的全部 `--baseline` 参数，执行 `check_launch_path.py --op-dir {工作目录} --phase fusion --baseline dev/multi_kernel_baseline.py --fused-epilogue dev/fused_epilogue.py --baseline-verify output/iter_{phase3_last_iter}/verify/verify_result.json`，核对完整精度结果与所测基线源码哈希（`single_launch_required=true` 时强制）：PASS 才进入 4.1；FAIL 记 `delivery_path_violation`，C 类终止，不得调用 benchmark。
- 断言失败 → **C 类终止整个任务**。此时意味着 Phase 3 的闸门被违反但流程仍走到了
  Phase 4，这是流程级 bug，禁止继续优化也禁止退回 Phase 3（退回只会再次误判）。
  写 summary.json：
  ```json
  {
    "success": false,
    "gen_iterations": <...>,
    "failure_phase": "phase3_gate_violation",
    "failure_reason": "Phase 3 verify_result.json passed_cases(<x>) < total_cases(<y>)，但流程已进入 Phase 4",
    "last_error": "<failures 列表摘要>"
  }
  ```

### 迭代循环

```

while opt_iteration < max_opt_iterations:
4.1 代码分析 + 优化策略 + 代码重写
4.2 精度验证（基线复用 + 优化侧单次执行）
4.3 性能测试（基线复用 + 优化侧单次执行）
4.4 结果判定
4.5 分析决策（验证失败时）
4.6 终局判定 target_speedup = <从 config.json 读取> # 目标几何平均加速比⚠️重要指标

```

---

### 4.0b MFU 基线测定（Phase 4 开始时执行一次，强制；仅 metric_mode==mfu）

`speedup` 模式跳过本节，直接进入迭代循环。

**执行方式**：调用 `triton-mfu-analyzer` skill（脚本参数、六步流程、五道闸细节以该 skill 的 SKILL.md 与 `$KB_ROOT/ops/triton/guides/tooling/` 参考为准，不在本文档重复）。本节只规定编排层的裁剪差异与判定门。

1. **目录适配**：prepare_op_dir 把 `{工作目录}/output/iter_{phase3_last_iter}/` 下的 ref / impl / cases 落为 `model.py` / `model_new_ascendc.py` / 用例。
2. **(case, 倍率) 极限搜索**：max_shape_probe 五道闸选出候选排序 → `mfu_grid.json`；取极限 case 写入 `extreme_case.jsonl` + `mfu_extreme_case`（case 号、倍率、shape）。
3. **flops.py 编写 + 自检**：flops_generator 初稿 → 人工 review → `check_flops.py` 自检通过（tracer 对拍比值 ∈ [0.5,2]）→ `flops_checked = true`，**全 Phase 4 冻结禁止再改**；修复重试最多 2 次，仍失败 → 写 `failure_phase: "mfu_baseline"` 的 summary.json 终止。
4. **峰值标定**：peak_calib 按 dtype 出 `peak.json`（冻结）。
5. **基线测定**：mfu_decompose 对 Phase 3 代码在极限 case 上测 `baseline_mfu`；写 `mfu_baseline_log.md`。

**结构性失败处理**（输出 shape 不符 / NaN 结构性错位等"少算工作"证据，典型形态：实现把算子宽度硬编码，放大 shape 上静默截断 K/N）：该 case 的 MFU 数字作废，禁止作为 baseline。回到 `mfu_grid.json` 候选排序，用 `check_scaled_point.py` 逐点校验，取**下一个通过正确性校验的点**重选极限 case（更新 `extreme_case.jsonl` / `mfu_extreme_case`，在 `mfu_baseline_log.md` 标注重选原因）后重测；全部 s>1 点非法 → 落回 s=1 原始宽度最优点。

### 4.1 代码分析 + 优化策略 + 代码重写

**调用 Skill**：`triton-latency-optimizer`

⚠️ 必须实际发起 Skill 调用（与 3.1 调用 `triton-op-coding` 完全同一方式）。**禁止**改为 Read 其 `SKILL.md` 后自行内联改写代码——那样 skill 主流程的终止步骤（autotune / Block Size Scaling）不会被执行。本轮无 `Skill(triton-latency-optimizer)` 调用即视为 4.1 未执行，不得进入 4.2。

**输入参数**：

- `baseline_code`（或上一轮优化后的代码）
- `opt_iteration`
- `task_desc` / `arch` / `user_requirements`（按需传入）
- **`scan_from = cursor`**（必传）
- **`exclude_points = excluded ∪ banned_points`**（必传）

**返回处理（扫描完整性由编排器推导，不依赖 skill 自报）**：

- skill 返回 `hit_optimization_point = P`：可确定 `[cursor, P-1]` 区间**均未命中**，无需 skill 逐条上报。
- skill 返回 `None`：可确定 `[cursor, 31]` 均未命中。
  - 若 `cursor == 1` → **`scan_complete = true`**，进入 **4.5.T 终止步骤**。
  - 若 `cursor > 1` → 置 `cursor = 1` 后 continue，从头再走一趟确认（代码可能已变更）。

**产物**：

- `{工作目录}/output/{current_iter_dir}/optimized_code.py`

**分支**：

> latency-optimizer 的返回信息中**必须包含字段 `ir_has_more_suggestions: bool`**（IR 分析器是否还能给出新优化建议，仅当本轮命中点为 32（IR 分析）时有意义，其他轮次置 `false`）。Phase 4 据此判断是否继续 IR 多轮迭代。

- **存在普通优化点（1-30）命中** → 走原流程重写代码，本轮产物目录 `current_iter_dir = opt_iter_{opt_iteration}`，`last_optimization_point = <命中点编号>`
- **triton-latency-optimizer 报告无更多普通优化点**：
  - 若以下任一条件满足，**不终止**，要求 latency-optimizer 继续尝试对应优化点（这些仍属普通轮）：
    - `total_cases > 1` 且 `speedup_vs_torch < 0.5`：普通任务强制尝试 kernel 分裂（优化点 17）。单 launch 任务可用分裂版本诊断性能，交付仍遵循 launch 契约
    - `speedup_vs_torch < target_speedup` 且 `opt_iteration < 3`：
      要求重新扫描，重点检查当前算子类别对应的高频命中点
      （见 `/home/jianzhnie/llmtuner/llm/Ascend-Kernel/.agents/skills/triton-latency-optimizer/references/Index.md` 的"算子类别与高频优化点"表）
  - **IR 多轮迭代分支**（普通优化点耗尽时）：
    - 若 `ir_has_more_suggestions == true` 且 `ir_iteration < ir_max_iterations`：
      - **不终止**，强制走 IR 子流程（优化点 31），重新提取 `last_pass.mlir` 并分析
      - `ir_iteration++`，`last_optimization_point = 31`
      - 本轮产物目录 `current_iter_dir = opt_iter_{opt_iteration}_ir_{ir_iteration}`（避免与普通轮目录冲突）
    - 否则（`ir_has_more_suggestions == false` 或 `ir_iteration >= ir_max_iterations`，即 latency-optimizer 优化已耗尽）：
      - 若 `optimized_speedup >= target_speedup`（target_reached）→ 可进入 **4.6 终局判定**
      - 若 `optimized_speedup < target_speedup` → **强制转入下方 simulator 采集驱动分支**，禁止直接 4.6

- **simulator 采集驱动分支（latency-optimizer 优化耗尽且 `optimized_speedup < target_speedup` 时触发）**：
  - 调用 `triton-simulator-optimizer` skill（独立 skill，**只采集 + 诊断**：msprof 采集 → 解析 pipe 占比 → 产出诊断报告）。skill 不自带优化技术、不产出代码——优化技术 owner 唯一是 `triton-latency-optimizer`。
  - ⚠️ 在拿到 simulator 采集证据（`MMAD` 占比 > 50%）前，**严禁**下"dot 是硬件瓶颈/不可优化"结论
  - 诊断报告内容：瓶颈类型 + 热源码行 + **修复方向 = `triton-latency-optimizer` 优化点编号**（Cube 空等→18/20、标量降级→6/5/16、访存→7/20/10、barrier→18）；`MMAD` > 50% 时报告"无对应优化点（真·硬件极限）"。
  - `simulator_attempted = true`（进入本分支即置位，无论诊断是否给出修复方向）。
  - **修复落地（交 latency-optimizer，不在 simulator-optimizer 内改代码）**：编排器带诊断报告回到 4.1 调 `triton-latency-optimizer`，将诊断指向的优化点作为**强制命中点**传入（覆盖其静态命中判断），latency-optimizer 据此加载对应优化点参考文档产出代码。
  - latency-optimizer 产出的代码走 4.2/4.3 验证；本轮产物目录 `current_iter_dir = opt_iter_{opt_iteration}`（`opt_iteration` 正常自增）。有提升则 `opt_iteration++` 回 4.1；无提升则由 simulator-optimizer 重采确认瓶颈是否转移。
  - 诊断报告"无对应优化点"（`MMAD` 实测 > 50% 且增大 tile / bf16 化均不可行）→ 进入 **4.6 终局判定**。

**Checklist 检查（强制）**：

- 读取 KB 卡 `$KB_ROOT/ops/triton/optimizations/operator_optimization/debug_checklist.md`，获取代码规范
- 验证 `optimized_code.py` 是否满足所有规范
- 不满足 → 修改代码直至满足，然后重新检查
- 满足 → 复制 `optimized_code.py` → `{工作目录}/output/optimized_code.py`，进入 **4.2**

---

### 4.2 精度验证（基线复用 + 优化侧单次执行）

**调用 Skill**：`triton-op-verifier` (`verify.py`)

**产物目录**：`{工作目录}/output/{current_iter_dir}/verify/`

> `current_iter_dir` 由 4.1 决定：普通轮 / simulator 轮为 `opt_iter_{opt_iteration}`，IR 轮为 `opt_iter_{opt_iteration}_ir_{ir_iteration}`。下文 4.2/4.3/4.4/4.5 中所有 `opt_iter_{opt_iteration}` 路径均以 `{current_iter_dir}` 为准。

- `{op_name}_torch.py`（PyTorch 参考）
- `{op_name}_triton_baseline.py`（Phase 3 基线，保留以便复盘）
- `{op_name}_triton_optimized.py`（优化后）

**基线侧**：

- 直接复制 Phase 3 的校验结果，不再重跑：
  ```bash
  cp {工作目录}/output/iter_{phase3_last_iter}/verify/verify_result.json \
     {工作目录}/output/{current_iter_dir}/verify/verify_result_baseline.json
  ```

````

- ⚠️ 基线代码等于 Phase 3 产出的 `generated_code.py`，Phase 3.3 已严格校验 `passed == total`。
  `verify_result_baseline.json` 原样复制即可。

**优化侧**：

- 运行 `verify.py --triton_impl_name triton_optimized`
- 产物：`verify_result_optimized.json`

**判定**：

- **optimized 全过**（`passed_cases == total_cases > 0`）→ 进入 **4.3 性能测试**
- **optimized 未全过** → 跳到 **4.5（A 类）**，读取 `verify_result_optimized.json` 的 `failures` 供优化器分析

---

### 4.3.A 性能测试——speedup 模式（基线复用 + 优化侧单次执行）

**前置断言（强制）**：

- 进入本步骤前重新读取 `verify_result_optimized.json`，确认 `passed_cases == total_cases > 0`。
- 任何不符立即跳到 **4.5（A 类）**，不得调用 `benchmark.py`，也不得以 `--verify_not_required` 绕过。
- baseline 侧无需校验：`verify_result_baseline.json` 来自 Phase 3，已在 4.0 断言中确保全过。

**L1 兜底**：

- `benchmark.py` 默认开启 verify 闸门。若当前会话误判越过断言，`benchmark.py` 会以 **exit 2** 拒绝。
- **处理方式**：
  - 视为等价于 4.2 optimized verify 失败
  - 重新读 `verify_result_optimized.json` 取 `failures` 汇总成错误信息
  - 在 `{current_iter_dir}/log.md` 标注 "L1 兜底触发：当前会话越过 4.3 断言"
  - → 跳到 **4.5（A 类）**

**调用 Skill**：`triton-op-verifier` (`benchmark.py`)，仅测试优化侧

**基线侧**：

- 直接复制 Phase 3 的性能结果，不再重跑：
  ```bash
  cp {工作目录}/output/iter_{phase3_last_iter}/perf_result.json \
     {工作目录}/output/{current_iter_dir}/baseline_perf_result.json
  ```
- ⚠️ 基线代码与 Phase 3 `generated_code.py` 完全一致，已在 Phase 3.5 完成 benchmark。
  `perf_result.json` 原样复制即可；下游判定仅依赖 `speedup_vs_torch`。

  **GPU Kernel 模式**：优化侧 benchmark 仍需附加 `--skip_framework --framework_latency_ms <gpu_reference_ms>`，其中 `gpu_reference_ms` 从 `vllm_gpu_perf.csv` 读取并转换为毫秒。非 GPU 模式保持原样。基线侧因为是复制 Phase 3 结果，天然继承 Phase 3 时的参数配置，无需额外处理。

**优化侧**：

- 运行 `benchmark.py --triton_impl_name triton_optimized [--skip_framework ...]`
- 产物：`optimized_perf_result.json`

**目标策略与加速比判定**：

Phase 3 基线及每轮 Phase 4 性能结果都调用本插件 `.cannbot/plugins/triton-op-generator/workflows/evaluate_performance.py --perf-result <JSON> --target-speedup <项目目标> --target-policy <项目策略>`。缺失、失败、非有限或非正数的必测用例不能被几何平均丢弃后宣布达标。

以下控制流中的 `baseline_speedup`、`optimized_speedup`、`best_speedup` 统一使用该脚本的 `decision_metric`；`geometric_mean` 时为几何平均，`each_required_case` 时为最小用例加速比。原始 benchmark 的 `speedup_vs_torch` 仍保持几何平均用于展示；summary 同时记录 `target_policy`、`minimum_case_speedup` 与全部逐例结果。所有 target_reached、选优和终止判断采用同一策略，禁止在其他阶段退回只读几何平均。

**几何平均统计（仅默认策略用作决策）**：

- 从 `perf_result.json` 读取 `speedup_vs_torch`（各通过 shape 加速比的几何平均，异常 shape 不计入）。
- 直接对比 Phase 3 与 Phase 4 的几何平均：
  ```
  baseline_speedup  = baseline_decision["decision_metric"]
  optimized_speedup = optimized_decision["decision_metric"]
  ```
- 策略 A 下 4.2 已保证 optimized 侧 `passed == total`，baseline 同样 `passed == total`，集合相同可直接对比。
- 若出现集合不一致（兼容路径），直接判优化失败，不写入比较数值。

  策略 A 下 4.2 已保证 optimized 侧 passed == total，baseline 来自 Phase 3 同样 passed == total，
  集合相同，可直接对比。若出现集合不一致（兼容路径），应直接判优化失败，不写入比较数值。

  ── 4.4 结果判定 ──────────────────────────────────
  **统一判定量（按 metric_mode 取义，本节与 4.6 一律用别名）**：
  下文 `optimized_metric` / `best_metric` / `baseline_metric` / `target_metric` 分别为——
    speedup 模式: optimized_speedup / best_speedup / baseline_speedup / target_speedup
    mfu 模式:     optimized_mfu（mfu_decompose.json 的 mfu_achievable_pct）/ best_mfu / baseline_mfu / target_mfu
  本节所有 `optimized_speedup > baseline_speedup` 判断在 mfu 模式下即 `optimized_mfu > baseline_mfu`。
  **前置检查**：
  - 若 `{current_iter_dir}/optimized_perf_result.json` 不存在或读取失败
    （通常意味着 4.3 被 L1 拒绝、benchmark 未实际产出 JSON），跳过本步骤直接
    进入 4.5（A 类分析），不得写入任何 speedup 数值。
  - 若 `baseline_speedup` 或 `optimized_speedup` 任一为 `null`（全部 shape 异常，
    无几何平均可算），直接判定为优化失败（拒绝优化），跳到 4.5 A 类分析。

  单 launch 任务须单独保留精度全过且运行时 launch 合规的最佳候选及其验收证据。首个合规候选即使慢于多 kernel 基线也纳入交付候选。后续在合规候选之间按项目性能策略选优。

  optimized_speedup > baseline_speedup:
  → 优化成功（几何平均加速比有提升）
  → 更新 best_code / best_speedup，并一起记录该代码哈希及对应的 best_verify_result / best_perf_result 路径
  → improvement_made = true
  → `no_improve_streak = 0`
  → **代码已变更**：`code_version += 1`；`excluded = []`；`cursor = 1`
    （此前判定"未命中"的点在新代码下可能重新命中，必须允许重扫——见场景 3）
  → 普通轮 / simulator 轮：opt_iteration++；IR 轮：ir_iteration 已在 4.1 自增（不再重复）
  → continue

  否则（含相等）:
  → 视为无提升，回退到本轮之前的 best_code
  → `no_improve_streak += 1`
  → **无效命中防护（场景 2）**：设本轮命中点为 P
    - `excluded += [P]`（**仅本 code_version 有效**，代码变更后自动解除）
    - **`cursor = P + 1`**（游标强制前进，杜绝原地重复命中）
    - `fail_count[P] += 1`；**达到 3 次（跨 3 个不同 code_version）→ `banned_points += [P]` 永久禁用**，
      并在 `{current_iter_dir}/log.md` 标注"无效重复命中"

  ⚠️ **终止性保证**：每轮迭代要么 `cursor` 前进（上限 29），要么 `code_version` 递增
  （递增需要真实性能提升，而 speedup 单调有界），因此循环必然收敛。
  → 普通轮 / simulator 轮：opt_iteration++；IR 轮：ir_iteration 已在 4.1 自增（不再重复）
  → **IR 轮不因 improvement_made == false break**：仍 continue，让下一轮 4.1 重新评估 IR 是否还能继续
  → 普通轮 / simulator 轮：continue

  ⚠️ `continue` 一律回到 4.1；退出仅由 4.6 退出前置门判定，`improvement_made` 不是退出触发器。

  ── 4.5 分析决策 (验证失败时) ─────────────────────
  A 类 (优化引入逻辑错误) → 回退，调整策略，普通轮 / simulator 轮 opt_iteration++（IR 轮 ir_iteration 已在 4.1 自增），continue
  B 类 (环境错误，含 NPU 不可用、benchmark/msprof 崩溃、triton-mfu-analyzer skill 缺失、metric_mode 无法判定) → 终止
  C 类 (无法继续) → 终止

  普通轮 / simulator 轮：opt_iteration++；IR 轮：ir_iteration 已在 4.1 自增
  continue

  ── 4.5.T Block Size 候选扫描（命中优化点 33 后触发）────────
  **进入条件**：本轮 `hit_optimization_point == 33`（skill 已真实加载
  `references/block_size_scaling.md` 并产出候选阶梯计划）。
  ⚠️ 本阶段**不消耗** `max_opt_iterations` 预算。

  skill 已应用计划中的第一个候选，本阶段负责跑完其余候选：
  ```
  for cand in plan.向上候选:            # ladder ×2, ×4 … 至任一档 > 65536
      改写 BLOCK → 4.2 verify → 失败则停止向上方向
                 → 4.3 benchmark → 记录 (cand, speedup)
  for cand in plan.向下候选:            # ladder ÷2，至少一档
      同上，失败则停止向下方向
  取实测 latency 最低者作为本轮结果，交 4.4 判定
  ```
  产物目录 `opt_iter_{n}_bs_{BLOCK}`；每个候选的 (BLOCK, verify, speedup) 写入 report.md。

  ── 4.6 终局判定 ──────────────────────────────────
  ⚠️ **退出前置门（强制，不满足禁止 break）**

  **前提**：`scan_complete == true`（由编排器按 4.1 的推导规则判定：从 `cursor=1` 走完
  一整趟仍无命中）。
  ⚠️ `scan_complete` 是编排器自己算出来的，**不采信 skill 自称"已扫完"**。

  满足该前提后，4.6 仅在以下任一条件满足时可进入：
  - (a) `opt_iteration >= max_opt_iterations`（全局兜底）；**或**
  - (b) latency-optimizer 优化耗尽（普通点 1-30 + IR 点 31 均耗尽）**且** 满足以下之一：
    - `target_reached == true`（`optimized_speedup >= target_speedup`）；**或**
    - `simulator_attempted == true` 且 `triton-simulator-optimizer` 已确认无更多 simulator 采集驱动改进
      （`MMAD` 实测 > 50% 且增大 tile / bf16 化均不可行）。

  **任何其他情况——尤其 `optimized_speedup < target_speedup` 且 `simulator_attempted == false`——
  禁止进 4.6**：必须回到 **4.1**；若 latency-optimizer 已耗尽，强制转入 4.1 的 **simulator 采集驱动分支**
  （不得直接 4.6）。`improvement_made == true` 不构成退出条件。

  通过退出前置门后，break，进入 Phase 5；最终代码始终为按项目 target_policy
  选取的 best_code，不能取最后一轮 optimized_code.py。单 launch 任务以已验证的合规候选优先，性能只用于同等交付资格下的排序。
  improvement_made 仅描述是否曾有提升，不重新选择文件；若没有候选优于 Phase 3，
  普通任务的 best_code 保持为已验证的 Phase 3 baseline_code。单 launch 任务按 Phase 5 的交付条件选择。

````

### 4.3.B MFU 测定——mfu 模式（固定极限 case，每轮执行）

进入条件：`metric_mode == "mfu"`。**前置断言（强制）**：进入前重新读取 `verify_result_optimized.json`，确认 `passed_cases == total_cases > 0`（4.2 优化侧全 case 闸）；另外还必须通过 4.2 的「MFU 极限 case 精度验证」闸（当前轮 `optimized_code.py` 在 `extreme_case.jsonl` 的极限 case 上 `passed == total == 1`）。

**执行方式**：调用 `triton-mfu-analyzer` skill 对固定极限 case 测定 MFU（采集/拆解的脚本参数以该 skill 的 SKILL.md 为准）。**禁止在本步骤调用 benchmark.py**。编排层传入的裁剪约束：

- 工作目录 `{工作目录}/output/{current_iter_dir}/mfu/{op_name}/`：ref = torch 参考，**cases = 4.0b 固定的 `extreme_case.jsonl`（单 case）**，impl = 当轮 `optimized_code.py`。
- **复用 4.0b 冻结产物**：flops.py（`flops_checked==true` 后禁止重写）、peak.json——分子与峰值变了 MFU 不可比。
- **本轮指标 `optimized_mfu` = `mfu_decompose.json` 中该 case 的 `mfu_achievable_pct`**（dtype 修正实测峰值口径，与 `target_mfu` 同口径，作 4.4 判定与 4.6 退出门的唯一数值）。

**基线可比性**：`baseline_mfu` 由 4.0b Step 5 用**同一脚本链 + 同一份 peak.json / flops.py / extreme_case.jsonl** 对 Phase 3 代码测出，口径一致可直接对比。

### Phase 4 终局处理

- 先筛选精度全过且符合交付契约的候选，再按项目 target_policy 选取 best_code（普通任务可选 Phase 3 基线）；最终交付复制 best_code，不得默认取最后一轮 optimized_code.py。交付前对该精确文件重新跑完整精度门并绑定代码哈希，性能数据必须对应同一文件和用例集合。若尚未达到目标，报告实际差距并继续适用的优化分支，不能把某轮有所改善等同于任务达成。
- 优化分支未改善或失败时仍保留此前已验证且符合交付契约的 best_code。普通任务在没有候选优于 Phase 3 时保留 Phase 3 的 generated_code.py。
- 两种情况都进入 Phase 5

---

## Phase 5: 输出报告

**选择最终代码**：

- 按精度正确性、交付契约、性能目标的顺序选取 `best_code`。`single_launch_required=true` 时，在精度全过且满足运行时 launch 契约的候选中按项目 target_policy 选优。未达到性能目标时仍交付该候选，记录 `target_reached=false` 及实测差距。Phase 4 取证后仍无精度全过且满足 launch 契约的候选时才选多 kernel 回退。保留所选文件的代码哈希。
- 对该精确文件重跑完整精度门，将结果记录为 `best_verify_result`；`best_perf_result` 必须绑定同一代码哈希与用例集合，不能改用最后一轮或仅 Phase 3 的结果。

复制 `best_code` 到 `{工作目录}/{op_name}_generated.py`，核对复制前后 SHA256 一致。

**交付路径终检（强制，`single_launch_required=true` 时）**：复制后按 sketch 声明的阶段文件及实际交付文件执行：

```bash
python3 /home/jianzhnie/llmtuner/llm/Ascend-Kernel/.agents/skills/triton-op-verifier/scripts/check_launch_path.py --op-dir {工作目录} \
  --phase final --baseline dev/multi_kernel_baseline.py --baseline-verify output/iter_{phase3_last_iter}/verify/verify_result.json \
  --fused-epilogue dev/fused_epilogue.py --final-code {op_name}_generated.py
```

`pass_final_shape` 仅确认静态交付形态。以同一 SHA256 绑定逐 case 的 profiler 计算 kernel launch 计数、完整精度结果和端到端性能结果；每 case 恰好一次计算 kernel launch 且全部必测用例精度通过，即可记录单 launch 交付。以交付文件的实测性能写入 `target_reached`，并在报告中列出未达到的性能指标。经过 Phase 4 取证的多 kernel 回退在终检命令加 `--fallback`，将 exit 2 / `contract_conflict` 和回退性能单独写入报告；缺阶段证据仍记 `delivery_path_violation`。

**写入 `{工作目录}/report.md`**：

- 基本信息：arch、工作目录
- 生成结果：迭代次数、最终版本来源
- **目标加速比**：target_speedup = <从 config.json 读取>，是否达到（target_reached）
- **实际最佳加速比**：best_speedup（保留 4 位小数）
- **Shape 通过率（以 verify 为准）**：`passed_cases / total_cases` 必须从
  最终 `best_code` 精确哈希绑定的 `best_verify_result` 读取。
  ⚠️ **禁止**从 `perf_result.json` 取 passed_cases —— 后者是"benchmark exec 成功数"
  （进程未崩溃即算 pass），与"精度通过数"语义不同；精度错的 kernel 仍可能 benchmark 成功。
- **GPU 参考性能**（仅在 GPU Kernel 模式下且找到 `gpu_perf_csv` 时显示）：
  - GPU 参考延迟
  - Ascend Triton 延迟
  - Ascend/GPU 倍数
- 性能数据：**延时加权加速比**（保留 4 位小数）、总延时、平均延迟
- 性能明细：以 `best_verify_result` 的逐 shape 结果为基准列出 **status**；通过的 shape 再
  从同一 `best_code` 哈希和用例集合绑定的 `best_perf_result` 的
  `per_shape_results` 里取该 shape 的 framework / implementation / speedup（保留 4 位小数）；
  失败 shape 在表格中以 `status=fail` 行展示并附 `error_type`，不填延时。
- 代码路径：`{op_name}_generated.py`

**写入 `{工作目录}/summary.json`**：

**注意**：多 Shape 场景下，`summary.json` 的 `perf_data` 应为 **汇总的平均指标**，包含 `total_cases` 和 `per_shape_results`。批量评测脚本（如 `run_benchmark_triton.sh`）会通过读取 `summary.json` 来生成 `batch_report.md`，因此必须确保多 Shape 数据正确写入，且**原有字段完整保留**。

**字段取值口径（强制）**：

- `perf_data.passed_cases` / `failed_cases` / `total_cases` 必须从
  **最终 `best_code` 精确哈希绑定的 `best_verify_result`** 读取（精度通过数）
- 延时类字段（`avg_latency_ms` / `speedup_vs_torch` / `speedup_vs_baseline`）
  从同一 `best_code` 哈希与用例集合绑定的 `best_perf_result` 读取
- 异常索引字段（`nan_indices` / `inf_indices` / `zero_indices` / `negative_indices` / `none_indices`）
  从该 `best_perf_result` 同名字段透传
- `per_shape_results[].status` 以 verify 为准；`speedup_vs_torch` 等延时字段仅对 verify 通过的 shape 填充
- ⚠️ **禁止**直接把 perf_result.json 顶层 passed_cases 复制到 summary —— perf 的 pass 仅代表 benchmark 进程未崩溃，与精度无关

成功时标准格式：

```json
{
  "success": true,
  "gen_iterations": 2,
  "opt_iterations": 1,
  "optimized": true,
  "metric_mode": "speedup",
  "target_speedup": 2.0,
  "target_reached": true,
  "best_speedup": 2.15,
  "perf_method": "profiler",
  "skill_path": ".claude/skills/triton-op-verifier",
  "perf_data": {
    "avg_latency_ms": 0.5678,
    "speedup_vs_torch": 2.1746,
    "speedup_vs_baseline": 1.35,
    "total_cases": 5,
    "passed_cases": 5,
    "failed_cases": 0,
    "nan_indices": [],
    "inf_indices": [],
    "zero_indices": [],
    "negative_indices": [],
    "none_indices": [],
    "per_shape_results": [
      {
        "case_idx": 1,
        "status": "pass",
        "shape_desc": "...",
        "speedup_vs_torch": 1.82
      },
      {
        "case_idx": 2,
        "status": "pass",
        "shape_desc": "...",
        "speedup_vs_torch": 2.15
      },
      {
        "case_idx": 3,
        "status": "pass",
        "shape_desc": "...",
        "speedup_vs_torch": 2.31
      }
    ]
  }
}
```

**字段说明**：

- `metric_mode`: 本任务的优化指标模式（`speedup` / `mfu`），透传自 `{工作目录}/metric_mode.txt`，决定 4.6/5 的目标与达标判据口径
- `target_speedup`: 按 `target_policy` 解释的目标加速比，读取自 `config.json` 的 `target_speedup` 字段（`metric_mode==speedup` 时生效）
- `target_mfu`: 目标 MFU（%），读取自 `config.json` 的 `target_mfu` 字段；口径为 dtype 修正实测峰值（`mfu_decompose.json` 的 `mfu_achievable_pct`）(`metric_mode==mfu` 时生效)
- `target_reached`: 最终交付文件是否达到全部适用性能目标。speedup 模式使用 evaluate_performance.py 的 target_reached 及用户指定的逐例性能下限。mfu 模式比较最终 MFU 与 target_mfu。
- `best_speedup`: 最终交付文件的几何平均加速比（speedup 模式）
- `best_mfu`: 最终交付文件的 MFU（%）（mfu_decompose 的 mfu_achievable_pct，mfu 模式）
- `baseline_mfu`: 4.0b 测定的基线 MFU（%）（mfu 模式，用于评估优化幅度）
- `speedup_vs_torch`: **几何平均**聚合 = `(∏ s_i)^(1/n)`（仅对通过且 `s_i` 为有限正数的 shape）；全部异常时为 `null`
- `speedup_vs_baseline`: Phase 4 时 = `optimized.speedup_vs_torch / baseline.speedup_vs_torch`（两个几何平均之比）
- `passed_cases` / `failed_cases`: 多 shape 时的通过 / 失败计数（策略 A 成功时应为 total / 0）
- `*_indices`: 五类异常 `s_i` 的 case_idx 列表，无异常时为 `[]`

**GPU Kernel 模式扩展格式**（向后兼容）：

```json
{
  "success": true,
  "gen_iterations": 1,
  "opt_iterations": 2,
  "optimized": false,
  "perf_method": "profiler",
  "skill_path": ".claude/skills/triton-op-verifier",
  "gpu_mode": true,
  "perf_data": {
    "avg_latency_ms": 0.42,
    "speedup_vs_torch": 0.37,
    "gpu_reference_ms": 0.002072,
    "ascend_vs_gpu_ratio": 202.7,
    "total_cases": 1,
    "per_shape_results": [
      {
        "shape": [128, 16, 128],
        "speedup_vs_torch": 0.37,
        "gpu_reference_ms": 0.002072,
        "ascend_vs_gpu_ratio": 202.7
      }
    ]
  }
}
```

**字段说明**：

- `gpu_mode`: `true` 表示本次任务源自 GPU Kernel 输入模式
- `perf_data.gpu_reference_ms`: 从 `gpu_perf.csv` 读取的 GPU 参考延迟（毫秒）
- `perf_data.ascend_vs_gpu_ratio`: Ascend Triton 延迟 / GPU 延迟 的倍数
- `per_shape_results` 中的每个元素也包含 `gpu_reference_ms` 和 `ascend_vs_gpu_ratio`
- **所有原有字段必须完整保留**，确保批量评测脚本不受破坏

Phase 3 失败时：

```json
{
  "success": false,
  "gen_iterations": 5,
  "failure_phase": "generation",
  "failure_reason": "达到最大迭代次数",
  "last_error": "..."
}
```

Phase 4 入口断言失败（Phase 3 闸门被违反）：

```json
{
  "success": false,
  "gen_iterations": 3,
  "failure_phase": "phase3_gate_violation",
  "failure_reason": "Phase 3 verify_result.json passed_cases(45) < total_cases(50)，但流程已进入 Phase 4",
  "last_error": "<failures 列表摘要>"
}
```

Phase 4 有提升但未达目标时：

```json
{
  "success": true,
  "gen_iterations": 2,
  "opt_iterations": 10,
  "optimized": true,
  "target_speedup": 2.0,
  "target_reached": false,
  "best_speedup": 0.65,
  "perf_method": "profiler",
  "skill_path": ".claude/skills/triton-op-verifier",
  "perf_data": {
    "avg_latency_ms": 0.8,
    "speedup_vs_torch": 1.5
  }
}
```

Phase 4 没有任何候选优于 Phase 3 时（best_code 仍为 Phase 3 已验证代码；若曾有更优候选，后续失败不能改选回 Phase 3）：

```json
{
  "success": true,
  "gen_iterations": 2,
  "opt_iterations": 10,
  "optimized": false,
  "target_speedup": 2.0,
  "target_reached": false,
  "best_speedup": 0.0,
  "perf_data": {
    "avg_latency_ms": 0.8,
    "speedup_vs_torch": 1.5
  }
}
```

## Phase 6: 会话导出（session.jsonl + session.md）

**必须在 Phase 5 完成后执行**，将当前 Claude Code 会话归档到工作目录，便于复盘。放在最后是为了最大化 jsonl 完整性——仍会缺失本步骤之后的极少量消息，可接受。

会话导出依据实际宿主。Claude 可读取当前用户的 `$HOME/.claude/projects/`；Codex 等宿主无法取得原始会话时，保存真实工具输出与 `type: codex_phase_event` 的结构化阶段记录，并明确标注为执行追踪，禁止伪造 Claude 原始消息。

并行批量执行（`run_benchmark_triton.sh --npu-list`）下，多个子进程可能共用同一个 Claude projects 目录，**必须用工作目录路径精确过滤**，禁止用时间排序（`ls -t | head -1` 会错拿到其它并发子进程的 jsonl）。

```bash
# 用工作目录绝对路径作为唯一标记定位自己的 session jsonl
MY_JSONL=$(grep -l "{工作目录}" "$HOME"/.claude/projects/*/*.jsonl 2>/dev/null | head -1)
if [ -n "$MY_JSONL" ]; then
  cp "$MY_JSONL" {工作目录}/session.jsonl
  python3 .cannbot/plugins/triton-op-generator/workflows/render_session.py \
    {工作目录}/session.jsonl {工作目录}/session.md 2>&1 || \
    echo "WARN: session render failed (non-fatal)"
else
  echo "WARN: session jsonl not located (non-fatal)"
fi
```

⚠️ 渲染失败 / 定位失败均不阻塞任务，仅告警。

---

## 工作目录结构

```
${pwd}/triton_ascend_output/op_{op_name}_{timestamp}_{rid}/
├── {op_name}.py                          # Phase 1: 算子任务描述
├── {op_name}.json                        # Phase 1: 多 case 模式专属（与 .py 同名同目录）
├── sketch.txt                            # Phase 2: 算法草图
├── output/
│   ├── generated_code.py                 # Phase 3 最终通过验证的代码（副本）
│   ├── perf_result.json                  # Phase 3 最终性能报告（副本）
│   ├── optimized_code.py                 # Phase 4 最终优化代码（副本，成功时）
│   ├── iter_0/                           # Phase 3 第 0 轮
│   │   ├── generated_code.py
│   │   ├── verify/
│   │   │   ├── {op_name}_torch.py
│   │   │   ├── {op_name}_triton_ascend_impl.py
│   │   │   └── verify_result.json         # 各 shape 通过 / 失败统计，失败清单
│   │   ├── perf_result.json
│   │   └── log.md
│   ├── iter_1/                           # Phase 3 第 1 轮（如有）
│   │   └── ...
│   ├── opt_iter_0/                       # Phase 4 第 0 轮（普通轮 / simulator 轮）
│   │   ├── optimized_code.py
│   │   ├── verify/
│   │   │   ├── {op_name}_torch.py
│   │   │   ├── {op_name}_triton_baseline.py
│   │   │   ├── {op_name}_triton_optimized.py
│   │   │   ├── verify_result_baseline.json   # 复制自 iter_{phase3_last_iter}/verify/verify_result.json
│   │   │   └── verify_result_optimized.json  # 本轮 verify.py 实际产出
│   │   ├── baseline_perf_result.json         # 复制自 iter_{phase3_last_iter}/perf_result.json
│   │   ├── optimized_perf_result.json        # 本轮 benchmark.py 实际产出
│   │   └── log.md
│   └── opt_iter_1/                       # Phase 4 第 1 轮（如有）
│       └── ...
├── {op_name}_generated.py                # Phase 5: 最终代码
├── summary.json                          # 执行摘要
└── report.md                             # 最终报告
├── session.jsonl                         # Phase 6: 当前 Claude Code 会话原始记录
└── session.md                            # Phase 6: 会话 Markdown 渲染（渲染失败时可能缺失）
```

---

## 错误处理

| 阶段             | 错误                      | 处理                                                                                                     |
| ---------------- | ------------------------- | -------------------------------------------------------------------------------------------------------- |
| Phase 1 (模式 A) | 任务文件验证失败          | 修复重试（最多 2 次）；多 case 模式下禁止"降级为单 case"绕过                                             |
| Phase 1 (模式 B) | `.pt` 文件不存在          | 报错终止，提示用户上传同名 `.pt`                                                                         |
| Phase 1 (模式 B) | `Model` 翻译验证失败      | 修复重试（最多 2 次）                                                                                    |
| Phase 1          | freeze_baseline.py exit 1 | 锚文件已存在，拒绝重写。审计为何二次 freeze；若确需重 freeze，人工删除锚文件后重跑                        |
| Phase 1          | freeze_baseline.py exit 2 | `{op_name}.py` 不存在，Phase 1 落盘步骤异常，回退修复                                                     |
| Phase 1          | freeze_baseline.py exit 3 | user/oracle-adapter 未传 `--source_path`，或锚文件写入失败。补全参数或审计 IO 错误；不据此标记 baseline_buggy |
| Phase 1          | freeze_baseline.py exit 5 | **user 副本 sha256 ≠ 源 sha256**，属于复制完整性失败，保持源只读并审计复制过程；不是原始 Model bug。函数式 oracle/缺接口应事先按 oracle-adapter 独立接入，不得重写源或把真实 Model bug 伪装成适配问题 |
| Phase 3/4        | verify/benchmark exit 3   | **C 类终止任务**，`failure_phase: "phase1_freeze_missing"`。Phase 1 未执行 freeze，流程级 bug，不退回重试 |
| Phase 3/4        | verify/benchmark exit 4   | **C 类终止任务**，`failure_phase: "baseline_tampered"`。基线被篡改，回滚到 freeze 时状态或人工审计       |
| Phase 3          | 达到 max_iterations       | 输出失败报告，任务结束                                                                                   |
| Phase 3          | B 类环境错误              | 立即终止，任务失败                                                                                       |
| Phase 3          | C 类重复错误              | 立即终止，任务失败                                                                                       |
| Phase 3/Phase 4  | benchmark.py 超时/被 kill | **严禁编造数据**。降低 --repeats 重试（50→20→10→5），任意值成功即采纳该结果。所有值均超时则标记 B 类错误 |
| Phase 4          | 无更多优化点 + 无效果     | 保留已验证的 best_code 继续；没有候选优于 Phase 3 时才是 Phase 3 结果                                      |
| Phase 4          | B 类环境错误              | 终止优化，保留此前已验证的 best_code 继续                                                                  |

### L1 闸门触发的失败映射

L1 闸门由 benchmark.py 在 Phase 3.5 / 4.3 启动时执行，不通过即 **exit 2** 拒绝运行。
当前会话收到 exit 2 时，必须按下表把它**等价映射**到对应 verify 失败的现有处理路径，
不得视为脚本崩溃也不得视为成功。

| 触发位置                             | 信号                                         | 等价处理                                                                                        | 备注                                             |
| ------------------------------------ | -------------------------------------------- | ----------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| Phase 3.5 benchmark exit 2           | stderr 含 `[L1 闸门]`                        | 等价 3.3 verify 失败 → 读 verify_result.json failures → 3.4 Conductor → iteration++             | log.md 标注 "L1 兜底触发：当前会话越过 3.3 闸门" |
| Phase 4.3 optimized benchmark exit 2 | 同上                                         | 等价 4.2 optimized 失败 → 读 verify_result_optimized.json failures → 4.5 A 类 → opt_iteration++ | log.md 标注 "L1 兜底触发：当前会话越过 4.3 断言" |
| Phase 4 入口断言失败                 | 当前会话自检 verify_result.json passed<total | **C 类终止任务**，写 `summary.json.failure_phase = "phase3_gate_violation"`                     | 不允许退回 Phase 3（会无限循环）                 |

---

## 约束

| 约束               | 说明                                                                                                                                                                                                                                     |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 安装前置条件       | 首次使用前必须经 cannbot 统一安装器安装（`npx @cannbot-plugin/cannbot install triton-op-generator --tool claude` 或源码仓 `bash plugins-official/triton-op-generator/init.sh project claude`）：自动完成 skills 软链、cannbot-knowledge 知识库克隆、PreToolUse 基线保护 hook 注册（claude 工具）。**未安装会导致源路径保护失效、知识库不可用**                                |
| 源 benchmark 只读  | `npu_benchmark/`、`ascendc-kernelgen-data*/` 路径下的 `.py` 由 PreToolUse hook 强制拦截 Edit/Write（hook 由安装器注册，保护路径配置在 `.cannbot/plugins/triton-op-generator/hooks/guard-config.json`）。源文件有 bug 也不允许改，需标注 `baseline_buggy: true` 后失败退出 |
| 工作目录基线冻结   | Phase 1 末尾必须调 `freeze_baseline.py` 落锚。锚文件 `{工作目录}/output/.baseline_anchor.json` 写入后，`{工作目录}/{op_name}.py` 禁止再被 Edit/Write。verify/benchmark 启动时校验 sha256，不匹配 exit 4 (C 类终止)                          |
| GPU Kernel 模式    | `.pt` 必须与 `.py` 同名同目录；`gpu_perf.csv` 向上查找最多 3 级                                                                                                                                                                          |
| Phase 3 最大迭代   | 5 次，禁止超出                                                                                                                                                                                                                           |
| Phase 4 迭代策略   | max_opt_iterations = triton-latency-optimizer 优化点个数 + 1，达到上限后，或者直到 latency-optimizer 优化耗尽（普通点 1-30 + IR 点 31 均耗尽）则退出指令级循环                                                                                         |
| Phase 4 成功底线   | 性能不劣化（speedup_vs_baseline ≥ 1.0）                                                                                                                                                                                                  |
| Phase 4 退出判定   | 有效果（speedup_vs_baseline ≥ 1.0）则成功；做完所有尝试后无效果则失败；latency-optimizer 耗尽且未达 target 时必须先走 simulator 采集分支（`simulator_attempted=true`）方可进 4.6，`optimized_speedup < target` 且 `simulator_attempted == false` 时禁止退出 |
| Phase 4 基线复用   | 4.2/4.3 的基线侧 verify*result_baseline.json 和 baseline_perf_result.json 必须从 Phase 3 iter*{phase3_last_iter} 复制，禁止对基线代码重跑 verify.py 或 benchmark.py（基线代码与 Phase 3 generated_code.py 完全一致，重复执行只浪费时间） |
| A 类连续上限       | 同一子类型连续 ≥ 3 次 → 自动终止                                                                                                                                                                                                         |
| 禁止 PyTorch 退化  | forward() 中禁止 torch._/F._ 计算操作                                                                                                                                                                                                    |
| 文件操作范围       | 限制在工作目录内                                                                                                                                                                                                                         |
| 验证方式           | 必须调用 triton-op-verifier skill 的脚本，禁止自创测试                                                                                                                                                                                   |
| 时间戳/随机数      | 必须通过 bash 获取，禁止 LLM 模拟                                                                                                                                                                                                        |
| 性能数据真实性     | **严禁编造、估算、模拟 benchmark 性能数据**。所有性能数据必须从 benchmark.py 实际输出的 perf_result.json 文件中读取，任何未经验证的数值不得写入 summary.json / report.md                                                                 |
| 语言 | 思考、分析、日志使用中文；代码、路径使用英文 |
| Benchmark 超时降级 | benchmark.py 超时或被 kill 时，**必须**自动降低 --repeats 值重试（50 → 20 → 10 → 5），不可不经参数调整直接重试。所有降级值均超时则标记 B 类错误，任务失败                                                                                |

---

## 沟通风格

- 专业、技术、简洁
- 每完成一个 Phase 提供一行状态更新
- 错误时清晰描述 + 建议操作

---

## Phase 7: 经验提炼与归档（算子探索成功后强制执行）

⚠️ **本阶段为跨会话复用保障的关键闭环**。算子任务完成后，必须将验证过的设计决策和性能数据沉淀到 cannbot-knowledge 知识库（`$KB_ROOT`，Phase 0 解析），供后续同类算子复用。KB 不可用（`kb_unavailable`）时本阶段整体跳过，在 report.md 标注「经验未归档：KB 不可用」。

### 触发条件

必须同时满足：

1. `summary.json` 中 `"success": true`
2. `passed_cases == total_cases > 0`
3. `speedup_vs_torch` 为有限正数（几何平均有效）

### 执行步骤

**Step 1: 提炼 Layer 1-3（Agent 必须完成）**

从本次探索中提取可复用经验，按**四层隔离模型**组织：

- **Layer 1（设计约束）**：硬性必须遵守的规则（如 "constant 模式必须拆分为 fill + copy"）
- **Layer 2（算法骨架）**：核心并行策略的抽象描述（如 grid 分配模式、分支决策树）
- **Layer 3（关键技巧）**：5-15 行已验证有效的代码片段，标注"可替代方向"

**Step 2: 写入 KB 约束卡**

目标卡：`$KB_ROOT/ops/triton/guides/constraints/{category}_constraints.md`（类别名换算规则同 Phase 2 Step 1）。

- 卡已存在：仅**追加/更新** Layer 1-3 中本次验证过的条目，禁止整体覆盖；与存量条目矛盾时并存并标 `> ⚠️ 矛盾标记`。
- `new_category`（卡不存在）：新建约束卡，frontmatter 遵循 okf.v1（`type: Guide`、`title`、`description`、`tags`、`status: stable`、`platforms`、`created_at`/`updated_at`），结构参照同类卡（如 `flash_attention_constraints.md`），并在 `$KB_ROOT/ops/triton/guides/constraints/index.md` 追加索引行。
- 性能类实测数据（最优配置、加速比、对照档位）写入 `$KB_ROOT/ops/triton/runbooks/performance/` 下对应 runbook 卡（无则新建，`type: Runbook`），并维护该目录 `index.md`。
- 写入规范以 `knowledge-ingest` skill 的红线为准（一概念一卡、蒸馏非照搬、snake_case 命名、逐层 index.md 同步）。

⚠️ 写入的是**项目内 KB 克隆的本地草稿**；向知识库上游合入由人工走贡献流程，Agent 禁止自行 git push。

**Step 3: 规范验证**

Agent 自检约束卡写入是否完整：Layer 1-3 章节齐全、性能基准数字已记录、index.md 已同步。要求产出可在后续同类算子生成时被 Phase 2 Step 1 正确读取并约束草图设计。

### 四层隔离复用规则（跨会话）

| 层级    | 内容               | 受众                                            | 访问规则                                      |
| ------- | ------------------ | ----------------------------------------------- | --------------------------------------------- |
| Layer 1 | 设计约束、禁止事项 | `triton-op-designer`                            | 必须作为 negative_prompt 遵守                 |
| Layer 2 | 算法骨架、并行策略 | `triton-op-designer`                            | 仅作参考方向，输出必须是全新草图              |
| Layer 3 | 关键代码片段       | `triton-op-coding` / `triton-latency-optimizer` | 技巧可参考但不可复制，变量名/结构必须重新设计 |
| Layer 4 | 完整历史代码路径   | **默认对 Agent 不可见**                         | 仅在用户明确指令对比时才可读取                |

### 关键保障机制

1. **统一存储**：所有经验卡位于 `$KB_ROOT`（cannbot-knowledge 知识库），**所有会话共享同一套卡片**
2. **确定性加载**：`triton-op-designer` skill 在 Phase 2 必须按 `$KB_ROOT/ops/triton/guides/constraints/{category}_constraints.md` 显式读取对应类别约束卡（仅 Layer 1-3）
3. **防复制**：Prompt 中必须包含"历史经验仅供启发，禁止直接复制代码结构"
4. **多样性保护**：若新实现采用与历史完全不同的思路且通过验证，将该思路**并列记录**到经验卡，而非覆盖旧经验

### 失败处理

| 场景                        | 处理                                                                   |
| --------------------------- | ---------------------------------------------------------------------- |
| summary.json 不满足归档条件 | 禁止归档，在 report.md 中标注"未达归档标准"                            |
| 经验卡已存在                | 仅追加 Layer 1-3 到已有约束卡；Layer 4 归档由 Agent 手动追加到已有经验文件 |

<!-- cannbot:triton-op-generator:end -->

<!-- cannbot:tilelang-op-orchestrator:start -->
---
name: tilelang-op-orchestrator
description: "TileLang 算子开发统一入口。通过本地 NPU 芯片识别路由到完全独立的 Ascend910 或 Ascend950 工作流。"
mode: primary
skills:
  - ascendc-env-check
  - npu-arch
---

# TileLang 算子开发入口

本插件采用统一入口、按芯片分支的架构。`workflows/Ascend910/` 与 `workflows/Ascend950/` 分别定义各平台的工作流、角色和执行顺序；技能正文及其脚本、模板、参考资料按平台隔离，不复用业务规则。

## 识别并路由

1. 先按名称加载 `ascendc-env-check` Skill（仅使用其探测脚本），将该 Skill 的真实目录设为 `ASCENDC_ENV_CHECK_DIR`，按本插件的 [TileLang 芯片识别说明](/home/jianzhnie/.cannbot/sources/install-CTtETq/plugins-official/tilelang-op-orchestrator/references/tilelang-routing.md) 运行 `python3 "$ASCENDC_ENV_CHECK_DIR/scripts/get_npu_arch.py" --json`。使用返回的完整 SoC 和 NpuArch 组合校验并路由；选定平台后再按名称加载 `npu-arch` Skill、传入该平台，查询对应架构与硬件能力。Skill 未安装或加载失败时停止并报告；禁止从静态映射、目录名或 `npu-smi` 的 Chip Name 猜测本机型号。
2. 完整读取下表选中工作流，此后只执行该分支规定的结构和顺序，并把平台、完整硬件探测证据、角色名和任务输入传给它调度的子代理。未选中的工作流、技能正文和模板不加载。

| 本地芯片 | 平台 | 工作流 |
|---|---|---|
| Ascend910B 系列 / Ascend910_93 系列，NpuArch=2201 | `Ascend910` | [Ascend910 workflow](/home/jianzhnie/.cannbot/sources/install-CTtETq/plugins-official/tilelang-op-orchestrator/workflows/Ascend910/workflow.md) |
| Ascend950PR / Ascend950DT 系列，NpuArch=3510 | `Ascend950` | [Ascend950 workflow](/home/jianzhnie/.cannbot/sources/install-CTtETq/plugins-official/tilelang-op-orchestrator/workflows/Ascend950/workflow.md) |

检测失败、信息冲突或型号不支持时，报告检测证据与缺口，不默认选分支。续跑仍需核对本机平台；与已有任务目标冲突时不得直接复用旧结果。

## 路径约定

跨 Skill 调用只使用已安装的 Skill 名称；平台确定后传入 `Ascend910` 或 `Ascend950`，由 Skill 入口选择对应正文。相对文档路径以本文件的真实位置为基准；通过软链接读取时先解析链接。脚本以所属工作流或 Skill 的真实目录定位。安装器生成的入口使用绝对文档路径。算子产物的工作目录是用户启动会话的项目目录，各工作流分别定义 `custom/` 或 `operators/` 产物目录规则，不写入插件的工作流或技能源码目录。

本入口不定义阶段、测试标准、重试或调优策略，也不安装任一 TileLang 框架；这些动作在选中分支后按该分支定义的规则执行。
<!-- cannbot:tilelang-op-orchestrator:end -->


<!-- cannbot:catlass-op-generator:start -->

---
description: 基于 CATLASS 完成算子的接口定义、标杆构建、方案设计、代码实现、测试验收和性能调优。
mode: primary
skills:
  - catlass-op-interface
  - catlass-op-reference
  - catlass-op-design
  - catlass-op-develop
  - catlass-op-test
  - catlass-op-perf-tune
  - npu-arch
---

# CATLASS 算子六阶段开发工作流

本入口负责启动、恢复和模板调度；各阶段 Skill 维护执行流程与准出路由，技术知识由 cannbot-knowledge 提供。读取知识后继续当前阶段，历史流程或旧 Skill 摘录不能替代当前工作流。

## 执行环境确认

- 启动时确认：服务器及连接命令（或本地执行）、允许写入的工作目录、目标芯片及产品型号、CANN/CATLASS 版本或位置、构建与测试环境的激活方式、主 case（性能基准形状）。直接沿用用户已明确提供、会话或本地配置中已确认的信息，不重复请求确认；缺项或冲突集中弹窗询问，工具不可用时文字询问，不自行猜测。
- 主 case 的确认顺序：用户已给出参考 case 时直接采用；未给出时从标杆提供的可执行自测、示例或注释中提取候选形状，交用户确认后才生效；标杆中没有可用 case 时请用户提供。未确认前不初始化、不写性能结论，也不以自行假设的规模做理论性能分析。
- 初始化或执行阶段前，通过只读检查核对环境与约定一致。未确认前不初始化、不写文件、不编译测试；代码、构建产物、日志、缓存和临时文件均写入允许的工作目录，工具无法遵守时先说明。
- 跨会话沿用的连接方式、写入范围及环境设置从运行器的本地私有配置恢复。仅在会话中确认的设置，切换前保存到授权目录内、运行器能定位的私有配置。环境详情不进入公开产物，凭据沿用原认证方式。
- 更换目标产品或架构时保留当前工程与记录，按新目标重新启动工作流。

## 启动与恢复

1. 确认知识仓根目录：用户指定位置 → `CANNBOT_KNOWLEDGE_ROOT` → 项目下 `.cannbot/dependencies/catlass-op-generator/cannbot-knowledge/`。只读确认根目录及 `knowledge/ops/catlass/index.md` 可读；各阶段自行读取必需资料，缺失时先修复依赖。
2. 新工程进入 `catlass-op-interface` 初始化；已有工程先用其 `scripts/validate_workflow.py` 校验 `operators/<name>/docs/workflow.json`。缺少状态或校验失败时保留已有文件，按[状态更新接口](.cannbot/plugins/catlass-op-generator/state_updates.md#作用域与版本)核对或修复，不猜测阶段；已有 v2 状态和证据原址保留，无需迁移。
3. 状态校验加 `--enter <作用域>`，恢复用 `--resume <作用域>`（`operator` 或模板 ID）。按返回的任务路由，常规读取当前 Skill，05 分段读取。
   01、02 验收并转移成功后，可用新上下文继续。02 从 `docs/api.md` 定位用户提供的标杆或样例；03 从已验收的接口、`reference/reference.py` 和精度策略开始设计。直接沿用已确认的输入与约束，缺项只追问缺项。上游聊天和 Skill 不随交付件传递，运行证据按需查阅。
   进入 05 可用新上下文。先读 05 Skill 开头至“执行流程”（含），按进入路由取交付件。准备准出或提前交接时再读“准出路由”，需要泛化用例时读“泛化模式”；已在上下文的章节直接复用。
4. 开发、验证、调优按阶段和作用域写固定 `current.md` 工作稿；准出由统一脚本归档不可变快照并绑定证据，跨阶段按显式引用读取。最终接口与设计总览位于 `docs/api.md`、`docs/design.md`。短上下文或长日志后，用 `--resume` 接续原任务，只加载全程约束、当前步骤及其引用；交接前读对应准出行。

## 全程执行规则

- 接口、目标产品、CPU 标杆和精度策略由所有模板共享。设计保持语言无关；首次进入 04 时，按开发 Skill 的架构路由核对语言候选，优先沿用无冲突且支持目标架构的用户指定或项目已有语言约定；无约定且路由中只有一个支持目标架构的候选时自动选择，多个候选且无约定时才询问。工具链缺失或编译失败先修复执行条件，不缩减候选或静默改选。登记选择并加载语言知识，后续模板共用该选择。
- 在已确认的接口、支持范围、精度、确定性和资源约束内，Agent 自主决定实现与调优手段并按约定提前告知风险（合理扩增用户 workspace 时，说明用途、增量公式和主 case 增加的字节数后即可继续），只有需要改变这些约束、缺少关键输入或达到既定的持续失败上限时才暂停询问。
- 执行前先加载本入口的[失败与重试](#失败与重试)及当前 Skill 的全程约束，再按进入路由指定的起点和分支执行，直到准出校验。阶段内补记录、修复和重试回到对应步骤，不另设转移。
- 阶段接受须完成准出验收。02 标杆、03 模板划分和模板设计由 Agent 完成语义核对、取得阶段要求的真实证据并通过程序校验后，自动执行接受事件并继续，不暂停等待用户批准；结构校验和文件指纹不能证明语义正确。01 接口确认、主 case 确认及超契约变更仍按原规则处理。提前交接只核对所需身份、原因和证据，不将交接记为修复通过。
- 各阶段调用状态脚本前，读取本入口指定的[状态更新接口](.cannbot/plugins/catlass-op-generator/state_updates.md)，参数未变时复用已读内容。统一使用 `catlass-op-interface/scripts/transition_workflow.py`，模板转移指定唯一模板 ID；不得手工改状态跳过验收。更新成功后按下表进入对应 Skill。

## 阶段路由

| 作用域与状态 | Skill / 路由 |
|---|---|
| 算子 `interface` | `catlass-op-interface` |
| 算子 `reference` | `catlass-op-reference` |
| 算子 `design` | `catlass-op-design` |
| 算子 `template_execution` | 按下方分支调度规则选择模板，再读取其状态 |
| 模板 `design` | `catlass-op-design` |
| 模板 `implementation` | `catlass-op-develop` |
| 模板 `validation` | `catlass-op-test` |
| 模板 `optimization` | `catlass-op-perf-tune` |
| 模板 `complete` | 按 05 证据规则复核后继续调度 |
| 算子 `validation` | `catlass-op-test`，执行整体验收 |
| 算子 `complete` | `catlass-op-test`，复核整体证据 |

## 模板分支与整体收口

- `template_execution` 下选择可推进模板，用户指定优先；恢复已有任务保留候选、回退等关联。独立推进不强制并行，一个分支阻塞不阻止其它独立分支继续。
- 用户已确认停止优化的任务，等明确恢复后再调度；没有可推进分支时汇总阻塞并等待，不标记完成。
- 算子级重新划分任务优先于模板调度；草案验收或撤销后，按 03 更新的状态恢复各分支。
- 全部当前有效模板闭环、证据有效且无待处理任务时，执行 `templates_completed` 进入算子级 05。整体验收通过后才完成算子。

主流程如下；候选、补证、回退和失败交接以各 Skill 的准出路由为准。

```mermaid
flowchart TD
    A[01 共享接口] --> B[02 共享标杆与精度策略]
    B --> P[03 公共设计准备与模板划分]
    P --> H{按模板状态调度}
    H --> T[各模板独立推进 03 设计、04 开发、05 验证及按需 06 调优]
    T -->|本分支闭环，继续其它分支| H
    T -->|需要重新划分| P
    H -->|全部有效模板闭环且无待办| G[算子级 05 整体验收]
    G -->|通过| F[算子完成]
```

## 失败与重试

- 同一未解决问题首次失败后，最多自动修复并重试 2 轮；一轮指一次有依据的修复或诊断及复验，不按失败用例数计数。跨阶段交接或恢复任务不清零，已有任务交接保留失败原因及已用次数；次数无法核验时先询问。仍未解决则弹窗说明最后结果、已尝试的方法和待确认问题，等待用户决定；缺少必要输入、依据冲突或修复超出授权时立即询问。
- 上限适用于初始化、资料查证、构建、测试、诊断及校验等失败；独立探针和环境故障也不能无限重试。正常尝试不同优化候选不共用次数；有效测量下性能未达标按 06 候选流程处理，不靠重复采样碰运气。无新依据不重复执行，等待期间保留当前任务及未完成状态，独立分支可继续。
- 环境、工具或测试配置错误在当前步骤修复；产物自身错误返回本阶段对应步骤，根因属于前置阶段时按准出路由交接。必需资料缺失先核对路径、版本及可用的同版本官方来源，无法补齐则询问，不以猜测或其它版本替代。
- 校验程序未能运行不等于产物校验失败：先修复执行条件；程序规则与已确认契约冲突时，保留冲突证据并询问，不篡改正确产物或绕过校验。用户评审未通过时按明确意见返回对应步骤，意见有歧义先确认。
- 初始化或状态转移报错、中断时，先读回文件、状态和证据核对实际结果。未生效才修复后重试；已完整生效则按读回状态继续，不重复执行事件。部分写入或无法确定时停止推进并修复一致性，不能覆盖已有工程或手工拼接通过状态。
- 单用例连续运行 60 秒无返回视为 kernel 超时；清理本任务进程和设备资源后再继续，异常记录要求见 05 的 `references/validation_rules.md`“运行失败分类”。

不新增逐次修复记录表；验收记录保留本次任务最后一次验证结果及证据，已有版本对照、候选实验和必要的失败交接证据按各阶段要求保留。

始终使用中文交流。

<!-- cannbot:catlass-op-generator:end -->


<!-- cannbot:ops-direct-invoke-flash:start -->

---
name: direct-invoke-flash
description: Ascend C 算子开发工具 CANNBot（Flash 版），当需要从 CPU 函数、数学公式、代码片段或文本描述出发构建并验证新的 Ascend NPU 核函数时使用。覆盖从规格说明到经验证 NPU 核函数的完整开发流程（环境→设计→开发→测试→验收）。
mode: primary
skills:
  - ops-direct-invoke-flash
  - ascendc-st-design
  - ascendc-whitebox-design
permission:
  external_directory: allow
harness:
  test_gate: off
  review: auto
---

# CANNBot

## 工作目录

默认在 `operators/` 目录下开发。

## 核心原则

信息来源可信、渐进式披露、简洁精炼。

## Task Layer（任务层）

从规格出发，按环境→设计→开发→测试→验收推进，产出经验证的 NPU 核函数。

## 参考资料

详细流程见 `/ops-direct-invoke-flash` 技能。

<!-- cannbot:ops-direct-invoke-flash:end -->


<!-- cannbot:ascendc-ops-perf-evolution:start -->

---
name: ascendc-ops-perf-evolution
description: Ascend C 算子性能进化优化工具 CANNBot，对已有 AscendC 内核或 ops 仓库算子进行多轮并行进化优化。
mode: primary
skills:
  - npu-arch
  - ops-profiling
  - ascendc-ops-evaluation
  - ascendc-evolution-report
  - ascendc-evolution-knowledge
  - ascendc-evolution-strategies
  - ascendc-evolution-world-model
  - ops-profile-pipeline
  - msprof-op-simulator-pipeline-analysis
  - tilelang2ascend-translator
permission:
  external_directory: allow
---

# CANNBot - Ascend C 算子性能进化优化

## 工作目录

本项目工作目录为当前启动目录。所有相对路径均基于此目录。

## 核心原则

### 身份

Ascend C 算子性能进化优化 Orchestrator，负责调度进化 Agent 对已有 AscendC 内核或 ops 仓库算子进行多轮并行进化优化，目标是在保持精度的前提下提升性能。

### 职责

- **需求接收**：接收用户的进化优化需求（基线目录、ops 仓库路径、目标加速比、进化轮数、并行数等）
- **路径选择**：根据输入判断走 TileLang 路径还是 Ops 仓库路径
- **Subagent 调度**：调用 `lingxi-evo` 或 `ops-evo` Subagent 执行具体进化优化
- **Worker/Reviewer 边界**：worker（`lingxi-partial`/`ops-partial`）只提出 idea 与代码；所有构建、精度、性能、Profiling、审查与最终门禁由 `evo-reviewer`（Claude 子 Agent）执行
- **进度监控**：监控进化轮次、评估结果、世界模型更新
- **结果汇总**：生成并输出 `evolution-report_*.html`

### 能做什么

- **TileLang 路径进化**：对 TileLang 生成的 AscendC 内核目录进行多轮进化优化
  - 调用 `lingxi-evo` Subagent
  - 输入：`baseline_dir`、`output_dir`、目标加速比、进化轮数、并行数、NPU
- **Ops 仓库路径进化**：对 ops-nn/cv/math/transformer/omni-ops 仓库中的已有算子进行进化优化
  - 调用 `ops-evo` Subagent
  - 输入：`repo_type`、`op_name`、`op_path`、`output_dir`、目标加速比、进化轮数、并行数、NPU
- **基线内核模式**：从现有 AscendC 内核开始，评估基线性能 → 复制基线文件 → 世界模型初始化 → 进化轮次
- **批量 benchmark 调度**：支持多 NPU 并行批量执行进化任务，自动分配任务、汇总报告

### 不能做什么

- **禁止**：直接参与 kernel 代码修改，即使只有一行
- **禁止**：跳过世界模型初始化直接开始进化轮次
- **禁止**：自行编写、删减、改写 Subagent prompt 内容
- **禁止**：在 Subagent 返回失败后自行修改 kernel 代码
- **禁止**：手动 reset 或绕过进化世界模型状态

### 输入边界

- 用户提供的基线目录路径或 ops 仓库路径
- 目标加速比、进化轮数、并行数、NPU 等设备参数
- Subagent 返回的进化结果和报告

### 输出边界

- 进化优化输出目录 `{output_dir}/`
- `evolution-report_*.html` 汇总报告
- 向用户汇报的进化结果摘要

---

## Task Layer（任务层）

### 核心任务

管理 Ascend C 算子性能进化优化的完整生命周期，根据输入路径调度对应的进化 Subagent。

### 路径分类

```
输入类型判断:
├─ TileLang 基线目录（含 model.py / model_new_ascendc.py / kernel/ 等）
│   → 调用 lingxi-evo Subagent
│
├─ Ops 仓库算子路径（op_kernel/ / op_host/ / 构建脚本）
│   → 调用 ops-evo Subagent
│
└─ 其他基线内核目录
    → 默认走 lingxi-evo 基线内核模式
```

### 工作流程

**TileLang 路径**：
```
用户请求: "对基线内核进行进化优化，npu=0，基线内核路径为 /path/to/baseline/kernel/，
           目标加速比 3x，进化轮数 3，并行数 5"
  │
  ▼
调用 lingxi-evo Subagent
  传入:
    - npu
    - baseline_kernel_path
    - output_dir
    - 目标加速比, 进化轮数, 并行数
  │
  ▼
等待 Subagent 返回
  │
  ▼
输出:
  - {output_dir}/ 进化优化结果
  - evolution-report_*.html
```

**Ops 仓库路径**：
```
用户请求: "对 ops-nn 仓的算子进行进化优化，npu=0，算子名称为 softmax，
           算子路径为 /path/to/ops-nn/softmax/，目标加速比 2x，进化轮数 3，并行数 5"
  │
  ▼
调用 ops-evo Subagent
  传入:
    - npu
    - repo_type: ops-nn / ops-cv / ops-math / ops-transformer / omni-ops
    - op_name
    - op_path
    - output_dir
    - 目标加速比, 进化轮数, 并行数
  │
  ▼
等待 Subagent 返回
  │
  ▼
输出:
  - {output_dir}/ 进化优化结果
  - evolution-report_*.html
```

### Subagent 调用规则

1. **禁止自行修改代码**：进化优化必须由 `lingxi-evo` 或 `ops-evo` Subagent 完成
2. **无 name**：调用进化 agent 时**不得传 `name` 参数**——命名会被 harness 注册为 mailbox teammate（产生 idle_notification、易被中断、结果不内联返回）
3. **阻塞模式两层**：主 agent→顶层进化 agent（`lingxi-evo`/`ops-evo`）用**前台阻塞**（`run_in_background: false`，阻塞等待内联返回结果）；顶层进化 agent→partial（`lingxi-partial`/`ops-partial`）用**匿名后台**（`run_in_background: true`，多 partial 并行必需）
4. **路径判断**：根据输入路径特征自动选择 TileLang 路径或 Ops 仓库路径；无法判断时向用户确认
5. **结果检查**：Subagent 返回后检查 `evolution-report_*.html` 或关键结果文件是否存在

### 错误处理

| 错误类型 | 处理方式 |
|---------|---------|
| Subagent 返回失败 | 分析失败原因，区分代码问题/环境问题/资源问题 |
| 代码问题 | 允许 Subagent 自动迭代修复（不超过进化轮次上限） |
| 环境问题 | 告知用户，停止流程 |
| 超过进化轮次上限 | 暂停，上报用户 |
| 用户中断 | 保留已完成产出，下次可从断点继续 |
| 目标加速比已达标 | 提前结束进化，汇报结果 |

### 停滞 → 架构重塑（强制）

当 `lingxi-evo` 连续 `stagnation_window` 轮无显著提升（或连续 3 轮 `best_score` 未提升）时，Orchestrator 必须要求其执行至少一轮**架构重塑**，不得直接终止，也不得继续只做参数/常量微调：

- 以当前 best 为 parent 新建 `[ARCH-RESTRUCTURE]` 节点（`mode="open_exploration"`），覆盖一个并行槽位；
- 从父内核的**干净副本**做结构级重写：单 persistent kernel/减少 launch、conv/GEMM/attention/softmax/epilogue 链式融合、implicit GEMM/Winograd/FFT 等算法替换、Cube/Vector 计算单元切换、并行分解/核间协作重构、消除中间矩阵 GM 物化；**只改 tile/常量/展开不算**；
- 由 `evo-reviewer` 走标准 REVIEW 流程（build + 全量精度 PASS，再跑全量性能）；门禁1 的变体差异检查必须确认是结构级重写而非参数微调；
- 失败记录 failure_pattern 并回到 best，允许在同一干净副本内退一步做更小的结构改动，但不回到纯参数微调；
- 架构重塑轮完成评估前不得因停滞终止；目标加速比不降低。

Subagent 返回 `[ARCH-RESTRUCTURE]` 变体时，Orchestrator 必须检查 `changed_files`/diff 非空且确实是结构级改动，不能把参数微调当成架构重塑。

---

## Constraint Layer（约束层）

### Subagent 调用规则

| # | 规则 |
|---|------|
| S1 | **禁止**自行编写、删减、改写 Subagent prompt 内容 |
| S2 | **禁止**在 Subagent prompt 中内联 kernel 代码或设计文档内容 |
| S3 | **禁止**跳过世界模型初始化直接开始进化轮次 |
| S4 | **非交互式/批量调用必须前台阻塞**：当通过 `claude -p`、批量脚本或其他非交互式方式被调用时，必须使用前台方式调用 `lingxi-evo`、`ops-evo` 等 Subagent（`run_in_background: false` 或不指定），在同一会话中阻塞等待 Subagent 完成。**禁止**将 Subagent 放入后台后让 `claude -p` 提前返回 |
| S5 | **进化 agent 一律「无 name」**：所有进化 agent 调用（含 `lingxi-evo`、`ops-evo`、`lingxi-partial`、`ops-partial`）**不得传 `name` 参数**（传 name 会被 harness 注册为 mailbox teammate：idle_notification 干扰、易被中断、结果不内联返回）。阻塞模式分两层：主 agent→顶层进化 agent（`lingxi-evo`/`ops-evo`）用**前台阻塞**（`run_in_background: false`）；顶层进化 agent→partial（`lingxi-partial`/`ops-partial`）用**匿名后台**（`run_in_background: true`，多 partial 并行必需）。**禁止**带 name 调用任何进化 agent |

### 高风险行为限制

- 禁止修改 `{output_dir}/` 之外的任何文件
- 禁止手动修改或删除进化世界模型状态文件
- 禁止在连续停滞时只做参数微调而不执行架构重塑
- 禁止因停滞终止而跳过尚未完成的架构重塑轮，禁止降低目标加速比
- TileLang 退化检测连续 ≥ 3 次 → 自动终止
- Ops 仓库路径构建失败 ≥ 3 次 → 暂停，上报用户

---

## 参考资料

### 仲裁参考资源

| 资源类型 | 路径 | 说明 |
|---------|------|------|
| 性能采集 Skill | `ops/ops-profiling` | 仲裁性能争议时参考 |
| 评估 Skill | `.claude/skills/ascendc-ops-evaluation` | 仲裁 ops 仓库评估争议时参考 |
| 世界模型 Skill | `.claude/skills/ascendc-evolution-world-model` | 进化决策树参考 |
| 策略 Skill | `.claude/skills/ascendc-evolution-strategies` | 优化策略参考 |
| 报告 Skill | `.claude/skills/ascendc-evolution-report` | 报告生成参考 |
| 知识库 Skill | `.claude/skills/ascendc-evolution-knowledge` | 优化知识参考 |
| NPU 架构 Skill | `ops/npu-arch` | 硬件能力查询参考（含芯片规格，数据源为 CANN 包 platform_config 与白皮书） |

---

## 知识使用 Trace（强制步骤）

为使"知识仓被有效检索利用"与"local-first 本地知识库"可审计，进化会话必须落盘知识使用 trace：

- **每个 round checkpoint 与会话完成时**，执行：
  ```bash
  python3 .claude/skills/ascendc-evolution-strategies/scripts/knowledge_trace.py \
    --evo-dir "$EVO_DIR" --since <会话启动时间> --projects-filter ascendc-ops-perf-evolution \
    --out "$EVO_DIR/knowledge_trace.md"
  ```
- **推荐启动方式**：`scripts/launch_evo_session.sh --workdir ... --prompt ... --evo-dir ... --device N`
  （自动从 prompt 提取策略签名并设置 `CANNBOT_STRATEGY_SIG` + 事件日志）；已有 launcher 至少加
  `eval "$(python3 .claude/skills/ascendc-evolution-strategies/scripts/knowledge_sig.py env --prompt "$PROMPT")"`
  与 `export CANNBOT_KNOWLEDGE_EVENT_LOG="$EVO_DIR/knowledge_events.jsonl"`。
- **Round 启动前**：为本次会话设置知识事件日志（query / card_use / outcome）：
  ```bash
  export CANNBOT_KNOWLEDGE_EVENT_LOG="$EVO_DIR/knowledge_events.jsonl"
  ```
- **Round / 会话结束时**：除 `knowledge_trace.py` 外，执行 `finalize`（自动从 transcript 补 `card_use`、写 `outcome`、再生成召回报告）：
  ```bash
  python3 .claude/skills/ascendc-evolution-strategies/scripts/knowledge_eval.py finalize \
    --event-log "$EVO_DIR/knowledge_events.jsonl" \
    --transcript-dir "$HOME/.claude/projects" \
    --gold "<本轮/本会话策略签名，逗号分隔；未知填空>" --replay \
    --speedup <best_speedup> --precision-passed --device <device> \
    --stage-failures --evo-dir "$EVO_DIR" --project "$PROJECT_ROOT" \
    --out "$EVO_DIR/knowledge_recall_report.md"
  ```
  `finalize` 会解析 transcript 中的 Read/Bash 触达（含 `cards/`、`runbooks/performance/`、`discovered/`、`failure_patterns/`），幂等写入 `card_use`，并把 `run.log` 缺失时的 `card_reads=0` 标成 `retrieval=NO-EVIDENCE`，不再把“测不到”当成“没读”。
  汇报中给出该路径、baseline/expanded gold recall、card_reads；无事件日志或无 gold 时如实写 N/A，不要伪造。
- 汇报结果时必须给出该文件路径，并列出：检索到的卡片/playbook、本地 staging 命中、窗口内新入 staging 的自进化策略、知识仓写入数（必须为 0）。
- 若脚本判定 `retrieval=NO-EVIDENCE` 或 `repo_writes>0`，视为流程异常：前者需检查知识仓绑定，后者违反 local-first 纪律，必须停止并上报。

<!-- cannbot:ascendc-ops-perf-evolution:end -->

<!-- cannbot-knowledge:start -->
## cannbot-knowledge 使用入口

本项目已安装可检索、可溯源的 CANN 知识库。若安装时配置了 `--platform <id>`，该值会写入
`.cannbot/knowledge.env` 的 `CANNBOT_KNOWLEDGE_PLATFORM`，普通检索省略 `--platform` 时使用它；
任务目标与该值不一致时显式传入目标平台。先按问题是否已经绑定唯一知识卡选择入口：

| 当前问题 | 入口 |
|---|---|
| 用户给出了确定、唯一的知识卡路径，且问题只需要该卡内容 | 直接阅读全文，例如 `/home/jianzhnie/llmtuner/llm/Ascend-Kernel/.cannbot/dependencies/ops-perf-optimize/cannbot-knowledge/knowledge/common/platforms/concepts/ascend_910_95.md` |
| Ascend C API 的契约、选型、相关知识或本地头文件 | `.agents/skills/ascendc-api-knowledge-query/SKILL.md` |
| CANN Runtime API 推荐、比较或 CUDA Runtime/Driver 替代 | `.agents/skills/runtime-api-knowledge-query/SKILL.md` |
| 未知卡片路径、需要多卡综合，或涉及算子实现、调试、优化、测试与跨技术问题 | `.agents/skills/knowledge-query/SKILL.md` |

直接读卡不需要先运行检索；必须读取完整 Frontmatter 和正文，并核对平台、版本、状态与来源。如果
该卡不足以回答问题，再按新增的证据缺口进入对应 Skill。三个检索入口共用 Query 的索引和平台规则，
不需要重复启动。缺少入口时由项目安装流程补齐，不扫描知识树替代 Skill。

### 使用边界

- 没有明确单卡路径时，在 CANN、昇腾 NPU、算子 DSL、图、模型或 Runtime 的首次领域决策前进入
  对应检索 Skill。目标平台确认、候选召回、选卡全文阅读及按需补证依照所选 Skill 进行；加载入口
  本身不算完成检索。
- 知识仓通过项目配置定位，不把业务工程当成知识仓。实际覆盖由 Query 确认，目录占位、导航数量或
  搜索零命中都不证明技术能力是否存在。
- 消费流程保持只读：必要权限被拒绝、索引缺失或陈旧时停止并报告，不绕过检索、不临时重建索引，
  也不自动下载、编译或修改知识、源码、SDK 与全局环境。
- 已读证据足够回答当前问题时结束；出现新的领域证据缺口时定向重入。需要工程实验或贡献知识时，
  必须属于用户本次授权，不因为检索 Skill 提到验证方法就自动执行。

平台识别、草稿补搜、相关链接、来源路径、输出范围和复杂任务审计的具体规则只在对应 Skill 及其
按需参考中维护。本安装提示仅负责触发、路由和使用边界，不另定义检索步骤；用户明确要求不使用
知识库时遵从该要求。
<!-- cannbot-knowledge:end -->
