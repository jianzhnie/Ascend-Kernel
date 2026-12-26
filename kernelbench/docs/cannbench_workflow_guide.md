# CANNBench 昇腾算子生成、提交、评测与排行榜对比全流程

> 信息来源：[CANNBench 官网](https://cannbench.com/)、CANNBench 公开 API（`/api/benchmarks`、`/api/meta/runners`、`/api/meta/mcp-version`）及本站收录的 CANNBench 官方文档。
> 核对日期：2026-12-26。线上版本号、配额和硬件在线状态会变化，实际操作以提交页和 API 实时返回为准。
>
> **动态值说明**：评测集版本、接受提交版本、算子数量、测例数量、在线 Runner 数量和配额都可能变化。本文保留核对时的示例值用于解释流程，实际提交前应以 Web UI 和 API 的实时返回为准。

## 1. 一句话看懂整条流程

CANNBench 评测的核心思路是：**给你统一的算子规格，你交一个能构建、能安装的实现包，平台在真实昇腾 NPU 上先查精度、再测性能，最后把成绩按“方案（聚合码）”合并到排行榜上比较。**

```mermaid
flowchart LR
    A[读取任务规格<br/>desc / proto / cases / golden] --> B[生成算子实现<br/>Ascend C / Triton / TileLang]
    B --> C[本地验证<br/>对齐 golden 精度]
    C --> D[按规范打包 ZIP<br/>build.sh + cann_bench/]
    D --> E[提交到 CANNBench<br/>Web / MCP / CLI]
    E --> F[Runner 在昇腾 NPU 评测<br/>构建 → 精度 → 性能 → 行为]
    F --> G{通过且公开?}
    G -->|是| H[计入方案最佳贡献<br/>参与排行榜与方案对比]
    G -->|否| I[查看 job 日志与产物<br/>修改后迭代重交]
    I --> B
```

## 2. 平台当前有什么任务和资源

### 2.1 评测集 `official-tasks`

从官网 `GET https://cannbench.com/api/benchmarks` 可查到当前公开主评测集：

| 项目 | 当前线上值 | 说明 |
|---|---|---|
| `slug` | `official-tasks` | 提交时填写的 `benchmark_slug` |
| 最新 / 接受提交的版本 | `2.1.1` | 提交入口以 `submission_version` 和 `accepted_submission_versions` 为准 |
| 榜单发布版本 | `2.1` | 方案榜单按前两位版本（如 `2.1`）聚合筛选 |
| 算子规模 | 60 个算子，1200 条公开测例，Level 1–5 | 另有隐藏测例（`has_hidden_bundle`）用于防过拟合复测 |
| 本地对应目录 | `kernelbench/official-tasks/level1` ~ `level5` | 每个算子目录含 4 个规格文件 |

各等级在本地的算子数量分布：Level 1 有 2 个、Level 2 有 13 个、Level 3 有 27 个、Level 4 有 13 个、Level 5 有 5 个，共 60 个，覆盖逐元素、卷积、归约、矩阵收缩、融合算子、量化、注意力等类别。

除整包外，官网子集接口显示平台还按 Level 1–5 以及 `micro-official-tasks`（微评测集）组织评测与榜单视图，适合分阶段刷分或快速验证。

### 2.2 目标硬件

`GET https://cannbench.com/api/meta/runners` 当前返回的硬件型号为：

| `target_hardware` | 页面标签 / 别名 | 说明 |
|---|---|---|
| `910b2` | 910B2 | MCP 文档示例值，是否可提交以 Runner API 实时返回为准 |
| `910c` | 910C / A3 | 页面常用目标，在线 Runner 数量实时查询 |
| `950pr` | 950PR | 提交前用 `/api/meta/runners` 或 MCP `list_runners` 确认在线状态 |
| `950dt` | 950DT | 同上 |

以上是当前文档和接口中出现的目标值示例，不保证每个页面或每个时间点都开放全部型号。提交时应从 `/api/meta/runners`、MCP `list_runners` 或提交页面读取可用值。**提交时选的硬件要和排行榜比较的硬件一致**，不同硬件的耗时和性能分不能直接横向比较。

### 2.3 提交前刷新动态信息

不要把本文中的版本、硬件在线状态或配额当作永久配置。提交前可以直接查询当前控制面：

```bash
# 当前评测集、版本和接受提交版本
curl -fsSL https://cannbench.com/api/benchmarks | jq .

# 在线 Runner 与硬件池
curl -fsSL https://cannbench.com/api/meta/runners | jq .

# MCP 工具包版本和版本化下载地址
curl -fsSL https://cannbench.com/api/meta/mcp-version | jq .
```

建议把这些响应和 `job_id` 一起保存到实验记录中，便于复盘“代码、评测集版本、硬件和服务端版本”是否一致。

## 3. 第一步：读懂算子任务规格（契约）

本地 `kernelbench/official-tasks/<level>/<op>/` 下的 4 个文件就是算子生成的“考纲”，官网首页也把这四者定义为评测契约：

| 文件 | 作用 | 生成算子时要关注什么 |
|---|---|---|
| `desc.md` | 中文算子说明、数学公式、应用场景 | 理解语义、边界条件和约束（如 `base <= 0` 走自然底数） |
| `proto.yaml` | 接口 schema：函数名、输入/输出/属性、dtype、shape 规则 | 函数签名必须与 `schema` 完全一致，输出 dtype/shape 满足 `dtype_relation` 等约束 |
| `cases.yaml` | 公开测例：shape、dtype、属性、取值范围、baseline 内核信息 | 覆盖 S/M/L 规模、fp16/fp32/bf16、对齐与值域边界；注意每条算子测例数（如 Exp 为 20 条） |
| `golden.py` | PyTorch 参考实现（Oracle） | 本地数值对拍的真值来源，逐 dtype 按精度阈值比对 |

以本地 `level1/exp` 为例：

- 接口签名：`exp(Tensor x, float base=-1.0, float scale=1.0, float shift=0.0) -> Tensor y`。
- 支持 `float16`、`float32`、`bfloat16`，输出 shape 与 `x` 相同、dtype 与 `x` 相同。
- 公式：`base <= 0` 时 `y = e^(x * scale + shift)`；`base > 0` 时 `y = e^((x * scale + shift) * ln(base))`。
- 公开测例覆盖 1024×1024 到 8192×8192 的不同尺寸、三种浮点类型、不同 `base`/`scale`/`shift` 组合和值域。

如果用 MCP 让 AI Agent 自动开发，可以直接调用 `get_benchmark_task(benchmark_slug, operator_name)` 获取同样结构的 `desc_md`、`proto`、`golden_source` 和 `cases_yaml`。

## 4. 第二步：生成昇腾算子实现

### 4.1 选择实现路线

官网支持的起始脚手架来自 `cann-bench` 仓库 `examples`（本地 Ascend-Kernel 仓库也有对应的 Triton、TileLang、AscendC/CATLASS 算子能力可参考）：

| 路线 | 提交布局类型 | 适合场景 | 官方参考模板 |
|---|---|---|---|
| Ascend C ACLNN Launch | ACLNN / direct-launch 完整 CMake 布局 | 标准自定义算子、需注册进 ACLNN 体系 | `aclnn_launch_example` |
| Ascend C Direct Launch | ACLNN / direct-launch 完整 CMake 布局 | 直接调用核函数、少一层 ACLNN 注册 | `direct_launch_example` |
| TileLang | 精简 Python 包布局 | 用 TileLang 表达分块与张量计算 | `tilelang_cann_example` |
| Triton-Ascend | 精简 Python 包布局 | 用 Triton 方言快速迭代 Elementwise/Reduction/Fusion 算子 | `triton_ascend_cann_example` |

### 4.2 编写时必须守住的边界

1. **包名与导出名固定**：Python 包必须是 `cann_bench`，公开算子函数从 `cann_bench/__init__.py` 导出。提交页面只识别顶层 `def name(...)` 和 `from .module import name` 两种形式；下划线开头的函数或模块不会被当作可选算子。
2. **函数名对得上 schema**：例如 `exp` 必须导出为 `exp`，且参数名、顺序、默认值和返回结构与 `proto.yaml` 一致。算子名称必须在所选 Benchmark 的 schema 中，不能重复或靠别名多选。
3. **不要只对着公开测例写死**：平台有隐藏测例和反作弊规则，运行行为也在 `cann-bench` 评测范围内。应实现通用算法，而不是根据固定 shape 查表。
4. **`golden.py` 是参考真值，不是高性能答案**：直接提交纯 PyTorch 参考逻辑可能无法通过反作弊或性能要求；性能分取决于相对基线和硬件下界的表现。

### 4.3 两种标准目录布局

下面是官网提交校验页给出的归一化后布局（ZIP 根目录直接是这些内容，或共同包在一层外层目录里由网站归一化）：

**布局 A：ACLNN / Direct Launch（C++/Ascend C 工程）**

```text
submission/
├── build.sh
├── setup.py
├── CMakeLists.txt
├── requirements.txt
├── cann_bench/
│   └── __init__.py
├── cmake/
│   └── func.cmake
├── csrc/
│   ├── extension.cpp
│   └── ops/
│       ├── CMakeLists.txt
│       └── <operator>/...
└── scripts/
    └── build_wheel.sh
```

**布局 B：TileLang / Triton-Ascend（Python 工程）**

```text
submission/
├── build.sh
├── setup.py
└── cann_bench/
    ├── __init__.py
    └── <operator>.py
```

`cann_bench/__init__.py` 导出示例（以 `exp` 为例）：

```python
from .exp import exp

__all__ = ["exp"]
```

## 5. 第三步：本地验证与打包 ZIP

### 5.1 本地验证清单

- 对照 `golden.py`：用 `cases.yaml` 里的 shape、dtype、attrs 和 value_range 生成输入，在 PyTorch（CPU/NPU 高精度参考）与候选实现之间比对输出，误差阈值参考 `desc.md` 或任务规范。
- 覆盖边界：非 2 的幂尺寸、极端值域、`base <= 0` 这类分支条件、三种浮点 dtype，以及 `shape_support` 允许的任意维度。
- 模拟构建：在目标环境执行 `bash build.sh`，确认 wheel 能构建并安装，且安装后 `import cann_bench; cann_bench.exp` 可用。

### 5.2 网站上传校验红线（不通过连 Runner 都到不了）

| 限制项 | 规则 |
|---|---|
| 压缩包大小 | 不超过 10 MiB |
| 条目数 / 解压后总大小 | 最多 5000 个条目；解压后不超过 500 MiB |
| 路径安全 | 不得含 `..`，不得以 `/` 或 `\` 开头；不允许符号链接 |
| 路径深度与文件名 | 深度不超过 16 层，单个文件名不超过 255 字符 |
| 扩展名 | 仅限网站允许列表（`.py`、`.cpp`、`.h`、`.cmake`、`.sh`、`.so`、`.whl` 等）；无扩展名文件和单段 dotfile 允许 |
| `.run` 文件 | 只能放在 `dist/` 下，且文件名匹配 `cann_bench*.run` 或 `custom_opp_payload*.run` |
| `manifest.yaml`（可选） | 存在时必须能解析为 YAML mapping；Benchmark 与版本以提交页/API 参数为准，ZIP 内字段不能覆盖页面选择 |

打包前清理 `__pycache__`、`build/`、临时日志和测试大文件，然后执行：

```bash
cd path/to/submission
zip -r ../submission.zip . -x '*/__pycache__/*' '*.pyc' './build/*'
```

> 提醒：通过网站上传校验，只代表 ZIP 格式和安全检查合格，不代表源码一定能在 NPU 上编译、安装或通过精度评测。另有 `submission_rules`（兼容旧字段 `submission_contract`）声明的版本级 `required_files` / `optional_files` / `accepted_layouts` 额外要求，以提交页展示为准。

## 6. 第四步：提交并跑完一次评测

### 6.1 账号、Token 与聚合码准备

1. **登录**：在 [CANNBench](https://cannbench.com/) 通过 GitCode OAuth 登录，平台才能把任务、日志和榜单成绩归属到你的账户。
2. **生成 Token**：进入 [账户页](https://cannbench.com/account) 的“API Token”，创建以 `cnb_` 开头的 Token（默认 30 天有效，最长 3650 天，只显示一次），妥善保存。
3. **确认聚合码（`aggregation_token` / 团队聚合码）**：这是榜单把多个 Job 合并为一个方案的依据。
   - 标准提交无论公开还是私有，当前用户都必须是目标聚合方案的 Owner 或成员。
   - 想拉队友一起贡献不同算子到同一行榜单，共用同一个聚合码并事先取得方案管理权限。

### 6.2 三种提交方式怎么选

| 方式 | 适用人群 | 关键入口 |
|---|---|---|
| Web UI 手动提交 | 第一次提交、想直观选评测集/硬件/Tag 的用户 | [提交页](https://cannbench.com/submit)，上传 ZIP 后页面自动列出识别出的算子供勾选 |
| MCP 工具 | AI Agent（Claude Code、OpenCode 等）闭环开发 | `submit_kernel` 等工具，配置见 [MCP 接入指南](cannbench_mcp_guide.md) |
| Bash / CLI | CI/CD 自动化、批量实验 | [CLI 接入指南](cannbench_cli_guide.md)，`curl` 直接调 REST API |

CLI 核心请求（multipart/form-data）：

```bash
export CANN_BENCH_TOKEN='<your-token>'
curl -X POST "https://cannbench.com/api/submissions" \
  -H "Authorization: Bearer ${CANN_BENCH_TOKEN}" \
  -F "file=@submission.zip" \
  -F "source=cli" \
  -F "benchmark_slug=official-tasks" \
  -F "target_hardware=910c" \
  -F "job_tag=Agent CLI" \
  -F "aggregation_token=<your-aggregation-token>" \
  -F "is_private=false"
```

- 响应 JSON 中拿到 `job_id`（或任务记录中的 `id`），用于后续轮询。
- MCP 方式调用 `submit_kernel`：必填 `submission_path`（含 `build.sh` 的目录或 ZIP）、`target_hardware`、`selected_operators`（算子函数名列表）、`aggregation_token`；可选 `benchmark_slug`、`job_tag`、`is_private` 等。
- 如果勾选了“私有提交”（`is_private=true`），提交不会出现在公开任务列表和公开排行榜中；Debug 任务仅维护者可用且永不更新公开榜。

### 6.3 评测在后台怎么跑

```mermaid
sequenceDiagram
    participant U as 提交者 / Agent
    participant W as CANNBench 网站
    participant R as 昇腾 NPU Runner (cann-bench)
    participant L as 排行榜 / 对比页

    U->>W: 上传 ZIP + benchmark/hardware/Tag/聚合码
    W->>W: 网站校验（ZIP 安全/布局/manifest/算子选择/安全扫描）
    alt 校验失败
        W-->>U: 返回 WEB-ZIP-* / WEB-SUBMIT-* 错误与修复建议
    else 校验通过
        W->>W: 额度扣减、排队调度（SHA-256 相同直接复用旧提交）
        R->>W: 下载归一化 ZIP
        R->>R: build.sh 构建 → 安装 wheel → 接口发现
        R->>R: 精度校验 → 性能计时（逐测例核函数耗时）→ 运行行为检查
        R-->>W: 回传阶段状态、得分、日志与产物
        U->>W: GET /api/jobs/{job_id} 或 get_job_status 轮询
        alt 通过且非私有
            W->>L: 更新方案最佳贡献（异步刷新活跃贡献索引）
        end
        U->>W: 获取 logs / artifacts（或 get_job_logs / get_job_results）
    end
```

**任务终态**（CLI 生成的 REST 轮询脚本使用以下集合）：

```text
succeeded, validation_failed, prepare_failed, compile_failed,
correctness_failed, performance_failed, archive_failed,
timed_out, infra_error, canceled, cancelled, failed
```

MCP 的 `list_jobs` 文档还会列出 `queued`、`compiling`、`correctness`、`performance`、`archiving`、`completed`、`failed`、`invalidated` 等状态。REST 轮询和 MCP 适配层可能使用不同的状态枚举，脚本应以实际调用接口返回的 `status` 字段和当前文档为准，遇到未知状态不要提前退出。

### 6.4 配额、去重与限流规则

- **额度模型**：基础额度每天零点（服务器时间）重置；完成的任务通过评测并刷新个人最佳时奖励 `+1 bonus`（跨天累积，上限 10）；失败任务退还额度；每位用户同时最多 3 个排队/运行中的活跃任务。
- **扣减顺序**：先扣基础额度，再扣奖励额度；提交前建议先调 `get_credits`（或查 `GET /api/submissions/credits`）避免触发 HTTP 429。
- **SHA-256 去重**：控制平面按 ZIP 内容哈希去重。上传完全相同的 ZIP 会直接返回已有提交、不消耗额度；想强制新测一次，修改 ZIP 内容（哪怕改注释）再传。
- **额度口径提醒**：MCP 文档页在 `selected_operators` 参数说明里写“每个算子消耗 1 个提交额度”，在额度模型里写“每次 `submit_kernel` 消耗 1 个提交额度”，两处描述不完全一致；多算子提交前建议先单算子试一次或用 `get_credits` 核对实际扣减。

### 6.5 结果轮询与产物下载

评测期间和结束后，以下接口可直接用 `Authorization: Bearer $CANN_BENCH_TOKEN` 访问：

```text
GET https://cannbench.com/api/jobs/<job_id>
GET https://cannbench.com/api/jobs/<job_id>/logs
GET https://cannbench.com/api/jobs/<job_id>/artifacts
```

MCP 对应工具为 `get_job_status`（轮询状态与更新时间）、`get_job`（任务摘要）、`get_job_results`（评测结果）、`get_job_logs`（阶段事件与编译/评测日志）。重点保存 `job.json`、`logs.json`、`artifacts.json` 作为可复盘的实验记录。

## 7. 分数怎么算，怎么看

### 7.1 先确定评测集大版本

官网当前页面显示 `official-tasks` 为 `2.1.1`。评分权重必须按任务大版本和 Job 实际返回的评测配置读取，不能把历史版本的权重写成永久协议。

当前 tasks 2.x 的评分规范包含四项：

| 评测项 | 符号 | 2.x 权重 | 含义 |
|---|---|---:|---|
| 编译/运行正确性 | `w_c` | 0.05 | 构建/调度通过，以及每个测例不存在非数值运行或接口错误 |
| 精度正确性 | `w_f` | 0.20 | 每个测例是否满足参考实现和精度阈值 |
| 全用例通过奖励 | `w_b` | 0.05 | 只有全部 N 个测例精度通过时才获得 |
| 性能 | `w_p` | 0.70 | 每个正确测例相对基线和硬件锚点的性能得分 |

历史 tasks 1.x 使用过 `w_c=0.20`、`w_f=0.30`、`w_b=0`、`w_p=0.50`。这组权重只能用于解释旧结果，不能用于计算当前 tasks 2.x 的成绩。

### 7.2 单算子评分公式

对一个包含 N 个测例的算子，评测规范可写为：

```text
EachOperatorScore =
[
  w_c · δ_compile/runtime
  + w_b · δ_all
  + Σ_i δ_precision,i · (w_f + w_p · score_i) / N
] × 100
```

其中：

- `δ_compile/runtime` 的取值范围为 0 到 1。整份提交编译失败、无法调度或整算子运行失败时为 0。编译通过后，按非数值运行/接口错误的测例比例计算 `(N - N_compile/runtime_fail) / N`。
- `δ_precision,i` 表示第 i 个测例是否通过数值精度校验。
- `δ_all` 仅在全部 N 个测例通过精度校验时为 1，漏跑也视为未通过。
- 数值精度失败的测例只影响该测例的精度项和性能项，不额外扣 `δ_compile/runtime`。
- 编译失败、无法调度或整算子运行失败会使算子整体得分为 0。单测例接口或运行错误按测例扣除编译/运行项，并且该测例不进入性能计分。

单个正确测例的性能项使用硬件锚定性能分：

```text
score_i =
(T_baseline,i - T_HW,i)
/
[(T_cand,i - T_HW,i) + (T_baseline,i - T_HW,i)]
```

| 符号 | 含义 |
|---|---|
| `T_cand,i` | 候选算子在第 i 个测例上的实测耗时 |
| `T_baseline,i` | 评测集为该测例提供的基线耗时 |
| `T_HW,i` | 目标硬件参考下界或硬件锚点耗时 |

当前默认性能公式为 `eq3`。规范还定义了可选的对数同构公式 `eq3_log`，实际采用哪一种要以 Job 报告中的 `perf_metric` 或评测配置为准。若候选耗时优于硬件锚点（`T_cand < T_HW`），评测器按硬件加速比计算并截断：`score_i = min(T_HW / T_cand, PER_CASE_SCORE_CAP)`。这个性能分是硬件锚定的归一化指标，不能直接当作“相对基线加速比”。当前规范中的示例上限是单测例 `PER_CASE_SCORE_CAP=3`，算子总分 `OPERATOR_SCORE_CAP=120`，两者都属于 evaluator 配置，可能随版本调整。HAP 奖励允许算子分超过名义 100 分，报告中的 `total_score_uncapped` 可用于核对截断前分数。自动化脚本应从 Job 结果或评测元数据读取实际值。

### 7.3 结果解读

- **单算子分数**：名义满分为 100 分。HAP 奖励可能使分数超过 100，当前总分封顶示例为 120。先确认编译、接口、精度和运行门控是否通过，再看性能分。
- **全用例通过奖励**：tasks 2.x 会奖励全部 N 个测例通过的算子，因此只通过部分测例时，不能按满覆盖成绩理解。
- **几何平均加速比**：用于汇总相对基线的加速表现，与硬件锚定的 `score_i` 不是同一个指标。
- **对硬件基线加速比**：用于观察候选实现相对硬件参考的表现，仍需结合通过率和测例覆盖范围。
- **隐藏测例**：公开测例之外可能存在隐藏 bundle。可以使用 `rerun_hidden_cases` 对符合条件的提交发起复测，避免只针对公开 shape 优化。

方案对比页常用字段如下：

| 指标 | 说明 |
|---|---|
| 综合得分（Total Score） | 方案内有效算子贡献的汇总得分 |
| 算子均分（Avg Op Score） | 已评测算子的平均得分 |
| 几何平均加速比（Geomean Speedup） | 相对基线加速比的几何平均 |
| 对硬件基线加速比（Speedup vs HW） | 相对硬件参考或下界的加速表现 |
| 已评测、缺失算子、通过用例 | 方案覆盖度和正确性情况 |

> **自动化建议**：提交前记录 `benchmark_slug`、完整版本、evaluator 或评分配置、`target_hardware`、服务端 MCP 版本和 `job_id`。脚本不要硬编码 `0.2/0.3/0.5` 或任何单一版本的上限。当前页面的版本、硬件在线状态、配额和评分元数据都可能变化。

## 8. 第五步：在排行榜中比较结果

### 8.1 先理解“聚合码”与“Tag”

排行榜的一行代表一个**方案（聚合码，`aggregation_token` / merge code）**，不是单独一次 Job，也不是公开 Tag 文本：

```mermaid
flowchart TB
    subgraph 方案A["聚合码 A（公开 Tag：Team-Alpha）"]
        J1[成员甲的 Job<br/>算子 exp 得分 92] --> B1[方案 A 的 exp 最佳贡献：92]
        J2[成员乙的 Job<br/>算子 exp 得分 88（失效）] -.不再计入.-> B1
        J3[成员乙的 Job<br/>算子 swi_glu 得分 85] --> B2[方案 A 的 swi_glu 最佳贡献：85]
        B1 --> SUM[方案 A 聚合成绩<br/>各算子最佳贡献合并]
        B2 --> SUM
    end
```

结合官网榜单规则和提交页提示，核心机制如下：

1. **按聚合码合并，而不是按 Tag 文本合并**：排行榜行按聚合码分组；同一聚合码下会累加/汇总每个算子的最佳贡献，因此队友可以各做不同算子，共同拼出一个方案的完整榜单成绩。公开显示的 Tag 与聚合码绑定：一个聚合码只对应一个 Tag（Tag 本身可被多个聚合码重名使用）。
2. **换公开名字要拆分贡献**：提交者不能在原聚合码内单独改自己 Job 的 Tag。要用新公开名称，就把自己的活跃贡献拆分到新聚合码并设置新 Tag（只填新聚合码继承原 Tag；同时填 Tag 则绑定新 Tag；加入既有聚合码需方案管理者授权）。
3. **算子 Top1 与失效**：每个“方案 + 评测范围 + 算子”只保留一个最佳贡献。排序先看得分，同分再依次比正确性、通过率、通过用例数、完成时间。落后贡献立即失效；不再有任何活跃贡献的 Job 成为完全失效 Job（不进榜单、工作台和缓存重建，也不会在其他 Job 拆走后递补回来）。
4. **管理权动态归属**：聚合码管理权归当前活跃贡献有效分总和最高的用户；平局依次比覆盖算子数、最后完成时间、Job ID。只有管理者能修改原方案 Tag。
5. **异步刷新**：方案拆分/合并等修改先持久化，再进异步刷新队列，界面显示“更新中”，完成后榜单与工作台同步展示最终排名。修改 Tag 本身不改变得分或排名。
6. **版本迁移**：中间版本升级（如 `2.0` → `2.1`）通常代表评分或反作弊规则变化，平台会自动迁移受影响榜单 TOP 10 的提交——复用原 Submission 新建 Job 重新完整评测，而不是复制旧分数。补丁版本（如 `2.1.0` → `2.1.1`）不拆榜，按 `2.1` 聚合展示。升级期间建议直接在新版本提交。

### 8.2 三种对比方式

| 对比方式 | 怎么做 | 适合回答的问题 |
|---|---|---|
| 网页排行榜筛选 | 打开 [排行榜](https://cannbench.com/leaderboard)，选定评测集、版本（如 `2.1`）、硬件（如 `910c`）和 Level/子集范围，展开某方案查看逐算子贡献与对应 Job 详情 | 我的方案现在排第几？哪个算子拖后腿？ |
| 方案对比（Compare） | 进入对比功能（`/workspace/compare`），在**同一评测集 + 版本 + 硬件范围**下勾选 2–5 个公开聚合方案，点击开始对比 | 两个方案整体得分、加速比和逐算子分数差异有多大？（页面支持导出 HTML 对比报告） |
| MCP 查询与快照导出 | 用 `get_operator_rank` 查单个作业中算子的排名和相邻条目；用 `download_aggregation_snapshot` 导出小组最佳性能快照（JSON/HTML 报告 + 可访问的最佳提交源码，不消耗评测配额） | 我的算子在当前榜单处于什么位置？前排方案的实现思路是什么？ |

**重要接口变化提醒**：旧整榜 API `GET /api/leaderboard` 当前会返回 `410 Gone`（提示 `This board is retired. Use the website leaderboard or the registered MCP get_operator_rank tool.`）。因此自动化脚本不要依赖旧 `/api/leaderboard`，查排名请走网页排行榜或 MCP `get_operator_rank`；榜单仍可在官网页面按 Level 子集和微评测集浏览。

**方案对比（Compare）的硬约束**：一次选 **2–5 个**方案；所选方案必须属于同一 `benchmark_slug`、版本和硬件范围（切换范围会清空已选方案）；只比较公开榜单上的方案（私有提交不在公开榜）。

### 8.3 一次科学的横向对比流程

```mermaid
flowchart TD
    A[明确对比目标<br/>比模型/Agent/实现策略] --> B[固定实验条件<br/>同一 benchmark_slug + 版本线 + target_hardware]
    B --> C[公开非私有提交<br/>统一 job_tag 便于识别]
    C --> D[等任务到达终态<br/>核对精度通过率而非只看总分]
    D --> E{分数或排名不符合预期?}
    E -->|精度失败| F[下载 logs.json 定位失败算子/用例<br/>对照 golden.py 修正]
    E -->|性能偏低| G[展开逐算子贡献<br/>看几何平均加速比与相对硬件基线表现]
    F --> H[修改代码后重新打包提交]
    G --> H
    E -->|成绩满意| I[确认活跃贡献未被更优 Job 顶替]
    I --> J[在 Compare 页选 2–5 个同范围方案对比并导出报告]
```

## 9. 最小闭环实战模板（以 `exp` 为例）

下面是一条可以照着执行的最短路径：

1. **读规格**：打开本地 `kernelbench/official-tasks/level1/exp/` 的 `proto.yaml` 和 `desc.md`，确认函数签名 `exp(x, base=-1.0, scale=1.0, shift=0.0)`。
2. **写实现**：参考 `tilelang_cann_example` 或 `triton_ascend_cann_example` 模板，在 `cann_bench/exp.py` 实现 Ascend NPU 上的 kernel，并在 `cann_bench/__init__.py` 写 `from .exp import exp`。
3. **本地对拍**：遍历 `cases.yaml` 的 shape/dtype/attrs，与 `golden.py` 计算结果比较精度，同时跑几个非公开对齐尺寸防止过拟合。
4. **打包**：在包含 `build.sh`、`setup.py`、`cann_bench/` 的目录中生成 `submission.zip`（控制在 10 MiB 内、无符号链接、`..` 路径和缓存垃圾）。
5. **提交**：在提交页选 `official-tasks`（版本 `2.1.1`）、硬件 `910c`（或先用 MCP/CLI 按第 6.2 节参数提交），确认目标聚合码和算子 `exp`，初期可先用私有提交验证管线再公开。
6. **跟进**：用 `job_id` 轮询至 `succeeded`；若失败按终态类型查看 `logs.json`（编译失败看 `build.sh`/CMake，精度失败看算子公式与 dtype 转换）。
7. **上榜与对比**：公开提交通过后进入异步刷新，到 [排行榜](https://cannbench.com/leaderboard) 切到 `official-tasks` / `2.1` / `910c` 查看该算子与所属方案排名；在对比页选自己与他人同范围方案做逐算子对比。

## 10. 参考链接与本地文档

- 官网与平台页面：[首页](https://cannbench.com/) · [评测集](https://cannbench.com/benchmarks) · [提交页](https://cannbench.com/submit) · [排行榜](https://cannbench.com/leaderboard) · [账户 Token](https://cannbench.com/account) · [任务列表](https://cannbench.com/workspace/jobs)
- 开源仓库：[cann-bench 仓库](https://gitcode.com/cann/cann-bench) · [官方示例脚手架](https://gitcode.com/cann/cann-bench/tree/master/examples) · [cann-bench 评测输入与接口规范](https://gitcode.com/cann/cann-bench/blob/master/docs/spec/submission_spec.md)
- 本仓库配套文档：
  - [文档导航](README.md)
  - [提交校验与评测约束](cannbench_submission_validation.md)
  - [BenchSite MCP 接入指南](cannbench_mcp_guide.md)
  - [CLI 接入指南](cannbench_cli_guide.md)
  - [榜单方案与聚合规则](cannbench_leaderboard_rules.md)
