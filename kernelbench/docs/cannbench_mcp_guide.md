# BenchSite MCP 接入指南

> 来源：[BenchSite MCP 接入指南](https://cannbench.com/docs/mcp)
> 整理日期：2026-12-26


## 1. 概述

### 1.1 定位

BenchSite MCP 是面向 AI Agent 的标准接入方式，通过 MCP 工具完成：

- 评测任务发现。
- 算子提交。
- 任务状态查询。
- 评测结果和日志获取。
- 小组最佳性能快照导出。

### 1.2 架构和安全边界

`benchsite-mcp` 是 BenchSite REST API 之上的轻量 stdio 适配层。它运行在 AI Agent 本地机器上，例如 Claude Code、Claude Desktop、OpenCode 和 Trae，使用 Web UI 生成的 User API Token 鉴权。

- 唯一的第三方依赖是官方 MCP Python SDK。
- 支持 `mcp>=1.30.0,<3`，HTTP 层只使用 Python 标准库。
- MCP 服务只使用 stdio，不新增 MCP HTTP 服务。
- 适配层运行在 Agent 本地，适合提交本地目录或 ZIP。
- 复用已有 UserApiToken 机制，不签发或撤销 Token，也不绕过角色检查。
- 控制面以有容量上限的 JSONL 汇总匿名 PV、UV、成功率和时延，不新增统计数据表，也不保存原始 Token 或客户端 IP。

### 1.3 自动升级

- 每次启动读取服务端版本接口和版本化下载地址。
- pip 方式只在版本变化时更新。
- uvx 方式使用版本缓存，可实现零安装运行。
- 如果使用固定版本或手工安装包，任意工具首次调用可能返回一次 `upgrade_notice`，提示重启 MCP 完成升级。

## 2. MCP 工具一览

| 工具                            | 作用                                     |
| ------------------------------- | ---------------------------------------- |
| `get_version`                   | 比较本地 MCP 包与控制面最新版本          |
| `whoami`                        | 验证 Token 并返回当前用户信息            |
| `get_credits`                   | 查询每日提交额度                         |
| `list_runners`                  | 查看在线 NPU 硬件池和沙箱状态            |
| `list_runner_pools`             | 查询聚合方案可使用的资源池和独立环境标记 |
| `list_benchmarks`               | 查看可提交的评测集目录                   |
| `get_benchmark_task`            | 获取算子文档、接口、参考实现和测例       |
| `submit_kernel`                 | 提交目录或 ZIP 进行评测                  |
| `rerun_hidden_cases`            | 对符合条件的提交触发隐藏测例评测         |
| `get_operator_rank`             | 查询算子排名和相邻条目                   |
| `get_job_status`                | 轮询任务状态和更新时间                   |
| `get_job`                       | 获取任务摘要                             |
| `get_job_results`               | 按需读取评测结果                         |
| `cancel_job`                    | 取消自己的排队任务并退回已扣积分         |
| `get_job_logs`                  | 获取阶段事件、编译日志和评测日志         |
| `list_jobs`                     | 列出当前用户最近的任务                   |
| `download_aggregation_snapshot` | 导出小组最佳性能快照及源码               |

## 3. 下载小组最佳快照

调用以下工具可以导出小组最佳性能快照：

```text
download_aggregation_snapshot(output_path, scheme_code)
```

快照包含：

- JSON 报告。
- HTML 报告。
- 快照引用的最佳提交源码。
- 用户有权限访问的组员源码。

该操作不消耗评测额度。

### 3.1 参数和导出行为

- 省略 `scheme_code` 可以查询自己创建或加入的小组。
- 如果存在多个评测集、版本或硬件，工具会返回候选快照。
- 选择候选项后，使用 `entry_id` 再次调用。
- 导出未完成时返回 `export_id`，之后携带同一 ID 继续下载，无需重新创建导出。
- `output_path` 是 MCP 所在机器上的目标 ZIP 文件名，目录必须已经存在，文件名不能被占用。
- 下载会校验 SHA-256 和文件大小，不会自动解压。
- `partial` 表示部分源码已被清理或不可用，需要查看 `export.missing`。
- 私有提交不纳入导出。
- 每一步都会由后端校验权限。
- 重启 MCP 后即可加载新工具。

## 4. SDK 与协议版本

当前文档页面显示的 BenchSite MCP 工具包版本为：

```text
0.11.0
```

### 4.1 版本要求

- 支持官方 Python SDK 1.x 和 2.x。
- 已验证 SDK `1.30.0` 和 `2.3.0`。
- Python 版本要求为 3.10 或更高版本。
- SDK 3.x 暂不支持，未知版本会明确报错。
- 一个 Python 环境只安装一个 MCP SDK 主版本，启动时自动选择对应适配器。

SDK 版本与 MCP 协议版本不同。1.x 使用 `initialize` 握手，2.x 支持旧客户端握手以及日期编号为 `2026-07-28` 的 `server/discover` 流程。实际使用的协议由客户端接入方式决定。

### 4.2 固定安装示例

```bash
python3 -m venv .venv-benchsite-mcp
. .venv-benchsite-mcp/bin/activate

# SDK 1.x
python3 -m pip install --upgrade \
  'https://cannbench.com/mcp/dl/benchsite_mcp-0.11.0.tar.gz' \
  'mcp>=1.30.0,<2'

# SDK 2.x
python3 -m pip install --upgrade \
  'https://cannbench.com/mcp/dl/benchsite_mcp-0.11.0.tar.gz' \
  'mcp>=2,<3'
```

固定安装后，应使用该虚拟环境中的 Python 启动 MCP。升级后需要重启进程。使用自动升级启动器时，可以通过 pip 约束文件固定 SDK 主版本。uvx 使用隔离环境，不会沿用上述虚拟环境中的 SDK。

### 4.3 版本诊断

启动版本诊断写入 stderr，stdout 专用于 MCP 协议。`get_version` 返回工具包版本和实际 SDK 版本。也可以检查实际安装的 SDK 版本：

```bash
python3 -c "from importlib.metadata import version; print('MCP SDK:', version('mcp'))"
python3 -m benchsite_mcp.server
```

## 5. 快速开始

### 5.1 创建 API Token

MCP 服务端不能签发 Token，Token 必须通过 GitCode OAuth 登录后的 Web UI 创建：

1. 登录 [CANNBench](https://cannbench.com)。
2. 进入“账户 → API Token”。
3. 创建 Token。默认有效期为 30 天，最长可以设置为 3650 天。
4. 立即复制 `cnb_` 开头的 Token，Token 只显示一次。

服务端以 SHA-256 哈希形式保存 Token。Token 可以随时撤销，并绑定到签发时使用的账户。

### 5.2 Claude Code 配置

可以在项目根目录 `.mcp.json` 或用户级 `~/.claude.json` 中配置。下面示例使用自动检查版本的启动器：

```json
{
  "mcpServers": {
    "cann-bench-site": {
      "command": "/bin/bash",
      "args": [
        "-c",
        "set -e; INFO=$(python3 -c \"import json,os,urllib.request;u=(os.environ.get('BENCHSITE_URL') or 'https://cannbench.com').rstrip('/')+'/api/meta/mcp-version';d=json.load(urllib.request.urlopen(u,timeout=15));print(d['version']);print(d['download_url'])\"); REMOTE_VER=$(printf '%s\\n' \"$INFO\"|sed -n '1p'); DL_URL=$(printf '%s\\n' \"$INFO\"|sed -n '2p'); LOCAL_VER=$(python3 -c \"import benchsite_mcp;print(benchsite_mcp.__version__)\" 2>/dev/null||printf '0\\n'); if [ \"$LOCAL_VER\" != \"$REMOTE_VER\" ]; then python3 -m pip install --quiet --upgrade \"$DL_URL\"; fi; exec python3 -m benchsite_mcp.server"
      ],
      "env": {
        "BENCHSITE_URL": "https://cannbench.com",
        "BENCHSITE_API_TOKEN": "cnb_YOUR_TOKEN"
      }
    }
  }
}
```

每次启动只请求一次版本元数据。版本一致时直接启动，版本不一致时安装版本化 tarball。安装失败会明确退出，不会静默回退到旧版本。

如果环境没有 Python，可以选择页面提供的 `uvx` 零安装方案。该方案会把 `uvx` 加入 PATH，必要时安装 uv，从版本接口解析带版本号的下载 URL，再执行：

```bash
uvx --from "$DL_URL" benchsite-mcp
```

启动器会优先尝试 `uvx --offline`，本地没有缓存时再联网解析。这样可以避免固定 `latest` URL 被本地缓存。

### 5.3 OpenCode 配置

OpenCode 可以在项目根目录 `opencode.json` 或全局 `~/.config/opencode/opencode.json` 中配置。需要显式设置启动超时：

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "cann-bench-site": {
      "type": "local",
      "command": ["/bin/bash", "-c", "set -e; INFO=$(python3 -c \"import json,os,urllib.request;u=(os.environ.get('BENCHSITE_URL') or 'https://cannbench.com').rstrip('/')+'/api/meta/mcp-version';d=json.load(urllib.request.urlopen(u,timeout=15));print(d['version']);print(d['download_url'])\"); REMOTE_VER=$(printf '%s\\n' \"$INFO\"|sed -n '1p'); DL_URL=$(printf '%s\\n' \"$INFO\"|sed -n '2p'); LOCAL_VER=$(python3 -c \"import benchsite_mcp;print(benchsite_mcp.__version__)\" 2>/dev/null||printf '0\\n'); if [ \"$LOCAL_VER\" != \"$REMOTE_VER\" ]; then python3 -m pip install --quiet --upgrade \"$DL_URL\"; fi; exec python3 -m benchsite_mcp.server"],
      "enabled": true,
      "timeout": 120000,
      "environment": {
        "BENCHSITE_URL": "https://cannbench.com",
        "BENCHSITE_API_TOKEN": "cnb_YOUR_TOKEN"
      }
    }
  }
}
```

OpenCode 默认 MCP 启动超时只有 5000 ms。版本检查和首次安装可能超过该时间，建议设置 `120000`，即 2 分钟。

页面也提供 OpenCode 的 `uvx` 零安装选项。该选项同样使用带版本号的下载 URL，并优先尝试离线缓存，再在缺少缓存时联网下载。使用此选项时仍应保留 `timeout: 120000`。

不要把真实 Token 提交到代码仓库。仓库中只应保留 `.mcp.json.example` 这类占位文件。

## 6. 主要工具说明

### 6.1 `whoami`

验证已配置的 Token，并返回当前登录用户信息。提交前建议首先调用此工具确认鉴权正常。

返回信息包括：

- `user_id`
- `username`
- `role`
- `submission_daily_quota`

参数：无。后端路由：

```text
GET /api/auth/me
```

### 6.2 `get_credits`

返回每日提交额度，包括剩余额度、已用额度和上限。提交前调用此工具可以减少触发 429 配额错误的概率。

参数：无。后端路由：

```text
GET /api/submissions/credits
```

### 6.3 `list_runners`

列出在线 NPU 硬件池和沙箱状态，用于选择合适的 `target_hardware`，例如 `910b2` 或 `910c`。

参数：无。后端路由：

```text
GET /api/meta/runners
```

### 6.4 `list_runner_pools`

查询当前聚合方案获准使用的执行资源池。

- `aggregation_token` 为必填方案 ID。
- 用户必须是该方案成员。
- 返回池 ID、硬件、在线容量和独立环境标记。
- 共享池和已绑定当前方案的私有池均可执行。
- 私有池可以绑定多个方案。
- 使用独立环境需要用户明确同意，方案绑定本身不代表同意。

后端路由：

```text
GET /api/submissions/runner-pools
```

### 6.5 `list_benchmarks`

列出可提交的评测集，包括 slug、名称、分类和最新版本。返回的 `slug` 用作 `submit_kernel` 的 `benchmark_slug` 参数。

参数：无。后端路由：

```text
GET /api/benchmarks
```

### 6.6 `get_benchmark_task`

返回评测任务的完整规格。Agent 在编写 kernel 代码前应先调用此工具。

返回内容包括：

- `desc_md`：算子 Markdown 描述。
- `proto`：接口 schema，包含 inputs、outputs 和 attrs。
- `golden_source`：参考实现源码 `golden.py`。
- `cases_yaml`：测例列表。

参数：

| 参数             | 类型  | 必填 | 说明                                  |
| ---------------- | ----- | ---- | ------------------------------------- |
| `benchmark_slug` | `str` | 是   | 来自 `list_benchmarks` 的评测集 slug  |
| `operator_name`  | `str` | 是   | 算子名称，例如 `add`、`mul`、`matmul` |

后端路由：

```text
GET /api/benchmarks/{slug}/operators/{name}
```

### 6.7 `submit_kernel`

将算子提交到 BenchSite 控制平面进行评测。

| 参数                                      | 类型    | 必填 | 说明                                                                     |
| ----------------------------------------- | ------- | ---- | ------------------------------------------------------------------------ |
| `submission_path`                         | `str`   | 是   | 包含 `build.sh` 的本地目录，或已包含 `build.sh` 的 ZIP                   |
| `target_hardware`                         | `str`   | 是   | 目标硬件，例如 `910b2`，提交前先用 `list_runners` 确认在线状态           |
| `selected_operators`                      | `str[]` | 是   | 要评测的算子函数名列表，例如 `["add", "mul"]`，每个算子消耗 1 个提交额度 |
| `benchmark_slug`                          | `str`   | 否   | 来自 `list_benchmarks` 的评测集 slug，不填写时使用站点默认值             |
| `job_tag`                                 | `str`   | 否   | 本次评测运行的自由格式备注                                               |
| `aggregation_token`                       | `str`   | 是   | 已有聚合方案的 ID；标准提交无论公开或私有，当前用户都必须是方案 Owner 或成员 |
| `independent_environment_consent_version` | `str`   | 否   | 用户明确同意第三方独立环境执行后填写 `v1`                                |
| `is_private`                              | `bool`  | 否   | 设置为 `true` 后提交不在公开页面展示，默认 `false`                       |

服务端会检查：

- ZIP 有效性，根目录必须包含 `build.sh`。
- SHA-256 去重，相同 ZIP 会直接返回已有提交且不消耗额度。
- 提交额度扣减，先扣基础额度，再扣奖励额度。
- 维护模式和活跃任务数限制。

缺少 `build.sh` 时会在上传前本地拒绝。后端路由：

```text
POST /api/submissions
```

提交工程必须严格遵循 `cann-bench/examples` 目录布局。推荐参考：

- `third_party/cann-bench/examples/aclnn_launch_example`
- `third_party/cann-bench/examples/direct_launch_example`
- `third_party/cann-bench/examples/tilelang_cann_example`
- `third_party/cann-bench/examples/triton_ascend_cann_example`

### 6.8 `get_job`

获取任务摘要。轮询任务状态使用 `get_job_status`，读取评测结果使用 `get_job_results`。

参数：

| 参数     | 类型  | 说明                          |
| -------- | ----- | ----------------------------- |
| `job_id` | `str` | `submit_kernel` 返回的任务 ID |

后端路由：

```text
GET /api/jobs/{job_id}
```

### 6.9 `cancel_job`

取消自己的排队任务并退回已扣积分。

成功后返回状态 `canceled` 和退回积分数 `refunded_credits`。如果任务已经被 Runner 领取，会返回 409。重复取消已成功取消的任务会返回原退款结果。

后端路由：

```text
POST /api/jobs/{job_id}/cancel
```

### 6.10 `get_job_logs`

获取阶段事件、编译日志和评测日志。

参数：`job_id`，即任务 ID。后端路由：

```text
GET /api/jobs/{job_id}/logs
```

### 6.11 `list_jobs`

列出当前用户最近的任务，服务端会根据 Token 自动限定范围。

| 参数             | 类型   | 默认值 | 说明                    |
| ---------------- | ------ | -----: | ----------------------- |
| `limit`          | `int`  |     10 | 分页大小，范围 `1..200` |
| `status`         | `str?` |      — | 状态筛选                |
| `benchmark_slug` | `str?` |      — | 可选评测集筛选          |

支持的任务状态包括：

```text
queued, compiling, correctness, performance,
archiving, completed, failed, invalidated
```

后端路由：

```text
GET /api/jobs?limit={n}&status={s}&benchmark_slug={slug}
```

## 7. 标准评测流程

Agent 的标准评测循环如下：

```mermaid
flowchart TD
    A[whoami：确认鉴权] --> B[list_runners：确认硬件在线]
    B --> C[list_benchmarks：获取评测集 slug]
    C --> D[get_benchmark_task：获取算子规格]
    D --> E[准备提交目录或 ZIP]
    E --> F[submit_kernel：提交并获取 job_id]
    F --> G[get_job_status：轮询至终态]
    G --> H[get_job_results：读取结果]
    G --> I[get_job_logs：按需读取日志]
```

提交格式要求：

- ZIP 根目录必须包含 `build.sh`。
- 建议基于 `third_party/cann-bench/examples/` 下的脚手架模板开发。
- Runner 会在 NPU 上执行 `build.sh`。
- Runner 会安装生成的 wheel，然后运行评测。

## 8. 额度模型

- 每次 `submit_kernel` 消耗 1 个提交额度。
- 基础额度每天零点按服务器时间重置。
- 完成的提交通过评测并刷新个人最佳成绩时，奖励 `+1 bonus`。
- Bonus 可以跨天累积，上限为 10。
- 失败任务会退还额度。
- 每位用户同时最多拥有 3 个活跃任务。

> 注：来源页面在 `submit_kernel` 参数表中写“每个算子消耗 1 个提交额度”，而在本节写“每次 `submit_kernel` 消耗 1 个提交额度”，两处口径不一致；实际扣减以服务端返回和 `get_credits` 查询结果为准。

## 9. 配置参考

| 环境变量                          | 默认值                  | 说明                                                            |
| --------------------------------- | ----------------------- | --------------------------------------------------------------- |
| `BENCHSITE_URL`                   | `https://cannbench.com` | 控制平面地址                                                    |
| `BENCHSITE_API_TOKEN`             | 必填                    | 在 Web UI“账户 → API Token”生成的 UserApiToken                  |
| `BENCHSITE_TIMEOUT_SEC`           | 30                      | GET 请求超时秒数，上传固定为 120 秒                             |
| `BENCHSITE_API_RETRIES`           | 3                       | 5xx 或网络错误的重试次数，4xx 不重试                            |
| `BENCHSITE_API_RETRY_DELAY_SEC`   | 1.5                     | 线性退避基础延迟，乘以重试次数                                  |
| `BENCHSITE_MCP_VERSION_CHECK_SEC` | 3600                    | 运行中检查最新版本的缓存时长，升级提示每个 MCP 进程最多展示一次 |

## 10. 常见问题

### `BENCHSITE_API_TOKEN is not set`

未配置 Token。请在 Web UI“账户 → API Token”创建 Token，并在 MCP 配置的 `env` 中设置。

### HTTP 401

Token 已过期、被撤销或格式错误。请在“账户 → API Token”中检查状态。

### HTTP 429：每日提交额度耗尽

当天基础额度和奖励余额均已用尽。等待次日零点重置，或联系管理员。

### HTTP 429：活跃任务数达到上限

当前排队或运行中的任务数达到上限，默认最多 3 个。等待已有任务完成后重试。

### `SubmissionPrepError: submission bundle must contain build.sh`

本地 ZIP 校验失败。请确保 `build.sh` 位于 ZIP 根目录，而不是嵌套子目录中。

### `BenchSiteError: HTTP 503：维护模式`

站点处于维护模式，提交功能暂停。等待维护结束后重试。

### 任务一直处于 `queued`

使用 `list_runners` 检查目标硬件是否存在在线 Runner。硬件型号没有在线 Runner 时，任务可能持续排队。

### SHA-256 去重导致重复上传返回旧任务

控制平面按 ZIP 内容哈希去重。需要创建新提交时，修改 ZIP 内容后重新上传，即使只是修改注释也可以。

### MCP 服务器启动超时

OpenCode 默认 MCP 启动超时为 5 秒。首次 pip 安装或 uvx 解析依赖通常需要更长时间。建议设置：

```json
"timeout": 120000
```

也可以预先通过 pip 安装 `benchsite-mcp`。

### uvx 方案反复超时

uvx 每次启动都需要解析并缓存依赖，即使依赖已经缓存也有初始化开销。如果环境已安装 Python 3.10+，推荐使用 pip 安装方案，后续启动可以直接执行。

### `upgrade_notice`

当前配置绕过了自动升级，或者 MCP 进程在新版本发布前已经启动。保存工作后重启 MCP 服务，让新版启动器先更新再启动。

## 11. 相关资源

- [CANNBench 文档首页](https://cannbench.com/docs)
- [提交校验与评测约束](https://cannbench.com/docs/submission-validation)
- [CLI 接入指南](https://cannbench.com/docs/cli)
- [榜单方案与聚合规则](https://cannbench.com/docs/leaderboard)
- [CANNBench 仓库](https://gitcode.com/cann/cann-bench)
- [CANNBench 示例代码](https://gitcode.com/cann/cann-bench/tree/master/examples)
- [CANNBench 技术报告](https://gitcode.com/cann/cann-bench/blob/master/docs/technical-report.pdf)
