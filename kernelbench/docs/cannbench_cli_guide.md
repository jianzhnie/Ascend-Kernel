# CANNBench CLI 接入指南

> 来源：[CANNBench CLI 接入指南](https://cannbench.com/docs/cli)
> 整理日期：2026-12-26

## 1. 适用场景

CANNBench CLI 通过 Bash 脚本直接调用 BenchSite REST API，提交算子 ZIP 并轮询评测结果。它适合以下场景：

- CI/CD 流水线自动提交。
- 不希望配置 MCP 的环境。
- 需要使用标准 `curl` 和 Shell 脚本接入。

CLI 接入需要先在 [CANNBench 账户页](https://cannbench.com/account)生成 Token，并导出为环境变量：

```bash
export CANN_BENCH_TOKEN='your-token'
```

不要将真实 Token 写入代码仓库、脚本文件或 CI 日志。

## 2. CLI 工作流程

```mermaid
flowchart TD
    A[生成 CANNBench Token] --> B[导出 CANN_BENCH_TOKEN]
    B --> C[准备包含 build.sh 的 ZIP]
    C --> D[运行提交脚本]
    D --> E[获得 job_id]
    E --> F[运行结果轮询脚本]
    F --> G[保存 job、日志和评测产物]
```

## 3. 提交配置

CLI 页面生成脚本时可以配置以下字段：

| 配置项 | 说明 |
|---|---|
| 评测集 | 选择目标 Benchmark，脚本中对应 `benchmark_slug` |
| 目标硬件 | 当前页面支持 `910C`、`950PR`、`950DT`，默认选择 `910C` |
| 提交标签 | 写入 `job_tag`，用于标记本次运行 |
| 团队聚合码 | 写入 `aggregation_token`，用于榜单方案聚合 |
| 私有提交 | 写入 `is_private=true`，启用后提交不在公开页面展示 |

页面生成的脚本会把这些配置固化为默认值，也可以在运行时通过参数覆盖提交 ZIP 和评测集。

## 4. 前置条件

### 4.1 Token

在 CANNBench 账户页生成 Token，然后在当前 Shell 中设置：

```bash
export CANN_BENCH_TOKEN='cnb_...'
```

提交脚本会检查该变量是否为空。未设置时会直接退出，不会发起请求。

### 4.2 提交 ZIP

提交文件必须是存在的 ZIP，并且应满足 CANNBench 的提交布局要求：

- ZIP 根目录必须包含 `build.sh`。
- 建议基于 `cann-bench/examples` 中的示例工程准备提交。
- Runner 会在 NPU 环境中执行 `build.sh`，安装生成的 wheel，然后运行评测。

更完整的 ZIP 格式、目录布局和安全限制见 [提交校验文档](https://cannbench.com/docs/submission-validation)。

## 5. 提交脚本

### 5.1 用法

```bash
bash benchsite-submit.sh [submission.zip] [benchmark_slug]
```

- 第一个参数是提交 ZIP，默认值为 `submission.zip`。
- 第二个参数是评测集 slug，可覆盖脚本生成时选择的默认值。
- 运行前必须导出 `CANN_BENCH_TOKEN`。

### 5.2 请求内容

脚本向以下接口发起 `POST` 请求：

```text
POST https://cannbench.com/api/submissions
```

请求使用 `multipart/form-data`，并携带以下字段：

| 字段 | 说明 |
|---|---|
| `file` | 提交 ZIP |
| `source` | 固定为 `cli` |
| `benchmark_slug` | 评测集 slug |
| `target_hardware` | 目标硬件，例如 `910c` |
| `job_tag` | 本次评测标签 |
| `aggregation_token` | 榜单方案聚合码 |
| `is_private` | 是否私有提交 |

认证方式是：

```http
Authorization: Bearer $CANN_BENCH_TOKEN
```

### 5.3 可直接修改的提交脚本模板

```bash
#!/usr/bin/env bash
set -euo pipefail

# 用法：bash benchsite-submit.sh [submission.zip] [benchmark_slug]

if [[ -z "${CANN_BENCH_TOKEN:-}" ]]; then
  echo "CANN_BENCH_TOKEN is unset or empty." >&2
  echo "请先生成 Token 并执行：export CANN_BENCH_TOKEN='<your-token>'" >&2
  exit 1
fi

BENCHSITE_URL='https://cannbench.com'
SUBMISSION_ZIP="${1:-submission.zip}"
DEFAULT_BENCHMARK_SLUG='kernel-bench'
BENCHMARK_SLUG="${2:-$DEFAULT_BENCHMARK_SLUG}"
TARGET_HARDWARE='910c'
JOB_TAG='Agent CLI'
AGGREGATION_TOKEN='<your-aggregation-token>'
PRIVATE_SUBMISSION=false

# 页面生成脚本可能会把此值预填为类似 current-user-id untagged 的聚合码。
# 请以页面当前生成的值为准，不要照抄示例占位符。

if [[ -z "$BENCHMARK_SLUG" ]]; then
  echo "benchmark slug is required." >&2
  echo "usage: $0 [submission.zip] [benchmark_slug]" >&2
  exit 1
fi

if [[ ! -f "$SUBMISSION_ZIP" ]]; then
  echo "submission zip not found: $SUBMISSION_ZIP" >&2
  exit 1
fi

response_file="$(mktemp)"
trap 'rm -f "$response_file"' EXIT

http_status="$(curl -sS -o "$response_file" -w "%{http_code}" \
  -X POST "${BENCHSITE_URL%/}/api/submissions" \
  -H "Authorization: Bearer ${CANN_BENCH_TOKEN}" \
  -F "file=@${SUBMISSION_ZIP}" \
  -F "source=cli" \
  -F "benchmark_slug=${BENCHMARK_SLUG}" \
  -F "target_hardware=${TARGET_HARDWARE}" \
  -F "job_tag=${JOB_TAG}" \
  -F "aggregation_token=${AGGREGATION_TOKEN}" \
  -F "is_private=${PRIVATE_SUBMISSION}")"

if [[ "$http_status" -lt 200 || "$http_status" -ge 300 ]]; then
  echo "submission failed: HTTP $http_status" >&2
  cat "$response_file" >&2
  exit 1
fi

cat "$response_file"
```

脚本成功后，响应中会包含任务 ID。记录该 `job_id`，后续轮询脚本需要使用它。

页面生成的完整脚本在 HTTP 非 2xx 时还会尝试解析 JSON 响应中的 `detail`、`message`、`msg` 和 `loc` 字段，并输出带字段位置的错误信息。上面的模板保留了提交逻辑，错误分支使用原始响应输出，便于作为最小化脚本模板使用。

## 6. 结果轮询脚本

### 6.1 用法

```bash
bash benchsite-results.sh <job_id>
```

页面生成的完整脚本会：

1. 每 10 秒请求一次任务状态。
2. 将任务摘要保存为 `benchsite-results/<job_id>/job.json`。
3. 任务结束后保存日志到 `logs.json`。
4. 保存评测产物索引到 `artifacts.json`。
5. 打印得分、通过用例数、算子数量和各算子结果。

页面生成的完整脚本还会打印当前阶段、失败阶段、失败状态、错误码、错误消息，以及每个算子的用例数、得分和 speedup。

### 6.2 任务状态接口

轮询使用以下接口：

```text
GET https://cannbench.com/api/jobs/<job_id>
```

任务结束后还会请求：

```text
GET https://cannbench.com/api/jobs/<job_id>/logs
GET https://cannbench.com/api/jobs/<job_id>/artifacts
```

### 6.3 终态

页面脚本将以下状态视为终态：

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

### 6.4 可直接使用的轮询脚本模板

以下精简模板保留轮询、落盘与终态判断，省略了页面完整脚本末尾的得分与算子结果打印：

```bash
#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${CANN_BENCH_TOKEN:-}" ]]; then
  echo "CANN_BENCH_TOKEN is unset or empty." >&2
  exit 1
fi

BENCHSITE_URL='https://cannbench.com'
JOB_ID="${1:-}"

if [[ -z "$JOB_ID" ]]; then
  echo "usage: $0 <job_id>" >&2
  exit 1
fi

OUT_DIR="benchsite-results/$JOB_ID"
mkdir -p "$OUT_DIR"
auth_header=(-H "Authorization: Bearer ${CANN_BENCH_TOKEN}")

api_get() {
  curl -fsS "${auth_header[@]}" "${BENCHSITE_URL%/}/api/$1"
}

echo "tracking $JOB_ID"
while true; do
  job_json="$(api_get "jobs/$JOB_ID")"
  printf '%s\n' "$job_json" > "$OUT_DIR/job.json"
  status="$(python3 -c 'import json,sys; print(json.load(sys.stdin)["job"]["status"])' <<<"$job_json")"
  echo "status=$status"

  case "$status" in
    succeeded|validation_failed|prepare_failed|compile_failed|correctness_failed|performance_failed|archive_failed|timed_out|infra_error|canceled|cancelled|failed)
      break
      ;;
  esac
  sleep 10
done

api_get "jobs/$JOB_ID/logs" > "$OUT_DIR/logs.json" || true
api_get "jobs/$JOB_ID/artifacts" > "$OUT_DIR/artifacts.json" || true

echo "saved: $OUT_DIR"
```

## 7. 失败处理与排查

### 7.1 Token 未设置

现象：

```text
CANN_BENCH_TOKEN is unset or empty.
```

处理：

```bash
export CANN_BENCH_TOKEN='<your-token>'
```

### 7.2 ZIP 文件不存在

现象：

```text
submission zip not found: <path>
```

处理：确认脚本参数指向真实存在的 ZIP 文件：

```bash
ls -lh submission.zip
bash benchsite-submit.sh submission.zip kernel-bench
```

### 7.3 HTTP 非 2xx

提交脚本会输出 HTTP 状态码和服务端响应内容。重点检查：

- Token 是否有效。
- Benchmark slug 是否正确。
- 聚合码是否有权限。
- 目标硬件是否可用。
- 站点是否处于维护状态。
- 当前用户是否达到额度或活跃任务上限。

### 7.4 任务长期排队

首先检查目标硬件是否有在线 Runner。目标硬件没有可用 Runner 时，任务可能持续处于排队状态。

### 7.5 SHA-256 去重

控制平面会按 ZIP 内容的 SHA-256 去重。上传内容完全相同的 ZIP 时，服务端可能直接返回已有提交，不会创建新的评测任务。需要新建提交时，应修改 ZIP 内容后重新上传。

## 8. 自动化集成建议

### 8.1 CI/CD 中的安全做法

- 将 `CANN_BENCH_TOKEN` 存入 CI Secret。
- 不在脚本中硬编码真实 Token。
- 禁止在日志中打印完整 Authorization 请求头。
- 将 `job.json`、`logs.json` 和 `artifacts.json` 作为构建产物保存。
- 对 HTTP 状态码和任务终态执行失败判断。
- 对 `validation_failed`、`compile_failed`、`correctness_failed` 和 `performance_failed` 分别记录原因。

### 8.2 建议的流水线步骤

```text
构建提交工程
  → 检查 build.sh 和 ZIP 布局
  → 执行 benchsite-submit.sh
  → 提取 job_id
  → 执行 benchsite-results.sh
  → 归档 job.json、logs.json、artifacts.json
  → 根据最终状态和得分决定流水线结果
```

## 9. 与 MCP 接入的区别

| 方式 | 适合场景 | 接入形式 |
|---|---|---|
| CLI | CI/CD、脚本化任务、简单手动操作 | Bash + `curl` + REST API |
| MCP | AI Agent 自动获取任务描述、提交、查询和分析 | 本地 stdio MCP 适配层 |

CLI 只负责脚本化调用 API。算子源码布局、ZIP 校验、构建、精度和性能评测仍由 CANNBench 及 Runner 负责。

## 10. 相关链接

- [CANNBench CLI 接入指南](https://cannbench.com/docs/cli)
- [CANNBench 账户页](https://cannbench.com/account)
- [CANNBench 提交页面](https://cannbench.com/submit)
- [提交校验与评测约束](https://cannbench.com/docs/submission-validation)
- [CANNBench 仓库](https://gitcode.com/cann/cann-bench)
- [CANNBench 示例代码](https://gitcode.com/cann/cann-bench/tree/master/examples)
