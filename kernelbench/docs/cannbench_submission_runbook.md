# CANNBench 提交流程手册

本文记录一条可复用的 CANNBench 提交流程。内容覆盖提交包布局、目标 Runner 构建、接口检查、平台提交、结果轮询、失败诊断和资源清理。

平台版本、目标硬件、在线 Runner、评分配置和提交额度都属于动态信息。每次提交前都要从 CANNBench API 或提交页面重新读取这些值。

## 1. 本次失败的根因和修复

上一次 Exp 提交的 ZIP 可以通过网站格式校验，`setup.py bdist_wheel` 也打印了 wheel 生成信息，平台仍报告 `compile_rc_1`。平台编译日志显示 wheel 文件名为：

```text
cannbench_level1_level2_baseline-0.1.0-py3-none-any.whl
```

Runner 需要在 `dist/` 中发现名称匹配 `cann_bench*.whl` 的 wheel。修复后的工程使用以下包名和构建方式：

```text
cann_bench-1.0.0-py3-none-any.whl
```

这次修复后的包在目标镜像中完成了构建、安装和接口导入，平台也完成了 compile、correctness、performance 和 archive 四个阶段。

## 2. 提交包的固定布局

Triton-Ascend 和 TileLang 的精简工程采用下面的 ZIP 根目录布局。Ascend C 工程可以增加 CMake 和 C++ 文件，但下面三个入口仍然需要保留。

```text
submission/
├── build.sh
├── setup.py
└── cann_bench/
    ├── __init__.py
    ├── <operator>.py
    └── backends/              # 可选的后端实现目录
```

ZIP 根目录需要直接包含 `build.sh`、`setup.py` 和 `cann_bench/`。使用一层公共外层目录也可以由网站归一化，但直接根目录更容易排查。

### 2.1 `setup.py` 的包名

包名必须是 `cann_bench`，这样 Runner 才能发现标准 wheel 名称。

```python
from setuptools import find_packages, setup

setup(
    name="cann_bench",
    version="1.0.0",
    packages=find_packages(),
)
```

不要使用 `cannbench-level1-level2-baseline` 这类项目描述作为 Python distribution name。项目描述可以写在文档或提交标签中。

### 2.2 `build.sh` 的标准实现

```bash
#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p dist
python3 -m pip wheel . --no-deps --no-build-isolation -w dist

wheel_count="$(find dist -maxdepth 1 -type f -name 'cann_bench*.whl' | wc -l)"
test "$wheel_count" -eq 1
```

`build.sh` 必须返回零，并且 `dist/` 中应当恰好有一个 `cann_bench*.whl`。构建缓存、旧 wheel 和 `*.egg-info` 应在打包前从临时构建目录中清理。

### 2.3 公开接口

选中的算子必须从 `cann_bench/__init__.py` 导出。以 Exp 为例：

```python
from .elementwise import exp

__all__ = ["exp"]
```

函数名、参数名、默认值、返回结构、shape、dtype 和设备行为必须与任务的 `proto.yaml` 一致。平台根据 `__init__.py` 识别公开函数，私有函数和未导出的模块不会成为可选算子。

## 3. 提交前准备

### 3.1 重新读取动态元数据

提交前重新确认以下内容：

- `benchmark_slug`
- 接受提交的 `benchmark_version`
- `target_hardware`
- 当前在线 Runner
- 当前提交额度
- 聚合码的归属和隐私设置
- 选中的算子名称

CLI 方式可以先执行：

```bash
curl -fsSL https://cannbench.com/api/benchmarks | jq .
curl -fsSL https://cannbench.com/api/meta/runners | jq .
curl -fsSL https://cannbench.com/api/meta/mcp-version | jq .
```

需要鉴权的查询使用：

```bash
export CANN_BENCH_TOKEN='从安全存储注入的 token'
curl -fsSL \
  -H "Authorization: Bearer ${CANN_BENCH_TOKEN}" \
  https://cannbench.com/api/submissions/credits | jq .
```

Token 只放在环境变量或安全存储中，不写入文档、源码、ZIP 和运行日志。

### 3.2 核对算子契约

每个算子在本地都要读取以下文件：

```text
kernelbench/official-tasks/<level>/<operator>/desc.md
kernelbench/official-tasks/<level>/<operator>/proto.yaml
kernelbench/official-tasks/<level>/<operator>/cases.yaml
kernelbench/official-tasks/<level>/<operator>/golden.py
```

逐项核对函数签名、属性默认值、dtype、shape、边界分支、误差阈值和所有公开测例。`selected_operators` 只能使用当前 Benchmark 中的正式函数名。

## 4. 本地验证门禁

所有门禁都在上传前完成。运行记录放在 `/tmp` 或其他 Git 忽略的目录中。

### 4.1 静态检查

```bash
bash -n submission/build.sh
python3 -m compileall -q submission/cann_bench
```

仓库级修改还要按当前 `AGENTS.md` 执行 `ruff`、`pytest` 和 `pre-commit` 要求。CANNBench 专属代码、测试和打包工具保持在 `kernelbench/` 下。

### 4.2 目标镜像构建检查

在与目标 Runner 兼容的 CANN 镜像中，从干净目录执行：

```bash
cd submission
python3 -m pip wheel . --no-deps --no-build-isolation -w dist
find dist -maxdepth 1 -type f -name 'cann_bench*.whl' -print
```

输出应当只有一个 `cann_bench*.whl`。随后安装到干净目录并检查接口：

```bash
install_dir="$(mktemp -d)"
python3 -m pip install --no-deps --target "$install_dir" dist/cann_bench*.whl
PYTHONPATH="$install_dir" python3 - <<'PY'
import inspect
import cann_bench

print(inspect.signature(cann_bench.exp))
print(cann_bench.__file__)
PY
```

不要只看 `setup.py` 的末尾日志。必须确认 wheel 文件存在、安装命令返回零、导入成功并且签名正确。

### 4.3 ZIP 校验

```bash
python3 .agents/skills/cannbench-operator-workflow/scripts/validate_submission.py /tmp/submission.zip
python3 .agents/skills/cannbench-operator-workflow/scripts/validate_skill.py --archive /tmp/submission.zip
unzip -t /tmp/submission.zip
sha256sum /tmp/submission.zip
```

ZIP 中不得包含以下内容：

- `build/`
- `dist/` 中的旧构建产物
- `*.egg-info/`
- `__pycache__/`
- `*.pyc`、`*.pyo`
- CSV、JSON、日志、profiling 文件和临时结果
- Token、Authorization 头和 Cookie

网站格式校验只覆盖 ZIP 结构和安全限制。它不能代替 Runner 上的构建、安装、精度和性能检查。

### 4.4 NPU 正确性和性能检查

NPU 启动或重试前必须重新读取共享超节点规则，并执行其中要求的 `cluster.py mode` 和 `cluster.py scope`。资源申请、队列、影子登记、容器和释放动作都以共享规则为准，不在项目文档中写死节点。

正确性检查需要覆盖所有公开测例和边界 shape，并使用独立 PyTorch 参考。性能检查需要预热、同步 NPU、分离编译和计时阶段，避免把异步执行时间当成算子耗时。

## 5. CLI 提交模板

下面的字段与当前 Web 提交表单保持一致。`implementation_language` 使用 `triton_ascend`，不要填写 `triton`。`selected_operators` 是 JSON 字符串，不能写成裸字符串 `exp`。

```bash
#!/usr/bin/env bash
set -euo pipefail

: "${CANN_BENCH_TOKEN:?请先设置 CANN_BENCH_TOKEN}"

curl -fsS \
  -X POST https://cannbench.com/api/submissions \
  -H "Authorization: Bearer ${CANN_BENCH_TOKEN}" \
  -F "file=@/tmp/submission.zip" \
  -F "source=cli" \
  -F "benchmark_slug=official-tasks" \
  -F "benchmark_version=2.1.1" \
  -F "target_hardware=910c" \
  -F "implementation_language=triton_ascend" \
  -F "selected_operators=[\"exp\"]" \
  -F "job_tag=kernelbench-exp-validation" \
  -F "aggregation_token=${CANN_BENCH_AGGREGATION_TOKEN}" \
  -F "is_private=true"
```

提交前把示例版本、硬件、算子、标签和聚合码替换成当前 API 返回的值。首次验证建议使用私有提交。提交响应中的 `job.id`、`submission.id`、`content_hash` 和额度信息要保存到 Git 忽略的运行目录。

如果服务返回 `WEB-SUBMIT-003 selected_operators: invalid JSON`，检查 multipart 字段是否是 `["exp"]` 这种 JSON 字符串。若服务返回 `invalid implementation_language`，使用页面提供的枚举值，例如 `triton_ascend`、`tilelang`、`ascendc`、`mixed` 或 `other`。

## 6. 轮询和结果确认

拿到 `job_id` 后持续查询到终态。以下状态都属于终态：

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

基础轮询命令：

```bash
job_id='从提交响应读取'
while true; do
  job_json="$(curl -fsS \
    -H "Authorization: Bearer ${CANN_BENCH_TOKEN}" \
    "https://cannbench.com/api/jobs/${job_id}?detail=summary")"
  printf '%s\n' "$job_json" > "/tmp/${job_id}.json"
  status="$(printf '%s' "$job_json" | python3 -c 'import json,sys; print(json.load(sys.stdin)["job"]["status"])')"
  printf 'status=%s\n' "$status"
  case "$status" in
    succeeded|validation_failed|prepare_failed|compile_failed|correctness_failed|performance_failed|archive_failed|timed_out|infra_error|canceled|cancelled|failed)
      break
      ;;
  esac
  sleep 10
done

curl -fsS -H "Authorization: Bearer ${CANN_BENCH_TOKEN}" \
  "https://cannbench.com/api/jobs/${job_id}/logs" > "/tmp/${job_id}-logs.json"
curl -fsS -H "Authorization: Bearer ${CANN_BENCH_TOKEN}" \
  "https://cannbench.com/api/jobs/${job_id}/results" > "/tmp/${job_id}-results.json"
curl -fsS -H "Authorization: Bearer ${CANN_BENCH_TOKEN}" \
  "https://cannbench.com/api/jobs/${job_id}/artifacts" > "/tmp/${job_id}-artifacts.json"
```

只有 `succeeded` 才能记录为成功。确认 `passed_cases`、`failed_cases`、精度通过数、性能测例数和最终分数。几何平均加速比、相对硬件基线加速比和总分属于不同指标，不能相互替代。

## 7. 按阶段诊断

| 阶段或错误 | 首先检查 | 常见修复 |
|---|---|---|
| 网站返回 `WEB-ZIP-*` | ZIP 根目录、路径、扩展名、符号链接和大小 | 从干净临时目录重建 ZIP |
| `invalid implementation_language` | 字段枚举值 | 使用 `triton_ascend`、`tilelang`、`ascendc`、`mixed` 或 `other` |
| `WEB-SUBMIT-003 ... invalid JSON` | `selected_operators` 的 multipart 内容 | 使用 `["exp"]`，不要使用 `exp` |
| `compile_rc_1` 且日志生成了 wheel | wheel 名称、`build.sh` 返回码和安装导入 | 将 distribution name 改为 `cann_bench`，用 `pip wheel` 并检查 `dist/cann_bench*.whl` |
| `compile_failed` 且没有 wheel | Python、setuptools、wheel、CANN 依赖和构建脚本 | 在目标镜像中重现 `bash build.sh` |
| `correctness_failed` | schema、dtype、shape、边界分支和独立参考 | 逐测例对照 `golden.py`，修复接口或数值路径 |
| `performance_failed` | NPU 同步、预热、编译缓存和主机调度 | 分离编译与计时，确认所有计时点同步 |
| `queued` 长时间不变 | 在线 Runner、额度和活跃任务数 | 查询当前 Runner 和 job 状态，不重复提交 |

失败后先下载 `logs`、`results` 和 `artifacts`，再修改实现。不要用改变标签或重复上传相同 ZIP 的方式代替失败阶段的复现。

## 8. 资源清理

评测结束或取消后，按照共享超节点规则确认：

1. 本次作业进程已经退出。
2. 目标容器中没有残留 `torchrun`、benchmark 或内核进程。
3. `npu-smi info` 没有本次作业的 NPU 进程。
4. 队列或影子记录按原通道完成释放。
5. 只有自己创建且确认归属的容器才执行停止和删除。
6. SSH 反向隧道和临时代理在所有 API、日志和结果下载完成后关闭。

不要按照账号批量杀进程，也不要依据一次看板快照判断其他任务归属。节点失联、进程归属不清或状态未知时暂停清理并报告。

## 9. 运行记录和 Git 边界

推荐把运行记录写入以下目录：

```text
/tmp/cannbench-runs/<job_id>/
├── package.sha256
├── submission.json
├── job.json
├── logs.json
├── results.json
└── artifacts.json
```

这些文件用于复盘，不应提交到 Git。`kernelbench/` 与主仓库运行时隔离，CANNBench 代码、测试和打包工具全部放在 `kernelbench/`。主仓库提交前执行：

```bash
git status --short
git diff --check
git ls-files | grep -E '\.(csv|json|log)$' || true
```

发现实验结果文件时，将它们移到 Git 忽略目录。Token、wheel、设备日志和平台原始响应也保持在忽略目录中。

## 10. 最终交付检查表

- [ ] 已读取当前 `AGENTS.md` 和共享超节点规则。
- [ ] 已重新查询 Benchmark 版本、目标硬件、Runner 和额度。
- [ ] ZIP 根目录包含 `build.sh`、`setup.py` 和 `cann_bench/`。
- [ ] `setup.py` 的 distribution name 是 `cann_bench`。
- [ ] `build.sh` 使用 `pip wheel` 并验证唯一的 `dist/cann_bench*.whl`。
- [ ] wheel 已在目标镜像中安装，并成功导入精确的公开签名。
- [ ] `validate_submission.py`、`validate_skill.py` 和 `unzip -t` 全部通过。
- [ ] 所选算子名称与 Benchmark schema 完全一致。
- [ ] `implementation_language` 使用平台枚举值。
- [ ] `selected_operators` 以 JSON 字符串提交。
- [ ] job 已轮询到终态，并保存结果与日志到忽略目录。
- [ ] 只将 `succeeded` 记录为成功。
- [ ] 任务结束后已确认 NPU 无残留并释放资源。
