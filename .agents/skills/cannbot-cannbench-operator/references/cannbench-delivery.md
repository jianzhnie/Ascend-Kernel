# CANNBench 交付、评分与榜单细则参考

## 1. 网站接受的归一化 ZIP 布局

ZIP 根目录可以直接包含工程文件，也可以共同包在一层或多层外层目录里（网站会移除共同外层目录；多个不共享根目录则报错）。归一化后须至少匹配以下一种布局，并同时满足当前 Benchmark `submission_rules`（兼容旧字段 `submission_contract`）中的 `required_files`、`optional_files`、`accepted_layouts`。

布局 A（ACLNN / direct-launch）：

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

布局 B（TileLang / Triton-Ascend）：

```text
submission/
├── build.sh
├── setup.py
└── cann_bench/
    ├── __init__.py
    └── <operator>.py
```

推荐从 `cann-bench` 仓库 `examples` 下的 `aclnn_launch_example`、`direct_launch_example`、`tilelang_cann_example` 或 `triton_ascend_cann_example` 起步。Runner 在 NPU 上执行 `build.sh`，安装生成的 wheel，再发现接口并运行评测。

## 2. 网站上传校验红线与规则编号

| 规则 | 约束 | 常见修法 |
|---|---|---|
| `WEB-ZIP-001` | 有效 ZIP，压缩后 ≤ 10 MiB | 删除构建缓存、临时二进制和无关大文件 |
| `WEB-ZIP-002` | ≤ 5000 条目，解压后 ≤ 500 MiB | 精简生成文件与依赖缓存 |
| `WEB-ZIP-003` | 路径不含 `..`，不以 `/` 或 `\` 开头 | 只用包内相对路径 |
| `WEB-ZIP-004` | 不允许符号链接 | 复制真实文件代替链接（注意软链接到源码树外部会违规或丢文件） |
| `WEB-ZIP-005` | 深度 ≤ 16 层，单文件名 ≤ 255 字符 | 扁平化目录 |
| `WEB-ZIP-006` | 扩展名在允许列表内 | 允许 `.cpp .cc .cxx .h .hpp .yaml .yml .md .txt .json .cmake .sh .bash .ini .proto .py .temp .info .1 .asc .so .o .whl`，以及无扩展名文件和单段 dotfile；`.run` 仅在 `dist/` 下且匹配 `cann_bench*.run` 或 `custom_opp_payload*.run` |
| `WEB-ZIP-007` | 归一化后匹配受支持布局 | 核对 `build.sh`、`setup.py` 和 `cann_bench/` |
| `WEB-ZIP-008` | `manifest.yaml` / `manifest.yml` 可选，存在时须为可解析 YAML mapping | Benchmark 与版本以页面/API 参数为准，ZIP 内字段不能覆盖 |
| `WEB-SUBMIT-001` | 满足 `submission_rules` 额外约束 | 查看提交页列出的当前版本额外要求 |
| `WEB-SUBMIT-002` | 启用安全扫描时不得报告禁止文件/内容 | 按返回的文件路径与摘要清理 |
| `WEB-SUBMIT-003` | 至少选一个算子；属于当前 Benchmark；不可别名重复选择；公开接口与 schema 函数名匹配 | 从 `cann_bench/__init__.py` 顶层 `def` 或 `from .mod import name` 导出非下划线函数 |

错误格式通常为 `[规则编号] 问题位置 · expected: 期望 · actual: 实际 · fix: 修复建议`。通过网站校验不等于能编译或通过精度评测。

## 3. 提交、轮询与产物接口

认证头：`Authorization: Bearer ${CANN_BENCH_TOKEN}`。

CLI 提交（`multipart/form-data`）：

```bash
curl -sS -X POST "https://cannbench.com/api/submissions" \
  -H "Authorization: Bearer ${CANN_BENCH_TOKEN}" \
  -F "file=@submission.zip" \
  -F "source=cli" \
  -F "benchmark_slug=official-tasks" \
  -F "target_hardware=910c" \
  -F "job_tag=<descriptive-tag>" \
  -F "aggregation_token=<aggregation-code>" \
  -F "is_private=true"
```

- 字段名：`file`、`source=cli`、`benchmark_slug`、`target_hardware`、`job_tag`、`aggregation_token`、`is_private`。
- 非 2xx 时读取响应 JSON 的 `detail`（可能是列表或嵌套 dict，含 `msg`/`message` 与 `loc`）。
- 终态集合：`succeeded`、`validation_failed`、`prepare_failed`、`compile_failed`、`correctness_failed`、`performance_failed`、`archive_failed`、`timed_out`、`infra_error`、`canceled`、`cancelled`、`failed`。
- 结束后拉取：
  - `GET /api/jobs/<job_id>` → `job.json`
  - `GET /api/jobs/<job_id>/logs` → `logs.json`
  - `GET /api/jobs/<job_id>/artifacts` → `artifacts.json`

MCP 对应关系：`submit_kernel`（目录自动打包 ZIP 或直接传 ZIP）、`get_job_status`、`get_job`、`get_job_results`、`get_job_logs`、`get_credits`、`list_runners`、`rerun_hidden_cases`。

配额要点：基础额度每日零点（服务器时间）重置；完成评测并刷新个人最佳给 `+1 bonus`（跨天累积，上限 10）；失败退还；同时最多 3 个排队/运行活跃任务；先扣基础再扣奖励。MCP 页面对“按算子扣 1 额度”与“按次扣 1 额度”的表述存在口径差异，多算子提交用 `get_credits` 实测核对。

## 4. tasks 2.x 评分与 HAP 性能分

当前 tasks 2.x 权重（历史 1.x 为 `0.20/0.30/0/0.50`，不可混用）：

| 维度 | 符号 | 权重 | 说明 |
|---|---|---:|---|
| 编译/运行正确性 | `w_c` | 0.05 | 整份编译失败、无法调度或整算子运行失败为 0；否则按无运行/接口错误测例比例计 |
| 精度正确性 | `w_f` | 0.20 | 逐测例精度通过才计该测例贡献 |
| 全用例通过奖励 | `w_b` | 0.05 | 全部 N 个测例精度通过才得 |
| 性能优化性 | `w_p` | 0.70 | 仅对精度通过测例按硬件锚定性能分加权 |

单算子得分：

```text
EachOperatorScore =
[
  w_c · δ_compile/runtime
  + w_b · δ_all
  + Σ_i δ_precision,i · (w_f + w_p · score_i) / N
] × 100
```

`eq3` 默认硬件锚定性能分（在有效锚点且 `T_cand >= T_HW` 时）：

```text
score_i = (T_baseline,i - T_HW,i)
        / ((T_cand,i - T_HW,i) + (T_baseline,i - T_HW,i))
```

- `T_cand = T_baseline` 时 `score_i = 0.5`；`T_cand = T_HW` 时 `score_i = 1`；该指标不是直接的“相对基线加速比”。
- 若 `T_cand < T_HW`，走 `min(T_HW / T_cand, PER_CASE_SCORE_CAP)`（文档示例 `PER_CASE_SCORE_CAP=3`）。
- 锚点或分母非法时该用例性能项不能判分，不能把异常耗时当有效高分。
- 算子名义满分 100，HAP 奖励可超过 100（文档示例 `OPERATOR_SCORE_CAP=120`）；核对未截断值看 `total_score_uncapped`。实际公式变体（`eq3` / `eq3_log`）、权重档与上限从 Job 的 `perf_metric`、评分 profile 或评测元数据读取。

## 5. 排行榜聚合、版本与对比

- **聚合单位**：方案由全局唯一的聚合码识别，公开榜显示其绑定 Tag；Tag 可重名，一个聚合码只绑定一个 Tag。方案成绩合并同一聚合码下各算子的最佳贡献（支持团队分工刷不同算子）。
- **最佳贡献排序**：先看分数，同分依次比正确性、通过率、通过用例数、完成时间；落后算子贡献立即失效。没有任何活跃贡献的 Job 成为完全失效 Job，不再进榜或递补。
- **改名与拆分**：不能在原聚合码内单独改 Job Tag；需把自己的活跃贡献拆到新聚合码（只填聚合码继承原 Tag，同时填 Tag 绑定新 Tag）。加入已有聚合码需管理者授权。
- **管理权**：归活跃贡献有效分总和最高的用户；平局依次比覆盖算子数、最后完成时间、Job ID。
- **版本规则**：中间版本（如 `2.0` → `2.1`）通常拆分规则体系，公开榜按前两位版本聚合；补丁版本（如 `2.1.0` → `2.1.1`）不拆榜，算子贡献详情仍显示完整版本。版本升级后平台会自动以低优先级把受影响榜单 TOP 10 提交新建 Job 重评（不复制旧分），完成前榜单可能仍显示旧版。
- **私有与 Debug**：`is_private=true` 不进公开任务列表和公开榜；Debug 任务仅维护者可用、强制私有且不更新公开榜。
- **对比与查询**：
  - 网页排行榜：`https://cannbench.com/leaderboard`，先选对评测集、版本、硬件和 Level/子集。
  - 方案对比 Compare（`/workspace/compare`）：选 2–5 个公开方案，同一 `benchmark_slug`、版本和硬件范围；比较综合得分、算子均分、几何平均加速比、对硬件基线加速比、用例通过数及逐算子差异；可导出 HTML。
  - MCP：`get_operator_rank` 查算子排名与相邻条目；`download_aggregation_snapshot(output_path, scheme_code)` 导出小组最佳快照（含 JSON/HTML 报告与有权限查看的源码，不耗评测配额；目录须已存在、目标文件未被占用、校验 SHA-256 与大小、`partial` 时看 `export.missing`；私有提交不纳入导出；首次加载新工具需重启 MCP）。
  - **禁用旧接口**：`GET /api/leaderboard` 已退役，返回 `410 Gone`（`This board is retired...`），不要写进自动化脚本。
