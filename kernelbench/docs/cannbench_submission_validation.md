# CANNBench 提交校验与评测约束

> 来源：[CANNBench 提交校验与评测约束](https://cannbench.com/docs/submission-validation)
> 整理日期：2026-12-26

## 1. 文档概要

CANNBench 在接收算子提交时，会先执行网站侧校验。ZIP 通过网站校验后，Runner 才会下载归一化后的提交包，并交由当前部署的 `cann-bench` 版本执行构建、安装、接口发现、精度、性能和运行行为评测。

**重要边界**：通过 CANNBench 网站校验，只表示提交包满足上传阶段的格式和安全要求，不代表源码一定能编译、安装成功或通过算子评测。

## 2. 校验职责边界

| 阶段 | 负责方 | 主要检查内容 |
|---|---|---|
| 提交进入评测前 | CANNBench 网站 | ZIP 安全、资源限制、目录布局、Benchmark 版本、算子选择、安全扫描 |
| 网站校验通过后 | 当前部署的 `cann-bench` | 源码构建、wheel 安装、接口发现、精度、性能、运行行为 |

## 3. 规则编号与错误信息

### 3.1 规则编号

- `WEB-ZIP-*`：ZIP 格式、资源限制、路径和网站支持布局。
- `WEB-SUBMIT-*`：Benchmark 版本约束、算子选择和安全扫描。

### 3.2 错误信息格式

拒绝信息应包含以下内容：

```text
[规则编号] 问题位置 · expected: 期望 · actual: 实际 · fix: 修复建议
```

网站会尽量一次性返回同一阶段中能够独立判断的问题。无法打开 ZIP 等前置失败会阻止后续检查。

## 4. ZIP 资源与路径规则

| 规则 | 约束 | 修复方式 |
|---|---|---|
| `WEB-ZIP-001` | 必须是有效 ZIP，压缩后不超过 10 MiB | 删除构建缓存和无关产物后重新创建 ZIP |
| `WEB-ZIP-002` | 最多 5000 个条目，解压后总大小不超过 500 MiB | 精简源码和生成文件，不提交依赖缓存 |
| `WEB-ZIP-003` | 路径不得包含 `..`，不得以 `/` 或 `\` 开头 | 仅使用提交根目录内的相对路径 |
| `WEB-ZIP-004` | 不允许符号链接 | 将链接目标作为普通文件纳入提交 |
| `WEB-ZIP-005` | 路径深度不超过 16 层，单个文件名不超过 255 个字符 | 缩短并扁平化目录结构 |
| `WEB-ZIP-006` | 文件扩展名必须在网站允许列表中 | 删除无关文件或转换为允许的源码、包格式 |

### 4.1 允许的普通文件扩展名

```text
.cpp  .cc  .cxx  .h  .hpp
.yaml .yml .md .txt .json
.cmake .sh .bash .ini .proto
.py .temp .info .1 .asc
.so .o .whl
```

此外还允许：

- 无扩展名文件。
- 单段 dotfile，例如 `.gitignore` 这类单段隐藏文件。
- `.run` 文件，但必须位于 `dist/` 目录下，且文件名满足以下任一模式：
  - `cann_bench*.run`
  - `custom_opp_payload*.run`

## 5. 目录归一化与支持布局

### 5.1 外层目录归一化

ZIP 可以有以下两种形式：

1. ZIP 根目录直接包含工程内容。
2. 所有文件共同位于一层或多层外层目录中。

网站会移除所有文件共有的外层目录，使工程文件位于归一化 ZIP 根目录。如果 ZIP 中存在多个互不共享工程根目录的目录，网站不会猜测应该选择哪一个。

### 5.2 ACLNN / direct-launch 布局

规则编号：`WEB-ZIP-007`

归一化后的内容至少应满足以下结构之一：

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

### 5.3 TileLang / Triton-Ascend 布局

```text
submission/
├── build.sh
├── setup.py
└── cann_bench/
    ├── __init__.py
    └── <operator>.py
```

### 5.4 推荐的起始示例

建议从 `cann-bench` 仓库中的以下示例开始准备提交：

- `aclnn_launch_example`
- `direct_launch_example`
- `tilelang_cann_example`
- `triton_ascend_cann_example`

## 6. manifest 与 Benchmark 版本约束

### 6.1 `manifest.yaml` / `manifest.yml`

规则编号：`WEB-ZIP-008`

- manifest 文件是可选的。
- 如果存在，必须能够解析为 YAML mapping。
- Benchmark 和版本以提交页面或 API 参数为准。
- ZIP 内同名字段不能覆盖页面选择的 Benchmark 和版本。

### 6.2 版本额外约束

规则编号：`WEB-SUBMIT-001`

每个 Benchmark 版本可以在 `submission_rules` 中声明：

- `required_files`
- `optional_files`
- 一组或多组 `accepted_layouts`

ZIP 必须同时满足：

1. 通用网站布局规则。
2. 当前 Benchmark 版本的额外约束。

具体的额外要求会在提交页面展示。系统兼容历史 `submission_contract` 字段，新清单建议使用 `submission_rules`。

## 7. 算子发现与选择

规则编号：`WEB-SUBMIT-003`

提交时必须满足以下要求：

- 至少选择一个待评测算子。
- 算子名称必须属于当前 Benchmark。
- 同一个算子不能通过不同别名重复选择。

### 7.1 公开接口发现方式

提交页面会从 `cann_bench/__init__.py` 识别以下公开接口：

```python
def name(...)
```

或：

```python
from .module import name
```

以下划线开头的函数或模块不会作为可选算子展示。识别出的名称还必须与当前 Benchmark schema 中的函数名匹配。

## 8. 安全扫描

规则编号：`WEB-SUBMIT-002`

当部署启用提交安全扫描器时：

- 扫描器不得报告禁止文件或禁止内容。
- 拒绝结果会返回可公开的问题摘要。
- 如果扫描器提供文件路径，错误信息也会包含该路径。
- 安全扫描策略可能独立于 `cann-bench` evaluator 更新。

## 9. 提交接受后的评测边界

ZIP 通过网站校验后，Runner 才会下载归一化 ZIP。后续检查全部由当前部署的 `cann-bench` 版本负责，包括：

- 构建
- 安装
- 接口发现
- 精度
- 性能
- 运行行为

这些评测约束不属于网站上传校验规则。进一步的算子评测输入与接口要求，参见 [`cann-bench` 评测输入与接口规范](https://gitcode.com/cann/cann-bench/blob/master/docs/spec/submission_spec.md)。

## 10. 提交前检查清单

### 10.1 ZIP 包检查

- [ ] ZIP 文件可以正常解压。
- [ ] 压缩后大小不超过 10 MiB。
- [ ] 条目数量不超过 5000 个。
- [ ] 解压后总大小不超过 500 MiB。
- [ ] 所有路径都是相对路径。
- [ ] 路径不含 `..`，不以 `/` 或 `\` 开头。
- [ ] 不包含符号链接。
- [ ] 路径深度不超过 16 层。
- [ ] 文件名长度不超过 255 个字符。
- [ ] 文件扩展名属于允许列表。
- [ ] `.run` 文件只位于 `dist/`，且名称符合规则。

### 10.2 工程布局检查

- [ ] ZIP 根目录归一化后只对应一个工程根目录。
- [ ] 工程匹配 ACLNN / direct-launch 或 TileLang / Triton-Ascend 支持布局。
- [ ] `cann_bench/__init__.py` 存在并可被提交页面识别。
- [ ] 构建脚本、`setup.py` 或其他 Benchmark 版本要求的文件齐全。

### 10.3 算子和版本检查

- [ ] 已选择至少一个待评测算子。
- [ ] 算子名称属于当前 Benchmark。
- [ ] 没有通过不同别名重复选择同一算子。
- [ ] 公开接口名称与当前 Benchmark schema 函数名一致。
- [ ] `manifest.yaml` 或 `manifest.yml` 如存在，能够解析为 YAML mapping。
- [ ] 已核对当前 Benchmark 版本的 `required_files`、`optional_files` 和 `accepted_layouts`。

### 10.4 评测能力检查

网站校验通过后，还应在本地或 CI 中单独验证：

- [ ] 源码可以构建。
- [ ] wheel 或目标包可以安装。
- [ ] 接口可以正确发现。
- [ ] 精度测试通过。
- [ ] 性能测试达到预期。
- [ ] 运行行为符合 `cann-bench` 接口规范。

## 11. 规则变更要求

如果新增或修改提交校验规则，应同步完成以下工作：

1. 分配或更新 `WEB-ZIP-*` / `WEB-SUBMIT-*` 编号。
2. 同步更新本页面、后端校验器和 API 类型。
3. 添加合法 ZIP 和非法 ZIP 测试。
4. 不在 BenchSite 重新定义 `cann-bench` 的构建、接口或运行行为约束。

## 12. 面向提交者的简化流程

```mermaid
flowchart TD
    A[准备算子工程] --> B[按支持布局整理目录]
    B --> C[检查 ZIP 资源与路径]
    C --> D[选择 Benchmark 和算子]
    D --> E[网站提交校验]
    E -->|失败| F[根据 WEB-ZIP 或 WEB-SUBMIT 修复]
    F --> E
    E -->|通过| G[Runner 下载归一化 ZIP]
    G --> H[cann-bench 构建与安装]
    H --> I[接口、精度、性能和运行评测]
```

## 13. 参考链接

- [CANNBench 提交校验与评测约束](https://cannbench.com/docs/submission-validation)
- [CANNBench 仓库](https://gitcode.com/cann/cann-bench)
- [CANNBench 示例代码](https://gitcode.com/cann/cann-bench/tree/master/examples)
- [`cann-bench` 评测输入与接口规范](https://gitcode.com/cann/cann-bench/blob/master/docs/spec/submission_spec.md)
- [CANNBench 提交页面](https://cannbench.com/submit)
