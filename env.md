## 运行环境

### 镜像环境

| 项目 | CANN 9.1 环境 | 
| --- | --- | 
| 镜像 | `hyper-parallel-npu:cann9.1.0-torch214` |
| 镜像 ID | `3517e0942670` |
| 完整镜像摘要 | `3517e09426708aad1fcc8f04e005341bd2e6dc79c2e8326718b93de27daabe06` | 
| 大小 | 15.3 GB | 15.4 GB |
| CANN | 9.1.0 | 9.2.1 |
| Python | 3.12.13 | 3.12.16 |
| 硬件 / 架构 | Ascend910 / AArch64 |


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


1. 共享目录为 `/home/jianzhnie/llmtuner`，离线 Python 包位于 `/home/jianzhnie/llmtuner/wheels/local`。 
2. 使用 `docker exec hyper-parallel-cann9.1-env bash -lc '...'` 执行。
3. 容器离线安装依赖，所需包由宿主机下载至 `/home/jianzhnie/llmtuner/wheels`。