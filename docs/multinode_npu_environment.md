## 环境

| 项目 | 预期配置（运行前核实实际值） |
| --- | --- |
| 镜像 / 容器 | `hyper-parallel-npu:cann9.1.0-torch29` / `hyper-parallel-env` |
| 硬件 / 软件 | 8×Ascend910、CANN 9.1.0、torch / torch-npu|

从 `available_nodes.txt` 选择节点，在宿主机确认 8 卡空闲，并核对容器、挂载、
设备及依赖版本；不能仅凭容器内 `npu-smi` 判断占用。使用
`docker exec hyper-parallel-env bash -lc '...'` 执行。容器离线安装依赖，
所需包由宿主机下载至 `/home/jianzhnie/llmtuner/wheels`。
