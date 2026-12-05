# Ascend-Kernel NPU 环境配置与验证

本文给出从基础镜像到算子、基准测试及 HCCL 通信验证的完整流程。默认使用单机 8 卡环境；多节点复用同一镜像和 Python 依赖，启动方式见第 8 节。

## 1. 配置基线

以下版本已在 `10.1.0.150` 核实，未实测的组合不能沿用本文的结论。

| 项目 | 配置 |
| --- | --- |
| 硬件 | 8×Ascend910 |
| 宿主机架构 | AArch64 |
| 基础镜像 | `quay.io/ascend/cann:9.2.1-a3-ubuntu22.04-py3.12-devel` |
| 镜像摘要 | `sha256:227d10e8bc22c0bbeec663a562abbac2e33733d76bc3836453675846823c23f1` |
| 容器名 | `hyper-parallel-env` |
| CANN / Python | 9.2.1 / 3.12 |
| 镜像预装 | torch 2.14.0+cpu、torch_npu 2.14.0 |
| 离线补充 | triton-ascend 3.2.1、pytest 8.4.2、ruff 0.17.3 |
| 共享目录 | `/home/jianzhnie/llmtuner` |
| 离线 wheel | `/home/jianzhnie/llmtuner/wheels/local` |

CANN、torch、torch_npu、Triton-Ascend 必须相互兼容。保留镜像预装的 torch 和 torch_npu，不要用 PyPI 通用包覆盖。Torch 2.14 与 Triton-Ascend 3.2.1 的组合需通过第 6、7 节确认；历史 HCCL 报告使用的是同一基础镜像中的 Torch 2.14 环境。

准备以下路径变量，后续命令在仓库根目录执行：

```bash
export NODE=10.1.0.150
export IMAGE=quay.io/ascend/cann:9.2.1-a3-ubuntu22.04-py3.12-devel
export CONTAINER=hyper-parallel-env
export IMAGE_TAR=/home/jianzhnie/llmtuner/hfhub/docker/image/cann.9.2.1-a3-ubuntu22.04-py3.12-devel.tar.gz
export REPO=/home/jianzhnie/llmtuner/llm/Ascend-Kernel
export WHEEL_DIR=/home/jianzhnie/llmtuner/wheels/local
export TORCH214_WHEEL_DIR=/home/jianzhnie/llmtuner/wheels/torchtitan-npu-2.14
export DEPLOY_REPO=/home/jianzhnie/llmtuner/llm/ascend-llm-ops
```

## 2. 宿主机检查与节点选择

节点列表可参考 `/home/jianzhnie/llmtuner/llm/hyper-parallel/node_list2.txt`。先检查候选节点，再选择卡空闲的节点，不能仅凭容器内的 `npu-smi` 判断设备是否被其他容器占用。

```bash
ssh -o BatchMode=yes "${NODE}" 'bash -s' <<'HOST'
set -euo pipefail
hostname
uname -m
docker info --format 'Docker: {{.ServerVersion}}'
npu-smi info
printf '\n运行中的容器：\n'
docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}'
printf '\n宿主机上的训练与测试进程：\n'
ps -eo pid,user,args | awk '/torchrun|pytest|triton_kernels|hccl_symmetric/ && !/awk/ {print}'
printf '\n驱动版本：\n'
cat /usr/local/Ascend/driver/version.info
HOST
```

正式测试要求：8 张卡均无计算进程、AICore 利用率为 0%，且没有残留训练、测试进程。若 `npu-smi` 的进程列表不完整，还需排查其他容器及宿主机进程。不要在有业务任务的节点上重建容器或强制清理进程。

## 3. 加载镜像并创建容器

共享存储上的镜像包无需在节点之间复制。下面的单节点命令会删除同名旧容器，执行前应确认旧容器可以替换：

```bash
ssh -o BatchMode=yes "${NODE}" \
  "IMAGE_TAR='${IMAGE_TAR}' IMAGE='${IMAGE}' CONTAINER='${CONTAINER}' \
  DEPLOY_REPO='${DEPLOY_REPO}' bash -s" <<'HOST'
set -euo pipefail
if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    docker load -i "${IMAGE_TAR}"
fi
docker image inspect "${IMAGE}" --format '{{.Id}} {{.Architecture}}'
IMAGE_NAME="${IMAGE}" CONTAINER_NAME="${CONTAINER}" \
    bash "${DEPLOY_REPO}/scripts/docker/start_container/run_hyperparallel_docker.sh"
docker ps --filter "name=^/${CONTAINER}$"
HOST
```

启动脚本使用 host 网络、host IPC、特权模式，并映射 8 个 Davinci 设备、CANN 驱动及共享目录。`/root/.ssh` 也会挂载到容器中，不应把该容器暴露给不可信用户。设备数不是 8 时，需要按实际设备调整启动脚本，不能直接沿用全部 `--device` 参数。

多节点批量加载、启动见第 8 节。容器启动后先核对挂载：

```bash
ssh -o BatchMode=yes "${NODE}" \
  "docker exec '${CONTAINER}' bash -lc \
  'test -r ${REPO}/pyproject.toml && \
   test -d ${WHEEL_DIR} && \
   test -r /usr/local/Ascend/ascend-toolkit/set_env.sh && \
   ls -l /dev/davinci[0-7] /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc'"
```

## 4. 准备离线依赖

基础镜像已包含 CANN、torch 和 torch_npu。Triton-Ascend、pytest 和 ruff 从共享 wheel 目录安装；本项目使用可编辑安装且不自动拉取后端依赖。

在容器内执行：

```bash
ssh -o BatchMode=yes "${NODE}" \
  "docker exec '${CONTAINER}' bash -lc \
  'source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
   cd ${REPO} && \
   python -m pip install --no-index --no-deps \
     --find-links ${TORCH214_WHEEL_DIR} triton-ascend==3.2.1 && \
   python -m pip install --no-index \
     --find-links ${WHEEL_DIR} --find-links ${TORCH214_WHEEL_DIR} \
     pytest==8.4.2 ruff==0.17.3 && \
   python -m pip install --no-index --no-deps -e .'"
```

wheel 目录保留多个历史版本，安装时必须明确版本，不使用目录中的最高文件名推断版本。重复 wheel 已按内容去重，因此同时使用 `local` 和 `torchtitan-npu-2.14` 两个查找路径。基础镜像已包含 Triton 的运行依赖，Triton-Ascend 单独使用 `--no-deps`，避免同时解析两个本地构建和重复安装 SciPy。可编辑安装依赖 setuptools；基础镜像已有该包。若目标节点缺少传递依赖，应在与目标 Python、操作系统和 CPU 架构一致的联网环境中下载完整 wheel 集，再放入共享目录：

```bash
# 仅在联网的准备节点执行；aarch64、Python 3.12 示例
python3.12 -m pip download --dest /home/jianzhnie/llmtuner/wheels/local \
  --only-binary=:all: --platform manylinux_2_28_aarch64 \
  --python-version 3.12 --implementation cp --abi cp312 \
  triton-ascend==3.2.1 pytest==8.4.2 ruff==0.17.3
```

基础镜像自带 PyTorch 环境时不要执行无约束的 `pip install -U torch torch-npu`。wheel 包准备完成后，容器安装不需要访问公网。

## 5. 核对运行时与设备可见性

```bash
ssh -o BatchMode=yes "${NODE}" \
  "docker exec '${CONTAINER}' bash -lc \
  'source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
   cd ${REPO} && \
   python -m ascendkernel.cli doctor && \
   python - <<\"PY\"
import torch
import torch_npu
import triton

print(\"torch:\", torch.__version__)
print(\"torch_npu:\", torch_npu.__version__)
print(\"triton:\", triton.__version__)
print(\"NPU available:\", torch.npu.is_available())
print(\"NPU count:\", torch.npu.device_count())
assert torch.npu.is_available()
assert torch.npu.device_count() == 8
x = torch.randn(1024, 1024, device=\"npu\", dtype=torch.float32)
y = x @ x
torch.npu.synchronize()
torch.testing.assert_close(y, x.cpu() @ x.cpu(), rtol=1e-4, atol=1e-4)
print(\"NPU matmul and synchronization: passed\")
PY'"
```

验收标准：`doctor` 能找到 torch、torch_npu 和 triton；CANN 路径有效；设备数为 8；NPU 矩阵乘法和同步检查通过。`doctor` 对 tilelang、catlass 显示未找到不影响 Triton 路径，它们不是本流程的必需依赖。

同时保存版本信息，便于复现：

```bash
ssh -o BatchMode=yes "${NODE}" \
  "docker exec '${CONTAINER}' bash -lc \
  'python -m pip list --format=freeze | sort' " \
  > /tmp/ascend-kernel-${NODE}.pip-freeze.txt
```

## 6. 算子正确性与开发检查

算子测试默认使用 NPU 0，不等同于 8 卡测试。执行完整测试、静态检查和文档检查：

```bash
ssh -o BatchMode=yes "${NODE}" \
  "docker exec '${CONTAINER}' bash -lc \
  'source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
   cd ${REPO} && \
   pytest && \
   ruff check . && \
   ruff format --check . && \
   python scripts/check_doc_headings.py'"
```

验收标准：pytest 无失败，且 NPU 用例没有被意外跳过；Ruff 和文档检查通过。若全部用例显示 skipped，应回到第 5 节检查设备可见性，不能视为算子验证通过。TileLang 和 CATLASS 若未安装，应单独记录为未验证后端。

## 7. 单卡算子基准测试

先选择一个算子验证 Triton 编译、执行和同步，再运行完整清单：

```bash
ssh -o BatchMode=yes "${NODE}" \
  "docker exec '${CONTAINER}' bash -lc \
  'source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
   cd ${REPO} && \
   python benchmarks/triton_kernels.py rms_norm --dtype bfloat16 && \
   for kernel in gemm grouped_gemm flash_attention rms_norm swiglu rope \
     chunk_cross_entropy lightning_indexer sinkhorn mhc_post sparse_mla; do
       python benchmarks/triton_kernels.py \"\${kernel}\" \
         --dtype bfloat16 --warmup 10 --iterations 30 || exit 1
   done'"
```

脚本每次输出 Triton 和 PyTorch eager 参考实现的耗时中位数。基准测试通过只表示执行完成；性能结论还需保留设备、版本、shape、dtype、预热次数及迭代次数。当前 benchmark 采用中位数，不是多次随机输入的算术平均值。

## 8. HCCL 集合通信验证

先在单节点验证 8 Rank，再扩展多节点。对称内存需要当前 torch_npu 提供 MemPool 和注册接口，低版本 torch_npu 不支持时应升级匹配的软件栈，而不是绕过检查。

```bash
ssh -o BatchMode=yes "${NODE}" \
  "docker exec '${CONTAINER}' bash -lc \
  'source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
   cd ${REPO} && \
   torchrun --standalone --nproc_per_node=8 \
     benchmarks/hccl_symmetric_memory.py --correctness-only && \
   torchrun --standalone --nproc_per_node=8 \
     benchmarks/hccl_symmetric_memory.py \
     --operations all_reduce all_gather reduce_scatter all_to_all \
     --sizes-mb 0.03125 0.5 2 8 32 128 512 1024 2048 4096 \
     --warmup 3 --iterations 10'"
```

HCCL 测试每轮生成随机输入，预热 3 次、正式执行 10 次，取所有 Rank 最大耗时的算术平均值。大消息可能超过显存或对称窗口容量，应缩小规模或单独运行失败项，不能通过跳过正确性检查来继续测试。已实测结果和失败边界见 [HCCL 对称内存基准测试报告](hccl_symmetric_memory_benchmark.md)。

多节点启动前，每个节点都要完成第 2 至 6 节，并保证节点间网络和 HCCL 网卡配置可用。批量部署使用：

```bash
# 仅在所有目标节点均允许替换同名容器时执行
cd "${DEPLOY_REPO}"
export IMAGE_NAME="${IMAGE}"
export IMAGE_TAR="${IMAGE_TAR}"
export CONTAINER_NAME="${CONTAINER}"
export RUN_CONTAINER_SCRIPT="${DEPLOY_REPO}/scripts/docker/start_container/run_hyperparallel_docker.sh"
bash scripts/docker/manage_docker_containers.sh start \
  -f /home/jianzhnie/llmtuner/llm/hyper-parallel/node_list2.txt \
  -j 8 -r 1
```

该脚本会替换同名容器，`stop` 会删除目标节点的全部容器，不属于无影响操作。建议先用只包含已确认空节点的列表试运行，不要使用完整节点列表直接部署。

以 2 节点为例，在各节点容器内设置相同的 master 地址和端口，再分别启动：

```bash
export MASTER_ADDR=10.1.0.150
export MASTER_PORT=29500
export NNODES=2
# 第 1 个节点 NODE_RANK=0，第 2 个节点 NODE_RANK=1
export NODE_RANK=0
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /home/jianzhnie/llmtuner/llm/Ascend-Kernel
torchrun --nnodes="${NNODES}" --nproc_per_node=8 \
  --node_rank="${NODE_RANK}" --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  benchmarks/hccl_symmetric_memory.py --correctness-only
```

torchrun 使用静态 master 参数时不需要额外 rendezvous 后端。端口不能被其他任务占用；多节点全部输出 `correctness passed on 16 ranks` 才算通过。批量部署不等于通信验证，多节点性能还需单独测量并记录网络拓扑。

## 9. 验证清单与测试后清理

| 阶段 | 通过条件 |
| --- | --- |
| 宿主机 | 驱动可见，8 卡无计算任务，Docker 正常 |
| 容器 | 镜像摘要、设备、驱动、仓库及 wheel 挂载正确 |
| Python | CANN 环境已加载，torch、torch_npu、Triton-Ascend 版本明确 |
| 单卡 | 8 卡可见，NPU 矩阵乘法和同步通过 |
| 算子 | pytest 无失败、无异常跳过，静态检查通过 |
| 单卡性能 | 各算子 benchmark 完成并保存参数和结果 |
| 单机通信 | 8 Rank 普通内存和对称内存正确性检查通过 |
| 多机通信 | 所有 Rank 加入进程组，总 Rank 数符合节点数×8 |

性能测试结束后，检查设备是否释放：

```bash
ssh -o BatchMode=yes "${NODE}" \
  'npu-smi info; ps -eo pid,user,args | \
   awk '"'"'/torchrun|pytest|triton_kernels|hccl_symmetric/ && !/awk/ {print}'"'"''
```

容器可保留用于复现。删除容器前需确认其中没有未保存数据；仓库和 wheel 位于共享挂载目录，不随容器删除。保留镜像摘要、`pip freeze`、测试命令和原始输出，才能比较不同软件栈的结果。
