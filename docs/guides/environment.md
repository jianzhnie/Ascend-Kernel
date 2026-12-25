# Ascend 环境与通信验证

[五方对比](../operators/backends.md#运行五方对比)与 HCCL 对称内存实验使用了不同的软件栈。准备环境时按目标选择版本，跨版本的延迟分开解读。

| 历史实验 | CANN | Python | torch / torch_npu | 硬件范围 |
| --- | --- | --- | --- | --- |
| LLM 五方对比 | 9.1.0 | 3.12.13 | 2.14.0+cpu / 2.14.0 | AArch64，Ascend910_9392，单卡和双卡 |
| HCCL 对称内存 | 9.2.1 | 3.12.16 | 2.14.0+cpu / 2.14.0 | 单机 8 张 Ascend910，8 Rank |

## 启动前检查

1. 每次启动或重试前遵循 [AGENTS.md](../../AGENTS.md) 的共享管理流程。按队列申请，不指定节点。确认当前使用范围和启动许可，查询失败时暂停。
2. 在已分配的宿主机上用 `npu-smi info` 和进程列表核对 8 张卡均空闲。检查计算进程、AICore、显存与其他容器的设备占用。容器内视图可能看不到其他作业。
3. 核对镜像、容器状态、设备映射和共享挂载。CANN 9.1 实测镜像为 `hyper-parallel-npu:cann9.1.0-torch214`，镜像 ID 前缀 `3517e0942670`。确认 `/home/jianzhnie/llmtuner` 在宿主机与容器中指向同一目录。
4. 由宿主机将匹配架构、Python 与 CANN 版本的包放入共享的 `wheels/`。容器离线安装，常规包使用 `python -m pip install --no-index --find-links=/home/jianzhnie/llmtuner/wheels/local` 加具体包名和版本。
5. 完成后核对本次进程均已退出，将结果留在本地 `reports/`，按申请流程主动释放资源。

在分配到的宿主机检查 CANN 9.1 容器。下面的版本查询不启动算子。

```bash
npu-smi info
docker inspect hyper-parallel-cann9.1-env \
  --format '{{.State.Status}} {{.Image}} {{json .Mounts}} {{json .HostConfig.Devices}}'
docker exec hyper-parallel-cann9.1-env bash -lc '
  cd /home/jianzhnie/llmtuner/llm/Ascend-Kernel &&
  uname -m && python --version &&
  python -m pip list | grep -Ei "torch|triton|tilelang" &&
  command -v bisheng && bisheng --version
'
```

后续容器命令均通过 `docker exec hyper-parallel-cann9.1-env bash -lc '...'` 执行。五方对比用 Triton 3.2.0、triton-ascend 3.2.1，毕昇参数为 `--npu-arch=dav-2201 -xasc -std=c++17 -O2`。另一次[910C 能力审计](../plans/ascend_910c.lock.yaml)记录的 Triton 版本不同。多节点运行需逐机核对版本、共享路径、Rank、网卡及 HCCL 互通，先通过单机正确性检查。旧镜像和部署方式见[多机环境原始记录](https://github.com/jianzhnie/Ascend-Kernel/blob/82fab1c39744bdadc00bdb0ced936c61fd0d0509/docs/multinode_npu_environment.md)。

## TileLang 离线环境

使用 [TileLang-Ascend 官方发布页](https://github.com/tile-ai/tilelang-ascend/releases/tag/TileLang-ascend-v0.1.2.000-release) 的 CPython 3.12、AArch64、CANN 9.1 wheel，包版本 `0.1.4+ubuntu.24.3.cann910`，模块构建版本 `0.1.4+d182ae8fea4cdf809ecd2e37187a0b2489f1e30b`。安装通用 GPU 版 TileLang 无法提供此处使用的 Ascend 指令。

五方测试由宿主机准备离线文件，保存在 `/home/jianzhnie/llmtuner/wheels/tilelang-ascend`。镜像的 glibc 2.35 无法直接加载该 wheel。仅在该次临时容器中解包 Ubuntu arm64 的 libc6 2.39，并为单独复制的 Python 可执行文件设置加载器和库搜索路径。系统 glibc、原 Python 可执行文件和基础镜像均保持原样。已具备兼容环境时可直接使用相应的 Python 解释器。

<details>
<summary>仅适用于上述临时容器的 python-tl 创建方法和文件校验值</summary>

先核对两个文件的 SHA256，确保同目录有 `patchelf==0.17.2.4` 的离线包。若已存在同名解释器则停止，避免覆盖。复制出的解释器依赖临时目录中的库，使用期间应保留该目录。

```bash
set -e
cd /home/jianzhnie/llmtuner/wheels/tilelang-ascend
sha256sum --check <<'SUMS'
6545d48550959eef4208c934d09c5a529ce720ff8a8bcd3e0f9e5a7687138922  tilelang-0.1.4+ubuntu.24.3.cann910-cp312-cp312-linux_aarch64.whl
04d7cb73e608b41713b63ef915577f7f5d75e95b1b33174e82e05687fdb6cfaf  libc6_2.39-0ubuntu8_arm64.deb
SUMS
base=$(readlink -f "$(command -v python)")
f="$(dirname "$base")/python-tl"
test ! -e "$f"
test ! -e /usr/local/bin/python-tl
python -m pip install --disable-pip-version-check --no-index --find-links=. tilelang-0.1.4+ubuntu.24.3.cann910-cp312-cp312-linux_aarch64.whl patchelf==0.17.2.4
runtime_dir=$(mktemp -d)
dpkg-deb -x libc6_2.39-0ubuntu8_arm64.deb "$runtime_dir"
private_lib="$runtime_dir/usr/lib/aarch64-linux-gnu"
cp "$base" "$f"
patchelf --set-interpreter "$private_lib/ld-linux-aarch64.so.1" --force-rpath --set-rpath "$private_lib" "$f"
ln -s "$f" /usr/local/bin/python-tl
python-tl -c 'import sys, platform; print(sys.executable, platform.libc_ver())'
```

</details>

## HCCL 对称内存

[测试脚本](../../benchmarks/distributed/hccl_symmetric_memory.py)分别验证普通分配器与对称 MemPool 的求和结果和分片来源。历史环境使用 `quay.io/ascend/cann:9.2.1-a3-ubuntu22.04-py3.12-devel`。运行前确认 torch_npu 支持 MemPool 注册，当前分配允许单机 8 卡。以下示例把已知容量失败的档位留给单独排查。

```bash
script=benchmarks/distributed/hccl_symmetric_memory.py
torchrun --standalone --nproc-per-node=8 "$script" --correctness-only
torchrun --standalone --nproc-per-node=8 "$script" \
  --operations all_reduce all_gather reduce_scatter all_to_all \
  --sizes-mb 0.03125 0.5 2 8 32 128 512 1024 --warmup 3 --iterations 10
torchrun --standalone --nproc-per-node=8 "$script" \
  --operations all_reduce reduce_scatter all_to_all \
  --sizes-mb 2048 4096 5120 --warmup 3 --iterations 10
torchrun --standalone --nproc-per-node=8 "$script" \
  --operations all_reduce reduce_scatter --sizes-mb 10240 --warmup 3 --iterations 10
```

缓冲区预先分配并复用，输入在计时前按 64 MiB 分块随机化。每轮通信前后同步 NPU，先取全体 Rank 的最大耗时，再对 10 轮求算术平均。下表为普通内存平均耗时 / 对称内存平均耗时，大于 1 表示对称内存更快。消息量按每个 Rank 的输入计算，AllGather 输出为输入的 8 倍。

| 每 Rank | AllReduce | AllGather | AllToAll | ReduceScatter |
| --- | ---: | ---: | ---: | ---: |
| 32 KiB | 0.857 | 1.556 | 0.998 | 1.007 |
| 512 KiB | 0.932 | 0.783 | 0.996 | 1.209 |
| 2 MiB | 0.912 | 0.863 | 0.993 | 0.925 |
| 8 MiB | 0.699 | 1.002 | 0.829 | 0.971 |
| 32 MiB | 1.298 | 1.353 | 1.146 | 1.498 |
| 128 MiB | 0.996 | 1.050 | 1.123 | 1.183 |
| 512 MiB | 1.257 | 0.996 | 1.179 | 1.201 |
| 1024 MiB | 1.227 | 0.998 | 1.214 | 1.171 |
| 2048 MiB | 1.169 | — | 1.228 | 1.195 |
| 4096 MiB | 1.156 | — | 1.226 | 1.184 |
| 5 GiB | 1.153 | — | 1.205 | 1.201 |
| 10 GiB | 1.164 | — | — | 1.203 |

小消息收益不稳定。AllGather 在 2 GiB 时对称窗口注册失败，在 4 GiB 时普通路径显存不足。AllToAll 在 10 GiB 时普通路径额外申请 10 GiB 失败，未进入对称路径。表中 `—` 表示没有配对结果。各档绝对耗时和失败记录见[HCCL 原始报告](https://github.com/jianzhnie/Ascend-Kernel/blob/82fab1c39744bdadc00bdb0ced936c61fd0d0509/docs/hccl_symmetric_memory_benchmark.md)，通信结果不能直接换算为模型吞吐。
