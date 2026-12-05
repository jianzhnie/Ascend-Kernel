# HCCL 对称内存基准测试报告

## 1. 测试目标

本报告记录 HCCL 对称 MemPool 与普通 NPU 分配器在 AllReduce、AllGather、ReduceScatter、AllToAll 上的正确性和性能对比。测试覆盖 32KB 至 4096MB 的十档消息大小，并补充 5GiB、10GiB 大消息场景。

参考文档：[HCCL 对称内存：减少通信拷贝并提升带宽](https://jianzhnie.github.io/llmtechsite/distributed/overview/hccl-symmetric-memory)。

基准脚本：`benchmarks/hccl_symmetric_memory.py`。

## 2. 测试环境

| 项目 | 配置 |
| --- | --- |
| 节点 | `10.1.0.150` |
| 硬件 | 8×Ascend910，单机 8 Rank |
| 镜像 | `quay.io/ascend/cann:9.2.1-a3-ubuntu22.04-py3.12-devel` |
| CANN | 9.2.1 |
| Python | 3.12.16 |
| torch / torch_npu | 2.14.0+cpu / 2.14.0 |
| 通信后端 | HCCL |

正式测试前在宿主机确认 8 张 NPU 均无计算进程，AICore 占用为 0%，仅存在驱动和系统基础显存占用。没有残留的 `torchrun` 或基准测试进程。

参考文档建议使用 TorchNPU 26.2.0，本次离线环境实际安装 2.14.0。结果仅适用于本次硬件、软件版本和测试方法，不作为其他版本的性能承诺。

## 3. 测试方法

正确性检查分别覆盖普通分配器与对称 MemPool。AllReduce 和 ReduceScatter 检查跨 Rank 求和结果，AllGather 和 AllToAll 检查分片来源。

性能测量遵循以下规则：

1. 每个 Rank 的消息大小使用表中数值，AllGather 的输出总大小为输入的 Rank 数倍。
2. 输入和输出缓冲区在计时前分配，并在所有迭代中复用。
3. 每轮在计时前重新生成随机输入，随机数按 64MiB 分块生成，避免额外申请数倍输入大小的临时内存。
4. 预热 3 次，正式迭代 10 次，取算术平均值。
5. 每轮在通信前后同步 NPU，并取所有 Rank 中最大的单次耗时，避免只报告较快 Rank。
6. 普通内存与对称 MemPool 使用相同的消息大小、随机化方式、预热次数和迭代次数。

加速比定义：

```text
加速比 = 普通内存平均耗时 / 对称内存平均耗时
```

加速比大于 1 表示对称内存更快，小于 1 表示对称内存更慢。

## 4. 复现命令

在 `10.1.0.150` 的 `hyper-parallel-env` 容器中运行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 正确性检查
torchrun --standalone --nproc_per_node=8 /tmp/hccl_symmetric_memory.py --correctness-only

# 十档消息大小
torchrun --standalone --nproc_per_node=8 /tmp/hccl_symmetric_memory.py \
  --operations all_reduce all_gather reduce_scatter all_to_all \
  --sizes-mb 0.03125 0.5 2 8 32 128 512 1024 2048 4096 \
  --warmup 3 --iterations 10

# 大消息补充测试
torchrun --standalone --nproc_per_node=8 /tmp/hccl_symmetric_memory.py \
  --operations all_reduce reduce_scatter all_to_all \
  --sizes-mb 5120 10240 --warmup 3 --iterations 10
```

AllGather 在 2048MB 对称窗口注册失败，4096MB 普通路径也存在显存不足。AllToAll 在 10GiB 时普通路径额外申请 10GiB 失败。失败项需要隔离执行，避免阻断后续项目。

## 5. 十档消息大小结果

### 5.1 AllReduce

| 数据量/Rank | 普通内存平均值 | 对称内存平均值 | 加速比 |
| --- | ---: | ---: | ---: |
| 32KB | 0.312 ms | 0.364 ms | 0.857 |
| 512KB | 0.358 ms | 0.384 ms | 0.932 |
| 2MB | 0.645 ms | 0.708 ms | 0.912 |
| 8MB | 0.525 ms | 0.751 ms | 0.699 |
| 32MB | 0.963 ms | 0.742 ms | 1.298 |
| 128MB | 1.674 ms | 1.680 ms | 0.996 |
| 512MB | 5.757 ms | 4.580 ms | 1.257 |
| 1024MB | 10.531 ms | 8.584 ms | 1.227 |
| 2048MB | 19.763 ms | 16.911 ms | 1.169 |
| 4096MB | 38.373 ms | 33.208 ms | 1.156 |

AllReduce 在 32MB 和 512MB 至 4GiB 区间体现收益。32KB 至 8MB 以及 128MB 未体现稳定收益。

### 5.2 AllGather

| 数据量/Rank | 普通内存平均值 | 对称内存平均值 | 加速比 |
| --- | ---: | ---: | ---: |
| 32KB | 0.623 ms | 0.400 ms | 1.556 |
| 512KB | 0.348 ms | 0.444 ms | 0.783 |
| 2MB | 0.622 ms | 0.721 ms | 0.863 |
| 8MB | 0.892 ms | 0.890 ms | 1.002 |
| 32MB | 2.533 ms | 1.873 ms | 1.353 |
| 128MB | 6.613 ms | 6.300 ms | 1.050 |
| 512MB | 24.328 ms | 24.432 ms | 0.996 |
| 1024MB | 48.231 ms | 48.329 ms | 0.998 |
| 2048MB | 未完成 | 对称窗口注册失败 | — |
| 4096MB | 显存不足 | 未执行 | — |

AllGather 在 32KB、32MB 和 128MB 存在收益，512MB 和 1024MB 基本持平。2048MB 对称窗口注册时报 `hcclCommSymWinRegister memory error`。4096MB 普通路径的输入和输出约占 36GiB，通信额外申请 32GiB，总需求超过设备可用显存。

### 5.3 AllToAll

| 数据量/Rank | 普通内存平均值 | 对称内存平均值 | 加速比 |
| --- | ---: | ---: | ---: |
| 32KB | 0.291 ms | 0.291 ms | 0.998 |
| 512KB | 0.293 ms | 0.294 ms | 0.996 |
| 2MB | 0.312 ms | 0.314 ms | 0.993 |
| 8MB | 0.361 ms | 0.436 ms | 0.829 |
| 32MB | 0.594 ms | 0.518 ms | 1.146 |
| 128MB | 1.345 ms | 1.198 ms | 1.123 |
| 512MB | 4.657 ms | 3.949 ms | 1.179 |
| 1024MB | 9.193 ms | 7.574 ms | 1.214 |
| 2048MB | 18.302 ms | 14.904 ms | 1.228 |
| 4096MB | 36.140 ms | 29.472 ms | 1.226 |

AllToAll 在 32MB 至 4GiB 提升约 12%–23%。小消息基本接近，8MB 本次未体现收益。

### 5.4 ReduceScatter

| 数据量/Rank | 普通内存平均值 | 对称内存平均值 | 加速比 |
| --- | ---: | ---: | ---: |
| 32KB | 0.244 ms | 0.242 ms | 1.007 |
| 512KB | 0.295 ms | 0.244 ms | 1.209 |
| 2MB | 0.252 ms | 0.273 ms | 0.925 |
| 8MB | 0.307 ms | 0.316 ms | 0.971 |
| 32MB | 0.639 ms | 0.427 ms | 1.498 |
| 128MB | 0.967 ms | 0.818 ms | 1.183 |
| 512MB | 2.939 ms | 2.447 ms | 1.201 |
| 1024MB | 5.382 ms | 4.596 ms | 1.171 |
| 2048MB | 10.592 ms | 8.865 ms | 1.195 |
| 4096MB | 20.863 ms | 17.627 ms | 1.184 |

ReduceScatter 在 32MB 至 4GiB 提升约 17%–50%，其中 32MB 的相对收益最高。

## 6. 大消息补充结果

以下项目使用相同的随机输入和统计方法。1024MB 项目采用十档表格中的最新结果。

| 算子 | 数据量/Rank | 普通内存平均值 | 对称内存平均值 | 加速比 |
| --- | ---: | ---: | ---: | ---: |
| AllReduce | 5GiB | 47.736 ms | 41.389 ms | 1.153 |
| AllReduce | 10GiB | 94.840 ms | 81.494 ms | 1.164 |
| ReduceScatter | 5GiB | 25.994 ms | 21.636 ms | 1.201 |
| ReduceScatter | 10GiB | 51.622 ms | 42.905 ms | 1.203 |
| AllToAll | 5GiB | 45.121 ms | 37.444 ms | 1.205 |
| AllToAll | 10GiB | 额外申请 10GiB 失败 | 未执行 | — |
| AllGather | 1GiB | 48.231 ms | 48.329 ms | 0.998 |
| AllGather | 2GiB 及以上 | 未完成 | 对称内存分配失败或容量不足 | — |

AllReduce 在 5–10GiB 保持约 15%–16% 收益，ReduceScatter 和 AllToAll 在 5–10GiB 的可运行区间提升约 20%。AllGather 未出现大消息带宽收益。

## 7. 结论与限制

1. 对称 MemPool 对 AllReduce、ReduceScatter、AllToAll 的中大消息集合通信有明确收益，但不保证所有消息大小均加速。
2. 小消息受启动和同步开销影响，收益不稳定，不能将单次结果解释为固定比例。
3. AllGather 的当前版本在大消息上没有带宽收益，2GiB 对称窗口注册失败，4GiB 普通路径也超出显存容量。
4. 10GiB AllToAll 的普通路径发生额外内存申请失败，未进入对称路径测量。
5. 结果仅反映集合通信算子，不等同于端到端训练或推理加速。业务接入还需评估通信占比、缓冲区生命周期和各 Rank 分配顺序。
