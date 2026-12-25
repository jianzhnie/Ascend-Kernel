# Ascend 910C 移植与验收

目标是让 BF16 MoE 训练、保存、恢复和推理在 Ascend 上可复现。单机样例已走通，EP4 和 EP8 的多轮通信仍会超时，跨机 RDMA 和生产模型长时间运行缺少完整证据。下表记录已有测量的适用范围，不能据此判定整体可发布。

[版本和硬件能力](ascend_910c.lock.yaml) · [算子契约](../operators/api.md) · [实测环境](../guides/environment.md) · [提交前检查](../contributing.md#pre-submit-checks)

## 如何选择移植任务

1. 先查[算子清单](../operators/inventory.md)和[实现入口](../operators/backends.md)，优先补已有算子的梯度、边界、布局和真实调用链。例如将路由、重排、分组乘和合并放在同一条 MoE 路径验收。
2. 固定上游提交，逐文件核对许可证、版权声明与 NOTICE。Ascend 实现需复核芯片、编译链、工作区与同步。GPU 实现可借鉴算法和参考测试，分块与搬运设计需适配 Ascend。
3. 明确输入输出形状、dtype、布局、空输入、原位语义和反向契约。区分独立内核、组合调用与数学参考。依赖按后端隔离，显式指定后端时检查实际执行路径。
4. 先比较独立参考，再比较相同输入下的 CANN 与候选实现。记录失败配置、峰值显存及同步后的 P50 和 P95。切换默认后端前复核回退形状。

## 任务与证据

| 编号 | 历史验证范围 | 限制与下一步 |
| --- | --- | --- |
| T00 环境 | [版本锁](ascend_910c.lock.yaml)保存芯片、能力与七个上游版本 | 换环境重跑探针。BF16 布局探针请求 NZ 后实际返回 ND，当前接口沿用连续 ND |
| T01 契约 | [GEMM 接口](../operators/api.md)区分权重布局、显式后端与自动选择 | [故障注入](../../tests/api/test_gemm_backends.py)确认严格模式不会静默切换 |
| T02 验证 | [独立参考与比较器](../../benchmarks/validation/)提供误差、梯度和性能检查 | CPU 检查与设备验证分别记录，保留失败和跳过原因 |
| T10 BF16 GEMM | 稠密、M 分组、K 分组和 Masked 的前向与梯度已有测试。小形状 K 分组前反向从 2124.810 降至 1192.1065 µs | 大形状仍慢于 CANN。NPU 自动选择优先 CANN，显式 Native 可单独测试 |
| T11 专家并行 | [EP2](../../tests/api/test_expert_parallel.py) 的同步和异步 8 轮测试曾通过，亦有超时历史 | EP4 基础场景通过，多轮 180 秒超时。EP8 多轮也超时。先排查集合通信次序和缓冲区生命周期，再测性能 |
| T12 基础算子 | RMSNorm、SwiGLU 等已在微型模型中使用前向和反向 | 继续按模型形状和 dtype 验证组合路径 |
| T20 训练推理 | [Mini MoE](../../tests/api/test_mini_moe.py) 各训练 1000 步，CANN 8.188 s，Native 10.781 s。两者恢复和解码最大误差均为 0 | Native 样例仍使用 CANN 的注意力与路由。需补目标规模 EP 长稳测试 |
| T30 选择 | [DeepSelect](../../tests/api/test_deep_select.py)覆盖有序索引、偏移、复用输出和仅返回索引 | 分别精确核对值和索引，扩展目标模型形状 |
| T31 稀疏注意力 | [DSA](../../tests/api/test_dsa.py) 在 `[2,32,8,64]`、池长 512、TopK 32 时，CANN / Native P50 为 10463.74 / 1443.40 µs | 仅采用独占复测，不能推算其他长度或模型吞吐 |
| T32 Engram 与 mHC | [Engram](../../tests/api/test_engram.py)支持空索引与重复索引梯度，Native 慢于 CANN。[mHC](../../tests/api/test_mhc.py) Pre 已核对小形状 CANN 基线 | Pre 在 outer=128、D=64 时梯度 P99 为 2.0866e-5，超过 1e-5。保留原阈值，继续定位 |
| T40 通算重叠 | [AllReduce 与 GEMM](../../benchmarks/distributed/overlap.py) 已核对双 Rank 的前向、dX 和 dW | 仍需独立验证加速、负载均衡和跨机扩展 |
| T41 低精度 | INT8 每通道缩放使用原生量化乘。FP8、FP4 使用量化再反量化的 BF16 参考 | 当前环境原生 FP8 填充和复制失败。未证明低精度模型收益 |
| T50 发布 | 异步反向修复后一次单设备回归通过 259 项，另有 6 个分布式用例跳过，EP2 单测另跑 | 需重新汇总目标版本和规模的证据，逐项核对必测项 |

## 早期公共接口测量

移植阶段的单卡测试曾通过 120 项，双 Rank 集合通信覆盖 AllReduce、AllGather、ReduceScatter 和 AllToAll。下表和后续 [LLM 五方对比](../operators/backends.md)使用的形状和测量轮数不同。

<details>
<summary>展开 11 个公共接口的 BF16 前向中位数</summary>

固定形状，预热 10 次、测量 30 次，每次迭代后同步 NPU。CCE 限制 logits 显存，其 eager 对照具有不同的显存开销。

| 接口 | 优化前 | 优化后 | PyTorch eager 参考 |
| --- | ---: | ---: | ---: |
| GEMM M=N=K=1024 | 0.217 ms | 0.127 ms | 0.044 ms |
| Grouped GEMM 8 组，总行数 1024、K=N=512 | 0.619 ms | 0.507 ms | 0.234 ms |
| FlashAttention B=4、S=512、H=16、D=64 | 3.122 ms | 0.372 ms | 0.221 ms |
| RMSNorm 4096×1024 | 0.431 ms | 0.138 ms | 0.160 ms |
| SwiGLU 4096×2048 | 0.251 ms | 0.113 ms | 0.084 ms |
| RoPE B=4、S=512、H=16、D=64 | 2.550 ms | 0.258 ms | 0.131 ms |
| CCE 1024×512，词表 16384，行块 256、词表块 4096 | 5.333 ms | 5.360 ms | 0.434 ms |
| Lightning Indexer B=4、S=512、H=16、P=2048、D=64 | 19.901 ms | 1.116 ms | 1.973 ms |
| Sinkhorn 1024 个 16×16 矩阵、20 次迭代 | 0.379 ms | 0.387 ms | 1.637 ms |
| mHC Post B=64、N=16、H=4、D=256 | 0.419 ms | 0.137 ms | 0.155 ms |
| Sparse MLA B=4、S=128、H=8、K=512、P=64、D=64 | 3.464 ms | 1.768 ms | 0.521 ms |

</details>

## 发布前复核

在仓库根目录运行以下命令。[证据检查器](../../benchmarks/validation/release.py)读取本地 `reports/<任务编号>/evidence.json`，检查 T00–T02、T10–T12、T20、T30–T32。要求状态为 `VERIFIED`、已执行测试、失败和必需跳过均为零，并且列出的文件在本地可用。全新克隆缺少这些本地结果时检查会失败。

```bash
python -m scripts.check_release_evidence
```

T40、T41 与 T50 不在该脚本的枚举范围。发布前还需单独核对目标硬件、性能回退、跨节点稳定性和人工审批。结果文件留在本地。

历史资料包括[上游候选与优先级](https://github.com/jianzhnie/Ascend-Kernel/blob/82fab1c39744bdadc00bdb0ced936c61fd0d0509/docs/developer_reference/portable_operator_roadmap.md)、[公共接口原始交付记录](https://github.com/jianzhnie/Ascend-Kernel/blob/82fab1c39744bdadc00bdb0ced936c61fd0d0509/docs/developer_reference/stage_four_delivery.md)和[逐项实验及淘汰原因](https://github.com/jianzhnie/Ascend-Kernel/blob/82fab1c39744bdadc00bdb0ced936c61fd0d0509/docs/ascend910c_agent_execution_plan.md)。
