# Ascend Kernel 文档

[项目首页](../README.md) · [基准命令](../benchmarks/README.md) · [贡献指南](contributing.md)

## 从哪里开始

| 目标 | 阅读入口 | 可直接使用的内容 |
| --- | --- | --- |
| 查找算子 | [LLM 算子清单](operators/inventory.md) | 19 个类别、[61 个融合编号](operators/inventory.md#融合编号与实测)和对应场景名 |
| 调用接口 | [接口与布局](operators/api.md) | GEMM 权重方向、后端选择、[Triton 输入输出契约](operators/api.md#triton-接口) |
| 核对计算结果 | [Raw PyTorch 基线](operators/raw_torch.md) | [场景索引](operators/raw_torch.md#场景索引)、边界形状、独立参考和误差判定 |
| 运行 NPU 测试 | [环境与通信](guides/environment.md) | 启动前检查、[TileLang 离线环境](guides/environment.md#tilelang-离线环境)、[HCCL 容量限制](guides/environment.md#hccl-对称内存) |
| 对比后端 | [五方对比](operators/backends.md) | 同轮速度、精度、[复现命令](operators/backends.md#运行五方对比)和各实现限制 |
| 评估移植范围 | [Ascend 910C 移植与验收](plans/ascend_910c.md) | [硬件与上游版本](plans/ascend_910c.lock.yaml)、任务状态和发布前复核 |

## 性能调优

[六轮结果](tuning/results.md)按问题归纳速度、精度和仍有波动的形状。[复现指南](tuning/reproduce.md)列出各轮的提交、参数、启动顺序和离线汇总方法。

| 关注点 | 相关实验 |
| --- | --- |
| GEMM、RMSNorm、SwiGLU | [第一轮](tuning/results.md#第一轮)的分块、归约和中间张量 |
| 小矩阵与宽行 | [第二轮](tuning/results.md#第二轮)的布局成本和[第三轮](tuning/results.md#第三轮)的 4096 列回退修复 |
| FP32 权重与长 K | [第四轮](tuning/results.md#第四轮)的权重直读和[第五轮](tuning/results.md#第五轮)的流水与非对齐尾块 |
| 主机调度和波动 | [第六轮](tuning/results.md#第六轮)的连续提交、[跨进程复测](tuning/results.md#跨进程波动)与[精度汇总](tuning/results.md#精度汇总) |

## 开发与测试

- [贡献指南](contributing.md)涵盖代码位置、导入迁移、数值容差与[离线检查](contributing.md#offline-checks)。
- 基线测试分为[核心](../tests/llm/test_raw_torch.py)、[扩展](../tests/llm/test_raw_extended.py)和[分布式](../tests/distributed/test_raw_collectives.py)。
- 后端配对测试可按 [torch-npu](../tests/llm/test_torch_npu.py)、[Triton](../tests/llm/test_triton.py)、[TileLang](../tests/llm/test_tilelang.py)、[Ascend C](../tests/llm/test_ascendc.py) 分别查看。
