# 全等级 CANNBench 算子和 RSI 迭代计划

本文用于跟踪 Level 1 到 Level 5 的 standalone CANNBench 开发。任务契约仍以 `kernelbench/official-tasks/<level>/<operator>/` 下的 `desc.md`、`proto.yaml`、`cases.yaml` 和 `golden.py` 为准。

## 当前状态

- 任务目录共 60 个算子，覆盖 Level 1 到 Level 5。
- 当前项目的本地实验目标是按照 CANNBench `official-tasks` 2.1.1 的评分配置，使同一聚合方案的平台总分超过 8,000。这是本项目的目标值，不是平台规定的准入门槛。平台 Job 返回的 `overall_score`、`perf_metric`、`score_weight_profile`、精度通过数和每算子分数是唯一有效证据。
- `kernelbench/submission_package/cann_bench/` 已导出 60 个正式函数名。
- Level 3、Level 4 和 Level 5 已将官方 PyTorch 参考实现复制到 standalone 包内，运行时不读取主仓库源文件。
- 提交包使用 `cann_bench` distribution name，并由 `build.sh` 检查唯一的 `dist/cann_bench*.whl`。
- ZIP 结构、skill 规则和压缩完整性已通过本地检查。
- 历史目录中保留一轮 NPU 全等级 smoke 结果，但当前按 CPU-only 指令开发和验证，没有申请新的 NPU 资源，也没有把 CPU 结果当作平台分数。
- 最近一轮 CPU 容器回归为 21 个测试通过。新增全量 CPU 对拍在 5M 元素上限下检查 696 个官方 case，696 个全部通过，504 个超限 case 明确跳过。Exp 的 NPU 分支保持 Triton-Ascend 路由，RMSNorm 使用显式平方、均值、`rsqrt` 和缩放，避免平台安全 guard 禁止的高层 helper。
- Triton Exp 已恢复 `MODE/ALPHA/BETA` 常量特化，RMSNorm NPU 路径优先使用 `torch_npu.npu_rms_norm`，旧版本或 CPU 继续使用独立回退实现。

## 分批开发顺序

### 批次 A：Level 1 和 Level 2

保留已有 Exp、SwiGLU、RMSNorm、Softmax、动态量化、索引和融合算子实现。先复测所有公开用例，再对耗时最高的算子运行 RSI。每轮候选都要通过独立 PyTorch 对拍和同步 NPU 计时。

### 批次 B：Level 3 的逐元素、归约和索引

优先处理：

- `add_rms_norm_dynamic_quant`
- `dequant_swiglu_quant`
- `moe_gating_top_k_softmax`
- `top_k`
- `transpose`
- `unique`
- `strided_slice`
- `embedding_hash_table_lookup_or_insert`
- `scatter_block_update`

优化重点是尾块、非连续布局、dtype 提升、索引访存和主机分发开销。

### 批次 C：Level 3 的矩阵和卷积

优先处理：

- `grouped_matmul`
- `quant_matmul`
- `weight_quant_batch_matmul`
- `q4_0_dequant_matmul`
- `conv_2d`
- `depthwise_conv_2d`
- `conv_3d_backprop_filter`
- `roi_align`

优化重点是矩阵布局、分组切分、量化反解码、长 K 分块、对齐尾块和 workspace 复用。

### 批次 D：Level 4 融合算子

优先处理：

- `attention_residual`
- `gqa`
- `dynamic_mx_quant`
- `grouped_matmul_swiglu_quant`
- `linear_cross_entropy`
- `selective_scan`
- `sparse_flash_attention`
- `mla` 和 `mla_prolog`

优化重点是融合边界、序列长度分桶、KV 布局、归约流水和跨阶段同步。

### 批次 E：Level 5 长序列和递归算子

优先处理：

- `tensor_program_vm`
- `kimi_delta_attention`
- `lact_ttt_chunk`
- `compressed_sparse_attention_core`
- `sparse_lightning_indexer_grad_kl_loss_enhance`

优化重点是递归依赖、chunk 调度、稀疏索引、状态布局和长序列内存流量。

## RSI 单算子循环

每个算子独立执行下面的循环，候选源和运行证据放在 `/tmp/cannbench-rsi/<operator>/`：

1. 读取四份任务契约并记录正式函数签名。
2. 用独立 PyTorch 参考生成每个公开 case 的正确性结果。
3. 在同一 NPU、同一 CANN 和同一计时范围测量 baseline anchor。
4. 生成 campaign、reference 和 device profile，固定 case ID、dtype、shape 和属性。
5. 运行 RSI 搜索候选，记录候选源、编译日志、精度报告、每 case latency 和 score。
6. 只保留精度全过且性能没有破线的候选。性能回退保留在 run 目录，不覆盖上一轮 winner。
7. 将 winner 复制到 standalone 包，重跑全量公开 case 和包构建门禁。
8. 需要平台分数时，先重新读取版本、在线 Runner、配额、隐私和聚合码，使用新的 ZIP hash 和明确的 selected operator 提交，轮询到终态后再记录分数。配额不足或隐私范围未确认时只停留在本地开发。

## 平台评分目标门禁

平台目标超过 8,000 采用以下门禁，不能用自定义 CPU/NPU 比值替代平台结果：

1. 固定 `official-tasks` 版本、目标硬件、算子集合和聚合码。不同硬件或不同评分 profile 的结果不能合并比较。
2. 以 Job 返回的 `perf_metric` 和 `score_weight_profile` 解析每算子分数。先确认编译、运行和精度通过，再分析性能项。
3. 聚合方案只保留同一算子的最佳有效贡献。每个批次记录 ZIP SHA-256、Job ID、终态、通过用例数、`overall_score` 和每算子分数。
4. 平台配额不足时不上传、不重试、不伪造分数。CPU 测试仅用于接口、边界和独立参考对拍，等配额恢复且用户确认提交范围后再做真实评测。

上一轮成功的 Exp Job 返回 `overall_score=70.28656593331004`，其 `score_weight_profile=2`、`perf_metric=eq3`。这个分数只能作为历史基线，不能外推为全量得分。若平台继续对 60 个算子累加同类算子分，达到 8,000 需要全量平均每算子超过 133.333 分，最终仍以平台实际聚合返回值为准。

## 统一门禁

- 契约门禁：签名、属性、输出结构、dtype 和 shape 与 `proto.yaml` 完全一致。
- 精度门禁：所有公开 case 对独立 PyTorch 参考通过，包含非对齐和边界输入。
- 性能门禁：计时前后同步 NPU，warmup 与 measured iterations 分离，保留 per-case latency。
- 包门禁：`build.sh` 返回零，唯一 wheel 名称匹配 `cann_bench*.whl`，安装后精确导入公开签名。
- 归档门禁：ZIP 不包含 build cache、旧 wheel、egg-info、CSV、JSON、日志、profiling 文件或凭据。
- 交付门禁：只把 `succeeded` 任务作为成功，compile、correctness、performance 和 archive 状态分开记录。

## 资源和收尾

启动或重试前重新读取共享超节点 `AGENTS.md`，执行 `cluster.py mode` 和 `cluster.py scope`，然后按当前模式申请和核对资源。不要把具体节点写入代码或长期文档。

全部实验结束后先核对进程、容器和 `npu-smi`，再按原通道释放 JOB。停止容器和关闭隧道只针对已确认属于本次作业的资源。运行记录保存在 Git 忽略目录中，提交内容只包含源代码、测试、benchmark 工具和说明文档。
