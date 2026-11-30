# 训练与推理算子移植调研及实施规划

## 1. 目标与范围

本文梳理 GitCode、GitHub 上可用于 Ascend-Kernel 的训练与推理基础设施，重点回答三个问题：哪些仓库包含可复用的设备代码，哪些算子适合当前仓库，移植应按什么顺序进行。

本仓库当前已有 GEMM、Grouped GEMM、FlashAttention、RMSNorm、SwiGLU、RoPE 的 Triton-Ascend 前向实现。已在 Ascend910、CANN 9.1.0、torch/torch_npu 2.14.0、Triton-Ascend 3.2.0 环境完成 26 项数值测试。现阶段的主要缺口是反向传播、训练融合、大词表 Loss、MoE 数据重排、KV Cache 管理和推理采样。

本文不将 Python 包装函数等同于设备 Kernel，也不默认 Ascend 950 的实现能在 Ascend910 上运行。所有候选算子仍需经过接口核对、独立数值参考和真实设备验证。

## 2. 移植方式分级

| 级别 | 含义 | 典型处理 |
| --- | --- | --- |
| A | 面向 Ascend 的 Triton 实现，依赖较少 | 调整导入、接口和块大小后直接验证 |
| B | 面向 Ascend 的 AscendC、TileLang 或 CATLASS 实现 | 迁移设备代码、Tiling、构建和 Python Binding，核对芯片及 CANN 版本 |
| C | 面向 GPU 的 Triton 实现 | 保留算法，改写硬件相关索引、自动调优和边界处理 |
| D | TorchNPU、CANN、vLLM 等框架的 API 包装 | 作为接口和数值参考，不视为独立 Kernel 移植 |

优先级使用 P0 至 P4：P0 为当前最直接的基础能力，P4 为模型专用或依赖较重的长期工作。

## 3. 重点仓库与可复用内容

| 仓库 | 方向 | 可复用内容 | 移植级别 |
| --- | --- | --- | --- |
| [Ascend/FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo/tree/main/fsdp_turbo/ops) | 训练、DeepSeek 与新架构 | Causal Conv1D、Chunk/Cut Cross Entropy、Lightning Indexer、Sinkhorn、mHC、稀疏 Attention、量化 | A/B/C |
| [Ascend/MindSpeed](https://gitcode.com/Ascend/MindSpeed/tree/master/mindspeed/ops) | 训练、MoE、通信融合 | L2Norm、Add+RMSNorm、Grouped GEMM、Token Permute、线性注意力组件、优化器及通信接口 | A/B/D |
| [Ascend/MindSpeed-Ops](https://gitcode.com/Ascend/MindSpeed-Ops) | 训练算子库 | Fused Cross Entropy、RmsNormWithoutWeight、RmsNormGated、Clipped SwiGLU、Inplace RoPE、L2Norm、Causal Conv1D、GDN/KDA | A/B |
| [SLAI-AITP/SLAI-T-Rex](https://github.com/SLAI-AITP/SLAI-T-Rex/tree/main/kernel) | 训练加速补丁和 AscendC 算子 | Scale RoPE 及梯度、Clipped SwiGLU 及反向、无权重 RMSNorm 及反向、稀疏 Shared-KV Attention | B/D |
| [linkedin/Liger-Kernel](https://github.com/linkedin/Liger-Kernel/tree/main/src/liger_kernel/ops) | 通用训练 Triton 算子 | RMSNorm、Add+RMSNorm、LayerNorm、GEGLU/SwiGLU、RoPE、Cross Entropy、Fused Linear CE、JSD/KL/TVD、GRPO Loss、MoE | A/C |
| [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops) | 线性注意力和状态空间模型 | Causal Conv1D、Cumsum、Solve Tril、Gated Delta Rule、KDA、GLA、Retention、RWKV | A/C |
| [flagos-ai/FlagGems](https://github.com/flagos-ai/FlagGems/tree/master/src/flag_gems/ops) | 通用 Triton 算子库 | Softmax、TopK、Sort、Gather/Scatter、Embedding、RMSNorm、FlashAttention、Scaled/Grouped GEMM | C，部分后端为 A |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend/tree/main/vllm_ascend/ops) | Ascend 推理 | Fused MoE、Gated RMSNorm、MLA、DSA、Rotary Embedding、Causal Conv1D、GDN/KDA、采样和结构化输出 | A/B/D |
| [sgl-project/sgl-kernel-npu](https://github.com/sgl-project/sgl-kernel-npu) | Ascend 推理算子库 | Attention、KV Cache、Sampler、CCE、MoE、LoRA、量化、稀疏 Attention、Causal Conv1D、Speculative Decode | B/D |
| [deepseek-ai/DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend) | Ascend 矩阵计算 | BF16/FP8/FP4 GEMM、Grouped GEMM、MoE、MQA Logits | B |
| [deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA) | MLA 和稀疏 Attention | Ascend 稀疏 Prefill/Decode、Norm+RoPE+Attention 融合 | B |
| [deepseek-ai/TileKernels](https://github.com/deepseek-ai/TileKernels) | TileLang 训练与推理算子 | MoE Routing、Per-token/Block/Channel 量化、SwiGLU+Quant、Engram、mHC、RoPE | B |
| [deepseek-ai/DeepSelect](https://github.com/deepseek-ai/DeepSelect) | TopK | DSA Indexer TopK、大词表 Sampling TopK、变长行 | B |
| [deepseek-ai/DeepEP-Ascend](https://github.com/deepseek-ai/DeepEP-Ascend) | 专家并行通信 | MoE Dispatch/Combine、Bucket Collectives、PP Send/Recv | B，暂不适合当前 Ascend910 |
| [triton-lang/triton-ascend](https://github.com/triton-lang/triton-ascend) | 编译器 | Triton-Ascend 支持能力、示例和兼容性参考 | 不作为算子来源 |
| [tile-ai/tilelang](https://github.com/tile-ai/tilelang) | Kernel DSL | TileLang 算法、调度和 Ascend 后端参考 | 不作为直接依赖引入 |

## 4. 算子候选清单

### 4.1 归一化与逐元素训练算子

| 算子 | 主要来源 | 价值与移植说明 | 优先级 |
| --- | --- | --- | --- |
| L2Norm 前向/反向 | [MindSpeed L2Norm](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/ops/triton/l2norm.py)、[MindSpeed-Ops](https://gitcode.com/Ascend/MindSpeed-Ops) | 与 RMSNorm 结构相近，含反向和 autograd，适合首先移植 | P0 |
| RMSNorm 反向 | [Liger RMSNorm](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/rms_norm.py)、[T-Rex RMSNorm](https://github.com/SLAI-AITP/SLAI-T-Rex/tree/main/kernel/csrc/wind_rms_norm_without_weight_backward) | 补齐现有前向实现，需返回输入和权重梯度 | P0 |
| Add+RMSNorm | [Liger Add+RMSNorm](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/fused_add_rms_norm.py)、[MindSpeed](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/ops/dropout_add_rms_norm.py) | 融合 Residual Add 和归一化，返回归一化结果及新 Residual | P0 |
| Dropout+Add+RMSNorm | [MindSpeed](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/ops/dropout_add_rms_norm.py) | 训练常用融合，需固定 RNG 语义并测试训练/评估模式 | P1 |
| Gated RMSNorm | [vLLM Ascend](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/fused_rms_norm_gated.py)、[MindSpeed-Ops](https://gitcode.com/Ascend/MindSpeed-Ops) | 归一化后与门控相乘，适用于 Qwen、KDA 等架构 | P1 |
| LayerNorm、Softmax | [Liger](https://github.com/linkedin/Liger-Kernel/tree/main/src/liger_kernel/ops)、[FlagGems](https://github.com/flagos-ai/FlagGems/tree/master/src/flag_gems/ops) | 通用基础算子，可复用 Reduction 和反向测试框架 | P1 |
| GEGLU、ReLU²、Dynamic Tanh | [Liger](https://github.com/linkedin/Liger-Kernel/tree/main/src/liger_kernel/ops) | 结构简单，适合补齐训练模型覆盖 | P2 |

### 4.2 激活函数与位置编码

| 算子 | 主要来源 | 价值与移植说明 | 优先级 |
| --- | --- | --- | --- |
| SwiGLU 反向 | [Liger SwiGLU](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/swiglu.py) | 与现有前向共用布局，直接补训练能力 | P0 |
| Clipped SwiGLU 前向/反向 | [FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo/tree/main/fsdp_turbo/ops/clipped_swiglu)、[T-Rex Forward](https://github.com/SLAI-AITP/SLAI-T-Rex/tree/main/kernel/csrc/wind_swi_glu_limit)、[T-Rex Backward](https://github.com/SLAI-AITP/SLAI-T-Rex/tree/main/kernel/csrc/wind_swi_glu_limit_backward) | 增加 Clamp、SiLU 和乘法融合，需明确 Gate/Value 顺序及 Clamp 参数 | P0 |
| RoPE 反向 | [Liger RoPE](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/rope.py)、[T-Rex](https://github.com/SLAI-AITP/SLAI-T-Rex/tree/main/kernel/csrc/wind_scale_rope_grad) | 覆盖 half-split 和 interleaved，测试 Cos/Sin 广播与梯度 | P0 |
| Scale+RoPE、Partial RoPE | [T-Rex](https://github.com/SLAI-AITP/SLAI-T-Rex/tree/main/kernel/csrc/wind_scale_rope)、[vLLM Ascend](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/rotary_embedding.py) | 支持只旋转部分 Head Dimension，减少 Scale 和 RoPE 两次遍历 | P1 |
| Q/K RoPE+KV Cache Update | [vLLM Ascend](https://github.com/vllm-project/vllm-ascend/tree/main/vllm_ascend/ops)、[FlashMLA](https://github.com/deepseek-ai/FlashMLA) | 面向 Decode，需明确 Position IDs、Cache Stride 和原位修改契约 | P2 |
| M-RoPE、Llama4 RoPE | [Liger](https://github.com/linkedin/Liger-Kernel/tree/main/src/liger_kernel/ops) | 多模态及特定模型支持，放在通用 RoPE 之后 | P3 |

### 4.3 大词表 Loss 与训练目标

| 算子 | 主要来源 | 价值与移植说明 | 优先级 |
| --- | --- | --- | --- |
| Cross Entropy 前向/反向 | [Liger Cross Entropy](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/cross_entropy.py)、[MindSpeed-Ops](https://gitcode.com/Ascend/MindSpeed-Ops) | 通用训练基础能力，先支持 Logits 输入和 Ignore Index | P1 |
| Fused Linear Cross Entropy | [Liger FLCE](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/fused_linear_cross_entropy.py) | 避免完整 Logits 常驻显存，是大词表训练的重点 | P1 |
| Chunk/Cut Cross Entropy | [FSDPTurbo CCE](https://gitcode.com/Ascend/FSDPTurbo/blob/main/fsdp_turbo/ops/triton/chunkloss_cce_kernels.py) | 已有 Ascend 前向、反向和双 Stream 参考；需重点验证 Event 顺序和原位梯度 | P1 |
| Vocab Parallel Cross Entropy | [Liger](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/vocab_parallel_cross_entropy.py) | 依赖张量并行通信，应在单卡 FLCE 稳定后实现 | P3 |
| KL/JSD/TVD、Fused Linear JSD | [Liger](https://github.com/linkedin/Liger-Kernel/tree/main/src/liger_kernel/ops) | 蒸馏和后训练常用，可复用 LogSumExp 与分块框架 | P2 |
| GRPO Loss | [Liger GRPO](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/grpo_loss.py) | 面向强化学习后训练，需与 MindSpeed-RL 的语义核对 | P3 |

FLCE 和 CCE 不应重复维护两套通用实现。先比较接口、显存和精度，再确定一个主实现；另一个仅作为对照。

### 4.4 MoE 与矩阵计算

| 算子 | 主要来源 | 价值与移植说明 | 优先级 |
| --- | --- | --- | --- |
| Token Permute/Unpermute | [MindSpeed Permute](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/ops/npu_moe_token_permute.py)、[Unpermute](https://gitcode.com/Ascend/MindSpeed/blob/master/mindspeed/ops/npu_moe_token_unpermute.py) | 与现有 Grouped GEMM 组成完整本地 MoE 路径，包含概率加权和重复 Token | P1 |
| Router TopK 与概率计算 | [TileKernels](https://github.com/deepseek-ai/TileKernels)、[DeepSelect](https://github.com/deepseek-ai/DeepSelect) | 支持 Expert 选择和 Sampling；先复用接口及参考，不直接引入 Ascend 950 专用代码 | P2 |
| MoE Align Block Size | [vLLM Ascend Fused MoE](https://github.com/vllm-project/vllm-ascend/tree/main/vllm_ascend/ops/fused_moe) | 将变长专家输入对齐到 GEMM Block，减少无效计算 | P2 |
| Contiguous/Masked Grouped GEMM | [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)、[DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend) | 分别面向 Prefill 和 CUDA Graph Decode，补现有 Packed M 轴布局 | P2 |
| Grouped GEMM+SwiGLU+Quant | [MindSpeed](https://gitcode.com/Ascend/MindSpeed/tree/master/mindspeed/ops)、[TileKernels](https://github.com/deepseek-ai/TileKernels) | 减少专家中间结果读写，依赖量化 Scale 布局 | P3 |
| FP8/FP4 GEMM | [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend) | 先核对芯片和 CANN，再决定复用 CATLASS 或接入库 | P3 |
| Dispatch/Combine | [DeepEP-Ascend](https://github.com/deepseek-ai/DeepEP-Ascend) | 面向专家并行，依赖 Ascend 950、UBMEM/URMA 和多卡拓扑 | P4 |

本地 MoE 的最小闭环为：Router → Permute → Grouped GEMM → SwiGLU → Grouped GEMM → Unpermute。先完成该闭环，再考虑跨卡 Dispatch/Combine。

### 4.5 Attention、KV Cache 与推理

| 算子 | 主要来源 | 价值与移植说明 | 优先级 |
| --- | --- | --- | --- |
| FlashAttention Backward | [Triton Tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/06-fused-attention.py)、[FlagGems](https://github.com/flagos-ai/FlagGems/tree/master/src/flag_gems/ops) | 训练必需，需保存 LogSumExp，并分别计算 dQ/dK/dV | P2 |
| Varlen Prefill/Decode | [vLLM Ascend](https://github.com/vllm-project/vllm-ascend/tree/main/vllm_ascend/ops)、[SGL Kernel NPU](https://github.com/sgl-project/sgl-kernel-npu) | 支持 Packed Sequence 和实际长度，避免 Padding 计算 | P2 |
| Paged KV Cache Read/Write | [SGL Kernel NPU](https://github.com/sgl-project/sgl-kernel-npu/tree/main/csrc)、[vLLM Ascend](https://github.com/vllm-project/vllm-ascend) | 支持 Block Table、Cache 更新和批量位置索引 | P2 |
| KV Cache Quant/Dequant | [SGL Kernel NPU](https://github.com/sgl-project/sgl-kernel-npu)、[vLLM Ascend](https://github.com/vllm-project/vllm-ascend) | 降低长上下文显存占用，需明确 Scale 和 Page 布局 | P3 |
| TopK/TopP、Sampler | [DeepSelect](https://github.com/deepseek-ai/DeepSelect)、[SGL Kernel NPU](https://github.com/sgl-project/sgl-kernel-npu/tree/main/csrc/sampler) | 大词表推理基础算子，覆盖排序、索引类型和变长行 | P2 |
| Speculative Decode Verify/Tree Attention | [SGL Kernel NPU](https://github.com/sgl-project/sgl-kernel-npu)、[vLLM Ascend](https://github.com/vllm-project/vllm-ascend) | 面向投机采样，依赖 Tree Mask 和草稿 Token 组织 | P3 |
| Grammar Bitmask | [vLLM Ascend](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/apply_grammar_bitmask.py)、[SGL Kernel NPU](https://github.com/sgl-project/sgl-kernel-npu/tree/main/csrc/apply_token_bitmask) | 结构化输出使用的 Logits Mask，实现简单、依赖少 | P3 |
| LoRA Gather/Scatter | [SGL Kernel NPU](https://github.com/sgl-project/sgl-kernel-npu/tree/main/csrc/lora) | 多 LoRA 推理使用，可复用 Gather 和 Grouped GEMM | P3 |

### 4.6 稀疏 Attention 与模型专用算子

| 算子 | 主要来源 | 价值与移植说明 | 优先级 |
| --- | --- | --- | --- |
| Lightning Indexer Score | [FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo/blob/main/fsdp_turbo/ops/triton/lightning_indexer_score.py) | 避免生成 `[B,S,H,P]` 中间分数，含 Ascend Tile 和尾块处理经验 | P3 |
| Sparse Shared-KV Attention | [T-Rex](https://github.com/SLAI-AITP/SLAI-T-Rex/tree/main/kernel/csrc/sparse_attn_series)、[SGL Kernel NPU](https://github.com/sgl-project/sgl-kernel-npu/tree/main/csrc/sparse_attn_sharedkv) | 包含前向、反向和 Metadata，适合 DeepSeek 稀疏训练 | P3 |
| Sparse Flash MLA | [FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo/tree/main/fsdp_turbo/ops/sparse_flash_mla)、[FlashMLA](https://github.com/deepseek-ai/FlashMLA) | MLA 专用布局，不能复用普通 BSHD 接口 | P4 |
| Sinkhorn、mHC Pre/Post | [FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo/tree/main/fsdp_turbo/ops/mhc)、[TileKernels](https://github.com/deepseek-ai/TileKernels) | DeepSeek HyperConnection 专用，含矩阵归一化和混合权重处理 | P4 |
| Engram Gate | [FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo/tree/main/fsdp_turbo/ops)、[TileKernels](https://github.com/deepseek-ai/TileKernels) | 包含门控、RMSNorm 和权重梯度归约，模型专用 | P4 |
| Compressor、Selected Attention | [FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo/tree/main/fsdp_turbo/ops) | DeepSeek 压缩注意力和候选 Token 选择，依赖完整稀疏路径 | P4 |

### 4.7 线性注意力与状态空间模型

| 算子 | 主要来源 | 价值与移植说明 | 优先级 |
| --- | --- | --- | --- |
| Causal Conv1D 前向 | [FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo/blob/main/fsdp_turbo/ops/triton/causal_conv1d_kernel.py)、[vLLM Ascend](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/causal_conv1d.py) | 支持 Bias、Residual、SiLU，先实现定长输入 | P2 |
| Causal Conv1D Backward | [FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo/blob/main/fsdp_turbo/ops/triton/causal_conv1d_kernel.py) | 包含权重、Bias、初始状态梯度，依赖 Slice 扩展 | P3 |
| Conv State Update | [FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo/blob/main/fsdp_turbo/ops/triton/causal_conv1d_kernel.py)、[SGL Kernel NPU](https://github.com/sgl-project/sgl-kernel-npu/tree/main/csrc/causal_conv1d_update) | Decode 状态更新，需明确原位修改和 Batch 索引 | P2 |
| Cumsum、Solve Tril | [MindSpeed](https://gitcode.com/Ascend/MindSpeed/tree/master/mindspeed/ops/triton)、[FLA](https://github.com/fla-org/flash-linear-attention) | GDN/KDA 公共组件，可独立验证 | P3 |
| Chunk Gated Delta Rule | [FLA](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/gated_delta_rule)、[MindSpeed-Ops](https://gitcode.com/Ascend/MindSpeed-Ops) | 由多个 Chunk Kernel 组成，应整体移植并做端到端梯度检查 | P4 |
| KDA、GLA、Retention、RWKV | [FLA](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops) | 模型覆盖广，但维护和测试成本高，按目标模型选择 | P4 |

线性注意力不能只移植单个 Chunk Kernel 后声明模型支持。验收必须覆盖完整前向、反向、变长序列和 Decode State。

## 5. 分阶段实施计划

### 阶段一：补齐现有算子的训练能力

范围：

1. L2Norm 前向/反向。
2. RMSNorm 反向、Add+RMSNorm 前向/反向。
3. SwiGLU 反向、Clipped SwiGLU 前向/反向。
4. RoPE 反向、Partial RoPE、Q/K 同时旋转。
5. 建立统一的 autograd 包装和梯度测试。

验收标准：FP16、BF16、FP32 前向及梯度均与 PyTorch FP32 参考一致；覆盖非整块维度、广播、空批次策略和重复调用；不改变既有公共接口的输出。

### 阶段二：通用训练算子与本地 MoE 闭环

范围：

1. Cross Entropy、FLCE/CCE。
2. LayerNorm、Softmax、GEGLU、Gated RMSNorm。
3. Token Permute/Unpermute。
4. Causal Conv1D 前向及 Decode State 更新。
5. 完成本地 MoE 前向，再补专家权重和输入梯度。

验收标准：大词表场景不物化完整 Softmax；Ignore Index、词表尾块和梯度缩放正确；MoE 覆盖空专家、单专家、重复 Token 和概率加权。

### 阶段三：推理路径

范围：

1. Varlen FlashAttention、FlashAttention Backward。
2. Paged KV Cache、Q/K RoPE+Cache Update。
3. TopK/TopP、Sampler。
4. Contiguous/Masked Grouped GEMM、MoE Align Block Size。
5. 按需要加入 Grammar Bitmask 和 Speculative Decode。

验收标准：覆盖 Prefill、单 Token Decode、多 Token Decode、变长 Batch、非连续 Page Table 和 Cache 边界；性能测试分别报告 Host 时间、NPU 时间和同步方式。

### 阶段四：专用模型与高性能后端

范围：

1. Lightning Indexer、Sparse Shared-KV Attention、Sparse MLA。
2. GDN/KDA、Sinkhorn、mHC、Engram。
3. FP8/FP4 GEMM 和量化 Attention。
4. DeepEP、MC2 通信融合。
5. 对热点算子增加 TileLang、AscendC 或 CATLASS 实现。

验收标准：先明确目标模型和硬件，再建立对应后端；Ascend 950 专用代码不得在 Ascend910 上静默执行或回退为未经验证的实现。

## 6. 不建议近期移植的内容

1. **重复的普通 GEMM、RMSNorm、RoPE 前向**：当前已有实现，应优先补变体和反向。
2. **仅封装官方 API 的算子包**：可复用接口和测试，但不增加独立 Kernel 能力。
3. **Ascend 950 专用 DeepEP、TileKernels、DeepGEMM-Ascend 代码**：当前 Ascend910 与 CANN 9.1.0 不满足其已声明的验证环境。
4. **MC2 通信融合**：依赖 HCCL、通信域和多卡拓扑，应在本地单卡算子稳定后单独立项。
5. **一次性引入整个 vLLM、SGLang 或 FLA 框架**：会引入大量全局注册、设备探测和模型依赖，不符合当前仓库保持后端可选的设计。
6. **未明确 Scale 布局的量化 GEMM**：FP8/FP4、MXFP8、W4A8 的格式和芯片约束不同，不能只移植数学外壳。

## 7. 单个算子的移植流程

### 7.1 接口核对

记录源仓库及固定 Commit，确认 Shape、Dtype、Layout、广播、累加精度、输入是否原位修改、输出分配方式和随机数语义。保留原版权、许可证和上游说明。

### 7.2 最小实现

优先移植一个明确布局的前向版本，移除源框架的注册、全局配置和模型依赖。Triton、TileLang、CATLASS 代码分别放在既有后端目录，不在顶层包导入时加载硬件依赖。

### 7.3 独立参考

使用 PyTorch eager 或官方 TorchNPU API 作为参考，不从被测 Kernel 反推测试公式。前向和反向均使用 FP32 中间参考，并根据输入类型和累加顺序设置容差。

### 7.4 边界与稳定性

至少覆盖小 Shape、非整块 Shape、代表性 Shape、空分组、变长输入和不连续输入拒绝路径。对原位修改、原子累加、多 Stream 和自动调优分别增加重复执行测试。

### 7.5 性能验收

通过公共包装函数测量，先预热 JIT，再同步 NPU。记录设备、CANN、torch_npu、后端版本、Shape、Dtype、Layout、块大小、预热和迭代次数，报告中位数及波动。正确性未通过前不进行性能对比。

## 8. 近期建议清单

下一批实现建议固定为以下八项，避免同时引入过多模型专用依赖：

1. L2Norm 前向/反向。
2. RMSNorm 反向。
3. Add+RMSNorm 前向/反向。
4. SwiGLU 反向。
5. Clipped SwiGLU 前向/反向。
6. RoPE 反向和 Partial RoPE。
7. Cross Entropy，随后实现 FLCE/CCE。
8. MoE Token Permute/Unpermute。

完成上述算子后，仓库将具备较完整的通用训练基础，再分别推进本地 MoE、推理 KV Cache 和稀疏 Attention 三条路径。


## 9. 与当前仓库实现对齐的决策规则

本路线图是候选池，不代表所有条目都已进入仓库、可在当前设备运行或已完成性能验证。合并实现前，应先以当前分支的代码和测试为准，按以下顺序决策：

1. **先补现有实现的缺口，再增加新算子**：对已有前向 Kernel，优先补 backward、autograd、边界测试和 API 稳定性；不要仅因上游实现更快就复制一份同功能 Kernel。
2. **以端到端调用链排序**：算子优先级不仅看单 Kernel 性能，还看能否连接现有模块。例如本地 MoE 的 Permute/Unpermute 应与 Grouped GEMM 一起验收，而不是只测孤立的重排。
3. **硬件与软件版本是准入条件**：将芯片型号、CANN、torch、torch_npu、Triton-Ascend 版本作为每个实现的兼容性元数据。无法确认支持矩阵的上游实现先标记为“待验证”，不纳入默认路径。
4. **区分 Kernel、适配层和参考实现**：只有包含可执行设备计算且能独立测试的实现才计入 Kernel 覆盖。TorchNPU API 包装、模型调用适配和上游 benchmark 仅作为参考或集成层。
5. **控制依赖和维护成本**：新增第三方依赖必须说明必要性、许可证、版本固定策略、安装影响及可选加载方式。避免在基础包导入阶段加载推理框架或编译工具链。

## 10. 统一算子规格与验收模板

每个进入实施阶段的算子应在 PR 描述或对应设计文档中补齐下列信息；复杂算子可单独建立 `design.md`。

| 项目 | 必须明确的内容 |
| --- | --- |
| 来源 | 上游仓库、文件路径、固定 Commit、许可证及本地修改摘要 |
| 功能契约 | 输入/输出 Shape、Dtype、Layout、属性、广播规则、错误输入行为 |
| 数值语义 | 累加精度、舍入、NaN/Inf、Ignore Index、随机数和确定性要求 |
| 内存语义 | 是否原位修改、别名关系、临时 Buffer、输出是否连续 |
| 设备约束 | 芯片系列、CANN、torch_npu、Triton-Ascend / TileLang 版本 |
| 测试矩阵 | 正常 Shape、尾块、极小/极大 Shape、非连续输入、梯度及重复运行 |
| 性能基线 | 参考实现、测试 Shape、预热次数、迭代次数、同步策略、延迟和显存 |
| 回退策略 | 不支持设备/版本时的明确报错或已验证回退，禁止静默切换到错误语义 |

建议统一测试分层：

- **L0：静态与导入** — 格式检查、导入不触发不必要的设备初始化、CPU 环境能跳过 NPU 测试。
- **L1：算子正确性** — 与独立 PyTorch 参考对比，分别检查前向、梯度和边界条件。
- **L2：集成正确性** — 从公共 Python API 调用，验证 dtype/layout、autograd 和模块组合。
- **L3：设备性能** — 在明确设备和软件版本上运行 benchmark；性能结果不作为跨设备绝对值比较。
- **L4：模型回归** — 仅对明确支持的模型/工作负载执行端到端验证，避免将单算子通过等同于模型可用。

## 11. 优先级评分与推进门槛

为了避免 P0/P1 仅凭主观判断不断膨胀，建议对候选算子按 1–5 分评估，并记录评分理由：

| 维度 | 权重 | 评分依据 |
| --- | ---: | --- |
| 当前仓库缺口 | 30% | 是否补齐现有 Kernel 的训练/推理能力，是否存在重复实现 |
| 目标工作负载收益 | 25% | 对实际模型路径、显存或吞吐的预期贡献 |
| 可移植性 | 20% | 上游是否具备可迁移设备实现，当前芯片/软件是否可支持 |
| 实施与验证成本 | 15% | 依赖、代码复杂度、梯度和边界验证工作量 |
| 维护风险 | 10% | 上游活跃度、接口稳定性、许可证和版本耦合 |

高分不自动意味着立即开发：若设备兼容性、许可证或正确性参考尚未明确，应先完成调研门槛。每个迭代建议只选取 2–4 个紧密相关的算子，完成正确性与集成后再扩展，减少并行移植导致的 API 分裂和测试债务。

## 12. 依赖、许可证与上游跟踪

- **固定来源版本**：路线图中的 `main`、`master` 链接便于浏览，但实现移植时必须记录 commit SHA；上游更新后应重新审查接口和许可证。
- **许可证审查**：复制代码前核实仓库及具体文件许可证，保留版权、NOTICE 和必要的修改说明；许可证不明确时只参考算法，不直接复制代码。
- **避免整库依赖**：优先抽取最小设备 Kernel 和必要测试，不把 FLA、vLLM、SGLang 等完整框架作为基础依赖。
- **上游状态维护**：候选项状态建议使用“待调研 / 已选型 / 实现中 / 已验证 / 暂缓”，并记录负责人、验证设备和最近复核日期。已验证只对记录的环境成立。
- **链接有效性**：GitHub/GitCode 文件路径可能随上游重构失效。进入开发前确认链接仍指向对应实现，并更新为稳定的文件路径或 commit permalink。

## 13. 推荐的近期执行顺序（可交付切片）

为把第 8 节候选清单转化为可审查的开发任务，建议按依赖关系拆分为以下小批次：

| 批次 | 交付内容 | 依赖/退出条件 |
| --- | --- | --- |
| A. 训练基础补齐 | RMSNorm backward、SwiGLU backward、RoPE backward | 前向接口稳定；FP32 参考与梯度测试可复用 |
| B. 融合归一化 | Add+RMSNorm、L2Norm | 明确 residual 输出和原位语义；独立与融合路径结果一致 |
| C. 激活与位置变体 | Clipped SwiGLU、Partial RoPE | 属性/布局契约固定；覆盖非整块和部分旋转维度 |
| D. Loss 主路径 | Cross Entropy → FLCE/CCE 选型 | 明确 ignore_index、loss reduction、梯度缩放；避免重复维护 |
| E. 本地 MoE 数据路径 | Token Permute/Unpermute | 与 Grouped GEMM 串联通过；空专家及重复 Token 测试通过 |

每个批次的完成定义（Definition of Done）：

- 公开 API、输入约束和不支持情形有文档说明；
- 单测、梯度测试和最小集成测试通过；
- 新增代码遵循仓库编码规范，格式/静态检查通过；
- 至少一组目标 NPU benchmark 有可复现记录，未测试的环境明确标注；
- PR 描述说明上游来源、许可证、接口变化、验证命令和已知限制。

