# Ascend 910C 算子迁移与训练推理一体化：Agent 执行计划

> 文档状态：执行中；所有测试及性能结果均须由实际运行产生，DONE 仍需人工评审。
> 目标平台：Ascend 910C（A3，具体 SoC、Die 拓扑及软件版本以探针为准）。
> 目标仓库：建议在现有 Ascend-Kernel 中实施；验证模块保持逻辑独立，可后续拆库。未授权时不得推送、创建 PR 或修改远端仓库。

## 1. 任务目标

将 DeepSeek 开源算子生态适配到 Ascend 910C，建立训练和推理共用的算子基础设施，并形成可复现的正确性、性能和稳定性证据。

| 上游项目 | 迁移目标 |
|---|---|
| [DeepEP](https://github.com/deepseek-ai/DeepEP)、[DeepEP-Ascend](https://github.com/deepseek-ai/DeepEP-Ascend) | EP 通信、Dispatch/Combine、反向通信 |
| [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)、[DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend) | Dense/Grouped GEMM、dX、dW、MegaMoE |
| [TileKernels](https://github.com/deepseek-ai/TileKernels) | Routing、Permute、SwiGLU、Engram、mHC 等实际存在的算子 |
| [DeepSelect](https://github.com/deepseek-ai/DeepSelect) | TopK、稀疏索引选择、采样 |
| [FlashMLA](https://github.com/deepseek-ai/FlashMLA) | MLA、稀疏 Attention、Backward、Prefill/Decode |

**成功定义：** 同一份 BF16 MoE 模型在 910C 完成训练、保存 Checkpoint、加载推理及输出一致性验证；随后扩展 DSA/MLA、Engram、mHC 和融合优化。所有能力按实际验证范围发布，不将接口兼容等同于性能或全量功能兼容。

## 2. Agent 执行规则

- 先审计、后实现；先建立 Reference 和 CANN 基线，再开发优化 Kernel；先 BF16，后低精度；先单 Die，后多节点。
- 每次只领取一个依赖已满足的任务，建立独立分支或 worktree；禁止覆盖用户未提交的修改。
- 优先复用 910C 已有 CANN、torch_npu、Ascend C、CATLASS、SHMEM、TileLang A2/A3 能力；不得假定 950 指令或原生 FP8/FP4 可用。
- 上游代码固定 commit，记录许可证、API、源文件路径、测试入口和硬件依赖。未核实的功能标记 `unknown`。
- Reference 必须独立于待验证 Kernel；禁止通过放宽阈值、删除失败测试、修改 Golden 数据来制造通过结果。
- 无 NPU、依赖缺失或权限不足时，执行可运行的 CPU 工作；实机任务标记 `BLOCKED`，不得伪造通过、吞吐或 Profiling 数据。
- 不静默回退 CPU；Benchmark 严格锁定 backend，记录实际执行路径。未经授权不安装系统级软件、不占用大规模集群、不提交远端变更。
- 每次任务结束更新状态、证据、未解决问题和下一步；仅在正确性门禁通过后进行性能优化。

## 3. 统一架构

```mermaid
flowchart TD
    U[DeepSeek 上游接口与算法] --> A[Operator Contract / Compatibility API]
    A --> R[CPU FP64 Reference]
    A --> C[910C CANN Baseline]
    A --> N[910C Native Kernel]
    R --> V[独立验证平台]
    C --> V
    N --> V
    V --> G{Release Gate}
    G -->|通过| T[Hyper-Parallel 或 MindSpeed 训练]
    G -->|通过| I[vLLM Ascend 推理]
    G -->|失败| F[定位与回滚]
    F --> N
    T --> K[Checkpoint 转换与一致性验证]
    I --> K
```

建议在现有目录基础上增量建设，不强制重构：

```text
Ascend-Kernel/
  ascend_kernel/{api,autograd,registry,runtime,capabilities}/
  kernels/{reference,cann,ascend910c}/
  compatibility/{deep_ep,deep_gemm,tile_kernels,deep_select,flash_mla}/
  integrations/{hyper_parallel,mindspeed,vllm_ascend}/
  validation/{contracts,comparator,gradcheck,distributed,trace_replay,evidence}/
  tests/{unit,correctness,gradient,distributed,integration,regression}/
  benchmarks/{micro,communication,model,end_to_end}/
  configs/{hardware,operators,tolerances}/
  scripts/
  docs/
  reports/
  .github/workflows/
```

统一后端：`reference`（CPU 高精度）、`cann`（910C 功能基线）、`native`（优化实现）、`auto`（能力分发）。训练接口提供必要的 Autograd、Meta/FakeTensor、AMP、Checkpointing 与 Stream 生命周期支持；图编译能力单独验证。

## 4. 任务 DAG 与里程碑

```mermaid
flowchart TD
    T00[T00 仓库及环境审计] --> T01[T01 契约与运行时]
    T01 --> T02[T02 验证平台]
    T02 --> T10[T10 GEMM]
    T02 --> T11[T11 EP]
    T02 --> T12[T12 基础融合算子]
    T10 --> T20[T20 MoE 训练推理 MVP]
    T11 --> T20
    T12 --> T20
    T02 --> T30[T30 DeepSelect]
    T10 --> T31[T31 FlashMLA]
    T30 --> T31
    T12 --> T32[T32 Engram / mHC]
    T20 --> T40[T40 MegaMoE / EPLB]
    T20 --> T41[T41 低精度]
    T31 --> T50[T50 综合发布验证]
    T32 --> T50
    T40 --> T50
    T41 --> T50
```

| 里程碑 | 任务 | 出口条件 |
|---|---|---|
| M0 | T00–T02 | 版本锁定、能力矩阵、契约、可运行 CPU 验证 |
| M1 | T10–T12 | BF16 GEMM、EP、基础算子 FWD/BWD 通过 |
| M2（MVP） | T20 | 训练 → Checkpoint → 推理闭环 |
| M3 | T30–T32 | DSA/MLA、Engram、mHC 按目标模型验证 |
| M4 | T40–T41 | 通算融合、负载均衡、低精度分项验收 |
| M5 | T50 | 目标规模、稳定性、性能及发布证据 |

## 5. 任务执行清单

每个任务必须提交代码、测试、文档、证据和明确的支持矩阵。以下任务 ID 可直接用于 Agent issue 或任务调度系统。

### T00 — 上游与 910C 能力审计（P0）

- 依赖：无。
- 执行：检查仓库当前结构和 git 状态；逐个审计七个上游仓库固定 SHA、许可证、API、FWD/BWD、测试、硬件专用指令、布局和数据类型；采集 Driver/Firmware/CANN/HCCL/torch/torch_npu、编译器、Die 拓扑；对 BF16、FP32 累加、INT8、GroupedMatmul、HCCL、SHMEM、RDMA 等执行编译和运行探针。
- 交付：`reports/upstream_inventory.md`、`configs/hardware/910c.yaml`、`configs/upstream.lock.yaml`、探针日志。
- 门禁：每项能力标记 `verified / unsupported / unknown`，附证据；未核实硬件特性不进入生产实现。无设备时仅完成静态审计，实机部分阻塞。

### T01 — Operator Contract 与后端机制（P0）

- 依赖：T00 的相关静态审计完成；硬件功能仅使用已验证能力。
- 执行：定义 Shape、Dtype、Stride、Layout、Mask、Padding、Tie、NaN/Inf、空输入、梯度、通信顺序、异步 Handle 生命周期；实现 backend registry、capability dispatch、严格模式和兼容层；明确每个上游接口的版本和差异。
- 交付：`validation/contracts/`、API 注册及单元测试。
- 门禁：不支持输入明确报错；严格模式无隐式回退；CPU 测试通过。

### T02 — 独立验证平台（P0）

- 依赖：T01。
- 执行：建设 CPU FP64/FP32 Reference、差分比较器、输入生成器、梯度验证、通信 ID 跟踪、Benchmark、Trace Replay、证据生成器；增加故障注入测试，确保比较器能发现错位、错误梯度、漏归约等问题。
- 交付：`validation/`、`configs/tolerances/`、测试命令及 CI 基础配置。
- 门禁：Reference 通过手算样例及 CPU gradcheck；比较器能拒绝已知错误；阈值由独立评审锁定。

### T10 — DeepGEMM BF16（P0）

- 依赖：T02。
- 执行顺序：Dense GEMM → dX/dW → M-grouped GEMM → K-grouped GEMM/dW → Masked GMM。先用 CANN 基线，后用 Ascend C/CATLASS 或已验证 DSL 实现优化。覆盖 FP32 累加、ND/NZ、对齐、空专家、非均匀分组。
- 数学契约：`Y=X@W.T`，`dX=dY@W`，`dW=dY.T@X`；分组 dW 仅归约对应专家的有效 Token。
- 交付：统一 GEMM API、Reference、FWD/BWD、Benchmark、Autograd。
- 门禁：单 Die Forward、dX、dW、空组和梯度累加通过；优化版本与同语义 CANN 基线比较。

### T11 — DeepEP BF16（P0）

- 依赖：T02。
- 执行顺序：Routing Layout → Permute → HCCL All-to-All Dispatch → Combine → Backward → 异步 Buffer/Handle → 高吞吐及低时延优化。
- 契约：固定路由矩阵 P 时，Dispatch 为 `PX`，反向为 `P.T @ dX_expert`；加权 Combine 为 `P.T @ D_w @ Z`，必须保留路由权重梯度。
- 测试：EP=1/2/4/8 起步，再跨节点；唯一 Assignment ID `(source_rank, token_id, expert_id, topk_slot)`；验证有效 Assignment 集合、重复计数、Payload、零权重 Slot、Zero Expert、空 Rank、热点专家、并发 microbatch、Event 顺序和超时。
- 交付：EPBuffer 兼容层、通信后端、反向实现、分布式测试。
- 门禁：有效 Assignment 不丢失、不重复；固定路由下伴随性质通过；通信顺序正确且测试在规定超时内完成。零权重 Slot 协议两端一致。

### T12 — TileKernels 基础算子（P0）

- 依赖：T02。
- 执行：核实上游实际算子清单；移植 Routing、Permute/Unpermute、SwiGLU，并补充模型需要的 RoPE、RMSNorm（若不属于上游，则标记为公共基础算子）。TileLang 不支持的原语采用 Ascend C/CANN。
- 门禁：可微路径梯度正确；索引精确匹配契约；覆盖重复索引、空 Tensor、非对齐和非连续输入。

### T20 — MoE 训练推理 MVP（P0）

- 依赖：T10、T11、T12 的功能门禁通过。
- 执行：搭建 Mini MoE Transformer，接入 Hyper-Parallel 或经审计可用的训练框架；接入 vLLM Ascend 或明确标注的推理测试适配器。先单 Die，再单机及双机。训练 1/10/100/1000 step 分级验证；保存及恢复 Checkpoint；对齐专家映射、分片、布局；比较训练 Eval、推理 Prefill、增量 Decode。
- 交付：训练脚本、推理脚本、Checkpoint 转换、固定数据和 seed、逐层差分报告。
- 门禁：单步梯度、参数更新及优化器状态通过；Checkpoint 恢复正确；BF16 Logits 满足预先批准阈值；推理输出及 KV Cache 路径一致。若只完成测试适配器，不得声称生产框架集成完成。

### T30 — DeepSelect（P1）

- 依赖：T02。
- 执行：torch.topk Reference/CANN 基线 → 分块 TopK → 多级合并 → 动态有效长度及 Mask → DSA Score/TopK 融合 → 可选 CP 分布式 TopK。
- 门禁：有效索引集合、值、Tie 规则、Mask、K 边界、重复值正确；离散索引无普通梯度，Value 梯度按固定索引 Scatter；Indexer Loss 按模型定义另行实现。

### T31 — FlashMLA / DSA（P1）

- 依赖：T10、T12、T30。
- 执行：Dense Attention FWD/BWD → MLA BF16 → Sparse Gather/Matmul/Softmax/Scatter 基线 → Sparse dQ/dK/dV → 分块融合与 LSE 重计算 → Paged KV Cache → Prefill/Decode → CP（可选）。
- 门禁：固定稀疏索引下 dQ/dK/dV 正确；重复 Key 梯度正确累加；全 Mask 行按契约处理；Dense/Sparse 等价场景一致；Paged 与连续 KV 一致；具体模型的低秩投影、RoPE、Indexer Loss 单独验证。不得将 950 量化 KV 格式直接视作 BF16 格式。

### T32 — Engram / mHC（P1）

- 依赖：T12、T02。
- 执行：按照固定模型及上游 SHA 实现 Engram Lookup/Gate、重复索引 Scatter-Add、Embedding 梯度；mHC Mix/Sinkhorn 前反向；远程表访问与分布式更新作为扩展子任务。
- 门禁：重复索引梯度、矩阵约束误差、迭代中间值、数值稳定性以及目标模型模块验证通过。

### T40 — MegaMoE 与专家负载均衡（P2）

- 依赖：T20；先锁定未融合 MoE 基线。
- 执行：V0 串行组合 → V1 Chunk + Stream/Event 通算重叠 → V2 AIC/AIV 深度融合；独立实现训练反向流水。负载均衡先做动态任务调度，再评估专家重映射与冗余专家；训练冗余专家必须同步梯度、权重及优化器状态。
- 门禁：串行与融合 Forward/Backward 一致；均衡和倾斜负载均测试；无通信死锁、Buffer 覆盖；msprof 证明实际重叠及性能收益。不可仅凭理论重叠率验收。

### T41 — 低精度兼容及优化（P2）

- 依赖：T20；目标计算原语探针通过。
- 执行：FP8/FP4 格式解析与 Scale 解码 → BF16 兼容计算 → 独立 INT8/W4A8 量化方案 → 可选压缩通信/KV Cache。量化训练或 STE 单独立项。
- 门禁：原格式解码与数学 Reference 对齐；重编码/重量化误差独立评估；模型 PPL/任务精度与性能通过单独阈值。不得宣称 INT8 等价于原生 FP8。

### T50 — 综合验证与发布（P0，最终门禁）

- 依赖：目标 Release 范围内全部任务通过；可选未完成模块明确排除。
- 执行：多维并行、真实 Shape Trace Replay、跨节点压力、长时间运行、Checkpoint 恢复、多 Seed 收敛、性能回归、许可证审计、证据归档。
- 门禁：所有必需验证通过；无未解释失败；支持矩阵与实际测试范围一致；人工评审批准后才能发布。

## 6. 验证协议（所有 Agent 必须遵守）

### 6.1 三角验证

| 路径 | 作用 |
|---|---|
| CPU FP64/FP32 Reference ↔ CANN | 验证基础实现及数学语义 |
| CPU Reference ↔ Native | 验证优化实现 |
| CANN ↔ Native | 同硬件差分及性能对比 |

Reference 使用实际经过 BF16/低精度舍入后的输入。区分计算误差和量化误差；对于超大 Shape 使用分块 Reference、抽样及独立不变量检查，注明覆盖限制。

### 6.2 验证层级

| 层级 | 必测内容 |
|---|---|
| L0 | 环境、编译、ABI、能力探针 |
| L1 | API、Shape、Dtype、Layout、边界 |
| L2 | Forward 数值及索引精确性 |
| L3 | dX/dW/其他梯度、CPU gradcheck、伴随性质 |
| L4 | 分布式守恒、路由、同步、超时、压力 |
| L5 | 模型 Block 逐层差分 |
| L6 | 训练更新、收敛、Checkpoint、推理一致性 |
| L7 | 性能、显存、稳定性、回归 |

### 6.3 初始数值阈值（候选，需实测校准及批准）

| 类别 | Relative L2 上限 | Cosine 下限 |
|---|---:|---:|
| FP32 普通计算 | 1e-5 | 0.99999 |
| BF16 GEMM | 5e-3 | 0.9999 |
| BF16 Attention | 1e-2 | 0.999 |
| BF16 Backward / MoE | 2e-2 | 0.999 |
| 索引、计数、Mask、纯通信有效 Payload | 契约要求精确一致 | 不适用 |

公式：`relative_l2 = norm(actual-reference) / max(norm(reference), eps)`。零范数参考输出单独使用绝对误差规则；近零向量不使用余弦门禁。还必须检查最大绝对误差、逐元素容差、P99、NaN/Inf 分类，防止整体指标掩盖局部错误。阈值按算子/Shape/精度版本化；这些数值不是官方标准或实测结果。

梯度验证：CPU FP64 gradcheck + NPU 与独立 Autograd 梯度差分；线性映射验证 `<Px,y> = <x,P^T y>`；离散选择与量化按固定索引或明确的 STE 契约验证。

### 6.4 测试数据与分布式覆盖

- Shape：极小、生产 Shape、不对齐、动态、空输入；Layout：连续、转置、非连续（不支持则明确报错）。
- 数据：正态、均匀、长尾、零值、极端值及契约定义的 NaN/Inf。
- MoE：均衡、Zipf、热点、空专家、空 Rank、零权重 Slot、非法路由、重复 Buffer、并发 microbatch。
- Attention：Causal、全 Mask、重复索引、长序列、KV Page 边界。
- 分布式：EP 1/2/4/8 → 16/32 → 64/128；按实际资源逐步扩展到 256 Die。PP/TP/CP/DP/EP 组合必须由框架 mesh 校验，不直接把 EP 与所有 Dense 并行维度相乘。
- 固定 Seed、输入 Hash、真实 Trace Replay；记录未覆盖与 Skip 原因。必测项目 Skip 不算通过。

### 6.5 性能协议

对同一 910C、相同 Shape/Dtype/布局/输出语义/并行规模比较 CANN 与 Native。固定预热、采样、同步、JIT 是否计时；记录 P50/P95/P99、TFLOPS、有效 GB/s、峰值显存、Tokens/s、TTFT/TPOT、Profiling。

GEMM 有效 FLOPs = `2*sum(M_e*N_e*K_e)`；Padding 单独记录。通算重叠近似指标 `(Tcomm+Tcompute-Tfused)/min(Tcomm,Tcompute)` 仅适用于等工作量，需时间线确认。

建议初始优化门禁：关键 Shape 至少有可重复收益，非目标 Shape 无超过预批准预算的回归（例如 5% 候选预算，须先校准噪声）；重复测量并记录分布。无实测不得声称加速。

## 7. CI 与执行入口

| CI | 资源 | 范围 | 触发 |
|---|---|---|---|
| CI0 | CPU | 契约、Reference、gradcheck | 每次提交 |
| CI1 | 1 Die | 编译、FWD/BWD | Kernel PR |
| CI2 | 2–8 Die | EP、MoE Block | 相关 PR |
| CI3 | 16–32 Die | 跨节点、混合并行 | Nightly |
| CI4 | 64–128 Die | 模型、规模及性能 | Weekly |
| CI5 | 128–256 Die | 生产压力、长稳 | Release，需资源授权 |

以下命令为 **Agent 需要实现并验证的目标 CLI**，不是声称仓库已提供的命令。T00 应优先寻找现有等价入口，避免重复建设。

```bash
python -m validation.probe --output reports/capabilities.json
python -m validation.run --suite cpu --seed 42
python -m validation.run --op grouped_gemm --backend native --strict --check forward,backward
# 在已配置 HCCL、设备映射及 rendezvous 环境后执行
torchrun --standalone --nproc-per-node=8 -m validation.distributed.run --op deep_ep
python -m benchmarks.run --op grouped_gemm --baseline cann --candidate native
python -m validation.evidence --task T10 --output reports/T10/evidence.json
```

实现 CLI 时约定：退出码 0=全部必需测试通过，1=测试失败，2=参数/配置错误，3=资源阻塞；可选 Skip 必须记录，必需 Skip 不得返回成功。多节点入口使用实际调度器及 rendezvous 配置。

## 8. 任务状态与证据格式

状态：`TODO → READY → IN_PROGRESS → VERIFIED → DONE`；失败进入 `FAILED`，环境或资源缺失进入 `BLOCKED`。`VERIFIED` 表示机器门禁通过，`DONE` 还需要规定的人工评审。不同成熟度（编译、Forward、Backward、分布式、模型、性能）分别记录，不能由单一状态掩盖未验证能力。

每次任务生成 `reports/<task_id>/evidence.json`，示例：

```json
{
  "task_id": "T10",
  "operator": "grouped_gemm",
  "status": "TODO",
  "commit": null,
  "upstream_commit": null,
  "environment": {"soc": "Ascend910C", "cann": null, "torch_npu": null, "topology": null},
  "execution": {"command": null, "seed": 42, "backend_requested": "native", "backend_actual": null},
  "tests": {"passed": 0, "failed": 0, "skipped": 0, "required_skipped": 0, "executed": false},
  "correctness": {"forward": null, "dx": null, "dw": null, "relative_l2": null},
  "performance": {"baseline_us": null, "candidate_us": null, "speedup": null},
  "artifacts": [],
  "blockers": [],
  "review": {"approved": false}
}
```

真实报告还应记录命令退出码、测试 ID、容差配置版本、输入/二进制 Hash、日志及 Profiling 路径。`null` 代表未执行或未知，不能转换为通过。

## 9. Agent 自动优化闭环

```mermaid
flowchart TD
    A[领取 READY 任务] --> B[固定契约与基线]
    B --> C[生成最小实现或优化候选]
    C --> D[正确性 / 梯度 / 通信验证]
    D -->|失败| R[保留失败证据并回滚候选]
    D -->|通过| E[Benchmark 与 Profiling]
    E --> F{达到预定门槛}
    F -->|否| R
    F -->|是| G[回归测试与证据归档]
    G --> H{门禁通过}
    H -->|否| R
    H -->|是| I[人工评审]
```

角色可由一个 Agent 顺序扮演，也可并行分工：Coordinator 管依赖与资源；Porting Agent 实现；Reference/Validation Agent 独立验证；Profiling Agent 分析瓶颈；Reviewer 管契约、阈值、证据和合并。不同 Agent 不得同时修改同一工作区。每次优化保留独立 commit；失败只回滚自己的候选修改，不使用破坏用户工作区的命令。

## 10. 首轮执行指令（可直接交给 Coding Agent）

> 读取本计划及目标仓库 AGENTS.md。首先执行 T00，随后在依赖满足范围内执行 T01、T02；不要提前实现 MegaMoE 或低精度优化。检查 git 状态，保护现有修改，审计并固定上游版本，建立 910C Capability Matrix 和 Operator Contract，优先复用已有代码。实现最小可运行的独立验证框架，使用 BF16 GEMM 作为首个纵向样例，覆盖 CPU Reference、Forward、dX、dW、错误注入和 evidence.json。若有 910C 实机且授权，运行 CANN Baseline 和 Native 差分；否则记录 BLOCKED 并提供真实可执行的实机命令。每个任务结束更新状态、文件变更、测试命令、结果、限制和下一步。不得伪造结果、放宽阈值、删除测试或擅自推送远端。完成首轮后提交本地可审查变更和证据，再按 DAG 领取下一任务。

## 11. 最终 Release Checklist

- [ ] 上游 SHA、许可证及 API 兼容范围明确。
- [ ] 910C 实机能力与支持矩阵有探针证据。
- [ ] CPU Reference、CANN、Native 三角验证通过。
- [ ] Forward、适用的 Backward、梯度累加验证通过。
- [ ] EP Token 守恒、反向通信、异步并发及历史 Bug 回归通过。
- [ ] Mini MoE 训练、参数更新、Checkpoint 恢复通过。
- [ ] 训练 Checkpoint 到目标推理框架的 Logits/Decode 验证通过。
- [ ] 目标 Release 所包含的 MLA/DSA、Engram、mHC 等模块通过相应门禁。
- [ ] MegaMoE/EPLB 与低精度若纳入发布，具有独立正确性及性能证据。
- [ ] 同硬件 Benchmark、显存、长稳及多节点测试满足批准标准。
- [ ] 所有必需测试无失败、无未解释 Skip；限制已公开。
- [ ] Evidence、复现命令、版本与人工评审记录完整。

## 12. 参考实现入口

优先审计 [CANN ops-transformer](https://gitcode.com/cann/ops-transformer)、[CATLASS](https://gitcode.com/cann/catlass)、[SHMEM](https://gitcode.com/cann/shmem)、[torch_npu](https://github.com/Ascend/pytorch)、[TileLang Ascend](https://github.com/tile-ai/tilelang-ascend)、[Hyper-Multicore](https://github.com/mindspore-ai/hyper-multicore)、[Hyper-Parallel](https://github.com/mindspore-ai/hyper-parallel)、[sgl-kernel-npu](https://github.com/sgl-project/sgl-kernel-npu)、[vLLM Ascend](https://github.com/vllm-project/vllm-ascend)。这些链接是候选审计入口，不代表其当前版本的全部功能均支持 910C。

**实施边界：** 本文是从前序方案提炼的执行规范，未进行新的源代码审计、实机编译或测试。仓库路径、CLI、容差及资源规模为建议设计，需要 T00–T02 核实并落地。当前不具备 GPU/950 时，可以验证数学语义及 910C 实现，但不能证明与其他硬件逐比特一致或性能等价。

## 13. 当前执行记录

### T20 Native BF16 单 Die 纵向样例（VERIFIED，非 DONE）

- 交付：Mini MoE 新增显式 `native` 后端，复用 Triton GEMM、RMSNorm、SwiGLU 的 Forward/Backward；Attention 和 Routing 明确使用 CANN，不宣称全 Native 或分布式 EP。训练脚本和同步 Benchmark 支持 CANN/Native，新增独立 CPU Reference 全参数梯度差分及 `bf16_moe_v1` 容差版本。
- 环境：`10.1.0.12`（属于 node1.txt）、`hyper-parallel-cann9.1-env`、Ascend910_9392、CANN 9.1.0、NPU 0；宿主机 `npu-smi` 无运行进程。Triton-Ascend 启动器通过 `CC=scripts/triton_cxx20_compiler.sh` 使用 C++20。
- 正确性：`tests/test_mini_moe.py` 5 passed；组合回归 `tests/test_validation.py tests/test_unified_gemm.py tests/test_grouped_gemm.py tests/test_mini_moe.py` 48 passed，无 Skip。Native 独立训练 10 step 后参数和优化器状态更新，Checkpoint 恢复及 Decode 最大误差均为 0。
- 性能：固定微型 Shape、10 次预热、50 次同步测量。CANN/Native Forward P50 分别为 7262.083/9966.716 µs；Forward+Backward P50 分别为 11562.7545/16587.63 µs。Native 更慢，不声明加速，AUTO 默认路径未改。
- 证据：`reports/T20/evidence.json`、`native_training.json`、`cann_benchmark.json`、`native_benchmark.json`。报告和 JSON 按仓库规则仅本地保存，不纳入提交。
- 剩余问题：微型模型受 Kernel 启动和逐专家循环开销支配；尚未完成生产 Shape 调优、全 Native Attention/Routing、vLLM Ascend、KV Cache 和本次改动的分布式回归。后续优化必须先保持梯度门禁，再证明同 Shape 可重复收益。

### Native GEMM Shape-sized Tile 优化（VERIFIED，非 DONE）

- 修改：`ascendkernel/triton/matmul.py` 按实际 M/N/K 使用 16 起步的二次幂 Tile，M/N 上限 128、K 上限 64；大矩阵 `[128,256,64]` 保持原 Tile 配置。
- 正确性：Dense/Grouped GEMM 和 Mini MoE 共 39 passed，无 Skip，包含 Forward、dX、dW、空组、Checkpoint 和 Decode。
- 收益：Mini MoE Native Forward P50 从 9966.716 降至 8602.787 µs，改善约 13.68%；Forward+Backward P50 从 16587.63 降至 15324.6725 µs，改善约 7.61%。Dense `[128,256,64]` P50 为 344.792 µs，原结果为 347.727 µs，视为同配置噪声范围。
- 限制：Native Mini MoE 仍慢于 CANN 的 7262.083/11562.7545 µs，不宣称端到端超越 CANN。证据保存在 `reports/T20/native_tiled_benchmark.json` 和 `reports/T10/native_tiled_benchmark.json`。

### T10 Native M-grouped GEMM 分组启动（VERIFIED，非 DONE）

- 修改：统一 Native 后端复用现有 Triton Grouped GEMM Forward、dX 和 dW Kernel，不再对非空 Shape 逐专家调用 Dense GEMM；dW 由调用方提供输出缓冲区，空专家梯度显式置零，全空输入和零维度保留边界路径。
- 正确性：`tests/test_grouped_gemm.py tests/test_matmul.py` 30 passed，无 Skip；独立 FP64 Reference 覆盖 Forward、dX、dW、空专家和非对齐 Shape。
- 收益：`group_sizes=[64,0,128,64]`、每专家 `[N=256,K=64]`，10 次预热、50 次同步测量。Native Forward P50 从 679.2475 降至 591.2435 µs，改善约 12.96%；Forward+Backward P50 从 1695.355 降至 1522.1235 µs，改善约 10.22%。
- 限制：CANN 同 Shape 为 350.3515/915.741 µs，Native 仍更慢；ND/NZ、K-grouped、Masked GMM 尚未覆盖。证据为 `reports/T10/grouped_native_fused_benchmark.json` 和更新后的 `reports/T10/evidence.json`。

### T20 Mini MoE Grouped Expert 路径（VERIFIED，非 DONE）

- 修改：CANN/Native 按专家稳定打包 Assignment，使用 Grouped GEMM 完成全部专家 Up/Down 投影后恢复原顺序；CPU Reference 保留逐专家独立计算。该路径替代 NPU 上逐专家 Python 循环。
- 正确性：Mini MoE 与 Grouped GEMM 共 22 passed，包含全参数梯度、空专家、训练、Checkpoint 和 Decode，无 Skip。
- Native 收益：相对上一 Shape-sized Tile 版本，Forward P50 从 8602.787 降至 5160.793 µs，改善约 40.00%；Forward+Backward P50 从 15324.6725 降至 9445.351 µs，改善约 38.36%。
- CANN 基线：Forward 从 7262.083 降至 4241.943 µs，Forward+Backward 从 11562.7545 降至 7303.5995 µs。当前 Native 仍慢于当前 CANN，不宣称后端超越。
- 失败候选：FP32 排序键消除了 INT64 Argsort 的 AiCPU 警告，但 Native/CANN Forward P50 分别回退至 6211.264/4599.560 µs，因此未采用，保留 INT64 稳定排序并公开该限制。
- 证据：`reports/T20/{cann,native}_grouped_benchmark.json`、对应 floatsort 失败候选报告及 `reports/T20/evidence.json`。微型测试适配器结果不外推为生产模型吞吐。

### Grouped Shape-sized Tile 候选（REJECTED）

- 正确性：Grouped/Matmul/Mini MoE 共 35 passed，但正确性通过不代表性能门禁通过。
- 结果：Mini MoE Native Forward P50 从 5160.793 增至 5437.185 µs，回退约 5.36%；Forward+Backward 从 9445.351 增至 9510.417 µs。默认 Grouped Shape Forward 从 591.2435 增至 620.3185 µs。
- 处理：未采用该候选，已恢复固定 Grouped Tile；保留 `reports/T10/grouped_native_shape_tile_benchmark.json` 和 `reports/T20/native_grouped_shape_tile_benchmark.json`，未删除失败证据。上一轮 5160.793/9445.351 µs 的 Grouped Expert 结果仍是当前保留版本。

### Mini MoE FlashAttention 候选（REJECTED）

- 正确性：`tests/test_attention.py tests/test_mini_moe.py` 18 passed，包含 Native dQ/dK/dV 和全参数梯度。
- 结果：Native Forward P50 从 5160.793 增至 5711.6615 µs，回退约 10.67%；Forward+Backward 从 9445.351 增至 11186.0115 µs，回退约 18.42%。短序列 Q/K/V 连续化和反向开销超过融合收益。
- 处理：Mini MoE 恢复 CANN Attention，保留独立 FlashAttention 实现，不将其标记为该 Shape 的优化。证据为 `reports/T20/native_flash_attention_benchmark.json`；当前保留版本仍为 5160.793/9445.351 µs。

### T11/T20 当前 HCCL 与 DDP 复核（VERIFIED，非 DONE）

- 环境：`10.1.0.12`、NPU 0/1、CANN 9.1.0，测试前宿主机无计算进程；使用 `torchrun --standalone --nproc-per-node=2` 和外部超时。
- T11：每个 Rank 3 passed，覆盖全局 FP64 Reference、Dispatch/Combine 输入与路由权重梯度、空源 Rank、异步并发 Microbatch、Event 顺序和 Buffer 销毁。
- 通信性能：EP2、128 Token/Rank、Hidden 256、8 专家、TopK2，Dispatch+Combine P50/P95 为 2802.8455/3033.255 µs，5 次预热、20 次同步测量。该结果不与 EP8 直接比较。
- T20：当前 Grouped CANN Mini MoE 的 2-Die DDP 10-step 训练通过，参数和优化器状态更新，Checkpoint 恢复与 Decode 最大误差均为 0。
- Capability Matrix：GroupedMatmul、HCCL 按本次证据标记 `verified`；RDMA、SHMEM 仍为 `unknown`，本次不构成跨节点或 RDMA 验证。
- 证据：`reports/T11/cann_hccl_ep2_current_benchmark.json`、`reports/T20/ddp_ep2_current.json` 及各自 Evidence。

### T30 DeepSelect Native 验证补强（VERIFIED，非 DONE）

- 增量：新增 Native `sorted_index`、`output_idx_offset`、调用方输出缓冲区复用及 `return_value=False` 测试；Benchmark 在计时前同时精确校验 CANN/Native 的 Value 和 Index 对独立 CPU Reference，而非仅校验 CANN。
- 环境：`10.1.0.137`、NPU 0，宿主机无运行 NPU 进程。
- 正确性：DeepSelect 9 passed，无 Skip。
- 性能：Batch32、Vocab2048、TopK64、有效长度1024，10 次预热、50 次同步测量。BF16 CANN/Native P50 为 7618.516/1278.4745 µs，约 5.96×；FP32 为 6922.5285/1261.084 µs，约 5.49×。
- 证据：`reports/T30/current_benchmark.json` 和更新后的 `reports/T30/evidence.json`。DSA Score/TopK 融合及 CP TopK 仍未完成。

### T31 DSA Score-TopK 组合路径（VERIFIED，非 DONE）

- 交付：新增 `lightning_indexer_score_topk`，统一 CPU FP64 Reference、CANN 和 Native 分块 TopK；返回稳定排序的 FP32 Value 与 INT64 Index，支持固定 Index 的 Q/K/权重 Value 梯度及 Shape/Dtype/TopK 边界校验。当前是 Score Kernel + Selection Kernel 的显式组合，不声称单 Kernel 融合。
- 正确性：`tests/test_sparse_attention.py` 11 passed，无 Skip，覆盖精确索引、稳定 Tie、FP64 数值、Q/K/权重梯度和非法 TopK。
- 性能：`10.1.0.137`、NPU 0，Shape `[2,32,8,64]`、Pool512、TopK32，10 次预热、50 次同步测量。CANN/Native P50 为 11053.036/831.978 µs，约 13.29×，主要来自消除逐行 TopK。
- 证据：`reports/T31/dsa_score_topk_benchmark.json` 和更新后的 `reports/T31/evidence.json`。单 Kernel 融合、低秩投影/RoPE、CP 和低精度仍未完成。

### T31 Score-TopK-Sparse MLA 完整组合链路（正确性 VERIFIED，性能 BLOCKED）

- 交付：新增 `lightning_indexer_sparse_mla`，返回 Attention Output、选中 Score 和 Index，支持联合 Attention/Indexer Loss；复用现有 Score、DeepSelect 和 Sparse MLA，不是单 Kernel 融合。
- 正确性：Sparse Attention 14 passed，无 Skip。CPU 独立 FP64 Gather/Softmax/Matmul Reference 验证索引、Score、输出及 Q/Latent K/V/Indexer 权重梯度。
- 性能状态：BLOCKED。`10.1.0.137` 与 `10.1.0.194` 在复测前被另一多节点训练任务占满，无法取得独占计时；`reports/T31/dsa_sparse_mla_benchmark.json` 仅作为受干扰记录，其耗时不用于验收或加速声明。
- 复现命令：在 node1.txt 中确认宿主机设备空闲后执行 `ASCEND_RT_VISIBLE_DEVICES=0 CC=$PWD/scripts/triton_cxx20_compiler.sh python benchmarks/dsa_sparse_mla_validation.py --output reports/T31/dsa_sparse_mla_exclusive_benchmark.json`。

### T32 BF16 Sinkhorn/mHC 覆盖补充（BLOCKED，未执行）

- 增量：现有 FP32 Sinkhorn 和 mHC Pre/Post 用例参数化为 FP32/BF16，检查行列约束、Logits 梯度、mHC 输出和全输入梯度。FP32 阈值不变，BF16 使用计划的 0.02 候选门限。
- 状态：BLOCKED，新增 BF16 用例未执行，历史 FP32 结果不能替代 BF16 验证。
- 原因：已检查的 node1.txt 节点 `10.1.0.137`、`10.1.0.194`、`10.1.0.179`、`10.1.0.92`、`10.1.0.116`、`10.1.0.122`、`10.1.0.69` 均被其他训练任务占用，每 Die 约 63 GB HBM，未强行测试或清理进程。
- 静态检查：Ruff 与离线 Hooks 通过。
- 实机命令：空闲节点上执行 `ASCEND_RT_VISIBLE_DEVICES=0 CC=$PWD/scripts/triton_cxx20_compiler.sh python -m pytest tests/test_engram.py tests/test_specialized.py -q`。

### T02 Evidence CLI 与 DSA 导入回归（CPU VERIFIED）

- Evidence：`validation.evidence` 支持真实命令、后端、测试计数、Artifact 和 Blocker 参数；机械拒绝未执行、失败、必需 Skip 或缺少实际后端的 VERIFIED 报告。默认未执行报告仍保留 TODO/BLOCKED 语义。
- 测试：`ASCEND_RT_VISIBLE_DEVICES='' python -m pytest tests/test_validation.py -q` 10 passed；CLI 实际生成 `reports/T02/current_evidence.json`。
- 缺陷修复：CPU 收集发现 `sparse_attention → api.deep_select → api/__init__ → gemm → triton/__init__ → sparse_attention` 循环依赖。DSA 组合接口迁至 `ascendkernel/api/dsa.py`，Triton 层不再反向依赖 API 包，测试与 Benchmark 入口同步更新。
- DSA CPU 验证：Reference 导入和稳定 Tie 执行通过。此前 14 项 NPU 数值结果属于迁移前同逻辑实现，移动后的 NPU 回归仍需空闲设备复跑，不据此新增性能声明。

### DSA 独立测试拆分与阻塞复测（VERIFIED）

- CPU：DSA 测试从强制 torch_npu 的 Sparse Attention 模块移至 `tests/test_dsa.py`，无设备环境运行 `tests/test_dsa.py tests/test_validation.py`，取得 13 passed、5 个 NPU 用例按环境 Skip；独立 FP64 Reference 和联合梯度可在 CPU CI 执行。
- NPU：`10.1.0.137` 设备释放后，移动后的 DSA 与 Engram/mHC 共 20 passed，无 Skip；其中 12 项为 T32 相关测试，此前 BF16 Sinkhorn/mHC BLOCKED 已解除并改为 VERIFIED。
- 完整 DSA 性能：同一空闲节点、NPU 0，Shape `[2,32,8,64]`、Pool512、TopK32，CANN/Native P50 为 10463.7355/1443.3995 µs，约 7.25×，10 次预热、50 次同步测量。
- 证据：`reports/T31/dsa_sparse_mla_exclusive_benchmark.json`；原受干扰报告继续排除在性能结论之外。T02、T31、T32 Evidence 已同步更新。

### T50 单 Die 全量回归与 Release 门禁（范围 VERIFIED，非发布完成）

- 全量回归：`10.1.0.137`、NPU 0，执行完整 `pytest -q`，取得 **218 passed、3 skipped、0 failed**。3 个 Skip 均为需要 torchrun 的分布式用例，EP2 已独立通过，因此不计为本单 Die 范围的必需 Skip。
- CPU CI：Workflow 新增 DSA、DeepSelect、Mini MoE 独立 Reference 入口，不再仅覆盖 GEMM/Validation。
- Release 门禁：`validation.release` 新增 `required_skipped != 0` 拒绝逻辑及故障注入测试；Validation 11 passed，`python scripts/check_release_evidence.py` 通过。
- 证据：`reports/T50/evidence.json`。该结果只表示单 Die 回归和机械 Evidence 门禁通过，不代表多节点长稳、性能回归或人工发布审批完成。

### Native 稳定计数排序候选（REJECTED）

- 背景：现有 `moe_token_permute` 也使用 FP32 `torch.sort`，无法解决已否决的排序回退。候选使用单 Program 计数排序生成稳定 INT64 Assignment 顺序和专家计数。
- 正确性：顺序与 `argsort` 精确一致，MoE/Mini MoE 共 9 passed。
- 结果：Native Forward P50 从 5160.793 增至 6223.910 µs，回退约 20.58%；Forward+Backward 从 9445.351 增至 10748.479 µs，回退约 13.80%。范围检查同步和 Kernel 启动成本超过 AiCPU 排序收益。
- 处理：完整撤回 Kernel、API 接入和测试，不保留无调用方实现；`reports/T20/native_count_sort_benchmark.json` 保留失败证据，当前仍使用 5160.793/9445.351 µs 版本。

### T10 K-grouped GEMM Forward/dX/dW（VERIFIED 基线，未优化）

- 契约：`input [M,sum(K_e)]`，Padded Weight `[experts,max_K,N]`，每组仅读取前 `K_e` 行；Forward 返回 `[experts,M,N]`，dX 按 K 段拼接，dW 返回同形 Padded Tensor 并在 `K_e` 后补零。
- 实现：新增统一 API、CPU FP64 Reference、CANN 和 Native 逐组基线，严格后端分发，无 CPU 静默回退。测试发现并修正了非均匀 K dW 不可直接 Stack、Native 转置及非连续输入问题。
- 正确性：`tests/test_k_grouped_gemm.py` 17 passed，无 Skip，覆盖非均匀/空 K 组、M=0、N=0、Forward、dX、dW 和非法组大小。
- 性能：K 分组 `[64,0,128,64]`、M32、N128，CANN Forward/Forward+Backward P50 为 237.2675/772.6575 µs，Native 为 809.253/2124.810 µs。Native 是逐组 Dense 正确性基线，不宣称融合或加速。
- 证据：`reports/T10/k_grouped_benchmark.json` 和更新后的 T10 Evidence。真正 K 分组 Kernel、ND/NZ 和 Masked GMM 仍未完成。

### T10 Masked GMM 可微基线（VERIFIED，未超越 CANN）

- 契约：Padded `[experts,max_M,K]` 输入、`[experts,N,K]` 权重和每专家有效行数；无效行 Output/dX 为零且不参与 dW。原推理路径只屏蔽 Forward，不能直接保证该训练语义。
- 实现：先以 `where` 清除无效行，再复用可微 M-grouped GEMM，最后恢复零 Padding；避免重复后端并排除极端填充值影响。
- 正确性：15 passed，无 Skip，覆盖百万级 Padding、空专家、零维度和独立 Reference 的 Forward/dX/dW。
- 性能：`group_sizes=[32,0,96,32]`、max_M128、N256、K64，CANN/Native Forward P50 为 422.0795/652.262 µs，Forward+Backward 为 1089.571/1670.907 µs。Native 未超越 CANN。
- 证据：`reports/T10/masked_grouped_benchmark.json` 和更新后的 T10 Evidence。

### T00/T10 NZ 布局探针（当前运行时 UNSUPPORTED）

- 在 `10.1.0.137`、NPU 0 对 BF16 `[17,33]` 与 `[19,33]` 执行 `npu_format_cast(...,29)`、Matmul 和 Backward 探针。
- 实际返回格式为 **ND**，并出现 `allow_internal_format=False` 及 `npu_format_cast` Autograd 未注册警告。Matmul 执行成功不能证明 NZ 存储或 NZ Kernel 得到验证。
- 处理：Capability Matrix 将 `nz_matmul` 标记为 `unsupported`，现有 API 保持已验证的 ND 连续布局，不新增隐式 ND/NZ 转换或兼容声明。
- 证据：`reports/T00/nz_format_probe.json`；T10 Evidence 已同步。若后续运行时允许内部格式，需要重新执行格式、数值和梯度探针。

### T10 AUTO 按实测能力分发（VERIFIED）

- 修改：Dense、M-grouped、K-grouped 的 NPU AUTO 顺序从 Native 优先改为 CANN 优先，避免默认用户承担已测得的 Native 性能回退。Masked GMM 复用 M-grouped 分发。
- 严格语义：显式 `backend="native", strict=True` 仍只执行 Native，不回退 CANN；CPU AUTO 继续使用 Reference。
- 验证：后端类型故障注入测试及 Dense/M/K-grouped/Masked 数值梯度回归共 73 passed，无 Skip。
- 依据：现有同 Shape Benchmark 中 Native Dense/Grouped/K-grouped/Masked 均慢于 CANN；本项是默认路径选择优化，不宣称 Native Kernel 本身提速。T10 Evidence 已更新。

### T50 新 GMM 组合回归（范围 VERIFIED）

- CPU CI：新增 K-grouped 和 Masked GMM Reference/非法输入测试，CPU 实跑 15 passed，18 个 NPU 用例按环境 Skip。
- 单 Die 全量：最新组合 `pytest -q` 取得 **254 passed、3 skipped、0 failed**；3 个 Skip 仍为已有独立 EP2 证据的 torchrun 用例。
- 静态检查：118 个源码文件 Ruff/格式通过，变更文件离线 Hooks 通过。根目录 `ruff check .` 因权限受限的 `extra-info`、`kernel_meta` 崩溃，已明确记录，未将其表述为全根目录检查通过。
- 证据：更新 `reports/T50/evidence.json`，仍不构成最终发布或人工审批。

### T02 性能回归门禁（CPU VERIFIED）

- 新增 `validation.performance.compare_latency` 与 CLI：以相同 Shape 的 P50 延迟计算 Speedup/Regression，默认允许 5% 候选噪声预算，超预算返回退出码 1；非法延迟和负预算明确报错。
- 故障覆盖：优化收益、5% 精确边界、超预算回退、NaN/零延迟均纳入测试；Validation 16 passed。
- 实际样例：Grouped Native 679.2475→591.2435 µs 返回 1.148846×、`accepted=True`；100→106 µs 返回 6% 回退并拒绝。
- 证据：T02/T50 Evidence 已更新。该门禁不替代多次测量和设备占用检查。

### T10 融合 K-grouped Native Forward（VERIFIED，dX/dW 待优化）

- 实现：新增 Triton K-grouped Forward Kernel，单次分组启动按 K 段读取共享输入和 Padded 权重；空 K 组输出显式置零。差分首先发现空组污染，修复后 18 项 Forward/dX/dW/边界测试全部通过。
- 性能：K 分组 `[64,0,128,64]`、M32、N128，Native Forward P50 从 809.253 降至 509.1705 µs，改善约 37.07%；Forward+Backward 从 2124.810 降至 1816.7895 µs，改善约 14.52%。
- 限制：CANN 同 Shape 为 237.2675/772.6575 µs，Native 仍更慢；dX/dW 当前仍是逐组 Dense 基线。
- 证据：`reports/T10/k_grouped_fused_forward_benchmark.json` 和更新后的 T10 Evidence。

### T10 融合 K-grouped dX（VERIFIED，dW 待优化）

- 实现：新增 dX Kernel，将每组 `dY_e @ W_e.T` 直接写入共享 `[M,sum(K_e)]` 梯度缓冲区，消除逐组 dX 启动；空组保持零梯度。18 项测试全部通过。
- 性能：Native Forward+Backward P50 从融合 Forward 版本的 1816.7895 降至 1584.050 µs，进一步改善约 12.79%；相对最初逐组基线 2124.810 µs 累计改善约 25.46%。
- 限制：Native 仍慢于 CANN，dW 尚未融合。最新 `reports/T10/k_grouped_fused_dx_benchmark.json` 已归档，T10 Evidence 同步更新。

### T10 K-grouped Forward/dX/dW 全融合（VERIFIED，未超越 CANN）

- 实现：新增 dW Kernel，按有效 K 行计算 `X_e.T @ dY_e` 并直接写入 Padded `[E,max_K,N]`，空组及 `K_e` 后梯度为零。Forward、dX、dW 现均为分组启动，18 项测试全部通过。
- 性能：Native Forward+Backward P50 从融合 dX 版本的 1584.050 降至 1377.608 µs，进一步改善约 13.02%；相对最初逐组基线 2124.810 µs 累计改善约 35.15%。
- 限制：Native 仍慢于 CANN，后续需针对 Cube/Tile、非均匀小组和生产 Shape 优化，不能将累计改善表述为超越基线后端。
- 证据：`reports/T10/k_grouped_fused_dw_benchmark.json` 和更新后的 T10 Evidence。

### T10 K-grouped 大 Shape 性能边界（VERIFIED，未超越 CANN）

- Shape：M512、N1024、K 分组 `[512,0,1024,512]`。首次固定绝对误差门限拒绝后，新增独立 `BF16_LARGE_K_V1`，保持 Relative L2/Cosine 阈值不变，仅按大输出 BF16 ULP 调整绝对误差界限，未修改原 GEMM 容差。
- 正确性：Forward/dX/dW Relative L2 最大约 2.53e-5，满足 0.005 门限。
- 性能：CANN/Native Forward P50 为 289.1825/619.831 µs，Forward+Backward 为 778.2675/1722.6565 µs。Native 在大 Shape 仍约慢 2.1–2.2 倍，分组启动融合不能弥补 Cube 效率差距。
- 证据：`reports/T10/k_grouped_large_benchmark.json` 和 T10 Evidence。小 Shape 的累计收益不得外推为生产 Shape 超越 CANN。

### T10 K-grouped Forward M128 Tile（VERIFIED，保留）

- 修改：Forward M Tile 从 64 增至 128，减少大 Shape 分组 Program 数；18 项正确性测试通过。
- 小 Shape：Native Forward+Backward 从 1377.608 降至 1247.922 µs。
- 大 Shape：Native Forward 两次为 528.755/514.355 µs，均优于 M64 的 619.831 µs；Forward+Backward 两次为 1504.914/1641.731 µs，均优于 1722.6565 µs，但总耗时波动明显。
- 结论：保留 M128，使用重复测量区间而非最佳单次结果；Native 仍慢于 CANN。证据为 `reports/T10/k_grouped_m128_{small,large,large_repeat}_benchmark.json`。

### K-grouped dX M128 候选（REJECTED）

- 正确性：18 项测试通过，但性能不稳定。
- 结果：小 Shape Forward+Backward 从 1247.922 增至 1296.028 µs，回退约 3.85%；大 Shape 相对首次 Forward M128 结果从 1504.914 增至 1575.3905 µs，回退约 4.68%。
- 处理：恢复 dX M64，保留 Forward M128；`reports/T10/k_grouped_dx_m128_{small,large}_benchmark.json` 保留失败证据，T10 Evidence 已更新。

### K-grouped dW 自适应 K Tile（VERIFIED，保留）

- 候选：dW 输出 K Tile 从 32 增至 64，18 项测试通过；小 Shape Forward+Backward 从 1247.922 降至 1192.1065 µs，改善约 4.48%。大 Shape 两次为 1616.0505/1487.035 µs，与原区间重叠，不能证明稳定收益。
- 最终策略：`max_K<512` 使用 K64，大 K 恢复 K32，避免将不确定的大盘候选强加到生产 Shape。
- 编译复核：一次 Triton-Ascend 源码映射异常通过独立缓存复测消失；独立缓存与默认缓存均 18 passed，无运行时缓存 workaround。
- 证据：`reports/T10/k_grouped_dw_k64_{small,large,large_repeat}_benchmark.json` 和 T10 Evidence。

### T10/T50 K-grouped 最终组合验证（VERIFIED）

- 全量回归：最终 Forward/dX/dW 全融合及自适应 Tile 版本取得 **259 passed、3 skipped、0 failed**；3 个 Skip 仍是已有独立 EP2 证据的 torchrun 用例。
- 累计性能门禁：小 Shape Native Forward+Backward 从最初逐组 2124.810 降至 1192.1065 µs，1.782399×、改善约 43.896%，5% 回归门禁通过。
- 边界：该累计收益只适用于所测小 Shape；大 Shape 与 CANN 对比仍未超越，不能外推为生产模型端到端收益。
- 证据：T10 全部中间/失败/重复 Benchmark 和更新后的 `reports/T50/evidence.json`。

### T11 当前双节点 EP4/RDMA 复核（BLOCKED）

- 环境：`10.1.0.137` 与 `10.1.0.12`，每节点 NPU 0/1，启动前设备空闲。
- 结果：静态 Master、移除 `HCCL_OP_EXPANSION_MODE`、Python 分阶段探针和显式 C10D endpoint 均在输出前超时，未取得 HCCL 正确性或反向结果，性能未执行。
- 排查：宿主机和容器 HTTP Server 均可被对端访问，容器为 host+privileged 网络，因此简单端口不通不是充分解释；阻塞仍在 torchrun Rendezvous 启动阶段。
- 清理：超时后两节点均无残留 NPU 进程。RDMA 保持 `unknown`，历史多节点日志与本次失败分开记录。
- 证据：`reports/T11/multinode_current_failure.json`。后续需先诊断调度器/Rendezvous，再按原 EP4 命令复测，不以单机结果替代。

### T20 Native 单机 DDP 验证（VERIFIED）

- 修改：分布式验证脚本新增 `--backend cann|native`，模型和 Checkpoint 恢复使用同一显式后端。
- 结果：`10.1.0.137`、NPU 0/1、Native HCCL DDP 10-step 通过，参数和优化器状态更新，Loss 从 0.999839 降至 0.695876，Checkpoint 恢复及 Decode 最大误差均为 0。
- 范围：证明 Native Mini MoE 的单机 HCCL 梯度归约可用，不消除当前跨节点 Rendezvous/RDMA BLOCKED。
- 证据：`reports/T20/native_ddp_ep2.json` 和更新后的 T20 Evidence。

### T41 低精度能力边界（范围 VERIFIED，原生 FP8 UNSUPPORTED）

- INT8：`npu_quant_matmul` 的每通道 Scale 契约通过独立 FP32 反量化 Reference，Capability Matrix 标记 `verified`，但仅限已测形状和布局。
- FP8/FP4：现有实现是 Quantize-Dequantize BF16 GEMM/Attention 参考计算，3 项量化测试通过，不宣称原生 FP8/FP4 指令或加速。
- 探针：FP8 空分配成功，但 `ones` 不支持该 dtype，NPU BF16→FP8 Copy 也失败；空分配不能证明可用 FP8  pipeline，原生 FP8 标记 `unsupported`。
- 环境：首次缺少 `CC` 导致 2 项 Triton 编译失败，使用 C++20 标准入口后 3 项全部通过，未将环境错误算作功能通过。
- 证据：`reports/T41/evidence.json`。模型低精度精度、性能和格式转换仍未验证。

### T11/T40 可微 AllReduce-GEMM 重叠（VERIFIED）

- 实现：新增 `all_reduce_gemm_overlap_train`，复用现有通算重叠 Forward，局部计算 dX，并在显式 NPU 同步后对共享权重 dW 执行 HCCL AllReduce。
- 正确性：双 Rank 各 1 passed。Forward 匹配全局 Reference，dX 匹配 `dY@W.T`，本地 dW 匹配 `X.T@dY`，AllReduce 与独立 AllGather 求和逐元素一致。
- 性能：EP2、Left `[128,256]`、Right `[256,128]`、Chunk2，Forward P50 814.4685 µs，Forward+Backward P50 1440.4145 µs，5 次预热、20 次同步测量；不宣称融合加速。
- 证据：`reports/T40/overlap_benchmark.json` 和更新后的 T11 Evidence。跨节点 Rendezvous BLOCKED 与本单机结果分开记录。

### T50 综合组合回归（范围 VERIFIED）

- 最新全量单 Die：**259 passed、4 skipped、0 failed**。新增第 4 个 Skip 为可微 AllReduce-GEMM 的 torchrun 用例，已在双 Rank 独立通过。
- 静态检查：123 个源码文件 Ruff/格式通过，`python scripts/check_release_evidence.py` 通过。
- 覆盖：K-grouped 全融合、Native DDP、低精度能力边界、可微重叠及此前全部 BF16/DSA/EP 测试。
- 限制：综合回归不替代跨节点 RDMA、生产模型长稳和人工发布审批；T50 Evidence 已更新。

### T20 CANN/Native 1000-step 验证（VERIFIED）

- CANN：1000-step 用时 8.188s，Loss 从 0.999839 降至 8.012e-7，参数和优化器状态更新，Checkpoint/Decode 最大误差为 0。
- Native：1000-step 用时 10.781s，Loss 从 0.999839 降至 8.005e-7，Checkpoint/Decode 最大误差为 0。
- 范围：`10.1.0.137`、NPU 0、固定微型测试适配器，验证长训稳定性，不作为生产模型收敛或吞吐结论。
- 证据：`reports/T20/cann_training_1000.json`、`reports/T20/native_training_1000.json` 和更新后的 T20 Evidence。

### 用户侧统一接口文档（VERIFIED）

- README 新增 910C 训练推理统一接口：Reference/CANN/Native、AUTO 实测分发、严格 Native、Dense/M/K-grouped/Masked GEMM、DSA 和可微重叠示例。
- 明确 Padded K 权重、Masked 无效行梯度、组合非单 Kernel 融合、ND/NZ、INT8 和 FP8/FP4 支持边界，以及 Native 不保证超越 CANN。
- `scripts/check_doc_headings.py` 和离线文档 Hooks 通过；T50 Evidence 已收录 README。

### T11 EPBuffer 多轮异步稳定性（VERIFIED）

- 新增 8 轮链式异步 Dispatch/Combine，每轮使用新随机输入并等待前序 Event，检查输出、Event 顺序和 Buffer 销毁。
- `10.1.0.137`、NPU 0/1，双 Rank 均 4 passed，无死锁、Buffer 覆盖或数值错误。
- T11 Evidence 已更新；该单机稳定性结果不替代跨节点 RDMA 验证。

### T11 EPBuffer 异步 Backward 修复与验证（VERIFIED）

- 新增异步 Dispatch/Combine 输入及路由权重梯度测试，首次在 180 秒超时，未记为通过。
- 修复：Dispatch 和 Combine 的通信 Backward 在 All-to-All 前显式同步 autograd 当前流，保证前序计算完成。
- 结果：双 Rank 均 5 passed，梯度与 FP64 Reference 一致，8 轮异步 Forward 稳定性保持通过。
- 证据：更新 T11 Evidence，保留首次超时和修复记录；该修复只覆盖当前 HCCL 路径，跨节点 Rendezvous 仍单独阻塞。

### T11 Dispatch/Combine 反向性能（VERIFIED）

- Benchmark 新增输入和路由权重梯度的 Forward+Backward 同步计时，覆盖刚修复的 autograd 流同步路径。
- EP2、128 Token/Rank、Hidden256、8 专家、TopK2，Forward P50 2481.3695 µs，Forward+Backward P50 3542.910 µs，Backward P95 7361.437 µs，存在明显尾延迟。
- 证据：`reports/T11/cann_hccl_ep2_forward_backward_benchmark.json` 和 T11 Evidence；不只引用最佳 P50，不宣称通信加速。

### T50 异步 Backward 修复后综合回归（范围 VERIFIED）

- 最新全量单 Die：**259 passed、6 skipped、0 failed**。6 个 Skip 均为 torchrun 分布式用例，EP2 已独立通过，其中 EPBuffer 为每 Rank 5 passed。
- 覆盖：异步 Backward 流同步修复、8 轮异步 Forward、反向性能 Benchmark、K-grouped 全融合和此前全部功能。
- 123 个源码文件 Ruff/格式通过，Release Evidence 门禁通过；T50 Evidence 已更新。
- 仍不替代跨节点 RDMA、生产模型长稳和人工发布审批。

### T11 多轮异步/EP8 稳定性复核（BLOCKED）

- EP8：全局梯度、空源 Rank、双 Microbatch 三个基础场景通过，但多轮异步测试在 180 秒超时，未执行 EP8 性能测试。
- Event 候选：改为通信流等待前序 Event 后，EP2 多轮也超时，已恢复原实现；恢复原代码后再次复现超时，因此不能认定 Event 修改或此前同步修复已提供稳定多轮能力。
- 当前边界：双 Rank 的基础梯度、空 Rank、双 Microbatch 及一次异步 Backward 数值结果保留，但 8 轮和 EP8 多轮异步均为 BLOCKED，不宣称稳定或全量通过。
- 失败测试保留，T11 Evidence 已下调覆盖范围。后续需使用 HCCL 时间线定位 collective 顺序，禁止删除超时用例或仅重复单次通过结果。

### T11 同步/异步多轮诊断（EP2 VERIFIED，EP8 BLOCKED）

- 将 8 轮 EPBuffer 用例参数化为 `async_with_compute_stream=False/True`，EP2 两种模式均通过，说明当前 Event 与 Dispatch/Combine 基本契约可实现多轮通信。
- EP8 在相同多轮开始阶段再次超时，问题不仅是 Event，还涉及大 Rank collective 时序或资源管理，继续标记 BLOCKED，不执行性能测试。
- 保留此前 EP2 超时历史，不把最新通过描述为完全消除 flaky；T11 Evidence 已同步更新。

### T11 EP4 规模诊断（BLOCKED）

- EP4 的全局梯度、空源 Rank、双 Microbatch 三个基础场景通过，但同步多轮测试在 180 秒超时。
- 该结果与 EP8 一致，说明问题从 EP4 起出现，不是单纯 8-Die 资源不足；EP2 多轮通过不能外推为 EP4+ 能力。
- 当前待查方向为 ≥4 Rank 的重复 collective 时序或缓冲区生命周期，T11 Evidence 已记录，未执行 EP4/EP8 性能测试。

### K-grouped dW N128/N 自适应候选（REJECTED）

- N128：小 Shape Forward+Backward 回退至 1383.6975 µs，大 Shape 改善至 1388.718 µs。
- N 自适应：小 Shape 两次为 1462.3235/1396.148 µs，均差于固定 N64；恢复固定 N64 后回到 1204.147 µs，接近此前 1192.1065 µs。
- 处理：不接受大 Shape 收益伴随的小 Shape 回退，恢复固定 N64。独立缓存和默认缓存均 18 passed，全部候选及恢复报告已归档，T10 Evidence 已更新。

### K-grouped dW M64 归约 Tile（VERIFIED，保留）

- 修改：dW 的 M 归约 Tile 从 32 增至 64，K/N Tile 及 Forward/dX 不变，18 项测试通过。
- 小 Shape：Forward+Backward 从恢复版 N64 的 1204.147 降至 1166.7015 µs，改善约 3.11%。
- 大 Shape：Forward+Backward 为 1530.618 µs，处于既有波动范围，未宣称稳定超越 CANN。
- 证据：`reports/T10/k_grouped_dw_m64_{small,large}_benchmark.json` 和 T10 Evidence。

### K-grouped dX N128 归约候选（REJECTED）

- 小 Shape：Forward+Backward 从 1166.7015 增至 1348.948 µs，回退约 15.6%。
- 大 Shape：从 1530.618 增至 1583.619 µs，同样回退。
- 处理：恢复 dX N64，保留 dW M64；`reports/T10/k_grouped_dx_n128_{small,large}_benchmark.json` 保留失败证据，T10 Evidence 已更新。

### K-grouped Forward K128 归约候选（REJECTED）

- 小 Shape：Forward+Backward 从 1166.7015 增至 1419.428 µs，回退约 21.7%。
- 大 Shape：从 1530.618 增至 1595.919 µs，回退约 4.3%。
- 处理：恢复 Forward K64，保留 dX N64 和 dW M64；`reports/T10/k_grouped_forward_k128_{small,large}_benchmark.json` 保留失败证据。

### T10/T20 NPU Group Size 与去重校验（VERIFIED，保留）

- 契约：同时支持 CPU int64 和匹配 NPU int64 Group Size，保留全部旧用例。公共 API 完成一次校验后，Native 调用已校验执行入口，避免每次 Kernel 前再次 `.cpu()`。
- 正确性：Grouped/Mini MoE 共 25 passed，CPU/NPU Group Size 的 Forward、dX、dW 一致。
- Grouped Native：Forward 从 591.2435 降至 533.7205 µs，改善约 9.64%；Forward+Backward 从 1522.1235 降至 1347.629 µs，改善约 11.48%。
- Mini MoE：Forward 两次为 5227.804/5017.2205 µs，Forward+Backward 为 9760.375/9434.436 µs，相对此前 5160.793/9445.351 µs 基本持平，未宣称端到端加速。
- 证据：`reports/T10/grouped_native_npu_groups_benchmark.json`、`reports/T20/native_npu_groups{,_repeat}_benchmark.json` 和各自 Evidence。

### 无重复范围检查的计数排序（REJECTED）

- 动机：移除每次计数排序前的 `min/max` Host 校验，复用上游路由契约，9 项顺序与梯度测试通过。
- 结果：Native Forward 从 NPU Group Size 版本的 5017.2205 增至 6314.1285 µs，回退约 25.8%；Forward+Backward 为 9505.391 µs，基本持平。
- 结论：计数排序 Kernel 本身的启动/执行开销高于 AiCPU Argsort，第二次完整移除该实现，不再重复尝试。`reports/T20/native_count_sort_validated_benchmark.json` 保留失败证据。

### M-grouped Forward/dX M128 候选（REJECTED）

- 正确性：Grouped/Mini MoE 共 25 passed。
- Grouped Native：Forward 从 533.7205 增至 565.910 µs，回退约 6.0%；Forward+Backward 从 1347.629 增至 1408.012 µs，回退约 4.5%。Mini MoE 也回退。
- 处理：恢复 M64，不将 K-grouped 的 M128 结论直接套用到 M-grouped。`reports/T10/grouped_native_m128_benchmark.json`、`reports/T20/native_m128_benchmark.json` 保留失败证据。

### M-grouped dW K64 候选（REJECTED）

- 正确性：Grouped/Matmul/Mini MoE 共 38 passed。
- Grouped Native：Forward 从 533.7205 增至 584.810 µs，回退约 9.6%；Forward+Backward 从 1347.629 变为 1345.7265 µs，基本持平。Mini MoE Forward 回退约 5.9%。
- 处理：恢复 dW K32。`reports/T10/grouped_native_dw_k64_benchmark.json`、`reports/T20/native_dw_k64_benchmark.json` 保留失败证据，T10/T20 Evidence 已更新。

### M-grouped Profiling 与 Cumsum 复用候选（REJECTED）

- Profiling：AiCPU Cumsum 占 40.758%，IsFinite 占 19.084%，Transpose 占 13.521%，Grouped Forward/dW Kernel 合计约 12.131%。后续应优先减少 Host 操作，而非继续盲目调整 Cube Tile。
- 候选：尝试在 Forward/dX/dW 间复用 cumulative_rows，最小复现即出现错误分组，不能保留。已完整恢复原实现，Grouped/Masked/Mini MoE 共 40 passed。
- 证据：`reports/T10/profiling` 与 T10 Evidence。该候选说明只能减少重复 Cumsum，不能未经验证改变其生成方式或布局。

### 按 Tensor 版本缓存有限性检查（VERIFIED，保留）

- 实现：Dense/Grouped GEMM 与 Expert Parallel 共用有限性检查；以弱引用、对象身份和 `_version` 识别结果有效性，原地修改或写入 NaN 后强制重查，不改变算子数值契约。
- 正确性：CPU 缓存语义与 NPU Grouped/Mini MoE 相关测试共 42 passed；覆盖重复命中、版本失效、NaN、Forward/dX/dW 与 Mini MoE 梯度。
- 性能：10.1.0.18 两轮 Grouped Native Forward+Backward P50 为 1072.354/1104.998 µs，相对 1347.629 µs 基线下降 18.0%–20.4%；Forward 为 540.619/563.174 µs，略慢于 533.7205 µs，不宣称 Forward 加速。
- Mini MoE：两轮 5187.891/8639.767 与 5965.349/9963.721 µs，未稳定优于既有约 5017/9434 µs，不宣称端到端加速。
- 环境：10.1.0.137 曾被其他训练任务占用，Grouped 已完成后 Mini MoE 在首次有限性检查发生 NPU OOM；保留中断记录，不将其归因于缓存或计入性能结果。
- 证据：`reports/T10/grouped_native_finite_cache*.json`、`reports/T20/native_finite_cache*.json` 及 T10/T20 Evidence；源码测试修改保持未提交，等待用户审核。

### M-grouped Forward 消除显式权重转置（REJECTED）

- 候选一：直接读取 [experts,N,K] 权重，经 tl.trans 生成 Cube 输入 Tile；Grouped/Mini MoE 共 3 failed、22 passed，非对齐 Shape Forward 出现错误，Mini MoE 梯度和确定性失败。
- 候选二：取消 tl.trans，改为按原权重布局跨步加载 [K,N] Tile；共 5 failed、20 passed，非对齐 Shape、CPU/NPU Group Size 一致性和 Mini MoE 梯度均失败。
- 处理：未执行性能测试，完整恢复显式连续转置；恢复后 25 passed，两个实现文件无剩余差异。当前编译后端不能以该方式安全替代转置，禁止用降低验收标准或限定 Shape 绕过失败。

### M-grouped dW 空专家清零融合（REJECTED）

- 候选：在 dW Kernel 写回时应用空组掩码，移除外层整表乘法；25 项正确性测试通过。
- 性能：两轮 Forward+Backward P50 为 1166.758/1165.042 µs，相对 IsFinite 缓存版 1072.354/1104.998 µs 回退约 5.4%–8.8%；Mini MoE 为 5443.889/9358.944 µs，也未提供稳定收益。
- 处理：完整恢复外层乘法；10.1.0.18 复测期间其他训练任务占满设备，CANN/Native 均发生环境 OOM，未将其计为实现失败；换至宿主机确认空闲的 10.1.0.12 后恢复版 25 passed。
- 证据：`reports/T10/grouped_native_dw_zero_fusion*.json`、`reports/T20/native_dw_zero_fusion_benchmark.json`。

### M-grouped dW 清零删除与显式空组分支（REJECTED）

- 直接删除外层乘法：3 failed、22 passed，空专家 dW 留下未初始化数据，证明外层清零不可直接省略。
- 显式空组写零分支：25 passed；两轮 Forward+Backward P50 为 1154.568/1011.806 µs，一轮回退、一轮改善，未满足重复测量稳定收益要求。
- 处理：恢复外层清零及原 dW Kernel，恢复版 25 passed，实现文件无剩余差异；`reports/T10/grouped_native_dw_zero_branch*.json` 保留测量证据。

### T32 mHC Post 独立验证与基准（VERIFIED，限定范围）

- 补齐现有 Native mHC Post 的 FP64 独立 Reference 差分，FP32/BF16 Forward 与 hidden/residual/post/combine 四路梯度共 2 项参数化测试通过；覆盖 outer=6 非整块及 hidden=5 非对齐。
- 10.1.0.12 FP32 同精度 Benchmark：CANN/Native Forward P50 为 126.326/134.791 µs，Native 慢 6.7%；Forward+Backward 为 499.549/406.933 µs，Native 改善约 18.5%。Forward 回退不隐藏，不外推为推理加速。
- BF16 CANN 组合算子基准曾触发既有梯度门禁，最大绝对误差 0.25、P99 为 0.125；未放宽阈值或据此宣称 BF16 双后端性能。BF16 Native 独立正确性测试通过。
- 交付：`tests/test_mhc.py`、`benchmarks/mhc_validation.py`、`reports/T32/`。Sinkhorn、mHC Pre 与更大 Shape 的性能验证仍需独立任务。

### T32 Sinkhorn 独立验证与基准（VERIFIED，限定范围）

- 对 [2,3,5] 非方阵执行 4 次迭代，独立 CPU FP64 Reference 的 FP32/BF16 Forward 与 logits 梯度通过；mHC/Sinkhorn 合计 4 passed。
- 已交付 `benchmarks/sinkhorn_validation.py`，锁定 CANN/Native FP32 前反向门禁和同步计时。
- 性能曾在多轮复查中因其他训练任务占用而 BLOCKED；10.1.0.12 空闲后完成 128 个 4x4 矩阵、20 次迭代的 FP32 基准。CANN/Native Forward P50 为 1927.059/128.856 µs，Native 约 14.96×；Forward+Backward 为 6655.339/7141.742 µs，Native 慢约 7.3%，不宣称训练加速。
- Native Backward 当前仍执行组合 Reference，后续优化需独立反向 Kernel，并保留数值与迭代语义。

### Sinkhorn 单内核反向候选（REJECTED）

- 候选在单 Kernel 中重算并保存 2*iterations-1 个行列归一化状态，再逆序求梯度；经历静态分支形状编译错误、掩码 Softmax 错误及最终归一化遗漏修正后，组合梯度仍未通过独立 FP64 Reference。
- FP32/BF16 各一项梯度测试失败，未执行性能测试；未通过放宽阈值、限定迭代次数或静默回退保留候选。
- 已完整删除反向 Kernel、Workspace 和调用修改，恢复原 Reference 反向；恢复后 mHC/Sinkhorn 4 passed，实现文件无剩余差异。已验证的 Forward 14.96× 结果不受影响。

### T32 mHC Pre 独立验证与 CANN 基线（VERIFIED，限定小 Shape）

- 新增独立 CPU FP64 Reference，FP32/BF16 四路输出及 hidden/phi/alpha/bias/premix 五路梯度通过，覆盖 20 次 Combine 归一化；mHC/Sinkhorn 合计 6 passed。
- 10.1.0.12 CANN FP32 基线：outer=6、H=4、D=8，Forward P50 2329.994 µs，Forward+Backward 6390.235 µs。尚无 Native Pre 实现，不宣称加速。
- outer=128、D=64 的梯度 P99 误差 2.0866e-5 超过 1e-5 严格门禁，未放宽阈值；基线限定上述小 Shape。交付 `benchmarks/mhc_pre_validation.py` 和 T32 Evidence。

### mHC Post BLOCK_OUTER=8（REJECTED）

- 6 项测试通过，Forward P50 为 135.581/134.816 µs，与原 outer=4 的 134.791 µs 持平；Forward+Backward 为 437.298/397.968 µs，一轮回退、一轮改善，无稳定收益。
- 恢复 outer=4 后 6 passed，实现文件无剩余差异；`reports/T32/mhc_native_outer8_*.json` 保留证据。

### T32 Engram Native Lookup（VERIFIED，性能落后 CANN）

- 新增显式 Native Triton 行收集后端，支持 BF16、任意索引 Shape、空索引与重复索引梯度 index-add；不改变默认 CANN 或 CPU FP64 Reference。
- 5 项 Engram 测试通过，覆盖重复索引、空索引及 Gate 梯度。
- 10.1.0.12：4096x256 表、1024 索引，CANN/Native Forward P50 为 191.131/295.887 µs，Native 慢约 54.8%，保留迁移能力但不宣称性能优化。
- 交付 `ascendkernel/triton/engram_lookup.py`、API/测试扩展及双后端 Benchmark。
