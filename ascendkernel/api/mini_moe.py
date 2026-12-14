"""Small BF16 MoE Transformer block for training/inference contract validation."""

import math
from dataclasses import dataclass
from typing import Literal

import torch

from ascendkernel.api.expert_parallel import combine, dispatch
from ascendkernel.api.gemm import gemm
from ascendkernel.api.grouped_gemm import grouped_gemm
from ascendkernel.api.routing import moe_topk_route
from ascendkernel.triton.activation import swiglu
from ascendkernel.triton.normalization import rms_norm


@dataclass(frozen=True, kw_only=True)
class MiniMoeConfig:
    hidden_size: int = 8
    intermediate_size: int = 6
    expert_count: int = 4
    head_count: int = 2
    topk: int = 2
    epsilon: float = 1e-5


class MiniMoeTransformer(torch.nn.Module):
    """Run BF16 training and inference with explicitly selected compute kernels.

    The native backend uses Triton GEMM, RMSNorm, and SwiGLU with CANN attention
    and routing primitives. It does not provide distributed EP or a KV cache.
    """

    def __init__(
        self,
        config: MiniMoeConfig,
        backend: Literal["reference", "cann", "native"] | None = None,
    ) -> None:
        super().__init__()
        if config.hidden_size % config.head_count != 0:
            raise ValueError("hidden_size must be divisible by head_count")
        self.config = config
        self.backend = backend
        hidden_size = config.hidden_size
        intermediate_size = config.intermediate_size
        self.router_weight = torch.nn.Parameter(
            torch.empty(config.expert_count, hidden_size)
        )
        self.attention_qkv_weight = torch.nn.Parameter(
            torch.empty(3 * hidden_size, hidden_size)
        )
        self.attention_output_weight = torch.nn.Parameter(
            torch.empty(hidden_size, hidden_size)
        )
        self.expert_up_weight = torch.nn.Parameter(
            torch.empty(config.expert_count, 2 * intermediate_size, hidden_size)
        )
        self.expert_down_weight = torch.nn.Parameter(
            torch.empty(config.expert_count, hidden_size, intermediate_size)
        )
        self.attention_norm_weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.moe_norm_weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.output_norm_weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            for parameter in self.parameters():
                if parameter.ndim >= 2:
                    parameter.normal_(0, 0.02)

    def selected_backend(self) -> Literal["reference", "cann", "native"]:
        if self.backend is not None:
            return self.backend
        return "cann" if self.router_weight.device.type == "npu" else "reference"

    def normalize(
        self, hidden_states: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        if self.selected_backend() == "native":
            return rms_norm(
                hidden_states, weight.to(hidden_states.dtype), self.config.epsilon
            )
        variance = hidden_states.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = hidden_states.float() * torch.rsqrt(variance + self.config.epsilon)
        return (normalized * weight.float()).to(hidden_states.dtype)

    def attention(self, hidden_states: torch.Tensor) -> torch.Tensor:
        backend = self.selected_backend()
        batch_size, sequence_length, hidden_size = hidden_states.shape
        head_dimension = hidden_size // self.config.head_count
        qkv = gemm(
            hidden_states.reshape(-1, hidden_size),
            self.attention_qkv_weight.to(hidden_states.dtype),
            backend=backend,
            strict=True,
        ).reshape(
            batch_size,
            sequence_length,
            3,
            self.config.head_count,
            head_dimension,
        )
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        scores = query.float() @ key.float().transpose(-1, -2)
        scores = scores / math.sqrt(head_dimension)
        causal_mask = torch.ones(
            (sequence_length, sequence_length), dtype=torch.bool, device=scores.device
        ).triu(1)
        scores = scores.masked_fill(causal_mask, -torch.inf)
        probabilities = torch.softmax(scores, dim=-1).to(value.dtype)
        context = (
            (probabilities @ value)
            .transpose(1, 2)
            .reshape(batch_size, sequence_length, hidden_size)
        )
        return gemm(
            context.reshape(-1, hidden_size),
            self.attention_output_weight.to(hidden_states.dtype),
            backend=backend,
            strict=True,
        ).reshape(batch_size, sequence_length, hidden_size)

    def moe(self, hidden_states: torch.Tensor) -> torch.Tensor:
        backend = self.selected_backend()
        batch_size, sequence_length, hidden_size = hidden_states.shape
        flat_states = hidden_states.reshape(-1, hidden_size)
        scores = gemm(
            flat_states,
            self.router_weight.to(flat_states.dtype),
            backend=backend,
            strict=True,
        )
        routing_backend = "cann" if backend == "native" else backend
        routing_weights, expert_indices = moe_topk_route(
            scores, self.config.topk, backend=routing_backend
        )
        expanded, assignments = dispatch(
            flat_states,
            expert_indices,
            routing_weights,
            self.config.expert_count,
            backend=routing_backend,
        )
        if backend == "reference":
            expert_output = torch.empty_like(expanded)
            for expert_id in range(self.config.expert_count):
                rows = (assignments.expert_ids == expert_id).nonzero().flatten()
                if rows.numel() == 0:
                    continue
                expert_input = expanded.index_select(0, rows)
                up_output = gemm(
                    expert_input,
                    self.expert_up_weight[expert_id].to(expert_input.dtype),
                    backend=backend,
                    strict=True,
                )
                values, gates = up_output.chunk(2, dim=-1)
                activated = values * torch.nn.functional.silu(gates)
                expert_output[rows] = gemm(
                    activated,
                    self.expert_down_weight[expert_id].to(activated.dtype),
                    backend=backend,
                    strict=True,
                )
        else:
            expert_order = torch.argsort(assignments.expert_ids, stable=True)
            group_sizes = torch.bincount(
                assignments.expert_ids, minlength=self.config.expert_count
            ).cpu()
            packed_input = expanded.index_select(0, expert_order)
            up_output = grouped_gemm(
                packed_input,
                self.expert_up_weight.to(packed_input.dtype),
                group_sizes,
                backend=backend,
                strict=True,
            )
            if backend == "native":
                activated = swiglu(up_output)
            else:
                values, gates = up_output.chunk(2, dim=-1)
                activated = values * torch.nn.functional.silu(gates)
            packed_output = grouped_gemm(
                activated,
                self.expert_down_weight.to(activated.dtype),
                group_sizes,
                backend=backend,
                strict=True,
            )
            expert_output = torch.empty_like(expanded)
            expert_output[expert_order] = packed_output
        return combine(
            expert_output,
            expert_indices,
            routing_weights,
            assignments,
            backend=routing_backend,
        ).reshape(batch_size, sequence_length, hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeddings = torch.nn.functional.one_hot(
            input_ids, num_classes=self.config.hidden_size
        ).to(torch.bfloat16)
        attention_input = self.normalize(embeddings, self.attention_norm_weight)
        hidden_states = embeddings + self.attention(attention_input)
        moe_input = self.normalize(hidden_states, self.moe_norm_weight)
        hidden_states = hidden_states + self.moe(moe_input)
        return self.normalize(hidden_states, self.output_norm_weight)

    def incremental_decode(self, input_ids: torch.Tensor) -> torch.Tensor:
        outputs = []
        for token_position in range(input_ids.shape[1]):
            outputs.append(self.forward(input_ids[:, : token_position + 1])[:, -1:])
        return torch.cat(outputs, dim=1)
