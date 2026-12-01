"""Cross entropy and vocabulary-tiled fused linear cross entropy."""

from __future__ import annotations

from typing import Literal

from ascendkernel.triton.normalization import require_backend, validate_vector_input

try:
    import torch
    import triton
    import triton.language as tl
except ImportError as import_error:
    torch = None
    triton = None
    tl = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None


if triton is not None:

    @triton.jit
    def cross_entropy_kernel(
        logits_pointer,
        labels_pointer,
        losses_pointer,
        vocabulary_size: tl.constexpr,
        ignore_index: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        columns = tl.arange(0, BLOCK_SIZE)
        mask = columns < vocabulary_size
        offsets = row_index * vocabulary_size + columns
        logits = tl.load(logits_pointer + offsets, mask=mask, other=float("-inf")).to(
            tl.float32
        )
        maximum = tl.max(logits, axis=0)
        exponentials = tl.exp(logits - maximum)
        log_sum_exp = maximum + tl.log(tl.sum(exponentials, axis=0))
        label = tl.load(labels_pointer + row_index)
        valid = label != ignore_index
        safe_label = tl.where(valid, label, 0)
        target_logit = tl.load(
            logits_pointer + row_index * vocabulary_size + safe_label
        )
        loss = tl.where(valid, log_sum_exp - target_logit, 0.0)
        tl.store(losses_pointer + row_index, loss)

    @triton.jit
    def cross_entropy_backward_kernel(
        grad_output_pointer,
        logits_pointer,
        labels_pointer,
        grad_logits_pointer,
        vocabulary_size: tl.constexpr,
        ignore_index: tl.constexpr,
        reduction_scale: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_index = tl.program_id(0)
        columns = tl.arange(0, BLOCK_SIZE)
        mask = columns < vocabulary_size
        offsets = row_index * vocabulary_size + columns
        logits = tl.load(logits_pointer + offsets, mask=mask, other=float("-inf")).to(
            tl.float32
        )
        maximum = tl.max(logits, axis=0)
        exponentials = tl.exp(logits - maximum)
        probabilities = exponentials / tl.sum(exponentials, axis=0)
        label = tl.load(labels_pointer + row_index)
        valid = label != ignore_index
        safe_label = tl.where(valid, label, 0)
        probabilities = tl.where(
            columns == safe_label, probabilities - 1.0, probabilities
        )
        output_scale = tl.load(grad_output_pointer + row_index) * reduction_scale
        gradient = tl.where(valid, probabilities * output_scale, 0.0)
        tl.store(grad_logits_pointer + offsets, gradient, mask=mask)

    class CrossEntropyFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            logits: torch.Tensor,
            labels: torch.Tensor,
            ignore_index: int,
            reduction: str,
        ) -> torch.Tensor:
            losses = torch.empty(
                labels.shape, dtype=torch.float32, device=logits.device
            )
            cross_entropy_kernel[(labels.numel(),)](
                logits,
                labels,
                losses,
                logits.shape[-1],
                ignore_index,
                BLOCK_SIZE=triton.next_power_of_2(logits.shape[-1]),
            )
            context.save_for_backward(logits, labels)
            context.ignore_index = ignore_index
            if reduction == "none":
                context.reduction_scale = 1.0
                return losses
            valid_count = (labels != ignore_index).sum()
            if reduction == "mean":
                context.reduction_scale = 1.0 / valid_count.clamp(min=1)
                return losses.sum() * context.reduction_scale
            context.reduction_scale = 1.0
            return losses.sum()

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, None, None, None]:
            logits, labels = context.saved_tensors
            grad_logits = torch.empty_like(logits)
            output_scale = (
                torch.ones_like(labels, dtype=torch.float32) * grad_output.float()
            )
            cross_entropy_backward_kernel[(labels.numel(),)](
                output_scale.contiguous(),
                logits,
                labels,
                grad_logits,
                logits.shape[-1],
                context.ignore_index,
                float(context.reduction_scale),
                BLOCK_SIZE=triton.next_power_of_2(logits.shape[-1]),
            )
            return grad_logits, None, None, None

    class FusedLinearCrossEntropyFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            hidden_states: torch.Tensor,
            weight: torch.Tensor,
            labels: torch.Tensor,
            vocabulary_tile_size: int,
            ignore_index: int,
            reduction: str,
        ) -> torch.Tensor:
            row_count = labels.numel()
            vocabulary_size = weight.shape[0]
            running_maximum = torch.full(
                (row_count,),
                float("-inf"),
                dtype=torch.float32,
                device=hidden_states.device,
            )
            running_sum = torch.zeros_like(running_maximum)
            correct_logits = torch.zeros_like(running_maximum)
            for vocabulary_start in range(0, vocabulary_size, vocabulary_tile_size):
                vocabulary_end = min(
                    vocabulary_start + vocabulary_tile_size, vocabulary_size
                )
                tile_logits = (
                    hidden_states @ weight[vocabulary_start:vocabulary_end].t()
                )
                tile_float = tile_logits.float()
                tile_maximum = tile_float.max(dim=-1).values
                new_maximum = torch.maximum(running_maximum, tile_maximum)
                running_sum = running_sum * torch.exp(running_maximum - new_maximum)
                running_sum += torch.exp(tile_float - new_maximum.unsqueeze(-1)).sum(-1)
                running_maximum = new_maximum
                target_mask = (labels >= vocabulary_start) & (labels < vocabulary_end)
                local_labels = (labels - vocabulary_start).clamp(
                    0, vocabulary_end - vocabulary_start - 1
                )
                tile_targets = tile_float.gather(
                    -1, local_labels.unsqueeze(-1)
                ).squeeze(-1)
                correct_logits += torch.where(
                    target_mask & (labels != ignore_index), tile_targets, 0.0
                )
            log_sum_exp = running_maximum + torch.log(running_sum)
            losses = torch.where(
                labels != ignore_index, log_sum_exp - correct_logits, 0.0
            )
            context.save_for_backward(hidden_states, weight, labels, log_sum_exp)
            context.vocabulary_tile_size = vocabulary_tile_size
            context.ignore_index = ignore_index
            if reduction == "none":
                context.reduction_scale = 1.0
                return losses
            valid_count = (labels != ignore_index).sum()
            if reduction == "mean":
                context.reduction_scale = 1.0 / valid_count.clamp(min=1)
                return losses.sum() * context.reduction_scale
            context.reduction_scale = 1.0
            return losses.sum()

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, None, None, None, None]:
            hidden_states, weight, labels, log_sum_exp = context.saved_tensors
            vocabulary_size = weight.shape[0]
            output_scale = (
                torch.ones_like(labels, dtype=torch.float32)
                * grad_output.float()
                * context.reduction_scale
            )
            valid = labels != context.ignore_index
            grad_hidden = torch.zeros(
                hidden_states.shape, dtype=torch.float32, device=hidden_states.device
            )
            grad_weight = torch.empty_like(weight)
            for vocabulary_start in range(
                0, vocabulary_size, context.vocabulary_tile_size
            ):
                vocabulary_end = min(
                    vocabulary_start + context.vocabulary_tile_size, vocabulary_size
                )
                weight_tile = weight[vocabulary_start:vocabulary_end]
                tile_logits = (hidden_states @ weight_tile.t()).float()
                probabilities = torch.exp(tile_logits - log_sum_exp.unsqueeze(-1))
                local_labels = labels - vocabulary_start
                safe_labels = local_labels.clamp(
                    0, vocabulary_end - vocabulary_start - 1
                )
                target_mask = (local_labels >= 0) & (
                    local_labels < vocabulary_end - vocabulary_start
                )
                one_hot = torch.nn.functional.one_hot(
                    safe_labels, num_classes=vocabulary_end - vocabulary_start
                ).float()
                one_hot *= target_mask.unsqueeze(-1)
                probabilities = (probabilities - one_hot) * valid.unsqueeze(-1)
                probabilities *= output_scale.unsqueeze(-1)
                grad_weight[vocabulary_start:vocabulary_end] = (
                    probabilities.t() @ hidden_states
                )
                grad_hidden += probabilities @ weight_tile.float()
            return (
                grad_hidden.to(hidden_states.dtype),
                grad_weight,
                None,
                None,
                None,
                None,
            )


def validate_labels(logits: torch.Tensor, labels: torch.Tensor) -> None:
    if labels.shape != logits.shape[:-1]:
        raise ValueError("labels must match the logits' leading dimensions")
    if labels.dtype != torch.int64 or labels.device != logits.device:
        raise ValueError("labels must be int64 and on the logits' NPU")
    if not labels.is_contiguous():
        raise ValueError("labels must be contiguous")


def cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    reduction: Literal["none", "mean", "sum"] = "mean",
) -> torch.Tensor:
    """Compute cross entropy over the last dimension with autograd support."""
    require_backend()
    validate_vector_input(logits)
    if logits.ndim < 2:
        raise ValueError("logits must have at least two dimensions")
    validate_labels(logits, labels)
    if reduction not in ("none", "mean", "sum"):
        raise ValueError("reduction must be none, mean, or sum")
    return CrossEntropyFunction.apply(logits, labels, ignore_index, reduction)


def fused_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    vocabulary_tile_size: int = 4096,
    ignore_index: int = -100,
    reduction: Literal["none", "mean", "sum"] = "mean",
) -> torch.Tensor:
    """Compute linear projection and cross entropy without full-vocabulary logits."""
    require_backend()
    validate_vector_input(hidden_states)
    validate_vector_input(weight)
    if hidden_states.ndim != 2 or weight.ndim != 2:
        raise ValueError("hidden_states and weight must be 2D")
    if hidden_states.shape[1] != weight.shape[1]:
        raise ValueError("hidden size must match weight.shape[1]")
    if hidden_states.dtype != weight.dtype or hidden_states.device != weight.device:
        raise ValueError("hidden_states and weight must share dtype and NPU")
    if labels.shape != (hidden_states.shape[0],):
        raise ValueError("labels must have one entry per hidden row")
    if labels.dtype != torch.int64 or labels.device != hidden_states.device:
        raise ValueError("labels must be int64 and on the hidden states' NPU")
    if not labels.is_contiguous():
        raise ValueError("labels must be contiguous")
    if vocabulary_tile_size <= 0:
        raise ValueError("vocabulary_tile_size must be positive")
    if reduction not in ("none", "mean", "sum"):
        raise ValueError("reduction must be none, mean, or sum")
    return FusedLinearCrossEntropyFunction.apply(
        hidden_states,
        weight,
        labels,
        vocabulary_tile_size,
        ignore_index,
        reduction,
    )


def chunk_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    row_chunk_size: int = 1024,
    vocabulary_tile_size: int = 4096,
    ignore_index: int = -100,
    reduction: Literal["none", "mean", "sum"] = "mean",
) -> torch.Tensor:
    """Compute cross entropy with independent row and vocabulary chunking.

    Inputs are not modified. Only one row-chunk by vocabulary-tile logits matrix
    is materialized at a time, and gradients retain the same chunking contract.
    """
    if row_chunk_size <= 0:
        raise ValueError("row_chunk_size must be positive")
    if hidden_states.ndim != 2 or labels.shape != (hidden_states.shape[0],):
        raise ValueError("hidden_states must be [rows,D] with one label per row")
    if reduction not in ("none", "mean", "sum"):
        raise ValueError("reduction must be none, mean, or sum")
    losses = [
        fused_linear_cross_entropy(
            hidden_states[row_start : row_start + row_chunk_size],
            weight,
            labels[row_start : row_start + row_chunk_size],
            vocabulary_tile_size,
            ignore_index,
            "none",
        )
        for row_start in range(0, hidden_states.shape[0], row_chunk_size)
    ]
    if not losses:
        if reduction == "none":
            return hidden_states.new_empty((0,), dtype=torch.float32)
        return (hidden_states.float().sum() + weight.float().sum()) * 0.0
    output = torch.cat(losses) if len(losses) > 1 else losses[0]
    if reduction == "none":
        return output
    if reduction == "sum":
        return output.sum()
    valid_count = (labels != ignore_index).sum().clamp(min=1)
    return output.sum() / valid_count
