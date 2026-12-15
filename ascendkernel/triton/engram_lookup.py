"""Native Engram row lookup with repeated-index gradient accumulation."""

from __future__ import annotations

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
    def engram_lookup_kernel(
        table_pointer,
        indices_pointer,
        output_pointer,
        index_count: tl.constexpr,
        hidden_size: tl.constexpr,
        BLOCK_INDICES: tl.constexpr,
        BLOCK_HIDDEN: tl.constexpr,
    ):
        lookup_indices = tl.program_id(0) * BLOCK_INDICES + tl.arange(0, BLOCK_INDICES)
        row_indices = tl.load(
            indices_pointer + lookup_indices, mask=lookup_indices < index_count, other=0
        )
        hidden_indices = tl.arange(0, BLOCK_HIDDEN)
        mask = (lookup_indices[:, None] < index_count) & (
            hidden_indices[None, :] < hidden_size
        )
        values = tl.load(
            table_pointer
            + row_indices[:, None] * hidden_size
            + hidden_indices[None, :],
            mask=mask,
        )
        tl.store(
            output_pointer
            + lookup_indices[:, None] * hidden_size
            + hidden_indices[None, :],
            values,
            mask=mask,
        )

    class EngramLookupFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            context: torch.autograd.function.FunctionCtx,
            table: torch.Tensor,
            indices: torch.Tensor,
        ) -> torch.Tensor:
            output = torch.empty(
                (*indices.shape, table.shape[1]), dtype=table.dtype, device=table.device
            )
            if indices.numel():
                engram_lookup_kernel[(triton.cdiv(indices.numel(), 4),)](
                    table,
                    indices,
                    output,
                    indices.numel(),
                    table.shape[1],
                    BLOCK_INDICES=4,
                    BLOCK_HIDDEN=triton.next_power_of_2(table.shape[1]),
                )
            context.save_for_backward(indices)
            context.table_row_count = table.shape[0]
            context.hidden_size = table.shape[1]
            return output

        @staticmethod
        def backward(
            context: torch.autograd.function.FunctionCtx, output_gradient: torch.Tensor
        ) -> tuple[torch.Tensor, None]:
            (indices,) = context.saved_tensors
            table_gradient = output_gradient.new_zeros(
                (context.table_row_count, context.hidden_size)
            )
            table_gradient.index_add_(
                0, indices.flatten(), output_gradient.reshape(-1, context.hidden_size)
            )
            return table_gradient, None


def engram_lookup_native(table: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather rows and accumulate repeated-index gradients without mutating inputs."""
    if IMPORT_ERROR is not None:
        raise RuntimeError(
            "Native Engram lookup requires Ascend Triton"
        ) from IMPORT_ERROR
    return EngramLookupFunction.apply(table, indices)
