"""Boundary contracts for reused TileKernels-style native operators."""

import pytest
import torch

from ascendkernel.triton import (
    moe_token_permute,
    rms_norm,
    rotary_position_embedding,
    swiglu,
)

pytestmark = pytest.mark.npu


@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize(
    "operation",
    ["swiglu", "rms_norm", "rope", "permute"],
)
def test_non_contiguous_inputs_are_rejected(operation: str) -> None:
    hidden_states = torch.randn((4, 8), device="npu", dtype=torch.bfloat16).T
    if operation == "swiglu":
        with pytest.raises(ValueError, match="contiguous"):
            swiglu(hidden_states)
    elif operation == "rms_norm":
        weight = torch.ones((4,), device="npu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="contiguous"):
            rms_norm(hidden_states, weight)
    elif operation == "rope":
        states = hidden_states.reshape(1, 4, 2, 4)
        cosine = torch.ones((4, 4), device="npu", dtype=torch.bfloat16)
        sine = torch.zeros((4, 4), device="npu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="contiguous"):
            rotary_position_embedding(states, cosine, sine)
    else:
        indices = torch.zeros((8, 1), dtype=torch.int64, device="npu")
        with pytest.raises(ValueError, match="contiguous"):
            moe_token_permute(hidden_states, indices, 1)


@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize(
    "operation",
    ["swiglu", "rms_norm", "permute"],
)
def test_empty_tensors_fail_explicitly(operation: str) -> None:
    empty = torch.empty((0, 8), device="npu", dtype=torch.bfloat16)
    if operation == "swiglu":
        with pytest.raises(ValueError, match="non-empty"):
            swiglu(empty)
    elif operation == "rms_norm":
        weight = torch.ones((8,), device="npu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="non-empty"):
            rms_norm(empty, weight)
    else:
        indices = torch.empty((0, 1), dtype=torch.int64, device="npu")
        with pytest.raises(ValueError, match="non-empty"):
            moe_token_permute(empty, indices, 1)
