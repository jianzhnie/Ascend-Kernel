"""Use one HCCL group per collective test module under torchrun."""

import os
from collections.abc import Iterator

import pytest
import torch
import torch.distributed as distributed


@pytest.fixture(scope="module")
def device() -> Iterator[torch.device]:
    if "RANK" not in os.environ or "LOCAL_RANK" not in os.environ:
        pytest.skip("requires torchrun")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    distributed.init_process_group("hccl")
    try:
        yield torch.device("npu", local_rank)
    finally:
        distributed.destroy_process_group()
