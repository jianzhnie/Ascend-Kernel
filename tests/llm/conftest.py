"""Exercise the same eager contracts on CPU and Ascend."""

import pytest
import torch


@pytest.fixture(params=["cpu", pytest.param("npu", marks=pytest.mark.npu)])
def device(request: pytest.FixtureRequest) -> torch.device:
    return torch.device(request.param)
