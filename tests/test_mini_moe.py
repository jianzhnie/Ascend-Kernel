"""Training, checkpoint, and incremental inference tests for Mini MoE."""

from pathlib import Path

import pytest
import torch

from ascendkernel.api.mini_moe import MiniMoeConfig, MiniMoeTransformer


def check_training_checkpoint_inference(
    backend: str, device: torch.device, checkpoint_path: Path
) -> None:
    torch.manual_seed(42)
    config = MiniMoeConfig()
    model = MiniMoeTransformer(config, backend=backend).to(device)
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64, device=device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0, momentum=0.9)
    initial_parameter = model.router_weight.detach().clone()
    output = model(input_ids)
    loss = output.float().square().mean()
    loss.backward()
    assert model.router_weight.grad is not None
    optimizer.step()
    assert not torch.equal(initial_parameter, model.router_weight)
    assert optimizer.state
    torch.save(
        {
            "config": config,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        checkpoint_path,
    )
    restored_model = MiniMoeTransformer(config, backend=backend).to(device)
    restored_optimizer = torch.optim.SGD(
        restored_model.parameters(), lr=1.0, momentum=0.9
    )
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    restored_model.load_state_dict(checkpoint["model"])
    restored_optimizer.load_state_dict(checkpoint["optimizer"])
    restored_model.eval()
    model.eval()
    with torch.no_grad():
        expected = model(input_ids)
        restored = restored_model(input_ids)
        decoded = restored_model.incremental_decode(input_ids)
    torch.testing.assert_close(restored, expected, rtol=0, atol=0)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)
    if device.type == "npu":
        torch.npu.synchronize()


def test_cpu_training_checkpoint_inference(tmp_path: Path) -> None:
    check_training_checkpoint_inference(
        "reference", torch.device("cpu"), tmp_path / "mini_moe.pt"
    )


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
def test_npu_training_checkpoint_inference(tmp_path: Path) -> None:
    check_training_checkpoint_inference(
        "cann", torch.device("npu"), tmp_path / "mini_moe.pt"
    )
