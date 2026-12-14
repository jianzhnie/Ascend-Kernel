"""Training, checkpoint, and incremental inference tests for Mini MoE."""

from pathlib import Path

import pytest
import torch

from ascendkernel.api.mini_moe import MiniMoeConfig, MiniMoeTransformer
from validation.comparator import assert_numerically_close
from validation.moe import BF16_MOE_V1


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
@pytest.mark.parametrize("backend", ["cann", "native"])
def test_npu_training_checkpoint_inference(backend: str, tmp_path: Path) -> None:
    check_training_checkpoint_inference(
        backend, torch.device("npu"), tmp_path / "mini_moe.pt"
    )


@pytest.mark.npu
@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
@pytest.mark.parametrize("backend", ["cann", "native"])
def test_npu_forward_and_parameter_gradients_match_reference(backend: str) -> None:
    torch.manual_seed(42)
    config = MiniMoeConfig()
    reference_model = MiniMoeTransformer(config, backend="reference")
    native_model = MiniMoeTransformer(config, backend=backend).to("npu")
    native_model.load_state_dict(reference_model.state_dict())
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
    reference_loss = reference_model(input_ids).float().sum()
    native_loss = native_model(input_ids.to("npu")).float().sum()
    reference_gradients = torch.autograd.grad(
        reference_loss, tuple(reference_model.parameters())
    )
    native_gradients = torch.autograd.grad(
        native_loss, tuple(native_model.parameters())
    )
    torch.npu.synchronize()
    tolerance = BF16_MOE_V1
    assert_numerically_close(native_loss, reference_loss, tolerance)
    for (name, _), native_gradient, reference_gradient in zip(
        native_model.named_parameters(),
        native_gradients,
        reference_gradients,
        strict=True,
    ):
        try:
            assert_numerically_close(native_gradient, reference_gradient, tolerance)
        except AssertionError as error:
            raise AssertionError(f"gradient mismatch for {name}: {error}") from error
