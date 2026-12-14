"""Run reproducible Mini MoE training, checkpoint, and inference validation."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from ascendkernel.api.mini_moe import MiniMoeConfig, MiniMoeTransformer


def state_hash(model: MiniMoeTransformer) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--backend", choices=("reference", "cann", "native"), default="cann"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.steps <= 0:
        raise ValueError("steps must be positive")
    torch.manual_seed(arguments.seed)
    device = torch.device("npu:0" if arguments.backend in ("cann", "native") else "cpu")
    if device.type == "npu":
        torch.npu.set_device(device)
    config = MiniMoeConfig()
    model = MiniMoeTransformer(config, backend=arguments.backend).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64, device=device)
    initial_hash = state_hash(model)
    losses = []
    start_time = time.perf_counter()
    for _ in range(arguments.steps):
        optimizer.zero_grad()
        loss = model(input_ids).float().square().mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    if device.type == "npu":
        torch.npu.synchronize()
    training_seconds = time.perf_counter() - start_time
    trained_hash = state_hash(model)
    torch.save(
        {
            "config": asdict(config),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "steps": arguments.steps,
        },
        arguments.checkpoint,
    )
    restored_model = MiniMoeTransformer(config, backend=arguments.backend).to(device)
    restored_optimizer = torch.optim.SGD(
        restored_model.parameters(), lr=0.01, momentum=0.9
    )
    checkpoint = torch.load(arguments.checkpoint, weights_only=False)
    restored_model.load_state_dict(checkpoint["model"])
    restored_optimizer.load_state_dict(checkpoint["optimizer"])
    restored_model.eval()
    model.eval()
    with torch.no_grad():
        expected = model(input_ids)
        restored = restored_model(input_ids)
        decoded = restored_model.incremental_decode(input_ids)
    if device.type == "npu":
        torch.npu.synchronize()
    checkpoint_hash = hashlib.sha256(arguments.checkpoint.read_bytes()).hexdigest()
    payload = {
        "backend": arguments.backend,
        "steps": arguments.steps,
        "seed": arguments.seed,
        "training_seconds": training_seconds,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "initial_parameter_hash": initial_hash,
        "trained_parameter_hash": trained_hash,
        "parameters_changed": initial_hash != trained_hash,
        "optimizer_state_present": bool(optimizer.state),
        "checkpoint_sha256": checkpoint_hash,
        "restored_max_absolute_error": (restored - expected).abs().max().item(),
        "decode_max_absolute_error": (decoded - expected).abs().max().item(),
        "integration": (
            "test adapter with full-prefix recomputation; "
            "not vLLM or KV-cache validation"
        ),
    }
    if not payload["parameters_changed"] or not payload["optimizer_state_present"]:
        raise RuntimeError("training did not update parameters and optimizer state")
    if (
        payload["restored_max_absolute_error"] != 0
        or payload["decode_max_absolute_error"] != 0
    ):
        raise RuntimeError("checkpoint or incremental inference mismatch")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
