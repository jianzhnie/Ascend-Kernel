"""Validate Mini MoE DDP training and checkpoint restore across HCCL ranks."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as distributed
from torch.nn.parallel import DistributedDataParallel

from ascendkernel.api.mini_moe import MiniMoeConfig, MiniMoeTransformer
from ascendkernel.distributed.communication import (
    destroy_process_group,
    initialize_process_group,
    rank_environment,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--backend", choices=("cann", "native"), default="cann")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    arguments = parser.parse_args()
    rank, world_size, local_rank = rank_environment()
    initialize_process_group(rank, world_size, local_rank)
    device = torch.device("npu", local_rank)
    torch.manual_seed(42)
    config = MiniMoeConfig()
    model = MiniMoeTransformer(config, backend=arguments.backend).to(device)
    distributed_model = DistributedDataParallel(model, device_ids=[local_rank])
    optimizer = torch.optim.SGD(distributed_model.parameters(), lr=0.01, momentum=0.9)
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64, device=device)
    initial_router = model.router_weight.detach().clone()
    losses = []
    for _ in range(arguments.steps):
        optimizer.zero_grad()
        loss = distributed_model(input_ids).float().square().mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    if torch.equal(initial_router, model.router_weight):
        raise RuntimeError("DDP training did not update the router")
    torch.npu.synchronize()
    if rank == 0:
        torch.save(
            {
                "config": asdict(config),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "world_size": world_size,
            },
            arguments.checkpoint,
        )
    distributed.barrier()
    restored_model = MiniMoeTransformer(config, backend=arguments.backend).to(device)
    checkpoint = torch.load(arguments.checkpoint, weights_only=False)
    restored_model.load_state_dict(checkpoint["model"])
    restored_model.eval()
    model.eval()
    with torch.no_grad():
        expected = model(input_ids)
        restored = restored_model(input_ids)
        decoded = restored_model.incremental_decode(input_ids)
    torch.testing.assert_close(restored, expected, rtol=0, atol=0)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)
    torch.npu.synchronize()
    if rank == 0:
        payload = {
            "backend": f"{arguments.backend}_hccl_ddp",
            "world_size": world_size,
            "steps": arguments.steps,
            "seed": 42,
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "parameters_changed": True,
            "optimizer_state_present": bool(optimizer.state),
            "restored_max_absolute_error": 0.0,
            "decode_max_absolute_error": 0.0,
            "integration": "test adapter with full-prefix recomputation",
        }
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json.dumps(payload, indent=2) + "\n")
    destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
