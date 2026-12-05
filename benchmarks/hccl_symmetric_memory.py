"""Correctness and bandwidth benchmarks for HCCL symmetric memory pools."""

from __future__ import annotations

import argparse
import os
import statistics
import time
from typing import Protocol

import torch
import torch.distributed as distributed
import torch_npu


class Collective(Protocol):
    def __call__(self, input_tensor: torch.Tensor) -> torch.Tensor | None: ...


def run_collective(
    operation: str,
    input_tensor: torch.Tensor,
    world_size: int,
    output_tensor: torch.Tensor | None = None,
    gather_outputs: list[torch.Tensor] | None = None,
) -> torch.Tensor | None:
    if operation == "all_reduce":
        distributed.all_reduce(input_tensor)
        return input_tensor
    if operation == "all_gather":
        outputs = gather_outputs or [
            torch.empty_like(input_tensor) for _ in range(world_size)
        ]
        distributed.all_gather(outputs, input_tensor)
        return outputs[0]
    if operation == "reduce_scatter":
        output = (
            output_tensor
            if output_tensor is not None
            else torch.empty(
                (input_tensor.shape[0] // world_size, *input_tensor.shape[1:]),
                dtype=input_tensor.dtype,
                device=input_tensor.device,
            )
        )
        distributed.reduce_scatter_tensor(output, input_tensor)
        return output
    if operation == "all_to_all":
        output = (
            output_tensor
            if output_tensor is not None
            else torch.empty_like(input_tensor)
        )
        distributed.all_to_all_single(output, input_tensor)
        return output
    raise ValueError(f"unsupported collective: {operation}")


def verify_collectives(
    device: torch.device, rank: int, world_size: int, use_symmetric_memory: bool
) -> None:
    backend = distributed.group.WORLD._get_backend(device)
    pool = (
        torch_npu.npu.MemPool(backend.mem_allocator) if use_symmetric_memory else None
    )
    if pool is not None:
        backend.register_mem_pool(pool, symm=True)
    expected_sum = world_size * (world_size + 1) / 2
    for operation in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all"):
        if pool is None:
            input_tensor = torch.full((world_size, 4), rank + 1.0, device=device)
            output = run_collective(operation, input_tensor, world_size)
        else:
            with torch_npu.npu.use_mem_pool(pool, device=device):
                input_tensor = torch.full((world_size, 4), rank + 1.0, device=device)
                output = run_collective(operation, input_tensor, world_size)
        if operation in ("all_reduce", "reduce_scatter"):
            torch.testing.assert_close(output, torch.full_like(output, expected_sum))
        elif operation == "all_gather":
            torch.testing.assert_close(output, torch.ones_like(output))
        else:
            expected = torch.arange(
                1, world_size + 1, device=device, dtype=input_tensor.dtype
            ).view(-1, 1)
            expected = expected.expand(-1, input_tensor.shape[-1])
            torch.testing.assert_close(output, expected)
    torch.npu.synchronize(device)
    if pool is not None:
        backend.deregister_mem_pool(pool)


def measure_collective(
    operation: str,
    message_elements: int,
    use_symmetric_memory: bool,
    warmup_count: int,
    iteration_count: int,
    rank: int,
    world_size: int,
    local_rank: int,
) -> float:
    device = torch.device("npu", local_rank)
    backend = distributed.group.WORLD._get_backend(device)
    pool = (
        torch_npu.npu.MemPool(backend.mem_allocator) if use_symmetric_memory else None
    )
    output_tensor = None
    gather_outputs = None
    if pool is None:
        input_tensor = torch.full(
            (message_elements,), rank + 1.0, device=device, dtype=torch.float32
        )
        if operation == "all_gather":
            gather_outputs = [torch.empty_like(input_tensor) for _ in range(world_size)]
        elif operation != "all_reduce":
            output_shape = (
                (message_elements // world_size,)
                if operation == "reduce_scatter"
                else (message_elements,)
            )
            output_tensor = torch.empty(
                output_shape, dtype=torch.float32, device=device
            )
    else:
        with torch_npu.npu.use_mem_pool(pool, device=device):
            input_tensor = torch.full(
                (message_elements,), rank + 1.0, device=device, dtype=torch.float32
            )
            if operation == "all_gather":
                gather_outputs = [
                    torch.empty_like(input_tensor) for _ in range(world_size)
                ]
            elif operation != "all_reduce":
                output_shape = (
                    (message_elements // world_size,)
                    if operation == "reduce_scatter"
                    else (message_elements,)
                )
                output_tensor = torch.empty(
                    output_shape, dtype=torch.float32, device=device
                )
        backend.register_mem_pool(pool, symm=True)
    elapsed_times = []
    for iteration in range(warmup_count + iteration_count):
        for offset in range(0, message_elements, 16 * 1024 * 1024):
            input_tensor[offset : offset + 16 * 1024 * 1024].random_()
        distributed.barrier()
        torch.npu.synchronize(device)
        start_time = time.perf_counter()
        run_collective(
            operation, input_tensor, world_size, output_tensor, gather_outputs
        )
        torch.npu.synchronize(device)
        elapsed = time.perf_counter() - start_time
        elapsed_tensor = torch.tensor([elapsed], device=device)
        distributed.all_reduce(elapsed_tensor, op=distributed.ReduceOp.MAX)
        if iteration >= warmup_count:
            elapsed_times.append(float(elapsed_tensor.item()))
    distributed.barrier()
    if pool is not None:
        backend.deregister_mem_pool(pool)
    return statistics.mean(elapsed_times)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--sizes-mb", type=float, nargs="+", default=[1, 8, 1024])
    parser.add_argument(
        "--operations",
        nargs="+",
        default=["all_reduce", "all_gather", "reduce_scatter", "all_to_all"],
    )
    parser.add_argument("--correctness-only", action="store_true")
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    distributed.init_process_group(backend="hccl")
    rank = distributed.get_rank()
    world_size = distributed.get_world_size()
    device = torch.device("npu", local_rank)
    verify_collectives(device, rank, world_size, False)
    verify_collectives(device, rank, world_size, True)
    if rank == 0:
        print(f"correctness passed on {world_size} ranks")
        print(f"torch={torch.__version__}, torch_npu={torch_npu.__version__}")
    if not args.correctness_only:
        for operation in args.operations:
            for size_mb in args.sizes_mb:
                elements = int(size_mb * 1024 * 1024 // 4)
                if operation == "reduce_scatter":
                    elements = elements // world_size * world_size
                baseline = measure_collective(
                    operation,
                    elements,
                    False,
                    args.warmup,
                    args.iterations,
                    rank,
                    world_size,
                    local_rank,
                )
                symmetric = measure_collective(
                    operation,
                    elements,
                    True,
                    args.warmup,
                    args.iterations,
                    rank,
                    world_size,
                    local_rank,
                )
                if rank == 0:
                    print(
                        f"{operation}, {size_mb} MiB/rank: "
                        f"baseline={baseline * 1000:.3f} ms, "
                        f"symmetric={symmetric * 1000:.3f} ms, "
                        f"speedup={baseline / symmetric:.3f}x"
                    )
    distributed.destroy_process_group()


if __name__ == "__main__":
    main()
