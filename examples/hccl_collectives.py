"""Validate HCCL collectives with two or more local Ascend processes."""

import torch

from ascendkernel.distributed import (
    all_gather,
    all_reduce,
    all_reduce_gemm_overlap,
    all_to_all,
    destroy_process_group,
    initialize_process_group,
    rank_environment,
    reduce_scatter,
)


def main() -> None:
    rank, world_size, local_rank = rank_environment()
    initialize_process_group(rank, world_size, local_rank)
    if world_size < 2:
        raise RuntimeError("run with at least two processes")
    hidden_states = torch.full((world_size, 4), rank + 1.0, device="npu")
    reduced = all_reduce(hidden_states)
    expected_sum = world_size * (world_size + 1) / 2
    torch.testing.assert_close(reduced, torch.full_like(reduced, expected_sum))
    gathered = all_gather(hidden_states)
    expected_gather = torch.arange(1, world_size + 1, device="npu", dtype=torch.float32)
    expected_gather = expected_gather.view(-1, 1, 1).expand(-1, world_size, 4)
    torch.testing.assert_close(gathered, expected_gather)
    scattered = reduce_scatter(hidden_states)
    torch.testing.assert_close(scattered, torch.full_like(scattered, expected_sum))
    exchanged = all_to_all(hidden_states)
    expected_exchange = expected_gather[:, 0, :].reshape(world_size, 4)
    torch.testing.assert_close(exchanged, expected_exchange)
    base_left = torch.arange(48, device="npu", dtype=torch.float32).reshape(6, 8) / 48
    right = torch.randn((8, 4), device="npu")
    overlapped = all_reduce_gemm_overlap(base_left * (rank + 1), right, chunk_count=3)
    expected_gemm = base_left * sum(range(1, world_size + 1)) @ right
    torch.testing.assert_close(overlapped, expected_gemm, rtol=1e-4, atol=1e-4)
    torch.npu.synchronize()
    if rank == 0:
        print(f"HCCL collectives passed on {world_size} ranks")
    destroy_process_group()


if __name__ == "__main__":
    main()
