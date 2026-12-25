"""BF16 EPBuffer-compatible asynchronous handles for the HCCL data plane."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as distributed

from ascendkernel.core.distributed.expert_parallel import (
    DistributedDispatchFunction,
    DistributedLayout,
    distributed_combine,
    distributed_dispatch,
)


@dataclass(frozen=True, kw_only=True)
class EPHandle:
    layout: DistributedLayout


class DispatchEvent:
    def __init__(
        self,
        expanded: torch.Tensor,
        routing_weights: torch.Tensor,
        layout: DistributedLayout,
        stream: torch.npu.Stream,
    ) -> None:
        self.expanded = expanded
        self.routing_weights = routing_weights
        self.handle = EPHandle(layout=layout)
        self.event = torch.npu.Event()
        self.event.record(stream)

    def wait_current_stream(self) -> None:
        torch.npu.current_stream().wait_event(self.event)

    def wait(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, EPHandle]:
        self.wait_current_stream()
        return (
            self.expanded,
            self.handle.layout.received_metadata,
            self.routing_weights,
            self.handle,
        )


class CombineEvent:
    def __init__(self, output: torch.Tensor, stream: torch.npu.Stream) -> None:
        self.output = output
        self.event = torch.npu.Event()
        self.event.record(stream)

    def wait_current_stream(self) -> None:
        torch.npu.current_stream().wait_event(self.event)

    def wait(self) -> tuple[torch.Tensor, None]:
        self.wait_current_stream()
        return self.output, None


class EPBuffer:
    """Provide the verified synchronous-count, asynchronous-payload EP subset."""

    def __init__(
        self,
        group: distributed.ProcessGroup,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int,
        use_fp8_dispatch: bool = False,
        explicitly_destroy: bool = False,
    ) -> None:
        if group != distributed.group.WORLD:
            raise NotImplementedError(
                "only the default HCCL process group is supported"
            )
        if use_fp8_dispatch:
            raise NotImplementedError("the HCCL BF16 data plane does not support FP8")
        if num_max_tokens_per_rank <= 0 or hidden <= 0 or num_topk <= 0:
            raise ValueError("token capacity, hidden size, and topk must be positive")
        self.group = group
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.hidden = hidden
        self.num_topk = num_topk
        self.explicitly_destroy = explicitly_destroy
        self.communication_stream = torch.npu.Stream()
        self.is_destroyed = False

    @staticmethod
    def get_buffer_size_hint(
        group: distributed.ProcessGroup,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int = 0,
        use_fp8_dispatch: bool = False,
    ) -> int:
        if use_fp8_dispatch:
            raise NotImplementedError("FP8 buffer sizing is unsupported")
        return 2 * group.size() * num_max_tokens_per_rank * num_topk * hidden * 2

    def check_active(self) -> None:
        if self.is_destroyed:
            raise RuntimeError("EPBuffer has been destroyed")

    def dispatch(
        self,
        input_tensor: torch.Tensor,
        topk_idx: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        num_experts: int | None = None,
        previous_event: DispatchEvent | CombineEvent | None = None,
        async_with_compute_stream: bool = False,
        do_cpu_sync: bool = True,
        do_expand: bool = True,
        do_zero_padding: bool = False,
        expert_alignment: int = 1,
        handle: EPHandle | None = None,
        defer_epilogue: bool = False,
    ) -> DispatchEvent:
        self.check_active()
        if not do_cpu_sync:
            raise NotImplementedError("device-side receive counts are not implemented")
        if not do_expand or do_zero_padding or expert_alignment != 1:
            raise NotImplementedError(
                "only unaligned expanded BF16 layout is supported"
            )
        if previous_event is not None:
            previous_event.wait_current_stream()
        stream = (
            self.communication_stream
            if async_with_compute_stream
            else torch.npu.current_stream()
        )
        with torch.npu.stream(stream):
            if handle is None:
                if topk_idx is None or topk_weights is None or num_experts is None:
                    raise ValueError(
                        "new dispatch requires indices, weights, and expert count"
                    )
                expanded, layout = distributed_dispatch(
                    input_tensor, topk_idx, topk_weights, num_experts
                )
                routing_weights = topk_weights
            else:
                layout = handle.layout
                if topk_weights is None:
                    raise ValueError("cached dispatch requires routing weights")
                expanded = DistributedDispatchFunction.apply(input_tensor, layout)
                routing_weights = topk_weights
        return DispatchEvent(expanded, routing_weights, layout, stream)

    def combine(
        self,
        expert_output: torch.Tensor,
        handle: EPHandle,
        topk_weights: torch.Tensor,
        previous_event: DispatchEvent | CombineEvent | None = None,
        async_with_compute_stream: bool = False,
        defer_epilogue: bool = False,
    ) -> CombineEvent:
        self.check_active()
        if previous_event is not None:
            previous_event.wait_current_stream()
        stream = (
            self.communication_stream
            if async_with_compute_stream
            else torch.npu.current_stream()
        )
        with torch.npu.stream(stream):
            output = distributed_combine(expert_output, topk_weights, handle.layout)
        return CombineEvent(output, stream)

    def destroy(self) -> None:
        self.check_active()
        torch.npu.current_stream().synchronize()
        self.communication_stream.synchronize()
        self.is_destroyed = True
