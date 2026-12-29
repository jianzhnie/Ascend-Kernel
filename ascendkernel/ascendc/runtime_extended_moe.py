"""MoE device launch dispatch."""

from __future__ import annotations


def moe_program(name, parameters, lib):
    from ascendkernel.ascendc.runtime import Launch, recording
    from ascendkernel.core.runtime import device_guard, raw_stream

    if name == "moe_unpermute":
        route_count, token_count, topk, width, weighted = parameters

        def run(permuted_tensor, sorted_tensor, weights_tensor, output_tensor):
            device = permuted_tensor.device
            tensors = [permuted_tensor, sorted_tensor, weights_tensor, output_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_moe_unpermute(
                    raw_stream(device.index),
                    min(48, token_count),
                    *(tensor.data_ptr() for tensor in tensors),
                    route_count,
                    token_count,
                    topk,
                    width,
                    weighted,
                )
            launch = Launch(
                "moe_unpermute", (width, topk), "float32", min(48, token_count)
            )
            if status:
                raise RuntimeError(
                    f"Ascend C moe_unpermute launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "moe_permute_padding":
        routes, hidden_tokens, topk, width = parameters

        def run(hidden_tensor, padded_tensor, output_tensor):
            device = hidden_tensor.device
            tensors = [hidden_tensor, padded_tensor, output_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_moe_permute_padding(
                    raw_stream(device.index),
                    min(48, routes),
                    *(tensor.data_ptr() for tensor in tensors),
                    routes,
                    hidden_tokens,
                    topk,
                    width,
                )
            launch = Launch(
                "moe_permute_padding", (width, topk), "float32", min(48, routes)
            )
            if status:
                raise RuntimeError(
                    "Ascend C moe_permute_padding launch failed with ACL error "
                    f"{status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run
