"""Attention and cache device launch dispatch."""

from __future__ import annotations


def attention_program(name, parameters, lib):
    from ascendkernel.ascendc.runtime import Launch, recording
    from ascendkernel.core.runtime import device_guard, raw_stream

    if name == "attention":
        (
            batch,
            query_length,
            key_length,
            query_heads,
            key_heads,
            query_dimension,
            value_dimension,
            scale,
            causal,
        ) = parameters

        def run(query_tensor, key_tensor, value_tensor, mask_tensor, output_tensor):
            device = query_tensor.device
            tensors = [query_tensor, key_tensor, value_tensor, output_tensor]
            if mask_tensor is not None:
                tensors.append(mask_tensor)
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_attention(
                    raw_stream(device.index),
                    min(48, batch * query_length * query_heads),
                    query_tensor.data_ptr(),
                    key_tensor.data_ptr(),
                    value_tensor.data_ptr(),
                    None if mask_tensor is None else mask_tensor.data_ptr(),
                    output_tensor.data_ptr(),
                    batch,
                    query_length,
                    key_length,
                    query_heads,
                    key_heads,
                    query_dimension,
                    value_dimension,
                    scale,
                    causal,
                )
            launch = Launch(
                "attention",
                (1, value_dimension),
                "float32",
                min(48, batch * query_length * query_heads),
            )
            if status:
                raise RuntimeError(
                    f"Ascend C attention launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "rope":
        batch, sequence, heads, hidden, rotary, interleaved = parameters

        def run(input_tensor, cosine_tensor, sine_tensor, output_tensor):
            device = input_tensor.device
            tensors = [input_tensor, cosine_tensor, sine_tensor, output_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_rope(
                    raw_stream(device.index),
                    min(48, batch * sequence * heads),
                    *(tensor.data_ptr() for tensor in tensors),
                    batch,
                    sequence,
                    heads,
                    hidden,
                    rotary,
                    interleaved,
                )
            launch = Launch(
                "rope",
                (1, min(hidden, 4096)),
                "float32",
                min(48, batch * sequence * heads),
            )
            if status:
                raise RuntimeError(
                    f"Ascend C rope launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "paged_cache_read":
        batch, blocks, heads, block_size, head_dimension, maximum_length = parameters

        def run(
            key_cache, value_cache, block_table, sequence_lengths, key, value, valid
        ):
            device = key_cache.device
            tensors = [
                key_cache,
                value_cache,
                block_table,
                sequence_lengths,
                key,
                value,
                valid,
            ]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_paged_cache_read(
                    raw_stream(device.index),
                    min(48, batch),
                    *(tensor.data_ptr() for tensor in tensors),
                    batch,
                    blocks,
                    heads,
                    block_size,
                    head_dimension,
                    maximum_length,
                )
            launch = Launch(
                "paged_cache_read", (1, head_dimension), "float32", min(48, batch)
            )
            if status:
                raise RuntimeError(
                    f"Ascend C paged_cache_read launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "paged_cache_write":
        batch, sequence, blocks, heads, block_size, head_dimension = parameters

        def run(key_cache, value_cache, key, value, block_table, positions):
            device = key_cache.device
            tensors = [key_cache, value_cache, key, value, block_table, positions]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_paged_cache_write(
                    raw_stream(device.index),
                    min(48, batch),
                    *(tensor.data_ptr() for tensor in tensors),
                    batch,
                    sequence,
                    blocks,
                    heads,
                    block_size,
                    head_dimension,
                )
            launch = Launch(
                "paged_cache_write", (1, head_dimension), "float32", min(48, batch)
            )
            if status:
                raise RuntimeError(
                    f"Ascend C paged_cache_write launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run
