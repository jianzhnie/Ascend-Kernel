"""Recurrence device launch dispatch."""

from __future__ import annotations


def recurrence_program(name, parameters, lib):
    from ascendkernel.ascendc.runtime import Launch, recording
    from ascendkernel.core.runtime import device_guard, raw_stream

    if name == "gated_delta_rule":
        (
            batch,
            sequence,
            query_heads,
            key_heads,
            value_heads,
            key_dimension,
            value_dimension,
            decay_width,
            beta_width,
            scale,
        ) = parameters

        def run(
            query_tensor,
            key_tensor,
            value_tensor,
            decay_tensor,
            beta_tensor,
            initial_tensor,
            output_tensor,
            final_tensor,
        ):
            device = query_tensor.device
            tensors = [
                query_tensor,
                key_tensor,
                value_tensor,
                decay_tensor,
                beta_tensor,
                initial_tensor,
                output_tensor,
                final_tensor,
            ]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_gated_delta_rule(
                    raw_stream(device.index),
                    min(48, batch * value_heads),
                    *(tensor.data_ptr() for tensor in tensors),
                    batch,
                    sequence,
                    query_heads,
                    key_heads,
                    value_heads,
                    key_dimension,
                    value_dimension,
                    decay_width,
                    beta_width,
                    scale,
                )
            launch = Launch(
                "gated_delta_rule",
                (1, key_dimension, value_dimension),
                "float32",
                min(48, batch * value_heads),
            )
            if status:
                raise RuntimeError(
                    f"Ascend C gated_delta_rule launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "chunk_delta_state":
        batch, sequence, heads, key_dimension, value_dimension, decay_width = parameters

        def run(
            key_tensor,
            weights_tensor,
            updated_tensor,
            decay_tensor,
            initial_tensor,
            states_tensor,
            final_tensor,
        ):
            device = key_tensor.device
            tensors = [
                key_tensor,
                weights_tensor,
                updated_tensor,
                decay_tensor,
                initial_tensor,
                states_tensor,
                final_tensor,
            ]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_chunk_delta_state(
                    raw_stream(device.index),
                    min(48, batch * heads),
                    *(tensor.data_ptr() for tensor in tensors),
                    batch,
                    sequence,
                    heads,
                    key_dimension,
                    value_dimension,
                    decay_width,
                )
            launch = Launch(
                "chunk_delta_state",
                (1, key_dimension, value_dimension),
                "float32",
                min(48, batch * heads),
            )
            if status:
                raise RuntimeError(
                    f"Ascend C chunk_delta_state launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "rwkv_time_mix":
        batch, sequence, heads, dimension, scale = parameters

        def run(
            query_tensor,
            key_tensor,
            value_tensor,
            decay_tensor,
            bonus_tensor,
            initial_tensor,
            output_tensor,
            final_tensor,
        ):
            device = query_tensor.device
            tensors = [
                query_tensor,
                key_tensor,
                value_tensor,
                decay_tensor,
                bonus_tensor,
                initial_tensor,
                output_tensor,
                final_tensor,
            ]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_rwkv_time_mix(
                    raw_stream(device.index),
                    min(48, batch * heads),
                    *(tensor.data_ptr() for tensor in tensors),
                    batch,
                    sequence,
                    heads,
                    dimension,
                    scale,
                )
            launch = Launch(
                "rwkv_time_mix",
                (1, dimension, dimension),
                "float32",
                min(48, batch * heads),
            )
            if status:
                raise RuntimeError(
                    f"Ascend C rwkv_time_mix launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "causal_conv_update":
        batch, channels, kernel_width, activate = parameters

        def run(
            hidden_tensor,
            state_tensor,
            weight_tensor,
            bias_tensor,
            output_tensor,
            new_state_tensor,
        ):
            device = hidden_tensor.device
            tensors = [
                hidden_tensor,
                state_tensor,
                weight_tensor,
                output_tensor,
                new_state_tensor,
            ]
            if bias_tensor is not None:
                tensors.append(bias_tensor)
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_causal_conv_update(
                    raw_stream(device.index),
                    min(48, batch * channels),
                    hidden_tensor.data_ptr(),
                    state_tensor.data_ptr(),
                    weight_tensor.data_ptr(),
                    None if bias_tensor is None else bias_tensor.data_ptr(),
                    output_tensor.data_ptr(),
                    new_state_tensor.data_ptr(),
                    batch,
                    channels,
                    kernel_width,
                    activate,
                )
            launch = Launch(
                "causal_conv_update", (1, 1), "float32", min(48, batch * channels)
            )
            if status:
                raise RuntimeError(
                    f"Ascend C causal_conv_update launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run
