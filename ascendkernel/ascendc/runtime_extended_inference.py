"""Inference device launch dispatch."""

from __future__ import annotations


def inference_program(name, parameters, lib):
    from ascendkernel.ascendc.runtime import Launch, recording
    from ascendkernel.core.runtime import device_guard, raw_stream

    if name == "causal_conv":
        batch, sequence, channels, kernel_width, activate = parameters

        def run(
            input_tensor, weight_tensor, bias_tensor, residual_tensor, output_tensor
        ):
            device = input_tensor.device
            tensors = [input_tensor, weight_tensor, output_tensor]
            tensors.extend(
                tensor
                for tensor in (bias_tensor, residual_tensor)
                if tensor is not None
            )
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_causal_conv(
                    raw_stream(device.index),
                    min(48, batch * sequence),
                    input_tensor.data_ptr(),
                    weight_tensor.data_ptr(),
                    None if bias_tensor is None else bias_tensor.data_ptr(),
                    None if residual_tensor is None else residual_tensor.data_ptr(),
                    output_tensor.data_ptr(),
                    batch,
                    sequence,
                    channels,
                    kernel_width,
                    activate,
                )
            launch = Launch(
                "causal_conv",
                (1, min(channels, 4096)),
                "float32",
                min(48, batch * sequence),
            )
            if status:
                raise RuntimeError(
                    f"Ascend C causal_conv launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "scale_rows":
        count, width, factor = parameters

        def run(input_tensor, output_tensor):
            device = input_tensor.device
            tensors = [input_tensor, output_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_scale_rows(
                    raw_stream(device.index),
                    min(48, count),
                    input_tensor.data_ptr(),
                    output_tensor.data_ptr(),
                    count,
                    width,
                    factor,
                )
            launch = Launch("scale_rows", (width,), "float32", min(48, count))
            if status:
                raise RuntimeError(
                    f"Ascend C scale_rows launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "argmax_rows":
        count, width = parameters

        def run(input_tensor, output_tensor):
            device = input_tensor.device
            tensors = [input_tensor, output_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_argmax_rows(
                    raw_stream(device.index),
                    min(48, count),
                    input_tensor.data_ptr(),
                    output_tensor.data_ptr(),
                    count,
                    width,
                )
            launch = Launch("argmax_rows", (width,), "float32", min(48, count))
            if status:
                raise RuntimeError(
                    f"Ascend C argmax_rows launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "topk_rows":
        rows, width, topk = parameters

        def run(input_tensor, values_tensor, indices_tensor):
            device = input_tensor.device
            tensors = [input_tensor, values_tensor, indices_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_topk_rows(
                    raw_stream(device.index),
                    min(48, rows),
                    *(tensor.data_ptr() for tensor in tensors),
                    rows,
                    width,
                    topk,
                )
            launch = Launch("topk_rows", (width, topk), "float32", min(48, rows))
            if status:
                raise RuntimeError(
                    f"Ascend C topk_rows launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "repetition_penalty":
        rows, width, token_count, penalty = parameters

        def run(logits_tensor, tokens_tensor, output_tensor):
            device = logits_tensor.device
            tensors = [logits_tensor, tokens_tensor, output_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_repetition_penalty(
                    raw_stream(device.index),
                    min(48, rows),
                    logits_tensor.data_ptr(),
                    tokens_tensor.data_ptr(),
                    output_tensor.data_ptr(),
                    rows,
                    width,
                    token_count,
                    penalty,
                )
            launch = Launch("repetition_penalty", (width,), "float32", min(48, rows))
            if status:
                raise RuntimeError(
                    f"Ascend C repetition_penalty launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "grammar_mask":
        rows, width, mask_width, packed = parameters

        def run(logits_tensor, mask_tensor, output_tensor):
            device = logits_tensor.device
            tensors = [logits_tensor, mask_tensor, output_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_grammar_mask(
                    raw_stream(device.index),
                    min(48, rows),
                    logits_tensor.data_ptr(),
                    mask_tensor.data_ptr(),
                    output_tensor.data_ptr(),
                    rows,
                    width,
                    mask_width,
                    packed,
                )
            launch = Launch("grammar_mask", (width,), "float32", min(48, rows))
            if status:
                raise RuntimeError(
                    f"Ascend C grammar_mask launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "chunk_local_cumsum":
        batch, sequence, width, chunk = parameters

        def run(input_tensor, output_tensor):
            device = input_tensor.device
            tensors = [input_tensor, output_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_chunk_local_cumsum(
                    raw_stream(device.index),
                    min(48, batch),
                    input_tensor.data_ptr(),
                    output_tensor.data_ptr(),
                    batch,
                    sequence,
                    width,
                    chunk,
                )
            launch = Launch(
                "chunk_local_cumsum", (chunk, width), "float32", min(48, batch)
            )
            if status:
                raise RuntimeError(
                    f"Ascend C chunk_local_cumsum launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "speculative_verify":
        rows, width = parameters

        def run(draft_tensor, target_tensor, accepted_tensor, correction_tensor):
            device = draft_tensor.device
            tensors = [draft_tensor, target_tensor, accepted_tensor, correction_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_speculative_verify(
                    raw_stream(device.index),
                    min(48, rows),
                    *(tensor.data_ptr() for tensor in tensors),
                    rows,
                    width,
                )
            launch = Launch("speculative_verify", (width,), "int64", min(48, rows))
            if status:
                raise RuntimeError(
                    f"Ascend C speculative_verify launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "build_tree_mask":
        (nodes,) = parameters

        def run(parents_tensor, mask_tensor):
            device = parents_tensor.device
            tensors = [parents_tensor, mask_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_build_tree_mask(
                    raw_stream(device.index),
                    min(48, nodes),
                    parents_tensor.data_ptr(),
                    mask_tensor.data_ptr(),
                    nodes,
                )
            launch = Launch("build_tree_mask", (nodes,), "bool", min(48, nodes))
            if status:
                raise RuntimeError(
                    f"Ascend C build_tree_mask launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "lora_scatter":
        update_count, total_tokens, width = parameters

        def run(updates_tensor, indices_tensor, output_tensor):
            device = updates_tensor.device
            tensors = [updates_tensor, indices_tensor, output_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_lora_scatter(
                    raw_stream(device.index),
                    min(48, total_tokens),
                    *(tensor.data_ptr() for tensor in tensors),
                    update_count,
                    total_tokens,
                    width,
                )
            launch = Launch("lora_scatter", (width,), "float32", min(48, total_tokens))
            if status:
                raise RuntimeError(
                    f"Ascend C lora_scatter launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "apply_lora":
        tokens, hidden_width, rank, adapter_count, scaling = parameters

        def run(
            hidden_tensor, left_tensor, right_tensor, adapters_tensor, output_tensor
        ):
            device = hidden_tensor.device
            tensors = [
                hidden_tensor,
                left_tensor,
                right_tensor,
                adapters_tensor,
                output_tensor,
            ]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_apply_lora(
                    raw_stream(device.index),
                    min(48, tokens),
                    *(tensor.data_ptr() for tensor in tensors),
                    tokens,
                    hidden_width,
                    rank,
                    adapter_count,
                    scaling,
                )
            launch = Launch(
                "apply_lora", (hidden_width, rank), "float32", min(48, tokens)
            )
            if status:
                raise RuntimeError(
                    f"Ascend C apply_lora launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run
