"""Quantization and fused math launch dispatch."""

from __future__ import annotations


def math_program(name, parameters, lib):
    from ascendkernel.ascendc.runtime import Launch, recording
    from ascendkernel.core.runtime import device_guard, raw_stream

    if name == "solve_lower_triangular":
        batch, dimension, rhs_width = parameters

        def run(coefficients_tensor, rhs_tensor, output_tensor):
            device = coefficients_tensor.device
            tensors = [coefficients_tensor, rhs_tensor, output_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_solve_lower_triangular(
                    raw_stream(device.index),
                    min(48, batch),
                    *(tensor.data_ptr() for tensor in tensors),
                    batch,
                    dimension,
                    rhs_width,
                )
            launch = Launch(
                "solve_lower_triangular",
                (dimension, rhs_width),
                "float32",
                min(48, batch),
            )
            if status:
                raise RuntimeError(
                    "Ascend C solve_lower_triangular launch failed with ACL error "
                    f"{status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "quantize_rows":
        rows, width, mode = parameters

        def run(input_tensor, quantized_tensor, scale_tensor):
            device = input_tensor.device
            tensors = [input_tensor, quantized_tensor, scale_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_quantize_rows(
                    raw_stream(device.index),
                    min(48, rows),
                    *(tensor.data_ptr() for tensor in tensors),
                    rows,
                    width,
                    mode,
                )
            launch = Launch("quantize_rows", (width,), "float32", min(48, rows))
            if status:
                raise RuntimeError(
                    f"Ascend C quantize_rows launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "fused_add_rms_norm":
        rows, width, epsilon = parameters

        def run(
            input_tensor, residual_tensor, weight_tensor, output_tensor, sum_tensor
        ):
            device = input_tensor.device
            tensors = [
                input_tensor,
                residual_tensor,
                weight_tensor,
                output_tensor,
                sum_tensor,
            ]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_fused_add_rms_norm(
                    raw_stream(device.index),
                    min(48, rows),
                    *(tensor.data_ptr() for tensor in tensors),
                    rows,
                    width,
                    epsilon,
                )
            launch = Launch("fused_add_rms_norm", (width,), "float32", min(48, rows))
            if status:
                raise RuntimeError(
                    f"Ascend C fused_add_rms_norm launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run

    if name == "gated_rms_norm":
        rows, width, epsilon = parameters

        def run(input_tensor, gate_tensor, weight_tensor, output_tensor):
            device = input_tensor.device
            tensors = [input_tensor, gate_tensor, weight_tensor, output_tensor]
            if device.type != "npu" or any(
                tensor.device != device
                or not tensor.is_contiguous()
                or not 0 < tensor.numel() < 2**32
                for tensor in tensors
            ):
                raise ValueError("expected contiguous tensors on one NPU")
            with device_guard(device):
                status = lib.launch_gated_rms_norm(
                    raw_stream(device.index),
                    min(48, rows),
                    *(tensor.data_ptr() for tensor in tensors),
                    rows,
                    width,
                    epsilon,
                )
            launch = Launch("gated_rms_norm", (width,), "float32", min(48, rows))
            if status:
                raise RuntimeError(
                    f"Ascend C gated_rms_norm launch failed with ACL error {status}"
                )
            if recording.get() is not None:
                recording.get().append(launch)

        return run
