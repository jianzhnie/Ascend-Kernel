"""Vector arithmetic, activation gradients, index moves and optimizer updates."""

from __future__ import annotations

from ascendkernel.core.runtime import Program, packed_rows, torch, validate


def padded(states: torch.Tensor) -> torch.Tensor:
    flat = states.flatten().float().contiguous()
    extra = -flat.numel() % 4096
    return torch.nn.functional.pad(flat, (0, extra)) if extra else flat


def combine(
    program: Program,
    first: torch.Tensor,
    second: torch.Tensor,
    third: torch.Tensor,
    fourth: torch.Tensor,
) -> torch.Tensor:
    """Compute a pair of weighted terms in FP32 after broadcasting the inputs."""
    validate(first, second, third, fourth)
    operands = torch.broadcast_tensors(first, second, third, fourth)
    buffers = [padded(t) for t in operands]
    result = torch.empty_like(buffers[0])
    program("combine")(*buffers, result)
    return result[: operands[0].numel()].view(operands[0].shape)


def point(program: Program, states: torch.Tensor, kind: str) -> torch.Tensor:
    if kind in ("swiglu", "geglu"):
        values, gates = states.chunk(2, -1)
        if kind == "geglu":
            x = gates.float()
            weighted = x * values.float() * 0.5
            return combine(
                program,
                weighted,
                torch.erf(x * 0.7071067811865476),
                weighted,
                torch.ones_like(weighted),
            )
        x = padded(gates)
        y = padded(values)
    else:
        values = states
        x = padded(states)
        y = x
    result = torch.empty_like(x)
    program("point", kind)(x, y, result)
    return result[: values.numel()].reshape(values.shape)


def swiglu_backward(
    program: Program, states: torch.Tensor, gradient: torch.Tensor
) -> torch.Tensor:
    """Gradient of [value,gate] SwiGLU, using a vector sigmoid."""
    validate(states, gradient)
    values, gates = states.float().chunk(2, -1)
    if gradient.shape != values.shape or gates.shape != values.shape:
        raise ValueError("expected a packed activation and half-width gradient")
    probability = point(program, gates, "sigmoid")
    weighted = gradient.float() * probability
    return torch.cat(
        (weighted * gates, weighted * values * (1 + gates * (1 - probability))), -1
    ).to(states.dtype)


if torch is not None:

    class Activation(torch.autograd.Function):
        @staticmethod
        def forward(context, program, states, kind):
            context.program = program
            context.save_for_backward(states)
            context.kind = kind
            return point(program, states, kind).to(states.dtype)

        @staticmethod
        def backward(context, gradient):
            (states,) = context.saved_tensors
            if context.kind == "swiglu":
                return None, swiglu_backward(context.program, states, gradient), None
            x = states.float()
            if context.kind == "geglu":
                values, x = x.chunk(2, -1)
                cdf = 0.5 * (1 + torch.erf(x * 0.7071067811865476))
                derivative = cdf + x * torch.exp(-0.5 * x.square()) * 0.3989422804014327
                return (
                    None,
                    torch.cat(
                        (gradient * x * cdf, gradient * values * derivative), -1
                    ).to(states.dtype),
                    None,
                )
            if context.kind == "gelu_tanh":
                probability = point(
                    context.program,
                    1.595769121605731 * (x + 0.044715 * x**3),
                    "sigmoid",
                )
                slope = 1.595769121605731 * (1 + 0.134145 * x.square())
            else:
                probability = point(context.program, x, "sigmoid")
                slope = 1.0
            derivative = probability * (1 + x * (1 - probability) * slope)
            return None, (gradient * derivative).to(states.dtype), None


def activation(program: Program, states: torch.Tensor, kind: str) -> torch.Tensor:
    """Apply SiLU, tanh GELU or packed [value,gate] GLU in the NPU input dtype."""
    validate(states)
    if kind not in ("silu", "swiglu", "gelu_tanh", "geglu") or (
        kind in ("swiglu", "geglu") and states.size(-1) % 2
    ):
        raise ValueError("expected a supported activation and even gate width")
    if (
        kind == "swiglu"
        and states.is_contiguous()
        and states.size(-1) <= 8192
        and not (torch.is_grad_enabled() and states.requires_grad)
    ):
        return packed_rows(program, states)
    return Activation.apply(program, states, kind)


def transpose_copy(program: Program, states: torch.Tensor) -> torch.Tensor:
    """Transpose any dense NPU matrix into a fresh contiguous matrix."""
    validate(states)
    if states.ndim != 2:
        raise ValueError("expected matrix")
    rows, columns = states.shape
    values = torch.nn.functional.pad(
        states.float(), (0, -columns % 32, 0, -rows % 64)
    ).contiguous()
    output = values.new_empty(values.size(1), values.size(0))
    program("transpose")(values, output)
    return output[:columns, :rows].to(states.dtype).contiguous()


def index_rows(
    program: Program,
    states: torch.Tensor,
    indices: torch.Tensor,
    updates: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather or update a copy at unique valid int32-addressable row indices."""
    validate(states)
    if (
        states.ndim != 2
        or indices.dtype != torch.long
        or indices.device != states.device
        or not indices.numel()
    ):
        raise ValueError(
            "expected [rows,width] states and int64 indices on the same NPU"
        )
    width = states.size(1)
    extra = -width % 32
    if updates is not None:
        validate(states, updates)
        if updates.shape != (indices.numel(), width):
            raise ValueError("expected one update row per index")
        source = updates
        result = torch.nn.functional.pad(states.float(), (0, extra)).contiguous()
    else:
        source = states
        result = states.new_zeros((indices.numel(), width + extra), dtype=torch.float32)
    source = torch.nn.functional.pad(source.float(), (0, extra)).contiguous()
    program("index", updates is not None)(
        source, indices.flatten().int().contiguous(), result
    )
    return result[:, :width].to(states.dtype).contiguous()


def scatter(
    program: Program, states: torch.Tensor, indices: torch.Tensor, updates: torch.Tensor
) -> torch.Tensor:
    """Copy cache slots or a matrix permutation without modifying the source."""
    validate(states, updates)
    if states.ndim == 2:
        if indices.shape != states.shape or states.shape != updates.shape:
            raise ValueError("expected matching matrix indices")
        if torch.equal(indices, indices[:, :1].expand_as(indices)):
            return index_rows(program, states, indices[:, 0], updates)
        columns = torch.arange(states.size(1), device=states.device)
        flat = indices * states.size(1) + columns
        return index_rows(
            program, states.reshape(-1, 1), flat, updates.reshape(-1, 1)
        ).view_as(states)
    if states.ndim < 3 or updates.shape != (*indices.shape, *states.shape[2:]):
        raise ValueError("expected [pages,size,...] cache and matching updates")
    matrix = states.reshape(states.size(0) * states.size(1), -1)
    return index_rows(
        program, matrix, indices, updates.reshape(-1, matrix.size(1))
    ).view_as(states)


def adamw(
    program: Program,
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    step: int,
    learning_rate: float,
    decay: float,
) -> tuple[torch.Tensor, ...]:
    """One non-mutating update with FP32 moments, betas 0.9/0.999 and epsilon 1e-8."""
    validate(parameter, gradient)
    if (
        step < 1
        or min(learning_rate, decay) < 0
        or gradient.shape != parameter.shape
        or any(
            t.shape != parameter.shape
            or t.device != parameter.device
            or t.dtype != torch.float32
            for t in (first, second)
        )
    ):
        raise ValueError("invalid AdamW parameters or FP32 moments")
    inputs = [padded(t) for t in (parameter, gradient, first, second)]
    outputs = [torch.empty_like(inputs[0]) for _ in range(3)]
    program("adam", step, learning_rate, decay)(*inputs, *outputs)
    value, mean, variance = [t[: parameter.numel()].view_as(parameter) for t in outputs]
    return value.to(parameter.dtype), mean, variance
