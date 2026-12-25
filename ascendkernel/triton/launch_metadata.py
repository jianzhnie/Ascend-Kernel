"""Capture actual Triton specialization parameters outside the timed region."""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial

from triton import __version__ as triton_version
from triton.runtime.jit import JITFunction

from ascendkernel.triton import (
    activation,
    attention,
    attention_backward,
    llm_decode,
    llm_quantization,
    llm_routing,
    llm_vector,
    loss,
    matmul,
    mhc,
    normalization,
    optimizer,
    regularization,
    rope,
    sparse_attention,
)

__all__ = ["capture_launches", "triton_version"]


@contextmanager
def capture_launches() -> Iterator[list[dict]]:
    """Record constants during a single-threaded correctness call, then detach."""

    launches = []
    attached = []

    def record(kernel, *arguments, **options):
        bound = dict(zip(kernel.arg_names, arguments, strict=False))
        bound.update(options)
        constants = {
            name: bound[name]
            for index in kernel.constexprs
            if (name := kernel.arg_names[index]) in bound
        }
        launches.append({"kernel": kernel.__name__, "constants": constants})

    modules = (
        activation,
        attention,
        attention_backward,
        llm_decode,
        llm_quantization,
        llm_routing,
        llm_vector,
        loss,
        matmul,
        mhc,
        normalization,
        optimizer,
        regularization,
        rope,
        sparse_attention,
    )
    try:
        for module in modules:
            for kernel in vars(module).values():
                if (
                    isinstance(kernel, JITFunction)
                    and kernel.__module__ == module.__name__
                ):
                    hook = partial(record, kernel)
                    kernel.add_pre_run_hook(hook)
                    attached.append((kernel, hook))
        yield launches
    finally:
        for kernel, hook in attached:
            kernel.pre_run_hooks.remove(hook)
