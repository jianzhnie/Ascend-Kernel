"""Re-run paired inference workloads on an archived or current source tree."""

import argparse
import hashlib
import json
import os
import platform
from collections.abc import Iterator
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as functional
from triton.compiler.errors import MLIRCompilationError

from ascendkernel import raw_torch
from ascendkernel import torch_npu as native
from ascendkernel.ascendc.runtime import environment as ascendc_environment
from ascendkernel.core import host
from ascendkernel.tilelang.runtime import environment as tilelang_environment
from ascendkernel.triton.launch_metadata import triton_version
from benchmarks.raw_torch import DTYPES
from benchmarks.torch_npu import measure_pair
from benchmarks.validation.ascendc import candidates as ascendc_candidates
from benchmarks.validation.comparator import compare_tensors
from benchmarks.validation.raw_torch import check_outputs
from benchmarks.validation.raw_torch.examples import Examples
from benchmarks.validation.tilelang import candidates as tilelang_candidates
from benchmarks.validation.timing import measure_latency
from benchmarks.validation.torch_npu import Pair, local_pairs
from benchmarks.validation.triton import candidates as triton_candidates

OPERATORS = ("gemm", "rms_norm", "swiglu")


PROJECTIONS = {
    "decode": (1, 1024, 2048),
    "small": (8, 256, 512),
    "tail": (17, 67, 67),
    "prefill": (256, 512, 512),
    "projection": (512, 1024, 2048),
    "long_k": (512, 2048, 1024),
}
REDUCTIONS = {
    "rms_control": (256, 4096),
    "rms_tail": (129, 4097),
    "rms_wide": (512, 8192),
    "rms_long": (256, 12288),
}
ROUND_TWO = (*PROJECTIONS, *REDUCTIONS)
REDUCTIONS.update(
    {
        "rms_decode": (1, 4096),
        "rms_odd": (257, 4096),
        "rms_left": (256, 4095),
    }
)


ROUND_THREE = (*PROJECTIONS, *REDUCTIONS)
PROJECTIONS.update(
    {
        "micro": (16, 128, 64),
        "decode_long_k": (8, 4096, 512),
        "unaligned_k": (129, 2051, 257),
        "deep_k": (384, 4096, 1024),
        "multi_wave": (768, 2048, 1024),
    }
)


ROUND_FOUR = tuple(PROJECTIONS)
PROJECTIONS.update(
    {
        "decode_tail": (1, 1025, 513),
        "small_tail": (15, 255, 127),
        "row_edge": (33, 129, 65),
        "short_panel": (128, 2047, 256),
        "panel_tail": (384, 2051, 1024),
    }
)


def workloads(examples: Examples, profile: str) -> Iterator[Pair]:
    """Use the same rounded CPU samples for all five implementations."""
    if profile in PROJECTIONS:
        rows, depth, columns = PROJECTIONS[profile]
        states, weight = examples.sample(rows, depth), examples.sample(depth, columns)
        yield Pair(
            examples.case(
                "gemm",
                raw_torch.gemm,
                (states, weight),
                states.double() @ weight.double(),
            ),
            "npu_linear",
            native.gemm,
        )
        return
    if profile in REDUCTIONS:
        rows, width = REDUCTIONS[profile]
        states, weight = examples.sample(rows, width), examples.sample(width)
        reference = functional.rms_norm(
            states.double(), (width,), weight.double(), 1e-6
        )
        yield Pair(
            examples.case("rms_norm", raw_torch.rms_norm, (states, weight), reference),
            "npu_rms_norm",
            native.rms_norm,
        )
        return
    if profile != "large":
        for pair in local_pairs(examples):
            if pair.raw.name in OPERATORS:
                yield pair
                if pair.raw.name == "swiglu":
                    break
        return
    x, w = examples.sample(512, 1024), examples.sample(1024, 2048)
    yield Pair(
        examples.case("gemm", raw_torch.gemm, (x, w), x.double() @ w.double()),
        "npu_linear",
        native.gemm,
    )
    states, weight = examples.sample(1024, 4096), examples.sample(4096)
    rms = functional.rms_norm(states.double(), (4096,), weight.double(), 1e-6)
    yield Pair(
        examples.case("rms_norm", raw_torch.rms_norm, (states, weight), rms),
        "npu_rms_norm",
        native.rms_norm,
    )
    packed = examples.sample(1024, 8192)
    values, gates = packed.double().chunk(2, -1)
    yield Pair(
        examples.case(
            "swiglu", raw_torch.swiglu, (packed,), values * functional.silu(gates)
        ),
        "npu_swiglu",
        native.swiglu,
    )


def check_gemm_host() -> None:
    """Reject accidental measurements of the portable path on an unsupported stack."""
    if host.gemm_host() is None:
        raise RuntimeError("requested GEMM host extension is unavailable")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reference", type=Path, help="Prior JSONL with output tensors alongside"
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--require-gemm-host",
        action="store_true",
        help="Load the optional NPU host extension before warmup or fail",
    )
    parser.add_argument("--dtype", choices=DTYPES, nargs="+")
    parser.add_argument(
        "--profile",
        choices=("boundary", "standard", "large", *PROJECTIONS, *REDUCTIONS),
        nargs="+",
        default=["standard", "boundary", "large"],
    )
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument(
        "--round-two",
        action="store_true",
        help="Measure small projections, long reductions and FP32 weight packing",
    )
    suites.add_argument(
        "--round-three",
        action="store_true",
        help="Include single and odd row counts at 4096 and the 4095 boundary",
    )
    suites.add_argument(
        "--round-four",
        action="store_true",
        help="Measure GEMM across K tails, long reductions and multiple Cube waves",
    )
    suites.add_argument(
        "--round-five",
        action="store_true",
        help="Compare GEMM decode, small matrices, partial panels and long K",
    )
    options = parser.parse_args()
    if options.round_two:
        options.profile = ROUND_TWO
    elif options.round_three:
        options.profile = ROUND_THREE
    elif options.round_four:
        options.profile = ROUND_FOUR
    elif options.round_five:
        options.profile = tuple(PROJECTIONS)
    if options.warmup < 1 or options.iterations < 3:
        parser.error("require warmup and at least three measurements")
    if options.reference and options.reference.resolve() == options.output.resolve():
        parser.error("use distinct output and reference paths")
    device = torch.device("npu", 0)
    torch.npu.set_device(device)
    if options.require_gemm_host:
        check_gemm_host()
    metadata = dict(
        mode="eager",
        require_gemm_host=options.require_gemm_host,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        device_name=torch.npu.get_device_name(0),
        host=platform.node(),
        torch=torch.__version__,
        torch_npu=version("torch_npu"),
        cann=Path(os.environ["ASCEND_HOME_PATH"]).resolve().name,
        seed=options.seed,
        threads=torch.get_num_threads(),
        suite="local",
        rank=0,
        world_size=1,
        triton_ascend=version("triton-ascend"),
        triton_version=triton_version,
        **tilelang_environment(),
        **ascendc_environment(),
    )
    options.output.parent.mkdir(exist_ok=True, parents=True)
    with options.output.open("w") as stream:
        for profile in options.profile:
            for dtype in options.dtype or DTYPES:
                examples = Examples(
                    device=device,
                    dtype=DTYPES[dtype],
                    seed=options.seed,
                    boundary=profile == "boundary",
                )
                triton = triton_candidates(examples.dtype)
                tilelang = tilelang_candidates(examples.dtype)
                ascendc = ascendc_candidates(examples.dtype)
                for pair in workloads(examples, profile):
                    name = pair.raw.name
                    measure = partial(
                        measure_pair,
                        pair,
                        options.warmup,
                        options.iterations,
                        tilelang_candidate=tilelang[name],
                        ascendc_candidate=ascendc[name],
                    )
                    try:
                        result = measure(triton_candidate=triton[name])
                    except MLIRCompilationError as error:
                        if (
                            options.reference
                            or options.round_three
                            or profile != "rms_long"
                            or "ub overflow" not in str(error)
                        ):
                            raise
                        result = measure(allow_missing_triton=True)
                        result["triton_unavailable"] = "ub overflow"
                    tensors = pair.raw.inputs
                    torch.npu.synchronize(device)
                    signatures = [
                        hashlib.sha256(
                            x.cpu().contiguous().view(torch.uint8).numpy()
                        ).hexdigest()
                        for x in tensors
                    ]
                    prefix = f".{profile}.{dtype}.{name}.pt"
                    outputs = {}
                    for label, operation in (
                        ("triton", triton[name][1]),
                        ("tilelang", tilelang[name]),
                        ("ascendc", ascendc[name]),
                    ):
                        if label not in result:
                            continue
                        current = operation(*tensors)
                        torch.npu.synchronize(device)
                        outputs[label] = current.cpu()
                    if (
                        (
                            options.round_two
                            or options.round_three
                            or options.round_four
                            or options.round_five
                        )
                        and name == "gemm"
                        and dtype == "float32"
                    ):
                        left, weight = tensors
                        pack = partial(torch.Tensor.contiguous, weight.mT)
                        result["pack_nk"] = asdict(
                            measure_latency(
                                pack, device.type, options.warmup, options.iterations
                            )
                        )
                        packed_weight = pack().mT
                        for label, implementation in (
                            ("tilelang", tilelang[name]),
                            ("ascendc", ascendc[name]),
                        ):
                            projection = partial(implementation, left, packed_weight)
                            metrics = check_outputs(
                                replace(pair.raw, operation=projection)
                            )
                            result[label]["prepared_nk"] = {
                                "latency": asdict(
                                    measure_latency(
                                        projection,
                                        device.type,
                                        options.warmup,
                                        options.iterations,
                                    )
                                ),
                                "stride": list(packed_weight.stride()),
                                "accuracy": asdict(metrics[0]),
                            }
                    if options.reference:
                        old = torch.load(
                            options.reference.with_suffix(prefix),
                            map_location="cpu",
                            weights_only=True,
                        )
                        for label, value in outputs.items():
                            if (
                                not options.round_three
                                and label == "triton"
                                and label not in old
                                and profile == "rms_long"
                            ):
                                continue
                            result[label]["vs_before"] = asdict(
                                compare_tensors(value, old[label])
                            )
                    else:
                        torch.save(outputs, options.output.with_suffix(prefix))
                    print(
                        json.dumps(
                            {
                                **metadata,
                                "input_hashes": signatures,
                                "profile": profile,
                                "dtype": dtype,
                                **result,
                            }
                        ),
                        file=stream,
                        flush=True,
                    )


if __name__ == "__main__":
    main()
