"""Ascend tensor IR factories with concrete buffer annotations."""

from functools import cache

from ascendkernel.tilelang.runtime import Program, backend


@cache
def cube_program(dtype: str) -> Program:
    _, T = backend()
    batches = T.symbolic("batches")
    rows = T.symbolic("rows")
    columns = T.symbolic("columns")
    features = T.symbolic("features")
    tile = 64
    depth = 32
    row_tiles = rows // tile
    column_tiles = columns // tile

    # A3 requires the transposed right panel for full-precision Cube inputs.
    transpose = dtype in ("float32", "int8")
    accumulator_dtype = "int32" if dtype == "int8" else "float32"
    weight_shape = (
        (batches, columns, features) if transpose else (batches, features, columns)
    )
    panel_shape = (tile, depth) if transpose else (depth, tile)

    @T.prim_func
    def product(
        left: T.Tensor((batches, rows, features), dtype),
        right: T.Tensor(weight_shape, dtype),
        result: T.Tensor((batches, rows, columns), accumulator_dtype),
    ):
        with T.Kernel(batches * row_tiles * column_tiles, is_npu=True) as (block, _):
            batch = block // (row_tiles * column_tiles)
            row = block // column_tiles % row_tiles * tile
            column = block % column_tiles * tile
            panel = T.alloc_L1((tile, depth), dtype)
            weights = T.alloc_L1(panel_shape, dtype)
            accumulator = T.alloc_L0C((tile, tile), accumulator_dtype)
            for i in T.serial(features // depth):
                T.copy(left[batch, row, i * depth], panel)
                if transpose:
                    T.copy(right[batch, column, i * depth], weights)
                else:
                    T.copy(right[batch, i * depth, column], weights)
                T.gemm_v0(
                    panel, weights, accumulator, transpose_B=transpose, init=(i == 0)
                )
            T.copy(accumulator, result[batch, row, column])

    return Program(product, "cube_product", (tile, tile, depth), dtype)


@cache
def row_program(operation: str, width: int, valid: int, epsilon: float) -> Program:
    _, T = backend()
    rows = T.symbolic("rows")
    group = min(16, max(1, 4096 // width))
    normalize = operation == "rms_norm"
    probabilities = operation == "softmax"
    sum_rows = operation == "sum"
    output_width = width

    @T.prim_func
    def reduce_rows(
        states: T.Tensor((rows, width), "float32"),
        weights: T.Tensor((1, width), "float32"),
        result: T.Tensor((rows, output_width), "float32"),
    ):
        with T.Kernel(rows // (group * 2), is_npu=True) as (core, vector):
            offset = (core * 2 + vector) * group
            x = T.alloc_ub((group, width), "float32")
            scratch = T.alloc_ub((group, width), "float32")
            factors = T.alloc_ub((group, width), "float32")
            scales = T.alloc_ub((group, 1), "float32")
            T.copy(states[offset, 0], x)
            if normalize:
                weight = T.alloc_ub((1, width), "float32")
                T.copy(weights[0, 0], weight)
                T.tile.mul(scratch, x, x)
                T.reduce_sum(scratch, scales, dim=-1)
                T.tile.mul(scales, scales, T.cast(1.0 / valid, "float32"))
                T.tile.add(scales, scales, T.cast(epsilon, "float32"))
                T.tile.sqrt(scales, scales)
                T.tile.broadcast(factors, scales)
                T.tile.div(scratch, x, factors)
                T.tile.broadcast(factors, weight, axis=0)
                T.tile.mul(x, scratch, factors)
                T.copy(x, result[offset, 0])
            elif probabilities:
                T.reduce_max(x, scales, dim=-1)
                T.tile.broadcast(factors, scales)
                T.tile.sub(x, x, factors)
                T.tile.exp(scratch, x)
                T.reduce_sum(scratch, scales, dim=-1)
                T.tile.broadcast(factors, scales)
                T.tile.div(x, scratch, factors)
                T.copy(x, result[offset, 0])
            elif sum_rows:
                T.reduce_sum(x, scales, dim=-1)
                T.tile.broadcast(factors, scales)
                T.copy(factors, result[offset, 0])
            else:
                T.tile.abs(scratch, x)
                T.reduce_max(scratch, scales, dim=-1)
                T.tile.broadcast(factors, scales)
                T.copy(factors, result[offset, 0])

    return Program(reduce_rows, operation, (group, width))


@cache
def point_program(kind: str) -> Program:
    _, T = backend()
    count = T.symbolic("count")
    tile = 2048
    gated = kind == "swiglu"
    tanh = kind == "gelu_tanh"
    sigmoid = kind == "sigmoid"

    @T.prim_func
    def pointwise(
        first: T.Tensor((count,), "float32"),
        second: T.Tensor((count,), "float32"),
        result: T.Tensor((count,), "float32"),
    ):
        with T.Kernel(count // (tile * 2), is_npu=True) as (core, vector):
            start = (core * 2 + vector) * tile
            x = T.alloc_ub((tile,), "float32")
            y = T.alloc_ub((tile,), "float32")
            denominator = T.alloc_ub((tile,), "float32")
            T.copy(first[start], x)
            if tanh:
                T.tile.mul(y, x, x)
                T.tile.mul(y, y, 0.044715)
                T.tile.add(y, y, 1.0)
                T.tile.mul(y, y, x)
                T.tile.mul(denominator, y, -1.595769121605731)
            else:
                T.tile.mul(denominator, x, -1.0)
            T.tile.exp(denominator, denominator)
            T.tile.add(denominator, denominator, 1.0)
            if sigmoid:
                T.tile.fill(x, 1.0)
            T.tile.div(y, x, denominator)
            if gated:
                T.copy(second[start], x)
                T.tile.mul(y, x, y)
            T.copy(y, result[start])

    return Program(pointwise, kind, (tile,))


@cache
def transpose_program() -> Program:
    _, T = backend()
    rows = T.symbolic("rows")
    columns = T.symbolic("columns")
    block = 32

    @T.prim_func
    def transpose(
        states: T.Tensor((rows, columns), "float32"),
        result: T.Tensor((columns, rows), "float32"),
    ):
        with T.Kernel((rows // block) * (columns // block) // 2, is_npu=True) as (
            core,
            vector,
        ):
            row = (core * 2 + vector) // (columns // block) * block
            column = (core * 2 + vector) % (columns // block) * block
            x = T.alloc_ub((block, block), "float32")
            y = T.alloc_ub((block, block), "float32")
            T.copy(states[row, column], x)
            T.tile.transpose(y, x)
            T.copy(y, result[column, row])

    return Program(transpose, "transpose", (block, block))


@cache
def index_program(scatter: bool) -> Program:
    _, T = backend()
    rows = T.symbolic("rows")
    slots = T.symbolic("slots")
    width = T.symbolic("width")
    block = 32
    count = rows if scatter else slots

    @T.prim_func
    def indexed_copy(
        states: T.Tensor((rows, width), "float32"),
        indices: T.Tensor((count,), "int32"),
        result: T.Tensor((slots, width), "float32"),
    ):
        with T.Kernel(T.ceildiv(count, 2), is_npu=True) as (core, vector):
            row = core * 2 + vector
            values = T.alloc_ub((block,), "float32")
            if row < count:
                target = indices[row]
                for i in T.serial(width // block):
                    if scatter:
                        if target >= 0 and target < slots:
                            T.copy(states[row, i * block], values)
                            T.copy(values, result[target, i * block])
                    else:
                        if target >= 0 and target < rows:
                            T.copy(states[target, i * block], values)
                            T.copy(values, result[row, i * block])

    return Program(indexed_copy, "scatter_rows" if scatter else "gather_rows", (block,))


@cache
def combine_program() -> Program:
    _, T = backend()
    count = T.symbolic("count")
    tile = 2048

    @T.prim_func
    def combine(
        first: T.Tensor((count,), "float32"),
        second: T.Tensor((count,), "float32"),
        third: T.Tensor((count,), "float32"),
        fourth: T.Tensor((count,), "float32"),
        result: T.Tensor((count,), "float32"),
    ):
        with T.Kernel(count // (2 * tile), is_npu=True) as (core, vector):
            start = (core * 2 + vector) * tile
            x = T.alloc_ub((tile,), "float32")
            y = T.alloc_ub((tile,), "float32")
            u = T.alloc_ub((tile,), "float32")
            v = T.alloc_ub((tile,), "float32")
            T.copy(first[start], x)
            T.copy(second[start], y)
            T.copy(third[start], u)
            T.copy(fourth[start], v)
            T.tile.mul(x, x, y)
            T.tile.mul(u, u, v)
            T.tile.add(y, x, u)
            T.copy(y, result[start])

    return Program(combine, "weighted_pair", (tile,))


@cache
def adam_program(step: int, rate: float, decay: float) -> Program:
    _, T = backend()
    count = T.symbolic("count")
    tile = 2048
    scale = rate / (1 - 0.9**step)
    variance_scale = 1 / (1 - 0.999**step)

    @T.prim_func
    def update(
        parameter: T.Tensor((count,), "float32"),
        gradient: T.Tensor((count,), "float32"),
        first: T.Tensor((count,), "float32"),
        second: T.Tensor((count,), "float32"),
        new_parameter: T.Tensor((count,), "float32"),
        new_first: T.Tensor((count,), "float32"),
        new_second: T.Tensor((count,), "float32"),
    ):
        with T.Kernel(count // (2 * tile), is_npu=True) as (core, vector):
            start = (core * 2 + vector) * tile
            x = T.alloc_ub((tile,), "float32")
            g = T.alloc_ub((tile,), "float32")
            m = T.alloc_ub((tile,), "float32")
            v = T.alloc_ub((tile,), "float32")
            work = T.alloc_ub((tile,), "float32")
            T.copy(parameter[start], x)
            T.copy(gradient[start], g)
            T.copy(first[start], m)
            T.copy(second[start], v)
            T.tile.mul(work, g, 0.1)
            T.tile.mul(m, m, 0.9)
            T.tile.add(m, m, work)
            T.copy(m, new_first[start])
            T.tile.mul(work, g, g)
            T.tile.mul(work, work, 0.001)
            T.tile.mul(v, v, 0.999)
            T.tile.add(v, v, work)
            T.copy(v, new_second[start])
            T.tile.mul(work, v, variance_scale)
            T.tile.sqrt(work, work)
            T.tile.add(work, work, 1e-8)
            T.tile.div(g, m, work)
            T.tile.mul(g, g, scale)
            T.tile.mul(x, x, 1.0 - rate * decay)
            T.tile.sub(work, x, g)
            T.copy(work, new_parameter[start])

    return Program(update, "adamw", (tile,))
