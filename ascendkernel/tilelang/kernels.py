"""Ascend tensor IR factories with concrete buffer annotations."""

from functools import cache

from ascendkernel.tilelang.runtime import Program, backend


@cache
def cube_program(dtype: str, large: bool, wide: bool) -> Program:
    _, T = backend()
    batches = T.symbolic("batches")
    rows = T.symbolic("rows")
    columns = T.symbolic("columns")
    features = T.symbolic("features")
    tile, depth = (128, 64) if large else (64, 32)
    row_tiles = rows // tile
    column_tiles = columns // tile

    # A3 requires the transposed right panel for full-precision Cube inputs.
    transpose = wide or dtype in ("float32", "int8")
    accumulator_dtype = "int32" if dtype == "int8" else "float32"
    result_dtype = accumulator_dtype if dtype == "int8" else dtype
    weight_shape = (
        (batches, columns, features) if transpose else (batches, features, columns)
    )
    panel_shape = (tile, depth) if transpose else (depth, tile)

    @T.prim_func
    def product(
        left: T.Tensor((batches, rows, features), dtype),
        right: T.Tensor(weight_shape, dtype),
        result: T.Tensor((batches, rows, columns), result_dtype),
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


@cache
def packed_program(kind: str, dtype: str, valid: int, epsilon: float) -> Program:
    """Keep the packed gate and the RMS statistic on chip through final rounding."""
    if kind == "rms_norm" and valid > 4096:
        return wide_rms_program(dtype, valid, epsilon)
    _, T = backend()
    rows = T.symbolic("rows")
    width = (valid + 63) // 64 * 64
    group = min(8, 4096 // width)
    gated = kind == "swiglu"
    stride = width * (2 if gated else 1)
    elements = group * width
    low_precision = dtype != "float32"

    @T.prim_func
    def compute(
        states: T.Tensor((rows, stride), dtype),
        weights: T.Tensor((width,), dtype),
        result: T.Tensor((rows, width), dtype),
    ):
        with T.Kernel(T.ceildiv(rows, 2 * group), is_npu=True) as (core, vector):
            start = (2 * core + vector) * group
            values = T.alloc_ub((group, width), "float32")
            gates = T.alloc_ub((group, width), "float32")
            work = T.alloc_ub((group, width), "float32")
            if start < rows:
                if low_precision:
                    packed = T.alloc_ub((group, width), dtype)
                    T.copy(states[start, 0], packed)
                    T.tile.cast(values, packed, "CAST_NONE", elements)
                else:
                    T.copy(states[start, 0], values)
                if gated:
                    if low_precision:
                        gate_input = T.alloc_ub((group, width), dtype)
                        T.copy(states[start, width], gate_input)
                        T.tile.cast(gates, gate_input, "CAST_NONE", elements)
                    else:
                        T.copy(states[start, width], gates)
                    T.tile.mul(work, gates, -1.0)
                    T.tile.exp(work, work)
                    T.tile.add(work, work, 1.0)
                    T.tile.div(gates, gates, work)
                    T.tile.mul(values, values, gates)
                else:
                    scale = T.alloc_ub((group, 1), "float32")
                    factor = T.alloc_ub((1, width), "float32")
                    if low_precision:
                        weight_input = T.alloc_ub((1, width), dtype)
                        T.copy(weights[0], weight_input)
                        T.tile.cast(factor, weight_input, "CAST_NONE", width)
                    else:
                        T.copy(weights[0], factor)
                    T.tile.mul(work, values, values)
                    T.reduce_sum(work, scale, dim=-1)
                    T.tile.mul(scale, scale, T.cast(1.0 / valid, "float32"))
                    T.tile.add(scale, scale, T.cast(epsilon, "float32"))
                    T.tile.sqrt(scale, scale)
                    T.tile.broadcast(work, scale)
                    T.tile.div(gates, values, work)
                    if group == 1:
                        T.tile.mul(values, gates, factor)
                    else:
                        T.tile.broadcast(work, factor, axis=0)
                        T.tile.mul(values, gates, work)
                if low_precision:
                    output = T.alloc_ub((group, width), dtype)
                    T.tile.cast(output, values, "CAST_RINT", elements)
                    T.copy(output, result[start, 0])
                else:
                    T.copy(values, result[start, 0])

    return Program(compute, "packed_" + kind, (group, width), dtype)


@cache
def projection_program(
    dtype: str,
    tile_rows: int,
    transpose: bool,
    step: int,
    pipelined: bool,
    has_tail: bool,
) -> Program:
    """Let the 2D copy lowering bound tail transfers in the original ND matrices."""
    _, T = backend()
    rows = T.symbolic("rows")
    columns = T.symbolic("columns")
    depth = T.symbolic("depth")
    tile_columns = 64 if tile_rows == 16 else tile_rows
    stages = 2 if pipelined else 0
    panels = depth // step if has_tail else T.ceildiv(depth, step)
    # Both operand slots must fit in their own 64 KiB L0 buffer.
    operand_depth = min(step, 64 if dtype == "float32" else 128)
    column_tiles = T.ceildiv(columns, tile_columns)
    right_shape = (columns, depth) if transpose else (depth, columns)
    panel_shape = (tile_columns, step) if transpose else (step, tile_columns)

    @T.prim_func
    def projection(
        left: T.Tensor((rows, depth), dtype),
        right: T.Tensor(right_shape, dtype),
        result: T.Tensor((rows, columns), dtype),
    ):
        with T.Kernel(T.ceildiv(rows, tile_rows) * column_tiles, is_npu=True) as (
            block,
            _,
        ):
            row = block // column_tiles * tile_rows
            column = block % column_tiles * tile_columns
            panel = T.alloc_L1((tile_rows, step), dtype)
            weights = T.alloc_L1(panel_shape, dtype)
            accumulator = T.alloc_L0C((tile_rows, tile_columns), "float32")
            for i in T.Pipelined(panels, num_stages=stages):
                T.copy(left[row, i * step], panel)
                if transpose:
                    T.copy(right[column, i * step], weights)
                else:
                    T.copy(right[i * step, column], weights)
                T.gemm_v0(
                    panel,
                    weights,
                    accumulator,
                    transpose_B=transpose,
                    init=(i == 0),
                    kL0Size=operand_depth,
                )
            if has_tail:
                # The lowering only clears a partial tile at offset zero.
                last_left = T.alloc_L1((tile_rows, step), dtype)
                last_right = T.alloc_L1(panel_shape, dtype)
                T.copy(left[row, panels * step], last_left)
                if transpose:
                    T.copy(right[column, panels * step], last_right)
                else:
                    T.copy(right[panels * step, column], last_right)
                T.gemm_v0(
                    last_left,
                    last_right,
                    accumulator,
                    transpose_B=transpose,
                    init=False,
                    kL0Size=operand_depth,
                )
            T.copy(accumulator, result[row, column])

    return Program(
        projection,
        "cube_product",
        (tile_rows, tile_columns, step),
        dtype,
        direct_float=dtype == "float32" and not transpose,
    )


@cache
def wide_rms_program(dtype: str, valid: int, epsilon: float) -> Program:
    """Accumulate aligned strips in UB, then rescale using the unpadded width."""
    _, T = backend()
    rows = T.symbolic("rows")
    chunks = (valid + 4095) // 4096
    strip = (valid + 64 * chunks - 1) // (64 * chunks) * 64
    width = strip * chunks
    convert = dtype != "float32"

    @T.prim_func
    def normalize(
        states: T.Tensor((rows, width), dtype),
        weight: T.Tensor((width,), dtype),
        result: T.Tensor((rows, width), dtype),
    ):
        with T.Kernel(rows // 2, is_npu=True) as (core, vector):
            row = 2 * core + vector
            sums = T.alloc_ub((1, strip), "float32")
            values = T.alloc_ub((1, strip), "float32")
            factors = T.alloc_ub((1, strip), "float32")
            root = T.alloc_ub((1, 1), "float32")
            T.tile.fill(sums, 0.0)
            for i in T.serial(chunks):
                if convert:
                    source = T.alloc_ub((1, strip), dtype)
                    T.copy(states[row, i * strip], source)
                    T.tile.cast(values, source, "CAST_NONE", strip)
                else:
                    T.copy(states[row, i * strip], values)
                T.tile.mul(values, values, values)
                T.tile.add(sums, sums, values)
            T.reduce_sum(sums, root, dim=-1)
            T.tile.mul(root, root, T.cast(1.0 / valid, "float32"))
            T.tile.add(root, root, T.cast(epsilon, "float32"))
            T.tile.sqrt(root, root)
            T.tile.broadcast(sums, root)
            for i in T.serial(chunks):
                if convert:
                    inputs = T.alloc_ub((1, strip), dtype)
                    scales = T.alloc_ub((1, strip), dtype)
                    T.copy(states[row, i * strip], inputs)
                    T.copy(weight[i * strip], scales)
                    T.tile.cast(values, inputs, "CAST_NONE", strip)
                    T.tile.cast(factors, scales, "CAST_NONE", strip)
                else:
                    T.copy(states[row, i * strip], values)
                    T.copy(weight[i * strip], factors)
                T.tile.div(values, values, sums)
                T.tile.mul(values, values, factors)
                if convert:
                    output = T.alloc_ub((1, strip), dtype)
                    T.tile.cast(output, values, "CAST_RINT", strip)
                    T.copy(output, result[row, i * strip])
                else:
                    T.copy(values, result[row, i * strip])

    return Program(normalize, "wide_rms_norm", (1, strip, chunks), dtype)
