import math
import random
from functools import partial
from statistics import median
from time import perf_counter_ns

from spmv_codegen import DOUBLE, SIZE, compile_kernel, generate_source


def generate_matrix(spec):
    rng = random.Random(spec.seed)
    offsets, columns, values = [0], [], []
    for _ in range(spec.rows):
        columns.extend(sorted(rng.sample(range(spec.rows), spec.entries_per_row)))
        values.extend(rng.uniform(-1, 1) for _ in range(spec.entries_per_row))
        offsets.append(len(values))
    vector = [rng.uniform(-1, 1) for _ in range(spec.rows)]
    return offsets, columns, values, vector


def prepare(offsets, columns, values, vector):
    rows = len(offsets) - 1
    expected = [
        math.fsum(values[k] * vector[columns[k]] for k in range(start, end))
        for start, end in zip(offsets, offsets[1:])
    ]
    output = (DOUBLE * rows)()
    args = (rows, len(vector), len(values), (SIZE * len(offsets))(*offsets),
            (SIZE * len(columns))(*columns), (DOUBLE * len(values))(*values),
            (DOUBLE * len(vector))(*vector), output)
    return args, expected


def verify(kernel, cases):
    errors = []
    for args, expected in cases:
        output = args[-1]
        for i in range(len(output)):
            output[i] = math.nan
        kernel(*args)
        error = math.dist(output, expected) / max(math.hypot(*expected), 1e-15)
        if not math.isfinite(error) or error > 1e-12:
            raise ValueError(f"SpMV verification failed: relative L2 = {error}")
        errors.append(error)
    return max(errors)


def benchmark(kernels, args, task):
    calls = {width: partial(kernel, *args) for width, kernel in kernels.items()}
    samples = {width: [] for width in calls}
    order = list(calls)
    # Calibrate once so every implementation processes the same batch size.
    batch = 1
    while batch < 4096:
        start = perf_counter_ns()
        for _ in range(batch):
            calls[1]()
        if perf_counter_ns() - start >= 2_000_000:
            break
        batch *= 2
    for iteration in range(task.warmup + task.measured):
        for width in order:
            call = calls[width]
            start = perf_counter_ns()
            for _ in range(batch):
                call()
            elapsed = perf_counter_ns() - start
            if iteration >= task.warmup:
                samples[width].append(elapsed / batch)
        order = order[1:] + order[:1]
    return {width: dict(calls_per_sample=batch, samples_ns=times, median_ns=median(times))
            for width, times in samples.items()}


class CustomCSR:
    @staticmethod
    def source(width):
        return generate_source({"format": "CSR", "unroll": width})

    @staticmethod
    def build(directory, width, source):
        return compile_kernel(directory, width, source, "O3", 1)


FRAMEWORKS = {"custom": CustomCSR()}
