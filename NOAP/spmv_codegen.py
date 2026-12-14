"""Generate, compile, verify, and benchmark bounded native SpMV variants."""

import ctypes
import json
import math
import platform
import subprocess
import tempfile
from collections import Counter
from contextlib import contextmanager
from functools import partial
from operator import itemgetter
from pathlib import Path
from time import perf_counter_ns


PROPOSAL_TOOL = {
    "type": "function",
    "function": {
        "name": "propose_spmv_kernel",
        "description": "Propose one new native SpMV variant given the measured feedback.",
        "parameters": {
            "type": "object",
            "properties": {
                "format": {"type": "string", "enum": ["CSR", "COO", "BSR", "HYB", "ELL"]},
                "unroll": {"type": "integer", "enum": [1, 2, 4, 8]},
                "optimization": {"type": "string", "enum": ["O2", "O3"]},
                "threads": {
                    "type": "integer", "enum": [1, 2, 4],
                    "description": "CPU threads. Omit for one thread; parallel formats are CSR, HYB and ELL.",
                },
                "block_shape": {
                    "type": "array", "minItems": 2, "maxItems": 2,
                    "items": {"type": "integer", "enum": [2, 4, 8]},
                    "description": "Block rows and columns. Required for BSR only; use unroll=1.",
                },
                "ell_width": {
                    "type": "integer", "enum": [1, 2, 4, 8, 16],
                    "description": "Per-row ELL slots before the COO tail. Required for HYB only; use unroll=1.",
                },
                "ell_layout": {
                    "type": "string", "enum": ["row-major", "slot-major"],
                    "description": "Pure ELL layout. Required for ELL only; use unroll=1. "
                                   "The tool derives the width from the longest row.",
                },
            },
            "required": ["format", "unroll", "optimization"],
            "additionalProperties": False,
        },
    },
}
BASELINE = {"format": "CSR", "unroll": 1, "optimization": "O3"}
BLOCK_SWEEP = [
    {"format": "BSR", "unroll": 1, "optimization": "O3", "block_shape": [size, size]}
    for size in (2, 4, 8)
]
GRID_PROPOSALS = [
    {"format": "CSR", "unroll": 4, "optimization": "O3"},
    {"format": "COO", "unroll": 4, "optimization": "O3"},
    {"format": "BSR", "unroll": 1, "optimization": "O3", "block_shape": [2, 4]},
    {"format": "BSR", "unroll": 1, "optimization": "O3", "block_shape": [4, 2]},
    {"format": "CSR", "unroll": 8, "optimization": "O3"},
    {"format": "COO", "unroll": 1, "optimization": "O2"},
    {"format": "BSR", "unroll": 1, "optimization": "O3", "block_shape": [4, 8]},
    {"format": "BSR", "unroll": 1, "optimization": "O3", "block_shape": [8, 4]},
    {"format": "CSR", "unroll": 2, "optimization": "O2"},
    {"format": "COO", "unroll": 8, "optimization": "O3"},
]
SIZE = ctypes.c_size_t
DOUBLE = ctypes.c_double
ROW_SEARCH = """
static size_t lower_bound_row(const size_t *rows, size_t count, size_t target)
{
    size_t first = 0;
    while (first < count) {
        size_t middle = first + (count - first) / 2;
        if (rows[middle] < target) first = middle + 1;
        else count = middle;
    }
    return first;
}
"""
NATIVE_POOL = """
typedef struct Pool Pool;
typedef struct {
    Pool *pool;
    size_t id;
} Worker;
struct Pool {
    pthread_mutex_t mutex;
    pthread_cond_t work, done;
    pthread_t threads[THREADS - 1];
    Worker workers[THREADS - 1];
    size_t created, generation, pending, rows, columns, entries;
    int stop;
    const size_t *row, *col;
    const double *data, *x;
    double *y;
};

static void run_partition(Pool *p, size_t id)
{
    size_t base = p->rows / THREADS, extra = p->rows % THREADS;
    size_t start = id * base + (id < extra ? id : extra);
    size_t end = start + base + (id < extra);
    spmv_range(p->rows, p->columns, p->entries, p->row, p->col,
               p->data, p->x, p->y, start, end);
}

static void *work_loop(void *arg)
{
    Worker *worker = arg;
    Pool *p = worker->pool;
    size_t generation = 0;
    pthread_mutex_lock(&p->mutex);
    for (;;) {
        while (!p->stop && generation == p->generation)
            pthread_cond_wait(&p->work, &p->mutex);
        if (p->stop) break;
        generation = p->generation;
        pthread_mutex_unlock(&p->mutex);
        run_partition(p, worker->id);
        pthread_mutex_lock(&p->mutex);
        if (--p->pending == 0) pthread_cond_signal(&p->done);
    }
    pthread_mutex_unlock(&p->mutex);
    return NULL;
}

void spmv_pool_destroy(void *context)
{
    Pool *p = context;
    pthread_mutex_lock(&p->mutex);
    p->stop = 1;
    pthread_cond_broadcast(&p->work);
    pthread_mutex_unlock(&p->mutex);
    for (size_t i = 0; i < p->created; ++i) pthread_join(p->threads[i], NULL);
    pthread_cond_destroy(&p->done);
    pthread_cond_destroy(&p->work);
    pthread_mutex_destroy(&p->mutex);
    free(p);
}

void *spmv_pool_create(void)
{
    Pool *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    if (pthread_mutex_init(&p->mutex, NULL)) goto free_pool;
    if (pthread_cond_init(&p->work, NULL)) goto destroy_mutex;
    if (pthread_cond_init(&p->done, NULL)) goto destroy_work;
    for (size_t i = 0; i < THREADS - 1; ++i) {
        p->workers[i] = (Worker){p, i + 1};
        if (pthread_create(&p->threads[i], NULL, work_loop, &p->workers[i])) {
            spmv_pool_destroy(p);
            return NULL;
        }
        ++p->created;
    }
    return p;

destroy_work:
    pthread_cond_destroy(&p->work);
destroy_mutex:
    pthread_mutex_destroy(&p->mutex);
free_pool:
    free(p);
    return NULL;
}

void spmv(void *context, size_t rows, size_t columns, size_t entries,
          const size_t *row, const size_t *col, const double *data,
          const double *x, double *y)
{
    Pool *p = context;
    pthread_mutex_lock(&p->mutex);
    p->rows = rows; p->columns = columns; p->entries = entries;
    p->row = row; p->col = col; p->data = data; p->x = x; p->y = y;
    p->pending = THREADS - 1;
    ++p->generation;
    pthread_cond_broadcast(&p->work);
    pthread_mutex_unlock(&p->mutex);
    run_partition(p, 0);
    pthread_mutex_lock(&p->mutex);
    while (p->pending) pthread_cond_wait(&p->done, &p->mutex);
    pthread_mutex_unlock(&p->mutex);
}
"""


def generate_source(config):
    """Render a C kernel from a checked configuration without free-form source."""
    width = config["unroll"]
    storage = config["format"]
    threads = config.get("threads", 1)
    first_row, last_row = ("first_row", "last_row") if threads > 1 else ("0", "rows")
    if storage == "CSR":
        init = " ".join(f"double s{lane} = 0.0;" for lane in range(width))
        block = "\n".join(
            f"            s{lane} += data[k + {lane}] * x[col[k + {lane}]];"
            for lane in range(width)
        )
        reduction = " + ".join(f"s{lane}" for lane in range(width))
        body = f"""    (void)entries;
    for (size_t r = {first_row}; r < {last_row}; ++r) {{
        {init}
        size_t k = row[r], end = row[r + 1];
        for (; end - k >= {width}; k += {width}) {{
{block}
        }}
        for (; k < end; ++k) s0 += data[k] * x[col[k]];
        y[r] = {reduction};
    }}"""
    elif storage == "COO":
        block = "\n".join(
            f"        y[row[k + {lane}]] += data[k + {lane}] * x[col[k + {lane}]];"
            for lane in range(width)
        )
        body = f"""    for (size_t r = 0; r < rows; ++r) y[r] = 0.0;
    size_t k = 0;
    for (; entries - k >= {width}; k += {width}) {{
{block}
    }}
    for (; k < entries; ++k) y[row[k]] += data[k] * x[col[k]];"""
    elif storage == "BSR":
        height, width = config["block_shape"]
        body = f"""    (void)entries;
    for (size_t r0 = 0, br = 0; r0 < rows; r0 += {height}, ++br) {{
        double sums[{height}] = {{0.0}};
        size_t height = rows - r0 < {height} ? rows - r0 : {height};
        for (size_t b = row[br]; b < row[br + 1]; ++b) {{
            size_t c0 = col[b] * {width};
            size_t width = columns - c0 < {width} ? columns - c0 : {width};
            const double *block = data + b * {height * width};
            for (size_t j = 0; j < width; ++j) {{
                double xj = x[c0 + j];
                for (size_t i = 0; i < height; ++i)
                    sums[i] += block[i * {width} + j] * xj;
            }}
        }}
        for (size_t i = 0; i < height; ++i) y[r0 + i] = sums[i];
    }}"""
    elif storage == "HYB":
        ell_width = config["ell_width"]
        tail_start, tail_end = "head", "entries"
        if threads > 1:
            tail_start = "head + lower_bound_row(row, entries - head, first_row)"
            tail_end = "head + lower_bound_row(row, entries - head, last_row)"
        body = f"""    size_t head = rows * {ell_width};
    for (size_t r = {first_row}; r < {last_row}; ++r) {{
        double total = 0.0;
        size_t start = r * {ell_width};
        for (size_t k = start; k < start + {ell_width}; ++k) {{
            if (col[k] < columns) total += data[k] * x[col[k]];
        }}
        y[r] = total;
    }}
    size_t tail_end = {tail_end};
    for (size_t k = {tail_start}; k < tail_end; ++k)
        y[row[k - head]] += data[k] * x[col[k]];"""
    else:
        ell_width = config["ell_width"]
        header = "    (void)entries;\n    (void)row;\n"
        if config["ell_layout"] == "row-major":
            body = header + f"""    for (size_t r = {first_row}; r < {last_row}; ++r) {{
        double total = 0.0;
        size_t base = r * {ell_width};
        for (size_t slot = 0; slot < {ell_width}; ++slot) {{
            size_t k = base + slot;
            if (col[k] < columns) total += data[k] * x[col[k]];
        }}
        y[r] = total;
    }}"""
        else:
            body = header + f"""    for (size_t r = {first_row}; r < {last_row}; ++r) y[r] = 0.0;
    for (size_t slot = 0; slot < {ell_width}; ++slot) {{
        size_t base = slot * rows;
        for (size_t r = {first_row}; r < {last_row}; ++r) {{
            size_t k = base + r;
            if (col[k] < columns) y[r] += data[k] * x[col[k]];
        }}
    }}"""
    if storage in ("CSR", "COO"):
        body = "    (void)columns;\n" + body
    if threads > 1:
        includes = f"#include <pthread.h>\n#include <stdlib.h>\n#define THREADS {threads}\n"
        helper = ROW_SEARCH if storage == "HYB" else ""
        declaration = "static void spmv_range"
        range_params = ", size_t first_row, size_t last_row"
        wrapper = NATIVE_POOL
    else:
        includes = helper = wrapper = range_params = ""
        declaration = "void spmv"
    return f"""#include <stddef.h>
{includes}{helper}

/* entries is the length of col. HYB stores row-major ELL first, then COO. */
{declaration}(size_t rows, size_t columns, size_t entries, const size_t *row, const size_t *col,
          const double *data, const double *x, double *y{range_params})
{{
{body}
}}
{wrapper}
"""


class WorkerPoolError(RuntimeError):
    """A compiled candidate could not allocate its worker pool."""


@contextmanager
def compile_kernel(directory, step, source, optimization, threads):
    path = Path(directory) / f"kernel_{step}.c"
    library = path.with_suffix(".dylib" if platform.system() == "Darwin" else ".so")
    path.write_text(source, encoding="utf-8")
    shared = "-dynamiclib" if platform.system() == "Darwin" else "-shared"
    thread_flags = ["-pthread"] if threads > 1 else []
    process = subprocess.run(
        ["cc", "-std=c11", f"-{optimization}", "-ffp-contract=off", "-fPIC", shared, *thread_flags,
         str(path), "-o", str(library)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    if process.returncode:
        raise RuntimeError(process.stderr.strip()[-1200:] or f"cc exit {process.returncode}")
    handle = ctypes.CDLL(str(library))
    function = handle.spmv
    function.argtypes = [
        SIZE, SIZE, SIZE, ctypes.POINTER(SIZE), ctypes.POINTER(SIZE),
        ctypes.POINTER(DOUBLE), ctypes.POINTER(DOUBLE), ctypes.POINTER(DOUBLE),
    ]
    function.restype = None
    if threads == 1:
        yield function, 0
        return
    function.argtypes = [ctypes.c_void_p, *function.argtypes]
    create, destroy = handle.spmv_pool_create, handle.spmv_pool_destroy
    create.argtypes, create.restype = [], ctypes.c_void_p
    destroy.argtypes, destroy.restype = [ctypes.c_void_p], None
    start = perf_counter_ns()
    pool = create()
    setup_ns = perf_counter_ns() - start
    if not pool:
        raise WorkerPoolError("Could not initialize native worker pool")
    try:
        yield partial(function, pool), setup_ns
    finally:
        destroy(pool)


def propose(client, task, history):
    message = client.complete([
        {"role": "system", "content": (
            "Tune one CPU SpMV kernel at a time. Use the matrix profile, reuse count, "
            "and measured history to propose an untried combination. Minimize "
            "amortized_ns. Use square block sweep feedback to decide if a rectangular "
            "BSR block is worth testing. Use HYB padding and tail counts to assess ell_width. "
            "For BSR provide block_shape; for HYB provide ell_width. Both use unroll=1. "
            "For ELL provide ell_layout, set unroll=1, and omit ell_width. "
            "For CSR, HYB and ELL compare permitted thread counts using measured timing. "
            "The caller participates in the thread count. "
            "Correctness failures invalidate candidates. Return one tool call."
        )},
        {"role": "user", "content": json.dumps({"task": task, "history": history})},
    ], tool=PROPOSAL_TOOL, force_tool=True)
    calls = message.get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != "propose_spmv_kernel":
        raise ValueError("DeepSeek must propose exactly one kernel configuration")
    return validate_config(json.loads(calls[0]["function"]["arguments"]), task)


def validate_config(config, task):
    fields = PROPOSAL_TOOL["function"]["parameters"]["properties"]
    if not isinstance(config, dict):
        raise ValueError("Unexpected kernel configuration fields")
    config = config.copy()
    required = {"format", "unroll", "optimization"}
    storage = config.get("format")
    if storage == "BSR":
        required.add("block_shape")
    elif storage == "HYB":
        required.add("ell_width")
    elif storage == "ELL":
        required.add("ell_layout")
    if "threads" in config:
        required.add("threads")
    if config.keys() != required:
        raise ValueError("Unexpected kernel configuration fields")
    for key in ("format", "unroll", "optimization"):
        value = config[key]
        if type(value) is not type(fields[key]["enum"][0]) or value not in fields[key]["enum"]:
            raise ValueError(f"Unsupported tuning parameter: {key}")
    if storage == "BSR":
        shape = config["block_shape"]
        if config["unroll"] != 1 or not isinstance(shape, list) or len(shape) != 2 or any(
            type(size) is not int or size not in (2, 4, 8) for size in shape
        ):
            raise ValueError("BSR requires unroll=1 and two block dimensions from 2, 4, 8")
    if storage == "HYB" and (
        config["unroll"] != 1
        or type(config["ell_width"]) is not int
        or config["ell_width"] not in fields["ell_width"]["enum"]
    ):
        raise ValueError("HYB requires unroll=1 and ell_width from 1, 2, 4, 8, 16")
    if storage == "ELL":
        if config["unroll"] != 1 or config["ell_layout"] not in fields["ell_layout"]["enum"]:
            raise ValueError("ELL requires unroll=1 and a supported ell_layout")
        config["ell_width"] = task["max_entries_per_row"]
    threads = config.pop("threads", 1)
    if (type(threads) is not int or threads not in task["thread_counts"]
            or (threads > 1 and storage not in ("CSR", "HYB", "ELL"))):
        raise ValueError("Unsupported thread count for this format or run")
    if threads > 1:
        config["threads"] = threads
    return config


def csr_to_bsr(rows, indptr, indices, values, height, width):
    """Pack row-major blocks, including partial blocks along matrix boundaries."""
    block_slots = height * width
    limit = min(8 * len(values), 4_000_000)
    offsets = [0]
    columns = []
    data = []
    for base_row in range(0, rows, height):
        blocks = {}
        for row in range(base_row, min(base_row + height, rows)):
            for k in range(indptr[row], indptr[row + 1]):
                column, in_block = divmod(indices[k], width)
                if column not in blocks:
                    if (len(columns) + len(blocks) + 1) * block_slots > limit:
                        raise ValueError(f"块填充后的值槽位超过上限 {limit}")
                    blocks[column] = [0.0] * block_slots
                blocks[column][(row - base_row) * width + in_block] += values[k]
        for column in sorted(blocks):
            columns.append(column)
            data.extend(blocks[column])
        offsets.append(len(columns))
    return offsets, columns, data


def coo_to_bsr(rows, row_indices, indices, values, height, width):
    """Pack COO coordinates into blocks without constructing CSR row offsets."""
    block_slots = height * width
    limit = min(8 * len(values), 4_000_000)
    block_rows = {}
    block_count = 0
    for row, column, value in zip(row_indices, indices, values):
        block_row, local_row = divmod(row, height)
        block_column, local_column = divmod(column, width)
        blocks = block_rows.setdefault(block_row, {})
        block = blocks.get(block_column)
        if block is None:
            block_count += 1
            if block_count * block_slots > limit:
                raise ValueError(f"块填充后的值槽位超过上限 {limit}")
            block = blocks[block_column] = [0.0] * block_slots
        block[local_row * width + local_column] += value

    offsets, columns, data = [0], [], []
    for block_row in range((rows + height - 1) // height):
        blocks = block_rows.pop(block_row, {})
        for column in sorted(blocks):
            columns.append(column)
            data.extend(blocks[column])
        offsets.append(len(columns))
    return offsets, columns, data


def csr_to_hyb(rows, columns, indptr, indices, values, width):
    """Pack row-major ELL slots followed by COO overflow, keeping row order."""
    slots = rows * width
    limit = min(8 * len(values), 4_000_000)
    if slots > limit:
        raise ValueError(f"ELL 值槽位超过上限 {limit}")
    packed_columns = [columns] * slots
    packed_values = [0.0] * slots
    overflow_rows = []
    for row in range(rows):
        first, last = indptr[row], indptr[row + 1]
        split = min(first + width, last)
        start = row * width
        packed_columns[start:start + split - first] = indices[first:split]
        packed_values[start:start + split - first] = values[first:split]
        if split < last:
            if len(packed_values) + last - split > limit:
                raise ValueError(f"ELL 与 COO 合计的值槽位超过上限 {limit}")
            overflow_rows.extend([row] * (last - split))
            packed_columns.extend(indices[split:last])
            packed_values.extend(values[split:last])
    return overflow_rows, packed_columns, packed_values


def coo_to_hyb(rows, columns, row_indices, indices, values, width):
    """Split COO directly, sorting only its overflow if needed for row partitioning."""
    slots = rows * width
    limit = min(8 * len(values), 4_000_000)
    if slots > limit:
        raise ValueError(f"ELL 值槽位超过上限 {limit}")
    packed_columns = [columns] * slots
    packed_values = [0.0] * slots
    used = [0] * rows
    overflow_rows, overflow_columns, overflow_values = [], [], []
    max_overflow = limit - slots
    last_overflow_row = -1
    must_sort = False
    for row, column, value in zip(row_indices, indices, values):
        slot = used[row]
        if slot < width:
            position = row * width + slot
            packed_columns[position] = column
            packed_values[position] = value
            used[row] += 1
        else:
            if len(overflow_rows) == max_overflow:
                raise ValueError(f"ELL 与 COO 合计的值槽位超过上限 {limit}")
            if row < last_overflow_row:
                must_sort = True
            last_overflow_row = row
            overflow_rows.append(row)
            overflow_columns.append(column)
            overflow_values.append(value)
    if must_sort:
        overflow_rows, overflow_columns, overflow_values = zip(
            *sorted(zip(overflow_rows, overflow_columns, overflow_values), key=itemgetter(0))
        )
    packed_columns.extend(overflow_columns)
    packed_values.extend(overflow_values)
    return overflow_rows, packed_columns, packed_values


def ell_buffers(rows, width):
    """Allocate ELL data and initialize padding columns to SIZE_MAX."""
    slots = rows * width
    if slots > 4_000_000:
        raise ValueError("纯 ELL 填充后的值槽位超过上限 4000000")
    cols = (SIZE * slots)()
    data = (DOUBLE * slots)()
    if slots:
        ctypes.memset(cols, 0xff, ctypes.sizeof(cols))
    return cols, data


def csr_to_ell(rows, indptr, indices, values, width, layout):
    cols, data = ell_buffers(rows, width)
    row_stride, slot_stride = (width, 1) if layout == "row-major" else (1, rows)
    for row in range(rows):
        start, end = indptr[row], indptr[row + 1]
        for slot, index in enumerate(range(start, end)):
            packed_index = row * row_stride + slot * slot_stride
            cols[packed_index] = indices[index]
            data[packed_index] = values[index]
    return (SIZE * 0)(), cols, data


def coo_to_ell(rows, row_indices, indices, values, width, layout):
    cols, data = ell_buffers(rows, width)
    row_stride, slot_stride = (width, 1) if layout == "row-major" else (1, rows)
    next_slot = [0] * rows
    for row, column, value in zip(row_indices, indices, values):
        position = row * row_stride + next_slot[row] * slot_stride
        cols[position] = column
        data[position] = value
        next_slot[row] += 1
    return (SIZE * 0)(), cols, data


def measure_kernel(kernel, rows, buffers, inputs, references, time_operation):
    output = (DOUBLE * rows)()
    arguments = (rows, len(inputs[0]), len(buffers[1]), *buffers)
    for x, reference in zip(inputs, references):
        kernel(*arguments, x, output)
        for row, (actual, expected) in enumerate(zip(output, reference)):
            if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
                return {"status": "incorrect", "first_mismatched_row": row}, None
    kernel_ns, batch = time_operation(partial(kernel, *arguments, inputs[0], output))
    return {"status": "verified", "kernel_ns": kernel_ns, "calls_per_sample": batch}, list(output)


def optimize(client, rows, indptr, row_indices, indices, values, vector, *, reuse, rounds,
             rows_from_csr, coo_to_csr, time_operation, measure_copy_bandwidth,
             search="deepseek", thread_counts=(1, 2, 4), memory=None, reuse_memory=False,
             format_tree=None):
    """Run common baselines and either fixed or feedback-driven proposals."""
    hardware = measure_copy_bandwidth()
    search_started_ns = perf_counter_ns()
    nnz = len(values)
    if indptr is None:
        row_entries = [[] for _ in range(rows)]
        for k, row in enumerate(row_indices):
            row_entries[row].append(k)
    else:
        row_entries = [range(start, end) for start, end in zip(indptr, indptr[1:])]
    lengths = [len(entries) for entries in row_entries]
    row_lengths = Counter(lengths).most_common(5)
    max_row_length = max(lengths, default=0)
    # The second vector catches candidates that agree only on the caller's input.
    probe = [((column * 13 + 7) % 17 - 8) / 8 for column in range(len(vector))]
    vectors = [vector, probe]
    try:
        references = [
            [math.fsum(values[k] * x[indices[k]] for k in entries) for entries in row_entries]
            for x in vectors
        ]
    except (ValueError, OverflowError):
        raise ValueError("参考乘积超出有限浮点范围") from None
    if any(not math.isfinite(v) for result in references for v in result):
        raise ValueError("参考乘积超出有限浮点范围")
    del row_entries

    inputs = [(DOUBLE * len(x))(*x) for x in vectors]
    task = {
        "shape": [rows, len(vector)], "stored_entries": nnz,
        "nonempty_rows": sum(length > 0 for length in lengths),
        "max_entries_per_row": max_row_length,
        "common_row_lengths": row_lengths,
        "mean_entries_per_row": nnz / rows if rows else 0,
        "expected_reuse": reuse, "hardware_reference": hardware,
        "thread_counts": thread_counts,
    }
    history = []
    best = None
    best_source = None
    best_result = None
    packed = {}
    seen = set()
    api_error = None

    def pack(config):
        storage = config["format"]
        if storage == "CSR":
            offsets, cols, data = (indptr, indices, values) if indptr is not None else (
                coo_to_csr(rows, row_indices, indices, values)
            )
        elif storage == "COO":
            offsets = row_indices if row_indices is not None else list(rows_from_csr(indptr))
            cols, data = indices, values
        elif storage == "BSR":
            if indptr is None:
                offsets, cols, data = coo_to_bsr(
                    rows, row_indices, indices, values, *config["block_shape"]
                )
            else:
                offsets, cols, data = csr_to_bsr(
                    rows, indptr, indices, values, *config["block_shape"]
                )
        elif storage == "HYB":
            if indptr is None:
                offsets, cols, data = coo_to_hyb(
                    rows, len(vector), row_indices, indices, values, config["ell_width"]
                )
            else:
                offsets, cols, data = csr_to_hyb(
                    rows, len(vector), indptr, indices, values, config["ell_width"]
                )
        elif indptr is None:
            return coo_to_ell(rows, row_indices, indices, values, config["ell_width"],
                              config["ell_layout"])
        else:
            return csr_to_ell(rows, indptr, indices, values, config["ell_width"],
                              config["ell_layout"])
        return (SIZE * len(offsets))(*offsets), (SIZE * len(cols))(*cols), (DOUBLE * len(data))(*data)

    seeds = [BASELINE, *BLOCK_SWEEP]
    parallel_bases = [BASELINE]
    if nnz:
        ell_bases = [
            {"format": "ELL", "unroll": 1, "optimization": "O3",
             "ell_width": max_row_length, "ell_layout": layout}
            for layout in ("row-major", "slot-major")
        ]
        seeds.extend(ell_bases)
        if rows * max_row_length <= 4_000_000:
            parallel_bases.extend(ell_bases)
    if row_lengths:
        typical, count = row_lengths[0]
        if typical > 0 and 2 * count >= rows and max_row_length >= 2 * typical:
            widths = {2, 4, 8}
            if typical in (1, 16):
                widths.add(typical)
            seeds.extend(
                {"format": "HYB", "unroll": 1, "optimization": "O3", "ell_width": width}
                for width in sorted(widths)
            )
            width = min(widths, key=lambda candidate: (abs(candidate - typical), candidate))
            parallel_bases.append(
                {"format": "HYB", "unroll": 1, "optimization": "O3", "ell_width": width}
            )
    if nnz:
        seeds.extend(
            config | {"threads": threads}
            for threads in thread_counts if threads > 1
            for config in parallel_bases
        )
    recalled = []
    memory_signatures = set()
    exact = None
    prediction = None
    tree_config = None
    reused = False
    grid_proposals = GRID_PROPOSALS
    if memory is not None:
        from spmv_memory import matrix_fingerprint, matrix_profile, tree_features

        profile = matrix_profile(task, "COO" if indptr is None else "CSR")
        profile.update(
            fingerprint=matrix_fingerprint(task["shape"], indptr if indptr is not None else row_indices,
                                           indices, values),
            reuse=reuse, threads=list(thread_counts),
        )
        if reuse_memory:
            exact = memory.exact(profile, task, validate_config)
        recalled = memory.recall(profile, reuse, task, validate_config, BASELINE)
        memory_configs = [entry["config"] for entry in recalled]
        memory_signatures = {json.dumps(config, sort_keys=True) for config in memory_configs}
        seeds = [BASELINE, *memory_configs, *(
            config for config in seeds[1:] if json.dumps(config, sort_keys=True) not in memory_signatures
        )]
        grid_proposals = [
            config for config in GRID_PROPOSALS
            if json.dumps(config, sort_keys=True) not in memory_signatures
        ]
        if format_tree is not None:
            from spmv_tree import predict

            prediction = predict(format_tree, tree_features(profile))
            storage = prediction["format"]
            tree_config = next((config for config in seeds if config["format"] == storage), None)
            if tree_config is None and storage == "COO":
                tree_config = {"format": "COO", "unroll": 1, "optimization": "O3"}
            if tree_config is None and storage == "HYB" and nnz:
                tree_config = {"format": "HYB", "unroll": 1, "optimization": "O3", "ell_width": 2}
            if tree_config is not None and tree_config != BASELINE:
                seeds = [BASELINE, tree_config, *(config for config in seeds[1:] if config != tree_config)]
        if exact is not None:
            seeds = [exact["config"], *(config for config in seeds if config != exact["config"])]
    with tempfile.TemporaryDirectory(prefix="spmv_codegen_") as directory:
        for step in range(rounds + len(seeds)):
            try:
                if step < len(seeds):
                    config = seeds[step]
                elif search == "grid":
                    config = grid_proposals[step - len(seeds)]
                else:
                    config = propose(client, task, history)
            except RuntimeError as error:
                api_error = str(error)
                break
            except (KeyError, TypeError, ValueError) as error:
                history.append({"round": step, "status": "invalid_proposal", "detail": str(error)})
                continue
            if step < len(seeds):
                if exact is not None and step == 0:
                    origin = "memory_exact"
                elif config == tree_config and config != BASELINE:
                    origin = "format_tree"
                elif json.dumps(config, sort_keys=True) in memory_signatures:
                    origin = "memory"
                else:
                    origin = "thread_sweep" if config.get("threads", 1) > 1 else {
                        "CSR": "baseline", "BSR": "block_sweep", "HYB": "hyb_sweep", "ELL": "ell_sweep"
                    }[config["format"]]
            else:
                origin = search
            threads = config.get("threads", 1)
            entry = {"round": step, "origin": origin, "config": config, "threads": threads}
            history.append(entry)
            signature = json.dumps(config, sort_keys=True)
            if signature in seen:
                entry["status"] = "duplicate"
                continue
            seen.add(signature)
            storage = config["format"]
            packing_key = (storage, config.get("ell_layout"))
            if packing_key in packed:
                setup_ns, buffers = packed[packing_key]
            else:
                try:
                    setup_ns, _ = time_operation(partial(pack, config), samples=3)
                    buffers = pack(config)
                except ValueError as error:
                    entry.update(status="packing_skipped", detail=str(error))
                    continue
                if storage in ("CSR", "COO", "ELL"):
                    packed[packing_key] = setup_ns, buffers
            if storage == "BSR":
                entry.update(
                    blocks=len(buffers[1]),
                    block_value_slots=len(buffers[2]),
                    block_fill_ratio=(sum(value != 0.0 for value in buffers[2]) / len(buffers[2])
                                      if len(buffers[2]) else None),
                )
            elif storage in ("HYB", "ELL"):
                ell_slots = rows * config["ell_width"]
                tail_entries = len(buffers[0])
                entry.update(
                    ell_slots=ell_slots, ell_entries=nnz - tail_entries,
                    ell_padding=ell_slots - (nnz - tail_entries),
                    coo_tail_entries=tail_entries,
                )
            source = generate_source(config)
            try:
                with compile_kernel(directory, step, source, config["optimization"], threads) as (
                    kernel, thread_setup_ns
                ):
                    measured, output = measure_kernel(
                        kernel, rows, buffers, inputs, references, time_operation
                    )
            except WorkerPoolError as error:
                entry.update(status="native_setup_failed", detail=str(error))
                continue
            except (OSError, subprocess.TimeoutExpired, RuntimeError) as error:
                entry.update(status="compile_failed", detail=str(error))
                continue
            entry.update(measured, thread_setup_ns=thread_setup_ns, matrix_preparation_ns=setup_ns)
            if output is None:
                continue
            kernel_ns = measured["kernel_ns"]
            matrix_index_count = len(buffers[0]) + len(buffers[1])
            estimated_bytes = (matrix_index_count * ctypes.sizeof(SIZE)
                               + (len(buffers[2]) + len(vector) + rows) * ctypes.sizeof(DOUBLE))
            ideal_ns = estimated_bytes / hardware["sequential_copy_gb_s"]
            preparation_ns = setup_ns + thread_setup_ns
            entry.update(
                preparation_ns=preparation_ns, amortized_ns=kernel_ns + preparation_ns / reuse,
                gflops=2 * nnz / kernel_ns, ideal_packed_bytes=estimated_bytes,
                ideal_copy_ns=ideal_ns,
                measured_over_ideal_copy=kernel_ns / ideal_ns if ideal_ns else None,
            )
            if best is None or entry["amortized_ns"] < best["amortized_ns"]:
                best, best_source, best_result = entry, source, output
            if origin == "memory_exact":
                reused = True
                break

    if best is None:
        raise RuntimeError(f"没有通过编译与正确性验证的原生内核：{history}")
    baseline = next((entry for entry in history if entry.get("origin") == "baseline"), {})
    speedup = (baseline["amortized_ns"] / best["amortized_ns"]
               if baseline.get("status") == "verified" else None)
    memory_report = {}
    if memory is not None:
        record_id = memory.remember(profile, history) if api_error is None and not reused else None
        memory_report["memory"] = {
            "recalled": recalled, "saved_record_id": record_id,
            "exact_match": exact, "reused": reused,
        }
    if prediction is not None:
        memory_report["format_tree"] = prediction | {"prioritized_config": tree_config}
    return {
        "y": best_result, "format": best["config"]["format"], "kernel": "native_c_spmv",
        "shape": task["shape"], "stored_entries": nnz,
        "reason": ("复用该矩阵的历史配置，已验证本次向量"
                   if reused else "在本轮通过正确性验证的原生内核中，实测摊销耗时最短"),
        "optimization": {
            "search": search, "proposal_budget": rounds,
            "search_ns": perf_counter_ns() - search_started_ns,
            "status": "api_error" if api_error else "completed",
            "api_error": api_error, "task": task, "history": history,
            "winner": best, "speedup_vs_native_baseline": speedup,
            "source": best_source, **memory_report,
        },
    }


def compare_searches(client, rows, indptr, row_indices, indices, values, vector, **options):
    inputs = rows, indptr, row_indices, indices, values, vector
    grid = optimize(None, *inputs, **options, search="grid")
    deepseek = optimize(client, *inputs, **options, search="deepseek")
    grid_report = grid["optimization"]
    deepseek_report = deepseek["optimization"]
    completed = deepseek_report["status"] == "completed"
    ratio = (
        grid_report["winner"]["amortized_ns"] / deepseek_report["winner"]["amortized_ns"]
        if completed else None
    )
    best = deepseek if ratio is not None and ratio > 1 else grid
    return best | {
        "comparison": {
            "order": ["grid", "deepseek"],
            "proposal_budget_per_search": options["rounds"],
            "deepseek_speedup_vs_grid": ratio,
            "grid": grid_report,
            "deepseek": deepseek_report,
        },
    }
