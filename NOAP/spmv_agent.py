"""DeepSeek tool-calling agent with automatic CPU SpMV dispatch."""

import argparse
import ctypes
import json
import math
import os
import platform
import sys
from functools import lru_cache, partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


FIELDS = {
    "shape": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2,
              "description": "Matrix dimensions [rows, columns]."},
    "indptr": {"type": "array", "items": {"type": "integer"},
               "description": "CSR row offsets, including the final offset."},
    "indices": {"type": "array", "items": {"type": "integer"},
                "description": "Zero-based column index of each stored value."},
    "data": {"type": "array", "items": {"type": "number"},
             "description": "Stored matrix values in CSR row order."},
    "x": {"type": "array", "items": {"type": "number"},
          "description": "Dense input vector, with one entry per column."},
}
COO_FIELDS = {
    "shape": FIELDS["shape"],
    "row_indices": {"type": "array", "items": {"type": "integer"},
                    "description": "Zero-based row index of each stored value."},
    "indices": FIELDS["indices"],
    "data": {"type": "array", "items": {"type": "number"},
             "description": "Stored values in the same order as both index arrays."},
    "x": FIELDS["x"],
}
DENSE_FIELDS = {
    "shape": FIELDS["shape"],
    "dense": {"type": "array", "items": {"type": "array", "items": {"type": "number"}},
              "description": "Complete matrix as one array per row, including zeros."},
    "x": FIELDS["x"],
}
PATTERN_FIELDS = {
    "shape": FIELDS["shape"],
    "x": FIELDS["x"],
    "diagonals": {
        "type": "array",
        "description": "Constant diagonals; offset = column - row.",
        "items": {
            "type": "object",
            "properties": {"offset": {"type": "integer"}, "value": {"type": "number"}},
            "required": ["offset", "value"],
            "additionalProperties": False,
        },
    },
    "overrides": {
        "type": "array",
        "description": "Optional coordinate replacements, applied after the diagonals. "
                       "Set value to zero to remove an entry. Moving an entry needs "
                       "a zero at the old position and its value at the new position.",
        "items": {
            "type": "object",
            "properties": {"row": {"type": "integer"}, "column": {"type": "integer"},
                           "value": {"type": "number"}},
            "required": ["row", "column", "value"],
            "additionalProperties": False,
        },
    },
}
EXPECTED_ENTRIES_FIELD = "expected_stored_entries"
SPMV_TOOL = {
    "type": "function",
    "function": {
        "name": "spmv",
        "description": "Compute y = A @ x. Supply a dense matrix, CSR, COO, or constant diagonals with "
                       "optional coordinate overrides; the tool selects the format and kernel.",
        "parameters": {
            "type": "object",
            "properties": FIELDS | COO_FIELDS | DENSE_FIELDS | PATTERN_FIELDS | {
                EXPECTED_ENTRIES_FIELD: {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Expected stored entry count after overrides. "
                                   "Include only when explicitly supplied by the user.",
                },
            },
            "required": ["shape", "x"],
            "additionalProperties": False,
        },
    },
}
SYSTEM_PROMPT = (
    "You are a sparse matrix-vector multiplication agent. For matrices described "
    "by constant diagonals, call spmv with shape, x, diagonals and optional overrides. "
    "Leave indices, data, row_indices and indptr out for this input. Use zero-valued "
    "overrides to remove old coordinates when moving entries. If the user supplies "
    "complete rows of values, pass them in dense as given. For other matrices, "
    "preserve supplied zero-based CSR; use COO for coordinate triplets. For CSR/COO "
    "send indices and data and exactly one of indptr and row_indices. "
    "Preserve all supplied values and dimensions. "
    "If the user explicitly supplies the expected stored entry count (nnz), "
    "pass it as expected_stored_entries. "
    "If essential data or the index base is ambiguous, ask for clarification. "
    "Use the tool for arithmetic and format selection. After success, explain the "
    "result and report the tool's selected format and reason in the user's language. "
    "Never invent missing data or claim a failed call succeeded."
)


def finite_values(values, name):
    result = []
    for value in values:
        if type(value) not in (int, float):
            raise ValueError(f"{name} 必须只包含有限实数")
        try:
            number = float(value)
        except OverflowError:
            raise ValueError(f"{name} 中的数值超出浮点范围") from None
        if not math.isfinite(number):
            raise ValueError(f"{name} 必须只包含有限实数")
        result.append(number)
    return result


def validate_shape(shape):
    if len(shape) != 2 or any(type(size) is not int or size < 0 for size in shape):
        raise ValueError("shape 必须是两个非负整数 [行数, 列数]")
    return shape


def validate_values(shape, indices, data, x):
    rows, columns = validate_shape(shape)
    if len(x) != columns:
        raise ValueError("x 的长度必须等于矩阵列数")
    if len(indices) != len(data):
        raise ValueError("indices 和 data 的长度必须相等")
    validate_indices(indices, columns, "indices")
    return rows, finite_values(data, "data"), finite_values(x, "x")


def validate_indices(indices, size, name):
    if any(type(index) is not int or not 0 <= index < size for index in indices):
        raise ValueError(f"{name} 必须只包含范围在 [0, {size}) 内的整数")


def validate_indptr(indptr, rows, nnz):
    if len(indptr) != rows + 1:
        raise ValueError("indptr 的长度必须等于行数加 1")
    if any(type(offset) is not int for offset in indptr):
        raise ValueError("indptr 必须只包含整数")
    if indptr[0] != 0 or indptr[-1] != nnz or any(
        indptr[row] > indptr[row + 1] for row in range(rows)
    ):
        raise ValueError("indptr 必须从 0 开始、单调不减，并以 data 的长度结束")


def csr_row_dot(indptr, indices, values, vector):
    return [
        sum(
            (values[k] * vector[indices[k]] for k in range(indptr[row], indptr[row + 1])),
            0.0,
        )
        for row in range(len(indptr) - 1)
    ]


def coo_scatter(rows, row_indices, indices, values, vector):
    result = [0.0] * rows
    for row, column, value in zip(row_indices, indices, values):
        result[row] += value * vector[column]
    return result


def dia_diagonal_accumulate(rows, diagonals, vector):
    result = [0.0] * rows
    for offset, values in diagonals.items():
        start = max(0, -offset)
        end = min(rows, len(vector) - offset)
        for row in range(start, end):
            value = values[row]
            if value is not None:
                result[row] += value * vector[row + offset]
    return result


def validate_result(result):
    for row, total in enumerate(result):
        if not math.isfinite(total):
            raise ValueError(f"第 {row} 行的计算结果超出有限浮点范围")
    return result


def spmv_csr(shape, indptr, indices, data, x):
    """Return A @ x using the CSR row-dot kernel directly."""
    rows, values, vector = validate_values(shape, indices, data, x)
    validate_indptr(indptr, rows, len(values))
    return validate_result(csr_row_dot(indptr, indices, values, vector))


def rows_from_csr(indptr):
    for row in range(len(indptr) - 1):
        for _ in range(indptr[row], indptr[row + 1]):
            yield row


def coo_to_csr(rows, row_indices, indices, values):
    indptr = [0] * (rows + 1)
    for row in row_indices:
        indptr[row + 1] += 1
    for row in range(rows):
        indptr[row + 1] += indptr[row]

    next_position = indptr[:-1]
    csr_indices = [0] * len(indices)
    csr_values = [0.0] * len(values)
    for row, column, value in zip(row_indices, indices, values):
        position = next_position[row]
        csr_indices[position] = column
        csr_values[position] = value
        next_position[row] += 1
    return indptr, csr_indices, csr_values


def try_dia(rows, indptr, row_indices, indices, values, max_slots_per_entry=1.25):
    offsets = set()
    nnz = len(values)
    coordinates = rows_from_csr(indptr) if indptr is not None else row_indices
    for row, column in zip(coordinates, indices):
        offsets.add(column - row)
        # Row-padded DIA allocates one slot per row for each distinct diagonal.
        if len(offsets) > 8 or rows * len(offsets) > max_slots_per_entry * nnz:
            return None

    diagonals = {offset: [None] * rows for offset in sorted(offsets)}
    coordinates = rows_from_csr(indptr) if indptr is not None else row_indices
    for row, column, value in zip(coordinates, indices, values):
        diagonal = diagonals[column - row]
        if diagonal[row] is not None:
            return None  # A DIA slot cannot hold two stored entries.
        diagonal[row] = value
    return diagonals


def time_operation(operation, samples=5):
    """Warm up, then return median nanoseconds per call and batch size."""
    start = perf_counter_ns()
    operation()
    elapsed = max(1, perf_counter_ns() - start)
    batch = max(1, min(1024, 3_000_000 // elapsed))
    timings = []
    for _ in range(samples):
        start = perf_counter_ns()
        for _ in range(batch):
            operation()
        timings.append((perf_counter_ns() - start) / batch)
    return median(timings), batch


@lru_cache(maxsize=1)
def measure_copy_bandwidth():
    """Single-thread sequential copy of two pre-touched buffers."""
    size = 64 * 1024 * 1024
    source = (ctypes.c_char * size)()
    target = (ctypes.c_char * size)()
    ctypes.memset(source, 1, size)
    ctypes.memset(target, 2, size)
    elapsed_ns, _ = time_operation(partial(ctypes.memmove, target, source, size))
    return {
        "system": platform.system(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "copy_buffer_bytes_each": size,
        "sequential_copy_gb_s": 2 * size / elapsed_ns,
    }


def tune_spmv(rows, indptr, row_indices, indices, values, vector, reuse):
    nnz = len(values)
    coo_setup_ns = 0
    if row_indices is None:
        prepare_coo = lambda: list(rows_from_csr(indptr))
        coo_setup_ns, _ = time_operation(prepare_coo, samples=3)
        row_indices = prepare_coo()

    csr_setup_ns = 0
    if indptr is None:
        prepare_csr = partial(coo_to_csr, rows, row_indices, indices, values)
        csr_setup_ns, _ = time_operation(prepare_csr, samples=3)
        csr = prepare_csr()
    else:
        csr = indptr, indices, values

    candidates = [
        ("CSR", partial(csr_row_dot, *csr, vector), csr_setup_ns, 2 * nnz + rows + 1),
        ("COO", partial(coo_scatter, rows, row_indices, indices, values, vector),
         coo_setup_ns, 3 * nnz),
    ]
    skipped = {}
    if not nnz:
        skipped["DIA"] = "矩阵没有存储项"
    else:
        prepare_dia = partial(try_dia, rows, indptr, row_indices, indices, values,
                              max_slots_per_entry=2)
        diagonals = prepare_dia()
        if diagonals is None:
            skipped["DIA"] = "超过 8 条对角线、填充超过 2 倍或存在重复坐标"
        else:
            dia_setup_ns, _ = time_operation(prepare_dia, samples=3)
            candidates.append(
                ("DIA", partial(dia_diagonal_accumulate, rows, diagonals, vector),
                 dia_setup_ns, (rows + 1) * len(diagonals))
            )

    reference = validate_result(candidates[0][1]())
    measurements = []
    best = None
    best_result = reference
    for storage, operation, setup_ns, matrix_slots in candidates:
        result = reference if storage == "CSR" else operation()
        if not all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                   for a, b in zip(result, reference)):
            skipped[storage] = "结果与 CSR 参考值不一致"
            continue
        kernel_ns, batch = time_operation(operation)
        measurement = {
            "format": storage,
            "kernel": operation.func.__name__,
            "conversion_ns": setup_ns,
            "kernel_ns": kernel_ns,
            "amortized_ns": kernel_ns + setup_ns / reuse,
            "calls_per_sample": batch,
            "gflops": 2 * nnz / kernel_ns,
            # Packed FP64 and 64-bit indices, plus one read of x and one write of y.
            "ideal_packed_bytes": 8 * (matrix_slots + len(vector) + rows),
        }
        measurements.append(measurement)
        if best is None or measurement["amortized_ns"] < best["amortized_ns"]:
            best = measurement
            best_result = result

    hardware = measure_copy_bandwidth()
    for measurement in measurements:
        byte_count = measurement["ideal_packed_bytes"]
        measurement["ideal_copy_ns"] = byte_count / hardware["sequential_copy_gb_s"]
        measurement["measured_over_ideal_copy"] = (
            measurement["kernel_ns"] / measurement["ideal_copy_ns"] if byte_count else None
        )
    return {
        "y": best_result,
        "format": best["format"],
        "kernel": best["kernel"],
        "reason": f"通过结果校验，按复用 {reuse} 次摊销后，中位耗时最短",
        "tuning": {
            "expected_reuse": reuse,
            "kernel_samples": 5,
            "candidates": measurements,
            "skipped": skipped,
            "hardware_reference": hardware,
        },
    }


def pattern_to_coo(problem):
    rows, columns = validate_shape(problem["shape"])
    if len(problem["x"]) != columns:
        raise ValueError("x 的长度必须等于矩阵列数")
    entries = {}
    offsets = set()
    for diagonal in problem["diagonals"]:
        if not isinstance(diagonal, dict) or diagonal.keys() != {"offset", "value"}:
            raise ValueError("每条对角线必须包含 offset 和 value")
        offset = diagonal["offset"]
        if type(offset) is not int:
            raise ValueError("offset 必须是整数")
        start, stop = max(0, -offset), min(rows, columns - offset)
        if start >= stop or offset in offsets:
            raise ValueError("offset 必须对应矩阵内的一条对角线，且不能重复")
        offsets.add(offset)
        value, = finite_values([diagonal["value"]], "对角线的 value")
        if value:
            for row in range(start, stop):
                entries[row, row + offset] = value

    modified = set()
    for override in problem.get("overrides", []):
        if not isinstance(override, dict) or override.keys() != {"row", "column", "value"}:
            raise ValueError("每个坐标修改必须包含 row、column 和 value")
        row, column = override["row"], override["column"]
        validate_indices([row], rows, "row")
        validate_indices([column], columns, "column")
        coordinate = (row, column)
        if coordinate in modified:
            raise ValueError("同一个坐标只能修改一次")
        modified.add(coordinate)
        value, = finite_values([override["value"]], "坐标修改的 value")
        if value:
            entries[coordinate] = value
        else:
            entries.pop(coordinate, None)

    return {
        "shape": problem["shape"],
        "x": problem["x"],
        "row_indices": [row for row, _ in entries],
        "indices": [column for _, column in entries],
        "data": list(entries.values()),
    }


def dense_to_coo(problem):
    rows, columns = validate_shape(problem["shape"])
    matrix = problem["dense"]
    if len(matrix) != rows:
        raise ValueError("dense 的行数必须等于 shape 中的行数")
    row_indices, indices, data = [], [], []
    for row, row_values in enumerate(matrix):
        if not isinstance(row_values, list) or len(row_values) != columns:
            raise ValueError(f"dense 第 {row} 行必须是长度为 {columns} 的数组")
        for column, value in enumerate(finite_values(row_values, f"dense 第 {row} 行")):
            if value != 0.0:
                row_indices.append(row)
                indices.append(column)
                data.append(value)
    return {
        "shape": problem["shape"], "x": problem["x"],
        "row_indices": row_indices, "indices": indices, "data": data,
    }


def compute(problem, *, tune=False, reuse=1, optimizer=None):
    input_started = perf_counter_ns()
    if not isinstance(problem, dict):
        raise ValueError("输入必须是一个 JSON 对象")
    if EXPECTED_ENTRIES_FIELD in problem:
        problem = problem.copy()
        expected_entries = problem.pop(EXPECTED_ENTRIES_FIELD)
        if type(expected_entries) is not int or expected_entries < 0:
            raise ValueError("expected_stored_entries 必须是非负整数")
    else:
        expected_entries = None
    if problem.keys() not in (
        FIELDS.keys(), COO_FIELDS.keys(), DENSE_FIELDS.keys(), PATTERN_FIELDS.keys(),
        {"shape", "x", "diagonals"},
    ):
        raise ValueError("需要 shape、x，以及 dense、CSR、COO 或 diagonals（可选 overrides）参数")
    if any(not isinstance(value, list) for value in problem.values()):
        raise ValueError("输入对象的每个字段都必须是数组")
    if "dense" in problem:
        input_format = "dense"
        problem = dense_to_coo(problem)
    elif "diagonals" in problem:
        input_format = "diagonals"
        problem = pattern_to_coo(problem)
    else:
        input_format = "CSR" if "indptr" in problem else "COO"
    indices = problem["indices"]
    rows, values, vector = validate_values(problem["shape"], indices, problem["data"], problem["x"])
    nnz = len(values)
    indptr = problem.get("indptr")
    row_indices = problem.get("row_indices")
    if indptr is not None:
        validate_indptr(indptr, rows, nnz)
    else:
        if len(row_indices) != nnz:
            raise ValueError("row_indices 和 data 的长度必须相等")
        validate_indices(row_indices, rows, "row_indices")
    if expected_entries is not None and nnz != expected_entries:
        raise ValueError(f"预期存储项数为 {expected_entries}，实际为 {nnz}，请检查矩阵输入")

    input_ns = perf_counter_ns() - input_started
    input_details = {
        "input_format": input_format,
        "input_preparation_ns": input_ns,
    }
    if input_format == "dense":
        rows, columns = problem["shape"]
        input_details["dense_cells"] = rows * columns
        input_details["density"] = nnz / (rows * columns) if rows and columns else 0.0

    if optimizer is not None:
        result = optimizer(rows, indptr, row_indices, indices, values, vector)
        if "optimization" in result:
            report = result["optimization"]
            input_details["amortized_with_input_ns"] = (
                report["winner"]["amortized_ns"] + input_ns / report["task"]["expected_reuse"]
            )
        return result | input_details

    if tune:
        if type(reuse) is not int or reuse < 1:
            raise ValueError("reuse 必须是正整数")
        result = tune_spmv(rows, indptr, row_indices, indices, values, vector, reuse)
        winner = min(result["tuning"]["candidates"], key=lambda entry: entry["amortized_ns"])
        return result | input_details | {
            "shape": problem["shape"], "stored_entries": nnz,
            "amortized_with_input_ns": winner["amortized_ns"] + input_ns / reuse,
        }

    diagonals = None
    # Even one diagonal would exceed the slot budget below this density.
    if nnz and 4 * rows <= 5 * nnz:
        diagonals = try_dia(rows, indptr, row_indices, indices, values)

    if diagonals:
        result = dia_diagonal_accumulate(rows, diagonals, vector)
        selected_format, kernel = "DIA", "dia_diagonal_accumulate"
        reason = f"矩阵分布在 {len(diagonals)} 条对角线上，填充后需要 {rows * len(diagonals)} 个槽位"
    elif nnz < rows + 1:
        if row_indices is None:
            row_indices = rows_from_csr(indptr) if nnz else ()
        result = coo_scatter(rows, row_indices, indices, values, vector)
        selected_format, kernel = "COO", "coo_scatter"
        reason = f"存储项数 {nnz} 少于 CSR 的 {rows + 1} 个行指针"
    else:
        if indptr is None:
            indptr, indices, values = coo_to_csr(rows, row_indices, indices, values)
        result = csr_row_dot(indptr, indices, values, vector)
        selected_format, kernel = "CSR", "csr_row_dot"
        reason = "未选用 DIA，且 CSR 行指针数不超过 COO 行坐标数，按行计算点积"
    return input_details | {
        "y": validate_result(result),
        "format": selected_format,
        "kernel": kernel,
        "reason": reason,
        "shape": problem["shape"],
        "stored_entries": nnz,
    }


class DeepSeekClient:
    def __init__(self, api_key, model):
        self.api_key = api_key
        self.model = model
        self.usage = {}

    def complete(self, messages, *, tool=SPMV_TOOL, force_tool=False):
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": [tool],
            "thinking": {"type": "disabled"},
            "max_tokens": 8192,
        }
        if force_tool:
            payload["tool_choice"] = {
                "type": "function", "function": {"name": tool["function"]["name"]},
            }
        request = Request(
            "https://api.deepseek.com/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=60) as response:
                completion = json.load(response)
        except HTTPError as error:
            raise RuntimeError(f"DeepSeek API 返回 HTTP {error.code}（{error.reason}）") from None
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"连接 DeepSeek API 失败：{error}") from None

        try:
            choice = completion["choices"][0]
            message = choice["message"]
            finish_reason = choice["finish_reason"]
            if not isinstance(message, dict) or message.get("role") != "assistant":
                raise TypeError
        except (IndexError, KeyError, TypeError):
            raise RuntimeError("DeepSeek API 返回了无效的响应结构") from None
        if finish_reason == "length":
            raise RuntimeError("DeepSeek 输出达到长度上限，请缩短输入或使用 --input")
        if finish_reason not in {"stop", "tool_calls"}:
            raise RuntimeError(f"DeepSeek 未完成请求（finish_reason={finish_reason}）")
        self.usage = completion.get("usage") or {}
        return message


def run_agent(prompt, client, max_rounds=4, *, tune=False, reuse=1, optimizer=None):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    if optimizer is not None:
        messages[0]["content"] += (
            " The tool runs iterative native kernel optimization. Explain its measured "
            "results, which variant won, and any failures. Never infer successful "
            "optimization from a failed or unverified candidate."
        )
    elif tune:
        messages[0]["content"] += (
            " The local tool benchmarks the candidates. Summarize its measured kernel "
            "and conversion times and hardware reference using the returned values. "
            "Describe the copy result as a bandwidth baseline, not a theoretical peak."
        )
    tool_results = []
    for _ in range(max_rounds):
        message = client.complete(messages)
        calls = message.get("tool_calls")
        if not calls:
            output = {"message": message.get("content") or "", "tool_results": tool_results}
            return output

        messages.append({"role": "assistant", "content": message.get("content"), "tool_calls": calls})
        for call in calls:
            try:
                call_id = call["id"]
                function = call["function"]
                name = function["name"]
                arguments = function["arguments"]
            except (KeyError, TypeError):
                raise RuntimeError("DeepSeek 返回了无效的工具调用结构") from None
            try:
                if call.get("type") != "function" or name != SPMV_TOOL["function"]["name"]:
                    raise ValueError("工具不可用")
                result = compute(json.loads(arguments), tune=tune, reuse=reuse, optimizer=optimizer)
            except (ValueError, TypeError, RuntimeError) as error:
                result = {"error": str(error)}
            tool_results.append(result)
            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": json.dumps(result, ensure_ascii=False, allow_nan=False),
            })

    return {"message": "已达到工具调用轮数上限。", "tool_results": tool_results}


def main():
    parser = argparse.ArgumentParser(description="用 DeepSeek 调用本地自适应 SpMV 算子")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="交给 DeepSeek 处理的自然语言请求")
    source.add_argument("--input", metavar="PATH",
                        help="读取稠密、CSR、COO 或对角线描述 JSON，使用 - 从标准输入读取")
    source.add_argument("--train-format-tree", type=Path, metavar="PATH",
                        help="从 --memory 训练格式决策树并写到新 JSON 文件")
    parser.add_argument("--model", default=os.getenv("DEEPSEEK_MODEL") or "deepseek-flash")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tune", action="store_true", help="实测已有内核并对比本机内存拷贝基准")
    mode.add_argument("--optimize", action="store_true", help="迭代生成、编译、校验并测量 C 内核")
    parser.add_argument("--search", choices=["deepseek", "grid", "compare"], default="deepseek",
                        help="--optimize 的搜索方式，可离线固定搜索或对比两种策略")
    parser.add_argument("--reuse", type=int, default=1, help="调优时预计用同一矩阵计算的次数")
    parser.add_argument("--rounds", type=int, choices=range(1, 9), default=3,
                        help="--optimize 时每种策略在共同基线之后的提案轮数")
    parser.add_argument("--threads", type=int, nargs="+", choices=(1, 2, 4),
                        help="--optimize 的线程数候选，默认 1 2 4，总是保留 1 线程对照")
    parser.add_argument("--memory", metavar="PATH", help="--optimize 读取和保存经验的本地 SQLite 文件")
    parser.add_argument("--reuse-memory-result", action="store_true",
                        help="完全相同的矩阵和调优条件命中时，只重新验证历史赢家")
    parser.add_argument("--format-tree", type=Path, metavar="PATH",
                        help="根据已训练的决策树提前测试推荐格式")
    args = parser.parse_args()
    if args.reuse < 1:
        parser.error("--reuse 必须是正整数")
    if args.search != "deepseek" and not args.optimize:
        parser.error("--search grid/compare 需要 --optimize")
    if args.search in ("grid", "compare") and args.input is None:
        parser.error("--search grid/compare 需要 --input，以便从同一份结构化矩阵开始")
    if args.threads is not None and not args.optimize:
        parser.error("--threads 需要 --optimize")
    if args.memory is not None and not (args.optimize or args.train_format_tree):
        parser.error("--memory 需要 --optimize 或 --train-format-tree")
    if args.train_format_tree and (not args.memory or args.optimize or args.tune):
        parser.error("--train-format-tree 需要 --memory，并单独运行")
    if (args.reuse_memory_result or args.format_tree) and (not args.optimize or not args.memory):
        parser.error("--reuse-memory-result 和 --format-tree 需要 --optimize 与 --memory")
    if args.reuse_memory_result and args.search == "compare":
        parser.error("--search compare 必须实测两个搜索过程")
    thread_counts = tuple(sorted({1, *(args.threads or (2, 4))}))

    try:
        memory = None
        if args.memory is not None:
            from spmv_memory import TuningMemory

            memory = TuningMemory(args.memory, Path(__file__).with_name("spmv_codegen.py"))
        if args.train_format_tree:
            from spmv_tree import train

            model = train(memory)
            with args.train_format_tree.open("x", encoding="utf-8") as file:
                json.dump(model, file, ensure_ascii=False, indent=2)
                file.write("\n")
            print(json.dumps({"model": str(args.train_format_tree),
                              **{key: model[key] for key in ("training_samples", "structures", "holdout")}},
                             ensure_ascii=False))
            return 0
        client = None
        optimizer = None
        if args.prompt is not None or (args.optimize and args.search != "grid"):
            api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
            if not api_key:
                raise ValueError("请先设置 DEEPSEEK_API_KEY")
            client = DeepSeekClient(api_key, args.model)
        if args.optimize:
            from spmv_codegen import compare_searches, optimize

            model = None
            if args.format_tree:
                from spmv_tree import load_model

                model = load_model(args.format_tree, memory.environment)
            optimizer = partial(
                compare_searches if args.search == "compare" else partial(optimize, search=args.search),
                client, reuse=args.reuse, rounds=args.rounds,
                rows_from_csr=rows_from_csr, coo_to_csr=coo_to_csr,
                time_operation=time_operation, measure_copy_bandwidth=measure_copy_bandwidth,
                thread_counts=thread_counts, memory=memory, reuse_memory=args.reuse_memory_result,
                format_tree=model,
            )

        options = {"tune": args.tune, "reuse": args.reuse, "optimizer": optimizer}
        if args.input == "-":
            output = compute(json.load(sys.stdin), **options)
        elif args.input is not None:
            with open(args.input, encoding="utf-8") as file:
                output = compute(json.load(file), **options)
        else:
            if not args.prompt.strip():
                raise ValueError("--prompt 不能为空")
            output = run_agent(args.prompt, client, **options)
        print(json.dumps(output, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
