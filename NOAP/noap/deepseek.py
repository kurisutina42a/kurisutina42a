import json
import os
from time import monotonic

from spmv_agent import DeepSeekClient


def client_for(model=None):
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise ValueError("请先设置 DEEPSEEK_API_KEY")
    return DeepSeekClient(key, model or os.getenv("DEEPSEEK_MODEL") or "deepseek-flash")


def propose(client, remaining, context):
    tool = {
        "type": "function",
        "function": {
            "name": "choose_unroll",
            "description": "Choose one untested CSR SpMV loop unroll factor.",
            "parameters": {
                "type": "object",
                "properties": {
                    "unroll": {"type": "integer", "enum": remaining},
                    "reason": {"type": "string", "description": "简短解释选择依据"},
                },
                "required": ["unroll", "reason"],
            },
        },
    }
    messages = [
        {"role": "system", "content": "优化单线程 FP64 CSR SpMV，目标是最小化耗时。"
         "结合矩阵特征和已测结果，从可选展开倍数中选一个。调用 choose_unroll。"},
        {"role": "user", "content": json.dumps(context)},
    ]
    message = client.complete(messages, tool=tool, force_tool=True)
    try:
        call, = message["tool_calls"]
        function = call["function"]
        args = json.loads(function["arguments"])
        width, reason = args["unroll"], args["reason"]
        if (function["name"] != "choose_unroll" or type(width) is not int
                or width not in remaining or not isinstance(reason, str) or not reason.strip()):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise RuntimeError("DeepSeek 返回无效的候选参数") from None
    return width, reason


def choose(client, task, host, results, remaining, event):
    measurements = {
        width: {key: row[key] for key in ("status", "median_ns", "speedup") if key in row}
        for width, row in results.items()
    }
    context = dict(rows=task.matrix.rows, entries_per_row=task.matrix.entries_per_row,
                   arch=host["arch"], compiler=host["compiler"], measurements=measurements)
    entry = dict(provider="deepseek", model=client.model, agent="performance",
                 remaining=remaining.copy(), measurements=measurements)
    start = monotonic()
    try:
        width, reason = propose(client, remaining, context)
        entry.update(status="ok", unroll=width, reason=reason, usage=client.usage)
        return entry
    except Exception:
        entry["status"] = "failed"
        raise
    finally:
        entry["latency_ms"] = round((monotonic() - start) * 1000)
        event("MODEL_INVOCATION", json.dumps(entry, ensure_ascii=False))
