import difflib
import json
from contextlib import ExitStack
from uuid import uuid4

from .deepseek import choose, client_for
from .core import environment, record
from .spmv import FRAMEWORKS, benchmark, generate_matrix, prepare, verify


def execute(db, root, task):
    run = f"{task.id}-{uuid4().hex[:12]}"
    directory = root / run
    directory.mkdir()

    def event(state, detail=""):
        record(db, run, task.id, state, detail)

    event("CREATED")
    try:
        (directory / "task.json").write_text(task.model_dump_json(indent=2))
        event("PLANNING")
        if task.framework not in FRAMEWORKS:
            raise ValueError(f"Unknown framework: {task.framework}")
        adapter = FRAMEWORKS[task.framework]
        client = client_for(task.planner.model) if task.planner else None
        remaining = list(dict.fromkeys(task.candidates))
        decisions = []
        host = environment()
        event("ANALYZING")
        args, reference = prepare(*generate_matrix(task.matrix))
        edge = prepare([0, 0, 2, 3], [0, 3, 1], [1, -2, 3], [2, 1, 0, 4])
        sources, results, valid = {}, {}, {}
        widths = [1] if client else [1, *remaining]
        with ExitStack() as stack:
            while True:
                event("GENERATING", str(widths))
                kernels = {}
                event("BUILDING")
                for width in widths:
                    source = adapter.source(width).rstrip() + "\n"
                    sources[width] = source
                    try:
                        kernel, _ = stack.enter_context(adapter.build(directory, width, source))
                        kernels[width] = kernel
                    except (RuntimeError, OSError) as exc:
                        if width == 1:
                            raise
                        results[width] = dict(status="build_failed", error=str(exc))
                event("VERIFYING")
                for width, kernel in kernels.items():
                    try:
                        error = verify(kernel, [(args, reference), edge])
                    except ValueError as exc:
                        if width == 1:
                            raise
                        results[width] = dict(status="incorrect", error=str(exc))
                        continue
                    results[width] = dict(status="verified", relative_l2=error)
                    valid[width] = kernel
                event("BENCHMARKING")
                timings = benchmark(valid, args, task)
                for width, timing in timings.items():
                    speedup = timings[1]["median_ns"] / timing["median_ns"]
                    results[width].update(timing, speedup=speedup)
                if not client or not remaining or len(decisions) >= task.planner.rounds:
                    break
                decision = choose(client, task, host, results, remaining, event)
                decisions.append(decision)
                remaining.remove(decision["unroll"])
                widths = [decision["unroll"]]
        event("REVIEW")
        best = min(timings, key=lambda width: timings[width]["median_ns"])
        if best != 1:
            patch = difflib.unified_diff(
                sources[1].splitlines(True), sources[best].splitlines(True),
                "a/kernel_1.c", "b/kernel_1.c")
            (directory / "best.patch").write_text("".join(patch))
        report = dict(run=run, task=task.model_dump(), host=host, flags="-O3 -ffp-contract=off",
                      results=results, best_unroll=best, speedup=results[best]["speedup"])
        if client:
            report["model_invocations"] = decisions
        (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        event("COMPLETED" if len(valid) > 1 else "NEEDS_REVIEW")
        return report
    except KeyboardInterrupt:
        event("CANCELLED")
        raise
    except Exception as exc:
        event("FAILED", str(exc))
        raise
