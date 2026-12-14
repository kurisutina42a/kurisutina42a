"""Local history for warm-starting native SpMV tuning."""

import hashlib
from array import array
import json
import math
import platform
import sqlite3
import subprocess
from contextlib import closing

FEATURE_NAMES = ("log_rows", "log_columns", "log_mean_row", "log_typical_row", "log_max_row",
                 "nonempty_fraction", "typical_fraction", "input_is_coo", "log_reuse",
                 "max_allowed_threads")


def matrix_fingerprint(shape, offsets, indices, values):
    digest = hashlib.sha256()
    digest.update(array("Q", shape).tobytes())
    for kind, sequence in (("Q", offsets), ("Q", indices), ("d", values)):
        digest.update(array("Q", [len(sequence)]).tobytes())
        for start in range(0, len(sequence), 8192):
            digest.update(array(kind, sequence[start:start + 8192]).tobytes())
    return digest.hexdigest()


def tree_features(profile):
    return [*profile["features"], int(profile["layout"] == "COO"),
            math.log2(profile["reuse"]), max(profile["threads"])]


def environment_key(code_path):
    compiler = subprocess.run(["cc", "--version"], capture_output=True, text=True,
                              check=True, timeout=10).stdout
    fields = (
        platform.system(), platform.machine(), platform.node(), platform.python_version(),
        compiler, "fp64-size_t",
        hashlib.sha256(code_path.read_bytes()).hexdigest(),
        hashlib.sha256(code_path.with_name("spmv_agent.py").read_bytes()).hexdigest(),
    )
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def matrix_profile(task, layout):
    rows, columns = task["shape"]
    mean = task["mean_entries_per_row"]
    common = task["common_row_lengths"]
    typical, count = common[0] if common else (0, 0)
    return {
        "layout": layout,
        "features": [
            math.log2(1 + rows), math.log2(1 + columns), math.log2(1 + mean),
            math.log2(1 + typical), math.log2(1 + task["max_entries_per_row"]),
            task["nonempty_rows"] / max(rows, 1),
            count / max(rows, 1),
        ],
    }


class TuningMemory:
    """Keep a snapshot for lookup and append completed runs transactionally."""

    def __init__(self, path, code_path):
        self.path = path
        try:
            self.environment = environment_key(code_path)
            with closing(sqlite3.connect(path, timeout=10)) as connection, connection:
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS tuning_runs (
                        id INTEGER PRIMARY KEY,
                        environment TEXT NOT NULL,
                        profile TEXT NOT NULL,
                        candidates TEXT NOT NULL
                    )"""
                )
                self.records = connection.execute(
                    """SELECT id, profile, candidates FROM tuning_runs
                       WHERE environment = ? ORDER BY id DESC LIMIT 128""",
                    (self.environment,),
                ).fetchall()
        except (sqlite3.Error, subprocess.SubprocessError) as error:
            raise RuntimeError(f"无法加载 SpMV 经验库：{error}") from error

    def recall(self, profile, reuse, task, validate, baseline):
        matches = []
        for record_id, encoded_profile, encoded_candidates in self.records:
            try:
                previous = json.loads(encoded_profile)
                if previous["layout"] != profile["layout"]:
                    continue
                gaps = [
                    abs(a - b) for a, b in zip(
                        previous["features"], profile["features"], strict=True
                    )
                ]
                if not all(math.isfinite(gap) for gap in gaps) or not gaps:
                    continue
                if max(gaps[:2]) > 1.5 or max(gaps[2:5]) > 1.0 or max(gaps[5:]) > 0.3:
                    continue
                matches.append((sum(gaps) / len(gaps), record_id, json.loads(encoded_candidates)))
            except (KeyError, TypeError, ValueError):
                continue
        recalled = []
        seen = {json.dumps(baseline, sort_keys=True)}
        for distance, record_id, candidates in sorted(matches, key=lambda item: (item[0], -item[1])):
            if not isinstance(candidates, list):
                continue
            ranked = []
            for candidate in candidates:
                try:
                    config = dict(candidate["config"])
                    if config.get("format") == "ELL":
                        config.pop("ell_width", None)
                    config = validate(config, task)
                    kernel, setup = candidate["kernel_ns"], candidate["preparation_ns"]
                    if not (math.isfinite(kernel) and kernel > 0 and math.isfinite(setup) and setup >= 0):
                        continue
                    ranked.append((kernel + setup / reuse, config))
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
            for estimate, config in sorted(ranked, key=lambda item: item[0]):
                key = json.dumps(config, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                recalled.append({
                    "config": config, "record_id": record_id, "distance": distance,
                    "historical_amortized_ns": estimate,
                })
                if len(recalled) == 2:
                    return recalled
        return recalled

    def exact(self, profile, task, validate):
        for record_id, encoded_profile, encoded_candidates in self.records:
            try:
                previous = json.loads(encoded_profile)
                if any(previous.get(key) != profile[key] for key in
                       ("layout", "fingerprint", "reuse", "threads")):
                    continue
                ranked = []
                for entry in json.loads(encoded_candidates):
                    config = dict(entry["config"])
                    if config.get("format") == "ELL":
                        config.pop("ell_width", None)
                    config = validate(config, task)
                    score = entry["kernel_ns"] + entry["preparation_ns"] / profile["reuse"]
                    if math.isfinite(score) and score > 0:
                        ranked.append((score, config))
                if ranked:
                    score, config = min(ranked, key=lambda item: item[0])
                    return {"config": config, "record_id": record_id, "historical_amortized_ns": score}
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
        return None

    def training_rows(self):
        rows = []
        # Keep the latest observation of each matrix and tuning condition.
        seen = set()
        for _, encoded_profile, encoded_candidates in self.records:
            try:
                profile = json.loads(encoded_profile)
                fingerprint = profile["fingerprint"]
                group = (fingerprint, profile["layout"], profile["reuse"], tuple(profile["threads"]))
                if group in seen:
                    continue
                timings = {}
                for entry in json.loads(encoded_candidates):
                    label = entry["config"]["format"]
                    score = entry["kernel_ns"] + entry["preparation_ns"] / profile["reuse"]
                    if label in {"CSR", "COO", "BSR", "HYB", "ELL"} and math.isfinite(score) and score > 0:
                        timings[label] = min(score, timings.get(label, math.inf))
                if len(timings) >= 2:
                    rows.append((tuple(profile["features"]), tree_features(profile),
                                 min(timings, key=timings.get)))
                    seen.add(group)
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
        return rows

    def remember(self, profile, history):
        candidates = [
            {key: entry[key] for key in ("config", "kernel_ns", "preparation_ns")}
            for entry in history if entry["status"] == "verified"
        ]
        try:
            with closing(sqlite3.connect(self.path, timeout=10)) as connection, connection:
                cursor = connection.execute(
                    "INSERT INTO tuning_runs (environment, profile, candidates) VALUES (?, ?, ?)",
                    (self.environment, json.dumps(profile), json.dumps(candidates)),
                )
                return cursor.lastrowid
        except sqlite3.Error as error:
            raise RuntimeError(f"无法写入 SpMV 经验库：{error}") from error
