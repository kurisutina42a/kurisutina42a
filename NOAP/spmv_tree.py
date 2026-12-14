"""Train an explainable format classifier from verified SpMV timings."""

from collections import Counter
import json
import math
from random import Random

from spmv_memory import FEATURE_NAMES, tree_features


FORMATS = {"CSR", "COO", "BSR", "HYB", "ELL"}


def impurity(rows):
    counts = Counter(label for _, _, label in rows)
    return 1 - sum((count / len(rows)) ** 2 for count in counts.values())


def grow(rows, depth=0):
    labels = Counter(label for _, _, label in rows)
    leaf = {"format": min(labels, key=lambda label: (-labels[label], label)),
            "samples": len(rows), "labels": dict(sorted(labels.items()))}
    if depth == 4 or len(labels) == 1 or len(rows) < 4:
        return leaf
    best = None
    best_cost = len(rows) * impurity(rows) - 1e-12
    for index, name in enumerate(FEATURE_NAMES):
        values = sorted({features[index] for _, features, _ in rows})
        for lower, upper in zip(values, values[1:]):
            threshold = lower + (upper - lower) / 2
            left = [row for row in rows if row[1][index] <= threshold]
            right = [row for row in rows if row[1][index] > threshold]
            if min(len(left), len(right)) < 2:
                continue
            cost = len(left) * impurity(left) + len(right) * impurity(right)
            if cost < best_cost:
                best_cost = cost
                best = name, threshold, left, right
    if best is None:
        return leaf
    name, threshold, left, right = best
    return leaf | {"feature": name, "threshold": threshold,
                   "left": grow(left, depth + 1), "right": grow(right, depth + 1)}


def predict(model, features):
    node = model["tree"]
    trace = []
    while "feature" in node:
        name = node["feature"]
        observed = features[FEATURE_NAMES.index(name)]
        threshold = node["threshold"]
        left = observed <= threshold
        trace.append({"feature": name, "value": observed, "threshold": threshold,
                      "branch": "left" if left else "right"})
        node = node["left" if left else "right"]
    return {"format": node["format"], "leaf_samples": node["samples"], "path": trace}


def train(memory):
    rows = memory.training_rows()
    groups = sorted({group for group, _, _ in rows})
    if len(groups) < 2:
        raise ValueError("至少需要两个不同矩阵结构的调优记录，每份实测至少两个格式")
    holdout = None
    if len(groups) >= 5:
        Random(42).shuffle(groups)
        withheld = set(groups[:max(1, len(groups) // 5)])
        training = [row for row in rows if row[0] not in withheld]
        testing = [row for row in rows if row[0] in withheld]
        tree = {"tree": grow(training)}
        majority = tree["tree"]["format"]
        holdout = {
            "structures": len(withheld), "samples": len(testing),
            "accuracy": sum(predict(tree, features)["format"] == label
                            for _, features, label in testing) / len(testing),
            "majority_accuracy": sum(label == majority for _, _, label in testing) / len(testing),
        }
    return {
        "version": 1, "environment": memory.environment, "features": list(FEATURE_NAMES),
        "training_samples": len(rows), "structures": len(groups),
        "holdout": holdout, "tree": grow(rows),
    }


def load_model(path, environment):
    model = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(model, dict) or model.get("version") != 1
            or model.get("features") != list(FEATURE_NAMES) or model.get("environment") != environment):
        raise ValueError("决策树与本机、内核版本或特征列不匹配")

    def check(node, depth):
        if (depth > 4 or not isinstance(node, dict) or not isinstance(node.get("format"), str)
                or node["format"] not in FORMATS
                or type(node.get("samples")) is not int or node["samples"] < 1):
            raise ValueError("决策树节点无效")
        if "feature" in node:
            if (node["feature"] not in FEATURE_NAMES or type(node.get("threshold")) not in (int, float)
                    or not math.isfinite(node["threshold"]) or "left" not in node or "right" not in node):
                raise ValueError("决策树分裂条件无效")
            check(node["left"], depth + 1)
            check(node["right"], depth + 1)

    check(model.get("tree"), 0)
    return model
