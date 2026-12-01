"""Recompute the versioned Phase 1 validation results without models or data downloads."""

import csv
from hashlib import sha256
import itertools
import json
from math import isclose
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent / "evidence"
MODELS = ("cnn", "mamba", "transformer", "cnn_mamba")
CLASSES = ("N", "S", "V", "F", "Q")


def read_json(path):
    return json.loads((EVIDENCE / path).read_text(encoding="utf-8"))


def read_csv(path):
    with (EVIDENCE / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_number(saved, calculated, label):
    require(isclose(float(saved), calculated, rel_tol=0, abs_tol=1e-12), label)


def score(matrix, support):
    n = len(CLASSES)
    require(len(matrix) == n and all(len(row) == n for row in matrix), "Wrong confusion shape")
    require(all(type(v) is int and v >= 0 for row in matrix for v in row), "Invalid confusion count")
    require([sum(row) for row in matrix] == support, "Wrong validation class support")
    predicted = [sum(col) for col in zip(*matrix, strict=True)]
    per_class = []
    for i, label in enumerate(CLASSES):
        hit, actual, returned = matrix[i][i], support[i], predicted[i]
        per_class.append(dict(label=label, support=actual, predicted=returned,
                              precision=hit / returned if returned else 0.0, recall=hit / actual,
                              f1=2 * hit / (actual + returned)))
    return dict(
        accuracy=sum(matrix[i][i] for i in range(n)) / sum(support),
        balanced_accuracy=sum(row["recall"] for row in per_class) / n,
        macro_f1=sum(row["f1"] for row in per_class) / n,
    ), per_class


def check_metrics(saved, calculated, prefix):
    for key, value in calculated.items():
        check_number(saved[key], value, f"{prefix}: wrong {key}")


def verify():
    manifest = read_csv("split/mitbih_v1.csv")
    split = read_json("split/protocol.json")
    clean = read_json("model-comparison/validation.json")
    noisy = read_json("model-comparison/noise_validation.json")
    manifest_sha = sha256((EVIDENCE / "split/mitbih_v1.csv").read_bytes()).hexdigest()
    require(all(x["manifest_sha256"] == manifest_sha for x in (split, clean, noisy)), "Manifest hash mismatch")
    clean_sha = sha256((EVIDENCE / "model-comparison/validation.json").read_bytes()).hexdigest()
    require(noisy["reference_sha256"] == clean_sha, "Noise evidence references a different clean run")
    require(clean["scope"] == noisy["scope"] == "development validation only", "Invalid result scope")
    require(tuple(clean["classes"]) == tuple(noisy["classes"]) == CLASSES, "Class order mismatch")
    require(set(clean["models"]) == set(noisy["checkpoint_sha256"]) == set(MODELS), "Missing model")

    membership = {fold: set() for fold in ("train", "validation", "test")}
    for row in manifest:
        membership[row["split"]].add(row["patient_id"])
    union = set.union(*membership.values())
    require(len(union) == sum(map(len, membership.values())), "Patient leakage")
    require({k: len(v) for k, v in membership.items()} == split["patient_counts"], "Wrong patient counts")
    supports = {row["label"]: int(row["beats"]) for row in read_csv("split/support.csv")
                if row["split"] == "validation" and row["kind"] == "class"}
    support = [supports[label] for label in CLASSES]
    require(sum(support) == noisy["validation_beats"], "Wrong validation count")
    require(len(membership["validation"]) == noisy["validation_patients"], "Wrong validation patient count")

    f1 = {}
    for name, model in clean["models"].items():
        metrics, classes = score(model["confusion"], support)
        check_metrics(model["metrics"], metrics, name)
        require(tuple(model["metrics"]["averaged_classes"]) == CLASSES, "Wrong macro-F1 coverage")
        for actual, expected in zip(model["metrics"]["per_class"], classes, strict=True):
            require(all(actual[k] == expected[k] for k in ("label", "support", "predicted")), "Wrong class counts")
            check_metrics(actual, {key: expected[key] for key in ("precision", "recall", "f1")}, name)
        history = model["history"]
        require(len(history) == clean["epochs"], "Incomplete training log")
        selected = max(range(len(history)), key=lambda i: history[i]["macro_f1"])
        require(model["epoch"] == selected + 1, "Wrong selected epoch")
        check_metrics(history[selected], metrics, name)
        f1[name] = metrics["macro_f1"]

    levels, seeds = noisy["snr_db"], noisy["seeds"]
    require(len(set(levels)) == len(levels) and len(set(seeds)) == len(seeds), "Duplicate conditions")
    scores = {}
    for trial in noisy["trials"]:
        key = trial["model"], trial["snr_db"], trial["seed"]
        require(key not in scores, f"Duplicate trial {key}")
        metrics, _ = score(trial["confusion"], support)
        check_metrics(trial, metrics, str(key))
        scores[key] = metrics["macro_f1"]
    require(set(scores) == set(itertools.product(MODELS, levels, seeds)), "Incomplete trial coverage")
    published = set()
    for summary in noisy["summary"]:
        model, level = summary["model"], summary["snr_db"]
        require((model, level) not in published, "Duplicate summary")
        published.add((model, level))
        mean = sum(scores[model, level, seed] for seed in seeds) / len(seeds)
        check_metrics(summary, dict(clean_macro_f1=f1[model], mean_macro_f1=mean,
                                    delta_macro_f1=mean - f1[model]), str((model, level)))
    require(published == set(itertools.product(MODELS, levels)), "Incomplete summary")
    print(f"Verified {len(manifest)} recordings, {len(MODELS)} clean results and {len(scores)} paired noise trials")


if __name__ == "__main__":
    verify()
