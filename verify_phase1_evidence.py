"""Recompute the versioned Phase 1 validation results without models or data downloads."""

import argparse
import csv
from hashlib import sha256
import itertools
import json
from math import isclose
from pathlib import Path

from summarize_seed_robustness import build_summary

EVIDENCE = Path(__file__).resolve().parent / "evidence"
MODELS = ("cnn", "mamba", "transformer", "cnn_mamba")
CLASSES = ("N", "S", "V", "F", "Q")
SNR_DB = (24, 12, 6, 0, -6)
NOISE_SEEDS = (20261201, 20261202, 20261203)
SEED_RUNS = ("linux-cpu", "linux-cpu-seed-20261128")


def read_json(path):
    return json.loads((EVIDENCE / path).read_text(encoding="utf-8"))


def read_csv(path):
    with (EVIDENCE / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return sha256((EVIDENCE / path).read_bytes()).hexdigest()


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


def check_split(manifest, split):
    for name in ("records.csv", "symbols.csv"):
        require(digest(f"audit/{name}") == split["audit_sha256"][name], f"Audit hash mismatch: {name}")
    records = {row["record_id"]: row for row in read_csv("audit/records.csv")
               if row["strict_pair"] == "True"}
    require(len(manifest) == len(records) and {row["record_id"] for row in manifest} == records.keys(),
            "Manifest differs from the audited two-lead cohort")
    membership = {fold: set() for fold in ("train", "validation", "test")}
    for row in manifest:
        audited = records[row["record_id"]]
        channels = f"{row['mlii_channel']} {row['v1_channel']}"
        require(row["patient_id"] == audited["patient_id"] and channels == audited["strict_channel_order"],
                f"Patient or lead order differs from audit for record {row['record_id']}")
        membership[row["split"]].add(row["patient_id"])
    union = set.union(*membership.values())
    require(len(union) == sum(map(len, membership.values())), "Patient leakage")
    require({k: len(v) for k, v in membership.items()} == split["patient_counts"], "Wrong patient counts")
    return records, membership


def check_development_support(manifest, records):
    support_rows = read_csv("split/support.csv")
    by_fold = {}
    for fold in ("train", "validation"):
        audited = [records[row["record_id"]] for row in manifest if row["split"] == fold]
        saved = [(row["label"], int(row["beats"]), int(row["contributing_patients"]))
                 for row in support_rows if row["split"] == fold and row["kind"] == "class"]
        expected = []
        for label in CLASSES:
            beats = sum(int(row[label]) for row in audited)
            patients = {row["patient_id"] for row in audited if int(row[label]) > 0}
            expected.append((label, beats, len(patients)))
        require(saved == expected, f"Wrong audited class support for {fold}")
        by_fold[fold] = {label: beats for label, beats, _ in expected}
    return by_fold


def check_checkpoint_links(models, checkpoint_hashes):
    require(models.keys() == checkpoint_hashes.keys(), "Missing model checkpoint hash")
    for name, model in models.items():
        if "checkpoint_sha256" in model:
            require(model["checkpoint_sha256"] == checkpoint_hashes[name],
                    f"{name}: clean and noise checkpoints differ")


def check_reproduction(run_dir, clean, noisy):
    candidate_clean_bytes = (run_dir / "validation.json").read_bytes()
    candidate_clean = json.loads(candidate_clean_bytes)
    common_fields = ("scope", "manifest_sha256", "classes", "torch", "threads", "batch_size")
    clean_fields = (*common_fields, "seed", "epochs", "optimizer", "selection", "training_class_counts",
                    "training_weights")
    for field in clean_fields:
        require(candidate_clean.get(field) == clean[field], f"Clean rerun differs in {field}")
    reference_aug = clean.get("training_augmentation", {})
    candidate_aug = candidate_clean.get("training_augmentation", {})
    if reference_aug.get("enabled", False) or candidate_aug.get("enabled", False):
        require(candidate_aug == reference_aug, "Clean rerun differs in training augmentation")

    models = candidate_clean["models"]
    require(models.keys() == clean["models"].keys(), "Clean rerun has different models")
    for name, reference in clean["models"].items():
        require(models[name]["epoch"] == reference["epoch"], f"Clean rerun selected a different epoch for {name}")
        require(models[name]["confusion"] == reference["confusion"], f"Clean rerun matrix differs for {name}")

    candidate_noisy = json.loads((run_dir / "noise_validation.json").read_text(encoding="utf-8"))
    noise_fields = (*common_fields, "validation_beats", "validation_patients", "noise",
                    "snr_domain", "shared_draws", "snr_db", "seeds", "numpy")
    for field in noise_fields:
        require(candidate_noisy.get(field) == noisy[field], f"Noise rerun differs in {field}")
    reference_sha = candidate_noisy["reference_sha256"]
    published_sha = noisy["reference_sha256"]
    require(reference_sha in (sha256(candidate_clean_bytes).hexdigest(), published_sha),
            "Noise rerun references neither clean result")
    check_checkpoint_links(models, candidate_noisy["checkpoint_sha256"])
    if reference_sha == published_sha:
        check_checkpoint_links(clean["models"], candidate_noisy["checkpoint_sha256"])

    candidate_trials = {}
    for trial in candidate_noisy["trials"]:
        key = trial["model"], trial["snr_db"], trial["seed"]
        require(key not in candidate_trials, f"Duplicate noise rerun trial {key}")
        candidate_trials[key] = trial["confusion"]
    reference_trials = {(trial["model"], trial["snr_db"], trial["seed"]): trial["confusion"]
                        for trial in noisy["trials"]}
    require(candidate_trials.keys() == reference_trials.keys(), "Noise rerun has different trial coverage")
    for key, matrix in reference_trials.items():
        require(candidate_trials[key] == matrix, f"Noise rerun matrix differs for {key}")


def check_seed_summary():
    comparison = EVIDENCE / "model-comparison"
    path = comparison / "training-seed-summary.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    calculated = build_summary([comparison / name for name in SEED_RUNS])
    require(saved == calculated, "Training-seed summary differs from its source evidence")


def verify(run_dir=None, *, audit_dir=None):
    check_seed_summary()
    manifest = read_csv("split/mitbih_v1.csv")
    split = read_json("split/protocol.json")
    comparison = audit_dir if audit_dir is not None else EVIDENCE / "model-comparison"
    clean_bytes = (comparison / "validation.json").read_bytes()
    clean = json.loads(clean_bytes)
    noisy = json.loads((comparison / "noise_validation.json").read_text(encoding="utf-8"))
    manifest_sha = digest("split/mitbih_v1.csv")
    require(all(x["manifest_sha256"] == manifest_sha for x in (split, clean, noisy)), "Manifest hash mismatch")
    clean_sha = sha256(clean_bytes).hexdigest()
    require(noisy["reference_sha256"] == clean_sha, "Noise evidence references a different clean run")
    require(clean["scope"] == noisy["scope"] == "development validation only", "Invalid result scope")
    require(tuple(clean["classes"]) == tuple(noisy["classes"]) == CLASSES, "Class order mismatch")
    require(set(clean["models"]) == set(MODELS), "Missing model")
    check_checkpoint_links(clean["models"], noisy["checkpoint_sha256"])

    records, membership = check_split(manifest, split)
    supports = check_development_support(manifest, records)
    require(clean["training_class_counts"] == supports["train"], "Wrong training class counts")
    support = [supports["validation"][label] for label in CLASSES]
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
    require(tuple(levels) == SNR_DB and tuple(seeds) == NOISE_SEEDS, "Wrong frozen noise conditions")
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
    if run_dir is not None:
        check_reproduction(run_dir, clean, noisy)
        print(f"Rerun matched {len(MODELS)} selected clean matrices and all {len(scores)} noise matrices")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-run", type=Path, metavar="DIR",
                        help="Compare the regenerated matrices in DIR with the audited run")
    parser.add_argument("--audit-run", type=Path, metavar="DIR",
                        help="Audit DIR against the frozen split and use it as the optional comparison reference")
    args = parser.parse_args()
    verify(args.compare_run, audit_dir=args.audit_run)
