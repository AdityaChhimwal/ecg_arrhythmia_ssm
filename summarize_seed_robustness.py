"""Summarize matched clean and noise evidence across training seeds."""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import fmean

MODELS = ("cnn", "mamba", "transformer", "cnn_mamba")


def matrix_metrics(confusion):
    if len(confusion) != 5 or any(len(row) != 5 for row in confusion):
        raise ValueError("Expected a five-class confusion matrix")
    if any(type(value) is not int or value < 0 for row in confusion for value in row):
        raise ValueError("Confusion counts must be non-negative integers")
    support = [sum(row) for row in confusion]
    if any(count < 1 for count in support):
        raise ValueError("Every class must have validation support")
    predicted = [sum(column) for column in zip(*confusion, strict=True)]
    recall = [confusion[index][index] / support[index] for index in range(5)]
    f1 = [2 * confusion[index][index] / (support[index] + predicted[index]) for index in range(5)]
    return {
        "accuracy": sum(confusion[index][index] for index in range(5)) / sum(support),
        "balanced_accuracy": fmean(recall),
        "macro_f1": fmean(f1),
    }, tuple(support)


def check_matrix_metrics(saved, confusion, kind, model):
    calculated, support = matrix_metrics(confusion)
    display_names = {"accuracy": "accuracy", "balanced_accuracy": "balanced accuracy",
                     "macro_f1": "macro-F1"}
    for name, value in calculated.items():
        if not isclose(saved[name], value, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Wrong {kind} {display_names[name]} for {model}")
    return support


def read_run(directory):
    clean_path = directory / "validation.json"
    noise_path = directory / "noise_validation.json"
    clean_bytes = clean_path.read_bytes()
    clean = json.loads(clean_bytes)
    noise = json.loads(noise_path.read_text(encoding="utf-8"))
    if noise["reference_sha256"] != sha256(clean_bytes).hexdigest():
        raise ValueError(f"Noise evidence does not reference its clean run: {directory}")
    if set(clean["models"]) != set(noise["checkpoint_sha256"]) or set(clean["models"]) != set(MODELS):
        raise ValueError(f"Run does not contain the four expected models: {directory}")
    for field in ("scope", "manifest_sha256", "classes", "torch", "threads", "batch_size"):
        if clean[field] != noise[field]:
            raise ValueError(f"Clean and noise differ in {field}: {directory}")
    clean_supports = set()
    for name, model in clean["models"].items():
        clean_supports.add(check_matrix_metrics(model["metrics"], model["confusion"], "clean", name))
        checkpoint = model.get("checkpoint_sha256")
        if checkpoint is not None and checkpoint != noise["checkpoint_sha256"][name]:
            raise ValueError(f"Clean and noise use different {name} checkpoints: {directory}")
    if len(clean_supports) != 1:
        raise ValueError(f"Clean models use different validation support: {directory}")
    clean_support = clean_supports.pop()
    if sum(clean_support) != noise["validation_beats"]:
        raise ValueError(f"Clean matrices do not match validation_beats: {directory}")
    for trial in noise["trials"]:
        support = check_matrix_metrics(trial, trial["confusion"], "noise", trial["model"])
        if support != clean_support:
            raise ValueError(f"Noise trial uses different validation support: {directory}")
    return clean_path, noise_path, clean, noise, clean_support


def distribution(values):
    return {"mean": fmean(values), "minimum": min(values), "maximum": max(values)}


def build_summary(directories):
    runs = [read_run(Path(directory)) for directory in directories]
    cleans = [run[2] for run in runs]
    noises = [run[3] for run in runs]
    if len({run[4] for run in runs}) != 1:
        raise ValueError("Training runs use different validation support")
    common_clean = ("scope", "manifest_sha256", "classes", "epochs", "optimizer", "selection")
    common_noise = ("scope", "manifest_sha256", "classes", "snr_db", "seeds", "noise", "snr_domain",
                    "shared_draws", "validation_beats", "validation_patients")
    for field in common_clean:
        if len({json.dumps(clean[field], sort_keys=True) for clean in cleans}) != 1:
            raise ValueError(f"Clean runs differ in {field}")
    for field in common_noise:
        if len({json.dumps(noise[field], sort_keys=True) for noise in noises}) != 1:
            raise ValueError(f"Noise runs differ in {field}")
    training_seeds = [clean["seed"] for clean in cleans]
    if len(set(training_seeds)) != len(training_seeds):
        raise ValueError("Training seeds must be unique")

    clean_wins = {name: 0 for name in MODELS}
    noise_wins = {name: 0 for name in MODELS}
    models = {}
    for clean in cleans:
        winner = max(MODELS, key=lambda name: clean["models"][name]["metrics"]["macro_f1"])
        clean_wins[winner] += 1
    for name in MODELS:
        clean_scores = [clean["models"][name]["metrics"]["macro_f1"] for clean in cleans]
        models[name] = {"clean_macro_f1": distribution(clean_scores), "noise_macro_f1": {}}

    trial_groups = {}
    collapses = []
    for clean, noise in zip(cleans, noises, strict=True):
        training_seed = clean["seed"]
        for trial in noise["trials"]:
            model = trial["model"]
            if model not in MODELS:
                raise ValueError(f"Unexpected model in noise trials: {model}")
            key = training_seed, trial["snr_db"], trial["seed"]
            group = trial_groups.setdefault(key, {})
            if model in group:
                raise ValueError(f"Duplicate paired trial: {key + (model,)}")
            group[model] = trial
            predictions = [sum(column) for column in zip(*trial["confusion"], strict=True)]
            nonzero = [index for index, count in enumerate(predictions) if count]
            if len(nonzero) == 1:
                collapses.append({"training_seed": training_seed, "noise_seed": trial["seed"],
                                  "snr_db": trial["snr_db"], "model": trial["model"],
                                  "predicted_class": clean["classes"][nonzero[0]],
                                  "beats": predictions[nonzero[0]]})
    expected_groups = {(training_seed, level, noise_seed)
                       for training_seed in training_seeds
                       for level in noises[0]["snr_db"]
                       for noise_seed in noises[0]["seeds"]}
    if set(trial_groups) != expected_groups or any(set(group) != set(MODELS)
                                                   for group in trial_groups.values()):
        raise ValueError("Incomplete paired trial coverage")
    for group in trial_groups.values():
        winner = max(MODELS, key=lambda name: group[name]["macro_f1"])
        noise_wins[winner] += 1
    for name in MODELS:
        for level in noises[0]["snr_db"]:
            scores = [group[name]["macro_f1"] for key, group in trial_groups.items() if key[1] == level]
            models[name]["noise_macro_f1"][str(level)] = distribution(scores)

    labels = [clean_path.parent.name for clean_path, _, _, _, _ in runs]
    if len(set(labels)) != len(labels):
        raise ValueError("Run directory names must be unique")
    source_sha256 = {}
    for clean_path, noise_path, _, _, _ in runs:
        label = clean_path.parent.name
        source_sha256[f"{label}/validation.json"] = sha256(clean_path.read_bytes()).hexdigest()
        source_sha256[f"{label}/noise_validation.json"] = sha256(noise_path.read_bytes()).hexdigest()
    return {
        "scope": cleans[0]["scope"],
        "manifest_sha256": cleans[0]["manifest_sha256"],
        "training_seeds": training_seeds,
        "noise_seeds": noises[0]["seeds"],
        "snr_db": noises[0]["snr_db"],
        "validation_beats": noises[0]["validation_beats"],
        "validation_patients": noises[0]["validation_patients"],
        "source_sha256": source_sha256,
        "clean_wins": clean_wins,
        "noise_trial_wins": noise_wins,
        "models": models,
        "single_class_predictions": sorted(collapses, key=lambda row: tuple(row.values())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Directories containing validation and noise JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = build_summary(args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Summarized {len(summary['training_seeds'])} training seeds and "
          f"{sum(summary['noise_trial_wins'].values())} paired noise trials")


if __name__ == "__main__":
    main()
