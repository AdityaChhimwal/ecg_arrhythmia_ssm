"""Measure the training-majority reference on the development validation patients."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_mitbih import CLASSES, write_csv
from split_mitbih import check_manifest, read_rows


def evaluate_confusion(confusion):
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    correct = confusion.diagonal()
    rows = []
    for label, true_count, predicted_count, true_positives in zip(CLASSES, support, predicted, correct, strict=True):
        rows.append(dict(
            label=label, support=int(true_count), predicted=int(predicted_count),
            precision=float(true_positives / predicted_count) if predicted_count else 0.0,
            recall=float(true_positives / true_count) if true_count else None,
            f1=float(2 * true_positives / (true_count + predicted_count)) if true_count else None,
        ))
    included = [r for r in rows if r["support"] > 0]
    if not included:
        raise ValueError("Score cannot be computed without a supported class")
    return dict(
        accuracy=float(correct.sum() / support.sum()),
        macro_f1=float(np.mean([r["f1"] for r in included])),
        balanced_accuracy=float(np.mean([r["recall"] for r in included])),
        averaged_classes=[r["label"] for r in included],
        per_class=rows,
    )


def labels_for(cache, manifest, fold):
    labels = []
    for row in manifest:
        if row["split"] == fold:
            with np.load(cache / fold / f"{row['record_id']}.npz", allow_pickle=False) as record:
                labels.append(record["y"])
    result = np.concatenate(labels)
    if np.any(result >= len(CLASSES)):
        raise ValueError(f"Unexpected class index in {fold}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("outputs/beats"))
    parser.add_argument("--manifest", type=Path, default=Path("evidence/split/mitbih_v1.csv"))
    parser.add_argument("--out", type=Path, default=Path("evidence/majority"))
    args = parser.parse_args()
    manifest = read_rows(args.manifest)
    check_manifest(manifest)
    manifest_hash = sha256(args.manifest.read_bytes()).hexdigest()
    config = json.loads((args.cache / "protocol.json").read_text())
    if manifest_hash != config["manifest_sha256"] or config["classes"] != list(CLASSES):
        raise ValueError("Preprocessing cache belongs to a different manifest or label mapping")
    train = labels_for(args.cache, manifest, "train")
    validation = labels_for(args.cache, manifest, "validation")
    train_counts = np.bincount(train, minlength=len(CLASSES))
    majority = train_counts.argmax()
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    confusion[:, majority] = np.bincount(validation, minlength=len(CLASSES))
    metrics = dict(
        model="training-majority", split="validation", manifest_sha256=manifest_hash,
        always_predicts=CLASSES[majority], train_beats=len(train), validation_beats=len(validation),
        **evaluate_confusion(confusion),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_csv(args.out / "confusion.csv", [
        {"true_label": label, **dict(zip(CLASSES, values.tolist(), strict=True))}
        for label, values in zip(CLASSES, confusion, strict=True)
    ])
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
