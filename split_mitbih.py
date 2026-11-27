"""Freeze a deterministic patient split from the strict two-lead audit."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random

from audit_mitbih import CLASSES, patient_id, write_csv

FOLDS = ("train", "validation", "test")
FOLD_SIZES = (27, 6, 6)
SEED = 20261127
TRIALS = 60000
FUSION_HEAVY_PATIENTS = {"208", "213"}
MIN_VALIDATION_F_BEATS = 20
MIN_EVALUATION_S_BEATS = 100


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def check_manifest(rows, expected_records=None):
    records = set()
    folds_by_patient = {}
    for row in rows:
        name = row["record_id"]
        patient = row["patient_id"]
        fold = row["split"]
        if name in records or fold not in FOLDS or patient != patient_id(name):
            raise ValueError(f"Invalid or duplicate manifest row for {name}")
        if folds_by_patient.setdefault(patient, fold) != fold:
            raise ValueError(f"Patient leakage: {patient} spans multiple splits")
        records.add(name)
    if expected_records is not None and records != expected_records:
        raise ValueError("The manifest and strict cohort contain different records")
    if tuple(Counter(folds_by_patient.values())[fold] for fold in FOLDS) != FOLD_SIZES:
        raise ValueError("Unexpected split sizes")


def choose_folds(by_patient, raw_q_patients):
    # 217 supplies the cohort's only paced-fusion examples. Keep it in training.
    # 107 supplies the other paced case. Reserve that patient for the test.
    fixed = {"217": "train", "107": "test"}
    remaining = sorted(by_patient.keys() - fixed.keys())
    if len(remaining) + len(fixed) != sum(FOLD_SIZES) or not fixed.keys() <= by_patient.keys():
        raise ValueError("Unexpected strict cohort. Review the frozen split policy.")
    totals = sum(by_patient.values(), Counter())
    rng = Random(SEED)
    best = None
    best_score = float("inf")
    for _ in range(TRIALS):
        rng.shuffle(remaining)
        groups = [remaining[:26] + ["217"], remaining[26:32], remaining[32:] + ["107"]]
        if any(len(raw_q_patients.intersection(group)) < minimum for group, minimum in zip(groups, (2, 2, 1))):
            continue
        if any(sum(by_patient[p][label] > 0 for p in group) < 2 for group in groups for label in CLASSES):
            continue
        train, validation, test = groups
        if not (FUSION_HEAVY_PATIENTS.intersection(train) and FUSION_HEAVY_PATIENTS.intersection(test)):
            continue
        if sum(by_patient[p]["F"] for p in validation) < MIN_VALIDATION_F_BEATS:
            continue
        if any(sum(by_patient[p]["F"] > 0 for p in group) < 3 for group in groups):
            continue
        if any(sum(by_patient[p]["S"] for p in group) < MIN_EVALUATION_S_BEATS for group in (validation, test)):
            continue
        # Pace-derived Q is deliberately concentrated in two records. Balance
        # the other classes by absolute deviation from the target beat shares.
        score = sum(
            abs(sum(by_patient[p][label] for p in group) / totals[label] - len(group) / len(by_patient))
            for group in groups for label in CLASSES[:-1]
        )
        if score < best_score:
            best_score = score
            best = {patient: fold for fold, group in zip(FOLDS, groups) for patient in group}
    if best is None:
        raise ValueError("No patient split met the support constraints")
    return best


def build(audit_dir):
    records = [r for r in read_rows(audit_dir / "records.csv") if r["strict_pair"] == "True"]
    strict = {r["record_id"]: r for r in records}
    by_patient = defaultdict(Counter)
    for row in records:
        by_patient[row["patient_id"]].update({label: int(row[label]) for label in CLASSES})
    usable = [
        s for s in read_rows(audit_dir / "symbols.csv")
        if s["record_id"] in strict and s["disposition"] == "included"
    ]
    folds = choose_folds(by_patient, {s["patient_id"] for s in usable if s["symbol"] == "Q"})
    manifest = [
        dict(split=folds[r["patient_id"]], record_id=r["record_id"], patient_id=r["patient_id"],
             mlii_channel=int(r["strict_channel_order"].split()[0]), v1_channel=int(r["strict_channel_order"].split()[1]))
        for r in sorted(records, key=lambda r: (FOLDS.index(folds[r["patient_id"]]), r["record_id"]))
    ]
    check_manifest(manifest, set(strict))
    counts = Counter()
    patients = defaultdict(set)
    for s in usable:
        participant = s["patient_id"]
        for kind, label in (("class", s["aami_class"]), ("symbol", s["symbol"])):
            key = folds[participant], kind, label
            counts[key] += int(s["count"])
            patients[key].add(participant)
    symbols = sorted({s["symbol"] for s in usable})
    support = [
        dict(split=fold, kind=kind, label=label, beats=counts[fold, kind, label],
             contributing_patients=len(patients[fold, kind, label]))
        for fold in FOLDS for kind, labels in (("class", CLASSES), ("symbol", symbols)) for label in labels
    ]
    return manifest, support


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=Path("evidence/audit"))
    parser.add_argument("--out", type=Path, default=Path("evidence/split"))
    args = parser.parse_args()
    manifest, support = build(args.audit)
    args.out.mkdir(parents=True, exist_ok=True)
    frozen = args.out / "mitbih_v1.csv"
    write_csv(frozen, manifest)
    write_csv(args.out / "support.csv", support)
    config = dict(
        cohort="MIT-BIH v1.0.0, named MLII/V1, paced records retained",
        seed=SEED, trials=TRIALS, patient_counts=dict(zip(FOLDS, FOLD_SIZES)),
        fixed={"217": "train", "107": "test"},
        fusion_heavy_patients=sorted(FUSION_HEAVY_PATIENTS),
        fusion_heavy_placement="one in train and one in test",
        minimum_fusion_patients_per_split=3, minimum_validation_fusion_beats=MIN_VALIDATION_F_BEATS,
        minimum_s_beats_per_evaluation_split=MIN_EVALUATION_S_BEATS,
        minimum_raw_q_patients=dict(zip(FOLDS, (2, 2, 1))),
        manifest_sha256=sha256(frozen.read_bytes()).hexdigest(),
        audit_sha256={name: sha256((args.audit / name).read_bytes()).hexdigest() for name in ("records.csv", "symbols.csv")},
    )
    (args.out / "protocol.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Wrote", len(manifest), "records from", sum(FOLD_SIZES), "patients")
    for row in support:
        if row["kind"] == "class":
            print(row["split"], row["label"], row["beats"], row["contributing_patients"])


if __name__ == "__main__":
    main()
