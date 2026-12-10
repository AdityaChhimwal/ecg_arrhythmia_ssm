"""Audit clean/0 dB errors using the unchanged matched models and frozen references."""
import argparse
import csv
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch
from audit_mitbih import CLASSES
from beat_models import build_model
from compare_models import ARCHITECTURES
from evaluate_noise import SEEDS, unit_noise, perturb
from majority_baseline import evaluate_confusion
from split_mitbih import check_manifest, read_rows
from train_cnn import load_development_fold, write_json


def summarize(labels, clean, noisy=None):
    """Keep overall error populations separate from paired newly introduced errors."""
    labels = np.asarray(labels)
    clean = np.asarray(clean)
    noisy = clean if noisy is None else np.asarray(noisy)
    for probabilities in (clean, noisy):
        if (probabilities.shape != (len(labels), len(CLASSES))
                or not np.isfinite(probabilities).all() or np.any(probabilities < 0)
                or not np.allclose(probabilities.sum(1), 1, atol=1e-6)):
            raise ValueError("Invalid class probabilities")
    cp, pred = clean.argmax(1), noisy.argmax(1)
    cc, correct = cp == labels, pred == labels
    matrix = np.bincount(labels * len(CLASSES) + pred, minlength=25).reshape(5, 5)
    scores, before = noisy.max(1), clean.max(1)
    newly_wrong = cc & ~correct
    metrics = evaluate_confusion(matrix)
    return dict(
        **metrics, confusion=matrix.tolist(), errors=int((~correct).sum()),
        mean_wrong_score=float(scores[~correct].mean()) if (~correct).any() else None,
        wrong_at_score_ge_95=int(((~correct) & (scores >= .95)).sum()),
        correct_to_wrong=int(newly_wrong.sum()), wrong_to_correct=int((~cc & correct).sum()),
        correct_to_correct=int((cc & correct).sum()), wrong_to_wrong=int((~cc & ~correct).sum()),
        new_errors_with_score_increase=int((newly_wrong & (scores > before)).sum()),
        mean_score_change_on_new_errors=float((scores-before)[newly_wrong].mean()) if newly_wrong.any() else None,
    )


@torch.inference_mode()
def predict(model, waves, batch_size):
    return torch.cat([model(batch).softmax(1) for batch in waves.split(batch_size)]).numpy()


def identity_rows(cache, manifest, labels):
    result = []
    for row in manifest:
        if row["split"] != "validation":
            continue
        with np.load(cache / "validation" / f"{row['record_id']}.npz", allow_pickle=False) as record:
            if not (len(record["y"]) == len(record["samples"]) == len(record["symbols"])):
                raise ValueError("Beat identity columns have different lengths")
            for y, sample, symbol in zip(record["y"], record["samples"], record["symbols"], strict=True):
                result.append(dict(record=row["record_id"], patient=row["patient_id"], sample=int(sample),
                                   symbol=str(symbol), target=CLASSES[int(y)]))
    if [CLASSES.index(row["target"]) for row in result] != labels.tolist():
        raise ValueError("Beat identities do not match validation tensor order")
    if len({(r["record"], r["sample"]) for r in result}) != len(result):
        raise ValueError("Duplicate beat identity")
    return result


def run(args):
    if min(args.batch_size, args.threads) < 1:
        raise ValueError("Batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    manifest = read_rows(args.manifest)
    check_manifest(manifest)
    digest = sha256(args.manifest.read_bytes()).hexdigest()
    reference_bytes = args.reference.read_bytes()
    noise_bytes = args.noise_reference.read_bytes()
    clean_ref, noise_ref = json.loads(reference_bytes), json.loads(noise_bytes)
    protocol = json.loads((args.cache / "protocol.json").read_text())
    for source in (clean_ref, noise_ref, protocol):
        if source["manifest_sha256"] != digest or source["classes"] != list(CLASSES):
            raise ValueError("Cache/reference differs from the frozen split or class order")
    if noise_ref["reference_sha256"] != sha256(reference_bytes).hexdigest():
        raise ValueError("Noise evidence belongs to a different clean reference")
    if args.batch_size != noise_ref["batch_size"] or list(SEEDS) != noise_ref["seeds"]:
        raise ValueError("Keep the reference batch size and noise seeds")
    waves, targets = load_development_fold(args.cache, manifest, "validation")
    labels = targets.numpy()
    identities = identity_rows(args.cache, manifest, labels)
    models, clean, hashes, clean_results = {}, {}, {}, {}
    for name in ARCHITECTURES:
        data = (args.checkpoints / f"{name}.pt").read_bytes()
        hashes[name] = sha256(data).hexdigest()
        if clean_ref["models"][name].get("checkpoint_sha256", hashes[name]) != hashes[name]:
            raise ValueError(f"{name}: checkpoint differs from the supplied clean reference")
        model = build_model(name).eval()
        model.load_state_dict(torch.load(BytesIO(data), map_location="cpu", weights_only=True))
        models[name] = model
        clean[name] = predict(model, waves, args.batch_size)
        clean_results[name] = summarize(labels, clean[name])
        np.testing.assert_array_equal(clean_results[name]["confusion"], clean_ref["models"][name]["confusion"], err_msg=name)
    args.out.mkdir(parents=True, exist_ok=True)
    fields = ["model", "noise_seed", "record", "patient", "sample", "symbol", "target",
              "noisy_prediction", "clean_score", "noisy_score"]
    trials = []
    with gzip.open(args.out / "zero_db_new_errors.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            # Generate per batch exactly as the original evaluate_noise.py runner.
            noisy = torch.cat([perturb(batch, unit_noise(batch.shape, rng), 0)
                               for batch in waves.split(args.batch_size)])
            for name, model in models.items():
                probabilities = predict(model, noisy, args.batch_size)
                measured = summarize(labels, clean[name], probabilities)
                expected = [r for r in noise_ref["trials"] if
                            (r["model"], r["seed"], r["snr_db"]) == (name, seed, 0)]
                if len(expected) != 1:
                    raise ValueError("Missing or duplicated 0 dB reference")
                np.testing.assert_array_equal(measured["confusion"], expected[0]["confusion"], err_msg=f"{name}/{seed}")
                trials.append(dict(model=name, noise_seed=seed, snr_db=0, **measured))
                mask = (clean[name].argmax(1) == labels) & (probabilities.argmax(1) != labels)
                for i in np.flatnonzero(mask):
                    writer.writerow(dict(model=name, noise_seed=seed, **identities[i],
                                         noisy_prediction=CLASSES[probabilities[i].argmax()],
                                         clean_score=float(clean[name][i].max()), noisy_score=float(probabilities[i].max())))
            print(f"Verified paired 0 dB errors for noise seed {seed}", flush=True)
    write_json(args.out / "noise_errors.json", dict(
        scope="development validation only", manifest_sha256=digest, classes=list(CLASSES),
        clean_reference_sha256=sha256(reference_bytes).hexdigest(), noise_reference_sha256=sha256(noise_bytes).hexdigest(),
        checkpoint_sha256=hashes, training_seed=clean_ref["seed"], validation_beats=len(labels),
        validation_patients=len({r["patient"] for r in identities}),
        score_definition="Maximum raw softmax probability; paired score increases use only correct-to-wrong beats",
        clean=clean_results, zero_db_trials=trials,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("outputs/beats"))
    parser.add_argument("--manifest", type=Path, default=Path("evidence/split/mitbih_v1.csv"))
    parser.add_argument("--reference", type=Path, default=Path("evidence/model-comparison/validation.json"))
    parser.add_argument("--noise-reference", type=Path, default=Path("evidence/model-comparison/noise_validation.json"))
    parser.add_argument("--checkpoints", type=Path, default=Path("outputs/model-comparison"))
    parser.add_argument("--out", type=Path, default=Path("outputs/error-audit"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())

