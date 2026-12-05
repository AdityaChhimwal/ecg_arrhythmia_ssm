"""Paired synthetic-noise sensitivity on the frozen development validation set."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch

from audit_mitbih import CLASSES
from beat_models import build_model
from compare_models import ARCHITECTURES
from majority_baseline import evaluate_confusion
from preprocess_mitbih import FILTER_EDGES, FILTER_ORDER, SAMPLE_RATE
from split_mitbih import check_manifest, read_rows
from train_cnn import load_development_fold, validate, write_json

LEVELS_DB = (24, 12, 6, 0, -6)
SEEDS = (20261201, 20261202, 20261203)
METRICS = ("accuracy", "balanced_accuracy", "macro_f1")


def unit_noise(shape, rng):
    """Return independent zero-mean, unit-RMS band-limited noise per beat and lead."""
    length = shape[-1]
    margin = 2 * SAMPLE_RATE
    sos = butter(FILTER_ORDER, FILTER_EDGES, fs=SAMPLE_RATE, btype="bandpass", output="sos")
    raw = rng.standard_normal((*shape[:-1], length + 2 * margin))
    filtered = sosfiltfilt(sos, raw, axis=-1)[..., margin:margin + length].copy()
    filtered -= filtered.mean(axis=-1, keepdims=True)
    return torch.from_numpy((filtered / np.sqrt((filtered ** 2).mean(axis=-1, keepdims=True))).astype(np.float32))


def perturb(waves, noise, level):
    signal_rms = waves.square().mean(dim=-1, keepdim=True).sqrt()
    return waves + noise * signal_rms * 10 ** (-level / 20)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def evaluate_paired_noise(models, waves, labels, clean, batch_size):
    classes = len(CLASSES)
    batches = list(zip(waves.split(batch_size), labels.split(batch_size), strict=True))
    trials = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        totals = {
            (name, level): np.zeros((classes, classes), dtype=np.int64)
            for name in models for level in LEVELS_DB
        }
        for batch, target in batches:
            noise = unit_noise(batch.shape, rng)
            for level in LEVELS_DB:
                noisy = perturb(batch, noise, level)
                for name, model in models.items():
                    pred = model(noisy).argmax(dim=1)
                    pair_ids = (target * classes + pred).numpy()
                    counts = np.bincount(pair_ids, minlength=classes ** 2)
                    totals[name, level] += counts.reshape(classes, classes)
        for (name, level), matrix in totals.items():
            np.testing.assert_array_equal(matrix.sum(axis=1), clean[name].sum(axis=1))
            metrics = evaluate_confusion(matrix)
            trials.append(dict(model=name, snr_db=level, seed=seed, confusion=matrix.tolist(),
                               **{key: metrics[key] for key in METRICS}))
        print(f"Completed paired seed {seed}", flush=True)
    return trials


def run(args):
    if min(args.batch_size, args.threads) < 1:
        raise ValueError("Batch size and thread count must be positive")
    if args.reference.resolve() == args.output.resolve():
        raise ValueError("Noise output must use a different path from the clean reference")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    manifest = read_rows(args.manifest)
    check_manifest(manifest)
    manifest_sha = digest(args.manifest)
    reference_bytes = args.reference.read_bytes()
    reference = json.loads(reference_bytes)
    for source in (load_json(args.cache / "protocol.json"), reference):
        if source["manifest_sha256"] != manifest_sha or source["classes"] != list(CLASSES):
            raise ValueError("The cache and reference must agree with the frozen manifest and class order")

    waves, labels = load_development_fold(args.cache, manifest, "validation")
    models, clean, checkpoint_hashes = {}, {}, {}
    for name in ARCHITECTURES:
        checkpoint_bytes = (args.checkpoints / f"{name}.pt").read_bytes()
        checkpoint_hash = sha256(checkpoint_bytes).hexdigest()
        expected = reference["models"][name]
        if "checkpoint_sha256" in expected and expected["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError(f"{name}: checkpoint hash differs from the clean reference")
        model = build_model(name)
        model.load_state_dict(torch.load(BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True))
        model.eval()
        matrix = validate(model, waves, labels, args.batch_size)
        np.testing.assert_array_equal(matrix, expected["confusion"], err_msg=name)
        models[name], clean[name] = model, matrix
        checkpoint_hashes[name] = checkpoint_hash

    trials = evaluate_paired_noise(models, waves, labels, clean, args.batch_size)
    summaries = []
    for name in ARCHITECTURES:
        clean_f1 = evaluate_confusion(clean[name])["macro_f1"]
        for level in LEVELS_DB:
            values = [r["macro_f1"] for r in trials if (r["model"], r["snr_db"]) == (name, level)]
            mean = float(np.mean(values))
            summaries.append(dict(model=name, snr_db=level, clean_macro_f1=clean_f1,
                                  mean_macro_f1=mean, delta_macro_f1=mean - clean_f1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {
        "scope": "development validation only",
        "reference_sha256": sha256(reference_bytes).hexdigest(),
        "manifest_sha256": manifest_sha,
        "classes": list(CLASSES),
        "validation_beats": len(labels),
        "validation_patients": len({row["patient_id"] for row in manifest if row["split"] == "validation"}),
        "checkpoint_sha256": checkpoint_hashes,
        "noise": "Synthetic Gaussian band-limited to 0.5 to 40 Hz, added after standardization",
        "snr_domain": "RMS per beat and lead",
        "shared_draws": "One deterministic draw per beat and lead reused across architectures and SNR levels",
        "snr_db": list(LEVELS_DB),
        "seeds": list(SEEDS),
        "threads": args.threads,
        "batch_size": args.batch_size,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "summary": summaries,
        "trials": trials,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("outputs/beats"))
    parser.add_argument("--manifest", type=Path, default=Path("evidence/split/mitbih_v1.csv"))
    parser.add_argument("--reference", type=Path, default=Path("evidence/model-comparison/validation.json"))
    parser.add_argument("--checkpoints", type=Path, default=Path("outputs/model-comparison"))
    parser.add_argument("--output", type=Path, default=Path("outputs/model-comparison/noise_validation.json"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
