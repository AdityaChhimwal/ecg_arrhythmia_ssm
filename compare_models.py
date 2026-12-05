"""Compare the four architectures on the existing train and validation folds."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch
from torch import nn

from audit_mitbih import CLASSES
from beat_models import build_model
from majority_baseline import evaluate_confusion
from split_mitbih import check_manifest, read_rows
from train_cnn import SEED, load_development_fold, validate, write_json

ARCHITECTURES = ("cnn", "mamba", "transformer", "cnn_mamba")


def fit(kind, training, validation, weights, args):
    torch.manual_seed(args.seed)
    model = build_model(kind)
    x, y = training
    x_val, y_val = validation
    order = torch.Generator().manual_seed(args.seed)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    history = []
    best = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in torch.randperm(len(y), generator=order).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[indices]), y[indices])
            if not torch.isfinite(loss):
                raise RuntimeError(f"{kind} returned a non-finite loss")
            loss.backward()
            optimizer.step()
        matrix = validate(model, x_val, y_val, args.batch_size)
        metrics = evaluate_confusion(matrix)
        history.append({key: metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_f1")})
        print(kind, epoch, f"macro-F1={metrics['macro_f1']:.4f}", flush=True)
        if best is None or metrics["macro_f1"] > best["metrics"]["macro_f1"]:
            best = {"epoch": epoch, "metrics": metrics, "confusion": matrix.tolist()}
            state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    checkpoint = args.output.parent / f"{kind}.pt"
    torch.save(state, checkpoint)
    checkpoint_bytes = checkpoint.read_bytes()
    model.load_state_dict(torch.load(BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True))
    np.testing.assert_array_equal(validate(model, x_val, y_val, args.batch_size), best["confusion"])
    timings = []
    with torch.inference_mode():
        beat = x_val[:1]
        for _ in range(50):
            model(beat)
        for _ in range(500):
            start = perf_counter()
            model(beat)
            timings.append((perf_counter() - start) * 1000)
    return {
        **best,
        "history": history,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "checkpoint_bytes": len(checkpoint_bytes),
        "checkpoint_sha256": sha256(checkpoint_bytes).hexdigest(),
        "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("outputs/beats"))
    parser.add_argument("--manifest", type=Path, default=Path("evidence/split/mitbih_v1.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/model-comparison/validation.json"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED,
                        help="Seed shared by model initialization and minibatch order across architectures")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("epochs, batch size and threads must be positive")

    manifest = read_rows(args.manifest)
    check_manifest(manifest)
    manifest_hash = sha256(args.manifest.read_bytes()).hexdigest()
    protocol = json.loads((args.cache / "protocol.json").read_text(encoding="utf-8"))
    if protocol["manifest_sha256"] != manifest_hash or protocol["classes"] != list(CLASSES):
        raise ValueError("Beat cache belongs to a different manifest or label mapping")

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    train = load_development_fold(args.cache, manifest, "train")
    validation = load_development_fold(args.cache, manifest, "validation")
    counts = torch.bincount(train[1], minlength=len(CLASSES))
    if not torch.all(counts > 0):
        raise ValueError("Each class must be represented in training")
    weights = counts.float().rsqrt()
    weights /= weights.mean()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "scope": "development validation only",
        "manifest_sha256": manifest_hash,
        "seed": args.seed,
        "backend": "PyTorch CPU, unfused selective scan",
        "platform": platform.platform(),
        "torch": torch.__version__,
        "threads": args.threads,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "selection": "earliest epoch with highest validation macro-F1",
        "optimizer": "AdamW, learning rate 0.001, weight decay 0.001",
        "classes": list(CLASSES),
        "training_class_counts": dict(zip(CLASSES, counts.tolist(), strict=True)),
        "training_weights": dict(zip(CLASSES, weights.tolist(), strict=True)),
        "timing": "FP32 CPU, batch one, 50 warmups, 500 model-only measurements",
        "models": {},
    }
    # Save a progress copy, then publish the complete file once all four models succeed.
    partial = args.output.with_suffix(".partial.json")
    for kind in ARCHITECTURES:
        result["models"][kind] = fit(kind, train, validation, weights, args)
        write_json(partial, result)
    partial.replace(args.output)
    print("Saved matched development evidence.", flush=True)


if __name__ == "__main__":
    main()
