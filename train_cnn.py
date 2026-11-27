"""Train a small two-lead CNN using only the frozen development patients."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch
from torch import nn

from audit_mitbih import CLASSES, WINDOW_AFTER, WINDOW_BEFORE, write_csv
from majority_baseline import evaluate_confusion
from split_mitbih import check_manifest, read_rows

WIDTH = WINDOW_BEFORE + WINDOW_AFTER
SEED = 20261127


class BeatCNN(nn.Module):
    """Apply local filters to [batch, 2 leads, 216 samples] and return five logits."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 48, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(6),
        )
        self.classifier = nn.Linear(48 * 6, len(CLASSES))

    def forward(self, x):
        return self.classifier(self.features(x).flatten(start_dim=1))


def load_development_fold(cache, manifest, split):
    if split not in ("train", "validation"):
        raise ValueError("This development run accepts train and validation only")
    waves, labels = [], []
    for row in manifest:
        if row["split"] != split:
            continue
        path = cache / split / f"{row['record_id']}.npz"
        with np.load(path, allow_pickle=False) as record:
            x, y = record["x"], record["y"]
        if (
            x.dtype != np.float32 or y.dtype != np.uint8 or y.ndim != 1
            or x.shape != (len(y), 2, WIDTH) or np.any(y >= len(CLASSES))
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"Invalid input cache: {path}")
        waves.append(x)
        labels.append(y)
    return torch.from_numpy(np.concatenate(waves)), torch.from_numpy(np.concatenate(labels).astype(np.int64))


def check_one_batch(x, y):
    """Verify that the model can memorize a tiny balanced training batch."""
    per_class = min(4, int(torch.bincount(y, minlength=len(CLASSES)).min()))
    chosen = torch.cat([torch.where(y == label)[0][:per_class] for label in range(len(CLASSES))])
    x, y = x[chosen], y[chosen]
    model = BeatCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    start_loss = float(loss_fn(model(x), y).detach())
    max_steps = 180
    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        if step % 10 == 0:
            with torch.inference_mode():
                logits = model(x)
                accuracy = float((logits.argmax(dim=1) == y).float().mean())
                final_loss = float(loss_fn(logits, y))
            if accuracy == 1.0 and final_loss < 0.05:
                return dict(beats=len(y), steps=step, initial_loss=start_loss, final_loss=final_loss, accuracy=accuracy)
    raise RuntimeError(f"One-batch check failed after {max_steps} steps: {accuracy=:.3f}, {final_loss=:.4f}")


@torch.inference_mode()
def validate(model, x, y, batch_size):
    model.eval()
    labels = y.numpy()
    predictions = torch.cat([model(batch).argmax(dim=1) for batch in x.split(batch_size)]).numpy()
    matrix = np.bincount(labels * len(CLASSES) + predictions, minlength=len(CLASSES) ** 2)
    return matrix.reshape(len(CLASSES), len(CLASSES))


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")


def train(args):
    if min(args.epochs, args.batch_size, args.threads) < 1:
        raise ValueError("Epoch count, batch size and thread count must be positive")
    manifest = read_rows(args.manifest)
    check_manifest(manifest)
    manifest_sha = sha256(args.manifest.read_bytes()).hexdigest()
    cache_protocol = json.loads((args.cache / "protocol.json").read_text(encoding="utf-8"))
    if cache_protocol["manifest_sha256"] != manifest_sha or cache_protocol["classes"] != list(CLASSES):
        raise ValueError("Beat cache belongs to a different manifest or label mapping")
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    x_train, y_train = load_development_fold(args.cache, manifest, "train")
    x_val, y_val = load_development_fold(args.cache, manifest, "validation")
    counts = torch.bincount(y_train, minlength=len(CLASSES))
    if not torch.all(counts > 0):
        raise ValueError("Each class must be present in training to calculate weights")
    overfit = check_one_batch(x_train, y_train)
    print("One-batch check", overfit, flush=True)

    # Reset the seed and initialize a fresh model after the wiring test.
    torch.manual_seed(SEED)
    model = BeatCNN()
    weights = counts.to(torch.float32).rsqrt()
    weights /= weights.mean()
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    history = []
    best_metrics, best_state, best_matrix = None, None, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, weight_sum = 0.0, 0.0
        for indices in torch.randperm(len(y_train)).split(args.batch_size):
            targets = y_train[indices]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_train[indices]), targets)
            loss.backward()
            optimizer.step()
            batch_weight = float(weights[targets].sum())
            loss_sum += float(loss.detach()) * batch_weight
            weight_sum += batch_weight
        matrix = validate(model, x_val, y_val, args.batch_size)
        metrics = evaluate_confusion(matrix)
        summary = dict(epoch=epoch, weighted_train_loss=loss_sum / weight_sum,
                       **{key: metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_f1")})
        history.append(summary)
        print(summary, flush=True)
        if best_metrics is None or metrics["macro_f1"] > best_metrics["macro_f1"]:
            best_metrics = dict(epoch=epoch, **metrics)
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            best_matrix = matrix

    args.output.mkdir(parents=True, exist_ok=True)
    args.evidence.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "beat_cnn.pt"
    torch.save(best_state, checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    np.testing.assert_array_equal(validate(model, x_val, y_val, args.batch_size), best_matrix)
    with torch.inference_mode():
        for _ in range(50):
            model(x_val[:1])
        elapsed_ms = []
        for _ in range(500):
            start = perf_counter()
            model(x_val[:1])
            elapsed_ms.append((perf_counter() - start) * 1000)
    run = dict(
        seed=SEED, manifest_sha256=manifest_sha, platform=platform.platform(), torch=torch.__version__,
        device="cpu", threads=args.threads, batch_size=args.batch_size, epochs=args.epochs,
        optimizer="AdamW", learning_rate=0.001, weight_decay=0.001,
        weights=dict(zip(CLASSES, weights.tolist())), training_class_counts=dict(zip(CLASSES, counts.tolist())),
        parameters=sum(p.numel() for p in model.parameters()),
        checkpoint_bytes=checkpoint.stat().st_size,
        latency_batch_1_ms=dict(median=float(np.median(elapsed_ms)), p95=float(np.percentile(elapsed_ms, 95)),
                                warmup_calls=50, measured_calls=500),
    )
    write_json(args.evidence / "run.json", run)
    write_json(args.evidence / "overfit.json", overfit)
    write_json(args.evidence / "validation.json", best_metrics)
    write_csv(args.evidence / "epochs.csv", history)
    write_csv(args.evidence / "confusion.csv", [
        {"true_label": label, **dict(zip(CLASSES, values.tolist(), strict=True))}
        for label, values in zip(CLASSES, best_matrix, strict=True)
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("outputs/beats"))
    parser.add_argument("--manifest", type=Path, default=Path("evidence/split/mitbih_v1.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/cnn"))
    parser.add_argument("--evidence", type=Path, default=Path("outputs/cnn/evidence"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    train(parser.parse_args())
