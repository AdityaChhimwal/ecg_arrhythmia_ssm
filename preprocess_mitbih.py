"""Prepare training and validation arrays from the frozen MIT-BIH split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
import wfdb

from audit_mitbih import CLASSES, WINDOW_AFTER, WINDOW_BEFORE, channel_indices, disposition
from split_mitbih import check_manifest, read_rows

CLASS_INDEX = {label: index for index, label in enumerate(CLASSES)}
SAMPLE_RATE = 360
FILTER_EDGES = (0.5, 40)
FILTER_ORDER = 4
STD_EPSILON = 1e-8
DEVELOPMENT_SPLITS = ("train", "validation")


def filter_record(samples):
    if samples.ndim != 2 or samples.shape[1] != 2 or not np.isfinite(samples).all():
        raise ValueError("Expected two finite waveform channels in sample-by-lead order")
    sections = butter(FILTER_ORDER, FILTER_EDGES, btype="bandpass", fs=SAMPLE_RATE, output="sos")
    return sosfiltfilt(sections, samples, axis=0)


def crop_and_normalize(samples, centers):
    offsets = np.arange(-WINDOW_BEFORE, WINDOW_AFTER)
    if np.any(centers < WINDOW_BEFORE) or np.any(centers + WINDOW_AFTER > len(samples)):
        raise ValueError("Annotation would produce an incomplete beat window")
    windows = samples[centers[:, None] + offsets].transpose(0, 2, 1)
    means = windows.mean(axis=2, keepdims=True)
    std = windows.std(axis=2, keepdims=True)
    normalized = (windows - means) / np.maximum(std, STD_EPSILON)
    return normalized.astype(np.float32)


def prepare_record(data, row):
    base = str(data / row["record_id"])
    waveform = wfdb.rdrecord(base, physical=True)
    order = tuple(int(row[key]) for key in ("mlii_channel", "v1_channel"))
    if waveform.fs != SAMPLE_RATE or channel_indices(waveform.sig_name) != order:
        raise ValueError(f"Header differs from split manifest: {base}")
    reference = wfdb.rdann(base, "atr")
    labels, centers, originals = [], [], []
    for sample, symbol in zip(reference.sample, reference.symbol, strict=True):
        label, status = disposition(symbol, sample, waveform.sig_len)
        if status == "included":
            centers.append(int(sample))
            labels.append(CLASS_INDEX[label])
            originals.append(symbol)
    filtered = filter_record(waveform.p_signal[:, list(order)])
    centers = np.asarray(centers, dtype=np.int64)
    return {
        "x": crop_and_normalize(filtered, centers),
        "y": np.asarray(labels, dtype=np.uint8),
        "samples": centers,
        "symbols": np.asarray(originals, dtype="U1"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/mitdb"))
    parser.add_argument("--manifest", type=Path, default=Path("evidence/split/mitbih_v1.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/beats"))
    args = parser.parse_args()
    manifest = read_rows(args.manifest)
    check_manifest(manifest)
    for row in manifest:
        fold = row["split"]
        if fold not in DEVELOPMENT_SPLITS:
            continue
        arrays = prepare_record(args.data, row)
        destination = args.out / fold / f"{row['record_id']}.npz"
        destination.parent.mkdir(parents=True, exist_ok=True)
        pending = destination.with_suffix(".npz.part")
        with pending.open("wb") as stream:
            np.savez(stream, **arrays)
        pending.replace(destination)
        print(fold, row["record_id"], arrays["x"].shape)
    config = dict(
        source="MIT-BIH v1.0.0", sample_rate_hz=SAMPLE_RATE, filter_order_argument=FILTER_ORDER,
        critical_frequencies_hz=FILTER_EDGES, filtering="whole-record forward/backward SOS",
        window=[-WINDOW_BEFORE, WINDOW_AFTER], standardization="per-beat and per-lead z-score",
        std_floor=STD_EPSILON, axes=["beat", "lead", "time"],
        manifest_sha256=sha256(args.manifest.read_bytes()).hexdigest(),
        classes=list(CLASSES), cached_splits=list(DEVELOPMENT_SPLITS),
    )
    (args.out / "protocol.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
