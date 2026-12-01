"""Replay the record 101 validation example from panel slide 6."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from audit_mitbih import BEAT_CLASSES, CLASSES, WINDOW_AFTER, WINDOW_BEFORE
from train_cnn import BeatCNN

RECORD = "101"
CENTER = 135299
RATE_HZ = 360
LEADS = ("MLII", "V1")


def read_beat(record_file):
    """Select one reference location from the cached record or its one-beat copy."""
    with np.load(record_file, allow_pickle=False) as data:
        matches = np.flatnonzero(data["samples"] == CENTER)
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one annotation at sample {CENTER}")
        index = int(matches[0])
        beat = data["x"][index]
        symbol = str(data["symbols"][index])
        label = BEAT_CLASSES.get(symbol)
        if not (
            symbol == "A"
            and label == "S"
            and int(data["y"][index]) == CLASSES.index(label)
        ):
            raise ValueError("Annotation differs from the panel example (A mapped to S)")
    expected_shape = (len(LEADS), WINDOW_BEFORE + WINDOW_AFTER)
    if beat.dtype != np.float32 or beat.shape != expected_shape or not np.isfinite(beat).all():
        raise ValueError(f"Expected a finite float32 model input of shape {expected_shape}")
    return beat, symbol, label


@torch.inference_mode()
def replay_panel_beat(record_file, checkpoint, replay_metadata):
    metadata = json.loads(replay_metadata.read_text(encoding="utf-8"))
    checkpoint_hash = sha256(checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != metadata["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the frozen validation replay")
    if list(CLASSES) != metadata["class_order"]:
        raise ValueError("Classifier class order differs from the frozen validation replay")

    beat, symbol, label = read_beat(record_file)
    model = BeatCNN()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    inputs = torch.from_numpy(beat).unsqueeze(0)
    logits = model(inputs)[0]
    return {
        "split": "validation",
        "record": RECORD,
        "sampling_hz": RATE_HZ,
        "leads": list(LEADS),
        "annotation_sample": CENTER,
        "reference_symbol": symbol,
        "target_class": label,
        "crop_start": CENTER - WINDOW_BEFORE,
        "crop_stop_exclusive": CENTER + WINDOW_AFTER,
        "model_input_shape": list(inputs.shape),
        "predicted_class": CLASSES[int(logits.argmax())],
        "logits": dict(zip(CLASSES, logits.tolist(), strict=True)),
        "softmax_scores": dict(zip(CLASSES, logits.softmax(dim=0).tolist(), strict=True)),
        "checkpoint_sha256": checkpoint_hash,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-file", type=Path, default=Path("outputs/panel/record101.npz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/cnn/beat_cnn.pt"))
    parser.add_argument("--replay-metadata", type=Path, default=Path("evidence/error-audit/replay.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(replay_panel_beat(**vars(args)), indent=2))
