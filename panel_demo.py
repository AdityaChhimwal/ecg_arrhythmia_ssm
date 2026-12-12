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
# Pin the processed crop itself so both supported record files must supply the same beat.
BEAT_SHA256 = "dd2457d218974fcf7c1489a6b1815b1a23c0c3231bc96194d5a2c85a1bd44ab9"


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
    if sha256(beat.tobytes()).hexdigest() != BEAT_SHA256:
        raise ValueError("Input does not match the frozen record 101 validation beat")
    return beat, symbol, label


@torch.inference_mode()
def replay_panel_beat(record_file, checkpoint, replay_metadata, *, present=False):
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
    if present:
        print(f"Validation record {RECORD} | sample {CENTER} | MLII and V1 | 216 samples per lead")
        print("Reference: A (atrial premature beat), group S (supraventricular ectopic).")
        input("Five-epoch pilot CNN ready. Press Enter to classify this beat... ")
    logits = model(inputs)[0]
    if not torch.isfinite(logits).all():
        raise ValueError("The model returned a non-finite output")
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


def presentation_result(result):
    prediction = result["predicted_class"]
    reference = result["target_class"]
    score = result["softmax_scores"][prediction]
    outcome = "Correct" if prediction == reference else "Incorrect"
    return (
        f"Prediction: {prediction} | reference: {reference} | {outcome}\n"
        f"Softmax score for {prediction}: {score:.2%} (uncalibrated)\n"
        "This is one annotated validation beat. The score is not a clinical probability."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-file", type=Path, default=Path("outputs/panel/record101.npz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/cnn/beat_cnn.pt"))
    parser.add_argument("--replay-metadata", type=Path, default=Path("evidence/error-audit/replay.json"))
    parser.add_argument("--present", action="store_true",
                        help="Load the model, wait for Enter, then show a concise live prediction")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = replay_panel_beat(**vars(args))
    print(presentation_result(result) if args.present else json.dumps(result, indent=2))
