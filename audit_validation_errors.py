"""Replay the frozen validation checkpoint by patient and original ECG annotation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from audit_mitbih import BEAT_CLASSES, CLASSES, write_csv
from split_mitbih import check_manifest, read_rows
from train_cnn import BeatCNN


@torch.inference_mode()
def replay(cache, checkpoint, manifest, reference, output):
    records = read_rows(manifest)
    check_manifest(records)
    protocol = json.loads((cache / "protocol.json").read_text())
    digest = sha256(manifest.read_bytes()).hexdigest()
    if digest != protocol["manifest_sha256"] or protocol["classes"] != list(CLASSES):
        raise ValueError("Unexpected split or class ordering")
    model = BeatCNN()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    model.eval()
    rows = []
    totals = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    for record in records:
        if record["split"] != "validation":
            continue
        with np.load(cache / "validation" / (record["record_id"] + ".npz")) as data:
            x, symbols = torch.from_numpy(data["x"]), data["symbols"]
            np.testing.assert_array_equal(data["y"], [CLASSES.index(BEAT_CLASSES[s]) for s in symbols])
        predicted = torch.cat([model(batch).argmax(1) for batch in x.split(256)]).numpy()
        for symbol in np.unique(symbols):
            target = BEAT_CLASSES[symbol]
            counts = np.bincount(predicted[symbols == symbol], minlength=len(CLASSES))
            totals[CLASSES.index(target)] += counts
            rows.append(dict(patient=record["patient_id"], record=record["record_id"], symbol=str(symbol),
                             target=target, support=int(counts.sum()), **dict(zip(CLASSES, counts.tolist()))))
    prior = read_rows(reference)
    if [r["true_label"] for r in prior] != list(CLASSES):
        raise ValueError("Unexpected reference row order")
    np.testing.assert_array_equal(totals, [[int(r[c]) for c in CLASSES] for r in prior])
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "validation_by_symbol.csv", rows)
    metadata = dict(split="validation", beats=int(totals.sum()), manifest_sha256=digest,
                    patients=len({row["patient"] for row in rows}), class_order=list(CLASSES),
                    checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(), torch=str(torch.__version__))
    (output / "replay.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("outputs/beats"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/cnn/beat_cnn.pt"))
    parser.add_argument("--manifest", type=Path, default=Path("evidence/split/mitbih_v1.csv"))
    parser.add_argument("--reference", type=Path, default=Path("evidence/cnn/confusion.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/error-audit"))
    torch.set_num_threads(4)
    replay(**vars(parser.parse_args()))
