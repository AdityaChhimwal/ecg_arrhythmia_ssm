"""Trace one reference annotation in the WFDB distribution's first minute of record 100."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

SOURCE = "https://raw.githubusercontent.com/bemoody/wfdb/de6b1d3981d69060e6a4d1b4e86375fb0d3ed2d1/data/"
HASHES = {
    "100s.hea": "88b09eb145ccf9bdd1ead05257d312230a9b7a32f224e7ac6b43ba22bc62c5c2",
    "100s.dat": "952ff77f1f85f1852a4435641cb0f10bc1aa8c48722642ffb3432e9587211d1f",
    "100s.atr": "237299c4a24155adaf88db1b370e4148170f6330faade4922cfa1c46044e0d67",
}
CLASS_ORDER = ("N", "S", "V", "F", "Q")
# Only the reference codes and beat types present in this one-minute fixture.
SYMBOLS = {1: "N", 8: "A", 28: "+"}
MAPPING = {"N": "N", "A": "S"}


def read_verified(directory, filename):
    path = directory / filename
    if path.exists():
        payload = path.read_bytes()
    else:
        with urlopen(SOURCE + filename, timeout=30) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != HASHES[filename]:
        raise ValueError(f"Unexpected bytes for {filename}")
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return payload


def reference_annotations(payload):
    """Read short MIT annotation intervals and padded AUX fields in this fixture."""
    position = sample = 0
    while position + 2 <= len(payload):
        word = int.from_bytes(payload[position:position + 2], "little")
        position += 2
        if word == 0:
            return
        code, interval = divmod(word, 1024)
        if code == 63:
            position += interval + interval % 2
        else:
            sample += interval
            yield sample, SYMBOLS[code]
    raise ValueError("Annotation end marker missing")


def read_minute(directory):
    header = read_verified(directory, "100s.hea").decode("ascii")
    lines = [line.split() for line in header.splitlines() if line and not line.startswith("#")]
    _, n_leads, fs, n_samples = lines[0]
    channels = lines[1:]
    if len(channels) != int(n_leads) or [c[1] for c in channels] != ["212", "212"]:
        raise ValueError("Expected two WFDB format-212 channels")
    # Three bytes store two signed 12-bit ADC readings. The middle byte holds both high nibbles.
    triples = np.frombuffer(read_verified(directory, "100s.dat"), dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    low, middle, high = triples.T
    adc = np.stack((low | ((middle & 15) << 8), high | ((middle >> 4) << 8)))
    adc = (adc ^ 2048) - 2048
    if adc.shape != (2, int(n_samples)):
        raise ValueError("Sample count disagrees with header")
    for row, metadata in zip(adc, channels):
        if row[0] != int(metadata[5]) or (int(row.sum()) - int(metadata[6])) % 65536:
            raise ValueError("Initial sample or WFDB checksum disagrees with header")
    baseline = np.array([int(c[4]) for c in channels])[:, None]
    gain = np.array([float(c[2]) for c in channels])[:, None]
    waveform = (adc - baseline) / gain
    marks = dict(reference_annotations(read_verified(directory, "100s.atr")))
    return header, int(fs), [c[-1] for c in channels], waveform, marks


def crop_beat(waveform, sample):
    left, stop = sample - 72, sample + 144
    if left < 0 or stop > waveform.shape[1]:
        raise ValueError("Incomplete beat window")
    return waveform[:, left:stop]


def run(directory, output, sample=2044):
    header, fs, leads, waveform, marks = read_minute(directory)
    symbol = marks.get(sample)
    if symbol not in MAPPING:
        raise ValueError(f"No mapped reference beat at sample {sample}")
    beat = crop_beat(waveform, sample)
    label = MAPPING[symbol]
    result = dict(record="100", excerpt="100s", sampling_hz=fs, leads=leads,
                  sample=sample, seconds=sample/fs, start=sample-72, stop_exclusive=sample+144,
                  reference_symbol=symbol, aami=label, label_index=CLASS_ORDER.index(label),
                  shape=list(beat.shape), values_mV_at_annotation=beat[:, 72].tolist(),
                  stage="raw calibrated crop, before filtering or normalization")
    output.mkdir(parents=True, exist_ok=True)
    (output / "beat.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    from plot_beat import draw_beat
    draw_beat(beat, leads, fs, sample, symbol, label, output / "beat.png")
    print(header)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/demo"))
    parser.add_argument("--out", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--sample", type=int, default=2044)
    args = parser.parse_args()
    run(args.data, args.out, args.sample)
