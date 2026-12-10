"""Verify the complete cloned dataset, development caches and frozen replay assets."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify(root):
    root = root.resolve()
    manifest = json.loads((root / "project-assets.json").read_text(encoding="utf-8"))
    if manifest["format_version"] != 1:
        raise ValueError("Unsupported asset manifest version")
    checked = set()
    total = 0
    for entry in manifest["files"]:
        relative = PurePosixPath(entry["path"])
        path = (root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root) or relative.as_posix() in checked:
            raise ValueError(f"Invalid or duplicate asset path: {relative}")
        if not path.is_file():
            raise ValueError(f"Missing asset: {relative}")
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Asset checksum mismatch: {relative}")
        checked.add(relative.as_posix())
        total += entry["bytes"]

    raw = root / "data/mitdb"
    records = (raw / "RECORDS").read_text(encoding="ascii").split()
    if len(records) != 48 or len(set(records)) != 48:
        raise ValueError("Expected 48 unique MIT-BIH recordings")
    upstream = {
        name.lstrip("*"): value for value, name in
        (line.split(maxsplit=1) for line in (raw / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines() if line)
    }
    by_path = {entry["path"]: entry for entry in manifest["files"]}
    for record in records:
        for extension in ("hea", "atr", "dat"):
            name = f"{record}.{extension}"
            relative = f"data/mitdb/{name}"
            if relative not in checked or by_path[relative]["sha256"] != upstream[name]:
                raise ValueError(f"Asset differs from upstream checksum: {name}")

    split_file = root / "evidence/split/mitbih_v1.csv"
    protocol = json.loads((root / "outputs/beats/protocol.json").read_text(encoding="utf-8"))
    if protocol["manifest_sha256"] != digest(split_file):
        raise ValueError("Beat caches refer to a different split manifest")
    with split_file.open(encoding="utf-8", newline="") as stream:
        expected = {
            f"outputs/beats/{row['split']}/{row['record_id']}.npz"
            for row in csv.DictReader(stream) if row["split"] in ("train", "validation")
        }
    bundled = {path for path in checked if path.startswith("outputs/beats/") and path.endswith(".npz")}
    if bundled != expected or (root / "outputs/beats/test").exists():
        raise ValueError("Beat caches must match the frozen training and validation records only")

    replay = json.loads((root / "evidence/error-audit/replay.json").read_text(encoding="utf-8"))
    checkpoint_hash = by_path["outputs/cnn/beat_cnn.pt"]["sha256"]
    if checkpoint_hash != replay["checkpoint_sha256"] or checkpoint_hash != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the frozen validation replay")
    print(f"Verified {len(checked)} assets ({total:,} bytes): 48 raw recordings, "
          f"{len(bundled)} development caches, teaching fixture and frozen CNN/panel inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    verify(parser.parse_args().repo)
