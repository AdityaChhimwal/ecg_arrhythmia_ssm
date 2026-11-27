"""Download MIT-BIH v1.0.0 and verify files against its published SHA-256 manifest."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

SOURCE = "https://physionet.org/files/mitdb/1.0.0/"


def fetch(name):
    for attempt in range(3):
        try:
            with urlopen(SOURCE + name, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise


def replace(path, payload):
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_bytes(payload)
    partial.replace(path)


def download(target, metadata_only):
    target.mkdir(parents=True, exist_ok=True)
    for name in ("RECORDS", "SHA256SUMS.txt"):
        replace(target / name, fetch(name))
    records = (target / "RECORDS").read_text().split()
    sums = (target / "SHA256SUMS.txt").read_text().splitlines()
    manifest = {name.lstrip("*"): digest for digest, name in (line.split(maxsplit=1) for line in sums if line)}
    extensions = ("hea", "atr") if metadata_only else ("hea", "atr", "dat")
    names = [f"{record}.{ext}" for record in records for ext in extensions]

    def fetch_verified(name):
        path = target / name
        digest = manifest[name]
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
            return
        payload = fetch(name)
        if sha256(payload).hexdigest() != digest:
            raise ValueError(f"PhysioNet checksum mismatch: {name}")
        replace(path, payload)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(fetch_verified, names):
            pass
    print(f"{len(records)} records, {len(names)} files verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/mitdb"))
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    download(args.data, args.metadata_only)
