"""Audit reference labels, dynamic lead order and patient support in MIT-BIH v1.0.0."""

import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

BEAT_CLASSES = {
    **dict.fromkeys(("N", "L", "R", "e", "j"), "N"),
    **dict.fromkeys(("A", "a", "J", "S"), "S"),
    **dict.fromkeys(("V", "E"), "V"),
    "F": "F",
    **dict.fromkeys(("/", "f", "Q"), "Q"),
}
NON_BEATS = frozenset('[]!x~+|"')
PACEMAKER_RECORDS = {"102", "104", "107", "217"}
LEADS = ("MLII", "V1")
WINDOW_BEFORE = 72
WINDOW_AFTER = 144
CLASSES = ("N", "S", "V", "F", "Q")
COHORTS = ("all_two_channels", "strict_mlii_v1", "strict_mlii_v1_no_pacemaker_records")


def patient_id(record):
    # PhysioNet identifies 201 and 202 as two recordings from the same person.
    return "201" if record == "202" else record


def channel_indices(names):
    if len(names) != 2 or set(names) != set(LEADS):
        return None
    return tuple(names.index(lead) for lead in LEADS)


def disposition(symbol, sample, signal_length):
    group = BEAT_CLASSES.get(symbol, "")
    if not group:
        return "", "non_beat" if symbol in NON_BEATS else "unmapped_symbol"
    if sample < WINDOW_BEFORE or sample + WINDOW_AFTER > signal_length:
        return group, "incomplete_window"
    return group, "included"


def verify_files(data, records):
    lines = (data / "SHA256SUMS.txt").read_text().splitlines()
    manifest = {name.lstrip("*"): digest for digest, name in (line.split(maxsplit=1) for line in lines if line)}
    verified_count = 0
    for record in records:
        for ext in ("hea", "atr", "dat"):
            name = f"{record}.{ext}"
            file_path = data / name
            if ext == "dat" and not file_path.is_file():
                continue
            if sha256(file_path.read_bytes()).hexdigest() != manifest[name]:
                raise ValueError(f"PhysioNet checksum mismatch: {name}")
            verified_count += 1
    return verified_count


def audit(data):
    import wfdb

    records = (data / "RECORDS").read_text().split()
    if len(records) != len(set(records)) or len(records) != 48:
        raise ValueError("Expected 48 distinct MIT-BIH record identifiers")
    verified_files = verify_files(data, records)
    record_rows, symbol_rows, support_rows = [], [], []
    members = defaultdict(set)
    counts = Counter()
    patients = defaultdict(set)
    for record in records:
        base = str(data / record)
        header = wfdb.rdheader(base)
        annotations = wfdb.rdann(base, "atr")
        if header.n_sig != 2 or header.fs != 360 or annotations.fs not in (None, 360):
            raise ValueError(f"Unexpected channel count or sampling rate in record {record}")
        leads = tuple(header.sig_name)
        waveform_available = (data / f"{record}.dat").is_file()
        if waveform_available:
            waveform = wfdb.rdrecord(base, physical=False, return_res=16)
            if waveform.d_signal.shape != (header.sig_len, header.n_sig):
                raise ValueError(f"Unexpected decoded waveform shape in record {record}")
        channels = channel_indices(leads)
        participant = patient_id(record)
        cohorts = [COHORTS[0]]
        if channels is not None:
            cohorts.append(COHORTS[1])
            if record not in PACEMAKER_RECORDS:
                cohorts.append(COHORTS[2])
        for cohort in cohorts:
            members[cohort].add(participant)

        status_counts = Counter()
        record_groups = Counter()
        symbols = Counter()
        for sample, symbol in zip(annotations.sample, annotations.symbol, strict=True):
            group, status = disposition(symbol, int(sample), header.sig_len)
            status_counts[status] += 1
            symbols[(symbol, group, status)] += 1
            if status == "included":
                record_groups[group] += 1
                for cohort in cohorts:
                    counts[cohort, group] += 1
                    patients[cohort, group].add(participant)
        if sum(status_counts.values()) != len(annotations.sample):
            raise ValueError(f"Annotation totals disagree for {record}")
        record_rows.append({
            "record_id": record, "patient_id": participant, "sampling_hz": int(header.fs),
            "samples_per_lead": header.sig_len, "source_lead_0": leads[0], "source_lead_1": leads[1],
            "strict_pair": channels is not None, "strict_channel_order": " ".join(map(str, channels or ())),
            "classic_pacemaker_record": record in PACEMAKER_RECORDS,
            "waveform_verified": waveform_available,
            "annotations": len(annotations.sample),
            **{status: status_counts[status] for status in ("included", "non_beat", "unmapped_symbol", "incomplete_window")},
            **{group: record_groups[group] for group in CLASSES},
        })
        for (symbol, group, status), count in sorted(symbols.items()):
            symbol_rows.append(dict(record_id=record, patient_id=participant, symbol=symbol,
                                    aami_class=group, disposition=status, count=count))
    for cohort in COHORTS:
        for group in CLASSES:
            support_rows.append(dict(cohort=cohort, cohort_patients=len(members[cohort]), aami_class=group,
                                     beats=counts[cohort, group], supporting_patients=len(patients[cohort, group]),
                                     supporting_patient_ids=" ".join(sorted(patients[cohort, group]))))
    return verified_files, record_rows, symbol_rows, support_rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/mitdb"))
    parser.add_argument("--out", type=Path, default=Path("outputs/audit"))
    args = parser.parse_args()
    verified, records, symbols, support = audit(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("records", records), ("symbols", symbols), ("class_support", support)):
        write_csv(args.out / f"{name}.csv", rows)
    print(f"{len(records)} records, {len({row['patient_id'] for row in records})} patients, {verified} files checksum-verified")
    for row in support:
        print(f"{row['cohort']} {row['aami_class']}: {row['beats']} beats from {row['supporting_patients']} patients")


if __name__ == "__main__":
    main()
