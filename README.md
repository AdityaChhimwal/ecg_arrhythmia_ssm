# State Space Model and ECG Based Arrhythmia Classification

Can a compact CNN–Mamba classify annotated beats from unseen patients at a worthwhile cost in accuracy, noise robustness and latency? We will compare it with CNN, Mamba and Transformer baselines under one patient-grouped protocol.

## Run the introductory example

Use Python 3.12 in the repository root. The commands below are for Windows PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python demo.py
.\.venv\Scripts\python -m unittest discover -s tests -p test_demo.py -v
```

On macOS or Linux, create the environment with `python3.12 -m venv .venv` and substitute `.venv/bin/python` for the Windows interpreter. The first run downloads 65 KB from the version-pinned WFDB source distribution. Each subsequent run checks the cached data against SHA-256. For offline use, copy the same three 100s files into `data/demo/` first.

## What you can reproduce

The [published demonstration trace](evidence/beat.png) and its [machine-readable crop](evidence/beat.json) come from record 100. The WFDB sample named 100s is its first minute. At sample 2044 the reference annotator marked an atrial premature beat. Its group is S. Use `--sample 370` to compare a normal beat. Output defaults to `outputs/demo/`.

- `demo.py` reads the pinned two-channel WFDB 212 example, checks both signal checksums, decodes the annotations present in this fixture and slices a half-open window.
- `plot_beat.py` plots calibrated raw values from both channels on a common scale. The training pipeline applies its documented filtering and normalization to the development cohort.
- `tests/` covers annotation parsing, crops, channel order, patient grouping, filtering and scoring. Install `requirements-cnn.txt` for the complete suite.
- `evidence/` holds the small reference output. Raw datasets and run directories are excluded from Git.

## Evidence and decisions

### Reproduce the full MIT-BIH audit

```powershell
.\.venv\Scripts\python -m pip install -r requirements-audit.txt
.\.venv\Scripts\python download_mitbih.py
.\.venv\Scripts\python audit_mitbih.py
```

The download is about 94 MB. The audit decodes the waveforms and reads all reference annotations using WFDB. It writes three CSVs under `outputs/audit/`. See the [audit findings and CSV descriptions](docs/day2-audit.md).

### Prepare the fixed development split and score its majority baseline

```powershell
.\.venv\Scripts\python -m pip install -r requirements-preprocess.txt
.\.venv\Scripts\python split_mitbih.py
.\.venv\Scripts\python preprocess_mitbih.py
.\.venv\Scripts\python majority_baseline.py
.\.venv\Scripts\python -m unittest discover -s tests -p test_pipeline.py -v
```

The split script reads the versioned Day 2 audit CSVs. The preprocessing command reads the downloaded corpus. The [Day 3 evidence](docs/day3-pipeline.md) links the frozen record assignment, support by annotation symbol, and the validation confusion matrix.

Start with [PROGRESS.md](PROGRESS.md) when resuming. It records checked outputs, source references, unresolved decisions and the next action.

The [experimental roadmap](docs/phase1-plan.md) describes the benchmark, comparison controls and planned evaluation. The [Excel literature workbook](docs/ECG_Literature_Inventory_Day1.xlsx) contains both the [paper inventory](docs/literature.csv) and the [synopsis citation audit](docs/synopsis-citations.csv). Its paper IDs remain stable as the review deepens.

The Day 1 demonstration uses MLII and V5. The development cohort uses the named MLII and V1 pair with patient-level groups.

### Train the compact CNN and reproduce the validation run

```powershell
.\.venv\Scripts\python -m pip install -r requirements-cnn.txt
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python train_cnn.py --epochs 5
```

The training command reads the preprocessed development cache. It saves a checkpoint, class scores and confusion matrix under `outputs/cnn/`. The [CNN walkthrough](docs/day4-cnn-walkthrough.md) works through a real beat, every tensor shape and the measured errors from the versioned pilot in `evidence/cnn/`. [Paper Part 1](docs/paper-part-1.md) contains the introduction and literature survey.

Sources: [MIT-BIH v1.0.0](https://physionet.org/content/mitdb/1.0.0/), [recording and patient notes](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm), [WFDB 100s provenance](https://physionet.org/physiotools/wpg/wpg_8.htm), [version-pinned sample files](https://github.com/bemoody/wfdb/tree/de6b1d3981d69060e6a4d1b4e86375fb0d3ed2d1/data).

Replay the saved CNN with `python audit_validation_errors.py` and regenerate the worked trace with `python plot_error_context.py`. [Day 5 teaching notes and evidence](docs/day5-validation-errors.md).

[The Part 2 manuscript source](docs/paper-part-2.md) describes the methodology.

The [Phase 1 alignment review](docs/phase1-alignment-review.md) connects the synopsis to the implemented pipeline, the paper and the panel evidence.

The [document checks](docs/phase1-document-verification.md) and [panel rehearsal guide](docs/phase1-panel-rehearsal.md) give the evidence and speaking order for Phase 1.

[Replay one ECG beat for the panel](docs/phase1-offline-demo.md) with the frozen CNN, a local one-beat cache and the saved slide 6 result.

See the [Phase 1 completion record](docs/phase1-completion.md) for verified work, remaining approvals and the panel handoff.

[Run the matched four-model development comparison](docs/development-comparison.md) on the same frozen patient split.

## Verify the Phase 1 evidence

Run `python verify_phase1_evidence.py` from the repository root to check the frozen cohort and development class support against the annotation audit, and recompute the metrics from the saved clean and 60 paired synthetic-noise confusion matrices. See the [comparison and reproduction commands](docs/development-comparison.md) and the [synopsis alignment](docs/phase1-alignment-review.md).
