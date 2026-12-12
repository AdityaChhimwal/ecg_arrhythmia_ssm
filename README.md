# State Space Model and ECG Based Arrhythmia Classification

This B.Tech project compares four lightweight classifiers on the same annotated heartbeats from unseen patients. The inputs are MLII and V1 waveforms cropped around a reference beat. The output is one of five groups (N, S, V, F, Q).

## Clone the complete runnable project

The repository includes all 48 raw MIT-BIH recordings (waveforms, headers and annotations), the frozen train/validation beat arrays, the five-epoch pilot CNN checkpoint and both demonstration inputs. The bundled assets total about 230 MB. A normal clone downloads the actual files; Git LFS and a separate panel ZIP are not required for running the project.

On Windows, install Git and Python 3.13, then run:

```powershell
git clone https://github.com/AdityaChhimwal/ecg_arrhythmia_ssm.git
cd ecg_arrhythmia_ssm
py -3.13 verify_project_assets.py
```

Follow the environment and inference commands below. Dependency installation needs an internet connection once; the supplied data and saved CNN then work offline. On Linux, use Python 3.13 and `.venv/bin/python`; for macOS, install a platform-compatible PyTorch build.

See [dataset attribution](data/README.md) and [bundled outputs](outputs/README.md). `project-assets.json` records the size, SHA-256 and Git object hash of every bundled asset. The reserved test patients appear in the raw corpus and frozen split only; no test beat cache or test performance is supplied.

## Run the Phase 1 demonstration

**From a fresh clone**, the following command audits the versioned development evidence. It uses only Python's standard library and runs offline.

```powershell
py -3.13 verify_phase1_evidence.py
```

Expected summary: `Verified 40 recordings, 4 clean results and 60 paired noise trials`.

Audit the tracked public tree before publishing a review checkpoint.

```powershell
py -3.13 verify_public_tree.py
```

**For live inference**, use this cloned repository. It includes the frozen CNN, the record-101 input and the record-100 teaching fixture. Prepare the Windows environment once while online. Run from the project root.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cnn.txt
.\.venv\Scripts\python.exe panel_demo.py --present
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

In VS Code, use **Terminal → Run Task** and select **Verify Phase 1 evidence**, **Replay panel beat** or **Run project tests** after creating the environment. On Linux or macOS, use `.venv/bin/python` and install a PyTorch build appropriate for the platform. The reference environment is Windows, Python 3.13 and PyTorch CPU 2.9.1.

Start the presentation command before speaking. It loads the frozen checkpoint and checks the beat, then waits for Enter to compute the prediction. Omit `--present` for the original JSON output. Startup time includes importing PyTorch and reading files. The inference timings below measure the forward pass only.

The [panel example](docs/phase1-offline-demo.md) replays an actual classification error. Record 101, sample 135299, has reference symbol A (group S). The five-epoch pilot CNN predicts N on a 2 × 216 input. Compare the output with the [saved prediction](evidence/panel_demo.json). The [record-100 teaching example](demo.py) uses MLII/V5 and verifies the bundled fixture against its pinned source checksums.

## Phase 1 findings

The audit retained 40 recordings from 39 patients. The frozen groups contain 27 training, six validation and six reserved test patients. The matched experiment used the same 63,573 training beats, 14,449 validation beats, minibatch order, training weights and three-epoch budget for all four architectures.

| Architecture | Clean macro-F1 | Macro-F1 at 0 dB¹ | Parameters | Median CPU inference |
|---|---:|---:|---:|---:|
| CNN | 0.3197 | 0.2667 | 8,933 | 0.422 ms |
| Mamba-style SSM | 0.3077 | 0.1605 | 2,597 | 1.834 ms |
| Transformer | 0.3061 | 0.2287 | 3,013 | 1.628 ms |
| CNN–SSM hybrid | 0.3061 | 0.0308 | 10,597 | 2.191 ms |

¹ Mean across three paired synthetic-noise draws. Times are batch-one FP32 forward passes on the recorded CPU implementation. The CNN led on clean macro-F1 and median inference time. The hybrid predicted S for every validation beat at −6 dB. The separate five-epoch pilot scored 0.3322 versus 0.1905 for always predicting N. The six reserved patients have no reported performance scores. [Clean results, class metrics and noise analysis](docs/development-comparison.md)

The table uses training seed `20261127`. A second Linux seed changed the clean and noise rankings. The Transformer led 11 of 15 noise trials, and the hybrid predicted N for every beat at −6 dB. [Training-seed sensitivity](docs/development-comparison.md#training-seed-sensitivity-on-linux)

## Reproduce the development pipeline

After installing the CPU requirements above, run the commands below from the project root. The raw corpus and development caches are already bundled. The download command is optional and restores files from PhysioNet. The audit covers the full MIT-BIH corpus. Preprocessing, training and scoring use only the training and validation patients in the frozen manifest. The regenerated audit and split go to `outputs/`, where you can check them against the versioned evidence.

```powershell
.\.venv\Scripts\python.exe download_mitbih.py
.\.venv\Scripts\python.exe audit_mitbih.py
.\.venv\Scripts\python.exe split_mitbih.py --audit outputs/audit --out outputs/split
$frozen = (Get-FileHash evidence/split/mitbih_v1.csv).Hash
$rebuilt = (Get-FileHash outputs/split/mitbih_v1.csv).Hash
if ($frozen -ne $rebuilt) { throw 'Regenerated split differs from the frozen manifest' }
.\.venv\Scripts\python.exe preprocess_mitbih.py
.\.venv\Scripts\python.exe majority_baseline.py --out outputs/majority
.\.venv\Scripts\python.exe train_cnn.py --epochs 5
.\.venv\Scripts\python.exe audit_validation_errors.py
.\.venv\Scripts\python.exe compare_models.py
.\.venv\Scripts\python.exe evaluate_noise.py
```

`data/` holds raw inputs. `outputs/` holds local caches, weights and runs. `evidence/` contains the versioned audit tables, split, confusion matrices and performance measurements. `tests/` covers decoding, preprocessing, leakage checks, model gradients, paired perturbations and result verification.

The optional supervisor error audit reuses the matched checkpoints: run `python audit_errors.py` after `python compare_models.py`. It records class-wise errors, exact clean-to-0 dB failures and paired confidence changes while checking the original confusion matrices. [Questions and measured answers](docs/development-comparison.md#supervisor-error-and-confidence-questions) · [Saved audit](evidence/error-audit/noise_errors.json) · [Affected beats](evidence/error-audit/zero_db_new_errors.csv.gz)

In the separate [eight-epoch clean control](docs/noise-training-followup.md), the hybrid reached 0.3134 clean macro-F1 and 0.0612 at 0 dB. It missed all 291 clean S beats. Across both training seeds, the hybrid averaged 0.3077 on clean validation and 0.1280 at 0 dB after clean training. With synthetic noise augmentation the means were 0.3221 and 0.2874. The augmented CNN averaged 0.3101 and 0.2958 respectively. The reserved patients remain unscored.

## Project and panel materials

| Material | Where to find it |
|---|---|
| Phase 2 additions | [Secondary 1D ResNet comparison and optional validation viewer](docs/phase1-plan.md#phase-2-comparisons-and-optional-viewer) |
| Objective-by-objective evidence and expected outcomes | [Synopsis alignment](docs/phase1-alignment-review.md) |
| Technical status, submission requirements and next steps | [Completion record](docs/phase1-completion.md) and [progress log](PROGRESS.md) |
| Current literature and study comparisons | [18-source guide](docs/ECG_Reference_Guide.xlsx) and [source checks](docs/phase1-document-verification.md#reference-checks) |
| Earlier background reading | [Day 1 inventory of 22 papers](docs/ECG_Literature_Inventory_Day1.xlsx) |
| Manuscripts | [Part 1](docs/paper-part-1.md) and [Part 2 with methodology](docs/paper-part-2.md) |
| Talk, demonstration and examiner questions | [Rehearsal guide](docs/phase1-panel-rehearsal.md) |
| Progress report, editable papers and slides | [Edition guide](docs/phase1-document-verification.md) for the private academic files. The runnable project is included in this repository. |
| Primary dataset and teaching fixture | [MIT-BIH v1.0.0](https://physionet.org/content/mitdb/1.0.0/) and [WFDB sample files](https://github.com/bemoody/wfdb/tree/de6b1d3981d69060e6a4d1b4e86375fb0d3ed2d1/data) |
