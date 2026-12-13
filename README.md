# State Space Model and ECG Based Arrhythmia Classification

This B.Tech project compares four lightweight classifiers on the same annotated validation beats from six people excluded from training. The inputs are MLII and V1 waveforms cropped around a reference beat. The output is one of five groups (N, S, V, F, Q).

## Run from a fresh clone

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

The [panel example](docs/phase1-panel-rehearsal.md#offline-demonstration) replays an actual classification error. Record 101, sample 135299, has reference symbol A (group S). The five-epoch pilot CNN predicts N on a 2 × 216 input. Compare the output with the [saved prediction](evidence/panel_demo.json). The [record-100 teaching example](demo.py) uses MLII/V5 and verifies the bundled fixture against its pinned source checksums.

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

Use the prepared environment from the repository root. The live demo above needs no training. These optional commands start new runs under `outputs/reproduction` and leave the bundled pilot, data and reference scores intact. The audit reads all 48 recording headers and annotations. Training and validation use only the development patients.

```powershell
$python = ".\.venv\Scripts\python.exe"
$run = "outputs/reproduction"
if (Test-Path $run) { throw "Choose a fresh output directory to keep previous runs." }
function Invoke-EcgStep {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "ECG step failed. Check the output above." }
}
Invoke-EcgStep audit_mitbih.py --out "$run/audit"
Invoke-EcgStep split_mitbih.py --audit "$run/audit" --out "$run/split"
$frozen = (Get-FileHash evidence/split/mitbih_v1.csv).Hash
$rebuilt = (Get-FileHash "$run/split/mitbih_v1.csv").Hash
if ($frozen -ne $rebuilt) { throw "Regenerated split differs from the frozen manifest." }
Invoke-EcgStep preprocess_mitbih.py --out "$run/beats"
Invoke-EcgStep majority_baseline.py --cache "$run/beats" --out "$run/majority"
Invoke-EcgStep train_cnn.py --cache "$run/beats" --output "$run/cnn" --evidence "$run/cnn/evidence" --epochs 5
Invoke-EcgStep audit_validation_errors.py --cache "$run/beats" --checkpoint "$run/cnn/beat_cnn.pt" --reference "$run/cnn/evidence/confusion.csv" --output "$run/pilot-audit"
$models = "$run/model-comparison"
Invoke-EcgStep compare_models.py --cache "$run/beats" --output "$models/validation.json"
Invoke-EcgStep evaluate_noise.py --cache "$run/beats" --reference "$models/validation.json" --checkpoints $models --output "$models/noise_validation.json"
Invoke-EcgStep audit_errors.py --cache "$run/beats" --reference "$models/validation.json" --noise-reference "$models/noise_validation.json" --checkpoints $models --out "$run/error-audit"
```

The final command checks class-wise errors, clean-to-noisy changes at 0 dB and confidence changes against the matrices for the newly trained models. [Supervisor questions and measured answers](docs/development-comparison.md#supervisor-error-and-confidence-questions) · [Saved audit](evidence/error-audit/noise_errors.json) · [Affected beats](evidence/error-audit/zero_db_new_errors.csv.gz)

In the separate [eight-epoch clean control](docs/noise-training-followup.md), the hybrid reached 0.3134 clean macro-F1 and 0.0612 at 0 dB. It missed all 291 clean S beats. Across both training seeds, the hybrid averaged 0.3077 on clean validation and 0.1280 at 0 dB after clean training. With synthetic noise augmentation the means were 0.3221 and 0.2874. The augmented CNN averaged 0.3101 and 0.2958 respectively. The reserved patients remain unscored.

## Project documents

| Question | Evidence |
|---|---|
| What did Phase 1 achieve? | [Objectives, assumptions and Phase 2 plan](docs/phase1-alignment-review.md) |
| Where are the model results? | [Four-model comparison and confusion matrices](docs/development-comparison.md) and [two-seed follow-up](docs/noise-training-followup.md) |
| How do I present the live example? | [Demo and viva guide](docs/phase1-panel-rehearsal.md#offline-demonstration) |
| Which research supports the study? | [Reference workbook](docs/ECG_Reference_Guide.xlsx) and [source checks](docs/phase1-document-verification.md#reference-checks) |
| Where are the manuscripts? | [Part 1](docs/paper-part-1.md) and [Part 2 with methodology](docs/paper-part-2.md) |
| How do I verify the release? | [Project checkpoint](PROGRESS.md), [data attribution](data/README.md) and [asset manifest](project-assets.json) |

The university copies contain student identifiers and are kept outside version control. The public project includes the pilot checkpoint and the comparison evidence. Recreating comparison weights requires training. For the live demonstration, use the bundled pilot without retraining.
