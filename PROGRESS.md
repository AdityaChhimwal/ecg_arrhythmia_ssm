# Project checkpoint

## 13 December 2026 — Current checkpoint

The [18-page December progress report](docs/phase1-document-verification.md) and the two conference manuscripts ([Part 1](docs/paper-part-1.md) and [Part 2](docs/paper-part-2.md)) include the full two-seed comparison alongside the original Phase 1 evidence. The 13 December revision replaces the longer 20-page report and the earlier 18-page edition. Chapter 5 separates the five-epoch pilot, three-epoch comparison and eight-epoch follow-up. The original data, results and 18 sources are unchanged. The latest Windows checks covered 54 tests and all 185 bundled assets.

- The [reference guide](docs/ECG_Reference_Guide.xlsx) uses the same 18 source numbers as the report and both papers. Twelve sources date from 2024 to 2026. The [source notes](docs/phase1-document-verification.md#reference-checks) distinguish full papers from abstract and database checks.
- The [Phase 2 plan](docs/phase1-plan.md#phase-2-comparisons-and-optional-viewer) adds a secondary compact 1D ResNet baseline and an optional viewer for paired validation beats. Neither is a measured Phase 1 result.
- Run `python panel_demo.py --present` from the project environment to preload the model and press Enter for live prediction. The default JSON interface remains available. Both inputs reproduce the saved example, and the replay rejects a changed waveform.
- The five-epoch CNN pilot supplies the live demonstration. It assigns 97.53% to N on record 101, sample 135299, whose reference class is S.
- The matched three-epoch comparison supplies the original [supervisor error analysis](docs/development-comparison.md#supervisor-error-and-confidence-questions). Its beat file has 70,910 newly wrong observations across four models and three noise draws.
- The [eight-epoch clean control](docs/noise-training-followup.md) is complete for seed 20261127. The original comparison and this control each have four clean and 60 noisy matrices. Recalculation from all 128 matrices agrees with the archived metrics.
- The [fixed follow-up](docs/noise-training-followup.md#equal-budget-comparison) passed checks for 16 clean matrices and all 240 noisy matrices across four models, two arms and two seeds. Across both training seeds, the hybrid averaged 0.3077 on clean validation and 0.1280 at 0 dB after clean training. With synthetic noise augmentation the means were 0.3221 and 0.2874. The augmented CNN averaged 0.3101 and 0.2958 respectively. Preserve the six held-out patients for final evaluation.

## Phase 1 evidence

| Work | Evidence | Verification |
|---|---|---|
| Reproduce an annotated ECG beat | [Waveform](evidence/beat.png), [crop](evidence/beat.json) and [demo](demo.py) | The record-100 fixture reproduces the reference annotation, AAMI label and 216-sample window. |
| Audit the MIT-BIH dataset | [Audit findings](docs/day2-audit.md) and [source tables](evidence/audit/) | The audit reconciled 112,647 annotation events across 48 recordings. All 144 download checksums matched. |
| Establish a patient-disjoint benchmark | [Pipeline](docs/day3-pipeline.md), [split manifest](evidence/split/mitbih_v1.csv) and [configuration](evidence/split/protocol.json) | The 40 eligible MLII/V1 records cover 39 patients. Train, validation and test contain 27, 6 and 6 patients. The manifest regenerates byte for byte. Development preprocessing produced 78,022 beats. |
| Establish a development baseline | [CNN validation metrics](evidence/cnn/validation.json), [majority reference](evidence/majority/metrics.json) and [replay](evidence/error-audit/replay.json) | CNN macro-F1 was 0.3322 versus 0.1905 for always-N on the same 14,449 validation beats. The replay reproduced every confusion-matrix cell. |
| Review prior work and document the methodology | [Literature inventory](docs/literature.csv), [synopsis citation audit](docs/synopsis-citations.csv), [Part 1](docs/paper-part-1.md) and [Part 2](docs/paper-part-2.md) | The inventory documents the evidence consulted for 22 papers. Part 2 adds the implemented pipeline, matched development comparison and synthetic-noise protocol. |
| Verify the report and presentation review copies | [Document verification](docs/phase1-document-verification.md), [package checks](evidence/day9-package-verification.json) and [rehearsal guide](docs/phase1-panel-rehearsal.md) | The current progress report has 18 A4 pages. The earlier 19-page supervisor review and 14-slide presentation are separate files. |
| Reproduce a panel example offline | [Offline demo](docs/phase1-offline-demo.md) and [captured output](evidence/panel_demo.json) | The frozen CNN predicts N for reference sample 135299 of record 101, whose reference class is S. The slim and full caches reproduced the same output. |

## Matched development comparison

The [four-model comparison](docs/development-comparison.md) evaluated the CNN, standalone selective SSM, Transformer and CNN–SSM hybrid on the same development patients. It used training-derived class weights and a common three-epoch budget. Each saved model reproduced its selected confusion matrix. The existing report baseline uses a separate five-epoch CNN run. The noise analysis traces the hybrid’s macro-F1 drop to a shift toward S predictions at 0 dB, with all 14,449 beats predicted as S at −6 dB.

At training seed `20261127`, the [Linux follow-up](docs/development-comparison.md#linux-paired-noise-follow-up) and the Windows benchmark both put the CNN first in all 15 noise conditions. The [second Linux seed](docs/development-comparison.md#training-seed-sensitivity-on-linux) put the Transformer first in 11 of 15. The hybrid collapsed to one class in every −6 dB draw under both seeds, switching from S to N with the second seed.

The [cross-seed summary](evidence/model-comparison/training-seed-summary.json) is regenerated and checked from the two archived Linux runs. It records 19 CNN and 11 Transformer wins across the 30 paired noise trials.

## Scope and open work

- [Synopsis alignment](docs/phase1-alignment-review.md) tracks the numbered core objectives and their evidence.
- The record-100 example uses MLII and V5. The model benchmark uses MLII and V1. Records 201 and 202 belong to one patient and are assigned together.
- The validation Q group contains six unclassifiable beats from two patients. Report Q by annotation symbol and supporting patients. The held-out patients remain reserved for final scoring.
- The [Phase 1 completion record](docs/phase1-completion.md) tracks technical checks, supervisor review, submission requirements and timed rehearsal confirmation.

## Recovery and verification checkpoint

- Base of this recovery milestone: `515ac13638e1ccd99f9cba8f4c4210e7fb9bf2e5`. Follow the [recovery branch](https://github.com/AdityaChhimwal/ecg_arrhythmia_ssm/tree/recovery/phase1-review) for its current published tip.
- The five recovered commits and their three-epoch clean evidence are preserved. The four original unpublished two-epoch commit objects and noise matrices were unavailable. Their substantive robustness and verification scope is represented here by a separately measured three-epoch sweep.
- The four regenerated checkpoints matched the published clean confusion matrices. [Noise evidence](evidence/model-comparison/noise_validation.json) records 60 paired trials. The [reproduction commands](docs/development-comparison.md#paired-synthetic-noise-sensitivity) and `verify_phase1_evidence.py` audit the result scope, split hash, class supports, checkpoint selection and saved metrics.
- Run `python -m unittest discover -s tests -q` with the pinned CPU environment and demo fixture. All 19 tests passed in the recovery checkout, including checks for SNR and identical perturbed inputs across architectures.
- Prioritize a synchronized private review copy, supervisor confirmation, and rehearsal. Keep the held-out patients reserved. For Phase 2, freeze the recorded-noise protocol, capacity and context controls, backend measurements and the conditional INCART decision before final scoring.
- Keep technical changes recoverable in the remote repository. Preserve approved academic copies and any checkpoints required for review separately. Verify the remote ref and artifact checksums before reporting publication.
- Run `python verify_public_tree.py` before publication. The current tracked tree passes its checks for ignored artifacts, personal free-mail addresses, private keys and common hosted-service credentials, including text inside Office Open XML files.

### December panel edition

The December report integrates the matched clean and noise measurements into Chapter 5. The two conference manuscripts have citation-free introductions and numbered references in first-use order. The updated talk includes the comparison and synthetic-noise failure in slides 9 and 10. The private panel package includes the editable academic files, print proofs and runnable project. The VS Code tasks mirror the three commands in the [README](README.md). All 22 tests passed on the verified code and the one-beat demo reproduced the saved output.

## 10 December 2026 - Complete teammate clone

- Added the 48 checksum-verified MIT-BIH recordings, pinned WFDB teaching fixture, frozen train/validation caches, pilot CNN checkpoint and one-beat panel input.
- Added dataset attribution, asset checksums and complete clone instructions. Reserved test patients remain outside all development caches and reported scores.
- Kept the existing experiment evidence and commit history; local environments, alternate trials and private submission copies remain excluded.
- Validation: all 185 bundled asset checksums verified, 45 project tests passed, and the panel/teaching demonstrations ran locally.

## 10 December 2026 - Focused supervisor corrections

- Retained the original model, training, preprocessing, class weights, frozen patient split, datasets, dependencies and all baseline results. No architecture or hyperparameter expansion.
- Added the optional `audit_errors.py` replay: four clean and twelve paired 0 dB matrices match the original evidence. The versioned audit includes per-class metrics, total errors, transition groups and the exact newly wrong beat identities with paired scores.
- Answered the supervisor's five questions in [the development comparison](docs/development-comparison.md#supervisor-error-and-confidence-questions). Distinguished total mistakes from per-class miss rates and high-score errors from paired score increases. The hybrid's 0 dB failure is dominated by S false alarms; no hybrid advantage is forced.
- Corrected C01's verified author byline in the literature CSV/workbook and manuscript sources. Kept the original five-class, patient-wise performance/robustness/cost question without claiming a novel patient-wise CNN–Mamba gap.
- Updated the actual December college report to 19 pages with the original seven chapters, front matter, Introduction and core objectives retained. The five expected outcomes now have explicit Phase 1 status. Private academic copies remain outside the public repository.
- Validation: 49 tests passed; the clean/0 dB replay matched its frozen references. Reserved test patients remain unscored. See the document verification record for the report proof.

## 11 December 2026 — Clean-training control

An eight-epoch clean-training control with the same seed selected epoch 4 for the hybrid. Its macro-F1 reached 0.3134 on clean input and 0.0612 at 0 dB. The first three epochs reproduced the published histories for all four models. All 60 noisy validation matrices and all four clean matrices passed the evidence checks. The 16-page progress edition retains the original chapter structure and records these completed results. Both manuscript sources use the same study populations, reference results and selection rule. The equal-budget augmentation comparison is under way. [Protocol and results](docs/noise-training-followup.md)
