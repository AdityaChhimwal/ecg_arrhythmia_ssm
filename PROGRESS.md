# Project checkpoint

## Phase 1 evidence

| Work | Evidence | Verification |
|---|---|---|
| Reproduce an annotated ECG beat | [Waveform](evidence/beat.png), [crop](evidence/beat.json) and [demo](demo.py) | The record-100 fixture reproduces the reference annotation, AAMI label and 216-sample window. |
| Audit the MIT-BIH dataset | [Audit findings](docs/day2-audit.md) and [source tables](evidence/audit/) | The audit reconciled 112,647 annotation events across 48 recordings. All 144 download checksums matched. |
| Establish a patient-disjoint benchmark | [Pipeline](docs/day3-pipeline.md), [split manifest](evidence/split/mitbih_v1.csv) and [configuration](evidence/split/protocol.json) | The 40 eligible MLII/V1 records cover 39 patients. Train, validation and test contain 27, 6 and 6 patients. The manifest regenerates byte for byte. Development preprocessing produced 78,022 beats. |
| Establish a development baseline | [CNN validation metrics](evidence/cnn/validation.json), [majority reference](evidence/majority/metrics.json) and [replay](evidence/error-audit/replay.json) | CNN macro-F1 was 0.3322 versus 0.1905 for always-N on the same 14,449 validation beats. The replay reproduced every confusion-matrix cell. |
| Review prior work and document the methodology | [Literature inventory](docs/literature.csv), [synopsis citation audit](docs/synopsis-citations.csv), [Part 1](docs/paper-part-1.md) and [Part 2](docs/paper-part-2.md) | The inventory documents the evidence consulted for 22 papers. Part 2 adds the developed pipeline and the proposed comparison protocol. |
| Verify the report and presentation review copies | [Document verification](docs/phase1-document-verification.md), [package checks](evidence/day9-package-verification.json) and [rehearsal guide](docs/phase1-panel-rehearsal.md) | The report proof spans 15 A4 pages. The panel deck has 12 slides and a PDF backup. |
| Reproduce a panel example offline | [Offline demo](docs/phase1-offline-demo.md) and [captured output](evidence/panel_demo.json) | The frozen CNN predicts N for reference sample 135299 of record 101, whose reference class is S. The slim and full caches reproduced the same output. |

## Matched development comparison

The [four-model comparison](docs/development-comparison.md) evaluated the CNN, standalone selective SSM, Transformer and CNN–SSM hybrid on the same development patients. It used training-derived class weights and a common three-epoch budget. Each saved model reproduced its selected confusion matrix. The existing report baseline uses a separate five-epoch CNN run.

## Scope and open work

- [Synopsis alignment](docs/phase1-alignment-review.md) tracks the numbered core objectives and their evidence.
- The record-100 example uses MLII and V5. The model benchmark uses MLII and V1. Records 201 and 202 belong to one patient and are assigned together.
- The validation Q group contains six unclassifiable beats from two patients. Report Q by annotation symbol and supporting patients. The held-out patients remain reserved for final scoring.
- The [Phase 1 completion record](docs/phase1-completion.md) tracks technical checks, supervisor review, submission requirements and timed rehearsal confirmation.
