# Project checkpoint

**Updated 1 December 2026 · Day 9 dress-rehearsal candidate**

**Panel:** 11 December 2026, 09:00 IST onwards. **Build freeze:** 6 December. **Working branch:** `main`.

## Completed and verified

| Milestone | Evidence | Verification |
|---|---|---|
| Establish the fresh project | Original GitHub main at `60f73d6`, initially containing README.md only. New local branch uses that exact signed parent. | Original README blob, tree and signed commit identifiers matched GitHub. Previous workspace projects were left untouched. |
| Trace one real beat | `demo.py`, `plot_beat.py`, `tests/test_demo.py`, `evidence/beat.png` and `evidence/beat.json`. Commit `7cba342`. | All five tests passed with the real fixture loaded. All 75 annotation events in the first minute matched the corresponding prefix of the full record-100 reference annotation file. Both lead checksums matched. |
| Inspect supplied requirements | Synopsis pp. 1–3, 5–16 and 20–21, report template pp. 1–4, guidelines items 1–7, A4 conference template §§II–IV and References, student brief §5. | Cover, certificate and declaration agree on all three students, specialization, supervisor and title. Written college templates do not specify an implementation percentage or separate paper-part due dates. |
| Start the literature inventory and correct citation links | `docs/literature.csv` and `docs/synopsis-citations.csv`. | 22 unique paper IDs, chronological order, 22 columns per paper, 22 claim/document checks. Review depth is stated in every row. Includes all 15 references and the named but unlisted Tian article. |
| Plan the panel checkpoint | `docs/phase1-plan.md`. | Ten build days are budgeted for the lead student's 4–5 hours per day. Four calendar days remain before the confirmed panel for feedback, signatures and rehearsal. |
| Export the Day 1 workbook and prepare the restart checkpoint | `docs/ECG_Literature_Inventory_Day1.xlsx`; this file. | Reopened the exported XLSX and matched every cell in both data tables to its source CSV. Verified table filters and frozen heading rows. Reviewed sample layout from both sheets. |
| Complete the full MIT-BIH data audit | `download_mitbih.py`, `audit_mitbih.py`, `evidence/audit/` and `docs/day2-audit.md`. | All 144 source files matched PhysioNet checksums. WFDB decoded 48 records, and dispositions account for all 112,647 annotations. Nine tests passed. |
| Freeze patient groups and prepare the development baseline | `split_mitbih.py`, `preprocess_mitbih.py`, `majority_baseline.py`, `evidence/split/` and `evidence/majority/`. | Thirteen tests passed. Regenerated the manifest byte for byte. The 78,022 train and validation crops match the audit. Validation majority baseline reached 90.92% accuracy and 0.1905 macro-F1. |
| Train the compact CNN and verify the wiring | `train_cnn.py` and `evidence/cnn/`. | Fifteen tests passed. The 20-beat batch reached 100% training accuracy after 20 updates. A fresh CNN reached 0.3322 validation macro-F1 at epoch 1. Its loaded checkpoint reproduced the confusion matrix. |
| Draft Paper Part 1 and write the worked CNN lesson | `docs/paper-part-1.md` and `docs/day4-cnn-walkthrough.md`. | The manuscript contains the Introduction, Literature Survey and ten numbered sources. The walkthrough covers an actual misclassified S beat, tensor shapes, training weights and validation failure modes. |

## Day 5 validation replay

The [lesson](docs/day5-validation-errors.md), per-symbol CSV and waveform figure account for every cell of the original confusion matrix across 14,449 validation beats. Fifteen tests passed. Records 222 and 223 supplied 282 of 291 S beats. The held-out set was kept sealed.

## Paper Part 2

Part 2 retains the Introduction, Literature Survey and ten references from Part 1 and adds Methodology in the supplied IEEE A4 conference template. Word XML checks preserved the original styles, columns, section settings and every previous paragraph. See [the editable manuscript](docs/ECG_Paper_Part_2.docx) and [its source](docs/paper-part-2.md). Methods separates demonstrated preprocessing and CNN selection from the proposed common training budget, controlled noise tests and external evaluation. Independent rendering of the updated Word file yielded three pages. The latest Part 2 explicitly distinguishes the pilot's best-epoch selection from the planned patience rule and describes the training-noise ablation.

## Progress report and alignment review

The [alignment review](docs/phase1-alignment-review.md) maps the implemented protocol and panel deliverables to synopsis sections 3–4 and the college template. The report is available in the checkpoint download in Word and A4 PDF. Its 15-page print proof was inspected, and the Word render reproduced those page starts. Metric values were checked from the frozen confusion matrix. The 15-test project suite passed. The template cover month and physical signatures await supervisor review.

## Panel materials and source corrections

Completed the 12-slide PowerPoint, 12 speaker notes, offline beat walkthrough and a 7:40 team rehearsal plan. The corrected literature workbook changes F03 and C02, preserves all paper IDs, and matches both tables to the source CSVs. Paper Parts 1 and 2 preserve the supplied A4 template styles and clarify the split-unit terminology. The 15-page report proof is unchanged after geometry, typography, citation and contents checks. See [document verification](docs/phase1-document-verification.md) and [rehearsal](docs/phase1-panel-rehearsal.md). The downloadable panel package includes the deck, report, current paper drafts and restoration bundle.

## Day 8 offline demonstration

Added `panel_demo.py` and the [offline demo guide](docs/phase1-offline-demo.md). The slim record-101 cache and full validation cache produced identical scores with the verified checkpoint. Sample 135299 maps to S and the CNN predicts N with a softmax score of 0.9753. The [captured output](evidence/panel_demo.json) includes both labels, the crop, logits and checkpoint hash. All 15 project tests passed. The command rejected a missing sample, a changed label and a different checkpoint. The source claims in the closest competitor's IEEE abstract were checked against the slide 3 notes. The author byline and full protocol still require publisher evidence.

## Day 9 checks and completion tracking

The downloadable dress-rehearsal package combines the checked report, both paper drafts, literature workbook, PowerPoint, a 12-page PDF backup and the one-beat demo. Visual proof of all 12 PDF pages was checked. The [package verification record](evidence/day9-package-verification.json) records file digests, the 15-page A4 proof and the 460-second speaking budget. Fifteen tests passed from the fresh checkout, and the frozen validation replay matched the confusion matrix. The [Phase 1 completion record](docs/phase1-completion.md) is the handoff status. A reminder checks it daily and will notify Aditya after required items are closed.

## Current stage and decisions

- The first demonstrated output is an annotated raw beat. Record 100 has MLII and V5. Sample 2044 is a reference A, grouped into S. The crop is [1972, 2188), with shape (2, 216). Filtering, cohort selection and model training are subsequent stages.
- The recommended Phase 1 threshold is a reproducible data pipeline, one development baseline, literature and methodology drafts, report, slides and rehearsal. Supervisor confirmation is pending.
- The abstract of the IEEE IDAP 2026 paper, [C01](https://doi.org/10.1109/IDAP71869.2026.11727958), already reports a patient-wise MIT-BIH CNN–Mamba comparison. Scope the contribution to the matched five-class protocol if estimable. Avoid novelty or absence claims. The full paper, byline, exact leads, split membership, timing protocol and class support remain to verify. Use S03 for the two-lead comparator and S13 for the adjacent lightweight baseline.
- The strict MLII/V1 candidate has 40 records from 39 patients. Group records 201 and 202 together. The strict cohort has 3,895 Q beats from seven patients, with 3,880 from records 107 and 217. With classic pacemaker records excluded, it has 15 Q beats from five. Proposed primary cohort retains pacing, subject to review. Report Q by symbol and supporting patient. See the [audit findings](docs/day2-audit.md).
- The [development protocol](docs/day3-pipeline.md) freezes 27 training, 6 validation and 6 test patients. Only training and validation beats were materialized. Validation Q contains six unclassifiable beats, while test Q is dominated by one paced patient. Record 217 is in training to retain the sole paced-fusion examples.
- The first CNN pilot used the Ryzen 5 3550H CPU. Its 8,933-parameter checkpoint recovered 769 of 989 validation V beats. S recall was 1.37%. F and Q recall were both 0.00%. The GTX 1650 and a genuine Mamba forward/backward test remain relevant to the later architecture comparison.

## Errors and external dependencies

- Confirmed Day 4 at 2ed5c13 on both remote branches. The D: checkout contains the raw corpus, preprocessed crops and trained checkpoint. This session uses a download because the relocated project is outside its writable workspace. The earlier temporary Day 5 commit was unavailable. Its findings and checks were recovered by replaying the same model without retraining.
- The original workbook export was interrupted. The verified workbook listed above completes that work. Excel desktop automation was unavailable in the execution environment; file verification used an independent XLSX reader.
- Await department paper deadlines, panel duration, supervisor review and signature slots, binding cutoff and actual machine memory. Printed month and official title/spelling should be confirmed at proof stage.

## Pending work and exact next steps

1. Use the [dress-rehearsal guide](docs/phase1-panel-rehearsal.md) for an actual timed run with the team and the offline backup. Record the elapsed time, handoffs and any corrections in the [completion record](docs/phase1-completion.md).
2. Resolve supervisor feedback, the cover month, approved IEEE author identifiers, the signed hard copy and binding. Document any explicitly accepted limitation on the closest-paper citation.
3. Freeze the reviewed files and update the completion record with the final revision once all required items are closed. The build freeze is scheduled for 6 December and the panel starts 11 December at 09:00 IST.
4. Begin Phase 2 after the panel with matched four-model training, controlled ablations, noise curves and held-out scoring.

## Resuming after an interruption

Start with this file, `git status --short --branch` and `git log --oneline -4`. Confirm that listed outputs exist. If a milestone is already verified, continue with the first incomplete step. After each meaningful milestone, update this file with outputs, checks, decisions, sources, blockers and the next action. Publish the verified history to `main` when access permits. Keep raw data and credentials outside Git.
