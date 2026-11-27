# Project checkpoint

**Updated 27 November 2026 · Phase 1, Day 3 milestone**

**Panel:** 11 December 2026, 09:00 IST onwards. **Build freeze:** 6 December. **Working branch:** `phase1-nov-2026`.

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

## Current stage and decisions

- The first demonstrated output is an annotated raw beat. Record 100 has MLII and V5. Sample 2044 is a reference A, grouped into S. The crop is [1972, 2188), with shape (2, 216). Filtering, cohort selection and model training are subsequent stages.
- The recommended Phase 1 threshold is a reproducible data pipeline, one development baseline, literature and methodology drafts, report, slides and rehearsal. Supervisor confirmation is pending.
- The abstract of the IEEE IDAP 2026 paper, [C01](https://doi.org/10.1109/IDAP71869.2026.11727958), already reports a patient-wise MIT-BIH CNN–Mamba comparison. Scope the contribution to the matched five-class protocol if estimable. Avoid novelty or absence claims. The full paper, byline, exact leads, split membership, timing protocol and class support remain to verify. Use S03 for the two-lead comparator and S13 for the adjacent lightweight baseline.
- The strict MLII/V1 candidate has 40 records from 39 patients. Group records 201 and 202 together. The strict cohort has 3,895 Q beats from seven patients, with 3,880 from records 107 and 217. With classic pacemaker records excluded, it has 15 Q beats from five. Proposed primary cohort retains pacing, subject to review. Report Q by symbol and supporting patient. See the [audit findings](docs/day2-audit.md).
- The [development protocol](docs/day3-pipeline.md) freezes 27 training, 6 validation and 6 test patients. Only training and validation beats were materialized. Validation Q contains six unclassifiable beats, while test Q is dominated by one paced patient. Record 217 is in training to retain the sole paced-fusion examples.
- The GTX 1650 is optional for the first CNN. A genuine Mamba forward/backward test is a later feasibility check. No trained-model metrics have been produced.

## Errors and external dependencies

- GitHub write integration still returns HTTP 403. Direct Git reaches GitHub and a fresh device authorization was started. Verify the remote branch tip after device approval.
- The requested D:\good_projects folder exists but is outside this session's writable roots. The working checkout remains in the original workspace.
- The original workbook export was interrupted. The verified workbook listed above completes that work. Excel desktop automation was unavailable in the execution environment; file verification used an independent XLSX reader.
- Await department paper deadlines, panel duration, supervisor review and signature slots, binding cutoff and actual machine memory. Printed month and official title/spelling should be confirmed at proof stage.

## Pending work and exact next steps

1. Verify the project branch on GitHub after device authorization and record the published tip.
2. Day 4: implement the compact CNN, use the frozen training and validation cache, verify one-batch overfitting, report per-class validation outcomes and complete the Paper Part 1 draft. Keep held-out test predictions for the frozen model comparison.
3. Complete the CNN, paper snapshots, progress report, slide deck and viva walkthroughs on the dates in the roadmap. Reserve the common four-model test, controlled ablations, noise curves, efficiency comparison and conditional INCART transfer for Phase 2.

## Resuming after an interruption

Start with this file, `git status --short --branch` and `git log --oneline -4`. Confirm that listed outputs exist. If a milestone is already verified, continue with the first incomplete step. After each meaningful milestone, update this file in the same commit with outputs, checks, decisions, sources, blockers and the next action. Push only the working branch when access permits. Record newly confirmed remote status. Keep raw data and credentials outside Git.
