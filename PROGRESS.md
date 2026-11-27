# Project checkpoint

**Updated 27 November 2026 · Phase 1, Day 1**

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

## Current stage and decisions

- The first demonstrated output is an annotated raw beat. Record 100 has MLII and V5. Sample 2044 is a reference A, grouped into S. The crop is [1972, 2188), with shape (2, 216). Filtering, cohort selection and model training are subsequent stages.
- The recommended Phase 1 threshold is a reproducible data pipeline, one development baseline, literature and methodology drafts, report, slides and rehearsal. Supervisor confirmation is pending.
- The abstract of the IEEE IDAP 2026 paper, [C01](https://doi.org/10.1109/IDAP71869.2026.11727958), already reports a patient-wise MIT-BIH CNN–Mamba comparison. Scope the contribution to the matched five-class protocol if estimable. Avoid novelty or absence claims. The full paper, byline, exact leads, split membership, timing protocol and class support remain to verify. Use S03 for the two-lead comparator and S13 for the adjacent lightweight baseline.
- Group records 201 and 202. Count class-supporting people before freezing a split. Resolve how pacing affects Q and whether the preferred MLII/V1 cohort can support all five groups. See F03 and the [PhysioNet recording notes](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm).
- The GTX 1650 is optional for the first CNN. A genuine Mamba forward/backward test is a later feasibility check. No trained-model metrics have been produced.

## Errors and external dependencies

- The authenticated GitHub account reported push rights, but the integration returned HTTP 403 when creating the new branch. The local Git HTTPS transport could not resolve github.com. Local history remains based on the original GitHub commit. No remote branch or push has been verified.
- The original workbook export was interrupted. The verified workbook listed above completes that work. Excel desktop automation was unavailable in the execution environment; file verification used an independent XLSX reader.
- Await department paper deadlines, panel duration, supervisor review and signature slots, binding cutoff and actual machine memory. Printed month and official title/spelling should be confirmed at proof stage.

## Pending work and exact next steps

1. The first teaching milestone is complete. Begin the next session by checking the student's answer to the beat-detection question, then proceed to the Day 2 data audit. A portable archive of this branch can be produced with `git bundle create ECG_history.bundle phase1-nov-2026` and checked with `git bundle verify ECG_history.bundle`.
2. Day 2: obtain MIT-BIH v1.0.0 and checksums, load all 48 records using WFDB, record lead names/order, sampling metadata, symbol frequencies and a complete annotation disposition. Reconcile totals before and after lead/edge exclusions. Produce a per-class distinct-patient table under candidate inclusion rules, including the effect of paced records.
3. Bring the lead-pair, Q and phase-boundary choices to the supervisor. Freeze eligible groups and split rules only after support is known. Day 3 is the first development-only majority baseline. A clinical or final-test performance claim at this checkpoint would be premature.
4. Complete the CNN, paper snapshots, progress report, slide deck and viva walkthroughs on the dates in the roadmap. Reserve the common four-model test, controlled ablations, noise curves, efficiency comparison and conditional INCART transfer for Phase 2.

## Resuming after an interruption

Start with this file, `git status --short --branch` and `git log --oneline -4`. Confirm that listed outputs exist. If a milestone is already verified, continue with the first incomplete step. After each meaningful milestone, update this file in the same commit with outputs, checks, decisions, sources, blockers and the next action. Push only the working branch when access permits. Record newly confirmed remote status. Keep raw data and credentials outside Git.
