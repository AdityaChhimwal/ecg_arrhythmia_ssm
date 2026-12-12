# Phase 1 evidence as of 12 December 2026

The December progress report records development results. This checklist covers technical evidence. It does not confirm submission, signatures or the panel outcome.

| Requirement | Evidence | Status |
|---|---|---|
| Named two-lead patient-disjoint pipeline | [Manifest](../evidence/split/mitbih_v1.csv), [audit](day2-audit.md) and [preprocessing](day3-pipeline.md) | 40 recordings, 39 patients, 94,142 eligible beats. |
| Four working architectures | [Matched results](development-comparison.md) | Four clean validation runs, per-class metrics and CPU cost measurements. |
| Robustness analysis | [Trial matrices](../evidence/model-comparison/noise_validation.json) | Four architectures × five SNRs × three draws. The [eight-epoch follow-up](noise-training-followup.md) adds 240 trials across two seeds and two training conditions. Testing with recorded artifacts remains open. |
| Working demonstration | [Panel trace](../evidence/panel_demo.json) and [instructions](phase1-offline-demo.md) | Replayed end to end from the frozen weights and one-beat cache. The last Windows verification passed all 54 tests and checked 185 bundled assets. |
| College progress report | Private December 2026 DOCX and PDF | The [current 20-page edition](phase1-document-verification.md) retains the template front matter, seven chapters, chapter-numbered captions and 18 references shared with the [comparison workbook](ECG_Reference_Guide.xlsx). |
| Literature and paper drafts | [Workbook](ECG_Literature_Inventory_Day1.xlsx), [Part 1](paper-part-1.md) and [Part 2](paper-part-2.md) | The private conference documents retain the template and share the same citation-free introduction and literature survey. Author identifiers await confirmation. The closest IEEE study is cited by title and DOI from its publisher abstract. |
| Presentation and fallback | Private PPTX, PDF and [speaking guide](phase1-panel-rehearsal.md) | Twelve speaking slides, two viva slides and notes. The actual team rehearsal time is unrecorded. |
| Submission | Department instructions | The 11 December panel instructions called for a single-sided A4 spiral-bound report signed by the supervisor and students. |

The [objective map](phase1-alignment-review.md) distinguishes the completed Phase 1 outcomes from the remaining whole-project objectives. The held-out patient evaluation remains reserved for a locked final protocol.
