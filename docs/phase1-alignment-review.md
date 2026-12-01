# Phase 1 alignment review

Reviewed 1 December 2026 against the supplied synopsis, the college report template and the written formatting guidelines. The panel starts on 11 December at 09:00 IST. The ten-day plan schedules the build freeze for 6 December and leaves 7–10 December for corrections, signatures, printing, binding and rehearsal.

| Requirement | Status and evidence |
|---|---|
| Synopsis p. 10, §3.2. Two-lead, five-class patient-independent investigation | The [manifest](../evidence/split/mitbih_v1.csv) fixes 39 grouped patients across 40 MLII/V1 records. The held-out scores remain pending. Each validity claim refers to the tested cohort. |
| Synopsis pp. 11–12, §§4.1–4.3. Audit, named lead selection, beat windows and split | [Audit](day2-audit.md) and [pipeline](day3-pipeline.md) document 94,142 eligible strict-cohort beats, 27/6/6 patients, 360 Hz, offline filtering and the 216-sample crop. The Phase 1 teaching fixture uses record 100 and V5. The model uses MLII/V1. |
| Synopsis p. 11, Table 4.1. Five-class mapping | The working table prints f and Q in the final row while naming paced beats. The [implementation](../audit_mitbih.py) includes the WFDB paced symbol /, documented in the symbol audit and Methods. The primary development cohort retains paced records. Confirm this scope with the supervisor before the final comparison. |
| Synopsis p. 15, §§4.5–4.6. Four models and training protocol | One CNN and the always-N reference are measured. The [Part 2 methodology](paper-part-2.md) records the five-epoch pilot, training-count weights and best-epoch selection. It restores the synopsis's common patience-based early-stopping plan for Phase 2 and specifies the separate training-noise ablation. |
| Synopsis pp. 15–16, §§4.6–4.7. Robustness, external transfer and cost | [Pilot config and timing](../evidence/cnn/run.json) cover model-only CPU measurements. Matched cost, controlled noise and conditional INCART work are pending. A GPU query confirmed a GTX 1650 with 4,096 MiB VRAM and driver 566.36. A genuine selective-scan forward/backward run still has to succeed on the intended backend. |
| Literature and gap | The [inventory](literature.csv) records source versions. The [closest published abstract](https://ieeexplore.ieee.org/abstract/document/11727958/) already reports a four-class patient-wise MIT-BIH hybrid and competing models. The project tests the hybrid in a specified five-class MLII/V1 comparison. Full text, verified byline and exact comparison details are still open. |
| College progress report, template pp. 1–4 and formatting guidelines items 1–7 | The distributed draft includes the original template emblem, verified team details, signature lines, table of contents, seven chapters, abstract and sequential references. A4 print proof reviewed across 15 pages. Independent Word rendering agrees on the chapter start pages. The draft preserves the template's November 2026 cover month pending the supervisor's proof review. |
| Research paper Parts 1 and 2 | [Part 1](paper-part-1.md) Introduction and Literature Survey were retained. [Part 2](ECG_Paper_Part_2.docx) adds Methodology in the supplied A4 template. The latest Word render contains three pages. |
| College presentation and viva | The slide deck, speaker notes and complete rehearsal remain the next panel deliverable. The current [worked lesson](day5-validation-errors.md) supports the reference-beat demonstration and the minority-class discussion. |

## What the numbers support

The compact CNN achieved 0.3322 validation macro-F1 versus 0.1905 for the always-N reference on the same 14,449 beats from six patients. Accuracy moved from 90.92% to 90.72%. The primary metric improved mainly through 769 correct V predictions out of 989. The CNN recovered four S beats, zero F beats and zero Q beats. Those results identify where the pipeline needs comparison and error analysis. The reported numbers measure two predictors on one development split.

The closest paper's abstract reports CNN+BiLSTM macro-F1 of 0.4320 and CNN+Mamba macro-F1 of 0.3718. The abstract reports a latency advantage for its hybrid over its CNN. This directly motivates treating quality and speed as different outcomes. The exact lead pair, partition membership, label support and device are required before making a numerical comparison with this project.

## Freeze decisions before final testing

Resolve whether the paced cohort is the primary target, finalize the architecture and matched compute budgets, and define what magnitude of gain is sufficient for the extra cost. Preserve the existing split for the reported development runs. Use the same class-support convention and disclose supporting patients and source symbols in the final evaluation.
