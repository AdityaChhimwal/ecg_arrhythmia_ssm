# Phase 1 alignment review

This review aligns the demonstrated work with the project's synopsis and academic deliverables.

## Core objectives in synopsis §3.3

| Objective | Phase 1 status |
|---|---|
| 1. Reproducible patient-independent MIT-BIH pipeline | Complete for the fixed cohort. The audit, preprocessing and frozen split are verified. |
| 2. Develop and compare four lightweight models | The matched development validation comparison is complete. Independent held-out scoring, ablations and optimized-backend verification are open. |
| 3. Robustness, generalization and efficiency | Partial. The development comparison measures parameter count, weight bytes and CPU inference timing. The paired synthetic-noise development sweep is measured. Recorded acquisition noise and conditional INCART evaluation are open. |

| Requirement | Status and evidence |
|---|---|
| Synopsis p. 10, §3.2. Two-lead, five-class patient-independent investigation | The [manifest](../evidence/split/mitbih_v1.csv) fixes 39 grouped patients across 40 MLII/V1 records. The held-out scores remain pending. Each validity claim refers to the tested cohort. |
| Synopsis pp. 11–12, §§4.1–4.3. Audit, named lead selection, beat windows and split | [Audit](day2-audit.md) and [pipeline](day3-pipeline.md) document 94,142 eligible strict-cohort beats, 27/6/6 patients, 360 Hz, offline filtering and the 216-sample crop. The Phase 1 teaching fixture uses record 100 and V5. The model uses MLII/V1. |
| Synopsis p. 11, Table 4.1. Five-class mapping | The working table prints f and Q in the final row while naming paced beats. The [implementation](../audit_mitbih.py) includes the WFDB paced symbol /, documented in the symbol audit and Methods. The primary development cohort retains paced records. Confirm this scope with the supervisor before the final comparison. |
| Synopsis p. 15, §§4.5–4.6. Four models and training protocol | The four models have a [matched three-epoch validation comparison](development-comparison.md) with common training-class weights, minibatch order and checkpoint selection. The [eight-epoch comparison](noise-training-followup.md) covers two training seeds with and without synthetic augmentation. Ablations and independent held-out evaluation remain open. |
| Synopsis pp. 15–16, §§4.6–4.7. Robustness, external transfer and cost | [Matched validation evidence](../evidence/model-comparison/validation.json) includes CPU latency, weight size and trainable parameters. The [paired synthetic sweep](../evidence/model-comparison/noise_validation.json) covers four models, five SNRs and three draws. Recorded artifacts, conditional INCART evaluation and optimized-backend verification remain open. |
| Literature and gap | The [inventory](literature.csv) records source versions. The [closest published abstract](https://ieeexplore.ieee.org/abstract/document/11727958/) already reports a four-class patient-wise MIT-BIH hybrid and competing models. The project tests the hybrid in a specified five-class MLII/V1 comparison. The publisher byline is verified as Sevda Ozturk and Dilber Cetintas. Full text and exact comparison details remain open. |
| College progress report, template pp. 1–4 and formatting guidelines items 1–7 | The distributed draft includes the original template emblem, verified team details, signature lines, table of contents, seven chapters, abstract and sequential references. The current December 2026 proof has 18 A4 pages. Section 3.4 maps the expected outcomes, Chapter 5 presents the pilot, matched comparison, paired errors and two-seed follow-up. Chapter 6 adds a [secondary 1D ResNet and optional local viewer](phase1-plan.md#phase-2-comparisons-and-optional-viewer) to the Phase 2 plan. Chapter 7 discusses the limits of the comparison. |
| Research paper Parts 1 and 2 | [Part 1](paper-part-1.md) Introduction and Literature Survey were retained. [Part 2](paper-part-2.md) adds Methodology in the supplied A4 template. The Part 1 and Part 2 proofs have two and three pages respectively. |
| College presentation and viva | The review copies include a 14-slide deck, speaker notes and a PDF backup. The timed team run remains pending. The current [worked lesson](day5-validation-errors.md) supports the reference-beat demonstration and the minority-class discussion. |

## What the numbers support

The compact CNN achieved 0.3322 validation macro-F1 versus 0.1905 for the always-N reference on the same 14,449 beats from six patients. Accuracy moved from 90.92% to 90.72%. The primary metric improved mainly through 769 correct V predictions out of 989. The CNN recovered four S beats, zero F beats and zero Q beats. Those results identify where the pipeline needs comparison and error analysis. The reported numbers measure two predictors on one development split.

The closest paper's abstract reports CNN+BiLSTM macro-F1 of 0.4320 and CNN+Mamba macro-F1 of 0.3718. The abstract reports a latency advantage for its hybrid over its CNN. This directly motivates treating quality and speed as different outcomes. The exact lead pair, partition membership, label support and device are required before making a numerical comparison with this project.

## Freeze decisions before final testing

Resolve whether the paced cohort is the primary target, finalize the architecture and matched compute budgets, and define what magnitude of gain is sufficient for the extra cost. Preserve the existing split for the reported development runs. Use the same class-support convention and disclose supporting patients and source symbols in the final evaluation.

## Expected outcomes in synopsis §6

| Outcome | Status at the development checkpoint |
|---|---|
| Reproducible ECG dataset pipeline | Complete for the fixed cohort. The split manifest and annotation audit are versioned. |
| Compact hybrid and standardized model baselines | Demonstrated with four architectures under one three-epoch development protocol. |
| Class-wise evaluation and robustness | Clean per-class metrics and paired synthetic-noise sensitivity are measured on validation. Recorded-noise and held-out robustness remain to be evaluated. |
| Efficiency and external generalization | Parameters, checkpoint size and model-only CPU timing are measured. INCART depends on lead and label compatibility. |
| Comparative conclusion | Open pending the locked held-out evaluation and practical cost criteria. |
