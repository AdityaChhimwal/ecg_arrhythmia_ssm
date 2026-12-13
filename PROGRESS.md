# Project checkpoint

## Phase 1 review, 13 December 2026

The [objective map](docs/phase1-alignment-review.md) records the patient split, assumptions and remaining work. The 18-page progress report, [paper Part 1](docs/paper-part-1.md), [paper Part 2](docs/paper-part-2.md) and [reference workbook](docs/ECG_Reference_Guide.xlsx) share 18 numbered sources. The [source notes](docs/phase1-document-verification.md#reference-checks) identify abstract-only checks.

| Experiment | Evidence and interpretation |
|---|---|
| Pilot, five epochs | The [pilot](evidence/cnn/validation.json) scored 0.3322 macro-F1. It detected 4 of 291 S beats. The [demonstration](docs/phase1-panel-rehearsal.md#offline-demonstration) reproduces one of 286 S-to-N errors. |
| Four models, three epochs | The [matched comparison](docs/development-comparison.md) gave the CNN the highest clean macro-F1 (0.3197) and lowest median prediction time (0.422 ms). At 0 dB the hybrid assigned 94.96% of beats to S and its mean macro-F1 fell to 0.0308. |
| Eight epochs, two seeds | In the [equal-budget comparison](docs/noise-training-followup.md#equal-budget-comparison) the hybrid averaged 0.1280 at 0 dB after clean training and 0.2874 after training with synthetic noise. The same six validation patients were used for model selection and reporting. |

## Reproduce the checks

From the [project root](README.md), run the asset verifier, evidence verifier, pilot replay and tests with the prepared environment. The Windows review checked 185 assets and 54 tests. All 33 development records matched their cached arrays and the pilot reproduced the saved validation matrix. The full comparison evidence covers 20 clean and 300 noisy validation matrices.

The [study protocol](evidence/model-comparison/noise-training/protocol.json) separates training seeds from noise draws. Report Table 5.4 gives means and sample standard deviations across two seeds. Timing is specific to the recorded CPU implementation and excludes input preparation.

## Next decisions

Fix the model selection rules, cost criteria and noise protocol before scoring the six reserved patients. Recorded-noise evaluation, a secondary ResNet comparison and conditional INCART evaluation remain [Phase 2 work](docs/phase1-alignment-review.md#phase-2). The optional viewer has no Phase 1 results.

The earlier day-by-day records and supporting reading lists remain available in [project history](https://github.com/AdityaChhimwal/ecg_arrhythmia_ssm/tree/3fb6c265783e3dba2faaaa818da819865699666c).
