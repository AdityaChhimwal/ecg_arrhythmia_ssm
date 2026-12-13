# Phase 1 progress against the proposal

The study asks whether a convolutional front end followed by a Mamba-style state space block improves five-group heartbeat classification enough to justify its CPU cost. The source of each result is a saved development run. The six reserved patients have no performance scores.

## Objectives

| Proposal objective | Status | Evidence |
|---|---|---|
| 1. Build a reproducible two-lead pipeline with separate patients | Complete for the selected cohort | [Recording audit](../evidence/audit/records.csv), [patient split](../evidence/split/mitbih_v1.csv) and [preprocessing](../preprocess_mitbih.py) |
| 2. Compare four lightweight models on the same inputs | Implemented and compared on validation | [Model definitions](../beat_models.py), [four-model comparison](development-comparison.md) and [class results](development-comparison.md#class-metrics-and-confusion-matrices) |
| 3. Assess robustness, efficiency and transfer | Partial | [Synthetic noise](../evidence/model-comparison/noise_validation.json), [second experiment](noise-training-followup.md) and [model size and CPU time](../evidence/model-comparison/validation.json). Recorded artefacts and external evaluation remain open. |

## Five proposed outcomes

| Outcome | Phase 1 evidence | Status |
|---|---|---|
| 1. Repeatable data preparation | Checksums, exclusions, signal processing and patient assignments are recorded. | Complete for this cohort |
| 2. Hybrid and three baselines | CNN, selective SSM, Transformer and CNN–SSM share the same input shape, weights for the loss and selection rule. | Complete for development |
| 3. Class and noise analysis | Class scores, error counts and five synthetic noise levels are available. Recorded noise and independent scoring remain. | Partial |
| 4. Efficiency and transfer | Trainable parameters, saved weight size and CPU time are measured. INCART depends on compatible leads, labels and patient support. | Partial |
| 5. Final model comparison | Validation favoured the CNN in the initial run. Model choices and comparison criteria need to be fixed before testing. | Pending |

## Data and assumptions

- We checked [48 recordings](../evidence/audit/records.csv) and retained 40 with MLII and V1 from 39 patients. We use lead names to order the channels. The teaching excerpt with V5 in record 100 is outside this comparison.
- The source annotation gives the beat location. Only waveform samples enter the classifier. The study does not test automatic beat detection.
- [Symbol mapping](../audit_mitbih.py) includes the paced symbol `/` alongside `f` and `Q` in group Q. This makes the paced category in the synopsis explicit. Nonbeat events and incomplete windows are excluded. [Symbol counts](../evidence/audit/symbols.csv)
- The split used label counts and [prespecified constraints](../evidence/split/protocol.json). Records 201 and 202 belong to one person. Both are reserved. Record 217 supplies the paced-fusion examples and is in training. Validation Q contains six unclassifiable beats from two people. Performance on paced beats cannot be estimated from these six examples. [Support](../evidence/split/support.csv)
- Training, validation and test contain 63,573, 14,449 and 16,120 eligible beats from 27, six and six patients. Test labels serve only to document the split. The released development arrays contain training and validation inputs.
- The offline Butterworth filter runs forward and backward at 0.5–40 Hz. For a mark at sample s, the crop starts at s − 72 and ends at s + 143. Each lead is centred and scaled within its own 216-sample window. This is 0.60 seconds at 360 Hz. [Processing settings](../outputs/beats/protocol.json)

## How to read the results

| Question | Relevant comparison | Report |
|---|---|---|
| Can high accuracy hide missed beats? | The five-epoch pilot CNN against always predicting N. The pilot checkpoint was selected at epoch 1. | Tables 5.1–5.2 and Fig. 5.1 |
| Did the hybrid outperform the CNN? | Four models trained for three epochs, with the same validation patients and matched noise draws. | Table 5.3 |
| Did noise training help the hybrid? | Clean training versus training with noise, with an eight-epoch budget in both conditions and two training seeds. | Table 5.4 |

The three-epoch comparison gave the CNN the highest clean macro-F1 and shortest median prediction time. The hybrid made fewer total clean errors but missed 290 of 291 S beats. A change in the pooling and prediction head accompanies the state space block. These timings describe the complete implementations.

The experiments used AdamW and class-weighted cross-entropy. Weights were proportional to the inverse square root of training counts. Phase 1 used fixed epoch budgets and selected the earliest highest validation macro-F1. The early stopping rule proposed for final tuning was not used. Reusing validation for selection and comparison makes these results exploratory.

## Phase 2

- Compare a compact one-dimensional ResNet as a secondary baseline. Keep inputs, training budget, seed schedule and model selection consistent. Compare a similar-size plain CNN and remove one hybrid component at a time. Test the preceding beat interval as a separate input change.
- Test recorded baseline wander, muscle artefact and electrode movement on matched beats. Keep training and evaluation noise segments separate. Document the noise level and report both per-class and patient-level variation.
- Confirm the paced cohort, cost criteria, selection rule and any stopping rule before the independent comparison. Record model bytes, parameter counts and CPU timings under the same measurement settings. Check the effect of an optimised state space implementation.
- Assess INCART only if lead, sampling and annotation alignment preserves the question. A local viewer for paired validation examples is optional. All displayed labels and scores should match saved results.

See the [source and report checks](phase1-document-verification.md), [linked reference guide](ECG_Reference_Guide.xlsx) and [live demonstration](phase1-panel-rehearsal.md#offline-demonstration).
