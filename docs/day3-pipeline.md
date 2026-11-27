# Day 3 patient split, preprocessing and majority baseline

The versioned [split manifest](../evidence/split/mitbih_v1.csv) freezes the strict MLII/V1 cohort of 40 records and 39 people. This is the development protocol pending supervisor review. The [split configuration](../evidence/split/protocol.json) records the seed, audit hashes, constraints and manifest hash. Its assignment regenerates byte for byte. Records 201 and 202 belong to patient group 201 and both are in the test partition. Split selection used annotation counts and patient groups before any model training.

| Split | Patients | Beats | N | S | V | F | Q |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training | 27 | 63,573 | 54,421 | 2,130 | 4,823 | 390 | 1,809 |
| Validation | 6 | 14,449 | 13,137 | 291 | 989 | 26 | 6 |
| Held-out test | 6 | 16,120 | 12,059 | 281 | 1,323 | 377 | 2,080 |

Group Q includes three source symbols. Record 217 goes into training because it supplies the only 260 paced-fusion `f` examples. Record 107 goes into held-out testing as the second paced patient. Validation Q support consists of six unclassifiable beats from two people. The test Q support comprises 2,078 paced beats and two unclassifiable beats. Class F is also concentrated. The split places the two largest F contributors, records 208 and 213, in different partitions while retaining at least three F patients in each partition. These limitations matter when interpreting minority scores. [Per-class and source-symbol support](../evidence/split/support.csv).

### From an annotated recording to a training tensor

Read physical units and reorder channels by name as MLII and V1. Apply a forward/backward Butterworth bandpass to the continuous recording, then crop samples `[s-72, s+144)` around each reference annotation. The SciPy design uses order argument 4 and critical frequencies of 0.5 and 40 Hz at 360 Hz sampling. The one-way bandpass transfer function has order 8 following the bandpass transformation, and the forward/backward pass squares its magnitude response with zero phase. This is an offline protocol. Standardize each cropped lead by subtracting its mean and dividing by its standard deviation, floored at `1e-8`. A constant channel yields zero. [SciPy filter design](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html), [forward/backward filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html).

In record 101, the atrial premature beat at sample 135299 has input shape `(2,216)`, reference symbol `A` and target `S`. Its two standardized channels have means within `1e-8` of zero and standard deviations of 1. The saved arrays keep reference sample and symbol alongside each target. All training and validation arrays matched audited counts and passed finite-value and shape checks. The preprocessing and scoring runs consumed train and validation records only.

### Measured reference on validation

| Predictor | Accuracy | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|
| Pick the most frequent training class, N, for every beat | 90.92% | 0.1905 | 20.00% |

13,137 of 14,449 validation beats are N. The baseline gets those right and misses all 1,312 other beats. Macro-F1 averages each class with equal weight. No neural model was fitted. [Confusion matrix](../evidence/majority/confusion.csv), [metrics and class-wise scores](../evidence/majority/metrics.json), [preprocessing parameters](../evidence/majority/preprocessing.json).
