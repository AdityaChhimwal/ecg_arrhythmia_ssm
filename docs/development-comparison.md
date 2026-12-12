# Four-model development comparison

The four lightweight models use the same frozen MIT-BIH patient groups and the same 63,573 training and 14,449 validation beats. All receive the same preprocessed two-lead 216-sample inputs. Runs use the same three-epoch budget, order of minibatches, training-class weights, optimizer and selection score. Each checkpoint is selected at the earliest highest validation macro-F1 and is reloaded to verify its confusion matrix.

| Model | Accuracy | Balanced accuracy | Macro-F1 | Parameters | Weight bytes | Median ms | P95 ms | Best epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN | 89.18% | 34.56% | 0.3197 | 8933 | 38677 | 0.422 | 0.601 | 1 |
| Mamba-style SSM | 85.98% | 32.25% | 0.3077 | 2597 | 14732 | 1.834 | 3.128 | 2 |
| Transformer | 81.76% | 32.30% | 0.3061 | 3013 | 17996 | 1.628 | 9.208 | 1 |
| CNN–Mamba-style SSM | 89.31% | 30.30% | 0.3061 | 10597 | 49306 | 2.191 | 3.278 | 2 |

The PyTorch selective state block uses input-dependent step sizes, drive and readout, a causal depthwise local convolution, and a gating path, following the Mamba-1 recurrence. It is a compact, unfused CPU reference. Standalone Mamba and the Transformer take 27 eight-sample tokens. The hybrid keeps the CNN front end and passes 27 feature tokens to the selective state block. The scan test checks outputs and gradients against a sequential recurrence. For the Transformer, learned token positions preserve order. Compare the raw model capacities alongside accuracy and runtime.

The full confusion matrices, per-class precision, recall and F1, and run configuration are saved in the [validation evidence](../evidence/model-comparison/validation.json). Timing uses one FP32 beat at a time, 50 warmups and 500 model-only CPU calls. It measures this reference backend. The older five-epoch CNN entry in the progress report is a separate pilot with a different batch schedule. This run uses one seed and validation-based selection. Fused-backend timing, independent held-out evaluation, ablations and recorded-artifact testing remain open.

Run the development comparison from the repository root after preparing the cache and installing the CNN requirements.

```powershell
python compare_models.py
```

## Paired synthetic-noise sensitivity

The original paired-noise files from the unpublished two-epoch branch could not be recovered. The results below are a new measurement on the published three-epoch benchmark. Four deterministically regenerated checkpoints reproduced every cell of the previously published clean confusion matrices before perturbation.

The sweep uses the same 14,449 beats from six validation patients. It adds synthetic 0.5–40 Hz Gaussian noise after per-beat standardization. RMS is measured per beat and lead. The same draws are assigned to all models at each of five levels (+24, +12, +6, 0 and −6 dB) and three seeds (20261201–20261203). One draw is reused across SNR levels to isolate the effect of scaling. The 60 results contain confusion matrices and reference checkpoint checksums.

| Architecture | Clean macro-F1 | Mean at 0 dB | Change |
|---|---:|---:|---:|
| CNN | 0.3197 | 0.2667 | -0.0530 |
| Mamba-style SSM | 0.3077 | 0.1605 | -0.1472 |
| Transformer | 0.3061 | 0.2287 | -0.0774 |
| CNN–Mamba-style SSM | 0.3061 | 0.0308 | -0.2754 |

The CNN had the highest macro-F1 in each of the 15 level-and-seed pairs. The same runner-up appeared in all three draws at each level. The margins below subtract the runner-up's score from the CNN's score on the identical draw.

| SNR | Runner-up | CNN margin across three draws |
|---|---|---:|
| +24 dB | CNN–Mamba-style SSM | 0.0093–0.0106 |
| +12 dB | CNN–Mamba-style SSM | 0.0045–0.0077 |
| +6 dB | Transformer | 0.0340–0.0374 |
| 0 dB | Transformer | 0.0366–0.0390 |
| −6 dB | Transformer | 0.0157–0.0211 |

The ranges describe the observed noise draws on the same validation patients and trained checkpoints.

At 0 dB, the confusion matrices show where the architectures diverge. Each row averages the same three noise draws. Validation supports for N, S, V, F and Q are 13,137, 291, 989, 26 and 6 beats, respectively.

| Architecture | N recall | S recall | V recall | F recall | Q recall | Beats predicted as S |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 82.61% | 1.72% | 85.78% | 0.00% | 0.00% | 0.79% |
| Mamba-style SSM | 41.85% | 51.32% | 10.85% | 6.41% | 0.00% | 49.30% |
| Transformer | 82.85% | 7.56% | 19.55% | 5.13% | 5.56% | 6.55% |
| CNN–Mamba-style SSM | 4.01% | 97.02% | 1.92% | 0.00% | 0.00% | 94.96% |

At 0 dB, the hybrid predicts S for 94.96% of beats and recovers 97.02% of the true S beats. Mean S precision is 2.06%. At −6 dB it predicts S for all 14,449 beats in each draw. The CNN retains 85.78% V recall at 0 dB, above its clean V recall of 78.26%, while its macro-F1 falls from 0.3197 to 0.2667. These are descriptive results from one training seed and six validation patients. The F and Q recalls have especially small denominators. Recorded artifacts, training augmentation, capacity controls and held-out scoring remain Phase 2 experiments. [Trial confusion matrices](../evidence/model-comparison/noise_validation.json) · [Clean confusion matrices](../evidence/model-comparison/validation.json)

```powershell
python compare_models.py
python evaluate_noise.py
python verify_phase1_evidence.py --compare-run outputs/model-comparison
```

The first command writes the four checked weights under `outputs/model-comparison/`. The second command checks their clean confusion matrices against the versioned reference before generating noise evidence. The last command audits the published results and compares the rerun's selected epochs, four clean matrices and 60 noise matrices under the saved protocol. It skips machine timing and serialized checkpoint hashes in the comparison. Omit `--compare-run` to audit just the versioned evidence from a fresh clone.

## Linux reproduction check

On 3 December 2026, a rerun on Linux x86-64 with Python 3.12.16, PyTorch 2.9.1 CPU, NumPy 2.5.5, SciPy 1.18.1 and WFDB 4.3.1 verified 144 source files against the MIT-BIH checksums. The audited split regenerated byte for byte. With seed 20261127, four threads and batches of 128, all four models selected the same epochs as the published Windows run. The clean validation matrices differed for three models.

| Architecture | Selected epoch | Published macro-F1 | Linux rerun macro-F1 | Different cells out of 25 |
|---|---:|---:|---:|---:|
| CNN | 1 | 0.3197 | 0.3127 | 11 |
| Mamba-style SSM | 2 | 0.3077 | 0.3077 | 0 |
| Transformer | 1 | 0.3061 | 0.3061 | 3 |
| CNN–Mamba-style SSM | 2 | 0.3061 | 0.3073 | 10 |

The clean-matrix guard stopped that attempt before its first noise trial. The cause of the matrix differences remains open. The Windows paired results above remain tied to the original clean reference.

### Linux paired-noise follow-up

On 4 December 2026, a fresh Linux CPU run reproduced the clean scores in the table above. It used the same software versions, seed, batch size and thread count, with all 99 source files for the 33 development recordings verified against the MIT-BIH checksums. The noise sweep checked all four checkpoints against the new Linux clean matrices before evaluating the same five SNR levels and three paired seeds on the 14,449 validation beats. [Linux clean results](../evidence/model-comparison/linux-cpu/validation.json) · [Linux noise trials](../evidence/model-comparison/linux-cpu/noise_validation.json)

| Architecture | Clean macro-F1 | +24 dB | +12 dB | +6 dB | 0 dB | −6 dB |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 0.3127 | 0.3133 | 0.3144 | 0.3064 | 0.2671 | 0.1919 |
| Mamba-style SSM | 0.3077 | 0.3085 | 0.2985 | 0.2376 | 0.1605 | 0.1115 |
| Transformer | 0.3061 | 0.3049 | 0.2942 | 0.2726 | 0.2288 | 0.1727 |
| CNN–Mamba-style SSM | 0.3073 | 0.3099 | 0.3073 | 0.2488 | 0.0287 | 0.0079 |

The CNN led in all 15 paired conditions in both runs. The hybrid predicted S for all 14,449 beats in each −6 dB draw in both runs. Runner-up ordering differed in one +24 dB draw, where Linux ranked the standalone SSM second and Windows ranked the hybrid second. These are two environments using one training seed and the same six validation patients.

With the development cache prepared, repeat the follow-up under a distinct output directory and audit it against its own clean reference.

```sh
python compare_models.py --output outputs/linux-cpu/validation.json
python evaluate_noise.py --reference outputs/linux-cpu/validation.json --checkpoints outputs/linux-cpu --output outputs/linux-cpu/noise_validation.json
python verify_phase1_evidence.py --audit-run outputs/linux-cpu
python verify_phase1_evidence.py --audit-run evidence/model-comparison/linux-cpu --compare-run outputs/linux-cpu
```

From a fresh clone, `python verify_phase1_evidence.py --audit-run evidence/model-comparison/linux-cpu` checks the saved follow-up without downloads or model inference.

### Training-seed sensitivity on Linux

On 5 December 2026, a second Linux CPU run used training seed `20261128` for model initialization and minibatch order. The comparison kept the frozen development split, software versions, optimizer, class weights, three-epoch budget, checkpoint selection rule and all 15 paired noise conditions from the Linux run with seed `20261127`. Source checksums matched for all 99 files from the 33 development recordings. The stored clean and noise results identify the same four checkpoint hashes. [Second-seed clean results](../evidence/model-comparison/linux-cpu-seed-20261128/validation.json) · [Second-seed noise trials](../evidence/model-comparison/linux-cpu-seed-20261128/noise_validation.json)

| Architecture | Clean macro-F1 | +24 dB | +12 dB | +6 dB | 0 dB | −6 dB |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 0.2861 | 0.2851 | 0.2833 | 0.2772 | 0.2562 | 0.2065 |
| Mamba-style SSM | 0.3076 | 0.3075 | 0.2899 | 0.2448 | 0.2010 | 0.1924 |
| Transformer | 0.3224 | 0.3201 | 0.3097 | 0.2933 | 0.2342 | 0.2075 |
| CNN–Mamba-style SSM | 0.2776 | 0.2842 | 0.2845 | 0.1912 | 0.1904 | 0.1905 |

With the second seed, the Transformer led on clean validation and in 11 of 15 noise trials. The CNN led the three 0 dB draws and one −6 dB draw. At −6 dB, the hybrid collapsed to a single class in every draw under both seeds. It predicted S for all 14,449 beats with seed `20261127` and N for all 14,449 beats with seed `20261128`, which matched the always-N baseline. These observations cover two seeds on the same six validation patients.

At 0 dB, the CNN led all three draws under each seed. Its recall changed for both S and V. The table averages class recall across the same three draws for each seed, using 291 true S beats and 989 true V beats per draw.

| Architecture | S recall, seed `20261127` | S recall, seed `20261128` | V recall, seed `20261127` | V recall, seed `20261128` |
|---|---:|---:|---:|---:|
| CNN | 1.37% | 8.48% | 84.33% | 62.96% |
| Mamba-style SSM | 51.32% | 2.52% | 10.85% | 5.80% |
| Transformer | 7.67% | 0.92% | 19.51% | 15.74% |
| CNN–Mamba-style SSM | 97.37% | 0.00% | 2.06% | 0.00% |

At the same noise level, the hybrid assigned an average of 95.73% of beats to S with the first seed. With the second seed, it assigned an average of 99.87% to N. The prediction mix explains why its S recall changed so sharply.

Run the second seed with a prepared development cache, keeping its reference and checkpoint files together.

```sh
python compare_models.py --seed 20261128 --output outputs/seed-20261128/validation.json
python evaluate_noise.py --reference outputs/seed-20261128/validation.json --checkpoints outputs/seed-20261128 --output outputs/seed-20261128/noise_validation.json
python verify_phase1_evidence.py --audit-run outputs/seed-20261128
python verify_phase1_evidence.py --audit-run evidence/model-comparison/linux-cpu-seed-20261128 --compare-run outputs/seed-20261128
```

The committed results can be checked offline with `python verify_phase1_evidence.py --audit-run evidence/model-comparison/linux-cpu-seed-20261128`. Combining `--audit-run` with `--compare-run` checks the selected epochs and all clean and noise matrices against that archived run. A regenerated clean file can carry new timings and checkpoint digests. The noise output must identify the clean file it used and agree with the recorded checkpoint digests when available.

On 6 December 2026, a fresh Linux CPU replay of seed `20261128` matched all four selected clean matrices and all 60 noise matrices in the archived run.

The machine-checkable [training-seed summary](../evidence/model-comparison/training-seed-summary.json) links these two runs by file hash. Across 30 paired noise trials, the CNN led 19 and the Transformer led 11. Each won clean validation under one training seed. The summary also records macro-F1 ranges at every SNR and all six single-class hybrid outcomes at −6 dB. Regenerate it with standard Python only.

```sh
python summarize_seed_robustness.py evidence/model-comparison/linux-cpu evidence/model-comparison/linux-cpu-seed-20261128 --output outputs/training-seed-summary.json
```

## Supervisor error and confidence questions

This focused audit replays the original Windows matched checkpoints at training seed `20261127`. It changes no model, training, preprocessing, split or reference result. The four clean matrices and all twelve 0 dB matrices must match the archived evidence before the audit is accepted. The six held-out patients remain unscored.

| Model | Clean errors | Mean 0 dB errors | Mean correct-to-wrong beats | New errors with score rise | Mean paired score change (pp) |
|---|---:|---:|---:|---:|---:|
| CNN | 1,563 | 2,743.3 | 1,655.7 | 39.35% | -5.90 |
| Mamba-style SSM | 2,026 | 8,692.3 | 7,429.0 | 2.36% | -39.17 |
| Transformer | 2,636 | 3,347.7 | 2,127.3 | 14.11% | -28.02 |
| CNN-SSM hybrid | 1,545 | 13,621.3 | 12,424.7 | 30.15% | -6.97 |

The Transformer makes the most clean errors; the hybrid makes the most at 0 dB. N contributes the most clean errors in absolute counts because it dominates support. By missed fraction, Q is missed entirely by all four models. F is missed entirely except for two Transformer detections; S recall is only 0.34–2.41%. Read precision, recall and F1 together. The [audit JSON](../evidence/error-audit/noise_errors.json) contains per-class metrics and confusion matrices for every model and draw. The 18-page report gives the pilot confusion matrix in Table 5.2, clean misses in Table 5.6 and the paired comparison in Table 5.7. [Tables 5.8 and 5.9](noise-training-followup.md#equal-budget-comparison) cover the separate eight-epoch follow-up. Validation Q contains just six unclassifiable beats from two patients, unlike the mostly paced training Q group.

The [compressed beat-level CSV](../evidence/error-audit/zero_db_new_errors.csv.gz) identifies every correct-clean/wrong-0 dB heartbeat by model, noise seed, record, patient, annotation sample and symbol. It also saves the clean and noisy maximum softmax scores. Each noisy column is the arithmetic mean of three draw-level values, including the percentage with a score increase. The file contains 70,910 model–draw–beat observations. A single heartbeat can occur under multiple draws and models.

Mean scores among wrong predictions change from 73.34% to 82.85% for CNN, 71.12% to 49.06% for SSM, 56.64% to 51.80% for Transformer, and 73.72% to 85.45% for the hybrid. These are different error populations. The paired columns above answer whether the *same* formerly correct beat receives a higher score when it becomes wrong. Some do, while all four average paired changes are negative. Raw softmax scores are uncalibrated. The shipped five-epoch pilot replays the supervisor's S-to-N example at 97.53%, compared with the earlier quoted 97.59%; use the replayed value for this checkpoint.

At 0 dB the hybrid predicts S for 94.96% of inputs, with 97.02% S recall but only 2.06% precision. This false-alarm collapse explains its 0.3061 to 0.0308 macro-F1 decrease. Confusion matrices establish the observed failure, not a unique causal defect. Class imbalance, scarce minority-patient examples, similar morphology, short beat context and the three-epoch budget remain candidate contributors. Class weights and patient-wise splitting are already implemented. The original Phase 2 component/capacity/training and noise-augmentation controls should test improvements without selecting settings to force a hybrid win. The two Linux seeds above already show that rankings depend on training seed.

The publisher abstract for Ozturk and Cetintas (C01) already studies the patient-wise CNN–Mamba quality/cost trade-off. Its reported 85.91% accuracy and 0.3718 macro-F1 concern four classes and 101,315 beats. Its approximately 44% parameter reduction and nearly fivefold inference advantage belong to its own comparisons. Our five-class, two-lead unfused CPU hybrid has 10,597 parameters and 2.191 ms median inference versus CNN's 8,933 and 0.422 ms. An efficiency advantage is therefore not established here. The original fixed-protocol comparison remains a valid investigation; a claim that patient-wise CNN–Mamba itself is a new research gap would be unsupported.

After generating the matched checkpoints with `python compare_models.py`, run:

```powershell
python audit_errors.py
```

This optional command writes `outputs/error-audit/noise_errors.json` and `zero_db_new_errors.csv.gz`. It audits clean and 0 dB only; the original noise sweep retains all five SNR levels. No retraining or held-out scoring occurs in the audit.
