# Four-model development comparison

The four lightweight models use the same frozen MIT-BIH patient groups and the same 63,573 training and 14,449 validation beats. All receive the same preprocessed two-lead 216-sample inputs. Runs use the same three-epoch budget, order of minibatches, training-class weights, optimizer and selection score. Each checkpoint is selected at the earliest highest validation macro-F1 and is reloaded to verify its confusion matrix.

| Model | Accuracy | Balanced accuracy | Macro-F1 | Parameters | Weight bytes | Median ms | P95 ms | Best epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN | 89.18% | 34.56% | 0.3197 | 8933 | 38677 | 0.422 | 0.601 | 1 |
| Mamba-style SSM | 85.98% | 32.25% | 0.3077 | 2597 | 14732 | 1.834 | 3.128 | 2 |
| Transformer | 81.76% | 32.30% | 0.3061 | 3013 | 17996 | 1.628 | 9.208 | 1 |
| CNN–Mamba-style SSM | 89.31% | 30.30% | 0.3061 | 10597 | 49306 | 2.191 | 3.278 | 2 |

The PyTorch selective state block uses input-dependent step sizes, drive and readout, a causal depthwise local convolution, and a gating path, following the Mamba-1 recurrence. It is a compact, unfused CPU reference. Standalone Mamba and the Transformer take 27 eight-sample tokens. The hybrid keeps the CNN front end and passes 27 feature tokens to the selective state block. The scan test checks outputs and gradients against a sequential recurrence. For the Transformer, learned token positions preserve order. Compare the raw model capacities alongside accuracy and runtime.

The full confusion matrices, per-class precision, recall and F1, and run configuration are saved in the [validation evidence](../evidence/model-comparison/validation.json). Timing uses one FP32 beat at a time, 50 warmups and 500 model-only CPU calls. It measures this reference backend. The five-epoch CNN entry in the progress report is a separate pilot with a different batch schedule. This run uses one seed and validation-based selection. Fused-backend timing, independent held-out evaluation, ablations and recorded-artifact testing remain open.

Use the [offline evidence check](../README.md#run-the-phase-1-demonstration) for the saved results. A fresh training run is optional. The [reproduction commands](../README.md#reproduce-the-development-pipeline) use a separate directory and the new run's own checkpoints.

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

At 0 dB, the hybrid predicts S for 94.96% of beats and recovers 97.02% of the true S beats. Mean S precision is 2.06%. At −6 dB it predicts S for all 14,449 beats in each draw. The CNN retains 85.78% V recall at 0 dB, above its clean V recall of 78.26%, while its macro-F1 falls from 0.3197 to 0.2667. These are descriptive results from one training seed and six validation patients. The F and Q recalls have especially small denominators. The [eight-epoch experiment](noise-training-followup.md#equal-budget-comparison) subsequently tested training with synthetic noise. Recorded artefacts, capacity controls and independent testing remain open. [Trial confusion matrices](../evidence/model-comparison/noise_validation.json) and [clean confusion matrices](../evidence/model-comparison/validation.json)

After completing the reproduction commands, run the following checks from the repository root in the same PowerShell session. The first checks the new run internally. The second compares its selected epochs and 64 confusion matrices with the original Windows results. It excludes machine timing and serialised checkpoint hashes. A difference between environments can cause the second check to fail.

```powershell
& $python verify_phase1_evidence.py --audit-run $models
& $python verify_phase1_evidence.py --compare-run $models
```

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

The Transformer makes the most clean errors. The hybrid makes the most at 0 dB. N contributes the most clean errors in absolute counts because it dominates support. By missed fraction, Q is missed entirely by all four models. F is missed entirely except for two Transformer detections. S recall is only 0.34–2.41%. See the [class metrics and confusion matrices](#class-metrics-and-confusion-matrices) for all four models. The [audit JSON](../evidence/error-audit/noise_errors.json) contains per-class metrics and confusion matrices for every model and draw. The revised progress report gives the pilot confusion matrix in Table 5.1, class metrics in Table 5.2 and the three-epoch comparison in Table 5.3. Sections 5.3 and 5.4 discuss errors and score changes under noise. [Table 5.4](noise-training-followup.md#equal-budget-comparison) covers the separate eight-epoch follow-up. Validation Q contains just six unclassifiable beats from two patients, unlike the mostly paced training Q group.

The [compressed beat-level CSV](../evidence/error-audit/zero_db_new_errors.csv.gz) identifies every correct-clean/wrong-0 dB heartbeat by model, noise seed, record, patient, annotation sample and symbol. It also saves the clean and noisy maximum softmax scores. The summary table above averages each noisy measure across the three draws, including the percentage with a score increase. Each CSV row describes one transition for one model and one draw. The file contains 70,910 model–draw–beat observations. A single heartbeat can occur under multiple draws and models.

Mean scores among wrong predictions change from 73.34% to 82.85% for CNN, 71.12% to 49.06% for SSM, 56.64% to 51.80% for Transformer, and 73.72% to 85.45% for the hybrid. These are different error populations. The paired columns above answer whether the *same* formerly correct beat receives a higher score when it becomes wrong. Some do, while all four average paired changes are negative. Raw softmax scores are uncalibrated. The shipped five-epoch pilot replays the supervisor's S-to-N example at 97.53%, compared with the earlier quoted 97.59%; use the replayed value for this checkpoint.

At 0 dB the hybrid predicts S for 94.96% of inputs, with 97.02% S recall but only 2.06% precision. This false-alarm collapse explains its 0.3061 to 0.0308 macro-F1 decrease. Confusion matrices establish the observed failure, not a unique causal defect. Class imbalance, scarce minority-patient examples, similar morphology, short beat context and the three-epoch budget remain candidate contributors. Class weights and patient-wise splitting are already implemented. The [follow-up](noise-training-followup.md) tested synthetic noise during training. Phase 2 will test the contribution of each component and compare models of similar size. The two Linux seeds above show that rankings depend on the training seed.

[Ozturk and Cetintas](https://ieeexplore.ieee.org/document/11727958) [15] studied patient-wise CNN–Mamba classification. Their abstract reports 85.91% accuracy and 0.3718 macro-F1 for four classes and 101,315 beats. Our five-group comparison uses two leads and an unfused CPU implementation. The hybrid uses 10,597 parameters and takes 2.191 ms per beat at the median. The CNN uses 8,933 parameters and takes 0.422 ms. The hybrid showed no efficiency advantage here. The project adds a matched comparison of class errors and changes in the same beats under noise. See [source notes](phase1-document-verification.md#reference-checks) for limits on comparing the studies.

The last command in the [reproduction instructions](../README.md#reproduce-the-development-pipeline) writes the new run's clean and 0 dB results to `outputs/reproduction/error-audit/` by default. The noise sweep covers all five SNR levels. The audit reads validation data only.

## Class metrics and confusion matrices

These tables cover the three-epoch Windows comparison summarised in report Table 5.3. Each model uses the same 14,449 validation beats. Expand a model to see its clean predictions and each of the three 0 dB draws. The draw labels are noise seeds.

Each row gives the reference group. The five count columns are predicted groups. For example, the clean hybrid has 1 correct S prediction in 291 reference S beats. Recall divides the diagonal count by the row total. Precision divides it by the prediction column total within that condition. F1 is their harmonic mean. The [scoring convention](../evidence/error-audit/noise_errors.json) assigns zero when a denominator is zero. Scores are fractions rounded to four decimals.

<details>
<summary>CNN</summary>

| Input | Actual | N | S | V | F | Q | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | N | 12,105 | 172 | 701 | 133 | 26 | 0.9645 | 0.9214 | 0.9425 |
| Clean | S | 283 | 7 | 0 | 0 | 1 | 0.0368 | 0.0241 | 0.0291 |
| Clean | V | 137 | 11 | 774 | 0 | 67 | 0.5226 | 0.7826 | 0.6267 |
| Clean | F | 21 | 0 | 4 | 0 | 1 | 0.0000 | 0.0000 | 0.0000 |
| Clean | Q | 4 | 0 | 2 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261201 | N | 10,837 | 103 | 2,176 | 1 | 20 | 0.9648 | 0.8249 | 0.8894 |
| 20261201 | S | 251 | 6 | 34 | 0 | 0 | 0.0508 | 0.0206 | 0.0293 |
| 20261201 | V | 123 | 9 | 846 | 0 | 11 | 0.2758 | 0.8554 | 0.4172 |
| 20261201 | F | 18 | 0 | 8 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261201 | Q | 3 | 0 | 3 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261202 | N | 10,849 | 100 | 2,180 | 2 | 6 | 0.9651 | 0.8258 | 0.8901 |
| 20261202 | S | 256 | 4 | 31 | 0 | 0 | 0.0364 | 0.0137 | 0.0200 |
| 20261202 | V | 121 | 6 | 855 | 0 | 7 | 0.2773 | 0.8645 | 0.4199 |
| 20261202 | F | 14 | 0 | 12 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261202 | Q | 1 | 0 | 5 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261203 | N | 10,871 | 105 | 2,148 | 0 | 13 | 0.9645 | 0.8275 | 0.8908 |
| 20261203 | S | 248 | 5 | 38 | 0 | 0 | 0.0435 | 0.0172 | 0.0246 |
| 20261203 | V | 133 | 5 | 844 | 0 | 7 | 0.2774 | 0.8534 | 0.4187 |
| 20261203 | F | 17 | 0 | 9 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261203 | Q | 2 | 0 | 4 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |

</details>

<details>
<summary>Selective SSM</summary>

| Input | Actual | N | S | V | F | Q | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | N | 11,723 | 154 | 646 | 294 | 320 | 0.9576 | 0.8924 | 0.9238 |
| Clean | S | 262 | 5 | 2 | 0 | 22 | 0.0286 | 0.0172 | 0.0215 |
| Clean | V | 236 | 16 | 695 | 29 | 13 | 0.5133 | 0.7027 | 0.5933 |
| Clean | F | 19 | 0 | 7 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| Clean | Q | 2 | 0 | 4 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261201 | N | 5,513 | 6,580 | 56 | 974 | 14 | 0.9137 | 0.4197 | 0.5751 |
| 20261201 | S | 128 | 148 | 1 | 14 | 0 | 0.0207 | 0.5086 | 0.0399 |
| 20261201 | V | 373 | 399 | 105 | 97 | 15 | 0.6402 | 0.1062 | 0.1821 |
| 20261201 | F | 14 | 8 | 2 | 2 | 0 | 0.0018 | 0.0769 | 0.0036 |
| 20261201 | Q | 6 | 0 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261202 | N | 5,501 | 6,545 | 58 | 1,029 | 4 | 0.9139 | 0.4187 | 0.5743 |
| 20261202 | S | 129 | 151 | 1 | 10 | 0 | 0.0213 | 0.5189 | 0.0409 |
| 20261202 | V | 376 | 376 | 117 | 99 | 21 | 0.6648 | 0.1183 | 0.2009 |
| 20261202 | F | 9 | 14 | 0 | 3 | 0 | 0.0026 | 0.1154 | 0.0051 |
| 20261202 | Q | 4 | 2 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261203 | N | 5,481 | 6,602 | 60 | 992 | 2 | 0.9108 | 0.4172 | 0.5723 |
| 20261203 | S | 136 | 149 | 1 | 5 | 0 | 0.0208 | 0.5120 | 0.0401 |
| 20261203 | V | 384 | 385 | 100 | 104 | 16 | 0.6098 | 0.1011 | 0.1735 |
| 20261203 | F | 15 | 11 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261203 | Q | 2 | 1 | 3 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |

</details>

<details>
<summary>Transformer</summary>

| Input | Actual | N | S | V | F | Q | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | N | 11,130 | 8 | 490 | 1,167 | 342 | 0.9506 | 0.8472 | 0.8959 |
| Clean | S | 284 | 1 | 4 | 2 | 0 | 0.1111 | 0.0034 | 0.0067 |
| Clean | V | 279 | 0 | 680 | 0 | 30 | 0.5724 | 0.6876 | 0.6247 |
| Clean | F | 16 | 0 | 8 | 2 | 0 | 0.0017 | 0.0769 | 0.0033 |
| Clean | Q | 0 | 0 | 6 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261201 | N | 10,888 | 818 | 514 | 292 | 625 | 0.9255 | 0.8288 | 0.8745 |
| 20261201 | S | 233 | 22 | 9 | 18 | 9 | 0.0237 | 0.0756 | 0.0361 |
| 20261201 | V | 624 | 88 | 204 | 2 | 71 | 0.2768 | 0.2063 | 0.2364 |
| 20261201 | F | 18 | 1 | 6 | 1 | 0 | 0.0032 | 0.0385 | 0.0059 |
| 20261201 | Q | 2 | 0 | 4 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261202 | N | 10,867 | 873 | 505 | 290 | 602 | 0.9212 | 0.8272 | 0.8717 |
| 20261202 | S | 232 | 24 | 5 | 20 | 10 | 0.0246 | 0.0825 | 0.0379 |
| 20261202 | V | 678 | 77 | 186 | 0 | 48 | 0.2650 | 0.1881 | 0.2200 |
| 20261202 | F | 18 | 3 | 3 | 1 | 1 | 0.0032 | 0.0385 | 0.0059 |
| 20261202 | Q | 2 | 0 | 3 | 0 | 1 | 0.0015 | 0.1667 | 0.0030 |
| 20261203 | N | 10,898 | 829 | 536 | 274 | 600 | 0.9225 | 0.8296 | 0.8736 |
| 20261203 | S | 245 | 20 | 6 | 8 | 12 | 0.0214 | 0.0687 | 0.0327 |
| 20261203 | V | 650 | 82 | 190 | 1 | 66 | 0.2578 | 0.1921 | 0.2202 |
| 20261203 | F | 15 | 3 | 4 | 2 | 2 | 0.0070 | 0.0769 | 0.0129 |
| 20261203 | Q | 5 | 0 | 1 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |

</details>

<details>
<summary>CNN–SSM hybrid</summary>

| Input | Actual | N | S | V | F | Q | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | N | 12,337 | 256 | 370 | 174 | 0 | 0.9450 | 0.9391 | 0.9420 |
| Clean | S | 289 | 1 | 1 | 0 | 0 | 0.0039 | 0.0034 | 0.0036 |
| Clean | V | 406 | 2 | 566 | 5 | 10 | 0.5983 | 0.5723 | 0.5850 |
| Clean | F | 21 | 0 | 5 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| Clean | Q | 2 | 0 | 4 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261201 | N | 513 | 12,615 | 9 | 0 | 0 | 0.7371 | 0.0391 | 0.0742 |
| 20261201 | S | 13 | 278 | 0 | 0 | 0 | 0.0203 | 0.9553 | 0.0397 |
| 20261201 | V | 169 | 802 | 18 | 0 | 0 | 0.6667 | 0.0182 | 0.0354 |
| 20261201 | F | 1 | 25 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261201 | Q | 0 | 6 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261202 | N | 522 | 12,608 | 7 | 0 | 0 | 0.7500 | 0.0397 | 0.0755 |
| 20261202 | S | 8 | 283 | 0 | 0 | 0 | 0.0206 | 0.9725 | 0.0404 |
| 20261202 | V | 164 | 801 | 24 | 0 | 0 | 0.7500 | 0.0243 | 0.0470 |
| 20261202 | F | 1 | 24 | 1 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261202 | Q | 1 | 5 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261203 | N | 544 | 12,588 | 5 | 0 | 0 | 0.7640 | 0.0414 | 0.0786 |
| 20261203 | S | 5 | 286 | 0 | 0 | 0 | 0.0209 | 0.9828 | 0.0408 |
| 20261203 | V | 163 | 811 | 15 | 0 | 0 | 0.7500 | 0.0152 | 0.0297 |
| 20261203 | F | 0 | 26 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 20261203 | Q | 0 | 6 | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |

</details>
