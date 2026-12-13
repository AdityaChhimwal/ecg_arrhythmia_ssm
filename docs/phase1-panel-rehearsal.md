# Phase 1 viva and rehearsal

## Speaking budget of 7 minutes 15 seconds

| Slides | Lead | Budget | Demonstration |
|---|---|---:|---|
| 1–2 | Pipeline presenter | 55 s | Introduce the team, the input, target and patient split. |
| 3 | Literature presenter | 45 s | Explain the closest four-group paper and the five-group project question. |
| 4–5 | Evaluation presenter | 65 s | Explain the objectives and the 27/6/6 patient groups. |
| 6–7 | Pipeline presenter | 100 s | Run the record-101 example and explain the five-epoch CNN pilot. |
| 8 | Evaluation presenter | 35 s | Explain S-to-N errors and the six validation Q beats. |
| 9 | Pipeline presenter | 45 s | Read the matched clean macro-F1 and CPU measurements. |
| 10 | Evaluation presenter | 40 s | Explain the shared synthetic noise and hybrid failure at −6 dB. |
| 11 | Literature presenter | 20 s | State the contents of each paper. |
| 12 | Evaluation presenter | 30 s | Describe the Phase 2 controls and the reserved test patients. |

Slides 13 and 14 are Q&A backups. The budget is a target for the first timed team run.

## Dress rehearsal

Use a stopwatch from the first word on slide 1 through the last sentence on slide 12. In the middle of the run, practice moving directly from the PowerPoint to the PDF backup, then use the recorded slide-6 output if terminal startup costs too much time. Record the elapsed time and any unclear handoff in the team rehearsal notes. Repeat the affected section before presenting.

If the panel sets a shorter slot, keep the research question, the patient split, one result and the remaining work. Compress slide 6 to the annotation, reference and prediction. Combine slides 7 and 8 in speech by giving the macro-F1 result and one minority-class limitation. Mention both paper parts in one sentence. Slides 13 and 14 stay available for questions.

## Offline demonstration

Run these commands in PowerShell from the project root after completing the [environment setup](../README.md#run-the-phase-1-demonstration).

```powershell
.\.venv\Scripts\python.exe verify_project_assets.py
.\.venv\Scripts\python.exe verify_phase1_evidence.py
.\.venv\Scripts\python.exe panel_demo.py --present
```

The pilot uses the saved weights and the prepared beat in the repository. No network or training is needed for this replay. Omit `--present` for JSON. Add `--record-file outputs/beats/validation/101.npz` to replay from the full cached recording. The separate record 100 example uses V5 and illustrates cropping only.

Use record 101 on slide 6. Start with sample 135299 and symbol A. The label maps to S. The crop runs from 135227 through 135442 inclusive. Point to the two rows for MLII and V1 and the input shape (2, 216). Explain that sample indices can be converted to seconds at 360 Hz. The earlier reference at 135105 is 0.539 seconds before the target, outside the start at −0.20 seconds. The CNN predicted N. Move to slide 8 to place that example in the 286 S-to-N errors.

For the 60-second demonstration, start `python panel_demo.py --present` from the project root with the environment active. Wait for the prompt before starting the talk. On slide 6 press Enter and explain why the 97.53% score for N is a high-scoring error. The saved [prediction](../evidence/panel_demo.json) contains all five scores. The largest raw output is 3.1511 for N. Softmax assigns 97.53% to N and 2.27% to S. These are uncalibrated model scores.

Use the full development cache to verify the complete confusion matrix before rehearsal. With the saved model present, run this once from the checkout root:

```powershell
.\.venv\Scripts\python audit_validation_errors.py
```

The command replays the 14,449 validation beats and checks all cells against the frozen confusion matrix. It writes counts to outputs/error-audit. Keep the local PowerPoint and the versioned matrix ready so the talk can continue if running the replay would take too long. [Replay entry point](../audit_validation_errors.py)

## Viva questions

**What is the contribution if a CNN–Mamba already exists?** The closest IEEE abstract reports a patient-wise comparison with four AAMI groups. We test a specified five-group, named two-lead protocol against three baselines with matched selection, noise and runtime measurements. The exact leads, class composition, full partition and device in the prior study still need its full text. [Publisher abstract](https://ieeexplore.ieee.org/abstract/document/11727958/)

**Why can two five-class studies be incomparable?** TransECG-Net trains for N/L/R/A/V and allows samples from the same person in different partitions. Our mapping combines L and R into N and includes F and Q. The label groups and patient allocation differ. Its Table 6 gives 4,976 correct among 5,000. Table 5 reports 5,001 examples for CNN-only, so the stated common comparison needs a denominator clarification. [Published full text, §2.1 and Tables 5–7](https://pmc.ncbi.nlm.nih.gov/articles/PMC13388907/)

**Why did accuracy drop when macro-F1 rose?** Accuracy weights every beat equally, and N accounts for 13,137 of 14,449 validation beats. Macro-F1 averages group F1 equally. The CNN's 769 correct V predictions yield V F1 of 2×769/(989+1,224) ≈ 0.6950. Most of the lift is V. S, F and Q remain weak. Explain which denominator changes if asked for precision or recall.

**Can we claim patient independence from distinct record IDs?** MIT-BIH 201 and 202 come from the same person. The split validator checks sets of patient IDs. Explain that weights, preprocessing configuration and checkpoint selection are decided before test scoring. [PhysioNet database documentation](https://physionet.org/content/mitdb/1.0.0/)

**Why can Q have thousands of beats but weak evidence?** The strict cohort's Q group is concentrated in a few people. The six validation Q beats come from two people and carry the unclassifiable symbol. Paced-beat recall is unevaluable on this validation split. Cite symbol and patient support alongside beat counts.

**How do I explain the live error?** On page 12, find row S and column N in Table 5.1. The pilot misclassified 286 S beats as N. The demonstration on record 101 shows one of those beats. Its 97.53% score describes the model’s preference on that beat. It is neither the pilot’s overall accuracy nor a clinical probability.

**Did training with noise fix the hybrid?** In the three-epoch comparison the hybrid predicted S on 94.96% of beats at 0 dB. For the follow-up, compare both eight-epoch conditions in report Table 5.4. Over two seeds, mean 0 dB macro-F1 rose from 0.1280 to 0.2874. The augmented CNN still led at 0.2958. The augmented hybrid recognised only 3 and 2 of 291 clean S beats and missed all clean F and Q beats. Training included 0 dB. These are new noise draws on the same six validation patients. [Matched follow-up](noise-training-followup.md#equal-budget-comparison)

**Does a wrong prediction mean higher confidence?** For the three-epoch hybrid, the maximum softmax score rose on 30.15% of newly wrong beats at 0 dB, but the mean paired change was −6.97 percentage points. The five-epoch pilot in the live demo is a different checkpoint. Its 97.53% score for N illustrates a single high-scoring error. [Paired analysis](development-comparison.md#supervisor-error-and-confidence-questions)

**What if the hybrid loses?** Report the matched results and their uncertainty. A CNN offering similar performance at lower inference cost is a useful finding. If inputs remain short, selective retention may have little additional information to use. Adding the preceding interval is a separate experiment because it changes the available context.

**What would ResNet and a viewer add?** A small residual CNN tests a second convolutional design under the same patient split and compute measurements. The optional viewer would show the effect of noise on the same annotated validation beat. Both belong to the [Phase 2 plan](phase1-alignment-review.md#phase-2).

Each person should answer one question from outside their assigned section. Give the unit, denominator and source in the first 30 seconds, then state the limitation.
