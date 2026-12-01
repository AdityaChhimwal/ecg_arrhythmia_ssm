# Phase 1 viva and rehearsal

## 7 minutes 40 seconds

| Time | Slides | Lead | What the panel should hear |
|---|---|---|---|
| 0:00–1:10 | 1–2 | Pipeline presenter | State the exact project title and explain the input, target and patient split. |
| 1:10–2:15 | 3 | Literature presenter | Credit prior work and identify the dimensions needed for comparison. |
| 2:15–3:40 | 4–5 | Evaluation presenter | State the research question and explain the frozen patient grouping. |
| 3:40–5:45 | 6–7 | Pipeline presenter | Trace one beat from its annotation to the prediction and derive one score. |
| 5:45–6:30 | 8 | Evaluation presenter | Explain the S-to-N errors and the thin Q evidence. |
| 6:30–7:00 | 9 | Literature presenter | State what each paper draft contains and what is still being checked. |
| 7:00–7:40 | 10 | Evaluation presenter | Explain the planned controls, then close with the research question. |

Slides 11 and 12 support Q&A. Adjust the timing if the panel announces a shorter slot.

## Dress rehearsal

Use a stopwatch from the first word on slide 1 through the last sentence on slide 10. In the middle of the run, practice moving directly from the PowerPoint to the PDF backup, then use the recorded slide-6 output if terminal startup costs too much time. Record the elapsed time, where a handoff ran long, and any answer that mixed our results with a published result. Repeat the affected part and capture the actual time in the [completion record](phase1-completion.md).

If the panel sets a shorter slot, keep the research question, the patient split, one result and the remaining work. Compress slide 6 to the annotation, reference and prediction. Combine slides 7 and 8 in speech by giving the macro-F1 result and one minority-class limitation. Mention both paper parts in one sentence. Slides 11 and 12 stay available for questions.

## Offline demonstration

Use record 101 on slide 6. Start with sample 135299 and symbol A. The label maps to S. The crop runs from 135227 through 135442 inclusive. Point to the two rows for MLII and V1 and the input shape (2, 216). Explain that sample indices can be converted to seconds at 360 Hz. The earlier reference at 135105 is 0.539 seconds before the target, outside the start at −0.20 seconds. The CNN predicted N. Move to slide 8 to place that example in the 286 S-to-N errors.

For the 60-second demonstration, run `python panel_demo.py` from the downloadable demonstration folder after installing the requirements. The [demo guide](phase1-offline-demo.md) walks through the logits and softmax scores.

Use the full development cache to verify the complete confusion matrix before rehearsal. With the saved model present, run this once from the checkout root:

```powershell
.\.venv\Scripts\python audit_validation_errors.py
```

The command replays the 14,449 validation beats and checks all cells against the frozen confusion matrix. It writes counts to outputs/error-audit. Keep the local PowerPoint and the versioned matrix ready so the talk can continue if running the replay would take too long. [Replay entry point](../audit_validation_errors.py)

## Viva questions

**What is the contribution if a CNN–Mamba already exists?** The closest IEEE abstract reports a patient-wise comparison with four AAMI groups. We test a specified five-group, named two-lead protocol against three baselines with matched selection, noise and runtime measurements. The exact leads, class composition, full partition and device in the prior study still need its full text. [Publisher abstract](https://ieeexplore.ieee.org/abstract/document/11727958/)

**Why can two five-class studies be incomparable?** TransECG-Net trains for N/L/R/A/V and allows samples from the same person in different partitions. Our mapping combines L and R into N and includes F and Q. The evaluation units and targets differ. Its Table 6 gives 4,976 correct among 5,000. Table 5 reports 5,001 examples for CNN-only, so the stated common comparison needs a denominator clarification. [Published full text, §2.1 and Tables 5–7](https://pmc.ncbi.nlm.nih.gov/articles/PMC13388907/)

**Why did accuracy drop when macro-F1 rose?** Accuracy weights every beat equally, and N accounts for 13,137 of 14,449 validation beats. Macro-F1 averages group F1 equally. The CNN's 769 correct V predictions yield V F1 of 2×769/(989+1,224) ≈ 0.6950. Most of the lift is V. S, F and Q remain weak. Explain which denominator changes if asked for precision or recall.

**Can we claim patient independence from distinct record IDs?** MIT-BIH 201 and 202 come from the same person. The split validator checks sets of patient IDs. Explain that weights, preprocessing configuration and checkpoint selection are decided before test scoring. [PhysioNet database documentation](https://physionet.org/content/mitdb/1.0.0/)

**Why can Q have thousands of beats but weak evidence?** The strict cohort's Q group is concentrated in a few people. The six validation Q beats come from two people and carry the unclassifiable symbol. Paced-beat recall is unevaluable on this validation split. Cite symbol and patient support alongside beat counts.

**What if the hybrid loses?** Report the matched results and their uncertainty. A CNN offering similar performance at lower inference cost is a useful finding. If inputs remain short, selective retention may have little additional information to use. Adding the preceding interval is a separate experiment because it changes the available context.

Each person should answer one question from outside their assigned section. Give the unit, denominator and source in the first 30 seconds, then state the limitation.
