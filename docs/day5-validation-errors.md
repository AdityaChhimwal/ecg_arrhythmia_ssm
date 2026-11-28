# What the compact CNN missed

The saved Day 4 weights classified 14,449 beats from the six validation patients. Reloading these weights and grouping the predictions by original annotation reproduced every cell of the published five-class matrix. No new training was required. This is development evidence.

## Follow a single annotated beat

In MIT-BIH record 101, four consecutive reference annotations occur at samples 134721 (N), 135105 (N), 135299 (A) and 135725 (N). Each sample is 1/360 s. The first interval is 384/360 = 1.067 s. The next is 194/360 = 0.539 s. The A beat arrived after about half the preceding interval. This observation motivates a hypothesis about timing. It cannot establish a general decision rule from one example.

![Calibrated MLII and V1; shading marks the CNN crop](../evidence/error-audit/record101-context.png)

The annotation supplies the location and source symbol. Our mapping converts A to target S. The cropped, standardized tensor has shape (2, 216). Its first sample is 135227 and its last is 135442. The previous reference at 135105 falls 122 samples before the crop starts. The network receives no explicit previous-beat interval. Its largest logit was for N, so this contributes one error in row S, column N. The [CNN walkthrough](day4-cnn-walkthrough.md) shows the logits and layers. Giving a classifier the reference location makes this a classification experiment. A beat detector would first have to find that location on the continuous signal.

## Count in both directions

| Record and patient | True S | Predicted N | Predicted S | Predicted V |
|---|---:|---:|---:|---:|
| 101 | 3 | 3 | 0 | 0 |
| 121 | 1 | 1 | 0 | 0 |
| 203 | 2 | 0 | 1 | 1 |
| 205 | 3 | 2 | 1 | 0 |
| 222 | 209 | 208 | 1 | 0 |
| 223 | 73 | 72 | 1 | 0 |
| Total | 291 | 286 | 4 | 1 |

S recall is 4/291 = 1.37%. For precision, read the S prediction column of the complete [confusion matrix](../evidence/cnn/confusion.csv). It includes 210 N beats and 24 V beats as false positives. S precision is 4/(210 + 4 + 24) = 1.68%. Changing the decision threshold could change both denominators and the trade-off must be measured. The pilot used argmax across the five logits.

Records 222 and 223 contributed 282/291 true S beats, or 96.91%. Each supplied one correct call. Equal weighting of patients instead gives mean S recall of (0/3 + 0/1 + 1/2 + 1/3 + 1/209 + 1/73)/6, approximately 14.2%. The first estimate weights beats equally. The second weights people equally. Correctly recognizing one of two beats yields 50% within record 203. Always show the denominators. Macro-F1 in our paper averages over classes and answers another question.

Validation includes 26 true F beats across three people. The 135 F predictions were all false positives from class N. F precision and recall are both defined and both zero. The higher F training weight increases the loss contribution of F examples. Its effect on recall requires a matched comparison. Validation Q includes six original Q annotations across two people. It provides no paced-beat recall estimate. [Patient and original-symbol counts](../evidence/error-audit/validation_by_symbol.csv)

## Connect the error to paper F03

De Chazal, O'Dwyer and Reilly studied morphology and beat intervals using reference-located beats. In configuration IX, a location indexes the waveform and timing measurements, each lead has a linear discriminant, and the combined classifier selects the beat class. The reference symbol supplies the target. In Table VII(a), p. 1204, record 100 has 25 correctly identified and eight missed SVEBs, giving 75.8% sensitivity. Record 121 has one missed SVEB, giving 0/1. Pooling counts across assessment recordings gives 75.9% sensitivity and 38.5% positive predictivity for SVEB. The eligible-record averages are 76.5% and 46.6%. For VEB, the pooled values are 77.7% and 81.9%. The two summary rows use different weights. [Published IEEE article at Trinity College Dublin](https://www.tara.tcd.ie/items/ddf100f9-52e5-4772-b993-18eb190541a0)

The paper investigated how features generalize across recordings. Its final system combines several features, so the final assessment cannot assign the full gain to timing. Nor can we compare its SVEB rate directly to ours: it used 44 nonpacemaker recordings, different inputs and a different assessment split. Our testable question is narrower. If we keep morphology, splits, seeds and training budget fixed, does explicitly supplying the preceding beat interval improve S precision, recall or macro-F1?

## Reproduce and defend the observation

After the Day 4 pipeline, run `python audit_validation_errors.py` and `python plot_error_context.py`. The first program checks source symbols against labels, evaluates only validation recordings, and requires exact equality with the Day 4 confusion matrix before writing its CSV. The second reads the calibrated continuous waveform and the original annotations. See [replay metadata](../evidence/error-audit/replay.json) for the hashes.

For a paired timing ablation, compute the preceding interval from consecutive original beat annotations in the same recording. Exclusion of an incomplete crop must not silently increase the interval. Predeclare a first-beat missingness rule and fit any feature scaling on training patients. Keep the main four-architecture experiment waveform-only so a change in inputs cannot masquerade as an architecture gain.

**Viva rehearsal.** Explain the two denominators in S precision and recall. Then use the crop boundaries to explain why a stronger sequence model still lacks the previous reference location in this example.
