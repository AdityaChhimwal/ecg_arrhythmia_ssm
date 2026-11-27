# Day 4 CNN walkthrough

The CNN takes a short window around a beat location supplied by the reference annotation. Its input contains the two voltage traces in the order MLII, V1. Its target is a single label in the order N, S, V, F, Q. The classifier learns from those labeled examples. Finding the beat locations in a continuous recording is a separate detection task.

## Follow one example into the network

Use the real example from record 101 at sample 135299. At 360 samples per second, one sample spans 2.78 ms. The crop contains indices 135227 through 135442 inclusive. The reference point is at index 72 within the crop. Day 3 bandpassed the continuous recording and standardized each cropped channel. The symbol `A` maps to group S and the class index is `1`. The example belongs to validation, so its waveform and label are used to measure the model after optimization steps. [Day 3 preprocessing and split](day3-pipeline.md).

For training, assemble 256 windows into a tensor of shape `[256, 2, 216]`. The axes are batch, input channel, and time. A matching target vector of shape `[256]` supplies one integer class index per window. A sample axis of size 216 means the same thing for both lead traces. The model can compare their simultaneous response.

| Operation | Shape for one batch | What changes | Trainable parameters |
|---|---|---|---:|
| Input | `[B, 2, 216]` | Two leads at 216 instants | 0 |
| Conv1d, 16 outputs, kernel 7, padding 3 + ReLU | `[B, 16, 216]` | Each output channel tracks a learned local pattern | 240 |
| Max pool, width and stride 2 | `[B, 16, 108]` | Retains the strongest activation from each adjacent pair | 0 |
| Conv1d, 32 outputs, kernel 5, padding 2 + ReLU | `[B, 32, 108]` | Combines patterns detected by the first layer | 2,592 |
| Max pool, width and stride 2 | `[B, 32, 54]` | Halves temporal resolution again | 0 |
| Conv1d, 48 outputs, kernel 3, padding 1 + ReLU | `[B, 48, 54]` | Combines second-layer evidence with nearby context | 4,656 |
| Adaptive average pool to 6 bins | `[B, 48, 6]` | Averages nine time steps per bin and retains six positions | 0 |
| Flatten and linear layer | `[B, 288]` then `[B, 5]` | Combines all 288 features into five logits | 1,445 |

Each convolutional filter has one set of weights per input channel and shares those weights across time. A first-layer filter therefore has two rows of seven weights and one bias. There are 16 such filters, so the layer has `16 × (2 × 7 + 1) = 240` parameters. Zero padding of three samples on each side gives `216 + 2 × 3 − 7 + 1 = 216` output positions at stride one. ReLU sets negative activations to zero. Max pooling keeps the stronger response and loses some precise timing information. The six average-pool bins preserve a coarse distinction between early and late features before the final linear layer. At the last convolution, each output position sees up to 26 original samples, about 72 ms. The final layer receives all six positions and can combine evidence across the whole crop.

### Work through a convolution by hand

Use a three-point kernel for arithmetic. One teaching window is MLII `[0.2, 1.0, -0.4]` and V1 `[-0.1, 0.4, 0.1]`. Take learned weights `[-1, 1, 0.5]` for MLII, `[0.5, -0.5, 1]` for V1, and bias 0.1. The MLII dot product is 0.60. The V1 dot product is −0.15. The filter response is `0.60 − 0.15 + 0.10 = 0.55`. ReLU retains 0.55. Slide both kernels one time step to get the next response. PyTorch's Conv1d applies cross-correlation, so it uses these weights in the displayed order. These numbers illustrate the calculation and are independent of the measured experiment.

## Turn five logits into a learning signal

The final layer returns one raw score per class. Suppose it scores `[2, 1, 0, -1, -2]` for the record-101 beat. Its argmax is N, but the reference label is S. The softmax probability of S is approximately 0.234. Cross-entropy for S is the negative natural log of that probability, approximately 1.452. The code passes logits directly to PyTorch's cross-entropy, which computes the log probabilities stably. Argmax is used for scoring. The continuous loss supplies gradients that can change the weights.

For that actual beat, the selected checkpoint produced rounded logits `[3.151, -0.610, -4.071, -3.497, -9.499]`. Its softmax gave N a score of 0.975, yet the reference is S. This is one concrete false negative for S and false positive for N. A high softmax score is not proof that the output is correct or that the model is calibrated.

The training counts are 54,421 N, 2,130 S, 4,823 V, 390 F, and 1,809 Q. The pilot uses weights proportional to `1/sqrt(training class count)`. With equal per-example unweighted losses in the same batch, an F beat contributes about `sqrt(54421 / 390) = 11.81` times as much as an N beat to the weighted numerator. PyTorch averages by the sum of the selected class weights. The square root moderates the weight differences relative to full inverse-frequency weighting. Weights are computed from training labels. The validation distribution remains visible in its original beat and patient counts.

Each optimization step clears old gradients, calculates logits and loss, backpropagates, and asks AdamW to update the model. One epoch makes one shuffled pass over the full training set. After each epoch, validation runs in evaluation mode without gradient updates. The checkpoint with the highest validation macro-F1 is frozen for this pilot. Selecting a checkpoint uses validation information, so the six test patients are reserved for the final comparison.

## Why the training check and the research run are separate

The one-batch check takes four training beats per class, then repeatedly fits those same 20 beats. Reaching 100% training accuracy with low loss shows the model, gradients and target format can work together on a tiny dataset. The check can succeed by memorization. Generalization is assessed by training a fresh instance on all training patients and then scoring distinct validation patients. [One-batch evidence](../evidence/cnn/overfit.json), [training history](../evidence/cnn/epochs.csv).

Read the confusion matrix with true class as the row and predicted class as the column. For class S, its row total is the count of actual S beats. The diagonal divided by that row total is S recall. The same diagonal divided by the S column total is S precision. Their harmonic mean is S F1. Macro-F1 averages the five F1 values equally. This is why a CNN can recover many minority beats, improve macro-F1 and still make more total mistakes than the always-N baseline. [Validation confusion matrix](../evidence/cnn/confusion.csv), [validation metrics](../evidence/cnn/validation.json).

| Predictor on the same 14,449 validation beats | Accuracy | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|
| Always N | 90.92% | 0.1905 | 20.00% |
| CNN checkpoint at epoch 1 | 90.72% | 0.3322 | 34.60% |

The CNN restored 769 of 989 V beats to the correct column, giving V recall of 77.76%. It recognized only 4 of 291 S beats, or 1.37% recall. Every one of its 135 F predictions and 39 Q predictions was a false positive. Training loss fell from 0.604 to 0.142 in five epochs. Validation macro-F1 peaked at epoch 1 and was 0.2771 at epoch 5. The disagreement between the curves shows why picking the lowest training loss would have selected a worse validation model.

The parameter count is 8,933. The selected PyTorch state dictionary contains 39,195 bytes on disk. On the Ryzen 5 3550H CPU with four PyTorch threads, batch-one forward latency had a median of 0.549 ms and a 95th percentile of 0.907 ms across 500 calls after 50 warmups. The timing excludes data loading, preprocessing, and checkpoint loading. [Run configuration](../evidence/cnn/run.json).

Validation has six Q beats from two people and all have the unclassifiable source symbol. The held-out Q group is dominated by paced beats. Class F also depends on few people. Report these denominators and avoid broad claims about all Q or F morphologies from one pilot. A one-seed validation result gives a reproducible starting point. A fair four-model comparison needs a shared protocol, matched selection rules, and held-out evaluation.

## Practise the explanation

1. Draw three boxes for one beat, a training batch, and the model output. Label both dimensions that survive from the input to the output and both that are transformed or collapsed.
2. Recalculate the first convolution by hand. Explain why one pattern can be recognized at several times using the same weights.
3. Pick one actual minority-class row from the confusion matrix. Calculate its recall and name the two counts you used.
4. Compare weight sharing in the CNN with the idea of updating a state over time. Explain why the comparison should use the same short input window.
