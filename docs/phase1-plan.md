# Experimental roadmap

## Development benchmark

Use MIT-BIH with named MLII and V1 leads and a documented cohort rule. Audit beat symbols and exclusions, assign known records from one patient to one group, and track support by beat, symbol and patient. Keep the [frozen split](../evidence/split/mitbih_v1.csv) and [preprocessing protocol](day3-pipeline.md) as the shared inputs.

Train with class weights derived from the training set. Select by validation macro-F1 and record supported classes, confusion matrices, per-class precision, recall and F1, accuracy and balanced accuracy. Report the uncertainty associated with thin patient support. The held-out test patients are reserved for final scoring.

## Architecture comparison

1. Compare CNN, standalone Mamba, a position-aware Transformer and CNN–Mamba on identical waveforms, patient groups and selection rules. Verify a selective state-space forward and backward pass and log the backend.
2. Compare component and comparable-capacity controls. Evaluate preceding intervals separately from waveform-only model changes. Log training configuration, seed, parameter count, weight bytes and CPU inference timing.
3. Test matched additive noise conditions with disjoint augmentation and evaluation source intervals. Record the SNR domain, shared noise draws and paired performance drops.
4. Check INCART lead semantics, resampling and class support before any external evaluation. Document conditions that limit generalization.

## Phase 2 comparisons and optional viewer

The four-model Phase 1 comparison remains the primary benchmark. The following additions are planned work.

### Secondary baseline

Compare a compact one-dimensional ResNet with the existing CNN and CNN–SSM. Li et al. studied a [two-lead residual CNN for heartbeat classification](https://doi.org/10.1016/j.jelectrocard.2019.11.046). Their study motivates this comparison. No equivalence of patient groups or labels is assumed.

- Freeze the residual blocks, channel widths and parameter budget before training. Aim for a size close to the hybrid and disclose the actual counts. Keep a separate capacity-matched plain CNN and component ablations to interpret differences.
- Use the same two leads, 216-sample windows, patient split, class weights, minibatch order, optimizer, epoch and seed budgets. Select the earliest best clean validation macro-F1. Evaluate all checkpoints with the same paired noise draws.
- Report macro-F1, class-wise precision, recall and F1, confusion counts, parameter count, weight bytes, median and 95th percentile CPU latency. Separate gains in S and V from changes in N false alarms. Report support by patient and symbol for F and Q. Keep the final test split closed until the comparison is frozen.

### Optional validation viewer

After the core experiments, provide a local read-only view of annotated validation examples. Select a record, beat, model and saved noise draw. Plot MLII and V1 on the same time axis, mark the annotation, and show the reference, prediction and uncalibrated score for clean and noisy input. Show the checkpoint and noise seed. If the paired result is unavailable, label it unavailable.

Check the displayed labels, waveform indices and scores against the existing replay. For the pilot example, record 101 at sample 135299 must show reference S and prediction N with a 97.53% score. For the matched hybrid at record 203, sample 451777 and noise seed 20261201, the clean result is N (33.51%) and the 0 dB result is S (99.20%). These examples use different checkpoints. The viewer serves teaching and error review. It requires no clinical uploads or diagnostic advice.
