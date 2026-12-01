# Experimental roadmap

## Development benchmark

Use MIT-BIH with named MLII and V1 leads and a documented cohort rule. Audit beat symbols and exclusions, assign known records from one patient to one group, and track support by beat, symbol and patient. Keep the [frozen split](../evidence/split/mitbih_v1.csv) and [preprocessing protocol](day3-pipeline.md) as the shared inputs.

Train with class weights derived from the training set. Select by validation macro-F1 and record supported classes, confusion matrices, per-class precision, recall and F1, accuracy and balanced accuracy. Report the uncertainty associated with thin patient support. The held-out test patients are reserved for final scoring.

## Architecture comparison

1. Compare CNN, standalone Mamba, a position-aware Transformer and CNN–Mamba on identical waveforms, patient groups and selection rules. Verify a selective state-space forward and backward pass and log the backend.
2. Compare component and comparable-capacity controls. Evaluate preceding intervals separately from waveform-only model changes. Log training configuration, seed, parameter count, weight bytes and CPU inference timing.
3. Test matched additive noise conditions with disjoint augmentation and evaluation source intervals. Record the SNR domain, shared noise draws and paired performance drops.
4. Check INCART lead semantics, resampling and class support before any external evaluation. Document conditions that limit generalization.
