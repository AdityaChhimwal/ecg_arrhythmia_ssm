# Four-model development comparison

The four lightweight models use the same frozen MIT-BIH patient groups and the same 63,573 training and 14,449 validation beats. All receive the same preprocessed two-lead 216-sample inputs. Runs use the same three-epoch budget, order of minibatches, training-class weights, optimizer and selection score. Each checkpoint is selected at the earliest highest validation macro-F1 and is reloaded to verify its confusion matrix.

| Model | Accuracy | Balanced accuracy | Macro-F1 | Parameters | Weight bytes | Median ms | P95 ms | Best epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN | 89.18% | 34.56% | 0.3197 | 8933 | 38677 | 0.422 | 0.601 | 1 |
| Mamba-style SSM | 85.98% | 32.25% | 0.3077 | 2597 | 14732 | 1.834 | 3.128 | 2 |
| Transformer | 81.76% | 32.30% | 0.3061 | 3013 | 17996 | 1.628 | 9.208 | 1 |
| CNN–Mamba-style SSM | 89.31% | 30.30% | 0.3061 | 10597 | 49306 | 2.191 | 3.278 | 2 |

The PyTorch selective state block uses input-dependent step sizes, drive and readout, a causal depthwise local convolution, and a gating path, following the Mamba-1 recurrence. It is a compact, unfused CPU reference. Standalone Mamba and the Transformer take 27 eight-sample tokens. The hybrid keeps the CNN front end and passes 27 feature tokens to the selective state block. The scan test checks outputs and gradients against a sequential recurrence. For the Transformer, learned token positions preserve order. Compare the raw model capacities alongside accuracy and runtime.

The full confusion matrices, per-class precision, recall and F1, and run configuration are saved in the [validation evidence](../evidence/model-comparison/validation.json). Timing uses one FP32 beat at a time, 50 warmups and 500 model-only CPU calls. It measures this reference backend. The older five-epoch CNN entry in the progress report is a separate pilot with a different batch schedule. This run uses one seed and validation-based selection. Fused-backend timing, independent held-out evaluation, ablations and controlled noise testing remain open.

Run the development comparison from the repository root after preparing the cache and installing the CNN requirements.

```powershell
python compare_models.py
```
