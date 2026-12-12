# Focused training follow-up

The original CNN–SSM hybrid lost macro-F1 from 0.3061 on clean validation to 0.0308 at 0 dB. It predicted S for 94.96% of beats under that condition. The original models were trained only on clean inputs for three epochs. No implementation fault was established by the existing gradient, scan and replay checks.

This follow-up tests noise exposure during training without changing the architectures, preprocessing, patient split, labels, class weights or optimizer. `compare_models.py --noise-augmentation` adds an optional training perturbation. The default remains clean training. The [fixed protocol](../evidence/model-comparison/noise-training/protocol.json) specifies both arms, all four architectures, eight epochs each, two training seeds and the original validation noise sweep. Epoch logs retain weighted training loss and validation metrics.

Each training beat independently has a 50% probability of noise. Its SNR is sampled uniformly from 0, 6, 12 and 24 dB. The generator and scaling are the same as the existing synthetic-noise evaluator. A separate random generator, seeded with the training seed plus 100000, gives the same training perturbations and minibatch order to every architecture. It does not change model initialization or the validation noise draws. Labels and cached data are unchanged. The earliest highest clean-validation macro-F1 still selects each checkpoint.

The clean eight-epoch arm separates the effect of a longer training budget from the effect of augmentation. The first three epochs with seed 20261127 must reproduce the original Windows validation metrics. The original three-epoch results and five-epoch pilot remain separate evidence.

Zero dB is present in augmented training. These results therefore measure new noise draws on development patients at a familiar severity. They do not establish performance on unseen noise types or the reserved test patients. Six validation patients and two training seeds are a limited basis for generalization. The planned comparison requires all four models, both arms and both seeds. Only the clean control at seed 20261127 has a complete published set of eight-epoch results.

## Completed clean-training control

The eight-epoch clean control at seed 20261127 selected the hybrid at epoch four. Clean macro-F1 was 0.3134 and mean 0 dB macro-F1 was 0.0612. The corresponding three-epoch values were 0.3061 and 0.0308. Extra clean training improved both scores in this run, but severe sensitivity to noise persisted. [Eight-epoch clean evidence](../evidence/model-comparison/noise-training/20261127-clean/validation.json) and [noise trials](../evidence/model-comparison/noise-training/20261127-clean/noise_validation.json).

| Model | Selected epoch | Clean macro-F1 | Mean macro-F1 at 0 dB |
|---|---:|---:|---:|
| CNN | 1 | 0.3197 | 0.2667 |
| Selective SSM | 7 | 0.3089 | 0.1831 |
| Transformer | 1 | 0.3061 | 0.2287 |
| CNN–SSM | 4 | 0.3134 | 0.0612 |

The hybrid correctly classified 716 of 989 clean V beats, up from 566 in the three-epoch comparison. Correct N predictions fell from 12,337 to 12,222, and correct S predictions fell from one to zero out of 291. Both checkpoints missed all 26 F and six Q beats. The gain in macro-F1 therefore came from improved V classification. At 0 dB, the eight-epoch selection still predicted S for 85.53% of beats on average, with only 2.08% S precision. Longer clean training left the main failure unresolved.

## Check the published control

This command audits the saved results without training. Run it from the repository root.

```powershell
py -3.13 verify_phase1_evidence.py --audit-run evidence/model-comparison/noise-training/20261127-clean
```

## Reproduce

Use the Windows environment in the [README](../README.md) and the bundled development cache. This example uses a fresh directory so that an interrupted run in `outputs/training-followup` remains available for recovery. Each command checks its exit code before the next stage.

```powershell
$python = ".\.venv\Scripts\python.exe"
$root = "outputs/followup-reproduction"
if (Test-Path $root) { throw "Select a fresh output directory to preserve existing runs." }
foreach ($seed in 20261127, 20261128) {
    foreach ($arm in 'clean', 'noise') {
        $run = "$root/$seed-$arm"
        $extra = @()
        if ($arm -eq 'noise') { $extra = @('--noise-augmentation') }
        & $python compare_models.py --epochs 8 --seed $seed --output "$run/validation.json" @extra
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $run" }
        & $python evaluate_noise.py --reference "$run/validation.json" --checkpoints $run --output "$run/noise_validation.json"
        if ($LASTEXITCODE -ne 0) { throw "Noise evaluation failed for $run" }
        & $python verify_phase1_evidence.py --audit-run $run
        if ($LASTEXITCODE -ne 0) { throw "Evidence check failed for $run" }
        & $python audit_errors.py --reference "$run/validation.json" --noise-reference "$run/noise_validation.json" --checkpoints $run --out "$run/error-audit"
        if ($LASTEXITCODE -ne 0) { throw "Error replay failed for $run" }
    }
}
```

Compare the regenerated clean control with its archived counterpart in the same environment.

```powershell
.\.venv\Scripts\python.exe verify_phase1_evidence.py --audit-run evidence/model-comparison/noise-training/20261127-clean --compare-run outputs/followup-reproduction/20261127-clean
```

A partial training log alone cannot reproduce a checkpoint. When recovering a run, preserve the partial JSON and weight files together. Verify the seed, arm, manifest, training settings and checkpoint hashes before reusing completed models. An unfinished model needs to restart from its original seed if no optimizer and random-generator state was saved.
