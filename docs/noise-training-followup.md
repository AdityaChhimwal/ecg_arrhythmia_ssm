# Focused training follow-up

The original CNN–SSM hybrid lost macro-F1 from 0.3061 on clean validation to 0.0308 at 0 dB. It predicted S for 94.96% of beats under that condition. The original models were trained only on clean inputs for three epochs. No implementation fault was established by the existing gradient, scan and replay checks.

This follow-up tests noise exposure during training without changing the architectures, preprocessing, patient split, labels, class weights or optimizer. `compare_models.py --noise-augmentation` adds an optional training perturbation. The default remains clean training. The [fixed protocol](../evidence/model-comparison/noise-training/protocol.json) specifies both arms, all four architectures, eight epochs each, two training seeds and the original validation noise sweep. Epoch logs retain weighted training loss and validation metrics.

Each training beat independently has a 50% probability of noise. Its SNR is sampled uniformly from 0, 6, 12 and 24 dB. The generator and scaling are the same as the existing synthetic-noise evaluator. A separate random generator, seeded with the training seed plus 100000, gives the same training perturbations and minibatch order to every architecture. It does not change model initialization or the validation noise draws. Labels and cached data are unchanged. The earliest highest clean-validation macro-F1 still selects each checkpoint.

The clean eight-epoch arm separates the effect of a longer training budget from the effect of augmentation. The first three epochs with seed 20261127 must reproduce the original Windows validation metrics. The original three-epoch results and five-epoch pilot remain separate evidence.

Zero dB is present in augmented training. These results therefore measure new noise draws on development patients at a familiar severity. They do not establish performance on unseen noise types or the reserved test patients. Six validation patients and two training seeds are a limited basis for generalization. All models, both arms and both seeds are reported; a hybrid win is not assumed.

## Reproduce

The eight-epoch clean control at seed 20261127 selected the hybrid at epoch four. Clean macro-F1 was 0.3134 and mean 0 dB macro-F1 was 0.0612. The corresponding three-epoch values were 0.3061 and 0.0308. Extra clean training improved both scores in this run, but severe sensitivity to noise persisted. [Eight-epoch clean evidence](../evidence/model-comparison/noise-training/20261127-clean/validation.json) and [noise trials](../evidence/model-comparison/noise-training/20261127-clean/noise_validation.json).

Use the existing environment and development cache, from the project root. These commands run the fixed arms without touching the original evidence.

```powershell
foreach ($seed in 20261127, 20261128) {
    python compare_models.py --epochs 8 --seed $seed --output "outputs/training-followup/$seed-clean/validation.json"
    python compare_models.py --epochs 8 --seed $seed --noise-augmentation --output "outputs/training-followup/$seed-noise/validation.json"
    foreach ($arm in 'clean', 'noise') {
        $run = "outputs/training-followup/$seed-$arm"
        python evaluate_noise.py --reference "$run/validation.json" --checkpoints $run --output "$run/noise_validation.json"
        python verify_phase1_evidence.py --audit-run $run
        python audit_errors.py --reference "$run/validation.json" --noise-reference "$run/noise_validation.json" --checkpoints $run --out "$run/error-audit"
    }
}
```

After reproduction, compare one run with its own archived arm using `verify_phase1_evidence.py --audit-run evidence/model-comparison/noise-training/20261127-noise --compare-run outputs/training-followup/20261127-noise`. The verifier checks the augmentation recipe when enabled, as well as the split, class supports, selection, checkpoint links and every clean/noise matrix. The complete artifact paths and measured results are added below after all fixed runs finish.
