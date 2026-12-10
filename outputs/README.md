# Bundled development and replay assets

| Path | Contents |
|---|---|
| `beats/train/` | 27 recording caches containing 63,573 training beats |
| `beats/validation/` | Six recording caches containing 14,449 validation beats |
| `beats/protocol.json` | Frozen split hash, leads, preprocessing and class order |
| `cnn/beat_cnn.pt` | Frozen five-epoch pilot CNN state dictionary |
| `panel/record101.npz` | One validation beat at annotation sample 135299 for the default panel replay |

The arrays contain `x`, `y`, `samples` and `symbols`. Model inputs are float32 with shape `[beats, 2, 216]`. The lead order is MLII/V1 and the class order is N/S/V/F/Q. Arrays are derived from MIT-BIH using the project's bandpass, crop and per-beat normalization. [Source attribution and license](../data/README.md) apply to these derived data.

The checkpoint SHA-256 matches `evidence/error-audit/replay.json`. It belongs to the separate five-epoch pilot, whose validation macro-F1 is 0.3322. The four-model comparison used a separate three-epoch experiment; those models can be regenerated with `compare_models.py`.

With the requirements installed, `python panel_demo.py` replays the saved CNN immediately. `python audit_validation_errors.py` replays its full validation confusion matrix. `python verify_project_assets.py` checks all asset bytes against the committed manifest.

Only training and validation beat arrays are bundled. No reserved-test arrays or scores are included. New runs, alternate trial caches and other generated outputs stay ignored by Git. Reproducing commands that target the bundled paths can change tracked assets; use a separate output path for exploratory runs.
