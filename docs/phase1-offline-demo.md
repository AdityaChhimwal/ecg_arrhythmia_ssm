# Offline panel demonstration

Slide 6 uses an annotated validation beat from MIT-BIH record 101. The PowerPoint shows the raw traces. The attached one-beat cache contains the processed model input for the same time interval.

## Run once before the panel

From the folder containing `panel_demo.py`, use Python 3.13 and the CPU requirements from the repository. Install dependencies before going offline.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-cnn.txt
.\.venv\Scripts\python panel_demo.py --present
```

Start this command before the demonstration. Wait for the ready prompt, explain the annotation, then press Enter. The model computes its prediction after the keypress. Expect group N for reference S and a 97.53% softmax score for N. The JSON mode remains available by omitting `--present`. If the input or weights fail their integrity checks, stop and check the files with `python verify_project_assets.py`.

A fresh clone has the processed beat in `outputs/panel/record101.npz` and the saved checkpoint in `outputs/cnn/beat_cnn.pt`. Once dependencies are installed, the final command uses those local files. To reproduce the same output with the full prepared record in an existing checkout, pass `--record-file outputs/beats/validation/101.npz`. See `evidence/panel_demo.json` for a captured result. Runtime scores can differ slightly across CPU or package builds.

## Explain the program in 60 seconds

1. The program selects sample **135299** from validation record **101**. The supplied beat annotation is **A**, which maps to group **S**. The sample rate is 360 Hz, and the model sees MLII and V1.
2. The crop is **[135227, 135443)**. Subtract the endpoints to get 216 samples per lead, a 0.60 s window. The annotation is 72 samples from the start. The program adds a batch dimension to make **[1, 2, 216]**.
3. The frozen CNN returns one logit per group. The largest logit is **3.1511 for N**. Softmax preserves the order of the logits and assigns **0.9753** (97.53%) to N and **0.0227** to S. These are per-example model scores. Calibration would need to be measured separately over many predictions.
4. The predicted group **N** and reference group **S** put this example in row S and column N of the validation confusion matrix. The previous reference at 135105 is 194 samples, or 0.539 s, before the target. The input starts just 0.20 s before the target. Supplying the preceding interval would add an input feature and belongs in a separate controlled experiment.

If there is no time for the terminal run, use slide 6 and the captured JSON to walk through the same prediction. The validation replay still uses all 14,449 beats and verifies all 25 confusion cells.

## Read the closest comparator's abstract

Ozturk and Cetintas (IEEE IDAP 2026) report a patient-wise MIT-BIH evaluation with four AAMI groups. Their CNN+BiLSTM scores 0.4320 macro-F1 and 87.84% accuracy. Their CNN–Mamba scores 0.3718 macro-F1 and 85.91% accuracy. The observed gap is 0.0602 macro-F1 and 1.93 accuracy points in favor of the CNN+BiLSTM. The reported inference speed and parameter reductions use the paper's CNN baseline as the comparator. These refer to different comparisons. The publisher lists both authors. The exact lead pair, partition membership, four labels and hardware still require full-text verification. [IEEE publisher abstract](https://ieeexplore.ieee.org/abstract/document/11727958/)

Viva prompt. If the CNN wins our held-out comparison on cost and matches predictive quality, explain what would still make the hybrid worth considering.

## ECG data attribution

G. B. Moody and R. G. Mark, MIT-BIH Arrhythmia Database v1.0.0, PhysioNet, DOI 10.13026/C2F305. Record 101, annotation sample 135299, source symbol A. The one-beat copy uses the project’s bandpass and per-lead standardized validation cache, with class S added using the project label mapping. PhysioNet distributes the database under the Open Data Commons Attribution License v1.0. [Dataset and license](https://physionet.org/content/mitdb/1.0.0/)
