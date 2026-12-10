# Bundled ECG inputs

## MIT-BIH Arrhythmia Database v1.0.0

`mitdb/` contains the 48 original records listed in `RECORDS`: 48 `.dat` waveform files, 48 `.hea` headers and 48 `.atr` annotation files. `SHA256SUMS.txt` is the upstream checksum manifest. The recording files are copied without modification and verified against it.

Source: [PhysioNet MIT-BIH v1.0.0](https://physionet.org/content/mitdb/1.0.0/), DOI [10.13026/C2F305](https://doi.org/10.13026/C2F305).

Database attribution: Moody, G. B., and Mark, R. G. (2005). *MIT-BIH Arrhythmia Database* (version 1.0.0). PhysioNet.

Please cite Moody, G. B., and Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), 45-50. DOI [10.1109/51.932724](https://doi.org/10.1109/51.932724).

Also cite Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation*, 101(23), e215-e220. DOI [10.1161/01.CIR.101.23.e215](https://doi.org/10.1161/01.CIR.101.23.e215).

The database is distributed under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/). Retain this attribution and the source/license links when redistributing the data or derived caches. The data license applies independently of the project's code.

## Teaching fixture

`demo/100s.hea`, `100s.dat` and `100s.atr` are the record-100 one-minute teaching fixture from the [WFDB sample data at pinned commit de6b1d3](https://github.com/bemoody/wfdb/tree/de6b1d3981d69060e6a4d1b4e86375fb0d3ed2d1/data). These are copied without modification. `demo.py` records and verifies their original SHA-256 values.

## Verify and use

Run `python verify_project_assets.py` from the project root to verify the bundled files without downloading anything or installing third-party packages. `download_mitbih.py` can restore upstream recording files when needed.

The full raw corpus includes reserved patients. Use `evidence/split/mitbih_v1.csv` and the existing development scripts when training; do not tune models on the reserved test patients.
