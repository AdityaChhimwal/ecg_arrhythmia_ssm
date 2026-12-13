# Phase 1 document verification

| Supplied requirement | December panel copy |
|---|---|
| College report template, pages 1–4 | Title and team, supervisor certificate, student declaration and contents. The cover reads December 2026. Abstract and all seven named chapters precede the numbered references. |
| Report preparation guidelines, items 1–4 | A4, 1.25-inch left and 1-inch right margins, 0.75-inch top and bottom margins. Body style is Times New Roman, 12 pt, justified with 1.5 spacing. Chapter number is 16 pt bold, title 18 pt bold and section heading 14 pt bold. |
| Guidelines, items 5–7 | Figures and tables have chapter-wise 10 pt bold captions. The report has no displayed numbered equations. References use square brackets in order of first appearance. The report and both manuscripts have citation-free introductions. |
| Report proof | The 13 December revision has 18 A4 pages. Section 3.4 maps progress to the five proposed outcomes. On page 12, Tables 5.1 and 5.2 show the pilot CNN confusion matrix and class scores. Figure 5.1 shows the live demonstration beat. On page 13, Table 5.3 compares all four models after three epochs. Sections 5.3 and 5.4 explain the 0 dB errors and score changes. On page 14, Table 5.4 compares clean training with noise augmentation over two seeds at eight epochs each. Chapter 6 includes the planned ResNet comparison and optional viewer. Pages 17 and 18 list the 18 references. |
| A4 conference template | Part 1 contains Introduction and Literature Survey. Part 2 retains both and adds Methodology. The two-page and three-page proofs use the supplied author layout, a two-column body and the same 18 references as the report. Author-approved email or ORCID entries remain open. |
| Panel presentation | The PDF mirrors the 14-slide PowerPoint. Slide 6 traces the record-101 error, slides 7–8 report the five-epoch pilot, and slides 9–10 report the matched three-epoch study. All slides have speaker notes in the editable deck. |
| Submission | Print the report single-sided on A4 bond paper, collect signatures and spiral-bind it. The speaking notes specify a rehearsal budget. Record the actual time after the team presents together. |

The December report revised on 13 December supersedes the 20-page progress report. The 19-page supervisor review and the earlier 16-, 17- and 18-page versions are archived. The current progress report keeps the original seven chapters. [Class metrics and confusion matrices](development-comparison.md#supervisor-error-and-confidence-questions) and the [beat-level file](../evidence/error-audit/zero_db_new_errors.csv.gz) provide the full supporting detail. The slides cover the original comparison. Use the [separate control results](noise-training-followup.md) for questions about longer training.

The historical [recovery builder](../tools/build_supervisor_review.py) rebuilds the earlier appendix-based supervisor copy from the original rehearsal archive. The December panel edition integrates the measured comparison into the report and speaking slides.

## Reference checks

The [reference guide](ECG_Reference_Guide.xlsx) follows the numbering of the December report and both manuscripts. The Comparison sheet starts with the closest studies. The Sources sheet gives the title, publication, link and evidence checked for each entry. The [earlier reading list](literature.csv) is a separate inventory.

Twelve of the 18 sources have publication or issue dates in 2024–2026. The six older sources document the data, beat classification methods, residual network precedent and noise protocol. The year shown for a journal paper is the issue year where available. The Mamba paper uses its 2024 conference year. Reference [13] is a preprint.

The closest CNN–Mamba comparison [15] reports four groups. Its accuracy and macro-F1 cannot be used as five-group targets. Park et al. [16] examined both noise and database shift. Our results describe paired changes on the same validation beats under added Gaussian noise. They do not establish performance in another database or on a wearable device.

| No. | Source | Verification and limits |
|---|---|---|
| 1 | [Moody & Mark (2005)](https://physionet.org/content/mitdb/1.0.0/) · MIT-BIH Arrhythmia Database | Database description and citation. Records 201 and 202 share a patient. |
| 2 | [Moody & Mark (2001)](https://pubmed.ncbi.nlm.nih.gov/11446209/) · The impact of the MIT-BIH Arrhythmia Database | PubMed citation and PhysioNet selection notes. Cohort details come from the database. |
| 3 | [Pollard et al. (2026)](https://pubmed.ncbi.nlm.nih.gov/42841059/) · PhysioNet as a global platform for biomedical research | PubMed record and recommended PhysioNet citation. Platform attribution only. |
| 4 | [de Chazal et al. (2004)](https://pubmed.ncbi.nlm.nih.gov/15248536/) · Automatic classification of heartbeats using ECG morphology and heartbeat interval features | Abstract. The 44 nonpacemaker records and both S-class rates are explicit. |
| 5 | [Q. Feng et al. (2026)](https://pubmed.ncbi.nlm.nih.gov/42899675/) · A fuzzy-enhanced broad learning framework with minority-class ensemble for ECG arrhythmia classification | Abstract. The authors report both split protocols. Exact patient assignments remain unverified. |
| 6 | [Z. Li et al. (2020)](https://pubmed.ncbi.nlm.nih.gov/31812617/) · Heartbeat classification using deep residual convolutional neural network from 2-lead electrocardiogram | PubMed abstract. Online in 2019, issued in 2020. Exact leads and patient allocation remain unverified. |
| 7 | [Zhou & Wang (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10933543/) · Heartbeat classification method combining multi-branch convolutional neural networks and transformer | Open article, Table 10. The two F1 values refer to separate classes in experiment 2. |
| 8 | [G. Li et al. (2026)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13388907/) · Physiology-guided beat-level arrhythmia classification from ECG using a CNN-transformer hybrid neural network | Open article, Section 2.1 and abstract. The same subject can contribute to multiple subsets. |
| 9 | [Elsheikhy et al. (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12431083/) · Lightweight deep learning architecture for multi-lead ECG arrhythmia detection | Open article, Tables 6 and 10. The F and Q scores cited here are for INCART. |
| 10 | [T. Feng et al. (2026)](https://pubmed.ncbi.nlm.nih.gov/41196785/) · PathFusion-Net: A rough path theory-based deep learning model for ECG arrhythmia classification | Abstract. The 2026 journal issue follows a 2025 DOI. Class values refer to MIT-BIH. |
| 11 | [Zhang et al. (2026)](https://pubmed.ncbi.nlm.nih.gov/43077017/) · MKP-ECG: A knowledge-enhanced dual-stream network for robust arrhythmia classification with medical prior-guided multi-loss optimization | Online-first abstract. Four classes, 34 extra features and F-class F1 are explicit. |
| 12 | [Gu & Dao (2024)](https://openreview.net/forum?id=tEYskw1VY2) · Mamba: Linear-time sequence modeling with selective state spaces | COLM 2024 record and author abstract. The original preprint appeared in 2023. |
| 13 | [Qiang et al. (2024)](https://arxiv.org/html/2406.10098v1) · ECGMamba: Towards efficient ECG classification with BiSSM | Preprint, Section IV-B. The dataset section describes 12-lead recording inputs. |
| 14 | [Jiang et al. (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12599890/) · ECG-Mamba: Cardiac abnormality classification with non-uniform-mix augmentation on 12-lead ECGs | Open article and abstract. Non-Uniform-Mix applies MixUp to part of the training set. |
| 15 | [Ozturk & Cetintas (2026)](https://ieeexplore.ieee.org/document/11727958) · A computationally efficient CNN-Mamba architecture for patient-wise ECG arrhythmia classification | IEEE abstract. Four groups and reported scores confirmed. Exact hardware, leads and split list remain unverified. |
| 16 | [Park et al. (2026)](https://pubmed.ncbi.nlm.nih.gov/42880319/) · Patient and database shift in lightweight ECG arrhythmia classification: A controlled evaluation of noise, quantization, and embedded inference | Abstract. Four-class INT8 results are from MIT-BIH DS2. The ESP32 measurement covers only the classifier. |
| 17 | [Moody & Mark (1999)](https://physionet.org/content/nstdb/1.0.0/) · MIT-BIH Noise Stress Test Database | Database description and DOI. Three noise records are documented. Planned for Phase 2. |
| 18 | [Moody et al. (1984)](https://physionet.org/content/nstdb/1.0.0/#references) · A noise stress test for arrhythmia detectors | PhysioNet’s original-publication citation links to the paper. The scan itself was unavailable. No detector score is used. |
