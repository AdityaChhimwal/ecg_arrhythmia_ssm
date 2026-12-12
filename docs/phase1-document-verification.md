# Phase 1 document verification

| Supplied requirement | December panel copy |
|---|---|
| College report template, pages 1–4 | Title and team, supervisor certificate, student declaration and contents. The cover reads December 2026. Abstract and all seven named chapters precede the numbered references. |
| Report preparation guidelines, items 1–4 | A4, 1.25-inch left and 1-inch right margins, 0.75-inch top and bottom margins. Body style is Times New Roman, 12 pt, justified with 1.5 spacing. Chapter number is 16 pt bold, title 18 pt bold and section heading 14 pt bold. |
| Guidelines, items 5–7 | Figures and tables have chapter-wise 10 pt bold captions. The report has no displayed numbered equations. References use square brackets in order of first appearance. The report and both manuscripts have citation-free introductions. |
| Report proof | The 18-page progress report uses §3.4 for the five expected outcomes. Tables 5.1–5.3 describe the five-epoch CNN pilot. Tables 5.4–5.5 compare the four models trained for three epochs. Tables 5.6–5.7 give missed beats and paired error statistics. Section 5.8 reports the first clean control. Tables 5.8 and 5.9 present the complete two-seed comparison. Chapter 6 describes the secondary 1D ResNet and optional validation viewer. Chapter 7 discusses seed sensitivity. The final page contains 11 references. |
| A4 conference template | Part 1 contains Introduction and Literature Survey. Part 2 retains both and adds Methodology. The two-page and three-page proofs use the supplied author layout, a two-column body and 13 references each. Author-approved email or ORCID entries remain open. The closest IEEE article byline is verified and corrected in the manuscript sources. |
| Panel presentation | The PDF mirrors the 14-slide PowerPoint. Slide 6 traces the record-101 error, slides 7–8 report the five-epoch pilot, and slides 9–10 report the matched three-epoch study. All slides have speaker notes in the editable deck. |
| Submission | Print the report single-sided on A4 bond paper, collect signatures and spiral-bind it. The speaking notes specify a rehearsal budget. Record the actual time after the team presents together. |

The 19-page supervisor review and the 16- and 17-page progress reports are earlier editions. The current progress report keeps the original seven chapters. [Class metrics and confusion matrices](development-comparison.md#supervisor-error-and-confidence-questions) and the [beat-level file](../evidence/error-audit/zero_db_new_errors.csv.gz) provide the full supporting detail. The slides cover the original comparison. Use the [separate control results](noise-training-followup.md) for questions about longer training.

The historical [recovery builder](../tools/build_supervisor_review.py) rebuilds the earlier appendix-based supervisor copy from the original rehearsal archive. The December panel edition integrates the measured comparison into the report and speaking slides.

## Reference checks

Checked on 12 December 2026. Numbers in the first column refer to the 18-page report. Both manuscripts add Acharya and Jiang, so their numbering differs. The [literature inventory](literature.csv) records earlier reading and limits for each study.

| Report | Papers | Source and extent of the check |
|---|---|---|
| 1, 2 | 1, 2 | [MIT-BIH v1.0.0](https://physionet.org/content/mitdb/1.0.0/) and [Moody and Mark](https://doi.org/10.1109/51.932724). Indexed PhysioNet records corroborate the dataset DOI and the 2001 article in volume 20(3), pages 45–50. The dataset's 2005 citation year also appears in independent bibliographies. The full database page did not render during this check. |
| 3 | 3 | [Pollard et al.](https://pubmed.ncbi.nlm.nih.gov/42841059/). PubMed confirms the 2026 Nature Health platform citation, volume 1, pages 792–795. |
| 4 | 4 | [de Chazal et al.](https://pubmed.ncbi.nlm.nih.gov/15248536/). The abstract confirms 44 nonpacemaker recordings, 75.9% SVEB sensitivity and 38.5% positive predictivity. Table numbers follow the earlier full-text review. |
| 5 | 6 | [Li et al.](https://pubmed.ncbi.nlm.nih.gov/31812617/). PubMed confirms the two-lead 31-layer residual CNN, authors, DOI and 2020 journal issue. The 2019 date refers to online publication. Exact lead names, patient assignments and timing conditions remain unverified. |
| 6 | 7 | [Zhou and Wang](https://pmc.ncbi.nlm.nih.gov/articles/PMC10933543/). The open article separates intra-patient and inter-patient protocols. Table 10 reports class-specific scores for EXP2. They cannot be read as a five-class macro-F1. |
| 7 | 8 | [Gu and Dao](https://openreview.net/forum?id=tEYskw1VY2). The COLM 2024 record and [arXiv abstract](https://arxiv.org/abs/2312.00752) support the input-dependent state space description. Speed on our 216-sample windows requires local timing. |
| 8 | 9 | [Qiang et al., version 1](https://arxiv.org/html/2406.10098v1). Section IV-B describes recording-level inputs, including 12-lead CPSC2018 recordings. |
| 9 | 11 | [Ozturk and Cetintas](https://ieeexplore.ieee.org/document/11727958). IEEE confirms the byline, IDAP 2026 DOI and abstract. On 101,315 beats in four groups, CNN-Mamba reached 85.91% accuracy and 0.3718 macro-F1, and CNN-BiLSTM reached 87.84% and 0.4320. The reported speedup uses their CNN as the baseline. The full methods, patient list and measurement hardware remain unverified. |
| 10, 11 | 12, 13 | [Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/). Indexed PhysioNet entries identify Moody and Mark, the 1999 release and the original Moody, Muldrow and Mark detector study. The live database text and original 1984 proceedings scan could not be independently inspected. Volume and pagination follow the existing bibliography. Phase 1 used synthetic noise. |
| — | 5, 10 | [Acharya et al.](https://pubmed.ncbi.nlm.nih.gov/28869899/) and [Jiang et al.](https://pubmed.ncbi.nlm.nih.gov/41220791/). PubMed confirms the manuscript citations, including titles, dates, volumes, page ranges and DOIs. The method descriptions draw on the earlier literature review. |
