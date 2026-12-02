# Phase 1 document verification

This record covers the supplied college report template and formatting guidelines, the supplied A4 conference paper template, the project evidence and the presentation checklist in the project brief.

| Deliverable | Verified | Open before final submission |
|---|---|---|
| Paper Parts 1 and 2 | A4 template styles, numbering, font table and settings are byte-identical to the supplied template. Both use three author columns and two body columns. Part 2 retains the Part 1 introduction and review and adds Methodology. Ten references match numbered first-use order. Both drafts distinguish record-based folds from patient grouping. | The template specifies an email or ORCID line for each author. Use approved identifiers in the private submission copy. Confirm author metadata for C01 from the publisher before bibliographic submission. |
| Literature inventory | 22 stable paper IDs in chronological order. Each workbook tab matches its CSV cell by cell. F03 now locates the pooled results in Table VII(a) and records the 201/202 concern. C02 now records the N/L/R/A/V output space, the beat split, and the 5,001 versus 5,000 denominator discrepancy in Tables 5 and 6. | The Excel inventory is an evidence record. Individual cells identify which details still need a full text, an exact table or author clarification. |
| Major Project Progress Report | 15-page A4 proof. Margins 1.25 in left, 1 in right and 0.75 in top/bottom. Times New Roman 12 pt justified body with 1.5 line spacing. Chapter number 16 pt bold, chapter title 18 pt bold, section heading 14 pt bold and figure/table captions 10 pt bold. All contents destinations, required sections and eight first-use citations checked. | November 2026 is retained from the supplied cover. Supervisor cover-date confirmation and the required signatures and spiral binding remain. |
| Panel deck | Ten speaking slides plus two viva backups. All twelve have notes. IDs and title match the synopsis cover. Split counts, metrics and rare-class entries trace to versioned evidence. | Rehearse as a team and adjust the 7:40 script if the college announces a shorter slot. A separate slide master was not among the supplied materials. |

## Sources for the revised literature claims

- Published F03 article, Table VI and Table VII(a), and the commonly reproduced DS1/DS2 record list. The latter puts 201 and 202 on opposite sides, and PhysioNet identifies them as the same person. The conference drafts refer directly to the distinction between recording and patient IDs. [Original IEEE PDF at TARA](https://www.tara.tcd.ie/items/ddf100f9-52e5-4772-b993-18eb190541a0) · [Record-list cross-check](https://doi.org/10.1007/s42600-026-00485-z) · [PhysioNet](https://physionet.org/content/mitdb/1.0.0/)
- Published C02 article, §2.1 and Tables 5–7. Table 6 gives the hybrid matrix and Table 7 gives per-class metrics. The cited numbers describe that article's task and beat-level partition. [Publisher PDF at PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13388907/pdf/)
- C01 publisher abstract, the closest identified CNN–Mamba paper. The authors report a patient-wise four-group MIT-BIH comparison. Full text, byline, exact label names, leads, record list and hardware remain open. [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11727958/)

## Rebuild the private supervisor package

The latest appendix and added review slide use the matched three-epoch CPU validation comparison and the 60 paired synthetic-noise results. The authorized base input is the original `ECG_Phase1_Dress_Rehearsal.zip` with SHA-256 `2b2b1cd437cbcf28d9a51f32bff5a9afbe1ee7652a702496afa8bbfcea4e17bca`. Keep the archive and generated academic copies outside Git.

From a Windows checkout of the published revision, run:

```powershell
$rehearsal = Join-Path $env:USERPROFILE 'Downloads\ECG_Phase1_Dress_Rehearsal.zip'
$output = Join-Path $env:USERPROFILE 'Downloads\ECG_Phase1_Supervisor_Review_Recovered.zip'
$revision = (git rev-parse HEAD).Trim()
py -3.12 -m pip install python-docx openpyxl python-pptx pypdf reportlab
py -3.12 verify_phase1_evidence.py
py -3.12 tools/build_supervisor_review.py --source . --rehearsal $rehearsal --revision $revision --output $output
Get-FileHash -Algorithm SHA256 -LiteralPath $output
```

Use `--synopsis <path>` to include the approved 21-page synopsis. The builder reads the source and technical evidence directly from the specified Git revision. Local working-tree edits and untracked files are excluded. It verifies the manifest and writes a new private ZIP. Generate a new filename when an older review copy already exists. The review appendix updates the interpretation of the earlier CNN-only pages. Supervisor sign-off, signatures, binding and timed rehearsal still require confirmation.
