# Day 2 MIT-BIH dataset audit

WFDB 4.3.1 on Python 3.13.3 decoded the 48 waveforms and read their headers and reference annotations. The 144 source files matched the published SHA-256 manifest. The dataset has 47 distinct patients because records 201 and 202 belong to the same person. Both of those records are eligible in the strict lead cohort. [MIT-BIH v1.0.0](https://physionet.org/content/mitdb/1.0.0/), [recording directory](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm), [checksums](https://physionet.org/files/mitdb/1.0.0/SHA256SUMS.txt).

The 112,647 annotations reconcile to 109,460 usable mapped beats, 3,153 non-beat annotations and 34 mapped beats whose 216-sample window crosses a recording boundary. Each of the 48 records has two channels at 360 Hz. Only 40 have both MLII and V1. The record-100 teaching example uses MLII/V5.

| Group | All two-channel records (47 patients) | Strict MLII/V1 (39 patients) | Strict without classic pacemaker records (37 patients) |
|---|---:|---:|---:|
| N | 90,600 / 46 | 79,617 / 38 | 79,373 / 37 |
| S | 2,781 / 31 | 2,702 / 26 | 2,702 / 26 |
| V | 7,235 / 36 | 7,135 / 30 | 6,914 / 28 |
| F | 802 / 16 | 793 / 14 | 793 / 14 |
| Q | 8,042 / 9 | 3,895 / 7 | 15 / 5 |

Each cell gives usable beats / contributing patients. Candidate mapping under audit includes paced `/`, fusion of paced and normal `f`, and unclassifiable `Q` in group Q. Comment, rhythm-change, quality and other non-beat annotations are excluded. [WFDB annotation codes](https://physionet.org/static/lightwave/doc/annotations.html).

The strict cohort has 3,880 of its 3,895 Q beats in records 107 and 217. Dropping those two paced records reduces Q to 15 usable beats from five people. Use the strict MLII/V1 cohort with pacing retained as the proposed primary scope. Treat the paced-record exclusion as a distinct sensitivity question to review with the supervisor. Report Q by original symbol and contributing patient. A large aggregate Q count does not establish generalization to unclassifiable beats. The split and experiment scope are still to be frozen.

The [record table](../evidence/audit/records.csv) shows lead order, patient groups, waveform checks and total dispositions. The [symbol table](../evidence/audit/symbols.csv) gives the counts behind each inclusion or exclusion. The [class-support table](../evidence/audit/class_support.csv) records contributing patient IDs for all candidate cohorts. The files contain only derived metadata and counts.
