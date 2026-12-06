"""Rebuild the private Phase 1 supervisor package from published evidence and a local rehearsal ZIP."""

import argparse
from copy import deepcopy
from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path
import json
import os
import re
from subprocess import check_output
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from lxml import etree
from openpyxl import load_workbook
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Recovered repository checkout")
    parser.add_argument("--rehearsal", required=True, type=Path, help="Original verified private rehearsal ZIP")
    parser.add_argument("--revision", required=True, help="Verified SHA of the supplied source revision")
    parser.add_argument("--output", required=True, type=Path, help="Path for the new supervisor ZIP")
    parser.add_argument("--synopsis", type=Path, help="Optional local copy of the approved synopsis")
    return parser.parse_args()


def source_archive(checkout, revision):
    """Read only regular, published source files from the named Git revision."""
    git = ["git", "--literal-pathspecs", "-C", str(checkout)]
    commit = f"{revision}^{{commit}}"
    entries = check_output([*git, "ls-tree", "-r", "--full-tree", "-z", commit])
    extensions = {"docs": {".md", ".csv"}, "tests": {".py"}, "evidence": {".json", ".csv", ".png"}}
    private_directories = {"private", "review", "submission"}
    paths = []
    for entry in entries.split(b"\0")[:-1]:
        metadata, _, filename = entry.partition(b"\t")
        if metadata.split()[0] not in {b"100644", b"100755"}:
            continue
        path = Path(os.fsdecode(filename))
        if any(part.startswith(".") for part in path.parts):
            continue
        if private_directories.intersection(part.casefold() for part in path.parts[:-1]):
            continue
        if len(path.parts) == 1:
            permitted = (path.suffix == ".py" or path.name in {"README.md", "PROGRESS.md"}
                         or path.match("requirements*.txt"))
        else:
            permitted = path.suffix.lower() in extensions.get(path.parts[0], set())
        if permitted:
            paths.append(path.as_posix())
    if not paths:
        raise ValueError("The specified Git revision contains no Phase 1 source files")
    return check_output([*git, "archive", "--format=zip", commit, "--", *paths])


def main():
    args = parse_args()
    workspace = tempfile.TemporaryDirectory(prefix="ecg_supervisor_")
    root = Path(workspace.name)
    commit = args.revision.lower()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Revision must be a full Git commit SHA")
    pack = source_archive(args.source.resolve(strict=True), commit)
    source = root / "git_source"
    with ZipFile(BytesIO(pack)) as archive:
        archive.extractall(source)
    evidence = source / "evidence" / "model-comparison"
    reference = evidence / "validation.json"
    clean = json.loads(reference.read_text(encoding="utf-8"))
    noise = json.loads((evidence / "noise_validation.json").read_text(encoding="utf-8"))
    if len(noise["trials"]) != 60 or noise["reference_sha256"] != sha256(reference.read_bytes()).hexdigest():
        raise ValueError("The source needs the verified clean benchmark and 60 paired results")
    names = dict(cnn="CNN", mamba="Mamba-style SSM", transformer="Transformer", cnn_mamba="CNN–Mamba-style SSM")
    levels = noise["snr_db"]
    lookup = {(row["model"], row["snr_db"]): row["mean_macro_f1"] for row in noise["summary"]}
    clean_rows = [["Architecture", "Macro-F1", "Balanced acc.", "Parameters", "CPU p50 ms"]]
    noise_rows = [["Architecture", "Clean", *[f"{x:+d} dB" for x in levels]]]
    for model, display in names.items():
        res = clean["models"][model]
        clean_rows.append([display, f"{res['metrics']['macro_f1']:.4f}", f"{res['metrics']['balanced_accuracy']:.2%}",
                           f"{res['parameters']:,}", f"{res['median_ms']:.3f}"])
        noise_rows.append([display, f"{res['metrics']['macro_f1']:.4f}", *[f"{lookup[model,x]:.4f}" for x in levels]])
    hybrid_clean = clean["models"]["cnn_mamba"]["metrics"]["macro_f1"]
    hybrid_zero = lookup["cnn_mamba", 0]
    summary = (f"The hybrid scored {hybrid_clean:.4f} on clean development validation and "
               f"{hybrid_zero:.4f} at 0 dB. This is a single-training-seed comparison on six validation patients.")
    protocol = ("Four reference CPU architectures trained for three epochs under one protocol. "
                "The noise sweep used band-limited synthetic Gaussian noise after standardization. "
                "Three draws at each of five SNR levels were paired across the models. The held-out patients remain unscored.")

    download = args.rehearsal.resolve(strict=True)
    if sha256(download.read_bytes()).hexdigest() != "2b2b1cd437cbcf28d9a51f32bff5a9afbe1ee7652a702496afa8bfcea4e17bca":
        raise ValueError("Use the original verified ECG_Phase1_Dress_Rehearsal.zip")

    out = root / "supervisor_review"
    out.mkdir(exist_ok=True)
    def write(name, data):
        p = out / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    fonts = Path(os.environ["WINDIR"]) / "Fonts"
    pdfmetrics.registerFont(TTFont("TNR", str(fonts / "times.ttf")))
    pdfmetrics.registerFont(TTFont("TNRB", str(fonts / "timesbd.ttf")))
    def table_draw(pdf, rows, widths, y, x=90):
        table = Table(rows, colWidths=widths, repeatRows=1)
        table.setStyle(TableStyle([
            ("FONTNAME", (0,0), (-1,-1), "TNR"), ("FONTNAME", (0,0), (-1,0), "TNRB"),
            ("FONTSIZE", (0,0), (-1,-1), 10), ("BOTTOMPADDING", (0,0), (-1,-1), 6),
            ("TOPPADDING", (0,0), (-1,-1), 4), ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#E4EFF0")),
            ("LINEBELOW",(0,0),(-1,0),0.5,colors.HexColor("#758B92"))
        ]))
        _, h = table.wrap(sum(widths), 1000)
        table.drawOn(pdf,x,y-h)
        return y-h

    def add_paragraph(pdf, body, y, width=433, x=90, size=12):
        para = Paragraph(escape(body), ParagraphStyle("body", fontName="TNR",fontSize=size,leading=size*1.5))
        _, h=para.wrap(width, 1000)
        para.drawOn(pdf,x,y-h)
        return y-h

    with ZipFile(download) as original:
        for old, new in {
            "docs/ECG_Paper_Part_1.docx":"Papers/ECG_Paper_Part_1.docx",
            "docs/ECG_Literature_Inventory_Day1.xlsx":"Literature/ECG_Literature_Inventory.xlsx",
            "outputs/panel/record101.npz":"Demo/outputs/panel/record101.npz",
            "outputs/cnn/beat_cnn.pt":"Demo/outputs/cnn/beat_cnn.pt",
            "evidence/panel_demo.json":"Demo/evidence/panel_demo.json",
            "evidence/error-audit/record101-context.png":"Demo/evidence/record101-context.png",
        }.items():
            write(new,original.read(old))

        report = Document(BytesIO(original.read("report/ECG_Major_Project_Progress_Report.docx")))
        report.add_page_break()
        report.add_paragraph("Appendix A  Matched validation and robustness", "ECG Chapter Title")
        report.add_paragraph(protocol, "ECG Body")
        for title, rows in [("Table A.1 Matched clean development results",clean_rows),
                            ("Table A.2 Mean macro-F1 under paired synthetic noise",noise_rows)]:
            heading=report.add_paragraph(title, "ECG Body")
            for run in heading.runs:
                run.bold=True
                run.font.size=Pt(10)
            t=report.add_table(rows=0,cols=len(rows[0]))
            t.style="Table Grid"
            for row in rows:
                for cell, value in zip(t.add_row().cells,row,strict=True):
                    cell.text=value
                    for run in cell.paragraphs[0].runs:
                        run.font.name="Times New Roman"
                        run.font.size=Pt(10)
        report.add_paragraph(summary,"ECG Body")
        report.add_paragraph("Recorded artifacts, optimized-backend timing, external validation and final held-out scoring remain open.", "ECG Body")
        report_fn=out/"Report"/"ECG_Phase1_Progress_Report.docx"
        report_fn.parent.mkdir(exist_ok=True)
        report.save(report_fn)
        appendix=BytesIO()
        pdf=canvas.Canvas(appendix,pagesize=A4)
        pdf.setFont("TNRB",16)
        pdf.drawString(90,777,"Appendix A  Matched validation and robustness")
        y=add_paragraph(pdf,protocol,750)-25
        pdf.setFont("TNRB",11)
        pdf.drawString(90,y,"Table A.1  Matched clean development results")
        y=table_draw(pdf,clean_rows,[140,52,80,70,85],y-9)-30
        pdf.setFont("TNRB",11)
        pdf.drawString(90,y,"Table A.2  Mean macro-F1 under paired synthetic noise")
        y=table_draw(pdf,noise_rows,[140,50,46,46,46,46,52],y-9)-22
        y=add_paragraph(pdf,summary,y)-12
        add_paragraph(pdf,"Recorded artifacts, optimized-backend timing, external validation and final held-out scoring remain open.",y)
        older_report=PdfReader(BytesIO(original.read("report/ECG_Major_Project_Progress_Report.pdf")))
        pdf.setFont("TNR",10)
        pdf.drawString(90,31,f"{len(older_report.pages)+1} | Page")
        pdf.showPage()
        pdf.save()
        joined=PdfWriter()
        joined.append(older_report)
        joined.append(PdfReader(appendix))
        report_pdf=out/"Report"/"ECG_Phase1_Progress_Report.pdf"
        with report_pdf.open("wb") as f:
            joined.write(f)
        page=PdfReader(report_pdf).pages[-1].extract_text()
        assert "Matched validation and robustness" in page and f"{hybrid_zero:.4f}" in page

        paper=BytesIO(original.read("docs/ECG_Paper_Part_2.docx"))
        patched=out/"Papers"/"ECG_Paper_Part_2.docx"
        with ZipFile(paper) as inp:
            xml=etree.fromstring(inp.read("word/document.xml"))
            updates=0
            for paragraph in xml.xpath("//*[local-name()='p']"):
                nodes=paragraph.xpath(".//*[local-name()='t']")
                body="".join(n.text or "" for n in nodes)
                if body.startswith("The planned comparison will use"):
                    nodes[0].text=("The three-epoch development comparison used identical beats and training weights. "
                                   "The standalone sequence models project 27 eight-sample patches. "
                                   "The hybrid uses a CNN front end followed by 27 feature tokens and an unfused selective state block [6]. "
                                   "The final study will evaluate matched capacity and optimized execution.")
                elif body.startswith("For Phase 2 we propose"):
                    nodes[0].text=("The development robustness experiment added band-limited Gaussian noise after standardization "
                                   "at +24, +12, +6, 0 and −6 dB. RMS was defined per beat and lead. Three draws at each level "
                                   "were shared across all four models. Phase 2 will compare recorded artifact segments from NSTDB [10] "
                                   "and freeze the held-out protocol before scoring.")
                else:
                    continue
                for rest in nodes[1:]:
                    rest.text=""
                updates+=1
            assert updates == 2
            with ZipFile(patched,"w",ZIP_DEFLATED) as dst:
                for entry in inp.infolist():
                    payload=etree.tostring(xml,encoding="utf-8",xml_declaration=True) if entry.filename=="word/document.xml" else inp.read(entry.filename)
                    dst.writestr(deepcopy(entry),payload)
            with ZipFile(patched) as dst:
                assert dst.testzip() is None and dst.read("word/styles.xml")==inp.read("word/styles.xml")

        pres=Presentation(BytesIO(original.read("presentation/ECG_Phase1_Panel.pptx")))
        slide=pres.slides.add_slide(pres.slides[0].slide_layout)
        for placeholder in list(slide.placeholders):
            element=placeholder._element
            element.getparent().remove(element)
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb=RGBColor.from_string("F5F8F7")
        for i,(line,size) in enumerate([
            ("Development validation and paired noise",34),
            ("Three epochs on one patient-disjoint development split",22),
            (" · ".join(f"{names[k]} {clean['models'][k]['metrics']['macro_f1']:.4f}" for k in names),18),
            (f"CNN–Mamba-style SSM at 0 dB: {hybrid_zero:.4f} macro-F1",23),
            ("60 synthetic-noise trials. Final held-out scoring remains open.",20),
        ]):
            box=slide.shapes.add_textbox(Inches(.65), Inches(.6+i*1.11), pres.slide_width-Inches(1.3), Inches(.9))
            frame=box.text_frame
            frame.word_wrap=True
            frame.text=line
            for run in frame.paragraphs[0].runs:
                run.font.name="Aptos"
                run.font.size=Pt(size)
                run.font.color.rgb=RGBColor.from_string("173A45")
        slide.notes_slide.notes_text_frame.text=protocol+" "+summary
        ppt=out/"Presentation"/"ECG_Phase1_Panel.pptx"
        ppt.parent.mkdir(exist_ok=True)
        pres.save(ppt)
        assert len(Presentation(ppt).slides)==13
        older_slides=PdfReader(BytesIO(original.read("presentation/ECG_Phase1_Panel_Backup.pdf")))
        buffer=BytesIO()
        dims=tuple(float(v) for v in (older_slides.pages[-1].mediabox.width,older_slides.pages[-1].mediabox.height))
        backup=canvas.Canvas(buffer,pagesize=dims)
        backup.setFillColor(colors.HexColor("#F5F8F7"))
        backup.rect(0,0,*dims,fill=1,stroke=0)
        backup.setFillColor(colors.HexColor("#173A45"))
        backup.setFont("TNRB",26)
        backup.drawString(50,dims[1]-58,"Development validation and paired noise")
        y=add_paragraph(backup,protocol,dims[1]-94,width=dims[0]-110,x=50,size=16)-20
        y=table_draw(backup,noise_rows,[160,70,65,65,65,65,65],y,x=50)-22
        add_paragraph(backup,summary,y,width=dims[0]-110,x=50,size=15)
        backup.showPage()
        backup.save()
        writer=PdfWriter()
        writer.append(older_slides)
        writer.append(PdfReader(buffer))
        with (out/"Presentation"/"ECG_Phase1_Panel_Backup.pdf").open("wb") as f:
            writer.write(f)
        assert len(PdfReader(out/"Presentation"/"ECG_Phase1_Panel_Backup.pdf").pages)==13

    for name in ["panel_demo.py","train_cnn.py","audit_mitbih.py","split_mitbih.py","majority_baseline.py",
                 "requirements-cnn.txt","requirements-preprocess.txt","requirements-audit.txt","requirements.txt"]:
        write("Demo/"+name,(source/name).read_bytes())
    write("Demo/evidence/error-audit/replay.json",(source/"evidence/error-audit/replay.json").read_bytes())
    for name in ["model-comparison/validation.json","model-comparison/noise_validation.json",
                 "split/protocol.json", "split/mitbih_v1.csv", "split/support.csv",
                 "audit/records.csv", "audit/symbols.csv"]:
        write("Evidence/"+name,(source/"evidence"/name).read_bytes())
    write("Evidence/Synopsis_Alignment.md",(source/"docs/phase1-alignment-review.md").read_bytes())
    write("Evidence/verify_phase1_evidence.py",
          (source/"verify_phase1_evidence.py").read_text(encoding="utf-8").replace(
              'Path(__file__).resolve().parent / "evidence"','Path(__file__).resolve().parent').encode())
    book=load_workbook(out/"Literature/ECG_Literature_Inventory.xlsx")
    assert book.sheetnames==["Papers","Synopsis audit"]
    write("OPEN_FIRST.md",(
      "# Phase 1 supervisor review\n\n"
      "Open the report PDF and read Appendix A before interpreting the earlier CNN-only pages. "
      "The PowerPoint and its PDF backup include the matched validation and noise results on slide 13.\n\n"
      f"**Verified technical commit** `{commit}`.\n\n"
      "The original five-epoch CNN and matched three-epoch comparison are separate runs. "
      "The regenerated matched checkpoints reproduced every published clean confusion entry. "
      "The paired synthetic-noise results were measured anew and use the same frozen validation split.\n\n"
      "Run `python Evidence/verify_phase1_evidence.py` to audit the metrics. "
      "From `Demo`, install `requirements-cnn.txt` before running `python panel_demo.py`.\n\n"
      "The panel is scheduled for 11 December 2026 from 9:00 a.m. IST. "
      "Supervisor approval, signatures, binding and team rehearsal remain pending.\n"
    ).encode())
    write("Source/ECG_Phase1_Source.zip", pack)
    write("Source/VERIFIED_COMMIT.txt",(commit+"\nhttps://github.com/AdityaChhimwal/ecg_arrhythmia_ssm\n").encode())
    if args.synopsis:
        synopsis = args.synopsis.resolve(strict=True)
        if len(PdfReader(synopsis).pages) != 21:
            raise ValueError("The approved synopsis must contain 21 pages")
        write("Evidence/Official_Project_Synopsis.pdf",synopsis.read_bytes())
    files=sorted(p for p in out.rglob("*") if p.is_file() and p.name!="FILE_CHECKSUMS.sha256")
    manifest=write("FILE_CHECKSUMS.sha256","".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}\n" for p in files).encode())
    archive = args.output.resolve()
    with ZipFile(archive, "x", ZIP_DEFLATED) as target:
        for p in [*files,manifest]:
            target.write(p,p.relative_to(out).as_posix())
    with ZipFile(archive) as check:
        assert check.testzip() is None
        for line in check.read("FILE_CHECKSUMS.sha256").decode().splitlines():
            checksum,name=line.split("  ",1)
            assert sha256(check.read(name)).hexdigest()==checksum
    print(archive)
    print(f"{len(files)} verified members, SHA-256 {sha256(archive.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
