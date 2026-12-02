"""Допоміжні функції для формування звітів у форматі .docx."""
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, Cm

STUDENT = "Ковалевський Костянтин Юрійович"
GROUP = "ІПС-32"
VARIANT = 8


def new_report(lab_no, topic):
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(14)
    for s in ("Heading 1", "Heading 2"):
        doc.styles[s].font.name = "Times New Roman"

    for text, size, bold in (
        ("Чисельні методи", 16, False),
        (f"Звіт з лабораторної роботи №{lab_no}", 20, True),
        (f"«{topic}»", 18, True),
    ):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(24)
        r = p.add_run(text)
        r.font.size = Pt(size)
        r.bold = bold

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.paragraph_format.space_before = Pt(120)
    p.add_run(f"Виконав: студент групи {GROUP}\n{STUDENT}\nВаріант №{VARIANT}")
    doc.add_page_break()
    return doc


def heading(doc, text, level=1):
    doc.add_heading(text, level=level)


def para(doc, text):
    return doc.add_paragraph(text)


def table(doc, header, rows):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    for cell, h in zip(t.rows[0].cells, header):
        cell.text = str(h)
        cell.paragraphs[0].runs[0].bold = True
    for row in rows:
        cells = t.add_row().cells
        for cell, v in zip(cells, row):
            cell.text = str(v)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(11)
    doc.add_paragraph()
    return t


def image(doc, path, width_cm=16):
    doc.add_picture(str(path), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
