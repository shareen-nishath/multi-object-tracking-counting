"""Convert technical write-up and embedded charts into a formatted 2-3 page DOCX report."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


def _set_cell_shading(cell, fill_hex: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def _add_formatted_runs(paragraph, text: str, base_size: float = 9.5) -> None:
    # Support **bold** and `code` inline markdown
    tokens = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = paragraph.add_run(tok[2:-2])
            r.bold = True
            r.font.size = Pt(base_size)
        elif tok.startswith("`") and tok.endswith("`"):
            r = paragraph.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(base_size - 0.5)
            r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
        else:
            r = paragraph.add_run(tok)
            r.font.size = Pt(base_size)


def markdown_to_docx(md_path: Path, out_docx: Path) -> None:
    doc = Document()

    # Compact margins so the report fits cleanly in 3 crisp pages
    for section in doc.sections:
        section.top_margin = Inches(0.55)
        section.bottom_margin = Inches(0.55)
        section.left_margin = Inches(0.65)
        section.right_margin = Inches(0.65)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(9.5)
    normal.paragraph_format.space_after = Pt(3.5)
    normal.paragraph_format.line_spacing = 1.12

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    in_code_block = False
    while i < len(lines):
        line = lines[i].rstrip()

        if line.strip().startswith("```"):
            in_code_block = not in_code_block
            i += 1
            continue
        if in_code_block:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(1.0)
            p.paragraph_format.left_indent = Inches(0.2)
            run = p.add_run(line)
            run.font.name = "Consolas"
            run.font.size = Pt(7.8)
            run.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
            i += 1
            continue

        if not line.strip():
            i += 1
            continue

        # Image line: ![caption](relative/path.png)
        img_match = re.match(r"^!\[(.*?)\]\((.*?)\)$", line.strip())
        if img_match:
            caption, rel = img_match.groups()
            img_path = (md_path.parent / rel).resolve()
            if img_path.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(1.5)
                p.add_run().add_picture(str(img_path), width=Inches(6.6))
                if caption:
                    cp = doc.add_paragraph()
                    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    cp.paragraph_format.space_after = Pt(4)
                    cr = cp.add_run(caption)
                    cr.italic = True
                    cr.font.size = Pt(8.2)
                    cr.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
            i += 1
            continue

        # Markdown table
        if line.strip().startswith("|") and i + 1 < len(lines) and "---" in lines[i + 1]:
            tbl_lines = [line]
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                tbl_lines.append(lines[j])
                j += 1
            headers = [c.strip() for c in tbl_lines[0].strip().strip("|").split("|")]
            table = doc.add_table(rows=1, cols=len(headers))
            table.style = "Table Grid"
            hdr_cells = table.rows[0].cells
            for idx, h in enumerate(headers):
                hdr_cells[idx].text = ""
                p = hdr_cells[idx].paragraphs[0]
                p.paragraph_format.space_after = Pt(1)
                r = p.add_run(h.replace("**", ""))
                r.bold = True
                r.font.size = Pt(8.3)
                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                _set_cell_shading(hdr_cells[idx], "1E3A8A")
            for row_idx, rline in enumerate(tbl_lines[1:]):
                vals = [c.strip() for c in rline.strip().strip("|").split("|")]
                row_cells = table.add_row().cells
                for idx, v in enumerate(vals[: len(headers)]):
                    row_cells[idx].text = ""
                    p = row_cells[idx].paragraphs[0]
                    p.paragraph_format.space_after = Pt(1)
                    _add_formatted_runs(p, v, base_size=8.2)
                    if row_idx % 2 == 1:
                        _set_cell_shading(row_cells[idx], "F1F5F9")
            spacer = doc.add_paragraph()
            spacer.paragraph_format.space_after = Pt(3)
            i = j
            continue

        if line.startswith("# "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(line[2:].strip())
            r.bold = True
            r.font.size = Pt(15.5)
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        elif line.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(7)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(line[3:].strip())
            r.bold = True
            r.font.size = Pt(11.5)
            r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
        elif line.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(1.5)
            r = p.add_run(line[4:].strip())
            r.bold = True
            r.font.size = Pt(10.0)
            r.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
        elif line.startswith("- ") or line.startswith("* "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(1.8)
            _add_formatted_runs(p, line[2:].strip(), base_size=9.2)
        elif line.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.space_after = Pt(3)
            _add_formatted_runs(p, line[2:].strip(), base_size=9.0)
            for run in p.runs:
                run.italic = True
                run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(3.0)
            _add_formatted_runs(p, line.strip(), base_size=9.3)

        i += 1

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    print(f"Saved DOCX report: {out_docx}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    markdown_to_docx(
        root / "docs" / "technical_writeup.md",
        root / "docs" / "Technical_Writeup.docx",
    )
