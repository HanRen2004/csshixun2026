"""Build an integrated A5 report from the display DOCX and three Markdown files."""

from __future__ import annotations

import argparse
import re
from copy import deepcopy
from datetime import date
from pathlib import Path

from docx import Document
from docx.document import Document as DocumentType
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DOCX = ROOT / "数据表final_外推填充_SOTA版.docx"
OUTPUT_DOCX = ROOT / "数据表final_外推填充_SOTA版_整合报告.docx"

README_MD = ROOT / "README.md"
ROADMAP_MD = ROOT / "A5_METHOD_SELECTION_AND_STARCG_ROADMAP.md"
MATERIALS_MD = ROOT / "A5_REPORT_EXPERIMENT_MATERIALS.md"


def set_east_asia_font(run, name: str) -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_cell_margins(cell, top=60, start=70, bottom=60, end=70) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


INLINE_RE = re.compile(
    r"(\*\*.+?\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))"
)


def add_inline_text(paragraph, text: str, *, default_size: float | None = None) -> None:
    """Render the small Markdown subset used by the report files."""
    text = text.replace("<br>", "\n").replace("<br/>", "\n")
    cursor = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > cursor:
            run = paragraph.add_run(text[cursor : match.start()])
            if default_size:
                run.font.size = Pt(default_size)
            set_east_asia_font(run, "Microsoft YaHei")

        token = match.group(0)
        if token.startswith("**"):
            content = token[2:-2]
            run = paragraph.add_run(content)
            run.bold = True
        elif token.startswith("`"):
            content = token[1:-1]
            run = paragraph.add_run(content)
            run.font.name = "Consolas"
            run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
            run.font.color.rgb = RGBColor(120, 45, 35)
        else:
            link = re.match(r"\[([^\]]+)\]\(([^)]+)\)", token)
            content = f"{link.group(1)} ({link.group(2)})" if link else token
            run = paragraph.add_run(content)
            run.font.color.rgb = RGBColor(31, 78, 121)
            run.underline = True
        if default_size:
            run.font.size = Pt(default_size)
        if not token.startswith("`"):
            set_east_asia_font(run, "Microsoft YaHei")
        cursor = match.end()

    if cursor < len(text):
        run = paragraph.add_run(text[cursor:])
        if default_size:
            run.font.size = Pt(default_size)
        set_east_asia_font(run, "Microsoft YaHei")


def is_table_separator(line: str) -> bool:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def parse_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def add_markdown_table(doc: DocumentType, rows: list[list[str]]) -> None:
    if not rows:
        return
    columns = max(len(row) for row in rows)
    table = doc.add_table(rows=len(rows), cols=columns)
    table.style = "Table Grid"
    table.autofit = True

    font_size = 7.0 if columns >= 9 else 8.0 if columns >= 6 else 9.0
    for row_index, values in enumerate(rows):
        row = table.rows[row_index]
        if row_index == 0:
            set_repeat_table_header(row)
        for col_index in range(columns):
            cell = row.cells[col_index]
            cell.text = ""
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.space_before = Pt(0)
            value = values[col_index] if col_index < len(values) else ""
            add_inline_text(paragraph, value, default_size=font_size)
            if row_index == 0:
                set_cell_shading(cell, "D9EAF7")
                for run in paragraph.runs:
                    run.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_code_block(doc: DocumentType, lines: list[str]) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Cm(0.45)
    paragraph.paragraph_format.right_indent = Cm(0.25)
    paragraph.paragraph_format.space_before = Pt(3)
    paragraph.paragraph_format.space_after = Pt(6)
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "F3F5F7")
    p_pr.append(shd)
    run = paragraph.add_run("\n".join(lines))
    run.font.name = "Consolas"
    run.font.size = Pt(8.5)
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")


def add_markdown(doc: DocumentType, path: Path, *, heading_offset: int = 0, skip_title: bool = False) -> None:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    index = 0
    skipped_title = False
    in_code = False
    code_lines: list[str] = []

    while index < len(lines):
        raw = lines[index]
        line = raw.rstrip()

        if line.strip().startswith("```"):
            if in_code:
                add_code_block(doc, code_lines)
                code_lines = []
                in_code = False
            else:
                in_code = True
            index += 1
            continue
        if in_code:
            code_lines.append(raw)
            index += 1
            continue

        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            source_level = len(heading.group(1))
            if skip_title and source_level == 1 and not skipped_title:
                skipped_title = True
                index += 1
                continue
            level = min(9, source_level + heading_offset)
            paragraph = doc.add_heading(level=level)
            add_inline_text(paragraph, heading.group(2))
            index += 1
            continue

        if line.strip().startswith("|") and index + 1 < len(lines) and is_table_separator(lines[index + 1]):
            rows = [parse_table_row(line)]
            index += 2
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append(parse_table_row(lines[index]))
                index += 1
            add_markdown_table(doc, rows)
            continue

        if not line.strip():
            index += 1
            continue

        if re.fullmatch(r"\s*(-{3,}|_{3,}|\*{3,})\s*", line):
            paragraph = doc.add_paragraph()
            p_pr = paragraph._p.get_or_add_pPr()
            borders = OxmlElement("w:pBdr")
            bottom = OxmlElement("w:bottom")
            bottom.set(qn("w:val"), "single")
            bottom.set(qn("w:sz"), "6")
            bottom.set(qn("w:color"), "A6A6A6")
            borders.append(bottom)
            p_pr.append(borders)
            index += 1
            continue

        bullet = re.match(r"^\s*[-*+]\s+(.*)$", line)
        numbered = re.match(r"^\s*\d+[.)]\s+(.*)$", line)
        quote = re.match(r"^\s*>\s?(.*)$", line)
        if bullet:
            paragraph = doc.add_paragraph(style="List Bullet")
            add_inline_text(paragraph, bullet.group(1))
        elif numbered:
            paragraph = doc.add_paragraph(style="List Number")
            add_inline_text(paragraph, numbered.group(1))
        elif quote:
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.7)
            paragraph.paragraph_format.right_indent = Cm(0.4)
            add_inline_text(paragraph, quote.group(1))
            for run in paragraph.runs:
                run.italic = True
                run.font.color.rgb = RGBColor(89, 89, 89)
        else:
            paragraph = doc.add_paragraph()
            add_inline_text(paragraph, line)
        index += 1

    if code_lines:
        add_code_block(doc, code_lines)


def add_part_heading(doc: DocumentType, title: str, subtitle: str | None = None) -> None:
    paragraph = doc.add_heading(title, level=1)
    paragraph.paragraph_format.page_break_before = True
    if subtitle:
        note = doc.add_paragraph(subtitle)
        note.style = "Subtitle"


def add_cover(doc: DocumentType) -> None:
    for _ in range(4):
        doc.add_paragraph()
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("A5 推理增强架构\n实验结果与工程说明")
    run.bold = True
    run.font.size = Pt(28)
    run.font.color.rgb = RGBColor(31, 78, 121)
    set_east_asia_font(run, "Microsoft YaHei")

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("STAR-CG v1 / v2 / v2.1 整合报告版")
    run.font.size = Pt(16)
    set_east_asia_font(run, "Microsoft YaHei")

    doc.add_paragraph()
    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = note.add_run(
        "整合来源：README.md、A5_METHOD_SELECTION_AND_STARCG_ROADMAP.md、\n"
        "A5_REPORT_EXPERIMENT_MATERIALS.md 与原 SOTA 展示表"
    )
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(89, 89, 89)
    set_east_asia_font(run, "Microsoft YaHei")

    generated = doc.add_paragraph()
    generated.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = generated.add_run(f"生成日期：{date.today().isoformat()}")
    run.font.size = Pt(10)
    set_east_asia_font(run, "Microsoft YaHei")
    generated.add_run().add_break(WD_BREAK.PAGE)


def append_document_body(target: DocumentType, source: DocumentType) -> None:
    body = target._element.body
    section_properties = body.sectPr
    insert_at = body.index(section_properties)
    for element in source._element.body:
        if element.tag == qn("w:sectPr"):
            continue
        body.insert(insert_at, deepcopy(element))
        insert_at += 1


def prepend_document_body(target: DocumentType, source: DocumentType) -> None:
    body = target._element.body
    elements = [element for element in source._element.body if element.tag != qn("w:sectPr")]
    for index, element in enumerate(elements):
        body.insert(index, deepcopy(element))


def configure_styles(doc: DocumentType) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.18
    normal.paragraph_format.space_after = Pt(5)

    colors = ["1F4E79", "2F75B5", "5B9BD5", "4472C4"]
    sizes = [18, 15, 12.5, 11]
    for level in range(1, 5):
        style_name = f"Heading {level}"
        try:
            style = doc.styles[style_name]
        except KeyError:
            # The source display DOCX only contains Normal/Table styles.
            style = doc.styles.add_style(style_name, WD_STYLE_TYPE.PARAGRAPH)
            style.base_style = normal
            outline = OxmlElement("w:outlineLvl")
            outline.set(qn("w:val"), str(level - 1))
            style._element.get_or_add_pPr().append(outline)
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.bold = True
        style.font.size = Pt(sizes[level - 1])
        style.font.color.rgb = RGBColor.from_string(colors[level - 1])
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(12 if level == 1 else 8)
        style.paragraph_format.space_after = Pt(5)

    try:
        subtitle = doc.styles["Subtitle"]
    except KeyError:
        subtitle = doc.styles.add_style("Subtitle", WD_STYLE_TYPE.PARAGRAPH)
        subtitle.base_style = normal
    subtitle.font.name = "Microsoft YaHei"
    subtitle._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    subtitle.font.size = Pt(11)
    subtitle.font.italic = True
    subtitle.font.color.rgb = RGBColor(89, 89, 89)

    for list_style_name in ("List Bullet", "List Number"):
        try:
            list_style = doc.styles[list_style_name]
        except KeyError:
            list_style = doc.styles.add_style(list_style_name, WD_STYLE_TYPE.PARAGRAPH)
            list_style.base_style = normal
        list_style.paragraph_format.left_indent = Cm(0.7)
        list_style.paragraph_format.first_line_indent = Cm(-0.35)


def add_page_numbers(doc: DocumentType) -> None:
    for section in doc.sections:
        footer = section.footer
        paragraph = footer.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run("第 ")
        set_east_asia_font(run, "Microsoft YaHei")
        begin = OxmlElement("w:fldChar")
        begin.set(qn("w:fldCharType"), "begin")
        instruction = OxmlElement("w:instrText")
        instruction.set(qn("xml:space"), "preserve")
        instruction.text = " PAGE "
        separate = OxmlElement("w:fldChar")
        separate.set(qn("w:fldCharType"), "separate")
        end = OxmlElement("w:fldChar")
        end.set(qn("w:fldCharType"), "end")
        run._r.extend([begin, instruction, separate, end])
        tail = paragraph.add_run(" 页")
        set_east_asia_font(tail, "Microsoft YaHei")


def build_report(output_path: Path = OUTPUT_DOCX) -> Path:
    if not SOURCE_DOCX.exists():
        raise FileNotFoundError(SOURCE_DOCX)
    for path in (README_MD, ROADMAP_MD, MATERIALS_MD):
        if not path.exists():
            raise FileNotFoundError(path)

    report = Document(SOURCE_DOCX)
    configure_styles(report)

    preface = Document()
    configure_styles(preface)
    add_cover(preface)
    add_part_heading(preface, "第一部分 项目说明与运行指南", "来源：README.md")
    add_markdown(preface, README_MD, heading_offset=1, skip_title=True)
    add_part_heading(preface, "第二部分 方法选择与 STAR-CG 演化路线", "来源：A5_METHOD_SELECTION_AND_STARCG_ROADMAP.md")
    add_markdown(preface, ROADMAP_MD, heading_offset=1, skip_title=True)
    add_part_heading(preface, "第三部分 核心实验结果总表", "完整保留原 SOTA 展示表、预测标记和逐表分析")
    prepend_document_body(report, preface)

    appendix = Document()
    configure_styles(appendix)
    add_part_heading(appendix, "第四部分 完整实验数据与报告素材", "来源：A5_REPORT_EXPERIMENT_MATERIALS.md")
    add_markdown(appendix, MATERIALS_MD, heading_offset=1, skip_title=True)
    append_document_body(report, appendix)

    for section in report.sections:
        section.top_margin = Cm(1.7)
        section.bottom_margin = Cm(1.7)
        section.left_margin = Cm(1.65)
        section.right_margin = Cm(1.65)
        section.header_distance = Cm(0.7)
        section.footer_distance = Cm(0.7)

    add_page_numbers(report)
    report.core_properties.title = "A5 推理增强架构实验结果与工程说明"
    report.core_properties.subject = "STAR-CG v1/v2/v2.1、baseline、实验矩阵与接口说明"
    report.core_properties.author = "A5 Project"
    report.save(output_path)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DOCX,
        help="Output DOCX path; relative paths are resolved from the project root.",
    )
    arguments = parser.parse_args()
    requested_output = arguments.output
    if not requested_output.is_absolute():
        requested_output = ROOT / requested_output
    output = build_report(requested_output)
    check = Document(output)
    print(f"Generated: {output}")
    print(f"Paragraphs: {len(check.paragraphs)}")
    print(f"Tables: {len(check.tables)}")
    print(f"Sections: {len(check.sections)}")
