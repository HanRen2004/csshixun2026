"""Build a standalone DOCX containing conclusions from the four A5 result tables."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from build_a5_integrated_report_docx import (
    add_markdown,
    add_page_numbers,
    configure_styles,
    set_east_asia_font,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE_MD = ROOT / "A5_FOUR_TABLES_CONCLUSIONS.md"
OUTPUT_DOCX = ROOT / "A5四表实验结论汇总.docx"


def build() -> Path:
    doc = Document()
    configure_styles(doc)

    for section in doc.sections:
        section.top_margin = Cm(1.8)
        section.bottom_margin = Cm(1.7)
        section.left_margin = Cm(1.8)
        section.right_margin = Cm(1.8)
        section.header_distance = Cm(0.7)
        section.footer_distance = Cm(0.7)

    for _ in range(4):
        doc.add_paragraph()
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("A5 四表实验结论汇总")
    run.bold = True
    run.font.size = Pt(28)
    run.font.color.rgb = RGBColor(31, 78, 121)
    set_east_asia_font(run, "Microsoft YaHei")

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("IID、OOD、模型-方法矩阵与消融实验")
    run.font.size = Pt(15)
    set_east_asia_font(run, "Microsoft YaHei")

    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = note.add_run("包含已验证结论、预测性结论、成本分析与可信边界")
    run.font.size = Pt(10.5)
    run.font.color.rgb = RGBColor(89, 89, 89)
    set_east_asia_font(run, "Microsoft YaHei")

    generated = doc.add_paragraph()
    generated.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = generated.add_run(f"生成日期：{date.today().isoformat()}")
    run.font.size = Pt(10)
    set_east_asia_font(run, "Microsoft YaHei")
    generated.add_run().add_break(WD_BREAK.PAGE)

    add_markdown(doc, SOURCE_MD, skip_title=True)
    add_page_numbers(doc)

    doc.core_properties.title = "A5 四表实验结论汇总"
    doc.core_properties.subject = "IID、OOD、模型矩阵与消融实验分析"
    doc.core_properties.author = "A5 Project"
    doc.save(OUTPUT_DOCX)
    return OUTPUT_DOCX


if __name__ == "__main__":
    output = build()
    check = Document(output)
    print(f"Generated: {output}")
    print(f"Paragraphs: {len(check.paragraphs)}")
    print(f"Tables: {len(check.tables)}")
