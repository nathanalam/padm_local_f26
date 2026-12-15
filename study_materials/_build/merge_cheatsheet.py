"""Build the four-page, US Letter final exam reference.

Run from any directory on macOS with ReportLab installed. The output defaults to the
tracked PDF beside this directory. Pass a path to stage a proof elsewhere.
"""

import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


from sheet_pages import PAGES


WIDTH, HEIGHT = letter
MARGIN = 15
GUTTER = 9
COLUMN = (WIDTH - 2 * MARGIN - GUTTER) / 2
BODY_TOP = HEIGHT - 64
BODY_BOTTOM = 28

INK = colors.HexColor("#1b252b")
ACCENT = colors.HexColor("#154758")
MUTED = colors.HexColor("#384e58")
LINE = colors.HexColor("#b8c8ca")
PALE = colors.HexColor("#edf3f3")
INDEX = ("Search & logic", "Planning & games", "Probability", "RL & learning")


def register_fonts():
    fonts = Path("/System/Library/Fonts/Supplemental")
    for name, filename in (
        ("Reference", "Arial Unicode.ttf"),
        ("ReferenceBold", "Arial Bold.ttf"),
        ("Symbols", "Arial Unicode.ttf"),
    ):
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    pdfmetrics.registerFontFamily(
        "Reference", normal="Reference", bold="ReferenceBold"
    )


def parse_column(source, size):
    styles = {
        "section": ParagraphStyle(
            "section", fontName="ReferenceBold", fontSize=9.3, leading=11.0,
            textColor=ACCENT,
        ),
        "glossary": ParagraphStyle(
            "glossary", fontName="Reference", fontSize=size - 0.15,
            leading=size + 1.05, textColor=MUTED,
        ),
        "recipe": ParagraphStyle(
            "recipe", fontName="Reference", fontSize=size, leading=size + 1.15,
            textColor=INK, alignment=TA_LEFT,
        ),
        "equation": ParagraphStyle(
            "equation", fontName="Symbols", fontSize=size, leading=size + 1.2,
            textColor=ACCENT,
        ),
    }
    padding = {
        "section": (0, 2.4, 0),
        "glossary": (3, 2.2, 2),
        "recipe": (0, 1.15, 0),
        "equation": (4, 0.45, 0),
    }
    y = BODY_TOP
    blocks = []
    for line in source.strip().splitlines():
        if line.startswith("# "):
            kind, value = "section", line[2:]
            if blocks:
                y -= 2.5
        elif line.startswith("@ "):
            kind, value = "glossary", "<b>Glossary</b> · " + line[2:]
        elif line.startswith("= "):
            kind, value = "equation", line[2:]
        else:
            kind = "recipe"
            heading, body = line.split(" | ", 1)
            value = f"<b>{heading}</b> · {body}"

        value = value.replace("<m>", '<font name="Symbols">')
        value = value.replace("</m>", "</font>")
        # ReportLab shifts subscripts by half an em by default, which is
        # too low for a dense reference and can collide with the next line.
        value = value.replace("<sub>", '<sub rise="17%" size="76%">')
        value = value.replace("<super>", '<super rise="32%" size="76%">')
        # Use the broad-coverage font for untagged arrows and bullets as well.
        value = re.sub(
            r"([→←⇒⇔∞])", r'<font name="Symbols">\1</font>', value
        )
        left, after, vertical = padding[kind]
        paragraph = Paragraph(value, styles[kind])
        _, height = paragraph.wrap(COLUMN - 2 * left, HEIGHT)
        blocks.append((kind, left, vertical, y, height, paragraph))
        y -= height + 2 * vertical + after
    return blocks, y


def draw_chrome(pdf, page, title):
    pdf.bookmarkPage(f"page-{page}")
    pdf.addOutlineEntry(title, f"page-{page}", 0)
    pdf.setFillColor(MUTED)
    pdf.setFont("ReferenceBold", 8)
    pdf.drawString(MARGIN, HEIGHT - 16, "16.410 / 6.4130  •  FINAL EXAM REFERENCE")
    pdf.drawRightString(WIDTH - MARGIN, HEIGHT - 16, f"{page} / {len(PAGES)}")
    pdf.setFillColor(INK)
    pdf.setFont("ReferenceBold", 12.4)
    pdf.drawString(MARGIN, HEIGHT - 32, title)

    tab_width = (WIDTH - 2 * MARGIN) / len(INDEX)
    for number, label in enumerate(INDEX, 1):
        x = MARGIN + (number - 1) * tab_width
        pdf.setFillColor(ACCENT if page == number else PALE)
        pdf.rect(x, HEIGHT - 50, tab_width - 2, 13, fill=1, stroke=0)
        pdf.setFillColor(colors.white if page == number else INK)
        pdf.setFont("ReferenceBold" if page == number else "Reference", 7.4)
        pdf.drawString(x + 5, HEIGHT - 46.2, f"{number}  {label}")
        pdf.linkRect("", f"page-{number}",
                     (x, HEIGHT - 50, x + tab_width - 2, HEIGHT - 37),
                     relative=0, thickness=0)

    pdf.setStrokeColor(LINE)
    pdf.setLineWidth(0.4)
    pdf.line(WIDTH / 2, BODY_TOP + 1, WIDTH / 2, BODY_BOTTOM - 1)
    pdf.line(MARGIN, 24, WIDTH - MARGIN, 24)
    pdf.setFillColor(MUTED)
    pdf.setFont("Symbols", 6.7)
    pdf.drawString(MARGIN, 13, "ln(ab)=ln a+ln b   ·   ln(a/b)=ln a−ln b   ·   ln(a^k)=k ln a   ·   log_b x = ln x / ln b   ·   ln 1 = 0   ·   compare a product by the sum of its logs")


def build(output):
    register_fonts()
    layouts = []
    for title, *columns in PAGES:
        # Give both columns on each page the same body size.
        for size in (8.6, 8.4, 8.2, 8.0, 7.8, 7.6, 7.4, 7.3, 7.2, 7.1, 7.0, 6.9):
            results = [parse_column(column, size) for column in columns]
            if all(bottom >= BODY_BOTTOM for _, bottom in results):
                break
        else:
            raise ValueError(f"Content exceeds the page: {title} {[bottom for _, bottom in results]}")
        layouts.append((title, results))
        print(f"{title} — {size:g} pt, column ends "
              + ", ".join(f"{bottom:.1f}" for _, bottom in results))

    pdf = canvas.Canvas(str(output), pagesize=letter, pageCompression=1)
    pdf.setTitle("Principles of Autonomy and Decision Making - Final Exam Reference")
    pdf.setSubject("Four-page final reference for 16.410 / 6.4130")
    for page, (title, results) in enumerate(layouts, 1):
        draw_chrome(pdf, page, title)
        for col, (blocks, _) in enumerate(results):
            x = MARGIN + col * (COLUMN + GUTTER)
            for kind, left, vertical, y, height, paragraph in blocks:
                if kind == "glossary":
                    pdf.setFillColor(PALE)
                    pdf.rect(x, y - height - 2 * vertical, COLUMN,
                             height + 2 * vertical, fill=1, stroke=0)
                paragraph.drawOn(pdf, x + left, y - height - vertical)
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[1] / "cheatsheet_final_full_course.pdf"
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
