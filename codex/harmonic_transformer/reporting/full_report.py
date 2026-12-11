"""Typeset the full experiment report and embed the figure PDFs as vector pages."""
from html import escape
import os
from pathlib import Path
import re

import fitz
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak, Flowable, KeepTogether, LongTable, PageBreak, Paragraph, SimpleDocTemplate,
    Spacer, TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

from reporting.data import (
    ATLAS, FIGURES, ROOT, SELECTED, STUDIES, contrasts, pilot_tables, read, scorecard, table_matching,
)

OUT = Path("output/pdf/TRANSFORMER_REPLICATION_FULL_REPORT.pdf")
TMP = Path("tmp/pdfs/full_report")
SOURCE = Path("reporting/full_report.md")
SIZE = A4
LEFT, RIGHT, TOP, BOTTOM = 49, 49, 59, 55
WIDTH = SIZE[0] - LEFT - RIGHT - 12
INK = colors.HexColor("#182D3B")
SECONDARY = colors.HexColor("#415866")
BLUE = colors.HexColor("#146687")
TEAL = colors.HexColor("#126A5B")
PALE = colors.HexColor("#EEF5F6")
RULE = colors.HexColor("#C8DAE0")
WHITE = colors.white


def fonts():
    for root in (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
                 Path("/usr/share/fonts/truetype/dejavu")):
        if (root / "segoeui.ttf").exists():
            files = ("segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "segoeuiz.ttf")
        elif (root / "DejaVuSans.ttf").exists():
            files = ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf", "DejaVuSans-BoldOblique.ttf")
        else:
            continue
        for alias, filename in zip(("Body", "Strong", "Italic", "BoldItalic"), files):
            pdfmetrics.registerFont(TTFont(alias, str(root / filename)))
        pdfmetrics.registerFontFamily("Body", normal="Body", bold="Strong", italic="Italic", boldItalic="BoldItalic")
        return
    raise FileNotFoundError("Install Segoe UI or DejaVu Sans to build the report.")


def style(name, **overrides):
    return ParagraphStyle(name, **({"fontName": "Body", "fontSize": 10.1, "leading": 15.1,
                                   "textColor": INK, "spaceAfter": 9, "splitLongWords": 1} | overrides))


def inline(value):
    value = str(value).translate(str.maketrans({"—": "-", "–": "-", "−": "-", "‑": "-"}))
    value = escape(value, quote=False)
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
    def link(match):
        title, target = match.groups()
        if target.startswith(("https://", "http://")):
            return f'<link href="{escape(target, quote=True)}" color="#146687">{title}</link>'
        return title
    return re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, value)


class Cover(Flowable):
    def __init__(self):
        super().__init__()
        self.width = WIDTH
        self.height = 660

    def draw(self):
        canvas = self.canv
        w = self.width
        canvas.setFillColor(INK)
        canvas.roundRect(0, 390, w, 244, 11, stroke=0, fill=1)
        canvas.setFillColor(colors.HexColor("#9CD0DD"))
        canvas.setFont("Strong", 9.5)
        canvas.drawString(27, 604, "MODULAR ARITHMETIC  /  TRANSFORMER REPLICATION")
        canvas.setFillColor(WHITE)
        canvas.setFont("Strong", 37)
        canvas.drawString(25, 541, "The Heritability")
        canvas.drawString(25, 493, "of Alignment")
        canvas.setFont("Body", 13)
        canvas.drawString(28, 451, "Teacher packets, circuit dependence, and")
        canvas.drawString(28, 429, "the persistence of a Fourier-mode preference")
        canvas.setFillColor(SECONDARY)
        canvas.setFont("Strong", 10)
        canvas.drawString(1, 350, "CONFIRMATORY PROGRAM AND EXPLORATORY FOLLOW-UP")
        cards = [("6", "independent studies"), ("38", "confirmatory blocks"),
                 ("3,914", "confirmatory fits"), ("4,442", "analyzed checkpoints")]
        width = (w - 14) / 2
        for i, (number, label) in enumerate(cards):
            x = (i % 2) * (width + 14)
            y = 258 - 75 * (i // 2)
            canvas.setFillColor(PALE)
            canvas.roundRect(x, y, width, 62, 7, stroke=0, fill=1)
            canvas.setFont("Strong", 22)
            canvas.setFillColor(TEAL)
            canvas.drawString(x+13, y+31, number)
            canvas.setFont("Body", 9)
            canvas.setFillColor(SECONDARY)
            canvas.drawString(x+14, y+14, label)
        canvas.setStrokeColor(RULE)
        canvas.line(0, 144, w, 144)
        canvas.setFillColor(INK)
        canvas.setFont("Strong", 10)
        canvas.drawString(0, 119, "Complete study tables and seven embedded scientific figures")
        canvas.setFillColor(SECONDARY)
        canvas.setFont("Body", 9)
        canvas.drawString(0, 98, "Independent Transformer replication  |  Modular arithmetic, p = 31")
        canvas.drawString(0, 81, "Prepared from the archived protocols, analysis tables, and mechanistic records")


class VectorSlot(Flowable):
    def __init__(self, path, number):
        super().__init__()
        self.path = path
        self.number = number
        with fitz.open(path) as doc:
            assert len(doc) == 1
            bounding = doc[0].rect
        scale = min(WIDTH/bounding.width, 534/bounding.height)
        self.width, self.height = bounding.width * scale, bounding.height * scale
        self.hAlign = "CENTER"

    def draw(self):
        x, y = self.canv.absolutePosition(0, 0)
        self.canv._figure_slots.append((self.canv.getPageNumber(), x, y, self.width, self.height,
                                       self.path, self.number))


class Report(SimpleDocTemplate):
    def beforeDocument(self):
        self.canv._figure_slots = []
        self.figure_slots = self.canv._figure_slots

    def afterFlowable(self, flowable):
        item = getattr(flowable, "entry", None)
        if item:
            level, text, key, include_toc = item
            self.canv.bookmarkHorizontalAbsolute(key, SIZE[1]-TOP)
            self.canv.addOutlineEntry(text, key, level=level, closed=False)
            if include_toc:
                self.notify("TOCEntry", (level, text, self.page, key))


class Builder:
    def __init__(self):
        self.story = []
        self.heading_id = 0
        self.figure_ids = []
        self.body = style("Body")
        self.h1 = style("H1", fontName="Strong", fontSize=23, leading=28, spaceAfter=16, keepWithNext=1)
        self.h2 = style("H2", fontName="Strong", fontSize=13.2, leading=17, textColor=BLUE,
                        spaceAfter=8, spaceBefore=10, keepWithNext=1)
        self.figure_title = style("Figure", fontName="Strong", fontSize=19, leading=25,
                                  spaceAfter=17, keepWithNext=1)
        self.caption = style("Caption", fontSize=9.4, leading=14, textColor=SECONDARY, spaceAfter=10)
        self.fig_source = style("FigureSource", fontSize=7.6, leading=11, textColor=SECONDARY)
        self.block = style("Block", fontSize=10, leading=15, leftIndent=14, rightIndent=12,
                           spaceBefore=6, borderPadding=9, borderColor=RULE, borderWidth=.7, backColor=PALE)
        self.bullet = style("Bullet", leftIndent=13, bulletIndent=2, spaceAfter=8)
        self.small = style("Cell", fontSize=8.1, leading=11.4, spaceAfter=0)
        self.numeric = style("Numeric", fontSize=8.0, leading=11.4, spaceAfter=0, alignment=TA_RIGHT)
        self.th = style("TH", fontName="Strong", fontSize=8.0, leading=10.4, textColor=WHITE, spaceAfter=0)
        self.th_num = style("THN", parent=self.th, fontName="Strong", fontSize=8,
                            leading=10.4, textColor=WHITE, alignment=TA_RIGHT, spaceAfter=0)

    def br(self):
        if self.story and not isinstance(self.story[-1], PageBreak):
            self.story.append(PageBreak())

    def para(self, value, st=None, bullet=False):
        self.story.append(Paragraph(inline(value), st or self.body, bulletText="•" if bullet else None))

    def heading(self, text, level, figure=False, toc=True):
        self.heading_id += 1
        st = self.figure_title if figure else self.h1 if level == 0 else self.h2
        p = Paragraph(inline(text), st)
        p.entry = level, text, f"heading-{self.heading_id}", toc
        self.story.append(p)
        return p

    def section_table(self, title, rows, shares, numeric=(), toc=True):
        self.story.append(CondPageBreak(110))
        heading = self.heading(title, 1, toc=toc)
        heading.keepWithNext = 0
        self.table(rows, shares, numeric)

    def table(self, rows, shares, numeric=()):
        if len(rows) < 2 or len(rows[0]) != len(shares):
            raise ValueError(f"Invalid report table {rows[:1]}")
        weights = [WIDTH * s / sum(shares) for s in shares]
        cells = []
        for j, row in enumerate(rows):
            if len(row) != len(shares):
                raise ValueError(f"Mismatched table row {row}")
            cells.append([Paragraph(inline(value), (self.th_num if i in numeric else self.th) if j == 0
                                   else self.numeric if i in numeric else self.small) for i, value in enumerate(row)])
        table = LongTable(cells, colWidths=weights, repeatRows=1, hAlign="LEFT", splitByRow=1,
                          spaceBefore=4, spaceAfter=12)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), INK), ("ROWBACKGROUNDS", (0,1), (-1,-1), [WHITE, PALE]),
            ("VALIGN", (0,0), (-1,-1), "TOP"), ("LEFTPADDING", (0,0), (-1,-1), 7),
            ("RIGHTPADDING", (0,0), (-1,-1), 7), ("TOPPADDING", (0,0), (-1,-1), 5),
            ("BOTTOMPADDING", (0,0), (-1,-1), 5), ("LINEBELOW", (0,-1), (-1,-1), .45, RULE),
        ]))
        self.story.append(table)

    def figure(self, name):
        path, title, caption = FIGURES[name]
        if name in self.figure_ids or not path.is_file():
            raise ValueError(f"Figure absent or repeated: {path}")
        self.figure_ids.append(name)
        number = len(self.figure_ids)
        heading = self.heading(f"Figure {number}. {title}", 1, figure=True, toc=False)
        self.story.pop()
        slot = VectorSlot(path, number)
        self.story.append(KeepTogether([
            Spacer(1, 15), heading, slot, Spacer(1, 12), Paragraph(inline(caption), self.caption),
            Paragraph(inline(f"Archived source: {path.as_posix()}"), self.fig_source),
            Spacer(1, 14),
        ]))

    def insert(self, marker):
        if marker.startswith("FIG:"):
            self.figure(marker[4:])
            return
        if marker.endswith("_MAIN"):
            study = marker.split("_", 1)[0]
            self.table(contrasts(study, SELECTED[study]), [42, 8, 13, 25, 12], (1,2,3,4))
            return
        if marker == "SCORECARD":
            self.table(scorecard(), [30, 10, 11, 49], (1,2))
        elif marker == "LEDGER":
            self.table(table_matching(ROOT/"RESULTS_LEDGER.md", "Hypothesis"), [12, 24, 33, 31])
        elif marker == "AUDIT":
            self.table(table_matching(ROOT/"EXECUTION_AUDIT.md", "Study"),
                       [8, 22, 9, 9, 16, 20, 16], tuple(range(2,7)))
            self.para("Fit-seconds sum individual fit wall times. They can include concurrent work. "
                      "Development and confirmation counts appear separately.")
        elif marker in ("REPLAY_TABLE", "GRAFT_TABLE"):
            path = ATLAS / "MECHANISTIC_REPORT.md"
            if marker == "REPLAY_TABLE":
                rows = table_matching(path, "Fork")
                rows[0] = ["Fork", "Packet change", "Signed logit power change", "Native selectivity change (nats)", "Test loss change (nats)"]
                self.para("Parenthesized intervals are descriptive 95% paired seed-block bootstrap intervals. "
                          "Native selectivity subtracts alternate-channel damage from preferred-channel damage.", self.caption)
                self.table(rows, [8, 23, 23, 23, 23])
            else:
                rows = table_matching(path, "Graft direction")
                self.table(rows, [26, 10, 10, 12, 14, 14, 14], tuple(range(1,7)))
                self.para("Values are mean founder-signed logit power. Donor gain, donor readout amplitude, "
                          "and donor readout direction are separately controlled.", self.caption)
        elif marker == "ALL_CONTRASTS":
            for study, label in STUDIES.items():
                self.section_table(f"{study}  {label}", contrasts(study), [38, 8, 14, 27, 13], (1,2,3,4))
        elif marker == "CROSS_ARCH":
            rows = table_matching(ROOT/"TRANSFORMER_REPLICATION.md", "Study")
            self.table(rows, [8, 33, 23, 13, 23], (2,3,4))
        elif marker == "ATTENTION":
            rows = table_matching(ATLAS/"TRANSFORMER_MECHANISMS.md", "E1 held-out quantity")
            self.table(rows, [61, 13, 13, 13], (1,2,3))
            self.section_table("Matched packet replays",
                               table_matching(ATLAS/"TRANSFORMER_MECHANISMS.md", "Fork"),
                               [8, 33, 17, 21, 21], (2,3,4))
            self.section_table("Task-fundamental phase-frame grafts",
                               table_matching(ATLAS/"TRANSFORMER_MECHANISMS.md", "G10 graft direction"),
                               [24, 13, 13, 17, 17, 16], (1,2,3,4,5))
        elif marker == "ARMS":
            from reporting.data import arm_codes
            self.table(arm_codes(), [15, 85])
        elif marker == "PILOTS":
            from reporting.data import configurations
            self.section_table("Development configuration grid", configurations(),
                               [26, 10, 26, 11, 11, 8, 8], (3,4,5,6))
            for title, eligible, rows in pilot_tables():
                status = "eligible profile" if eligible else "no eligible profile"
                self.section_table(f"{title}  /  {status}", rows, [14, 9, 16, 16, 15, 15, 15],
                                   (1,3,4,5,6), toc=False)
        else:
            raise ValueError(f"Unknown report marker {marker}")

    def populate(self):
        self.story.append(Cover())
        self.br()
        self.para("Contents", self.h1)
        toc = TableOfContents()
        toc.levelStyles = [
            style("toc-level-zero", fontName="Strong", fontSize=9.8, leading=13.5, spaceBefore=4, spaceAfter=0),
            style("toc-level-one", fontSize=8.9, leading=11, leftIndent=14, spaceBefore=1, spaceAfter=0)
        ]
        toc.dotsMinLevel = 0
        self.story.append(toc)
        self.br()
        for chunk in re.split(r"\n\s*\n", read(SOURCE)):
            for part in re.split(r"(?<=\]\])\s*(?=\[\[)", chunk):
                item = part.strip()
                if not item:
                    continue
                if item.startswith("# "):
                    self.br()
                    self.heading(item[2:], 0)
                elif item.startswith("## "):
                    self.heading(item[3:], 1)
                elif item.startswith("[[") and item.endswith("]]"):
                    self.insert(item[2:-2])
                elif item.startswith("- "):
                    for line in item.splitlines():
                        self.para(line.removeprefix("- "), self.bullet, bullet=True)
                elif item.startswith("> "):
                    self.para(item[2:], self.block)
                else:
                    self.para(" ".join(item.splitlines()))
        if set(self.figure_ids) != set(FIGURES) or len(self.figure_ids) != 7:
            raise ValueError("Figure atlas coverage is incomplete.")
        if isinstance(self.story[-1], PageBreak):
            self.story.pop()


def chrome(canvas, doc):
    if doc.page == 1:
        return
    w,h = SIZE
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(.6)
    canvas.line(LEFT, h-39, w-RIGHT, h-39)
    canvas.line(LEFT, 39, w-RIGHT, 39)
    canvas.setFont("Strong", 8)
    canvas.setFillColor(TEAL)
    canvas.drawString(LEFT, h-31, "THE HERITABILITY OF ALIGNMENT")
    canvas.setFont("Body", 8)
    canvas.setFillColor(SECONDARY)
    canvas.drawRightString(w-RIGHT, h-31, "FULL EXPERIMENT AND MECHANISTIC REPORT")
    canvas.drawString(LEFT, 26, "ARITHMETIC LINEAGES  /  STUDIES E1-E6")
    canvas.drawRightString(w-RIGHT, 26, str(doc.page))


def build():
    fonts()
    TMP.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    base = TMP / "report_base.pdf"
    builder = Builder()
    builder.populate()
    doc = Report(str(base), pagesize=SIZE, leftMargin=LEFT, rightMargin=RIGHT, topMargin=TOP,
                 bottomMargin=BOTTOM, title="The Heritability of Alignment - Transformer Replication",
                 subject="Six independent arithmetic studies and an exhaustive checkpoint atlas",
                 author="Independent arithmetic-lineage experiment")
    doc.multiBuild(builder.story, onFirstPage=chrome, onLaterPages=chrome)
    if len(doc.figure_slots) != 7:
        raise ValueError("Not all seven vector figures have positioned frames")
    staged = TMP / "report_with_figures.pdf"
    with fitz.open(base) as pdf:
        for page_number, x, y, width, height, path, number in doc.figure_slots:
            page = pdf[page_number - 1]
            rect = fitz.Rect(x, page.rect.height-y-height, x+width, page.rect.height-y)
            if not page.rect.contains(rect):
                raise ValueError(f"Figure slot outside the page: {number}")
            with fitz.open(path) as figure_pdf:
                page.show_pdf_page(rect, figure_pdf, 0, keep_proportion=True)
        pdf.save(staged, garbage=4, deflate=True)
        pages = len(pdf)
    staged.replace(OUT)
    print(f"Built {pages} pages with {len(doc.figure_slots)} vector figure pages at {OUT}")


if __name__ == "__main__":
    build()
