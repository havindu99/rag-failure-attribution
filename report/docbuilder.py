"""Tiny python-docx renderer: blocks -> formatted report (title page, TOC, numbered headings, tables, figures)."""
import re
from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

FONT = "Calibri"


def _shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hexcol); tcPr.append(shd)


def _field(run, instr):
    for t, txt in (("begin", None), (None, instr), ("separate", None), ("end", None)):
        if t:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t); run._r.append(e)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; run._r.append(e)


class Report:
    def __init__(self, title, subtitle, author_lines):
        self.d = Document()
        s = self.d.sections[0]
        s.page_width, s.page_height = Cm(21), Cm(29.7)
        s.left_margin = s.right_margin = Cm(2.5); s.top_margin = Cm(2.4); s.bottom_margin = Cm(2.4)
        st = self.d.styles
        st["Normal"].font.name = FONT; st["Normal"].font.size = Pt(11)
        st["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        st["Normal"].paragraph_format.space_after = Pt(6); st["Normal"].paragraph_format.line_spacing = 1.18
        for name, size, col in (("Heading 1", 18, "1F3A5F"), ("Heading 2", 14, "2A5C99"), ("Heading 3", 12, "2A5C99")):
            h = st[name]; h.font.name = FONT; h.font.size = Pt(size); h.font.bold = True; h.font.color.rgb = RGBColor.from_string(col)
            h.element.rPr.rFonts.set(qn("w:eastAsia"), FONT); h.element.rPr.rFonts.set(qn("w:ascii"), FONT); h.element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
            h.paragraph_format.space_before = Pt(18 if name == "Heading 1" else 12); h.paragraph_format.space_after = Pt(6); h.paragraph_format.keep_with_next = True
        self.fig_n = self.tab_n = 0
        self._title_page(title, subtitle, author_lines)

    # ---------------------------------------------------------------- structure
    def _title_page(self, title, subtitle, lines):
        for _ in range(6): self.d.add_paragraph()
        p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(title); r.bold = True; r.font.size = Pt(28); r.font.color.rgb = RGBColor.from_string("1F3A5F")
        p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(subtitle); r.font.size = Pt(15); r.font.color.rgb = RGBColor.from_string("52514E")
        for _ in range(4): self.d.add_paragraph()
        for l in lines:
            p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = p.add_run(l); r.font.size = Pt(12)
        self.page_break()

    def toc(self):
        p = self.d.add_paragraph(); r = p.add_run("Table of Contents"); r.bold = True; r.font.size = Pt(18); r.font.color.rgb = RGBColor.from_string("1F3A5F")
        p = self.d.add_paragraph(); _field(p.add_run(), 'TOC \\o "1-2" \\h \\z \\u')
        self.page_break()

    def page_break(self):
        self.d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def footer(self, text):
        s = self.d.sections[0]; p = s.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text + "  |  Page "); r.font.size = Pt(9); r.font.color.rgb = RGBColor(0x52, 0x51, 0x4E)
        r2 = p.add_run(); r2.font.size = Pt(9); _field(r2, "PAGE")

    # ---------------------------------------------------------------- content
    def h(self, text, level=1):
        if level == 1 and getattr(self, "_started", False): self.page_break()
        if level == 1: self._started = True
        self.d.add_heading(text, level)

    def _runs(self, p, text, size=None, color=None):
        # **bold**  and `code` inline markup
        for tok in re.split(r"(\*\*.+?\*\*|`.+?`|(?<![\w*])\*[^*\s][^*]*?\*(?![\w*]))", text):
            if not tok: continue
            if tok.startswith("**"): r = p.add_run(tok[2:-2]); r.bold = True
            elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2: r = p.add_run(tok[1:-1]); r.italic = True
            elif tok.startswith("`"): r = p.add_run(tok[1:-1]); r.font.name = "Consolas"; r.font.size = Pt((size or 11) - 1.5)
            else: r = p.add_run(tok)
            if size and not tok.startswith("`"): r.font.size = Pt(size)
            if color: r.font.color.rgb = RGBColor.from_string(color)

    def p(self, text, align=None, italic=False):
        para = self.d.add_paragraph(); self._runs(para, text)
        if italic:
            for r in para.runs: r.italic = True
        if align == "j": para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        return para

    def bullets(self, items, numbered=False):
        for it in items:
            para = self.d.add_paragraph(style="List Number" if numbered else "List Bullet"); self._runs(para, it)
            para.paragraph_format.space_after = Pt(3)

    def code(self, text):
        for line in text.strip("\n").split("\n"):
            para = self.d.add_paragraph(); para.paragraph_format.space_after = Pt(0); para.paragraph_format.left_indent = Cm(.6)
            r = para.add_run(line or " "); r.font.name = "Consolas"; r.font.size = Pt(8.5)
            pPr = para._p.get_or_add_pPr(); shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), "F3F2EF"); pPr.append(shd)
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)

    def eq(self, text):
        para = self.d.add_paragraph(); para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = para.add_run(text); r.italic = True; r.font.name = "Cambria"; r.font.size = Pt(11.5)

    def caption(self, kind, text):
        if kind == "Figure": self.fig_n += 1; n = self.fig_n
        else: self.tab_n += 1; n = self.tab_n
        para = self.d.add_paragraph(); para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = para.add_run(f"{kind} {n}. "); r.bold = True; r.font.size = Pt(9.5)
        r2 = para.add_run(text); r2.font.size = Pt(9.5); r2.font.color.rgb = RGBColor(0x52, 0x51, 0x4E)
        return n

    def fig(self, path, caption, width_cm=15.5):
        para = self.d.add_paragraph(); para.alignment = WD_ALIGN_PARAGRAPH.CENTER; para.paragraph_format.keep_with_next = True
        para.add_run().add_picture(str(path), width=Cm(width_cm))
        self.caption("Figure", caption)

    def table(self, header, rows, widths=None, caption=None, font=9, zebra=True, align_num=True):
        if caption: 
            self.caption("Table", caption)
            self.d.paragraphs[-1].paragraph_format.keep_with_next = True
        t = self.d.add_table(rows=1, cols=len(header)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.style = "Table Grid"
        for i, htxt in enumerate(header):
            c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(str(htxt)); r.bold = True; r.font.size = Pt(font); r.font.color.rgb = RGBColor(255, 255, 255); _shade(c, "1F3A5F")
        for ri, row in enumerate(rows):
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""; para = cells[i].paragraphs[0]; self._runs(para, str(v), size=font)
                para.paragraph_format.space_after = Pt(0)
                if align_num and i > 0 and re.fullmatch(r"[-+0-9.,%/ ()]+|n/a|—", str(v)): para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                if zebra and ri % 2 == 1: _shade(cells[i], "F3F6FA")
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths): row.cells[i].width = Cm(w)
        self.d.add_paragraph().paragraph_format.space_after = Pt(4)

    def save(self, path): self.d.save(path)
