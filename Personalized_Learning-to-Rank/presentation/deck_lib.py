"""Small python-pptx helper layer: consistent slide chrome, text, tables, boxes, images and charts."""
from __future__ import annotations

from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

NAVY, TEAL, BLUE, AMBER, RED, GREEN, GREY, LIGHT, WHITE, INK = (
    "0F172A", "0E7C86", "2563EB", "F59E0B", "E4572E", "10B981", "8A94A6", "F1F5F9", "FFFFFF", "334155")
MODEL_COLORS = {"Popularity": "8C8C8C", "Hybrid (RRF)": "5B8DEF", "LightGBM": "2FA36B", "XGBoost": "E8A33D",
                "DCN-v2": "C8553D", "Ensemble": "7A4FB5"}
FONT = "Calibri"
W, H = 13.333, 7.5


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


class Deck:
    def __init__(self, footer: str):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.footer = footer
        self.sections: list[tuple[str, int]] = []

    # ---- chrome -------------------------------------------------------------------------------
    def slide(self, title: str, subtitle: str | None = None, section: str | None = None, notes: str | None = None):
        s = self.prs.slides.add_slide(self.blank)
        idx = len(self.prs.slides)
        if section:
            self.sections.append((section, idx))
        self.rect(s, 0, 0, W, 0.09, TEAL)
        self.text(s, 0.5, 0.28, 12.3, 0.7, title, size=28, bold=True, color=NAVY)
        if subtitle:
            self.text(s, 0.5, 0.92, 12.3, 0.4, subtitle, size=14, color=INK)
        self.text(s, 0.5, 7.08, 9, 0.3, self.footer, size=9, color=GREY)
        self.text(s, 11.8, 7.08, 1.0, 0.3, str(idx), size=9, color=GREY, align="r")
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    # ---- primitives ---------------------------------------------------------------------------
    def rect(self, s, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
        sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
        if line:
            sh.line.color.rgb = rgb(line)
            sh.line.width = Pt(1)
        else:
            sh.line.fill.background()
        sh.shadow.inherit = False
        if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            sh.adjustments[0] = radius
        return sh

    def text(self, s, x, y, w, h, content, size=14, bold=False, color=INK, align="l", anchor="t", bullets=False, italic=False,
             spacing=None):
        """content: str or list of str / (str, dict(size,bold,color,bullet))."""
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        self._fill_tf(tb.text_frame, content, size, bold, color, align, anchor, bullets, italic, spacing)
        return tb

    def _fill_tf(self, tf, content, size, bold, color, align, anchor, bullets, italic=False, spacing=None):
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.05)
        tf.margin_top = tf.margin_bottom = Inches(0.03)
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
        items = content if isinstance(content, list) else [content]
        for i, it in enumerate(items):
            txt, o = (it, {}) if isinstance(it, str) else it
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[o.get("align", align)]
            if spacing or o.get("space"):
                p.space_after = Pt(o.get("space", spacing))
            r = p.add_run()
            r.text = txt
            f = r.font
            f.name, f.size = FONT, Pt(o.get("size", size))
            f.bold, f.italic = o.get("bold", bold), o.get("italic", italic)
            f.color.rgb = rgb(o.get("color", color))
            if o.get("bullet", bullets):
                pPr = p._p.get_or_add_pPr()
                lvl = o.get("level", 0)
                pPr.set("marL", str(int(Inches(0.22 + 0.22 * lvl))))
                pPr.set("indent", str(-int(Inches(0.2))))
                for ch in list(pPr):
                    if ch.tag in (qn("a:buNone"), qn("a:buChar")):
                        pPr.remove(ch)
                bu = etree.SubElement(pPr, qn("a:buChar"))
                bu.set("char", "•" if lvl == 0 else "–")

    def box(self, s, x, y, w, h, content, fill=LIGHT, color=INK, size=12, bold=False, line=None, align="c", anchor="m", radius=0.08):
        sh = self.rect(s, x, y, w, h, fill, line, MSO_SHAPE.ROUNDED_RECTANGLE, radius)
        self._fill_tf(sh.text_frame, content, size, bold, color, align, anchor, False)
        return sh

    def arrow(self, s, x1, y1, x2, y2, color=GREY, width=2):
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        c.line.color.rgb = rgb(color)
        c.line.width = Pt(width)
        ln = c.line._get_or_add_ln()
        tail = etree.SubElement(ln, qn("a:tailEnd"))
        tail.set("type", "triangle")
        return c

    def image(self, s, path, x, y, w, h, border=True):
        """Place image fitted inside the (x,y,w,h) box, centred, aspect preserved."""
        iw, ih = Image.open(path).size
        sc = min(w / iw, h / ih)
        pw, ph = iw * sc, ih * sc
        px_, py_ = x + (w - pw) / 2, y + (h - ph) / 2
        pic = s.shapes.add_picture(str(path), Inches(px_), Inches(py_), Inches(pw), Inches(ph))
        if border:
            pic.line.color.rgb = rgb("CBD5E1")
            pic.line.width = Pt(0.75)
        return pic

    def kpi(self, s, x, y, w, h, value, label, color=TEAL):
        self.rect(s, x, y, w, h, WHITE, "CBD5E1", MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
        self.rect(s, x, y + 0.12, 0.07, h - 0.24, color)
        self.text(s, x + 0.2, y + 0.08, w - 0.3, h * 0.55, value, size=28, bold=True, color=color, anchor="m")
        self.text(s, x + 0.2, y + h * 0.58, w - 0.3, h * 0.4, label, size=11, color=INK)

    def table(self, s, x, y, w, data, col_w=None, size=11, row_h=0.32, header_fill=NAVY, zebra=True, bold_first_col=False,
              highlight=None, align=None):
        """data: list of rows (first = header). highlight: {(r,c): hex fill}. align: list of 'l'/'c'/'r' per column."""
        rows, cols = len(data), len(data[0])
        gs = s.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(row_h * rows))
        tbl = gs.table
        tblPr = tbl._tbl.tblPr
        for a in ("bandRow", "firstRow"):
            tblPr.set(a, "0")
        sid = tblPr.find(qn("a:tableStyleId"))
        if sid is not None:
            sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"      # "No Style, No Grid"
        if col_w:
            tot = sum(col_w)
            for i, cw in enumerate(col_w):
                tbl.columns[i].width = Inches(w * cw / tot)
        for r in range(rows):
            tbl.rows[r].height = Inches(row_h)
            for c in range(cols):
                cell = tbl.cell(r, c)
                cell.margin_left = cell.margin_right = Inches(0.06)
                cell.margin_top = cell.margin_bottom = Inches(0.02)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                val = data[r][c]
                tf = cell.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                al = (align[c] if align else ("l" if c == 0 else "c"))
                p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[al]
                run = p.add_run()
                run.text = str(val)
                run.font.name, run.font.size = FONT, Pt(size)
                cell.fill.solid()
                if r == 0:
                    cell.fill.fore_color.rgb = rgb(header_fill)
                    run.font.bold, run.font.color.rgb = True, rgb(WHITE)
                else:
                    fill = (highlight or {}).get((r, c)) or (LIGHT if (zebra and r % 2 == 0) else WHITE)
                    cell.fill.fore_color.rgb = rgb(fill)
                    run.font.color.rgb = rgb(INK)
                    run.font.bold = bold_first_col and c == 0
        return tbl

    def chart(self, s, x, y, w, h, categories, series: dict[str, list[float]], colors: dict[str, str] | None = None,
              kind="col", number_format="0.00", title=None, legend=True, labels=True, font=10, stacked=False, vmax=None):
        cd = CategoryChartData()
        cd.categories = categories
        for k, v in series.items():
            cd.add_series(k, v)
        t = {("col", False): XL_CHART_TYPE.COLUMN_CLUSTERED, ("col", True): XL_CHART_TYPE.COLUMN_STACKED,
             ("bar", False): XL_CHART_TYPE.BAR_CLUSTERED, ("bar", True): XL_CHART_TYPE.BAR_STACKED,
             ("line", False): XL_CHART_TYPE.LINE_MARKERS}[(kind, stacked)]
        gf = s.shapes.add_chart(t, Inches(x), Inches(y), Inches(w), Inches(h), cd)
        ch = gf.chart
        ch.font.size, ch.font.name = Pt(font), FONT
        ch.has_legend = legend and len(series) > 1
        if ch.has_legend:
            ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
            ch.legend.font.size = Pt(font)
        if title:
            ch.has_title = True
            ch.chart_title.text_frame.text = title
            ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(font + 2)
            ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
        else:
            ch.has_title = False
        va = ch.value_axis
        va.has_major_gridlines = True
        va.major_gridlines.format.line.color.rgb = rgb("E2E8F0")
        va.format.line.fill.background()
        va.tick_labels.font.size = Pt(font)
        if vmax is not None:
            va.maximum_scale = vmax
        va.minimum_scale = 0
        ch.category_axis.tick_labels.font.size = Pt(font)
        plot = ch.plots[0]
        if kind != "line":
            plot.gap_width = 60
            if not stacked and len(series) > 1:
                plot.overlap = -5
        for ser in plot.series:
            col = (colors or {}).get(ser.name)
            if col:
                if kind == "line":
                    ser.format.line.color.rgb = rgb(col)
                    ser.marker.format.fill.solid()
                    ser.marker.format.fill.fore_color.rgb = rgb(col)
                else:
                    ser.format.fill.solid()
                    ser.format.fill.fore_color.rgb = rgb(col)
        if labels:
            plot.has_data_labels = True
            dl = plot.data_labels
            dl.number_format, dl.number_format_is_linked = number_format, False
            dl.font.size = Pt(font - 1)
            if not stacked and kind != "line":
                dl.position = XL_LABEL_POSITION.OUTSIDE_END
        return ch
