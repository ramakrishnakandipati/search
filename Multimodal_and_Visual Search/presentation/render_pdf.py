"""Render a .pptx to PDF without PowerPoint/LibreOffice: read shapes with python-pptx, emit absolutely
positioned HTML (13.333 x 7.5 in pages) and print with headless Chromium (Playwright).

Usage: python render_pdf.py Semantic_Concept_Search_Deck.pptx [out.pdf] [--png-dir DIR]
This is an approximation of PowerPoint's rendering (same geometry, fonts and colors; not pixel-identical)."""
import base64
import html
import math
import sys
from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE, PP_PLACEHOLDER

NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main", "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
      "c": "http://schemas.openxmlformats.org/drawingml/2006/chart"}
THEME = {"tx1": "0F172A", "dk1": "0F172A", "tx2": "334155", "dk2": "334155", "bg1": "FFFFFF", "lt1": "FFFFFF", "bg2": "F1F5F9", "lt2": "F1F5F9",
         "accent1": "0E7C86", "accent2": "2563EB", "accent3": "F59E0B", "accent4": "8A94A6", "accent5": "E4572E", "accent6": "10B981"}
PX = 96 / 914400  # EMU -> CSS px
PT = 96 / 72      # pt -> CSS px


def px(emu):
    return round(emu * PX, 2)


def color_of(el):
    """Return (hex, alpha) for the first color child of el (srgbClr or schemeClr)."""
    if el is None:
        return None, 1.0
    for tag in ("srgbClr", "schemeClr"):
        c = el.find(f"a:{tag}", NS)
        if c is not None:
            v = c.get("val")
            hexv = v if tag == "srgbClr" else THEME.get(v, "000000")
            alpha = c.find("a:alpha", NS)
            return hexv, (int(alpha.get("val")) / 100000 if alpha is not None else 1.0)
    return None, 1.0


def css_color(hexv, alpha=1.0):
    if hexv is None:
        return "transparent"
    if alpha >= 0.999:
        return f"#{hexv}"
    r, g, b = int(hexv[0:2], 16), int(hexv[2:4], 16), int(hexv[4:6], 16)
    return f"rgba({r},{g},{b},{alpha:.2f})"


def font_family(rpr):
    if rpr is not None:
        lat = rpr.find("a:latin", NS)
        if lat is not None:
            t = lat.get("typeface")
            if t == "+mj-lt":
                return "Cambria, serif"
            if t == "+mn-lt":
                return "Calibri, sans-serif"
            return f"'{t}', Calibri, sans-serif"
    return "Calibri, sans-serif"


def run_html(r, default_color="0F172A"):
    rpr = r.find("a:rPr", NS)
    txt = html.escape(r.findtext("a:t", default="", namespaces=NS))
    if not txt:
        return ""
    sz = int(rpr.get("sz", 1400)) / 100 if rpr is not None else 14
    st = [f"font-size:{sz * PT:.2f}px", f"font-family:{font_family(rpr)}"]
    if rpr is not None:
        if rpr.get("b") == "1":
            st.append("font-weight:700")
        if rpr.get("i") == "1":
            st.append("font-style:italic")
        if rpr.get("spc"):
            st.append(f"letter-spacing:{int(rpr.get('spc')) / 100 * PT:.2f}px")
        h, a = color_of(rpr.find("a:solidFill", NS))
        st.append(f"color:{css_color(h or default_color, a)}")
    else:
        st.append(f"color:#{default_color}")
    return f'<span style="{";".join(st)}">{txt}</span>'


def paragraph_html(p, default_color):
    ppr = p.find("a:pPr", NS)
    algn = {"l": "left", "ctr": "center", "r": "right", "just": "justify"}.get(ppr.get("algn", "l") if ppr is not None else "l", "left")
    marL = int(ppr.get("marL", 0)) * PX if ppr is not None else 0
    indent = int(ppr.get("indent", 0)) * PX if ppr is not None else 0
    spc_aft = 0.0
    if ppr is not None:
        sa = ppr.find("a:spcAft/a:spcPts", NS)
        if sa is not None:
            spc_aft = int(sa.get("val")) / 100 * PT
    bullet = None
    if ppr is not None:
        bc = ppr.find("a:buChar", NS)
        if bc is not None:
            bullet = bc.get("char", "•")
    inner = []
    first_size = 14
    for ch in p:
        tag = ch.tag.split("}")[1]
        if tag == "r":
            inner.append(run_html(ch, default_color))
            rp = ch.find("a:rPr", NS)
            if rp is not None and rp.get("sz") and first_size == 14:
                first_size = int(rp.get("sz")) / 100
        elif tag == "br":
            inner.append("<br/>")
    content = "".join(inner) or "&nbsp;"
    style = f"text-align:{algn};margin:0 0 {spc_aft:.1f}px 0;line-height:1.2;"
    if bullet:
        style += f"padding-left:{marL:.1f}px;position:relative;"
        b = f'<span style="position:absolute;left:{marL + indent:.1f}px;font-size:{first_size * PT:.1f}px;color:#{default_color}">{html.escape(bullet)}</span>'
        return f'<div style="{style}">{b}{content}</div>'
    return f'<div style="{style}">{content}</div>'


def text_body_html(txbody, default_color="0F172A", force=None):
    """Return (inner_html, anchor, insets(l,t,r,b px)) for a txBody element."""
    bp = txbody.find("a:bodyPr", NS)
    l = int(bp.get("lIns", 91440)) * PX; r = int(bp.get("rIns", 91440)) * PX
    t = int(bp.get("tIns", 45720)) * PX; b = int(bp.get("bIns", 45720)) * PX
    anchor = {"t": "flex-start", "ctr": "center", "b": "flex-end"}.get(bp.get("anchor", "t"), "flex-start")
    body = "".join(paragraph_html(p, default_color) for p in txbody.findall("a:p", NS))
    return body, anchor, (l, t, r, b)


def box_css(shape):
    return f"left:{px(shape.left)}px;top:{px(shape.top)}px;width:{px(shape.width)}px;height:{px(shape.height)}px;"


def render_connector(shape):
    """Straight connector with optional triangle tail end -> absolutely positioned SVG."""
    el = shape._element
    ln = el.find("p:spPr/a:ln", NS)
    hexv, _ = color_of(ln.find("a:solidFill", NS)) if ln is not None else (None, 1.0)
    hexv = hexv or "8A94A6"
    w = max(1.0, int(ln.get("w", 12700)) / 12700 * PT) if ln is not None else 2.0
    x1, y1, x2, y2 = px(shape.begin_x), px(shape.begin_y), px(shape.end_x), px(shape.end_y)
    parts = [f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#{hexv}" stroke-width="{w:.1f}"/>']
    if ln is not None and ln.find("a:tailEnd", NS) is not None:
        ang = math.atan2(y2 - y1, x2 - x1)
        L, Wd = 5 + 2.2 * w, 3 + 1.6 * w
        bx, by = x2 - L * math.cos(ang), y2 - L * math.sin(ang)
        p1 = (bx + Wd * math.sin(ang), by - Wd * math.cos(ang))
        p2 = (bx - Wd * math.sin(ang), by + Wd * math.cos(ang))
        parts.append(f'<polygon points="{x2},{y2} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}" fill="#{hexv}"/>')
    return f'<svg style="position:absolute;left:0;top:0;width:1280px;height:720px;overflow:visible;pointer-events:none">{"".join(parts)}</svg>'


def render_shape(shape, slide_no):
    el = shape._element
    out = []
    if el.tag.endswith("}cxnSp"):
        return render_connector(shape)
    if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
        blob = shape.image.blob
        mime = shape.image.content_type
        return f'<img style="position:absolute;{box_css(shape)}" src="data:{mime};base64,{base64.b64encode(blob).decode()}"/>'
    if getattr(shape, "has_table", False) and shape.has_table:
        return render_table(shape)
    if getattr(shape, "has_chart", False) and shape.has_chart:
        return render_chart(shape)
    sp = el
    if not sp.tag.endswith("}sp"):
        return ""
    sppr = sp.find("p:spPr", NS)
    geom = sppr.find("a:prstGeom", NS) if sppr is not None else None
    prst = geom.get("prst") if geom is not None else "rect"
    css = ["position:absolute", box_css(shape).rstrip(";"), "box-sizing:border-box"]
    fill = sppr.find("a:solidFill", NS) if sppr is not None else None
    if fill is not None:
        h, a = color_of(fill)
        css.append(f"background:{css_color(h, a)}")
    ln = sppr.find("a:ln", NS) if sppr is not None else None
    if ln is not None and ln.find("a:solidFill", NS) is not None and int(ln.get("w", 0)) > 0:
        h, a = color_of(ln.find("a:solidFill", NS))
        css.append(f"border:{max(1, int(ln.get('w')) / 12700 * PT):.1f}px solid {css_color(h, a)}")
    if prst == "ellipse":
        css.append("border-radius:50%")
    elif prst == "roundRect":
        adj = 16667
        gd = geom.find("a:avLst/a:gd", NS)
        if gd is not None:
            adj = int(gd.get("fmla").split()[-1])
        css.append(f"border-radius:{min(shape.width, shape.height) * PX * adj / 100000:.1f}px")
    elif prst == "rightArrow":
        css.append("clip-path:polygon(0 25%,62% 25%,62% 0,100% 50%,62% 100%,62% 75%,0 75%)")
    if sppr is not None and sppr.find("a:effectLst/a:outerShdw", NS) is not None:
        css.append("box-shadow:0 2px 8px rgba(15,23,42,.14)")
    tx = sp.find("p:txBody", NS)
    inner = ""
    is_title = shape.is_placeholder and shape.placeholder_format.type in (PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE)
    is_num = shape.is_placeholder and shape.placeholder_format.type == PP_PLACEHOLDER.SLIDE_NUMBER
    if is_num:
        css += ["display:flex", "align-items:center", "justify-content:flex-end", "font-size:13.3px", "color:#8A94A6", "font-family:Calibri,sans-serif"]
        return f'<div style="{";".join(css)}">{slide_no}</div>'
    if tx is not None and "".join(tx.itertext()).strip():
        body, anchor, (l, t, r, b) = text_body_html(tx)
        if is_title:
            # layout-defined title style (CONTENT master): Cambria 32pt bold, dark ink, vertically centred, no insets
            body = "".join(f'<div style="margin:0;line-height:1.2;font-family:Cambria,serif;font-size:{32 * PT:.1f}px;font-weight:700;color:#0F172A">{html.escape("".join(t.text or "" for t in p.iter("{%s}t" % NS["a"])))}</div>' for p in tx.findall("a:p", NS))
            anchor, (l, t, r, b) = "center", (0, 0, 0, 0)
        css += ["display:flex", "flex-direction:column", f"justify-content:{anchor}", f"padding:{t:.1f}px {r:.1f}px {b:.1f}px {l:.1f}px"]
        inner = body
    return f'<div style="{";".join(css)}">{inner}</div>'


def render_table(shape):
    tbl = shape.table
    cols = [px(c.width) for c in tbl.columns]
    rows = []
    for ri, row in enumerate(tbl.rows):
        tds = []
        for ci, cell in enumerate(row.cells):
            tc = cell._tc
            pr = tc.find("a:tcPr", NS)
            ml = int(pr.get("marL", 91440)) * PX if pr is not None else 7; mr = int(pr.get("marR", 91440)) * PX if pr is not None else 7
            mt = int(pr.get("marT", 45720)) * PX if pr is not None else 3.6; mb = int(pr.get("marB", 45720)) * PX if pr is not None else 3.6
            va = {"t": "top", "ctr": "middle", "b": "bottom"}.get(pr.get("anchor", "ctr") if pr is not None else "ctr", "middle")
            bg = ""
            if pr is not None and pr.find("a:solidFill", NS) is not None:
                h, a = color_of(pr.find("a:solidFill", NS))
                bg = f"background:{css_color(h, a)};"
            body = "".join(paragraph_html(p, "0F172A") for p in tc.find("a:txBody", NS).findall("a:p", NS))
            tds.append(f'<td style="width:{cols[ci]}px;{bg}padding:{mt:.1f}px {mr:.1f}px {mb:.1f}px {ml:.1f}px;vertical-align:{va};border:1px solid #E2E8F0;overflow:hidden">{body}</td>')
        rows.append(f'<tr style="height:{px(row.height)}px">{"".join(tds)}</tr>')
    return (f'<table style="position:absolute;left:{px(shape.left)}px;top:{px(shape.top)}px;width:{sum(cols)}px;border-collapse:collapse;table-layout:fixed">'
            f'{"".join(rows)}</table>')


def _decimals(fmt):
    return len(fmt.split(".")[1]) if "." in fmt else 0


def render_chart(shape):
    chart = shape.chart
    cs = chart._chartSpace
    W, H = shape.width * PX, shape.height * PX
    bar = cs.find(".//c:barChart", NS)
    line = cs.find(".//c:lineChart", NS)
    plot = chart.plots[0]
    cats = [str(c) for c in plot.categories]
    series = []
    for s, ser in zip(plot.series, (bar if bar is not None else line).findall("c:ser", NS)):
        h, _ = color_of(ser.find("c:spPr/a:solidFill", NS)) if ser.find("c:spPr/a:solidFill", NS) is not None else color_of(ser.find("c:spPr/a:ln/a:solidFill", NS))
        series.append((s.name, [float(v) if v is not None else 0.0 for v in s.values], h or "2563EB"))
    title = chart.chart_title.text_frame.text if chart.has_title else ""
    fmt = cs.find(".//c:dLbls/c:numFmt", NS)
    dec = _decimals(fmt.get("formatCode")) if fmt is not None else 2
    show_val = cs.find(".//c:dLbls/c:showVal", NS)
    show_val = show_val is not None and show_val.get("val") == "1"
    vmax = cs.find(".//c:valAx/c:scaling/c:max", NS); vmin = cs.find(".//c:valAx/c:scaling/c:min", NS)
    mu = cs.find(".//c:valAx/c:majorUnit", NS)
    top_v = max(v for _, vals, _ in series for v in vals)
    ymax = float(vmax.get("val")) if vmax is not None else top_v * 1.18
    ymin = float(vmin.get("val")) if vmin is not None else 0.0
    step = float(mu.get("val")) if mu is not None else (ymax - ymin) / 5
    pad_l, pad_r, pad_t, pad_b = 46, 14, 40 if title else 14, 66 if len(series) > 1 else 34
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    X = lambda i, n: pad_l + pw * (i + 0.5) / n  # noqa: E731
    Y = lambda v: pad_t + ph * (1 - (v - ymin) / (ymax - ymin))  # noqa: E731
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{H:.0f}" style="position:absolute;left:{px(shape.left)}px;top:{px(shape.top)}px;font-family:Calibri,sans-serif">']
    if title:
        o.append(f'<text x="{W / 2:.0f}" y="22" text-anchor="middle" font-size="18" fill="#334155">{html.escape(title)}</text>')
    v = ymin
    while v <= ymax + 1e-9:
        o.append(f'<line x1="{pad_l}" x2="{W - pad_r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        o.append(f'<text x="{pad_l - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="14" fill="#334155">{v:.{2 if step < 0.1 else 1 if step < 1 else 0}f}</text>')
        v += step
    n = len(cats)
    if bar is not None:
        gap = cs.find(".//c:gapWidth", NS)
        gp = int(gap.get("val")) / 100 if gap is not None else 1.5
        gw = pw / n
        bw = gw / (len(series) + gp)
        for si, (name, vals, col) in enumerate(series):
            for i, val in enumerate(vals):
                x = pad_l + gw * i + gw * gp / (2 * (len(series) + gp)) * 1.0 + bw * si + gw / (len(series) + gp) * gp / 2 - gw * gp / (2 * (len(series) + gp))
                x = pad_l + gw * i + (gw - bw * len(series)) / 2 + bw * si
                y = Y(val)
                o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{max(0.0, Y(ymin) - y):.1f}" fill="#{col}"/>')
                if show_val:
                    fs = 13 if len(series) <= 2 else 12 if n <= 5 else 11
                    o.append(f'<text x="{x + bw / 2:.1f}" y="{y - 4:.1f}" text-anchor="middle" font-size="{fs}" fill="#334155">{val:.{dec}f}</text>')
    else:
        for name, vals, col in series:
            pts = [(X(i, n), Y(v)) for i, v in enumerate(vals)]
            o.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="#{col}" stroke-width="3"/>')
            for (x, y), v in zip(pts, vals):
                o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#{col}"/>')
                if show_val:
                    o.append(f'<text x="{x:.1f}" y="{y - 10:.1f}" text-anchor="middle" font-size="14" fill="#0F172A">{v:.{dec}f}</text>')
    for i, c in enumerate(cats):
        o.append(f'<text x="{X(i, n):.1f}" y="{H - pad_b + 20:.1f}" text-anchor="middle" font-size="{15 if n <= 5 else 12}" fill="#334155">{html.escape(c)}</text>')
    cat_title = cs.find(".//c:catAx/c:title", NS)
    if cat_title is not None:
        t = "".join(cat_title.itertext()).strip()
        o.append(f'<text x="{W / 2:.0f}" y="{H - pad_b + 44:.1f}" text-anchor="middle" font-size="14" fill="#334155">{html.escape(t)}</text>')
    if len(series) > 1:
        total = sum(len(n_) * 8 + 44 for n_, _, _ in series)
        x = (W - total) / 2
        for name, _, col in series:
            o.append(f'<rect x="{x:.0f}" y="{H - 22}" width="14" height="14" fill="#{col}"/><text x="{x + 20:.0f}" y="{H - 10}" font-size="14" fill="#334155">{html.escape(name)}</text>')
            x += len(name) * 8 + 44
    o.append("</svg>")
    return "".join(o)


def bg_color(slide):
    for part in (slide._element, slide.slide_layout._element):
        c = part.find(".//p:bg//a:srgbClr", NS)
        if c is not None:
            return c.get("val")
    return "FFFFFF"


def build_html(path):
    prs = Presentation(path)
    pages = []
    for i, slide in enumerate(prs.slides, 1):
        parts = []
        for sh in slide.slide_layout.shapes:
            if not sh.is_placeholder:
                parts.append(render_shape(sh, i))
        for sh in slide.shapes:
            parts.append(render_shape(sh, i))
        pages.append(f'<section class="s" style="background:#{bg_color(slide)}">{"".join(parts)}</section>')
    css = ("@page{size:1280px 720px;margin:0}html,body{margin:0;padding:0}"
           ".s{position:relative;width:1280px;height:720px;overflow:hidden;page-break-after:always;break-after:page}"
           ".s *{box-sizing:border-box}")
    return f"<!doctype html><meta charset='utf-8'><style>{css}</style><body>{''.join(pages)}</body>"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src = Path(args[0])
    out = Path(args[1]) if len(args) > 1 else src.with_suffix(".pdf")
    png_dir = None
    if "--png-dir" in sys.argv:
        png_dir = Path(sys.argv[sys.argv.index("--png-dir") + 1])
    page_html = build_html(src)
    html_path = src.with_suffix(".render.html")
    html_path.write_text(page_html, encoding="utf-8")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        br = pw.chromium.launch()
        pg = br.new_page(viewport={"width": 1280, "height": 720})
        pg.goto(html_path.resolve().as_uri())
        pg.wait_for_timeout(1500)
        pg.pdf(path=str(out), width="1280px", height="720px", print_background=True, margin={"top": "0", "right": "0", "bottom": "0", "left": "0"})
        if png_dir:
            png_dir.mkdir(parents=True, exist_ok=True)
            for i, el in enumerate(pg.locator("section.s").all(), 1):
                el.screenshot(path=str(png_dir / f"slide_{i:02d}.png"))
        br.close()
    html_path.unlink(missing_ok=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
