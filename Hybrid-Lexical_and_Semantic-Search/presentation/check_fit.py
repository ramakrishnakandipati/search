"""Estimate text overflow in a .pptx using real font metrics (no renderer available).
Usage: python check_fit.py deck.pptx      Flags text boxes / table rows whose estimated height exceeds their box."""
import sys
from pathlib import Path
from PIL import ImageFont
from pptx import Presentation
from pptx.util import Emu

FONTS = Path("C:/Windows/Fonts")
FILES = {("calibri", False): "calibri.ttf", ("calibri", True): "calibrib.ttf", ("cambria", False): "cambria.ttc",
         ("cambria", True): "cambriab.ttf", ("courier new", False): "cour.ttf", ("courier new", True): "courbd.ttf"}
_cache = {}


def font(name, bold, size):
    key = (name.lower(), bool(bold))
    f = FILES.get(key) or FILES.get((name.lower(), False)) or "calibri.ttf"
    k = (f, round(size * 4))
    if k not in _cache:
        _cache[k] = ImageFont.truetype(str(FONTS / f), max(1, round(size * 4)))  # 4x for precision
    return _cache[k]


def text_w(txt, name, bold, size):
    return font(name, bold, size).getlength(txt) / 4.0


def wrap_lines(text, width, name, bold, size):
    lines = 0
    for para in text.split("\n"):
        words = para.split(" ")
        cur = ""
        n = 1
        for w in words:
            t = (cur + " " + w).strip()
            if text_w(t, name, bold, size) <= width or not cur:
                cur = t
            else:
                n += 1
                cur = w
        lines += n
    return lines


def para_info(p, default_font="Calibri"):
    runs = p.runs
    txt = "".join(r.text for r in runs) if runs else p.text
    size = 14.0
    bold = False
    name = default_font
    for r in runs:
        if r.font.size:
            size = r.font.size.pt
        bold = bool(r.font.bold)
        if r.font.name:
            name = r.font.name
        break
    return txt, size, bold, name


def body_est(tf, width_pt, theme_head="Cambria"):
    total = 0.0
    paras = tf.paragraphs
    for p in paras:
        txt, size, bold, name = para_info(p)
        pPr = p._p.pPr
        marL = int(pPr.get("marL", 0)) / 12700 if pPr is not None else 0
        spc_aft = 0.0
        if pPr is not None:
            sa = pPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}spcAft")
            if sa is not None:
                pts = sa.find("{http://schemas.openxmlformats.org/drawingml/2006/main}spcPts")
                if pts is not None:
                    spc_aft = int(pts.get("val")) / 100
        lines = wrap_lines(txt, max(10, width_pt - marL), name, bold, size) if txt else 1
        total += lines * size * 1.2 + spc_aft
    return total


def main(path):
    prs = Presentation(path)
    bad = 0
    for si, slide in enumerate(prs.slides, 1):
        for sh in slide.shapes:
            if sh.has_text_frame and sh.text_frame.text.strip() and 'Slide Number' not in sh.name:
                bp = sh.text_frame._txBody.bodyPr
                l = int(bp.get("lIns", 91440)) / 12700; r = int(bp.get("rIns", 91440)) / 12700
                t = int(bp.get("tIns", 45720)) / 12700; b = int(bp.get("bIns", 45720)) / 12700
                w = sh.width / 12700 - l - r
                h = sh.height / 12700 - t - b
                est = body_est(sh.text_frame, w)
                if est > h * 1.03 + 1:
                    bad += 1
                    print(f"[slide {si}] TEXT overflow est {est:.0f}pt > box {h:.0f}pt ({sh.name}): {sh.text_frame.text[:60]!r}")
            if sh.has_table:
                tbl = sh.table
                top = sh.top / 914400
                total = 0.0
                for ri, row in enumerate(tbl.rows):
                    rh = 0.0
                    for ci, cell in enumerate(row.cells):
                        tcPr = cell._tc.tcPr
                        ml = int(tcPr.get("marL", 91440)) / 12700 if tcPr is not None else 7.2
                        mr = int(tcPr.get("marR", 91440)) / 12700 if tcPr is not None else 7.2
                        mt = int(tcPr.get("marT", 45720)) / 12700 if tcPr is not None else 3.6
                        mb = int(tcPr.get("marB", 45720)) / 12700 if tcPr is not None else 3.6
                        wpt = tbl.columns[ci].width / 12700 - ml - mr
                        est = body_est(cell.text_frame, wpt) + mt + mb
                        rh = max(rh, est)
                    total += max(rh, row.height / 12700)
                bottom = top + total / 72
                flag = "OVER" if bottom > 6.95 else "ok"
                if flag == "OVER":
                    bad += 1
                print(f"[slide {si}] table bottom ~{bottom:.2f}in ({flag}) rows={len(tbl.rows)}") if flag == "OVER" or "-v" in sys.argv else None
    print("issues:", bad)


def overlaps(path):
    prs = Presentation(path)
    n = 0
    for si, slide in enumerate(prs.slides, 1):
        boxes = []
        for sh in slide.shapes:
            if "Slide Number" in sh.name:
                continue
            kind = None
            if sh.shape_type == 13:
                kind = "pic"
            elif sh.has_text_frame and sh.text_frame.text.strip():
                bp = sh.text_frame._txBody.bodyPr
                l = int(bp.get("lIns", 91440)) / 12700; r = int(bp.get("rIns", 91440)) / 12700
                t = int(bp.get("tIns", 45720)) / 12700; b = int(bp.get("bIns", 45720)) / 12700
                est = (body_est(sh.text_frame, sh.width / 12700 - l - r) + t + b) / 72
                kind = "txt"
                top = sh.top / 914400
                va = bp.get("anchor", "t")
                h_in = sh.height / 914400
                # visible extent: anchored text occupies est inches inside the box
                if va == "ctr":
                    top = top + (h_in - est) / 2
                elif va == "b":
                    top = top + h_in - est
                boxes.append((kind, sh.name, sh.left / 914400, top, sh.width / 914400, min(est, h_in) if est <= h_in else est, sh.text_frame.text[:30]))
                continue
            elif sh.has_chart if hasattr(sh, "has_chart") else False:
                kind = "chart"
            elif sh.has_table if hasattr(sh, "has_table") else False:
                kind = "table"
            if kind:
                boxes.append((kind, sh.name, sh.left / 914400, sh.top / 914400, sh.width / 914400, sh.height / 914400, kind))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] == "txt" and b[0] == "txt" and False:
                    continue
                ix = min(a[2] + a[4], b[2] + b[4]) - max(a[2], b[2])
                iy = min(a[3] + a[5], b[3] + b[5]) - max(a[3], b[3])
                if ix > 0.05 and iy > 0.05 and ix * iy > 0.04:
                    n += 1
                    print(f"[slide {si}] OVERLAP {a[0]}:{a[6]!r} x {b[0]}:{b[6]!r} ({ix:.2f} x {iy:.2f} in)")
    print("overlaps:", n)


if __name__ == "__main__":
    main(sys.argv[1])
    overlaps(sys.argv[1])
