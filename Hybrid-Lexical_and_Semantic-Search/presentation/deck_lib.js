/* Shared theme, slide layouts and drawing helpers for build_deck.js */
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");

const THEME = {
  name: "Hybrid Search Ink",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0F172A", lt1: "FFFFFF", dk2: "334155", lt2: "F1F5F9",
    accent1: "2563EB", accent2: "D97706", accent3: "059669", accent4: "DB2777", accent5: "7C3AED", accent6: "0D9488",
    hlink: "2563EB", folHlink: "7C3AED",
  },
};
const HEX = THEME.colors;
// one colour per retrieval method, used on every chart and table so a colour always means the same model
const MC = { bm25: "2563EB", splade: "7C3AED", dense: "D97706", hybrid_bm25: "059669", hybrid_splade: "0D9488", hybrid_bm25_rerank: "DB2777" };
const ML = { bm25: "BM25", splade: "SPLADE", dense: "BGE dense", hybrid_bm25: "Hybrid RRF (BM25)", hybrid_splade: "Hybrid RRF (SPLADE)", hybrid_bm25_rerank: "Hybrid + Reranker" };
const MK = Object.keys(ML);

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "GPU Hybrid Lexical + Semantic Search - end-to-end flow, models and metrics";
pres.author = "Hybrid Search Platform project";
pres.subject = "BM25, SPLADE, BGE + FAISS, RRF and cross-encoder reranking compared across a five-flow pipeline";
const C = pres.SchemeColor;
const W = 13.333, H = 7.5, MX = 0.6, CW = W - 2 * MX;
const FOOT = "GPU Hybrid Lexical + Semantic Search  |  End-to-end flow, models and metrics";

pres.defineSlideMaster({
  title: "DARK", background: { color: HEX.dk1 }, objects: [],
  slideNumber: { x: W - 1.1, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4 === undefined ? "94A3B8" : "94A3B8", align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: HEX.lt1 },
  objects: [
    { text: { text: FOOT, options: { x: MX, y: 7.0, w: 9, h: 0.3, fontSize: 10, color: "64748B", margin: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.55, w: CW, h: 0.75, fontSize: 28, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: W - 1.1, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: "64748B", align: "right" },
});

// ------------------------------------------------------------------ number helpers
const f1 = (x) => Number(x).toFixed(1);
const f2 = (x) => Number(x).toFixed(2);
const f3 = (x) => Number(x).toFixed(3);
const n0 = (x) => Math.round(Number(x)).toLocaleString("en-US");
const pc = (x) => `${Number(x).toFixed(1)}%`;
const shadow = () => ({ type: "outer", color: "0F172A", blur: 8, offset: 2, angle: 90, opacity: 0.12 });

// ------------------------------------------------------------------ drawing helpers
function card(slide, x, y, w, h, o = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.08, fill: { color: o.fill || HEX.lt2 }, line: { color: o.line || "E2E8F0", width: 0.75 },
    shadow: o.noShadow ? undefined : shadow(), objectName: o.name || "card",
  });
}
function text(slide, t, x, y, w, h, o = {}) {
  slide.addText(t, { x, y, w, h, fontSize: 14, color: HEX.dk1, valign: "top", margin: 0, isTextBox: true, ...o });
}
function label(slide, t, x, y, w, color = HEX.accent1, size = 12) {
  slide.addText(t.toUpperCase(), { x, y, w, h: 0.28, fontSize: size, bold: true, color, charSpacing: 1, margin: 0, isTextBox: true });
}
function bullets(slide, items, x, y, w, h, size = 15, color = HEX.dk1, gap = 6) {
  const runs = items.map((t, i) => {
    const o = { bullet: { indent: 16 }, breakLine: i < items.length - 1, paraSpaceAfter: gap };
    return typeof t === "string" ? { text: t, options: o } : { text: t.text, options: { ...o, ...t.options } };
  });
  slide.addText(runs, { x, y, w, h, fontSize: size, color, valign: "top", margin: 0, isTextBox: true });
}
function stat(slide, x, y, w, h, value, lab, color = HEX.accent1, valSize = 30, dark = false) {
  card(slide, x, y, w, h, { name: "stat card", fill: dark ? "1E293B" : undefined, line: dark ? "334155" : undefined, noShadow: dark });
  slide.addText(value, { x: x + 0.15, y: y + 0.08, w: w - 0.3, h: h * 0.52, fontSize: valSize, bold: true, color, fontFace: "Cambria", valign: "middle", margin: 0, isTextBox: true });
  slide.addText(lab, { x: x + 0.15, y: y + h * 0.58, w: w - 0.3, h: h * 0.38, fontSize: 12, color: dark ? "CBD5E1" : HEX.dk2, valign: "top", margin: 0, isTextBox: true });
}
function pill(slide, t, x, y, w, color, o = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.3, rectRadius: 0.15, fill: { color }, line: { color, width: 0 }, objectName: "pill" });
  slide.addText(t, { x, y, w, h: 0.3, fontSize: o.size || 11, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
}
function arrow(slide, x1, y1, x2, y2, color = "94A3B8", width = 1.75) {
  const x = Math.min(x1, x2), y = Math.min(y1, y2);
  slide.addShape(pres.shapes.LINE, {
    x, y, w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipH: x2 < x1, flipV: y2 < y1,
    line: { color, width, endArrowType: "triangle" }, objectName: "arrow",
  });
}
function box(slide, x, y, w, h, title, sub, color, o = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: o.fill || color }, line: { color, width: o.line === undefined ? 0 : o.line }, objectName: o.name || "flow box" });
  const tc = o.textColor || "FFFFFF";
  slide.addText(title, { x: x + 0.08, y: y + 0.05, w: w - 0.16, h: sub ? h * 0.5 : h - 0.1, fontSize: o.size || 14, bold: true, color: tc, align: "center", valign: sub ? "bottom" : "middle", margin: 0, isTextBox: true });
  if (sub) slide.addText(sub, { x: x + 0.08, y: y + h * 0.52, w: w - 0.16, h: h * 0.44, fontSize: o.subSize || 11, color: o.subColor || "E2E8F0", align: "center", valign: "top", margin: 0, isTextBox: true });
}

function mix(hex, t, base = "FFFFFF") { // blend `hex` over `base`, t in 0..1
  const p = (h) => [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
  const a = p(hex), b = p(base);
  return a.map((v, i) => Math.round(b[i] + (v - b[i]) * t).toString(16).padStart(2, "0")).join("").toUpperCase();
}

/** Table: rows[0] is the header. Cells: string | {text, options}. */
function table(slide, rows, colW, x, y, o = {}) {
  const fs = o.fontSize || 12;
  const body = rows.map((r, ri) => r.map((c, ci) => {
    const cell = typeof c === "object" && c !== null && c.text !== undefined ? c : { text: String(c) };
    const opt = { fontSize: fs, color: HEX.dk1, valign: "middle", border: { type: "solid", pt: 0.5, color: "E2E8F0" }, margin: [0.03, 0.08, 0.03, 0.08], ...(cell.options || {}) };
    if (ri === 0) { opt.bold = true; opt.color = "FFFFFF"; opt.fill = { color: o.headFill || HEX.dk1 }; }
    else if (!opt.fill && ri % 2 === 0) opt.fill = { color: "F8FAFC" };
    if (ci === 0 && ri > 0 && o.boldFirst !== false) opt.bold = true;
    return { text: cell.text, options: opt };
  }));
  slide.addTable(body, { x, y, w: colW.reduce((a, b) => a + b, 0), colW, rowH: o.rowH, autoPage: false, fontFace: o.fontFace });
}

/** Standard chart options so every chart in the deck looks the same. */
function chartBase(extra = {}) {
  return {
    catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
    valGridLine: { color: "E2E8F0", size: 0.5 }, catGridLine: { style: "none" },
    showLegend: false, dataLabelFontSize: 9, dataLabelColor: HEX.dk1, ...extra,
  };
}

async function fitSize(file, maxW, maxH) {
  const m = await sharp(file).metadata();
  const r = Math.min(maxW / m.width, maxH / m.height);
  return { w: m.width * r, h: m.height * r };
}
async function picture(slide, file, x, y, maxW, maxH, o = {}) {
  const s = await fitSize(file, maxW, maxH);
  const px = o.alignRight ? x + maxW - s.w : x;
  const py = o.top ? y : y + (maxH - s.h) / 2;
  slide.addImage({ path: file, x: px, y: py, w: s.w, h: s.h, altText: o.alt || path.basename(file), objectName: o.alt || path.basename(file) });
  slide.addShape(pres.shapes.RECTANGLE, { x: px, y: py, w: s.w, h: s.h, fill: { color: "FFFFFF", transparency: 100 }, line: { color: "CBD5E1", width: 1 }, objectName: "image frame" });
  return { x: px, y: py, ...s };
}

// ------------------------------------------------------------------ slide factories
const marks = {};
function begin(name) { marks[name] = pres.slides.length + 1; pres.addSection({ title: name }); }
function content(sectionTitle, title, eyebrow, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle });
  s.addText(title, { placeholder: "title" });
  if (eyebrow) s.addText(eyebrow.toUpperCase(), { x: MX, y: 0.3, w: 8, h: 0.25, fontSize: 11, bold: true, color: HEX.accent1, charSpacing: 1, margin: 0, isTextBox: true });
  if (notes) s.addNotes(notes);
  return s;
}
function divider(sectionTitle, number, headline, blurb, notes) {
  begin(sectionTitle);
  const s = pres.addSlide({ masterName: "DARK", sectionTitle });
  s.addText(number, { x: MX, y: 1.6, w: 4, h: 1.7, fontSize: 96, bold: true, color: HEX.accent3, fontFace: "Cambria", margin: 0, isTextBox: true });
  s.addText(headline, { x: MX, y: 3.45, w: CW, h: 1.0, fontSize: 40, bold: true, color: "FFFFFF", fontFace: "Cambria", margin: 0, valign: "top", isTextBox: true });
  s.addText(blurb, { x: MX, y: 4.55, w: 10.5, h: 1.2, fontSize: 18, color: "CBD5E1", margin: 0, valign: "top", isTextBox: true });
  if (notes) s.addNotes(notes);
  return s;
}

module.exports = {
  fs, path, pres, C, HEX, THEME, MC, ML, MK, W, H, MX, CW,
  f1, f2, f3, n0, pc, shadow, card, text, label, bullets, stat, pill, arrow, box, mix, table, chartBase, picture, begin, content, divider, marks,
};
