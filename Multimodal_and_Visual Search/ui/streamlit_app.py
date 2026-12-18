"""5-tab Streamlit workbench. Runs against the in-process engine OR the Flask REST API (sidebar toggle)."""
from __future__ import annotations
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image

from config.settings import get_settings
from src.data.synthetic_catalog import CATS, COLORS, COLOR_NAMES, PATTERNS, render_sku

S = get_settings()
st.set_page_config(page_title="Multimodal & Visual Search", page_icon="🔎", layout="wide")
st.markdown("""<style>
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:.72rem;font-weight:600;color:#fff}
.in{background:#2a9d6f}.out{background:#c0392b}.src-q{background:#2f6fdb}.src-f{background:#d4a017}
.card-t{font-size:.82rem;font-weight:600;line-height:1.15;margin:.2rem 0}
.small{font-size:.75rem;color:#667}
</style>""", unsafe_allow_html=True)


# ============================================================ backends
class DirectBackend:
    name = "direct"

    def __init__(self, engine): self.e = engine

    def search_image(self, img, f, top_k): return self.e.search_image(img, f, top_k)
    def search_text(self, q, f, top_k): return self.e.search_text(q, f, top_k)
    def search_composed(self, img, mod, mode, f, top_k): return self.e.search_composed(img, mod, mode, f, top_k)
    def upsert(self, img, md): return self.e.upsert(img, md)
    def health(self):
        import torch
        return dict(cuda_available=torch.cuda.is_available(), gpu=dict(name=torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None,
                    faiss=dict(backend=self.e.store.backend, index_count=self.e.store.ntotal), local_vlm=self.e.reasoner.probe(force=True))
    def vectors(self): return self.e.store.vecs, self.e.store.meta


class RestBackend:
    name = "rest"

    def __init__(self, url): self.u = url.rstrip("/")

    @staticmethod
    def _png(img):
        b = io.BytesIO(); img.convert("RGB").save(b, "PNG"); b.seek(0); return b

    def _post(self, path, **kw):
        r = requests.post(self.u + path, timeout=180, **kw)
        if not r.ok:
            raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
        j = r.json()
        if "vectors" in j:
            j["_vectors"] = {k: np.asarray(v, np.float32) for k, v in j.pop("vectors").items()}
        return j

    @staticmethod
    def _form(f, top_k): return {**{k: v for k, v in (f or {}).items() if v not in (None, "", False)}, "top_k": top_k,
                                 **({"in_stock_only": "true"} if (f or {}).get("in_stock_only") else {})}

    def search_image(self, img, f, top_k):
        return self._post("/api/v1/search/image?include_vectors=1", files={"image": ("q.png", self._png(img))}, data=self._form(f, top_k))
    def search_text(self, q, f, top_k):
        return self._post("/api/v1/search/text?include_vectors=1", json={"query": q, **self._form(f, top_k)})
    def search_composed(self, img, mod, mode, f, top_k):
        return self._post("/api/v1/search/composed?include_vectors=1", files={"image": ("q.png", self._png(img))},
                          data={**self._form(f, top_k), "modifier_text": mod, "fusion_mode": mode})
    def upsert(self, img, md):
        return self._post("/api/v1/index/upsert", files={"image": ("n.png", self._png(img))}, data={"metadata": json.dumps(md)})
    def health(self): return requests.get(self.u + "/health", timeout=20).json()
    def vectors(self):
        return np.load(S.indices_dir / "siglip_vectors.npy"), pd.read_parquet(S.indices_dir / "siglip_meta.parquet")


@st.cache_resource(show_spinner="Loading SigLIP + FAISS + CombinerNet on GPU …")
def load_engine():
    from src.engine import SearchEngine
    return SearchEngine.load(with_openclip=False)


# ============================================================ sidebar
st.sidebar.title("🔎 Visual Search")
mode_be = st.sidebar.radio("Backend", ["Direct engine (in-process)", "Flask REST API"], help="Same UI, two execution paths")
if mode_be.startswith("Direct"):
    be = DirectBackend(load_engine())
else:
    be = RestBackend(st.sidebar.text_input("API URL", S.api_url))
fusion = st.sidebar.selectbox("Composed fusion mode", ["vlm_guided", "combiner_mlp", "vector_arithmetic"])
top_k = st.sidebar.slider("Top-K", 3, 30, 10)
st.sidebar.subheader("Filters")
f_cat = st.sidebar.selectbox("Category", ["(any)"] + list(CATS))
f_col = st.sidebar.selectbox("Color", ["(any)"] + COLOR_NAMES)
f_price = st.sidebar.slider("Price range ($)", 0, 1500, (0, 1500), step=10)
f_stock = st.sidebar.checkbox("In stock only")
flt = {"category": None if f_cat == "(any)" else f_cat, "color": None if f_col == "(any)" else f_col,
       "in_stock_only": f_stock, "max_price": f_price[1] if f_price[1] < 1500 else None}
min_price = f_price[0]
try:
    h = be.health()
    st.sidebar.caption(f"GPU: {(h.get('gpu') or {}).get('name', 'CPU')} · {h['faiss']['backend']} · {h['faiss']['index_count']} SKUs")
    v = h.get("local_vlm", {})
    st.sidebar.markdown(f"VLM `{v.get('model')}`: " + ("🟢 reachable" if v.get("reachable") else "🟡 offline → SigLIP fallback"))
except Exception as ex:
    st.sidebar.error(f"backend unavailable: {ex}")
    st.stop()

vecs, meta = be.vectors()
meta_i = meta.set_index("sku_id")


# ============================================================ helpers
def load_img(rel: str) -> Image.Image:
    return Image.open(S.data_dir / rel).convert("RGB")


def cards(results, cols=4):
    results = [r for r in results if r["price"] >= min_price]
    if not results:
        st.warning("No products match the active filters.")
    for i in range(0, len(results), cols):
        row = st.columns(cols)
        for c, r in zip(row, results[i:i + cols]):
            with c:
                st.image(load_img(r["image_path"]), use_container_width=True)
                badge = '<span class="badge in">in stock</span>' if r["in_stock"] else '<span class="badge out">out of stock</span>'
                st.markdown(f'<div class="card-t">#{r["rank"]} {r["title"]}</div>'
                            f'<b>${r["price"]:.2f}</b> {badge}<div class="small">{r["sku_id"]} · score {r["score"]:.3f} · '
                            f'sim {r["similarity"]:.3f}{" · x-modal %.2f" % r["cross_modal"] if r["cross_modal"] else ""}</div>',
                            unsafe_allow_html=True)


def latency_line(res):
    st.caption("⏱ " + " · ".join(f"{k} {v:.0f}ms" for k, v in res["latency_ms"].items()))


def find(cat, color, mat=None):
    m = meta[(meta.category == cat) & (meta.color == color) & (meta.pattern == "solid")]
    if mat:
        m = m[m.material == mat]
    return m.iloc[0] if len(m) else None


PRESETS = [("Beige sofa → navy blue", ("sofas", "cream beige"), "in navy blue"),
           ("Burgundy sneaker → white leather < $130", ("sneakers", "burgundy"), "in white leather under $130"),
           ("Emerald dress → mustard yellow", ("dresses", "emerald green"), "in mustard yellow"),
           ("Charcoal armchair → terracotta", ("armchairs", "charcoal"), "in terracotta"),
           ("Black backpack → cream beige", ("backpacks", "black"), "in cream beige"),
           ("White lamp → emerald green", ("table_lamps", "white"), "in emerald green")]

st.session_state.setdefault("q_ref", None)
st.session_state.setdefault("q_mod", "in navy blue")
t1, t2, t3, t4, t5, t6 = st.tabs(["① Composed Search", "② Visual & Cross-Modal", "③ Latent Space", "④ GPU Benchmarks", "⑤ Cold-Start Onboarding", "⑥ End-to-End Flows"])

# ============================================================ Tab 1
with t1:
    st.subheader("Image + text modifier")
    pc = st.columns(6)
    for i, (lab, (cat, col), mod) in enumerate(PRESETS):
        if pc[i].button(lab, key=f"pre{i}", use_container_width=True):
            r = find(cat, col)
            if r is not None:
                st.session_state.update(q_ref=r.image_path, q_mod=mod, auto_run=True)
    c1, c2 = st.columns([1, 2])
    up = c1.file_uploader("…or upload a reference image", type=["png", "jpg", "jpeg"], key="up1")
    mod = c2.text_input("Modifier text", key="q_mod", help='e.g. "in navy blue", "same sneakers in white leather under $130"')
    ref_img = Image.open(up).convert("RGB") if up else (load_img(st.session_state.q_ref) if st.session_state.q_ref else None)
    go_btn = c2.button("Search", type="primary", disabled=ref_img is None, key="t1_search") or (st.session_state.pop("auto_run", False) and ref_img is not None)
    if ref_img is None:
        st.info("Pick a preset or upload an image.")
    if go_btn and ref_img is not None:
        with st.spinner("Reasoning + retrieving …"):
            try:
                res = be.search_composed(ref_img, mod, fusion, flt, top_k)
                st.session_state["last"] = dict(res=res, mod=mod, mode=fusion)
            except Exception as ex:
                st.error(str(ex)); res = None
    last = st.session_state.get("last")
    if ref_img is not None and last:
        res = last["res"]
        a, b, c = st.columns([1, 1.3, 3.4])
        a.markdown("**Query image**"); a.image(ref_img, use_container_width=True)
        b.markdown("**Visual reasoning**")
        an = res.get("analysis")
        if an:
            src = an["source"]
            b.markdown(f'<span class="badge {"src-q" if src == "qwen-vl" else "src-f"}">{"qwen3-vl-30b-a3b" if src == "qwen-vl" else src}</span>',
                       unsafe_allow_html=True)
            if an.get("error"):
                b.caption(f"fallback reason: {an['error']}")
            b.json({k: an.get(k) for k in ("category", "silhouette", "material", "color", "style")}, expanded=False)
            b.markdown(f"**Target caption:** _{an['target_visual_caption']}_")
            for n in an.get("notes", []):
                b.caption("🛡 " + n)
        else:
            b.info(f"`{last['mode']}`: learned residual combiner – no textual reasoning step.")
        b.markdown("**Applied hard filters**"); b.json(res["applied_filters"], expanded=True)
        with c:
            st.markdown(f"**Top-{len(res['results'])} · {last['mode']} · “{last['mod']}”**")
            cards(res["results"], 3)
            latency_line(res)

# ============================================================ Tab 2
with t2:
    st.subheader("Visual similarity & cross-modal concept search")
    kind = st.radio("Mode", ["Image → Image", "Text → Image"], horizontal=True)
    if kind == "Image → Image":
        u2 = st.file_uploader("Query image", type=["png", "jpg", "jpeg"], key="up2")
        sample = st.selectbox("…or pick a catalog item", ["-"] + meta.sku_id.tolist()[:60], key="samp2")
        qi = Image.open(u2).convert("RGB") if u2 else (load_img(meta_i.loc[sample, "image_path"]) if sample != "-" else None)
        if qi is not None:
            st.image(qi, width=180)
            if st.button("Find similar", type="primary", key="t2_similar"):
                st.session_state["t2"] = be.search_image(qi, flt, top_k)
    else:
        q = st.text_input("Describe the product", "a mustard yellow cotton a-line midi dress")
        if st.button("Search", type="primary", key="t2_text_search"):
            st.session_state["t2"] = be.search_text(q, flt, top_k)
    if st.session_state.get("t2"):
        cards(st.session_state["t2"]["results"], 5); latency_line(st.session_state["t2"])

# ============================================================ Tab 3
with t3:
    st.subheader("Latent space explorer (SigLIP image embeddings)")

    @st.cache_resource(show_spinner="Fitting 2D projection …")
    def projector(n: int):
        from src.evaluation.visualizer import project_2d
        return project_2d(vecs)
    C, tr, method = projector(len(vecs))
    by = st.radio("Color points by", ["category", "color", "material"], horizontal=True)
    fig = go.Figure()
    for val in sorted(meta[by].unique()):
        m = (meta[by] == val).values
        col = f"rgb{COLORS[val]}" if by == "color" else None
        fig.add_trace(go.Scattergl(x=C[m, 0], y=C[m, 1], mode="markers", name=val, marker=dict(size=7, opacity=.7, color=col,
                                   line=dict(width=.5, color="#888") if by == "color" else None),
                                   text=meta.title[m], hovertemplate="%{text}<extra></extra>"))
    last = st.session_state.get("last")
    vv = (last or {}).get("res", {}).get("_vectors")
    if vv:
        pts = {}
        if vv.get("image") is not None: pts["query image"] = vv["image"]
        if vv.get("text") is not None: pts["modifier / target text"] = vv["text"]
        if vv.get("fused") is not None: pts["fused composed query"] = vv["fused"]
        P = {k: tr(v)[0] for k, v in pts.items()}
        sym = {"query image": "star", "modifier / target text": "diamond", "fused composed query": "x"}
        for k, p in P.items():
            fig.add_trace(go.Scatter(x=[p[0]], y=[p[1]], mode="markers+text", text=[k], textposition="top center",
                                     name=k, marker=dict(size=18, symbol=sym[k], color="black", line=dict(width=1, color="white"))))
        if "query image" in P and "fused composed query" in P:
            fig.add_annotation(x=P["fused composed query"][0], y=P["fused composed query"][1], ax=P["query image"][0], ay=P["query image"][1],
                               xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowwidth=2)
        hits = [meta.index[meta.sku_id == r["sku_id"]][0] for r in last["res"]["results"]]
        fig.add_trace(go.Scatter(x=C[hits, 0], y=C[hits, 1], mode="markers", name="top-K results",
                                 marker=dict(size=13, symbol="circle-open", color="#d6457a", line=dict(width=2))))
        st.caption(f"Showing last Tab-1 query “{last['mod']}” ({last['mode']}); arrow = reference image → fused query.")
    else:
        st.info("Run a composed search in Tab ① to overlay query / fused vectors." if be.name == "direct" else "Run a composed search in Tab ① (REST mode).")
    fig.update_layout(height=620, title=f"{method} projection of {len(vecs)} catalog embeddings", xaxis=dict(visible=False),
                      yaxis=dict(visible=False), legend=dict(orientation="v"))
    st.plotly_chart(fig, use_container_width=True)

# ============================================================ Tab 4
with t4:
    st.subheader("GPU benchmarks & model evaluation")
    sp, cp = S.metrics_dir / "evaluation_summary.json", S.metrics_dir / "model_comparison.csv"
    if not sp.exists():
        st.warning("Run `python run_pipeline.py` first.")
    else:
        summ = json.loads(sp.read_text())
        st.caption(f"GPU: {summ.get('gpu')} · FAISS: {summ.get('faiss_backend')} · catalog {summ.get('catalog_size')} SKUs · VLM reachable during eval: "
                   f"{summ.get('vlm_status', {}).get('reachable')}")
        df = pd.read_csv(cp)
        cols = ["config", "task", "recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10", "attribute_accuracy", "latency_p50_ms", "latency_p95_ms"]
        st.markdown("#### Encoders — SigLIP vs OpenCLIP")
        st.dataframe(df[df.group == "encoder"][cols].style.format({c: "{:.3f}" for c in cols[2:8]} | {"latency_p50_ms": "{:.1f}", "latency_p95_ms": "{:.1f}"}),
                     use_container_width=True, hide_index=True)
        st.markdown("#### Composed fusion — VLM-guided vs Combiner MLP vs Vector arithmetic")
        st.dataframe(df[df.group == "fusion"][cols].style.format({c: "{:.3f}" for c in cols[2:8]} | {"latency_p50_ms": "{:.0f}", "latency_p95_ms": "{:.0f}"}),
                     use_container_width=True, hide_index=True)
        st.caption(summ.get("note", ""))
        pl = sorted(S.plots_dir.glob("*.png"))
        for i in range(0, len(pl), 2):
            cc = st.columns(2)
            for c, p in zip(cc, pl[i:i + 2]):
                c.image(str(p), caption=p.name, use_container_width=True)

# ============================================================ Tab 5
with t5:
    st.subheader("Cold-start SKU onboarding (live indexing)")
    l, r = st.columns([1, 1])
    with l:
        cat = st.selectbox("Category", list(CATS), key="n_cat")
        sil = st.selectbox("Silhouette", CATS[cat]["sil"], key="n_sil")
        mat = st.selectbox("Material", CATS[cat]["mat"], key="n_mat")
        colr = st.selectbox("Color", COLOR_NAMES, index=0, key="n_col")
        pat = st.selectbox("Pattern", PATTERNS, key="n_pat")
        sec = st.selectbox("Secondary color", COLOR_NAMES, index=7, key="n_sec")
        price = st.number_input("Price ($)", 1.0, 5000.0, 249.0)
        margin = st.slider("Margin", 0.05, 0.6, 0.3)
        instock = st.checkbox("In stock", True)
        title = st.text_input("Title", f"New {colr.title()} {mat.title()} {sil.title()}")
        file5 = st.file_uploader("Upload image (or use procedural preview)", type=["png", "jpg", "jpeg"], key="up5")
        if st.button("Generate procedural preview"):
            row = dict(sku_id="SKU-9999", category=cat, silhouette=sil, material=mat, color=colr, secondary_color=sec, pattern=pat)
            p = S.cache_dir / "preview.png"; render_sku(row, p)
            st.session_state["preview"] = str(p)
    img5 = Image.open(file5).convert("RGB") if file5 else (Image.open(st.session_state["preview"]).convert("RGB") if st.session_state.get("preview") else None)
    with r:
        if img5 is not None:
            st.image(img5, width=300)
            if st.button("Index to GPU vector store", type="primary"):
                md = dict(title=title, category=cat, silhouette=sil, material=mat, color=colr, secondary_color=sec, pattern=pat,
                          price=price, margin=margin, in_stock=instock, description=f"Cold-start {title}")
                out = be.upsert(img5, md)
                st.session_state["new_sku"] = out["sku_id"]; st.session_state["new_img"] = img5
                st.success(f"Indexed **{out['sku_id']}** · index size {out['index_size']} · {out['latency_ms']} ms")
        else:
            st.info("Upload an image or generate a preview.")
        if st.session_state.get("new_sku"):
            st.markdown("**Verify retrieval** (Tab ① / ② will also find it):")
            if st.button("Image search with the new image"):
                res = be.search_image(st.session_state["new_img"], None, 5)
                top = res["results"][0]
                st.write(f"Top-1: **{top['sku_id']}** ({top['title']}) — {'✅ new SKU retrieved' if top['sku_id'] == st.session_state['new_sku'] else '⚠️ not top-1'}")
                cards(res["results"], 5)
            st.caption("Server-side files for the new SKU are written under outputs/data/images and the FAISS index is re-persisted.")


# ============================================================ Tab 6
with t6:
    from src.flows import FLOWS, load_report, run_all_flows, save_report, trace
    st.subheader("End-to-end flows - metrics at every stage")
    rep = load_report()
    direct = isinstance(be, DirectBackend)
    if st.button("Recompute flows report (≈3 min with live VLM)", disabled=not direct,
                 help="Runs all 7 flows over the benchmark queries (direct-engine mode only)"):
        from src.evaluation.visualizer import plot_flows
        with st.spinner("Running flows A-G ..."):
            qs = json.loads((S.data_dir / "queries.json").read_text())
            rep = run_all_flows(be.e, qs); save_report(rep); plot_flows(rep)
        st.success("flows_report.json updated")
    if not rep:
        st.warning("No flows report yet - run `python -m src.flows --readme` or click recompute."); st.stop()
    sy = rep["system"]
    st.caption(f"GPU {sy['gpu']} · {sy['amp_dtype']} · FAISS `{sy['faiss_backend']}` · {sy['catalog_size']} SKUs · peak VRAM {sy['peak_vram_gb']} GB · "
               f"local VLM reachable during run: **{sy['vlm_status']['reachable']}** · {sy['total_runtime_s']} s total. {sy['note']}")
    ov = pd.DataFrame(rep["overall"]).drop(columns=["flow", "elapsed_s"])
    num = ["candidate_recall_at_50", "recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10", "attribute_accuracy"]
    for c in num:
        ov[c] = pd.to_numeric(ov[c], errors="coerce")
    ov["name"] = ov["name"].str.replace(r"^\w · ", "", regex=True)
    ov = ov.rename(columns={"name": "flow", "n_queries": "n", "candidate_recall_at_50": "ANN R@50", "recall@1": "R@1", "recall@5": "R@5", "recall@10": "R@10",
                            "mrr@10": "MRR@10", "ndcg@10": "NDCG@10", "attribute_accuracy": "attr.acc", "latency_p50_ms": "p50 ms",
                            "latency_p95_ms": "p95 ms", "dominant_stage": "slowest stage"})
    st.markdown("#### Overall scorecard")
    fmt3 = lambda x: "–" if pd.isna(x) else f"{x:.3f}"  # noqa: E731
    st.dataframe(ov.style.format({c: fmt3 for c in ["ANN R@50", "R@1", "R@5", "R@10", "MRR@10", "NDCG@10", "attr.acc"]} | {"p50 ms": "{:.0f}", "p95 ms": "{:.0f}"}),
                 use_container_width=True, hide_index=True)
    ofp = S.plots_dir / "flows_overview.png"
    if ofp.exists():
        st.image(str(ofp), use_container_width=True)
    ft = st.tabs([f["id"] + " · " + f["name"].split("·", 1)[1].strip()[:26] for f in rep["flows"]])
    for tab, f in zip(ft, rep["flows"]):
        with tab:
            st.markdown(f"### {f['name']}"); st.write(f["description"])
            if f.get("skipped"):
                st.info("Skipped: " + f["skipped"]); continue
            st.graphviz_chart(f["diagram"]["dot"], use_container_width=True)
            st.markdown(f"**Metrics at every stage** (n = {f['n_queries']})")
            rows = [{"stage": m["stage"], "p50 ms": m["p50_ms"], "p95 ms": m["p95_ms"],
                     "metrics": " · ".join(f"{k} = {v:.3f}" if isinstance(v, float) else f"{k} = {v}" for k, v in m["metrics"].items())} for m in f["stage_metrics"]]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            for e in f["examples"]:
                q = e["query"]
                st.markdown(f"**Example {e['example']}** · `{e['qid']}` · "
                            f"“{q.get('modifier') or q.get('text') or q.get('note') or 'noisy crop of a catalog image'}” · **{e['verdict']}** · {e['total_ms']:.0f} ms")
                ip = ROOT / e["image"]
                if ip.exists():
                    st.image(str(ip), use_container_width=True)
                st.dataframe(pd.DataFrame([{"stage": x["name"], "ms": round(x["ms"], 1),
                                            "output": "; ".join(f"{k}={v}" for k, v in x["info"].items() if v not in (None, "", []))} for x in e["stages"]]),
                             use_container_width=True, hide_index=True)
    st.markdown("---\n#### Live tracer")
    if not direct:
        st.info("The live tracer needs the in-process engine - switch Backend to *Direct engine* in the sidebar.")
    else:
        lf = st.selectbox("Flow", [k for k in FLOWS if k != "G"], format_func=lambda k: FLOWS[k]["name"], key="lt_flow")
        kind = FLOWS[lf]["kind"]
        qd: dict = {}
        if kind == "text":
            qd = {"text": st.text_input("Query text", "a charcoal leather high-top sneaker", key="lt_txt")}
        else:
            lc1, lc2 = st.columns(2)
            sku = lc1.selectbox("Reference catalog SKU", meta.sku_id.tolist(), index=min(10, len(meta) - 1), key="lt_sku")
            qimg = lc1.file_uploader("…or upload", type=["png", "jpg"], key="lt_up")
            qd["image"] = Image.open(qimg).convert("RGB") if qimg else load_img(meta_i.loc[sku, "image_path"])
            lc1.image(qd["image"], width=140)
            if kind == "composed":
                qd["modifier"] = lc2.text_input("Modifier", "in navy blue under $900", key="lt_mod")
        if st.button("Trace", type="primary", key="lt_go"):
            with st.spinner("tracing ..."):
                tr = trace(be.e, lf, qd)
            st.dataframe(pd.DataFrame([{"stage": x["name"], "ms": round(x["ms"], 2),
                                        "output": "; ".join(f"{k}={v}" for k, v in x["info"].items() if v not in (None, "", []))} for x in tr["stages"]]),
                         use_container_width=True, hide_index=True)
            st.caption(f"total {tr['total_ms']:.0f} ms · applied filters {tr['applied_filters']}")
            cards([dict(r, rank=i + 1, similarity=r["score"], cross_modal=0.0, image_path=meta_i.loc[r["sku_id"], "image_path"]) for i, r in enumerate(tr["results"])], 5)
