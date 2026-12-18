"""Splice the architecture / pipeline / model-comparison sections into README.md from outputs/metrics (idempotent)."""
import json, re
from pathlib import Path
R = Path(__file__).resolve().parents[1]
M = R / "outputs" / "metrics"
fr = json.loads((M / "flows_report.json").read_text(encoding="utf-8"))
mc = json.loads((M / "model_comparison_flows.json").read_text(encoding="utf-8"))
OV = {o["flow"]: o for o in fr["overall"]}
FL = {f["id"]: f for f in fr["flows"]}
F = mc["facts"]; E = mc["encoders"]; base = mc["baseline_image_only_composed"]
g = lambda v, d=3: "-" if v is None else f"{v:.{d}f}"
sm = lambda k, key, m: next((s["metrics"].get(m) for s in FL[k]["stage_metrics"] if key in s["stage"]), None)

ARCH = '''## Architecture

The system has an **offline build path** (create data, embeddings, indices, a trained combiner, metrics) and an **online request path** (one query in, ranked SKUs and per-stage timings out). Both share the same encoder, index and re-ranker code in `src/`.

### System architecture (components and who talks to whom)
```mermaid
flowchart TB
  subgraph Clients
    UI[Streamlit workbench<br/>6 tabs]
    CURL[curl / any HTTP client]
  end
  subgraph Service[Serving layer]
    API[Flask API + Flasgger<br/>/apidocs]
    ENG[SearchEngine<br/>image / text / composed / upsert]
  end
  subgraph Models[GPU models]
    SIG[SigLIP so400m-384<br/>1152-d, bf16]
    OCL[OpenCLIP ViT-L-14<br/>768-d, benchmark only]
    CMB[CombinerNet<br/>14.6M params]
  end
  subgraph Ext[Local VLM]
    VLM[Qwen3-VL-30B-A3B<br/>LM Studio :1234]
    FB[SigLIP probe + regex<br/>offline fallback]
  end
  subgraph Store[Index and ranking]
    FAISS[FAISS HNSW<br/>top-50 candidates]
    FLT[Hard filters]
    RR[Re-ranker]
  end
  subgraph Art[outputs/]
    DATA[(data, indices, models,<br/>metrics, plots, screenshots)]
  end
  UI -->|direct import or REST| ENG
  UI --> API
  CURL --> API --> ENG
  ENG --> SIG
  ENG --> CMB
  ENG -->|vlm_guided| VLM
  VLM -.unreachable.-> FB
  ENG --> FAISS --> FLT --> RR --> ENG
  OCL -.benchmark.-> FAISS
  FAISS <--> DATA
  CMB <--> DATA
```

### Query-time architecture (what happens to one request)
```mermaid
flowchart LR
  subgraph Q[Query]
    QI[Image] --- QT[Text] --- QC[Image + modifier]
  end
  QI --> ENC[SigLIP so400m-384<br/>CUDA bf16/fp16 · L2 norm · disk cache]
  QT --> ENC
  QC --> FUS{Fusion mode}
  FUS -->|vlm_guided| VLM[qwen3-vl-30b-a3b<br/>local OpenAI-compatible<br/>Pydantic JSON → caption + hard filters]
  VLM -.unreachable.-> FB[SigLIP zero-shot probe<br/>+ regex parser]
  FUS -->|combiner_mlp| CMB[CombinerNet residual MLP<br/>InfoNCE, CUDA]
  FUS -->|vector_arithmetic| ARI[αz_img + βz_tgt − γz_src]
  VLM --> ENC
  FB --> ENC
  ENC --> ANN[FAISS ANN top-50<br/>faiss-gpu if present,<br/>else faiss-cpu HNSW]
  CMB --> ANN
  ARI --> ANN
  ANN --> FLT[Hard filters<br/>stock · category · color · max_price]
  FLT --> RR[Re-rank: SigLIP sigmoid match<br/>+ margin / stock score]
  RR --> OUT[Top-K SKUs + latency breakdown]
  OC[OpenCLIP ViT-L-14<br/>benchmark only] -.-> ANN
```

### Offline build pipeline (`python run_pipeline.py`)
```mermaid
flowchart LR
  A[1 Generate<br/>540 SKUs + 120 queries] --> B[2 Encode<br/>SigLIP + OpenCLIP<br/>disk cache]
  B --> C[3 Index<br/>FAISS HNSW x2]
  B --> D[4 Train CombinerNet<br/>held-out groups excluded]
  C --> E[5 Evaluate<br/>all modes, 120 queries]
  D --> E
  E --> F[6 Plots + metrics<br/>outputs/]
```
| Step | What happens | Output |
|---|---|---|
| 1 Generate | Pillow renders 384x384 images for 540 SKUs (6 categories x 2 silhouettes x 3 materials x colours/patterns); builds 40 image, 40 text, 40 composed queries with ground truth | `outputs/data/{catalog.parquet, images/, queries.json}` |
| 2 Encode | SigLIP (1152-d) and OpenCLIP (768-d) image embeddings, bf16 autocast, batch 32, L2-normalised, cached by file hash | `outputs/cache/*.npy` |
| 3 Index | `IndexHNSWFlat` (M=32, efConstruction=200, efSearch=128, inner product) per encoder; metadata parquet; `id_map.json` | `outputs/indices/*.faiss` |
| 4 Train | CombinerNet with InfoNCE over the train-pool catalog; 36 (category, silhouette, material) groups split 27 train / 9 held-out | `outputs/models/cir_combiner_best.pt`, `model_metadata.json` |
| 5 Evaluate | Recall@1/5/10, MRR@10, NDCG@10, attribute accuracy, p50/p95 latency per config | `outputs/metrics/evaluation_summary.json`, `model_comparison.csv` |
| 6 Plot | Recall, latency breakdown, training loss, UMAP latent space | `outputs/plots/*.png` |

### Online request flow, step by step
Every search is **encode -> (reason / fuse, composed only) -> ANN -> hard filters -> re-rank**. The modes differ only in the middle.

| # | Stage | Image -> Image | Text -> Image | Composed (image + modifier) |
|---|---|---|---|---|
| 1 | Encode | SigLIP image tower -> 1152-d unit vector | SigLIP text tower -> 1152-d | SigLIP image tower on the reference photo |
| 2 | Reason / fuse | - | - | one of three engines (below) builds the search vector and, for the VLM, the filters |
| 3 | ANN retrieval | top-50 by inner product (HNSW) | same | same, with the fused vector |
| 4 | Hard filters | in-stock (+ category / colour / price if given) | same | price from the modifier; VLM adds category + colour (guarded) |
| 5 | Re-rank | cosine + margin/stock tie-breakers | (1-0.35)*cos + 0.35*sigmoid(text,image) + tie-breakers | cosine + tie-breakers (cross-modal weight 0) |
| 6 | Output | top-K cards, scores, ms per stage | same | + VLM analysis, caption, applied filters |

Why the stages are separate: business rules are exact and cheap (a mask over metadata after ANN, over-fetching until K results survive); semantics are approximate and costly. Keeping them apart lets the flow report say *which stage* lost a target.

#### Stage diagrams
**Stage 1 - Encode**
```mermaid
flowchart LR
  I[PIL image or text] --> P[Processor<br/>resize 384 / tokenise]
  P --> M[SigLIP tower<br/>bf16 autocast]
  M --> N[L2 normalise]
  N --> C{cached?}
  C -->|image file hash| D[(outputs/cache)]
  C --> V[unit vector 1152-d]
```
**Stage 2 - Reason / fuse (composed only)**
```mermaid
flowchart TD
  X[reference image + modifier text] --> M{fusion_mode}
  M -->|vlm_guided| V[Qwen3-VL JSON:<br/>category, colour, material, caption, filters]
  V -->|valid| G[Guard rails:<br/>probe vs VLM category,<br/>material only if user named it]
  V -.down / invalid x2.-> FB[SigLIP probe + regex]
  G --> Q1[q = norm alpha*z_img + beta*z_caption]
  FB --> Q1
  M -->|combiner_mlp| Q2[q = CombinerNet z_img, z_text]
  M -->|vector_arithmetic| Q3[q = norm alpha*z_img + beta*z_target - gamma*z_source]
  Q1 --> OUT[search vector + filters]
  Q2 --> OUT
  Q3 --> OUT
```
**Stage 3-4 - ANN, then hard filters**
```mermaid
flowchart LR
  Q[search vector] --> H[HNSW search<br/>top-50]
  H --> F{filters<br/>stock, category, colour,<br/>material, max_price}
  F -->|pool >= K| P[pool]
  F -->|pool < K| O[over-fetch, widen k] --> H
```
**Stage 5 - Re-rank**
```mermaid
flowchart LR
  P[pool + cosine scores] --> S["score = (1-w)*cos + w*sigmoid(scale*cos+bias)<br/>+ 0.01*margin - 0.02*out_of_stock"]
  S --> T[sort, take top-K]
  T --> R[results + per-stage ms]
```

### The three composed engines
| Engine | How it builds the query | Needs | Strength | Weakness |
|---|---|---|---|---|
| `vlm_guided` | Qwen3-VL reads photo + modifier, returns JSON (attributes, target caption, hard filters); query = norm(alpha*z_img + beta*z_caption) | local VLM server | interpretable; filters guard intent | slowest (~1.3 s); filters can drop the target |
| `combiner_mlp` | residual MLP: out = norm(img + gate*delta(img, txt) + W*txt), trained with InfoNCE | training triplets (5,249) | most accurate, ms-level | only learns the task family it was trained on |
| `vector_arithmetic` | norm(alpha*z_img + beta*z_target - gamma*z_source), SLERP helper | nothing | training-free baseline | reference colour still dominates the image vector |

### Guard rails and fallbacks
* The VLM once labelled a compact loveseat an "armchair" (hard category filter removed the target) and added a "fabric" material filter nobody asked for. Fix: the SigLIP zero-shot probe overrides a disagreeing VLM category, and material is a hard filter only if the modifier names a material (vlm_guided Recall@10 0.50 -> 0.90). In flow C the guard fired on {guard} of queries.
* Failure ladder: valid JSON -> one stricter retry -> SigLIP probe + regex (response carries `source=fallback` and the reason). Flow D exercises this real path.
* faiss-gpu has no Windows wheel, so `IndexHNSWFlat` on CPU is the real path here; the GPU flat index is guarded.

'''

RES = f'''## Results (120 benchmark queries, 540 SKUs, RTX 3090)
Relevance = hit-rate style Recall@K (any relevant SKU in top-K); MRR/NDCG@10 binary relevance; attribute accuracy = fraction of expected attributes matched by the top-1. Three levels of metrics are reported: **overall** (this section and the flows scorecard), **flow** (7 end-to-end journeys) and **stage** (inside each flow, below).

### Overall benchmark (all 120 queries, no stock rule)
'''  # table + notes appended from existing README text below

CMP = f'''
## Model comparison in detail
### Model inventory
| Model / engine | Role | Params | Dim | Precision / device | Trained here | Flows |
|---|---|---|---|---|---|---|
| SigLIP so400m-patch14-384 | primary encoder (sigmoid loss) | {F['siglip']['params_m']:.0f} M | {F['siglip']['dim']} | bf16, GPU (~{F['siglip']['vram_gb']} GB) | no | A-G |
| OpenCLIP ViT-L-14 laion2b | benchmark encoder (softmax loss) | {F['openclip']['params_m']:.0f} M | {F['openclip']['dim']} | autocast, GPU (~{F['openclip']['vram_gb']} GB) | no | A, B (benchmark) |
| CombinerNet | residual composed-retrieval net | {F['combiner']['params_m']} M | {F['combiner']['dim']} | bf16, GPU | yes (InfoNCE, ~15 s) | E |
| Qwen3-VL-30B-A3B-Instruct | local VLM (reads image + modifier, writes JSON) | 30 B (MoE, ~3 B active) | - | LM Studio :1234 | no | C |
| SigLIP probe + regex | offline fallback / guard | reuses SigLIP | - | GPU + CPU | no | D, F, guard in C |
| vector arithmetic (+SLERP) | training-free composed baseline | 0 | - | NumPy | no | F |
| FAISS HNSW | ANN candidates | - | - | faiss-cpu 1.16 | built | A-G |
| Re-ranker | cosine / sigmoid + margin / stock | 4 weights | - | NumPy | tuned by sweep | A-G |

### Encoders on the same flows (A: in-stock image->image n=32, B: in-stock text->image n=36)
| Flow | Encoder | ANN R@50 | R@1 | R@5 | R@10 | MRR@10 | NDCG@10 | Attr.acc | p50 ms | encode ms |
|---|---|---|---|---|---|---|---|---|---|---|
'''
for fk in "AB":
    for m, nm in (("siglip", "SigLIP"), ("openclip", "OpenCLIP")):
        v = E[m][fk]
        CMP += f"| {fk} | {nm} | {g(v['candidate_recall_at_50'],2)} | {g(v['recall@1'])} | {g(v['recall@5'])} | {g(v['recall@10'])} | {g(v['mrr@10'])} | {g(v['ndcg@10'])} | {g(v['attribute_accuracy'])} | {v['latency_p50_ms']:.0f} | {v['stage_p50_ms']['encode']:.1f} |\n"
CMP += f'''
| Property | SigLIP | OpenCLIP |
|---|---|---|
| Training loss | pairwise sigmoid (each pair is an independent yes/no) | softmax InfoNCE over the batch |
| Image throughput (GPU, batch 32) | {F['siglip']['images_per_s']} img/s | {F['openclip']['images_per_s']} img/s |
| Text throughput | {F['siglip']['texts_per_s']:.0f} texts/s | {F['openclip']['texts_per_s']:.0f} texts/s |
| Input resolution | 384 px | 224 px |
| Calibrated match score | yes (sigmoid(scale*cos+bias), used by re-ranker) | no |

**Reading.** OpenCLIP wins Recall@1 on both tasks (+{E['openclip']['A']['recall@1']-E['siglip']['A']['recall@1']:.2f} image, +{E['openclip']['B']['recall@1']-E['siglip']['B']['recall@1']:.2f} text), is about 2x faster and half the size, so SigLIP's claimed attribute-binding advantage did not appear on flat procedural renders. SigLIP is better at text->image Recall@10 ({E['siglip']['B']['recall@10']:.3f} vs {E['openclip']['B']['recall@10']:.3f}) and candidate recall@50 ({E['siglip']['B']['candidate_recall_at_50']:.2f} vs {E['openclip']['B']['candidate_recall_at_50']:.2f}). It stays the primary model because the sigmoid score, the zero-shot probe and the fusion engines all live in its space. Encoding dominates latency for both; ANN + filters + re-rank together cost under 2 ms.

### Composed engines (same 40 queries, encoder and index; only the fusion differs)
| Engine | R@1 | R@5 | R@10 | MRR@10 | NDCG@10 | Attr.acc | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| image only (modifier ignored, floor) | {g(base['recall@1'])} | {g(base['recall@5'])} | {g(base['recall@10'])} | {g(base['mrr@10'])} | {g(base['ndcg@10'])} | {g(base['attribute_accuracy'])} | {base['latency_p50_ms']:.0f} | {base['latency_p95_ms']:.0f} |
'''
for k, nm in (("C", "vlm_guided (live Qwen3-VL)"), ("D", "vlm_guided (VLM offline fallback)"), ("E", "combiner_mlp"), ("F", "vector_arithmetic")):
    o = OV[k]
    CMP += f"| {nm} | {g(o['recall@1'])} | {g(o['recall@5'])} | {g(o['recall@10'])} | {g(o['mrr@10'])} | {g(o['ndcg@10'])} | {g(o['attribute_accuracy'])} | {o['latency_p50_ms']:.0f} | {o['latency_p95_ms']:.0f} |\n"
CMP += f'''
**Reading.** Ignoring the modifier scores Recall@1 = 0.000 (the nearest neighbour is the reference itself), so every engine adds real value. CombinerNet is best on every column and runs in ~{OV['E']['latency_p50_ms']:.0f} ms but needs labelled triplets. The offline fallback ({g(OV['D']['recall@1'])} R@1) beats the live VLM ({g(OV['C']['recall@1'])}): on these renders the SigLIP probe names category and colour almost perfectly, while the VLM's richer reading adds filter errors (target kept after filters: {g(sm('C','filters','target_kept_rate'))} vs {g(sm('D','filters','target_kept_rate'))}). On real photographs this ordering may reverse.

### Model x flow matrix (Recall@1 / Recall@10, p50 ms)
| Model / engine | A img->img | B text->img | C live VLM | D VLM off | E combiner | F arithmetic | G cold start |
|---|---|---|---|---|---|---|---|
'''
c = lambda v: f"{v['recall@1']:.3f} / {v['recall@10']:.3f}, {v['latency_p50_ms']:.0f} ms"
CMP += f"| SigLIP + FAISS + re-rank | {c(E['siglip']['A'])} | {c(E['siglip']['B'])} | - | - | - | - | {c(OV['G'])} |\n"
CMP += f"| OpenCLIP (benchmark) | {c(E['openclip']['A'])} | {c(E['openclip']['B'])} | - | - | - | - | - |\n"
CMP += f"| vlm_guided, live Qwen3-VL | - | - | {c(OV['C'])} | - | - | - | - |\n| vlm_guided, fallback | - | - | - | {c(OV['D'])} | - | - | - |\n| combiner_mlp | - | - | - | - | {c(OV['E'])} | - | - |\n| vector_arithmetic | - | - | - | - | - | {c(OV['F'])} | - |\n"
CMP += '''
### Stage-level metrics across flows
'''
CMP += "| Stage metric | " + " | ".join("ABCDEFG") + " |\n|---|" + "---|" * 7 + "\n"
def row(label, fn):
    cells = []
    for k in "ABCDEFG":
        try: v = fn(k)
        except Exception: v = None
        cells.append("-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)))
    return f"| {label} | " + " | ".join(cells) + " |\n"
nog = lambda f: (lambda k: None if k == "G" else f(k))
CMP += row("Encode p50 (ms)", lambda k: round(FL[k]["stage_metrics"][0]["p50_ms"], 1))
CMP += row("Reason / fuse p50 (ms)", lambda k: round(next(s["p50_ms"] for s in FL[k]["stage_metrics"] if "Reason" in s["stage"]), 1))
CMP += row("ANN candidate recall@50", nog(lambda k: sm(k, "ANN", "candidate_recall@50")))
CMP += row("Filters: target kept rate", nog(lambda k: sm(k, "filters", "target_kept_rate")))
CMP += row("Filters: mean pool size", nog(lambda k: sm(k, "filters", "mean_pool_size")))
CMP += row("Re-rank: R@1 before", nog(lambda k: sm(k, "Re-rank", "recall@1_before_rerank")))
CMP += row("Re-rank: R@1 after", lambda k: sm(k, "Re-rank", "recall@1") if k != "G" else sm(k, "Retrieve", "recall@1"))
CMP += row("Re-rank: uplift in R@1", nog(lambda k: sm(k, "Re-rank", "rerank_uplift_r@1")))
CMP += f'''
Reasoning-stage quality for the composed flows: category identified correctly C {g(sm('C','Reason','category_accuracy'))} / D {g(sm('D','Reason','category_accuracy'))}; target-colour filter correct C {g(sm('C','Reason','color_filter_accuracy'))} / D {g(sm('D','Reason','color_filter_accuracy'))}; guard-rail override rate in C {g(sm('C','Reason','guard_override_rate'))}; fused query prefers the target over the reference C {g(sm('C','Reason','fused_prefers_target'))} / D {g(sm('D','Reason','fused_prefers_target'))} / E {g(sm('E','Reason','fused_prefers_target'))} / F {g(sm('F','Reason','fused_prefers_target'))}.

**How to read the stage table.** Candidate recall@50 is the ceiling for everything after it: it is 1.0 in every retrieval flow, so no target is lost by the encoder or ANN on a 540-item catalog. A target-kept rate below 1.0 (0.90 in C and D) points at the hard filters, not the encoder. Re-rank uplift is R@1(final) minus R@1(raw ANN order): after the weight sweep it is small (-0.05 to +0.075), meaning the business terms no longer override relevance. Latency is dominated by encoding except in flow C, where the VLM call is ~97 % of the {OV['C']['latency_p50_ms']:.0f} ms.

See also the 67-slide deck in [`presentation/`](presentation/README.md), which presents the same tables with charts.

'''
txt = (R / "README.md").read_text(encoding="utf-8")
# 1 architecture
a = txt.index("## Architecture"); b = txt.index("## Layout")
txt = txt[:a] + ARCH.replace("{guard}", g(sm('C','Reason','guard_override_rate'))) + txt[b:]
# 2 model comparison before Streamlit section (replace previous if present)
txt = re.sub(r"\n## Model comparison in detail.*?(?=\n## Streamlit workbench)", "\n", txt, flags=re.S)
i = txt.index("## Streamlit workbench")
txt = txt[:i] + CMP.lstrip("\n") + "\n" + txt[i:]
# 3 results heading wording
txt = txt.replace("## Results (120 benchmark queries, 540 SKUs, RTX 3090)\nRelevance = hit-rate style Recall@K (any relevant SKU in top-K); MRR/NDCG@10 binary relevance; attribute accuracy = fraction of expected attributes matched by the top-1.",
 "## Results (120 benchmark queries, 540 SKUs, RTX 3090)\nRelevance = hit-rate style Recall@K (any relevant SKU in top-K); MRR/NDCG@10 binary relevance; attribute accuracy = fraction of expected attributes matched by the top-1. Metrics come at three levels: **overall** (this table), **flow** (scorecard under *End-to-end flows*) and **stage** (inside each flow, plus the stage table under *Model comparison in detail*). This table runs all 120 queries without the in-stock rule; the flows use the in-stock rule for A/B, so their numbers differ slightly.")
(R / "README.md").write_text(txt, encoding="utf-8")
print("ok", len(txt.splitlines()))
