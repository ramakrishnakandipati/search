# Multimodal & Visual Search (GPU)

End-to-end multimodal product retrieval for e-commerce: **image→image**, **text→image** and **composed (image + text modifier)** search, with SigLIP as the primary encoder, OpenCLIP as the benchmark encoder, three composed-query fusion engines (including a local **qwen3-vl-30b-a3b-instruct** VLM), FAISS indexing and a two-stage re-ranker. Includes a Flask REST API (Swagger at `/apidocs`) and a 5-tab Streamlit workbench. Everything is self-contained: a deterministic synthetic catalog of 540 SKUs is rendered with Pillow, so no external image URLs are needed. **Every artifact lands in `outputs/`.**

> Metrics below were measured on the **synthetic** catalog (stylised flat renders). They show relative behaviour of the components, not real-world performance.

## Architecture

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

## Layout
```
run_pipeline.py        verify_apps.py        pytest.ini
config/settings.py     pydantic BaseSettings (device, models, VLM, output paths)
src/data/              synthetic_catalog.py (540 SKUs, 384px renders, 120 queries) · dataset.py
src/models/            siglip_encoder · openclip_encoder · combiner_net · qwen_vl_reasoner · fusion · base_encoder
src/index/             vector_store.py (FAISS) · reranker.py
src/engine.py          SearchEngine: image / text / composed + live upsert
src/evaluation/        metrics.py · runner.py · visualizer.py
src/flows.py           end-to-end flows: stage tracer, per-stage metrics, examples, scorecard, README generator
scripts/sweep_rerank.py  re-rank weight sweep
api/                   app.py (Flask + Flasgger) · schemas.py
ui/streamlit_app.py    6-tab workbench (direct engine or REST)
tests/                 test_encoders · test_composed_search · test_api · test_flows
outputs/               data/ models/ indices/ metrics/ plots/ screenshots/ flows/ logs/ cache/
```

## Setup (CUDA / PyTorch)
```bash
# PyTorch with CUDA – pick the wheel for your driver: https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m playwright install chromium      # only for verify_apps.py
```
* Precision: bfloat16 on Ampere+ GPUs, float16 otherwise, float32 on CPU (`torch.autocast`).
* `faiss-gpu` has no Windows wheel; on Linux `pip install faiss-gpu` (or conda) enables `StandardGpuResources` automatically, otherwise the store transparently uses `faiss-cpu IndexHNSWFlat`. The active backend is shown in `/health` and the UI sidebar.
* First run downloads `google/siglip-so400m-patch14-384` (~3.5 GB) and OpenCLIP `ViT-L-14/laion2b_s32b_b82k` (~1.7 GB) from Hugging Face.
* Copy `.env.example` → `.env` to override any setting.

## Pointing at the local VLM (qwen3-vl-30b-a3b-instruct)
Any OpenAI-compatible server works. Set `LOCAL_VLM_BASE_URL` / `LOCAL_VLM_MODEL` (default `http://127.0.0.1:1234`, `qwen3-vl-30b-a3b-instruct`). If that URL is down, the client probes ports **1234, 8000, 11434, 8080** on the same host. The model id must be listed by `GET /v1/models`.

| Server | Command | Base URL |
|---|---|---|
| LM Studio | load the model, *Start Server* | `http://127.0.0.1:1234` |
| vLLM | `vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct --served-model-name qwen3-vl-30b-a3b-instruct --port 8000` | `http://localhost:8000` |
| Ollama | `ollama serve` (OpenAI endpoint at `/v1`) – set `LOCAL_VLM_MODEL` to your tag | `http://localhost:11434` |
| llama.cpp | `llama-server -m … --mmproj … --alias qwen3-vl-30b-a3b-instruct --port 8080` | `http://localhost:8080` |

**Offline fallback:** if no endpoint is reachable (or the reply is not valid JSON twice), `vlm_guided` falls back to a zero-shot SigLIP attribute probe + regex price/color/material parser. It logs `USING FALLBACK …` and returns `analysis.source = "fallback"` with the reason in `analysis.error` – nothing crashes.

**Guard rails on VLM filters** (found necessary during evaluation – the VLM mislabelled a loveseat as an armchair and invented a "fabric" filter): the VLM's category is cross-checked against the SigLIP probe (probe wins on disagreement), and a material hard-filter is kept only if the user's modifier names a material. Overrides are listed in `analysis.notes`. This lifted vlm_guided Recall@10 from 0.50 → 0.90.

## Run
```bash
python run_pipeline.py            # data → embeddings → FAISS → train CombinerNet → evaluate → plots (~3 min with the live VLM; first run also downloads the models)
python run_pipeline.py --skip-openclip --force
python api/app.py                 # http://127.0.0.1:5055  ·  Swagger: /apidocs
streamlit run ui/streamlit_app.py # sidebar toggles Direct engine ↔ Flask REST API
pytest -q                         # 44 tests, isolated temp outputs dir
python -m src.flows --readme      # end-to-end flows: per-stage metrics, examples, scorecard -> outputs/metrics/flows_report.json + this README
python scripts/sweep_rerank.py    # re-rank weight sweep (writes outputs/metrics/rerank_sweep.json)
python verify_apps.py             # launches both apps, hits every endpoint, Playwright screenshots, clean shutdown
```

## REST API (curl)
```bash
curl localhost:5055/health

curl -F image=@outputs/data/images/SKU-0000.png -F category=sofas -F in_stock_only=true -F top_k=5 \
     localhost:5055/api/v1/search/image
curl -H 'Content-Type: application/json' \
     -d "{\"image_base64\":\"$(base64 -w0 outputs/data/images/SKU-0000.png)\",\"max_price\":900}" \
     localhost:5055/api/v1/search/image

curl -H 'Content-Type: application/json' \
     -d '{"query":"a navy blue velvet three-seater sofa","top_k":5,"color":"navy blue"}' \
     localhost:5055/api/v1/search/text

curl -F image=@outputs/data/images/SKU-0000.png -F 'modifier_text=in navy blue under $900' \
     -F fusion_mode=vlm_guided localhost:5055/api/v1/search/composed     # or combiner_mlp / vector_arithmetic

curl -F image=@new_product.png \
     -F 'metadata={"category":"sofas","color":"navy blue","material":"velvet","price":499,"title":"New sofa"}' \
     localhost:5055/api/v1/index/upsert

curl localhost:5055/api/v1/metrics
curl localhost:5055/api/v1/flows         # saved end-to-end flows report (404 until `python -m src.flows`)
```
Add `?include_vectors=1` to a search to also receive the query/text/fused embeddings (used by the UI's latent-space tab).

## Results (120 benchmark queries, 540 SKUs, RTX 3090)
Relevance = hit-rate style Recall@K (any relevant SKU in top-K); MRR/NDCG@10 binary relevance; attribute accuracy = fraction of expected attributes matched by the top-1.

| Group | Config | R@1 | R@5 | R@10 | MRR@10 | NDCG@10 | Attr.acc | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| image→image | SigLIP | 0.675 | 0.925 | 0.975 | 0.775 | 0.823 | 0.906 | 27 | 54 |
| image→image | OpenCLIP | 0.775 | 1.000 | 1.000 | 0.869 | 0.902 | 0.950 | 19 | 35 |
| text→image | SigLIP | 0.350 | 0.800 | 0.950 | 0.520 | 0.623 | 0.744 | 13 | 22 |
| text→image | OpenCLIP | 0.550 | 0.900 | 0.925 | 0.693 | 0.751 | 0.831 | 9 | 13 |
| composed | combiner_mlp | 0.725 | 1.000 | 1.000 | 0.863 | 0.899 | 0.931 | 45 | 73 |
| composed | vlm_guided | 0.450 | 0.900 | 0.900 | 0.646 | 0.711 | 0.825 | 1367 | 1604 |
| composed | vector_arithmetic | 0.550 | 0.875 | 0.950 | 0.683 | 0.748 | 0.875 | 40 | 61 |
| composed | vlm_guided (no hard filters, ablation) | 0.325 | 0.675 | 0.900 | 0.490 | 0.586 | 0.806 | 1333 | 1647 |

Honest reading:
* **OpenCLIP still out-performs SigLIP on this synthetic catalog** at Recall@1 for image→image (0.775 vs 0.675) and text→image (0.550 vs 0.350); SigLIP's attribute-binding advantage did not show on flat procedural renders and may differ on real photos.
* **CombinerNet is the best composed mode** (R@1 0.725, R@10 1.0, ~45 ms) but is trained on the same synthetic colour-swap task. Evaluation uses *held-out* (category, silhouette, material) groups - 9 of 36 - so no SKU of those groups is ever a training reference or target; it still only generalises within this task family.
* `vlm_guided` is the slowest (30B VLM call, p50 ≈ 1.4 s on a GPU shared with LM Studio). Its hard filters are what make it competitive (R@1 0.325 → 0.450 and R@5 0.675 → 0.900 with filters): the VLM caption restates the colour but loses silhouette/material, so ranking inside the filtered pool leans on the image embedding.
* `vector_arithmetic` is training-free and cheap; the reference colour still dominates the image embedding, so top-1 is wrong ~45 % of the time, but top-10 is good (0.95).
* **Re-ranker tuning (a real bug found while building the flows).** With the first-draft weights the re-ranker *lowered* composed Recall@1 by 0.17-0.375 versus the raw ANN order: a generic target caption ("a navy blue sofa") scored by the SigLIP sigmoid outvoted the fused image similarity, and the margin/stock terms were larger than the similarity gaps between near-twin SKUs. `scripts/sweep_rerank.py` swept margin ∈ {0, .01, .05}, stock penalty ∈ {0, .02, .5}, text cross-weight ∈ {0, .2, .35}, composed cross-weight ∈ {0, .1, .35}. Chosen defaults: margin 0.01, stock penalty 0.02, cross-modal weight 0.35 for **text** queries and **0** for composed (vector_arithmetic R@1 with 0 / 0.1 / 0.35 = 0.55 / 0.375 / 0.175). Caveat: the benchmark doubles as the tuning set (small grid, 40 queries per task), so treat the absolute numbers as optimistic.

Plots: `outputs/plots/{recall_at_k,latency_breakdown,training_loss,latent_space_umap,flows_overview}.png`. Screenshots: `outputs/screenshots/` (see [Streamlit](#streamlit-workbench)).

## Streamlit workbench
Six tabs; the sidebar switches between the in-process engine and the Flask REST API, and sets fusion mode, top-K and filters.

1. **Composed Search** - 6 presets + upload + modifier text → query image · VLM reasoning & filters · product cards.
2. **Visual & Cross-Modal** - image→image / text→image with category, colour, price and stock filters.
3. **Latent Space** - Plotly UMAP of catalog embeddings with the query, target-text and fused vectors overlaid.
4. **GPU Benchmarks** - encoder and fusion comparison tables + all plots.
5. **Cold-Start Onboarding** - upload / procedurally render a SKU, index it live, verify retrieval.
6. **End-to-End Flows** - overall scorecard, 7 flows (diagram, metrics at every stage, two worked examples each), recompute button and a live stage-by-stage tracer.

Screenshots (regenerate with `python verify_apps.py`): `outputs/screenshots/` - `swagger_ui`, `streamlit_composed_search`, `streamlit_latent_space`, `streamlit_benchmarks`, `streamlit_onboarding`, `streamlit_flows_overall`, `streamlit_flow_A` … `streamlit_flow_G`.

![flows tab](outputs/screenshots/streamlit_flows_overall.png)

## End-to-end flows
Each flow is a *real* run over the benchmark set (nothing simulated; flow D genuinely takes the VLM-offline fallback path) and is traced stage by stage by `src/flows.py::trace`. Stage metrics: encode latency/norm → (composed only) reasoning/fusion quality → ANN **candidate recall@50** → hard-filter **target-kept rate / pool size** → final Recall/MRR/NDCG/attribute accuracy, plus the re-rank's effect on Recall@1 (`recall@1_before_rerank`, `rerank_uplift_r@1`). Worked examples (the first query whose target is ranked #1 and the first that is not) are rendered to `outputs/flows/*.jpg`; the green frame marks the ground-truth target.

```mermaid
flowchart TD
  Q["benchmark query (120)"] --> T{"type"}
  T -- "image (40)" --> A["Flow A: image→image<br/>in-stock rule"]
  T -- "text (40)" --> B["Flow B: text→image<br/>in-stock rule"]
  T -- "composed (40)" --> M{"fusion mode"}
  M -- "vlm_guided, VLM up" --> C["Flow C"]
  M -- "vlm_guided, VLM unreachable" --> D["Flow D: fallback"]
  M -- "combiner_mlp" --> E["Flow E"]
  M -- "vector_arithmetic" --> F["Flow F"]
  N["20 held-out SKUs re-added live"] --> G["Flow G: cold-start"]
```
Flows A/B use the in-stock hard rule, so they are scored against the in-stock subset of ground truth (n = 32 / 36). Flows C-F run the same 40 composed queries; G removes 20 SKUs from a copy of the index, upserts them as new in-stock items and queries each with a noisy crop.

<!-- FLOWS:START -->
### Overall scorecard

GPU **NVIDIA GeForce RTX 3090** · torch.bfloat16 · FAISS `faiss-cpu IndexHNSWFlat` · 540 SKUs · peak VRAM (this process) 1.73 GB · local VLM reachable during run: **True** · all flows ran in 65.1 s.

| Flow | n | ANN cand. R@50 | R@1 | R@5 | R@10 | MRR@10 | NDCG@10 | Attr.acc | p50 ms | p95 ms | slowest stage |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A · Image → Image | 32 | 1.000 | 0.781 | 0.969 | 1.000 | 0.864 | 0.898 | 0.938 | 21 | 25 | 1 Encode query |
| B · Text → Image | 36 | 1.000 | 0.389 | 0.833 | 0.972 | 0.561 | 0.660 | 0.771 | 13 | 20 | 1 Encode query |
| C · Composed — vlm_guided (live Qwen3-VL) | 40 | 1.000 | 0.450 | 0.900 | 0.900 | 0.646 | 0.711 | 0.825 | 1311 | 1551 | 2 Reason / fuse query |
| D · Composed — vlm_guided, VLM offline (fallback) | 40 | 1.000 | 0.550 | 0.875 | 0.900 | 0.694 | 0.746 | 0.856 | 37 | 72 | 1 Encode reference image |
| E · Composed — combiner_mlp | 40 | 1.000 | 0.725 | 1.000 | 1.000 | 0.863 | 0.898 | 0.931 | 36 | 55 | 1 Encode reference image |
| F · Composed — vector_arithmetic | 40 | 1.000 | 0.550 | 0.875 | 0.950 | 0.682 | 0.748 | 0.875 | 34 | 41 | 1 Encode reference image |
| G · Cold-start SKU onboarding | 20 | 1.000 | 0.700 | 0.900 | 1.000 | 0.772 | – | – | 71 | 86 | 4 Retrieve new SKU |

### A · Image → Image

Upload a product photo; retrieve visually similar SKUs. Queries are noisy crops (82-95 %) of catalog images. Hard rule: in-stock only (metrics use the in-stock subset of ground truth).

```mermaid
flowchart LR
  Q["image query"]
  E["SigLIP image encoder<br/>bf16 · L2"]
  A["FAISS ANN<br/>top-50"]
  F["hard filters<br/>in_stock"]
  R["re-rank<br/>sigmoid + margin"]
  O["top-K SKUs"]
  Q --> E
  E -->|"z"| A
  A -->|"50 cand."| F
  F -->|"pool"| R
  R --> O
```

**Metrics at every stage** (n = 32)

| Stage | p50 ms | p95 ms | Metrics |
|---|---|---|---|
| 1 Encode query | 20.4 | 24.25 | `mean_l2_norm` = 1.000 |
| 2 ANN retrieval (top-50) | 0.16 | 0.2 | `candidate_recall@50` = 1.000<br/>`mean_rank_when_found` = 1.500 |
| 3 Hard filters | 0.12 | 0.14 | `target_kept_rate` = 1.000<br/>`mean_pool_size` = 50.000<br/>`empty_pool_rate` = 0.000 |
| 4 Re-rank + top-K | 0.35 | 0.42 | `recall@1` = 0.781<br/>`recall@5` = 0.969<br/>`recall@10` = 1.000<br/>`mrr@10` = 0.864<br/>`ndcg@10` = 0.898<br/>`attribute_accuracy` = 0.938<br/>`recall@1_before_rerank` = 0.781<br/>`rerank_uplift_r@1` = 0.000 |

**Example 1** — `i2i-01` · query: “noisy crop of a catalog image” · **✔ target @1**

![A example 1](outputs/flows/A_ex1.jpg)

| Stage | ms | Output |
|---|---|---|
| 1 Encode query | 20.1 | embedding_dim=1152; l2_norm=1.000 |
| 2 ANN retrieval (top-50) | 0.2 | candidates=50; target_in_candidates=True; target_rank_in_ann=1; top1_cosine=0.962 |
| 3 Hard filters | 0.1 | filters={"in_stock_only": true}; pool_size=50; target_kept=True |
| 4 Re-rank + top-K | 0.3 | returned=10; target_rank_ann_order=1; target_rank_final=1; top1=SKU-0175; top1_title=White Leather Wingback Armchair |

**Example 2** — `i2i-00` · query: “noisy crop of a catalog image” · **target @2**

![A example 2](outputs/flows/A_ex2.jpg)

| Stage | ms | Output |
|---|---|---|
| 1 Encode query | 22.5 | embedding_dim=1152; l2_norm=1.000 |
| 2 ANN retrieval (top-50) | 0.2 | candidates=50; target_in_candidates=True; target_rank_in_ann=2; top1_cosine=0.940 |
| 3 Hard filters | 0.1 | filters={"in_stock_only": true}; pool_size=50; target_kept=True |
| 4 Re-rank + top-K | 0.4 | returned=10; target_rank_ann_order=2; target_rank_final=2; top1=SKU-0007; top1_title=White Fabric Three-Seater Sofa |

### B · Text → Image

Natural-language description matched against product imagery (SigLIP sigmoid scorer drives the cross-modal re-rank). In-stock only.

```mermaid
flowchart LR
  Q["text query"]
  E["SigLIP text encoder<br/>bf16 · L2"]
  A["FAISS ANN<br/>top-50"]
  F["hard filters<br/>in_stock"]
  R["re-rank<br/>sigmoid + margin"]
  O["top-K SKUs"]
  Q --> E
  E -->|"z"| A
  A -->|"50 cand."| F
  F -->|"pool"| R
  R --> O
```

**Metrics at every stage** (n = 36)

| Stage | p50 ms | p95 ms | Metrics |
|---|---|---|---|
| 1 Encode query | 12.29 | 18.97 | `mean_l2_norm` = 1.000 |
| 2 ANN retrieval (top-50) | 0.14 | 0.2 | `candidate_recall@50` = 1.000<br/>`mean_rank_when_found` = 3.360 |
| 3 Hard filters | 0.1 | 0.14 | `target_kept_rate` = 1.000<br/>`mean_pool_size` = 50.000<br/>`empty_pool_rate` = 0.000 |
| 4 Re-rank + top-K | 0.31 | 0.45 | `recall@1` = 0.389<br/>`recall@5` = 0.833<br/>`recall@10` = 0.972<br/>`mrr@10` = 0.561<br/>`ndcg@10` = 0.660<br/>`attribute_accuracy` = 0.771<br/>`recall@1_before_rerank` = 0.333<br/>`rerank_uplift_r@1` = 0.056 |

**Example 1** — `t2i-03` · query: “a terracotta silk a-line midi dress with navy blue color block pattern” · **✔ target @1**

![B example 1](outputs/flows/B_ex1.jpg)

| Stage | ms | Output |
|---|---|---|
| 1 Encode query | 13.0 | embedding_dim=1152; l2_norm=1.000 |
| 2 ANN retrieval (top-50) | 0.2 | candidates=50; target_in_candidates=True; target_rank_in_ann=1; top1_cosine=0.168 |
| 3 Hard filters | 0.1 | filters={"in_stock_only": true}; pool_size=50; target_kept=True |
| 4 Re-rank + top-K | 0.4 | returned=10; target_rank_ann_order=1; target_rank_final=1; top1=SKU-0328; top1_title=Terracotta Silk A-Line Midi Dress |

**Example 2** — `t2i-00` · query: “a terracotta leather compact loveseat” · **target @4**

![B example 2](outputs/flows/B_ex2.jpg)

| Stage | ms | Output |
|---|---|---|
| 1 Encode query | 18.9 | embedding_dim=1152; l2_norm=1.000 |
| 2 ANN retrieval (top-50) | 0.2 | candidates=50; target_in_candidates=True; target_rank_in_ann=4; top1_cosine=0.160 |
| 3 Hard filters | 0.1 | filters={"in_stock_only": true}; pool_size=50; target_kept=True |
| 4 Re-rank + top-K | 0.5 | returned=10; target_rank_ann_order=4; target_rank_final=4; top1=SKU-0101; top1_title=Terracotta Leather Wingback Armchair |

### C · Composed — vlm_guided (live Qwen3-VL)

Reference image + modifier go to the local VLM; its target caption is encoded by SigLIP and fused with the image embedding; VLM-extracted hard filters (guarded by the SigLIP category probe) cut the pool.

```mermaid
flowchart LR
  Q["reference image<br/>+ modifier"]
  E["SigLIP image enc."]
  M["qwen3-vl-30b-a3b<br/>JSON: caption + filters<br/>+ SigLIP-probe guards"]
  A["FAISS ANN<br/>top-50"]
  F["VLM filters<br/>category · color · price"]
  R["re-rank"]
  O["top-K SKUs"]
  Q --> E
  E -->|"z_img"| M
  M -->|"fused q"| A
  A --> F
  F --> R
  R --> O
```

**Metrics at every stage** (n = 40)

| Stage | p50 ms | p95 ms | Metrics |
|---|---|---|---|
| 1 Encode reference image | 26.45 | 36.35 | `mean_l2_norm` = 1.000 |
| 2 Reason / fuse query | 1283.66 | 1524.51 | `fused_margin_target_vs_ref(mean)` = -0.004<br/>`fused_prefers_target` = 0.475<br/>`live_vlm_rate` = 1.000<br/>`fallback_rate` = 0.000<br/>`category_accuracy` = 0.825<br/>`caption_has_target_color` = 1.000<br/>`color_filter_accuracy` = 1.000<br/>`guard_override_rate` = 0.725 |
| 3 ANN retrieval (top-50) | 0.16 | 0.32 | `candidate_recall@50` = 1.000<br/>`mean_rank_when_found` = 5.100 |
| 4 Hard filters | 0.88 | 1.32 | `target_kept_rate` = 0.900<br/>`mean_pool_size` = 9.500<br/>`empty_pool_rate` = 0.000 |
| 5 Re-rank + top-K | 0.33 | 0.54 | `recall@1` = 0.450<br/>`recall@5` = 0.900<br/>`recall@10` = 0.900<br/>`mrr@10` = 0.646<br/>`ndcg@10` = 0.711<br/>`attribute_accuracy` = 0.825<br/>`recall@1_before_rerank` = 0.500<br/>`rerank_uplift_r@1` = -0.050 |

**Example 1** — `cmp-00` · query: “same style but in cream beige” (reference `SKU-0489`) · **✔ target @1**

![C example 1](outputs/flows/C_ex1.jpg)

| Stage | ms | Output |
|---|---|---|
| 1 Encode reference image | 27.4 | embedding_dim=1152; l2_norm=1.000 |
| 2 Reason / fuse query | 1262.3 | mode=vlm_guided; fused_margin_target_vs_ref=0.009; reasoner_source=qwen-vl; vlm_category=table_lamps; vlm_color=black; vlm_material=matte plastic; target_caption=a modern minimalist table lamp with a conical lampshade, slender stem, and circular base in cream beige; category_correct=True; caption_mentions_target_color=True; color_filter_correct=True |
| 3 ANN retrieval (top-50) | 0.2 | candidates=50; target_in_candidates=True; target_rank_in_ann=1; top1_cosine=0.747 |
| 4 Hard filters | 1.2 | filters={"category": "table_lamps", "color": "cream beige"}; pool_size=9; target_kept=True |
| 5 Re-rank + top-K | 0.4 | returned=9; target_rank_ann_order=1; target_rank_final=1; top1=SKU-0490; top1_title=Cream Beige Ceramic Cone Shade Table Lamp |

**Example 2** — `cmp-01` · query: “this one in white” (reference `SKU-0477`) · **target @2**

![C example 2](outputs/flows/C_ex2.jpg)

| Stage | ms | Output |
|---|---|---|
| 1 Encode reference image | 23.7 | embedding_dim=1152; l2_norm=1.000 |
| 2 Reason / fuse query | 1259.5 | mode=vlm_guided; fused_margin_target_vs_ref=-0.024; reasoner_source=qwen-vl; vlm_category=table_lamps; vlm_color=navy blue; vlm_material=fabric; target_caption=a table lamp with a conical lampshade, cylindrical stem, and circular base in white; category_correct=True; caption_mentions_target_color=True; color_filter_correct=True |
| 3 ANN retrieval (top-50) | 0.1 | candidates=50; target_in_candidates=True; target_rank_in_ann=9; top1_cosine=0.742 |
| 4 Hard filters | 0.8 | filters={"category": "table_lamps", "color": "white"}; pool_size=11; target_kept=True |
| 5 Re-rank + top-K | 0.3 | returned=10; target_rank_ann_order=3; target_rank_final=2; top1=SKU-0493; top1_title=White Ceramic Cone Shade Table Lamp |

### D · Composed — vlm_guided, VLM offline (fallback)

Same queries with the VLM endpoint unreachable. The engine logs the fallback and answers with a SigLIP attribute probe + regex parser. This is the real fallback path.

```mermaid
flowchart LR
  Q["reference image<br/>+ modifier"]
  E["SigLIP image enc."]
  M["VLM unreachable -> fallback<br/>SigLIP zero-shot probe<br/>+ regex parser"]
  A["FAISS ANN<br/>top-50"]
  F["regex filters<br/>color · material · price"]
  R["re-rank"]
  O["top-K SKUs"]
  Q --> E
  E -->|"z_img"| M
  M -->|"fused q"| A
  A --> F
  F --> R
  R --> O
```

**Metrics at every stage** (n = 40)

| Stage | p50 ms | p95 ms | Metrics |
|---|---|---|---|
| 1 Encode reference image | 20.74 | 49.33 | `mean_l2_norm` = 1.000 |
| 2 Reason / fuse query | 14.45 | 15.57 | `fused_margin_target_vs_ref(mean)` = 0.002<br/>`fused_prefers_target` = 0.500<br/>`live_vlm_rate` = 0.000<br/>`fallback_rate` = 1.000<br/>`category_accuracy` = 0.900<br/>`caption_has_target_color` = 1.000<br/>`color_filter_accuracy` = 1.000<br/>`guard_override_rate` = 0.000 |
| 3 ANN retrieval (top-50) | 0.17 | 0.2 | `candidate_recall@50` = 1.000<br/>`mean_rank_when_found` = 4.380 |
| 4 Hard filters | 0.89 | 0.96 | `target_kept_rate` = 0.900<br/>`mean_pool_size` = 9.500<br/>`empty_pool_rate` = 0.000 |
| 5 Re-rank + top-K | 0.34 | 0.42 | `recall@1` = 0.550<br/>`recall@5` = 0.875<br/>`recall@10` = 0.900<br/>`mrr@10` = 0.694<br/>`ndcg@10` = 0.746<br/>`attribute_accuracy` = 0.856<br/>`recall@1_before_rerank` = 0.525<br/>`rerank_uplift_r@1` = 0.025 |

**Example 1** — `cmp-00` · query: “same style but in cream beige” (reference `SKU-0489`) · **✔ target @1**

![D example 1](outputs/flows/D_ex1.jpg)

| Stage | ms | Output |
|---|---|---|
| 1 Encode reference image | 33.0 | embedding_dim=1152; l2_norm=1.000 |
| 2 Reason / fuse query | 2033.5 | mode=vlm_guided; fused_margin_target_vs_ref=0.008; reasoner_source=fallback; reasoner_error=VLM unreachable; vlm_category=table_lamps; vlm_color=charcoal; vlm_material=metal; target_caption=a cream beige metal table lamps; category_correct=True; caption_mentions_target_color=True; color_filter_correct=True |
| 3 ANN retrieval (top-50) | 0.1 | candidates=50; target_in_candidates=True; target_rank_in_ann=1; top1_cosine=0.741 |
| 4 Hard filters | 0.8 | filters={"category": "table_lamps", "color": "cream beige"}; pool_size=9; target_kept=True |
| 5 Re-rank + top-K | 0.2 | returned=9; target_rank_ann_order=1; target_rank_final=1; top1=SKU-0490; top1_title=Cream Beige Ceramic Cone Shade Table Lamp |

**Example 2** — `cmp-01` · query: “this one in white” (reference `SKU-0477`) · **target @2**

![D example 2](outputs/flows/D_ex2.jpg)

| Stage | ms | Output |
|---|---|---|
| 1 Encode reference image | 72.7 | embedding_dim=1152; l2_norm=1.000 |
| 2 Reason / fuse query | 16.4 | mode=vlm_guided; fused_margin_target_vs_ref=-0.017; reasoner_source=fallback; reasoner_error=VLM unreachable; vlm_category=table_lamps; vlm_color=navy blue; vlm_material=fabric; target_caption=a white fabric table lamps; category_correct=True; caption_mentions_target_color=True; color_filter_correct=True |
| 3 ANN retrieval (top-50) | 0.1 | candidates=50; target_in_candidates=True; target_rank_in_ann=6; top1_cosine=0.746 |
| 4 Hard filters | 0.9 | filters={"category": "table_lamps", "color": "white"}; pool_size=11; target_kept=True |
| 5 Re-rank + top-K | 0.3 | returned=10; target_rank_ann_order=3; target_rank_final=2; top1=SKU-0493; top1_title=White Ceramic Cone Shade Table Lamp |

### E · Composed — combiner_mlp

Trained residual CombinerNet maps (reference image emb, modifier text emb) to a target embedding. Only the price rule from the modifier is applied.

```mermaid
flowchart LR
  Q["reference image<br/>+ modifier"]
  E["SigLIP image enc."]
  M["CombinerNet (residual MLP)<br/>img + modifier-text emb"]
  A["FAISS ANN<br/>top-50"]
  F["price from modifier"]
  R["re-rank"]
  O["top-K SKUs"]
  Q --> E
  E -->|"z_img"| M
  M -->|"fused q"| A
  A --> F
  F --> R
  R --> O
```

**Metrics at every stage** (n = 40)

| Stage | p50 ms | p95 ms | Metrics |
|---|---|---|---|
| 1 Encode reference image | 20.38 | 21.97 | `mean_l2_norm` = 1.000 |
| 2 Reason / fuse query | 14.73 | 26.79 | `fused_margin_target_vs_ref(mean)` = 0.136<br/>`fused_prefers_target` = 1.000 |
| 3 ANN retrieval (top-50) | 0.22 | 0.26 | `candidate_recall@50` = 1.000<br/>`mean_rank_when_found` = 1.380 |
| 4 Hard filters | 0.0 | 0.26 | `target_kept_rate` = 1.000<br/>`mean_pool_size` = 50.000<br/>`empty_pool_rate` = 0.000 |
| 5 Re-rank + top-K | 0.38 | 0.54 | `recall@1` = 0.725<br/>`recall@5` = 1.000<br/>`recall@10` = 1.000<br/>`mrr@10` = 0.863<br/>`ndcg@10` = 0.898<br/>`attribute_accuracy` = 0.931<br/>`recall@1_before_rerank` = 0.650<br/>`rerank_uplift_r@1` = 0.075 |

**Example 1** — `cmp-00` · query: “same style but in cream beige” (reference `SKU-0489`) · **✔ target @1**

![E example 1](outputs/flows/E_ex1.jpg)

| Stage | ms | Output |
|---|---|---|
| 1 Encode reference image | 21.0 | embedding_dim=1152; l2_norm=1.000 |
| 2 Reason / fuse query | 102.0 | mode=combiner_mlp; fused_margin_target_vs_ref=0.115; modifier_text=same style but in cream beige; note=residual MLP: img + gate*delta + W_t*txt |
| 3 ANN retrieval (top-50) | 0.2 | candidates=50; target_in_candidates=True; target_rank_in_ann=2; top1_cosine=0.320 |
| 4 Hard filters | 0.0 | filters={}; pool_size=50; target_kept=True |
| 5 Re-rank + top-K | 0.5 | returned=10; target_rank_ann_order=2; target_rank_final=1; top1=SKU-0490; top1_title=Cream Beige Ceramic Cone Shade Table Lamp |

**Example 2** — `cmp-02` · query: “same style but in emerald green” (reference `SKU-0185`) · **target @2**

![E example 2](outputs/flows/E_ex2.jpg)

| Stage | ms | Output |
|---|---|---|
| 1 Encode reference image | 21.1 | embedding_dim=1152; l2_norm=1.000 |
| 2 Reason / fuse query | 14.8 | mode=combiner_mlp; fused_margin_target_vs_ref=0.144; modifier_text=same style but in emerald green; note=residual MLP: img + gate*delta + W_t*txt |
| 3 ANN retrieval (top-50) | 0.2 | candidates=50; target_in_candidates=True; target_rank_in_ann=2; top1_cosine=0.384 |
| 4 Hard filters | 0.0 | filters={}; pool_size=50; target_kept=True |
| 5 Re-rank + top-K | 0.4 | returned=10; target_rank_ann_order=2; target_rank_final=2; top1=SKU-0199; top1_title=Emerald Green Suede High-Top Sneaker |

### F · Composed — vector_arithmetic

Training-free: q = norm(α·z_img + β·z_target_text − γ·z_source_text), captions built from the SigLIP probe and a regex parse of the modifier.

```mermaid
flowchart LR
  Q["reference image<br/>+ modifier"]
  E["SigLIP image enc."]
  M["norm(α·z_img + β·z_tgt − γ·z_src)<br/>captions from probe + regex"]
  A["FAISS ANN<br/>top-50"]
  F["price from modifier"]
  R["re-rank"]
  O["top-K SKUs"]
  Q --> E
  E -->|"z_img"| M
  M -->|"fused q"| A
  A --> F
  F --> R
  R --> O
```

**Metrics at every stage** (n = 40)

| Stage | p50 ms | p95 ms | Metrics |
|---|---|---|---|
| 1 Encode reference image | 20.18 | 26.91 | `mean_l2_norm` = 1.000 |
| 2 Reason / fuse query | 12.91 | 14.26 | `fused_margin_target_vs_ref(mean)` = 0.029<br/>`fused_prefers_target` = 0.850<br/>`parsed_color_accuracy` = 1.000 |
| 3 ANN retrieval (top-50) | 0.2 | 0.25 | `candidate_recall@50` = 1.000<br/>`mean_rank_when_found` = 2.880 |
| 4 Hard filters | 0.0 | 0.27 | `target_kept_rate` = 1.000<br/>`mean_pool_size` = 50.000<br/>`empty_pool_rate` = 0.000 |
| 5 Re-rank + top-K | 0.39 | 0.46 | `recall@1` = 0.550<br/>`recall@5` = 0.875<br/>`recall@10` = 0.950<br/>`mrr@10` = 0.682<br/>`ndcg@10` = 0.748<br/>`attribute_accuracy` = 0.875<br/>`recall@1_before_rerank` = 0.525<br/>`rerank_uplift_r@1` = 0.025 |

**Example 1** — `cmp-00` · query: “same style but in cream beige” (reference `SKU-0489`) · **✔ target @1**

![F example 1](outputs/flows/F_ex1.jpg)

| Stage | ms | Output |
|---|---|---|
| 1 Encode reference image | 21.0 | embedding_dim=1152; l2_norm=1.000 |
| 2 Reason / fuse query | 13.1 | mode=vector_arithmetic; fused_margin_target_vs_ref=0.025; target_caption=a cream beige table lamp; probed_category=table lamps; probed_color=charcoal; parsed_color_correct=True |
| 3 ANN retrieval (top-50) | 0.2 | candidates=50; target_in_candidates=True; target_rank_in_ann=1; top1_cosine=0.866 |
| 4 Hard filters | 0.0 | filters={}; pool_size=50; target_kept=True |
| 5 Re-rank + top-K | 0.4 | returned=10; target_rank_ann_order=1; target_rank_final=1; top1=SKU-0490; top1_title=Cream Beige Ceramic Cone Shade Table Lamp |

**Example 2** — `cmp-01` · query: “this one in white” (reference `SKU-0477`) · **target @3**

![F example 2](outputs/flows/F_ex2.jpg)

| Stage | ms | Output |
|---|---|---|
| 1 Encode reference image | 20.3 | embedding_dim=1152; l2_norm=1.000 |
| 2 Reason / fuse query | 13.2 | mode=vector_arithmetic; fused_margin_target_vs_ref=0.002; target_caption=a white table lamp; probed_category=table lamps; probed_color=navy blue; parsed_color_correct=True |
| 3 ANN retrieval (top-50) | 0.2 | candidates=50; target_in_candidates=True; target_rank_in_ann=2; top1_cosine=0.849 |
| 4 Hard filters | 0.0 | filters={}; pool_size=50; target_kept=True |
| 5 Re-rank + top-K | 0.4 | returned=10; target_rank_ann_order=2; target_rank_final=3; top1=SKU-0493; top1_title=White Ceramic Cone Shade Table Lamp |

### G · Cold-start SKU onboarding

20 SKUs are removed from a copy of the index, then live-upserted one by one and queried again with a noisy crop. Measures whether a brand-new SKU becomes top-1 immediately.

```mermaid
flowchart LR
  N["new product<br/>image + metadata"]
  E["SigLIP encode<br/>GPU"]
  U["append to FAISS<br/>+ metadata row"]
  P["persist index<br/>files"]
  T["image search<br/>(noisy crop)"]
  N --> E
  E -->|"z"| U
  U --> P
  P -->|"retrievable?"| T
```

**Metrics at every stage** (n = 20)

| Stage | p50 ms | p95 ms | Metrics |
|---|---|---|---|
| 1 Encode new image | 20.67 | 28.44 | `embedding_dim` = 1152 |
| 2 Append to FAISS + metadata | 8.52 | 11.08 | `index_growth_per_upsert` = 1<br/>`index_size_before→after` = 520→540 |
| 3 Persist index | 5.82 | 7.3 | `persisted_files` = 3 |
| 4 Retrieve new SKU | 21.57 | 23.37 | `recall@1` = 0.700<br/>`recall@5` = 0.900<br/>`recall@10` = 1.000<br/>`mrr@10` = 0.772 |

**Example 1** — `SKU-0331` · query: “noisy crop of the just-onboarded product” · **✔ new SKU top-1**

![G example 1](outputs/flows/G_ex1.jpg)

| Stage | ms | Output |
|---|---|---|
| 1 Encode new image | 34.8 | sku=COLD-SKU-0331 |
| 2 Append to FAISS + metadata | 9.3 | index_size=520→521 |
| 3 Persist index | 6.3 | files=faiss + vectors + meta + id_map |
| 4 Retrieve new SKU | 22.5 | target_rank=1; top1=COLD-SKU-0331 |

**Example 2** — `SKU-0404` · query: “noisy crop of the just-onboarded product” · **rank 3**

![G example 2](outputs/flows/G_ex2.jpg)

| Stage | ms | Output |
|---|---|---|
| 1 Encode new image | 21.3 | sku=COLD-SKU-0404 |
| 2 Append to FAISS + metadata | 8.0 | index_size=522→523 |
| 3 Persist index | 6.5 | files=faiss + vectors + meta + id_map |
| 4 Retrieve new SKU | 20.9 | target_rank=3; top1=SKU-0395 |

![flows overview](outputs/plots/flows_overview.png)

<!-- FLOWS:END -->

## Notes / limitations
* Live upsert only updates the SigLIP index (OpenCLIP is benchmark-only). The new SKU is persisted to `outputs/indices/` and `outputs/data/catalog_live.parquet`; re-running `run_pipeline.py --force` rebuilds the catalog from scratch.
* In Streamlit "Flask REST API" mode, product images, the latent-space vectors and metrics are read from the shared `outputs/` folder, so UI and API must run on the same machine.
* Related repos: Hybrid search (RRF), Learning-to-Rank and Query Understanding live in sibling folders; wiring this service in as a retrieval source is not done here.

## Presentation

A 67-slide deck (end-to-end flow, documentation overview, all models compared across flows, overall / flow / stage metrics, Streamlit story, appendix, glossary) lives in [`presentation/`](presentation/README.md) as PPTX and PDF.
