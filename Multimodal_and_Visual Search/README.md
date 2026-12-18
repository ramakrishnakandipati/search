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
api/                   app.py (Flask + Flasgger) · schemas.py
ui/streamlit_app.py    5-tab workbench (direct engine or REST)
tests/                 test_encoders · test_composed_search · test_api
outputs/               data/ models/ indices/ metrics/ plots/ screenshots/ logs/ cache/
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
python run_pipeline.py            # data → embeddings → FAISS → train CombinerNet → evaluate → plots (~11 min with live VLM)
python run_pipeline.py --skip-openclip --force
python api/app.py                 # http://127.0.0.1:5055  ·  Swagger: /apidocs
streamlit run ui/streamlit_app.py # sidebar toggles Direct engine ↔ Flask REST API
pytest -q                         # 35 tests, isolated temp outputs dir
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
```
Add `?include_vectors=1` to a search to also receive the query/text/fused embeddings (used by the UI's latent-space tab).

## Results (120 benchmark queries, 540 SKUs, RTX 3090)
Relevance = hit-rate style Recall@K (any relevant SKU in top-K); MRR/NDCG@10 binary relevance; attribute accuracy = fraction of expected attributes matched by the top-1.

| Group | Config | R@1 | R@5 | R@10 | MRR@10 | NDCG@10 | Attr.acc | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| image→image | SigLIP | 0.600 | 0.825 | 0.875 | 0.698 | 0.741 | 0.869 | 42 | 48 |
| image→image | OpenCLIP | 0.750 | 0.950 | 0.975 | 0.833 | 0.868 | 0.938 | 38 | 44 |
| text→image | SigLIP | 0.325 | 0.825 | 0.925 | 0.505 | 0.606 | 0.744 | 33 | 37 |
| text→image | OpenCLIP | 0.525 | 0.800 | 0.875 | 0.657 | 0.711 | 0.819 | 21 | 28 |
| composed | combiner_mlp | 0.725 | 1.000 | 1.000 | 0.854 | 0.892 | 0.931 | 81 | 128 |
| composed | vlm_guided | 0.300 | 0.800 | 0.900 | 0.503 | 0.600 | 0.769 | 3034 | 14534 |
| composed | vector_arithmetic | 0.150 | 0.725 | 0.900 | 0.360 | 0.489 | 0.712 | 71 | 105 |
| composed | vlm_guided (no hard filters, ablation) | 0.200 | 0.550 | 0.775 | 0.359 | 0.457 | 0.662 | 6522 | 12152 |

Honest reading:
* **OpenCLIP out-performs SigLIP on this synthetic catalog** for both i2i and t2i Recall@1 (SigLIP is better at text→image R@10 only). SigLIP's attribute-binding advantage did not show on flat procedural renders; this may differ on real photos.
* **CombinerNet is best and fastest for composed queries**, but it is trained on the same synthetic color-swap task. Evaluation uses *held-out* (category, silhouette, material) groups – 9 of 36 – so no SKU of the eval groups is ever a training reference or target; it still only generalises within this task family.
* `vlm_guided` is slowest (a 30B VLM call; p95 includes occasional multi-second stalls on a shared GPU) and its hard filters are what make it competitive: the VLM caption restates the colour but loses silhouette/material, so ranking inside the filtered pool leans on the image embedding.
* `vector_arithmetic` needs no training and is cheap, but the reference colour dominates the image embedding, so top-1 is often wrong though top-10 is good.
* One of the 40 vlm_guided queries hit the fallback during the run (shown in `evaluation_summary.json → reasoner_sources`).

Plots: `outputs/plots/{recall_at_k,latency_breakdown,training_loss,latent_space_umap}.png`. Screenshots: `outputs/screenshots/`.

## Notes / limitations
* Live upsert only updates the SigLIP index (OpenCLIP is benchmark-only). The new SKU is persisted to `outputs/indices/` and `outputs/data/catalog_live.parquet`; re-running `run_pipeline.py --force` rebuilds the catalog from scratch.
* In Streamlit "Flask REST API" mode, product images, the latent-space vectors and metrics are read from the shared `outputs/` folder, so UI and API must run on the same machine.
* Related repos: Hybrid search (RRF), Learning-to-Rank and Query Understanding live in sibling folders; wiring this service in as a retrieval source is not done here.
