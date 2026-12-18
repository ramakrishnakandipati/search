import numpy as np
import torch

from src.data.synthetic_generator import CAT_NAMES
from src.evaluation.metrics import evaluate_ranking
from src.models.dcn_v2 import LOSSES, DCNv2Ranker, build_dcn_data
from src.models.lgbm_ranker import LGBMRankerModel
from src.models.reranker import GuardrailReranker
from src.models.xgb_ranker import XGBRankerModel


def _eval(world, scores):
    r = world["S"]["test"]["rows"]
    return evaluate_ranking(scores, r, len(world["items"]), world["items"].price.to_numpy(), world["users"].aov.to_numpy())


def _random_true_ndcg(world):
    rng = np.random.default_rng(0)
    return _eval(world, rng.normal(size=len(world["S"]["test"]["X"])))["ndcg@10_true"]


def _gb(world, name):
    X = world["S"][name]["X"]
    return np.hstack([X, np.ones((len(X), 1), np.float32)])


def test_xgb_trains_and_beats_random(world):
    tr, va = world["S"]["train"]["rows"], world["S"]["val"]["rows"]
    m = XGBRankerModel(world["cfg"]).fit(_gb(world, "train"), tr["label"], tr["query_id"], _gb(world, "val"), va["label"],
                                        va["query_id"], world["fb"].names + ["display_position"])
    assert m.device in ("cuda", "cpu")
    assert _eval(world, m.predict(_gb(world, "test")))["ndcg@10_true"] > _random_true_ndcg(world)
    assert len(m.importances()) > 0 and m.contributions(_gb(world, "val")[:50]).shape[1] == len(m.feature_names)


def test_lgbm_trains_with_fallback(world):
    tr, va = world["S"]["train"]["rows"], world["S"]["val"]["rows"]
    m = LGBMRankerModel(world["cfg"]).fit(_gb(world, "train"), tr["label"], tr["query_id"], _gb(world, "val"), va["label"],
                                         va["query_id"], world["fb"].names + ["display_position"])
    assert m.device in ("gpu", "cpu")
    assert _eval(world, m.predict(_gb(world, "test")))["ndcg@10_true"] > _random_true_ndcg(world)


def _dcn_data(world, name, device):
    s, fb = world["S"][name], world["fb"]
    from src.data.feature_pipeline import session_vectors
    q_emb = np.stack([world["retr"].score_query(t)["q_emb"] for t in s["q"]["query_text"]])
    return build_dcn_data(fb.scale(s["X"]), s["rows"], world["items"].category_id.to_numpy(), q_emb,
                          session_vectors(s["rows"]["sess_clicks"], world["emb"]), device)


def test_losses_finite_and_ordered():
    torch.manual_seed(0)
    y = torch.tensor([[3., 0, 1, 0, 0], [0, 0, 0, 0, 0]])
    m = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    good = torch.tensor([[5., -1, 2, -1, 0], [0, 0, 0, 0, 0]])
    bad = -good
    for name, f in LOSSES.items():
        lg, lb = f(good, y, m), f(bad, y, m)
        assert torch.isfinite(lg) and torch.isfinite(lb), name
        assert lg < lb, name


def test_dcn_trains_listwise_and_position_clamp(world):
    cfg = world["cfg"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, te = (_dcn_data(world, n, dev) for n in ("train", "val", "test"))
    model = DCNv2Ranker(cfg, len(world["fb"].names), len(world["users"]), len(CAT_NAMES), world["emb"]).fit(tr, va)
    assert len(model.history) == cfg["models"]["dcn"]["epochs"] and np.isfinite([h["train_loss"] for h in model.history]).all()
    base = model.predict(te)
    te.pos = torch.randint(1, 100, te.pos.shape, device=te.pos.device)       # scramble the displayed positions
    assert np.allclose(model.predict(te), base, atol=1e-3), "clamped inference must ignore display_position"
    assert not np.allclose(model.predict(te, "actual"), base, atol=1e-3), "actual-position mode should depend on position"
    assert _eval(world, base)["ndcg@10_true"] > _random_true_ndcg(world)


def test_reranker_guardrails_and_diversity(world):
    cfg, items = world["cfg"], world["items"]
    rr = GuardrailReranker(cfg, items, world["emb"])
    idx = np.arange(80)
    scores = np.random.default_rng(1).normal(size=80)
    pick, info = rr.rerank(idx, scores, 10, 0.0)
    chosen = idx[pick]
    assert (items.stock_qty.to_numpy()[chosen] >= 1).all()
    assert (items.margin.to_numpy()[chosen] >= cfg["guardrails"]["margin_floor"]).all() or info["margin_floor_relaxed"]
    ok = (items.stock_qty.to_numpy()[idx] >= 1) & (items.margin.to_numpy()[idx] >= cfg["guardrails"]["margin_floor"])
    assert list(chosen) == list(idx[ok][np.argsort(-scores[ok])][:10])          # lambda=0 == pure relevance
    pick2, _ = rr.rerank(idx, scores, 10, 0.8)
    cats = items.category_id.to_numpy()[idx[pick2]]
    assert np.bincount(cats).max() <= cfg["guardrails"]["category_cap"]
