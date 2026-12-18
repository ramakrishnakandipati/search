import numpy as np

from src.data.synthetic_generator import SEGMENTS, exam_prob
from src.evaluation import metrics as M


def test_split_is_time_ordered_and_disjoint(world):
    q = world["queries"]
    sets = {n: set(q[q.split == n].query_id) for n in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["val"] & sets["test"]) and not (sets["train"] & sets["test"])
    assert q[q.split == "train"].timestamp.max() <= q[q.split == "val"].timestamp.min()
    assert q[q.split == "val"].timestamp.max() <= q[q.split == "test"].timestamp.min()


def test_impressions_and_labels(world):
    imps = world["imps"]
    assert imps.groupby("query_id").size().between(50, 100).all()
    assert set(imps.label.unique()) <= {0, 1, 2, 3}
    # position bias: top positions are clicked more than deep positions
    ctr = imps.groupby("position").label.apply(lambda x: (x >= 1).mean())
    assert ctr.loc[1:3].mean() > ctr.loc[40:60].mean()


def test_feature_matrix_shape_and_finite(world):
    fb = world["fb"]
    for s in world["S"].values():
        assert s["X"].shape == (len(s["rows"]["item_idx"]), len(fb.names))
        assert np.isfinite(s["X"]).all()
    assert fb.scale(world["S"]["val"]["X"]).std() < 5


def test_price_ratio_correct(world):
    fb, s = world["fb"], world["S"]["test"]
    j = fb.names.index("price_to_aov")
    r = s["rows"]
    expect = world["items"].price.to_numpy()[r["item_idx"]] / world["users"].aov.to_numpy()[r["user_id"]]
    assert np.allclose(s["X"][:, j], expect, rtol=1e-4)


def test_session_similarity_zero_without_clicks(world):
    fb, s = world["fb"], world["S"]["test"]
    sim, ln = fb.names.index("session_sim"), fb.names.index("session_len")
    assert (s["X"][s["X"][:, ln] == 0, sim] == 0).all()
    assert (s["X"][s["X"][:, ln] > 0, sim] != 0).any()


def test_user_history_is_point_in_time(world):
    """The very first query of any user must see zero history for every category."""
    fb, s = world["fb"], world["S"]["train"]
    r = s["rows"]
    first = s["q"].sort_values("timestamp").groupby("user_id").head(1).query_id
    m = np.isin(r["query_id"], first)
    assert (r["hist_impr"][m] == 0).all() and (r["hist_clicks"][m] == 0).all()


def test_leave_one_out_removes_own_label(world):
    fb, s = world["fb"], world["S"]["train"]
    r = s["rows"]
    j = fb.names.index("item_impr_log")
    X_loo, X_full = s["X"], fb.transform(r, loo=False)
    assert (X_loo[:, j] <= X_full[:, j] + 1e-6).all() and (X_loo[:, j] < X_full[:, j]).any()


def test_metrics_perfect_and_random():
    labels = np.array([3, 2, 0, 0, 1, 0, 0, 0], float)
    qid = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    b = M.group_bounds(qid)
    mask = M.to_padded(np.ones(8), b) > 0
    lab = M.to_padded(labels, b)
    perfect = M.ndcg_at_k(M.to_padded(labels, b), lab, mask, 4)
    assert np.allclose(perfect, 1.0)
    worst = M.ndcg_at_k(M.to_padded(-labels, b), lab, mask, 2)
    assert worst[0] < 0.5
    assert M.gini(np.ones(100)) < 1e-9 and M.gini(np.r_[np.zeros(99), 1]) > 0.98
    assert exam_prob(np.array([1]))[0] > exam_prob(np.array([10]))[0]
    assert len(SEGMENTS) == 5
