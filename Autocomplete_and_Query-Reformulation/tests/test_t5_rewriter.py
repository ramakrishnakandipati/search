import json

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_checkpoint_and_history_saved(tiny):
    from src.config import out_path
    assert (out_path("models", "t5_rewriter") / "config.json").exists()
    h = json.loads(out_path("metrics", "t5_training_history.json").read_text())
    assert len(h["history"]) == 3 and h["history"][-1]["val_loss"] < h["history"][0]["val_loss"]


def test_gpu_beam_inference(tiny):
    t5 = tiny["svc"].t5
    assert next(t5.model.parameters()).is_cuda
    cands, ms = t5.rewrite("runnign shos")
    assert 1 <= len(cands) <= 4 and ms > 0
    assert all(0.0 <= c <= 1.0 for _, c in cands)
    assert cands == sorted(cands, key=lambda x: -x[1])


def test_batched_matches_single_shape(tiny):
    t5 = tiny["svc"].t5
    batch, ms = t5.rewrite_batch(["runnign shos", "bluetoth speker", "waterprof jaket"])
    assert len(batch) == 3 and all(b for b in batch) and ms > 0


def test_learns_target_pairs(tiny):
    t5 = tiny["svc"].t5
    te = tiny["data"]["test"].head(60)
    outs, _ = t5.rewrite_batch(te.source.tolist())
    em = sum(o[0][0] == t for o, t in zip(outs, te.target))
    assert em / len(te) > 0.3
