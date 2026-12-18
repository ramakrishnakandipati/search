"""Session fixtures: a small but real pipeline (data -> T5 -> trie -> FAISS) built in a temp outputs dir."""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config as config


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("outputs")
    old = config.OUTPUTS
    config.OUTPUTS = tmp
    try:
        cfg = copy.deepcopy(config.load_config())
        cfg["data"].update(n_catalog=1500, n_queries=3000, n_pairs=500)
        cfg["t5"].update(epochs=3, batch_size=32)
        cfg["llm"]["base_url"] = "http://127.0.0.1:9/v1"   # guaranteed-offline port
        cfg["llm"]["health_timeout_s"] = 0.5
        from src.data.synthetic_generator import generate_all
        from src.models.prefix_trie import PrefixTrie
        from src.models.semantic_matcher import SemanticMatcher
        from src.models.t5_rewriter import T5Rewriter
        d = generate_all(cfg)
        T5Rewriter(cfg).train(d["train"], d["val"])
        PrefixTrie.from_config(cfg).build(d["qlog"]).save(config.out_path("models", "prefix_trie.pkl"))
        SemanticMatcher(cfg).build(d["qlog"])
        from src.services import load_services
        svc = load_services(cfg, data_dir=config.out_path("data"))
        yield {"cfg": cfg, "data": d, "svc": svc, "tmp": tmp}
    finally:
        config.OUTPUTS = old
