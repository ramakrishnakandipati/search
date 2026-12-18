"""Loads every trained artifact once and wires the cascade; shared by API, UI and scripts."""
from __future__ import annotations

import pandas as pd

from src.config import load_config, out_path
from src.data.catalog import CatalogIndex
from src.models.cascade_engine import CascadeEngine
from src.models.prefix_trie import PrefixTrie
from src.models.semantic_matcher import SemanticMatcher
from src.models.t5_rewriter import T5Rewriter
from src.utils.llm_client import LLMClient, RuleRewriter

ATTR_FIELDS = ("color", "gender", "brand", "features")


def attr_groups(catalog: pd.DataFrame) -> dict[str, set[str]]:
    from src.data.catalog import tokenize
    g = {"color": set(), "gender": set(), "brand": set(), "feature": set()}
    for col, key in (("color", "color"), ("gender", "gender"), ("brand", "brand")):
        for v in catalog[col].dropna().unique():
            if v:
                g[key].update(tokenize(v)[0])
    for f in catalog["features"].dropna().unique():
        for part in f.split("|"):
            g["feature"].update(tokenize(part)[0])
    return g


def build_rule_rewriter(catalog: pd.DataFrame, idx: CatalogIndex, trie: PrefixTrie) -> RuleRewriter:
    return RuleRewriter(idx.vocab, attr_groups(catalog), corrector=trie.correct_query)


class Services:
    def __init__(self, cfg, catalog, idx, trie, t5, matcher, llm, engine):
        self.cfg, self.catalog, self.idx, self.trie = cfg, catalog, idx, trie
        self.t5, self.matcher, self.llm, self.engine = t5, matcher, llm, engine


def load_services(cfg: dict | None = None, data_dir=None, models_dir=None, load_t5: bool = True) -> Services:
    cfg = cfg or load_config()
    d = data_dir or out_path("data")
    catalog = pd.read_csv(d / "catalog.csv", keep_default_na=False)
    idx = CatalogIndex(catalog)
    trie = PrefixTrie.load(out_path("models", "prefix_trie.pkl"))
    matcher = SemanticMatcher(cfg).load()
    t5 = T5Rewriter(cfg).load() if load_t5 else None
    llm = LLMClient(cfg, fallback=build_rule_rewriter(catalog, idx, trie))
    engine = CascadeEngine(cfg, idx, trie, t5, matcher, llm)
    engine.warmup()
    return Services(cfg, catalog, idx, trie, t5, matcher, llm, engine)
