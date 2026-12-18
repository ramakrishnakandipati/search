"""Dataset + collate: HF fast-tokenizer word->subword alignment for BIO tags (labels on first subword)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase


def load_tokenizer(name_or_dir: str | Path) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(str(name_or_dir), use_fast=True)


def encode_words(tok: PreTrainedTokenizerBase, words: list[str], max_length: int) -> dict[str, Any]:
    """Tokenize pre-split words. Returns input_ids and word_index (first-subword position per kept word)."""
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=max_length)
    word_ids = enc.word_ids()
    first: dict[int, int] = {}
    for pos, wid in enumerate(word_ids):
        if wid is not None and wid not in first:
            first[wid] = pos
    word_index = [first[i] for i in sorted(first)]
    return {"input_ids": enc["input_ids"], "word_index": word_index}


class QueryDataset(Dataset):
    def __init__(self, path: str | Path, tok: PreTrainedTokenizerBase, verticals: list[str], tags: list[str],
                 max_length: int = 64) -> None:
        self.rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        self.tok, self.max_length = tok, max_length
        self.v2i = {v: i for i, v in enumerate(verticals)}
        self.t2i = {t: i for i, t in enumerate(tags)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        r = self.rows[i]
        e = encode_words(self.tok, r["tokens"], self.max_length)
        n = len(e["word_index"])
        return {"input_ids": e["input_ids"], "word_index": e["word_index"],
                "tag_ids": [self.t2i[t] for t in r["tags"][:n]], "intent": self.v2i[r["vertical"]]}


def make_collate(pad_id: int):
    def collate(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        L = max(len(x["input_ids"]) for x in items)
        W = max(len(x["word_index"]) for x in items)
        ids = torch.full((len(items), L), pad_id, dtype=torch.long)
        att = torch.zeros(len(items), L, dtype=torch.long)
        widx = torch.zeros(len(items), W, dtype=torch.long)
        wmask = torch.zeros(len(items), W, dtype=torch.bool)
        tags = torch.zeros(len(items), W, dtype=torch.long)
        for b, x in enumerate(items):
            n, w = len(x["input_ids"]), len(x["word_index"])
            ids[b, :n] = torch.tensor(x["input_ids"])
            att[b, :n] = 1
            widx[b, :w] = torch.tensor(x["word_index"])
            wmask[b, :w] = True
            tags[b, :w] = torch.tensor(x["tag_ids"])
        return {"input_ids": ids, "attention_mask": att, "word_index": widx, "word_mask": wmask,
                "tag_ids": tags, "intent": torch.tensor([x["intent"] for x in items])}
    return collate
