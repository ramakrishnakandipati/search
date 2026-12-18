"""Shared document helpers."""
from __future__ import annotations

from typing import Any

from .tokenizer import join_fields


def document_text(doc: dict[str, Any]) -> str:
    """Single indexable string for a product record."""
    oem = " ".join(doc.get("oem_codes") or [])
    return join_fields([doc.get("title", ""), doc.get("brand", ""), doc.get("category", ""),
                        doc.get("sku", ""), oem, doc.get("description", "")])
