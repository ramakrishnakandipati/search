"""Shared fixtures: heuristic backend (no GPU/checkpoint needed) and a fake OpenAI-compatible Qwen server."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_gen.llm_distiller import LLMTeacher  # noqa: E402
from src.pipeline.backends import HeuristicBackend, StudentOutput, VERTICALS  # noqa: E402
from src.pipeline.qu_router import QURouter  # noqa: E402

TEACHER_ANSWER = {"vertical": "apparel_dresses", "entities": [{"text": "red", "label": "COLOR"}, {"text": "dress", "label": "CATEGORY"}]}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"data": [{"id": "qwen3-vl-30b-a3b-instruct"}]})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._send({"choices": [{"message": {"content": json.dumps(TEACHER_ANSWER)}}]})


@pytest.fixture(scope="session")
def fake_llm_url():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


class LowConfidenceBackend(HeuristicBackend):
    """Heuristic tags but flat probabilities -> forces the low-confidence path."""

    def infer(self, batch_words):
        outs = super().infer(batch_words)
        return [StudentOutput(np.full(len(VERTICALS), 1 / len(VERTICALS)) + np.eye(len(VERTICALS))[0] * 0.05, o.tags) for o in outs]


class NoTagBackend(HeuristicBackend):
    """Tags nothing (all O) -> exercises the deterministic full-query regex fallbacks."""

    def infer(self, batch_words):
        outs = super().infer(batch_words)
        return [StudentOutput(o.probs, ["O"] * len(o.tags)) for o in outs]


def offline_teacher() -> LLMTeacher:
    return LLMTeacher(base_url="http://127.0.0.1:9/v1")  # closed port -> unreachable


@pytest.fixture()
def router():
    return QURouter(backend=HeuristicBackend(), teacher=offline_teacher())


@pytest.fixture()
def online_teacher(fake_llm_url):
    t = LLMTeacher(base_url=fake_llm_url)
    assert t.is_online(force=True)
    return t
