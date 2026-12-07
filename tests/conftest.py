"""Shared fakes: deterministic embeddings and a scripted chat model (no network, no torch)."""
import hashlib
import re
import sys
from pathlib import Path
from typing import Callable, List

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trustrag.modules.vector.base import EmbeddingGenerator  # noqa: E402


class FakeEmbedding(EmbeddingGenerator):
    """Bag-of-tokens hashing embedding: texts sharing words get similar vectors."""

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.calls = 0

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype="float32")
        for tok in re.findall(r"\w", text.lower()):
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            v[h % self.dim] += 1.0
        return v

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        self.calls += 1
        return np.stack([self._vec(t) for t in texts])


class FakeLLM:
    """Chat client with the ``chat(system, history, gen_conf)`` interface."""

    def __init__(self, reply: Callable[[str], str] = lambda prompt: "ok"):
        self.reply = reply
        self.calls = []

    def chat(self, system, history, gen_conf=None):
        self.calls.append({"system": system, "history": [dict(m) for m in history], "gen_conf": gen_conf})
        return self.reply(history[-1]["content"]), 1


@pytest.fixture
def fake_embedding():
    return FakeEmbedding()


@pytest.fixture
def no_trustrag_env(monkeypatch):
    import os
    for key in list(os.environ):
        if key.startswith("TRUSTRAG_") or key in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
            monkeypatch.delenv(key, raising=False)
