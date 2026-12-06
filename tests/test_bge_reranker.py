"""BgeReranker logic with a stub model (runs only where torch is installed)."""
import pytest

torch = pytest.importorskip("torch")

from trustrag.modules.reranker import bge_reranker  # noqa: E402
from trustrag.modules.reranker.bge_reranker import BgeReranker, BgeRerankerConfig  # noqa: E402


class StubTokenizer:
    def __call__(self, pairs, **kwargs):
        self.last_kwargs = kwargs
        lengths = torch.tensor([[float(len(doc))] for _, doc in pairs])
        return _Batch({"x": lengths})


class _Batch(dict):
    def to(self, device):
        return self


class StubModel(torch.nn.Module):
    def forward(self, x, return_dict=True):
        return type("Out", (), {"logits": x})()


@pytest.fixture
def reranker(monkeypatch):
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: StubTokenizer())
    monkeypatch.setattr("transformers.AutoModelForSequenceClassification.from_pretrained",
                        lambda *a, **k: StubModel())
    return BgeReranker(BgeRerankerConfig("stub", device="cpu", batch_size=2))


def test_top_k_and_batching(reranker):
    docs = ["a", "aaaa", "aa", "aaa", "aaaaa"]
    ranked = reranker.rerank("q", docs, k=2)
    assert [d["text"] for d in ranked] == ["aaaaa", "aaaa"]
    assert len(reranker.rerank("q", docs, k=None)) == 5
    assert [d["text"] for d in reranker.rerank("q", docs, is_sorted=False)] == docs
    assert reranker.rerank("q", []) == []


def test_validation(reranker):
    with pytest.raises(ValueError):
        reranker.rerank("q", ["a"], k=0)
    with pytest.raises(ValueError):
        BgeRerankerConfig(batch_size=0)


def test_default_device_prefers_cuda_then_mps(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert bge_reranker._default_device() == "mps"
