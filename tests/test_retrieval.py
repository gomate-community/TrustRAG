import numpy as np
import pytest

from trustrag.modules.retrieval.bm25s_retriever import BM25Retriever, BM25RetrieverConfig
from trustrag.modules.retrieval.dense_retriever import DenseRetriever, DenseRetrieverConfig
from trustrag.modules.retrieval.hybrid_retriever import HybridRetriever, HybridRetrieverConfig
from trustrag.modules.vector.embedding import EmbeddingFactory

DOCS = ["apples are red fruit", "bananas are yellow fruit", "the sky is blue", "cars drive on roads"]


def test_dense_retrieve_infers_dim_and_ranks(fake_embedding):
    r = DenseRetriever(DenseRetrieverConfig(), fake_embedding)
    r.build_from_texts(DOCS)
    assert r.config.dim == fake_embedding.dim and len(r) == 4
    results = r.retrieve("red apples", top_k=2)
    assert results[0]["text"] == DOCS[0]
    assert isinstance(results[0]["score"], float)


def test_dense_top_k_larger_than_corpus_returns_no_padding(fake_embedding):
    r = DenseRetriever(DenseRetrieverConfig(), fake_embedding)
    r.build_from_texts(DOCS[:2])
    results = r.retrieve("fruit", top_k=10)
    assert len(results) == 2
    assert len({x["text"] for x in results}) == 2


def test_dense_empty_index_returns_empty(fake_embedding):
    assert DenseRetriever(DenseRetrieverConfig(), fake_embedding).retrieve("x") == []


def test_dense_save_load_roundtrip(tmp_path, fake_embedding):
    r = DenseRetriever(DenseRetrieverConfig(index_path=str(tmp_path)), fake_embedding)
    r.build_from_texts(DOCS)
    r.save_index()
    assert DenseRetriever.index_exists(str(tmp_path))
    r2 = DenseRetriever(DenseRetrieverConfig(index_path=str(tmp_path)), fake_embedding).load_index()
    assert len(r2) == 4 and r2.config.dim == fake_embedding.dim
    assert r2.retrieve("blue sky", 1)[0]["text"] == DOCS[2]
    r2.add_text("trains run on rails")
    assert len(r2) == 5


def test_dense_dimension_mismatch_is_reported(fake_embedding):
    r = DenseRetriever(DenseRetrieverConfig(dim=8), fake_embedding)
    with pytest.raises(ValueError, match="dimension"):
        r.add_texts(["x"])


def test_dense_reset(fake_embedding):
    r = DenseRetriever(DenseRetrieverConfig(), fake_embedding)
    r.build_from_texts(DOCS)
    r.reset()
    assert len(r) == 0 and r.retrieve("fruit") == []


def test_bm25_top_k_clamped():
    r = BM25Retriever(BM25RetrieverConfig(tokenizer_func="jieba"))
    r.build_from_texts(DOCS[:2])
    results = r.retrieve("yellow bananas", top_k=10)
    assert len(results) == 2 and results[0]["text"] == DOCS[1]


def test_hybrid_respects_top_k_and_normalises(fake_embedding):
    cfg = HybridRetrieverConfig(BM25RetrieverConfig(tokenizer_func="jieba"), DenseRetrieverConfig())
    r = HybridRetriever(cfg, fake_embedding)
    r.build_from_texts(DOCS)
    results = r.retrieve("red apples fruit", top_k=2)
    assert len(results) == 2
    assert results[0]["text"] == DOCS[0]
    assert all(0.0 <= x["score"] <= 1.0 for x in results)


def test_embedding_factory_custom_server_requires_url(monkeypatch):
    monkeypatch.delenv("TRUSTRAG_EMBEDDING_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="api_url"):
        EmbeddingFactory.create_embedding_generator("custom_server")
    emb = EmbeddingFactory.create_embedding_generator("custom_server", base_url="http://localhost:1/v1/embeddings")
    assert emb.api_url == "http://localhost:1/v1/embeddings"
    assert "Authorization" not in emb.headers
    with pytest.raises(ValueError):
        EmbeddingFactory.create_embedding_generator("nope")
    assert "flag_model" in EmbeddingFactory.get_available_embedding_types()


def test_cosine_similarity():
    from trustrag.modules.vector.base import EmbeddingGenerator
    assert EmbeddingGenerator.cosine_similarity(np.array([1.0, 0]), np.array([1.0, 0])) == pytest.approx(1.0)
