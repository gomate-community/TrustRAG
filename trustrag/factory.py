"""Build pipeline components from :class:`trustrag.config.Settings`.

Every builder imports its implementation lazily, so only the dependencies of
the configured backends need to be installed.
"""
from typing import Optional

from trustrag.config.settings import (
    EmbeddingSettings,
    LLMSettings,
    PathSettings,
    RerankerSettings,
    Settings,
)
from trustrag.modules.generator import build_llm


def build_embedding(settings: EmbeddingSettings):
    from trustrag.modules.vector.embedding import EmbeddingFactory
    return EmbeddingFactory.from_settings(settings)


def build_retriever(embedding: EmbeddingSettings, paths: PathSettings, embedding_generator=None):
    from trustrag.modules.retrieval.dense_retriever import DenseRetriever, DenseRetrieverConfig

    config = DenseRetrieverConfig(
        model_name_or_path=embedding.model or ".",
        dim=embedding.dim,
        index_path=paths.index_dir,
        batch_size=embedding.batch_size,
        normalize=embedding.normalize,
    )
    return DenseRetriever(config, embedding_generator or build_embedding(embedding))


def build_reranker(settings: RerankerSettings):
    """Return a reranker, or ``None`` when reranking is disabled."""
    if not settings.enabled:
        return None
    backend = settings.backend.lower()
    if backend == "bge":
        from trustrag.modules.reranker.bge_reranker import BgeReranker, BgeRerankerConfig
        return BgeReranker(BgeRerankerConfig.from_settings(settings))
    raise ValueError(f"Unknown reranker backend {settings.backend!r}; supported: 'bge'")


def build_web_searcher(proxy: Optional[str] = None, timeout: int = 20):
    from trustrag.modules.retrieval.web_retriever import DuckduckSearcher
    return DuckduckSearcher(proxy=proxy, timeout=timeout)


__all__ = [
    "LLMSettings",
    "Settings",
    "build_embedding",
    "build_llm",
    "build_reranker",
    "build_retriever",
    "build_web_searcher",
]
