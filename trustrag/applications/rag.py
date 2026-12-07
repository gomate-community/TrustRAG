"""RAG with a local LLM, local embeddings and a BGE reranker.

Kept for backwards compatibility; the implementation lives in
:mod:`trustrag.applications.rag_app`. Set ``app_config.llm_model_path`` to
the local chat model directory.
"""
from trustrag.applications.rag_app import ApplicationConfig
from trustrag.applications.rag_app import RagApplication as _RagApplication

__all__ = ["ApplicationConfig", "RagApplication"]


class RagApplication(_RagApplication):
    legacy_defaults = {
        "embedding": {"backend": "sentence_transformer"},
        "pipeline": {"use_rewriter": False, "use_judger": False, "use_citation": False},
    }
