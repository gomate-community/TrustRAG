"""RAG with an OpenAI-compatible LLM, local BGE embeddings and a BGE reranker.

Kept for backwards compatibility; the implementation lives in
:mod:`trustrag.applications.rag_app`. Configure the LLM endpoint with
``app_config.api_key`` / ``app_config.base_url`` / ``app_config.model_name``
(or ``OPENAI_API_KEY`` / ``OPENAI_BASE_URL``).
"""
from trustrag.applications.rag_app import ApplicationConfig
from trustrag.applications.rag_app import RagApplication as _RagApplication

__all__ = ["ApplicationConfig", "RagApplication"]


class RagApplication(_RagApplication):
    legacy_defaults = {
        "embedding": {"backend": "flag_model"},
        "pipeline": {"use_citation": False},
    }
