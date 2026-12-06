"""RAG with an OpenAI-compatible LLM and embedding API.

Kept for backwards compatibility; the implementation lives in
:mod:`trustrag.applications.rag_app`.
"""
from trustrag.applications.rag_app import ApplicationConfig, RagApplication

__all__ = ["ApplicationConfig", "RagApplication"]
