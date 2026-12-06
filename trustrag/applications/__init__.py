"""High-level applications built from TrustRAG modules.

Names are resolved lazily so that importing this package does not pull in
torch or other heavy dependencies.
"""
import importlib

_EXPORTS = {
    "RagApplication": "trustrag.applications.rag_app",
    "ApplicationConfig": "trustrag.applications.rag_app",
    "settings_from_legacy": "trustrag.applications.rag_app",
    "RewriterApp": "trustrag.applications.rewriter",
    "RerankerApp": "trustrag.applications.rerank",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
