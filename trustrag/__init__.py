"""TrustRAG: RAG framework with reliable input and trusted output.

Importing ``trustrag`` is intentionally cheap: heavy optional dependencies
(torch, transformers, vector databases, ...) are only imported by the
submodules that need them.
"""
from trustrag.version import __version__

__all__ = ["__version__"]
