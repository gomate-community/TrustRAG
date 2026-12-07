#!/usr/bin/env python
"""TrustRAG Studio with local models (transformers LLM, local embeddings, BGE reranker).

Same UI as ``app.py``; only the default config differs. Point the config at
your model directories with environment variables, e.g.::

    TRUSTRAG_LLM_MODEL=/models/Qwen3-4B \
    TRUSTRAG_EMBEDDING_MODEL=/models/bge-large-zh-v1.5 \
    TRUSTRAG_RERANKER_MODEL=/models/bge-reranker-large \
    python app_local_model.py
"""
import os

from app import main

if __name__ == "__main__":
    main(default_config=os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "local.json"))
