#!/usr/bin/env python
"""TrustRAG Studio for paper Q&A: API LLM, local BGE embeddings and BGE reranker.

Same UI as ``app.py``; only the default config (``configs/paper.json``) differs.
"""
import os

from app import main

if __name__ == "__main__":
    main(default_config=os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "paper.json"))
