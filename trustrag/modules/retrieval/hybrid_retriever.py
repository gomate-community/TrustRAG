#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hybrid retriever: weighted fusion of BM25 and dense retrieval."""
from typing import Dict, List, Optional

from trustrag.modules.retrieval.base import BaseConfig, BaseRetriever
from trustrag.modules.retrieval.bm25s_retriever import BM25Retriever, BM25RetrieverConfig
from trustrag.modules.retrieval.dense_retriever import DenseRetriever, DenseRetrieverConfig
from trustrag.modules.vector.base import EmbeddingGenerator


class HybridRetrieverConfig(BaseConfig):
    """
    Attributes:
        bm25_config: Configuration for the BM25 retriever.
        dense_config: Configuration for the dense retriever.
        bm25_weight / dense_weight: Weights of the (min-max normalised) scores.
        candidate_multiplier: Each retriever returns ``top_k * candidate_multiplier``
            candidates before fusion, so documents ranked just outside one
            retriever's top-k can still win on the combined score.
    """

    def __init__(self, bm25_config: BM25RetrieverConfig, dense_config: DenseRetrieverConfig,
                 bm25_weight: float = 0.5, dense_weight: float = 0.5, candidate_multiplier: int = 3):
        self.bm25_config = bm25_config
        self.dense_config = dense_config
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.candidate_multiplier = candidate_multiplier

    def validate(self):
        if self.bm25_weight < 0 or self.dense_weight < 0 or (self.bm25_weight + self.dense_weight) == 0:
            raise ValueError("Weights must be non-negative and not both zero.")
        if self.candidate_multiplier < 1:
            raise ValueError("candidate_multiplier must be >= 1")


def _min_max(results: List[Dict]) -> Dict[str, float]:
    """Scale scores to [0, 1]; BM25 and cosine scores live on different scales."""
    if not results:
        return {}
    scores = [float(r['score']) for r in results]
    lo, hi = min(scores), max(scores)
    span = hi - lo
    out: Dict[str, float] = {}
    for r, s in zip(results, scores):
        norm = (s - lo) / span if span > 0 else 1.0
        out[r['text']] = max(out.get(r['text'], 0.0), norm)
    return out


class HybridRetriever(BaseRetriever):
    def __init__(self, config: HybridRetrieverConfig, embedding_generator: EmbeddingGenerator,
                 bm25_retriever: Optional[BM25Retriever] = None,
                 dense_retriever: Optional[DenseRetriever] = None):
        config.validate()
        self.config = config
        self.bm25_retriever = bm25_retriever or BM25Retriever(config.bm25_config)
        self.dense_retriever = dense_retriever or DenseRetriever(config.dense_config, embedding_generator)
        self.bm25_weight = config.bm25_weight
        self.dense_weight = config.dense_weight

    def save_index(self):
        self.bm25_retriever.save_index()
        self.dense_retriever.save_index()

    def load_index(self):
        self.bm25_retriever.load_index()
        self.dense_retriever.load_index()

    def build_from_texts(self, texts: Optional[List[str]] = None):
        if texts:
            self.bm25_retriever.build_from_texts(texts)
            self.dense_retriever.build_from_texts(texts)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """Return the ``top_k`` documents by weighted, normalised BM25 + dense score."""
        n = top_k * self.config.candidate_multiplier
        bm25 = _min_max(self.bm25_retriever.retrieve(query, n))
        dense = _min_max(self.dense_retriever.retrieve(query, n))
        combined = {
            text: self.bm25_weight * bm25.get(text, 0.0) + self.dense_weight * dense.get(text, 0.0)
            for text in {*bm25, *dense}
        }
        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [{'text': text, 'score': score} for text, score in ranked]
