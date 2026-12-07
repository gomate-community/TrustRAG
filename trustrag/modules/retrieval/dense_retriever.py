#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dense (embedding) retriever backed by a FAISS inner-product index.

The on-disk format is unchanged from earlier releases: ``faiss.index`` plus
``document.vecstore.npz`` (documents and embeddings) inside ``index_path``.
"""
import gc
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import numpy as np
from loguru import logger
from tqdm import tqdm

from trustrag.modules.retrieval.base import BaseConfig, BaseRetriever
from trustrag.modules.vector.base import EmbeddingGenerator

# faiss and torch can both ship an OpenMP runtime; without this the process
# aborts on macOS when both are loaded. Respect an explicit user setting.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import faiss  # noqa: E402

INDEX_FILE = "faiss.index"
STORE_FILE = "document.vecstore.npz"


@dataclass
class DenseRetrieverConfig(BaseConfig):
    """Configuration for :class:`DenseRetriever`.

    ``dim`` may be left as ``None``: it is then taken from the first batch of
    embeddings. ``api_key`` / ``base_url`` / ``embedding_model_name`` /
    ``model_name_or_path`` are not used by the retriever itself; they are kept
    so older code that stored embedding settings here keeps working.
    """
    model_name_or_path: str = "."
    dim: Optional[int] = None
    index_path: Optional[str] = None
    batch_size: int = 32
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    embedding_model_name: Optional[str] = None
    normalize: bool = True

    def validate(self):
        if not isinstance(self.model_name_or_path, str):
            raise ValueError("Model name must be a string.")
        if self.dim is not None and (not isinstance(self.dim, int) or self.dim <= 0):
            raise ValueError("Dimension must be a positive integer or None.")
        if self.index_path is not None and not isinstance(self.index_path, str):
            raise ValueError("Index directory path must be a string.")
        if not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")


class DenseRetriever(BaseRetriever):
    """Dense retriever for document search with any :class:`EmbeddingGenerator`."""

    def __init__(self, config: DenseRetrieverConfig, embedding_generator: EmbeddingGenerator):
        self.config = config
        self.config.validate()
        self.embedding_generator = embedding_generator
        self.index: Optional[faiss.Index] = faiss.IndexFlatIP(config.dim) if config.dim else None
        self.documents: List[str] = []
        self.embeddings: List[np.ndarray] = []

    # ----------------------------------------------------------------- state
    @property
    def num_documents(self) -> int:
        return len(self.documents)

    def __len__(self) -> int:
        return self.num_documents

    def reset(self) -> None:
        """Drop all indexed documents."""
        self.index = faiss.IndexFlatIP(self.config.dim) if self.config.dim else None
        self.documents = []
        self.embeddings = []

    def _prepare(self, vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype="float32")
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if self.config.normalize:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1, norms)
        return np.ascontiguousarray(vectors)

    def _ensure_index(self, dim: int) -> None:
        if self.index is None:
            self.config.dim = dim
            self.index = faiss.IndexFlatIP(dim)
        elif self.index.d != dim:
            raise ValueError(
                f"Embedding dimension {dim} does not match the index dimension {self.index.d}. "
                f"Check embedding.dim / DenseRetrieverConfig.dim or rebuild the index.")

    # ------------------------------------------------------------ persistence
    def load_index(self, index_path: Optional[str] = None) -> "DenseRetriever":
        """Load the FAISS index and documents from ``index_path``."""
        index_path = index_path or self.config.index_path
        if not index_path:
            raise ValueError("No index_path given")
        try:
            data = np.load(os.path.join(index_path, STORE_FILE), allow_pickle=True)
            self.documents = data['documents'].tolist()
            self.embeddings = list(data['embeddings'])
            self.index = faiss.read_index(os.path.join(index_path, INDEX_FILE))
            del data
            gc.collect()
        except Exception as e:
            raise RuntimeError(f"Failed to load index from {index_path}: {e}") from e
        if self.config.dim and self.index.d != self.config.dim:
            logger.warning(f"Loaded index has dim {self.index.d}, config says {self.config.dim}; using the index.")
        self.config.dim = self.index.d
        logger.info(f"Loaded {self.num_documents} documents from {index_path}")
        return self

    @staticmethod
    def index_exists(index_path: Optional[str]) -> bool:
        return bool(index_path) and os.path.isfile(os.path.join(index_path, INDEX_FILE)) \
            and os.path.isfile(os.path.join(index_path, STORE_FILE))

    def save_index(self, index_path: Optional[str] = None) -> None:
        """Save the FAISS index and documents to ``index_path``."""
        if self.index is None or not self.documents:
            raise ValueError("No index data to save")
        index_path = index_path or self.config.index_path
        if not index_path:
            raise ValueError("No index_path given")
        try:
            os.makedirs(index_path, exist_ok=True)
            np.savez(
                os.path.join(index_path, STORE_FILE),
                embeddings=np.asarray(self.embeddings, dtype="float32"),
                documents=np.asarray(self.documents, dtype=object),
            )
            faiss.write_index(self.index, os.path.join(index_path, INDEX_FILE))
        except Exception as e:
            raise RuntimeError(f"Failed to save index to {index_path}: {e}") from e
        logger.info(f"Saved {self.num_documents} documents to {index_path}")

    # --------------------------------------------------------------- indexing
    def add_texts(self, texts: List[str]) -> None:
        texts = [text if text else "Empty document" for text in texts]
        if not texts:
            return
        embeddings = self._prepare(self.embedding_generator.generate_embeddings(texts))
        if embeddings.shape[0] != len(texts):
            raise ValueError(f"Embedding generator returned {embeddings.shape[0]} vectors for {len(texts)} texts")
        self._ensure_index(embeddings.shape[1])
        self.index.add(embeddings)
        self.documents.extend(texts)
        self.embeddings.extend(embeddings)

    def add_text(self, text: str) -> None:
        self.add_texts([text])

    def build_from_texts(self, corpus: List[str]) -> None:
        """Index ``corpus`` in batches of ``config.batch_size`` (appends to the index)."""
        if not corpus:
            return
        for i in tqdm(range(0, len(corpus), self.config.batch_size), desc="Building index"):
            self.add_texts(corpus[i:i + self.config.batch_size])

    # -------------------------------------------------------------- retrieval
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Union[str, float]]]:
        """Return up to ``top_k`` ``{"text", "score"}`` dicts, best first."""
        if self.index is None or self.index.ntotal == 0 or top_k <= 0:
            return []
        query_embedding = self._prepare(self.embedding_generator.generate_embedding(query))
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_embedding, k)
        return [
            {'text': self.documents[idx], 'score': float(score)}
            for idx, score in zip(indices[0], scores[0])
            if idx >= 0
        ]
