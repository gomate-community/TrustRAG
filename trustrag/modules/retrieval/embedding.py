"""``create_embedding`` API used by the RAPTOR tree retriever.

These classes adapt the :class:`~trustrag.modules.vector.base.EmbeddingGenerator`
implementations so RAPTOR and the rest of TrustRAG share one embedding stack.
"""
from abc import ABC, abstractmethod
from typing import List, Optional

from trustrag.modules.vector.base import EmbeddingGenerator
from trustrag.modules.vector.embedding import (  # noqa: F401  (re-exported)
    EmbeddingFactory,
    OpenAIEmbedding,
    SentenceTransformerEmbedding,
)


class BaseEmbeddingModel(ABC):
    @abstractmethod
    def create_embedding(self, text: str) -> List[float]:
        ...


class GeneratorEmbeddingModel(BaseEmbeddingModel):
    """Wrap any :class:`EmbeddingGenerator`."""

    def __init__(self, generator: EmbeddingGenerator):
        self.generator = generator

    def create_embedding(self, text: str) -> List[float]:
        return [float(x) for x in self.generator.generate_embedding(text)]


class OpenAIEmbeddingModel(GeneratorEmbeddingModel):
    def __init__(self, model: str = "text-embedding-3-small", api_key: Optional[str] = None,
                 base_url: Optional[str] = None):
        super().__init__(OpenAIEmbedding(api_key=api_key, base_url=base_url, embedding_model_name=model))


class SBertEmbeddingModel(GeneratorEmbeddingModel):
    def __init__(self, model_name: str = "sentence-transformers/multi-qa-mpnet-base-cos-v1",
                 device: Optional[str] = None):
        super().__init__(SentenceTransformerEmbedding(model_name, device=device))


SBertEmbedding = SBertEmbeddingModel
