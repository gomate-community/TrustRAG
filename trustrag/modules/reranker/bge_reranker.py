#!/usr/bin/env python
# -*- coding:utf-8 _*-
"""Cross-encoder reranker (BGE reranker and other sequence-classification models)."""
import os
from typing import Any, Dict, List, Optional

from loguru import logger

from trustrag.modules.reranker.base import BaseReranker

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class BgeRerankerConfig:
    """
    Attributes:
        model_name_or_path: Hugging Face model id or local path.
        device: 'cuda' / 'mps' / 'cpu'; auto-detected when None.
        api_key / url: kept for configs that point at a remote rerank service.
        max_length: Max tokens per (query, document) pair.
        batch_size: Pairs scored per forward pass.
    """

    def __init__(self, model_name_or_path: str = 'BAAI/bge-reranker-large', api_key: Optional[str] = None,
                 url: Optional[str] = None, device: Optional[str] = None, batch_size: int = 32,
                 max_length: int = 512):
        for name, value in (("batch_size", batch_size), ("max_length", max_length)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.model_name_or_path = model_name_or_path
        self.device = device
        self.api_key = api_key
        self.url = url
        self.max_length = max_length
        self.batch_size = batch_size

    @classmethod
    def from_settings(cls, settings) -> "BgeRerankerConfig":
        return cls(model_name_or_path=settings.model, device=settings.device,
                   max_length=settings.max_length, batch_size=settings.batch_size)

    def log_config(self):
        return f"""
        BgeRerankerConfig:
            Model Name or Path: {self.model_name_or_path}
            Device: {self.device or 'auto'}
            Batch Size: {self.batch_size}
            Max Length: {self.max_length}
            URL: {self.url}
            API Key: {'*' * 8 if self.api_key else 'Not Set'}
        """


def _default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


class BgeReranker(BaseReranker):
    """Rerank documents by a cross-encoder relevance score."""

    def __init__(self, config: BgeRerankerConfig):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        super().__init__()
        self.config = config
        self.device = config.device or _default_device()
        try:
            device_type = torch.device(self.device).type
        except (RuntimeError, TypeError) as e:
            raise ValueError(f"Invalid device: {self.device}") from e
        self.rerank_tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path)
        model = AutoModelForSequenceClassification.from_pretrained(config.model_name_or_path)
        if device_type == "cuda":
            model = model.half()  # fp16 only pays off (and is only well supported) on GPU
        self.rerank_model = model.to(self.device).eval()
        logger.info(f"Loaded rerank model {config.model_name_or_path} on {self.device}")

    def score(self, query: str, documents: List[str]) -> List[float]:
        import torch

        scores: List[float] = []
        for i in range(0, len(documents), self.config.batch_size):
            pairs = [[query, d] for d in documents[i:i + self.config.batch_size]]
            with torch.inference_mode():
                inputs = self.rerank_tokenizer(pairs, padding=True, truncation=True, return_tensors='pt',
                                               max_length=self.config.max_length).to(self.device)
                logits = self.rerank_model(**inputs, return_dict=True).logits.view(-1).float().cpu().tolist()
            scores.extend(logits)
        if len(scores) != len(documents):
            raise RuntimeError(f"Reranker returned {len(scores)} scores for {len(documents)} documents")
        return scores

    def rerank(self, query: str, documents: List[str], k: Optional[int] = 5,
               is_sorted: bool = True) -> List[Dict[str, Any]]:
        """Return ``{"text", "score"}`` dicts.

        With ``is_sorted`` the results are best-first and cut to ``k``
        (``k=None`` keeps all); otherwise every document is scored in input order.
        """
        if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 1):
            raise ValueError("k must be a positive integer or None")
        if not documents:
            return []
        scored = list(zip(documents, self.score(query, documents)))
        if is_sorted:
            scored.sort(key=lambda x: x[1], reverse=True)
            if k is not None:
                scored = scored[:k]
        return [{'text': doc, 'score': float(score)} for doc, score in scored]
