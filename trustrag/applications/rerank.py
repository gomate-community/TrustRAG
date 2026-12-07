import os
from typing import Optional

from trustrag.modules.reranker.bge_reranker import BgeReranker, BgeRerankerConfig


class RerankerApp:
    """重排模块，评估文档的相关性并重新排序。把最有可能提供准确、相关回答的文档排在前面。

    实现包括
    1. bge-reranker-large。智源开源的Rerank模型。
    """

    reranker_list = ['bge_large']

    def __init__(self, component_name: str = 'bge_large', model_name_or_path: Optional[str] = None,
                 device: Optional[str] = None):
        """
        Args:
            model_name_or_path: local path or HF id; defaults to
                ``$TRUSTRAG_RERANKER_MODEL`` or ``BAAI/bge-reranker-large``.
        """
        if component_name not in self.reranker_list:
            raise ValueError(f"Unknown reranker {component_name!r}; supported: {self.reranker_list}")
        model = model_name_or_path or os.getenv("TRUSTRAG_RERANKER_MODEL") or "BAAI/bge-reranker-large"
        self.reranker = BgeReranker(BgeRerankerConfig(model_name_or_path=model, device=device))

    def run(self, query, contexts, k: Optional[int] = None):
        """Run the required reranker"""
        if query is None:
            raise ValueError('missing query')
        if contexts is None:
            raise ValueError('missing contexts')
        return self.reranker.rerank(query, contexts, k=k)
