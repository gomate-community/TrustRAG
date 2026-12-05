from typing import Any, List, Optional, Union

from trustrag.modules.rewriter.hyde_rewriter import HydeRewriter
from trustrag.modules.rewriter.promptor import Promptor


class RewriterApp:
    """改写模块，用于理解和优化用户的原始问题。

    实现包括
    1. HyDE。用生成式大模型预回答，返回生成的假定答案。
    """

    rewriter_list = ['hyde']

    def __init__(self, component_name: str = 'hyde', generator: Optional[Any] = None,
                 retriever: Optional[Any] = None, task: str = "WEB_SEARCH", language: str = "zh"):
        """
        Args:
            generator: chat client; defaults to an ``OpenAIChat`` using
                ``OPENAI_API_KEY`` / ``OPENAI_BASE_URL``.
        """
        if component_name not in self.rewriter_list:
            raise ValueError(f"Unknown rewriter {component_name!r}; supported: {self.rewriter_list}")
        if generator is None:
            from trustrag.modules.generator.chat import OpenAIChat
            generator = OpenAIChat()
        self.rewriter = HydeRewriter(Promptor(task=task, language=language), generator, retriever)

    def run(self, query: Union[str, List[str]], temperature: Optional[float] = None):
        """Rewrite one query (returns a string) or a list of queries (returns a list)."""
        if query is None:
            raise ValueError('原始问题不能为空')
        if temperature is not None:
            self.rewriter.temperature = temperature
        if isinstance(query, str):
            return self.rewriter.rewrite(query)
        return [self.rewriter.rewrite(q) for q in query]
