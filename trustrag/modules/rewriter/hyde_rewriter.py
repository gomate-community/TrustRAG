#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HyDE: generate a hypothetical answer document and retrieve with it.

@reference: https://github.com/texttron/hyde/blob/main/src/hyde/generator.py
"""
import inspect
from typing import Any, Optional

from trustrag.modules.rewriter.base import BaseRewriter
from trustrag.modules.rewriter.promptor import Promptor


def _uses_chat_api(generator: Any) -> bool:
    """True for clients with ``chat(system, history, gen_conf)`` (generator.chat / TransformersChat)."""
    try:
        return "system" in inspect.signature(generator.chat).parameters
    except (TypeError, ValueError):
        return False


class HydeRewriter(BaseRewriter):
    """
    Args:
        promptor: builds the HyDE prompt for a query.
        generator: either a chat client (``chat(system, history, gen_conf)``) or a
            legacy local model (``chat(prompt, llm_only=True)``).
        retriever: optional; needed only for :meth:`retrieve`.
    """

    def __init__(self, promptor: Promptor, generator: Any, retriever: Optional[Any] = None,
                 temperature: float = 0.7):
        self.promptor = promptor
        self.generator = generator
        self.retriever = retriever
        self.temperature = temperature

    def prompt(self, query):
        return self.promptor.build_prompt(query)

    def rewrite(self, query):
        prompt = self.promptor.build_prompt(query)
        if _uses_chat_api(self.generator):
            hypothesis_document, _ = self.generator.chat(
                system=None, history=[{"role": "user", "content": prompt}],
                gen_conf={"temperature": self.temperature})
        else:
            hypothesis_document, _ = self.generator.chat(prompt, llm_only=True)
        return hypothesis_document

    def retrieve(self, query, top_k=5):
        if self.retriever is None:
            raise ValueError("HydeRewriter.retrieve needs a retriever")
        hypothesis_document = self.rewrite(query)
        hits = self.retriever.retrieve(hypothesis_document, top_k=top_k)
        return {'hypothesis_document': hypothesis_document, 'retrieve_result': hits}


if __name__ == '__main__':
    # Uses OPENAI_API_KEY / OPENAI_BASE_URL from the environment.
    from trustrag.modules.generator.chat import OpenAIChat

    rewriter = HydeRewriter(Promptor(task="WEB_SEARCH", language="zh"), OpenAIChat(model_name="gpt-4o-mini"))
    print(rewriter.rewrite("如何预防肺癌？"))
