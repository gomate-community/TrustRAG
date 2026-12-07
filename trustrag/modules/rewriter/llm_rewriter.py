import re
from typing import List

from trustrag.modules.generator import ensure_llm
from trustrag.modules.rewriter.base import BaseRewriter

DEFAULT_SYSTEM_PROMPT = '''你是一名搜索优化专家，擅长改写用户查询，使其更适合搜索引擎处理。'''
DEFAULT_REWRITE_PROMPT = '''
请基于以下用户输入的问题，扩展出多个相关的搜索词组，确保：
1. 只扩展关键词，不改写为完整的问题句。
2. 生成 3-5 组相关的搜索关键词，覆盖不同的搜索角度。
3. 结合同义词、近义词、行业术语、相关概念，确保搜索范围更广。
4. 结果用中文分号（`;`）分隔，不包含多余的解释或符号。
5.关键词之间的词语可以用空格隔开，显示有层次感
**用户查询：**
"{query}"

**扩展后的关键词组：**
'''

_SEPARATORS = re.compile(r"[;；\n]+")


class LLMRewriter(BaseRewriter):
    """Expand a user query into several keyword groups with an LLM.

    Pass a ready chat client as ``llm`` to share it with the rest of the
    pipeline, or ``api_key`` / ``model_name`` / ``base_url`` to create one.
    """

    def __init__(self, api_key=None, model_name="", base_url=None, system_prompt=DEFAULT_SYSTEM_PROMPT,
                 rewrite_prompt=DEFAULT_REWRITE_PROMPT, llm=None, temperature: float = 0.1):
        self.chat = ensure_llm(llm, api_key=api_key, model_name=model_name, base_url=base_url)
        self.system_prompt = system_prompt
        self.rewrite_prompt = rewrite_prompt
        self.temperature = temperature

    def rewrite(self, query: str) -> str:
        """Return the raw model output (keyword groups separated by ``;``)."""
        history = [{"role": "user", "content": self.rewrite_prompt.format(query=query)}]
        response, _ = self.chat.chat(system=self.system_prompt, history=history,
                                     gen_conf={"temperature": self.temperature})
        return response

    def rewrite_queries(self, query: str) -> List[str]:
        """Return the keyword groups as a list (splits on ``;``, ``；`` and newlines)."""
        response = self.rewrite(query)
        if response.startswith("**ERROR**"):
            return []
        return [q.strip(" \t\"'`") for q in _SEPARATORS.split(response) if q.strip(" \t\"'`")]

    def rewrite_followup(self, query: str, history: list) -> str:
        """Resolve references using the supplied conversation window in one call."""
        instruction = (
            "根据最近的对话，将用户的最后一个问题补全为可独立检索的问题。"
            "保留用户使用的语言和明确提到的实体。若用户切换话题，仅保留与新话题相关的信息。"
            "只输出检索问题，不要回答。"
        )
        messages = history + [{"role": "user", "content": query}]
        response, _ = self.chat.chat(system=f"{self.system_prompt}\n{instruction}", history=messages,
                                     gen_conf={"temperature": self.temperature})
        response = response.strip()
        return "" if response.startswith("**ERROR**") else response


if __name__ == '__main__':
    # Uses OPENAI_API_KEY / OPENAI_BASE_URL from the environment.
    print(LLMRewriter(model_name="gpt-4o-mini").rewrite_queries("请总结伊朗总统罹难事件"))
