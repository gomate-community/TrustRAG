import re
from typing import List, Optional

from trustrag.modules.generator import ensure_llm
from trustrag.modules.judger.base import BaseJudger

DEFAULT_SYSTEM_PROMPT = '''你是一名智能评估助手，专门判断检索到的文档是否能够有效回答用户的问题。'''
DEFAULT_JUDGE_PROMPT = '''
请基于以下用户的搜索问题和检索到的文档，判断该文档是否能够有效回答用户的问题。

**判断标准：**
1. 如果文档中包含直接或间接回答用户问题的内容，返回 `1`。
2. 如果文档内容与用户问题无关，或无法提供有效答案，返回 `0`。
3. 仅返回 `0` 或 `1`，不包含其他解释或信息。

**用户搜索问题：**
"{query}"

**检索到的文档内容：**
"{document}"

**判断结果：**
'''
# Backwards-compatible alias (the prompt used to be misnamed).
DEFAULT_REWRITE_PROMPT = DEFAULT_JUDGE_PROMPT

_LABEL = re.compile(r"(?<!\d)([01])(?!\d)")


def parse_label(response: str, default: int = 0) -> int:
    """Extract a 0/1 label from replies like ``1``, ``"1"``, ``1。`` or ``判断结果：1``."""
    if not response or response.startswith("**ERROR**"):
        return default
    # Reasoning models may think out loud first; only look at the final answer.
    tail = response.rsplit("</think>", 1)[-1]
    matches = _LABEL.findall(tail)
    return int(matches[-1]) if matches else default


class LLMJudger(BaseJudger):
    """Label each retrieved document 1 (useful) or 0 (not useful) for the query."""

    def __init__(self, api_key=None, base_url=None, model_name=None, system_prompt=DEFAULT_SYSTEM_PROMPT,
                 rewrite_prompt=DEFAULT_JUDGE_PROMPT, llm=None, temperature: float = 0.1,
                 max_document_chars: Optional[int] = 4000):
        self.chat = ensure_llm(llm, api_key=api_key, model_name=model_name, base_url=base_url)
        self.system_prompt = system_prompt
        self.judge_prompt = rewrite_prompt
        self.temperature = temperature
        self.max_document_chars = max_document_chars

    def judge(self, query: str, documents: List[str]) -> List[int]:
        results = []
        for document in documents:
            if self.max_document_chars:
                document = document[:self.max_document_chars]
            history = [{"role": "user", "content": self.judge_prompt.format(query=query, document=document)}]
            response, _ = self.chat.chat(system=self.system_prompt, history=history,
                                         gen_conf={"temperature": self.temperature})
            results.append(parse_label(response))
        return results


if __name__ == '__main__':
    # Uses OPENAI_API_KEY / OPENAI_BASE_URL from the environment.
    judger = LLMJudger(model_name="gpt-4o-mini")
    print(judger.judge(query="请总结伊朗总统罹难事件", documents=["这个是一个无效信息"]))
