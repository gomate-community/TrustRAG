from trustrag.modules.generator import ensure_llm


class Decontextualizer:
    """Rewrite text so it no longer relies on pronouns / references to earlier context."""

    def __init__(self, api_key=None, base_url=None, model_name=None,
                 system_prompt="你是一名智能文本处理助手，专门用于去除文本中的指代。",
                 rewrite_prompt="请去除以下文本中的所有指代，并返回修改后的完整文本：\n\"{text}\"",
                 llm=None, temperature: float = 0.7, max_tokens: int = 500):
        """
        :param llm: ready chat client; otherwise one is built from api_key / base_url / model_name
        :param system_prompt: 系统提示，定义任务背景
        :param rewrite_prompt: 重写提示模板，需包含 ``{text}``
        """
        self.chat = ensure_llm(llm, api_key=api_key, model_name=model_name, base_url=base_url)
        self.system_prompt = system_prompt
        self.rewrite_prompt = rewrite_prompt
        self.gen_conf = {"temperature": temperature, "max_tokens": max_tokens}

    def decontextualize(self, text: str) -> str:
        history = [{"role": "user", "content": self.rewrite_prompt.format(text=text)}]
        response, _ = self.chat.chat(system=self.system_prompt, history=history, gen_conf=self.gen_conf)
        return response.strip()


if __name__ == '__main__':
    # Uses OPENAI_API_KEY / OPENAI_BASE_URL from the environment.
    decontextualizer = Decontextualizer(model_name="gpt-4o-mini")
    print(decontextualizer.decontextualize(
        "伊朗总统莱希在坠机事故中罹难。事故发生后，哈梅内伊表示希望莱希平安回家。然而，最终确认莱希不幸遇难。"))
