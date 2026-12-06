from types import SimpleNamespace

from trustrag.modules.generator import build_llm
from trustrag.modules.generator.chat import Base, DeepSeekChat, OpenAIChat
from trustrag.config.settings import LLMSettings


class FakeCompletions:
    def __init__(self, content="answer", finish_reason="stop"):
        self.content, self.finish_reason, self.calls = content, finish_reason, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=self.finish_reason)],
                               usage=SimpleNamespace(total_tokens=42))


def fake_client(completions):
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def test_chat_does_not_mutate_history_and_returns_tokens():
    completions = FakeCompletions()
    llm = Base(model_name="m", client=fake_client(completions))
    history = [{"role": "user", "content": "hi"}]
    answer, tokens = llm.chat("sys", history, {"temperature": 0})
    assert (answer, tokens) == ("answer", 42)
    assert history == [{"role": "user", "content": "hi"}]
    sent = completions.calls[0]
    assert sent["messages"][0] == {"role": "system", "content": "sys"}
    assert sent["temperature"] == 0 and sent["model"] == "m"


def test_repeated_calls_do_not_stack_system_prompts():
    completions = FakeCompletions()
    llm = Base(model_name="m", client=fake_client(completions))
    history = [{"role": "system", "content": "old"}, {"role": "user", "content": "q"}]
    llm.chat("sys", history)
    roles = [m["role"] for m in completions.calls[0]["messages"]]
    assert roles == ["system", "user"]


def test_none_content_and_truncation():
    llm = Base(model_name="m", client=fake_client(FakeCompletions(content=None, finish_reason="length")))
    answer, _ = llm.chat(None, [{"role": "user", "content": "q"}])
    assert "截断" in answer or "continue" in answer


def test_openai_chat_has_no_hidden_third_party_default(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    assert OpenAIChat(key="k").base_url is None
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    assert OpenAIChat(key="k").base_url == "http://localhost:8000/v1"
    assert DeepSeekChat(key="k").base_url == "https://api.deepseek.com"


def test_build_llm_from_settings():
    llm = build_llm(LLMSettings(model="x", base_url="http://localhost:1/v1", api_key="k"))
    assert llm.model_name == "x" and llm.base_url == "http://localhost:1/v1"
