import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from trustrag.modules.generator import build_llm
from trustrag.modules.generator.chat import AIAPINetworkChat, AtlasCloudChat, Base, DeepSeekChat, OpenAIChat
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


def test_atlas_cloud_chat_defaults_and_overrides(monkeypatch):
    monkeypatch.setenv("ATLASCLOUD_API_KEY", "atlas-key")
    chat = AtlasCloudChat()
    assert chat.base_url == "https://api.atlascloud.ai/v1"
    assert chat.model_name == "openai/gpt-4.1-mini"
    assert chat.client.api_key == "atlas-key"
    custom = AtlasCloudChat(key="k", model_name="qwen/qwen3.5-flash", base_url="https://example.com/v1")
    assert (custom.base_url, custom.model_name) == ("https://example.com/v1", "qwen/qwen3.5-flash")


def test_aiapi_network_chat_defaults_and_overrides(monkeypatch):
    monkeypatch.setenv("AIAPI_NETWORK_API_KEY", "aiapi-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://other.example/v1")
    chat = AIAPINetworkChat()
    assert chat.base_url == "https://api.aiapi.network/v1"
    assert chat.model_name == "deepseek-v4.1-flash"
    assert chat.client.api_key == "aiapi-key"
    custom = AIAPINetworkChat("k", "gpt-6.1-terra", "https://example.com/v1")
    assert (custom.base_url, custom.model_name) == ("https://example.com/v1", "gpt-6.1-terra")


def test_aiapi_network_chat_never_falls_back_to_the_openai_key(monkeypatch):
    monkeypatch.delenv("AIAPI_NETWORK_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    with pytest.raises(ValueError, match="AIAPI_NETWORK_API_KEY"):
        AIAPINetworkChat()
    with pytest.raises(ValueError, match="AIAPI_NETWORK_API_KEY"):
        AIAPINetworkChat.from_settings(LLMSettings(model="deepseek-v4.1-flash"))


def test_aiapi_network_chat_sends_no_openai_account_headers(monkeypatch):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
            body = json.dumps({
                "id": "1", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("AIAPI_NETWORK_API_KEY", "aiapi-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer other-key\nX-Other-Service: secret")
    for name in ("OPENAI_ORG_ID", "OPENAI_ORGANIZATION", "OPENAI_PROJECT_ID"):
        monkeypatch.setenv(name, "openai-account")

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        chat = AIAPINetworkChat(base_url=f"http://127.0.0.1:{server.server_port}/v1")
        assert chat.chat("sys", [{"role": "user", "content": "q"}]) == ("hi", 2)
    finally:
        server.shutdown()
        server.server_close()
    [(path, headers)] = seen
    assert path == "/v1/chat/completions"
    assert headers["authorization"] == "Bearer aiapi-key"
    assert "x-other-service" not in headers
    assert not [name for name in headers if name.startswith("openai-")]
