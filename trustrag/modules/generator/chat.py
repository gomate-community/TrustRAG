#!/usr/bin/env python
# -*- coding:utf-8 _*-
"""
OpenAI-compatible chat clients.

Every class here shares one interface::

    answer, total_tokens = llm.chat(system, history, gen_conf)
    for piece in llm.chat_streamly(system, history, gen_conf): ...

``history`` is a list of ``{"role": ..., "content": ...}`` messages and is never
modified. Credentials default to ``OPENAI_API_KEY`` / ``OPENAI_BASE_URL``.
"""
import os
from typing import Dict, Iterator, List, Optional, Tuple

import openai
from loguru import logger
from openai import OpenAI

TRUNCATED_EN = "...\nFor the content length reason, it stopped, continue?"
TRUNCATED_ZH = "······\n由于长度的原因，回答被截断了，要继续吗？"


def is_english(texts) -> bool:
    try:
        from langdetect import detect
        return detect(str(texts[0])) == "en"
    except Exception:
        return False


def _truncation_notice(text: str) -> str:
    return TRUNCATED_EN if is_english([text]) else TRUNCATED_ZH


class Base:
    """Chat client for any OpenAI-compatible endpoint."""

    default_model: str = "gpt-4o-mini"
    default_base_url: Optional[str] = None
    api_key_env: Optional[str] = None

    def __init__(
            self,
            key: Optional[str] = None,
            model_name: Optional[str] = None,
            base_url: Optional[str] = None,
            timeout: float = 120.0,
            max_retries: int = 2,
            client: Optional[OpenAI] = None,
    ):
        self.model_name = model_name or self.default_model
        self.base_url = base_url or self.default_base_url or os.getenv("OPENAI_BASE_URL") or None
        api_key = key or (os.getenv(self.api_key_env) if self.api_key_env else None) or os.getenv("OPENAI_API_KEY")
        # The OpenAI SDK refuses to start without a key; local servers (vLLM,
        # Xinference, Ollama) accept any placeholder.
        self.client = client or OpenAI(
            api_key=api_key or "EMPTY",
            base_url=self.base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    @classmethod
    def from_settings(cls, settings) -> "Base":
        """Build a client from :class:`trustrag.config.LLMSettings`."""
        return cls(
            key=settings.api_key,
            model_name=settings.model,
            base_url=settings.base_url,
            timeout=settings.timeout,
            max_retries=settings.max_retries,
        )

    @staticmethod
    def _messages(system: Optional[str], history: List[Dict[str, str]]) -> List[Dict[str, str]]:
        messages = [m for m in history if m.get("role") != "system"] if system else list(history)
        return ([{"role": "system", "content": system}] if system else []) + messages

    def chat(self, system: Optional[str], history: List[Dict[str, str]],
             gen_conf: Optional[dict] = None) -> Tuple[str, int]:
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=self._messages(system, history),
                **(gen_conf or {}),
            )
        except openai.APIError as e:
            logger.error(f"LLM request to {self.model_name} failed: {e}")
            return "**ERROR**: " + str(e), 0
        choice = response.choices[0]
        ans = (choice.message.content or "").strip()
        if choice.finish_reason == "length":
            ans += _truncation_notice(ans)
        tokens = response.usage.total_tokens if getattr(response, "usage", None) else 0
        return ans, tokens

    def chat_streamly(self, system: Optional[str], history: List[Dict[str, str]],
                      gen_conf: Optional[dict] = None) -> Iterator:
        """Yield answer pieces as they arrive, then the number of chunks received.

        The trailing integer is kept for backwards compatibility; skip it with
        ``isinstance(piece, str)``.
        """
        chunks = 0
        last = ""
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=self._messages(system, history),
                stream=True,
                **(gen_conf or {}),
            )
            for resp in response:
                if not resp.choices:
                    continue
                delta = resp.choices[0].delta.content
                if delta:
                    chunks += 1
                    last = delta
                    yield delta
                if resp.choices[0].finish_reason == "length":
                    yield _truncation_notice(last)
        except openai.APIError as e:
            yield "\n**ERROR**: " + str(e)
        yield chunks


class OpenAIChat(Base):
    """OpenAI or any OpenAI-compatible endpoint (set ``base_url``)."""

    default_model = "gpt-4o"


class AtlasCloudChat(Base):
    """Atlas Cloud's OpenAI-compatible endpoint: https://www.atlascloud.ai/"""

    default_model = "openai/gpt-4.1-mini"
    default_base_url = "https://api.atlascloud.ai/v1"
    api_key_env = "ATLASCLOUD_API_KEY"


class AIAPINetworkChat(Base):
    """AI API (aiapi.network), an OpenAI-compatible endpoint: https://aiapi.network/"""

    default_model = "deepseek-v4.1-flash"
    default_base_url = "https://api.aiapi.network/v1"
    api_key_env = "AIAPI_NETWORK_API_KEY"

    def __init__(self, key: Optional[str] = None, *args, client: Optional[OpenAI] = None, **kwargs):
        key = key or os.getenv(self.api_key_env)
        # Base would fall back to OPENAI_API_KEY, which belongs to another service.
        if not key and client is None:
            raise ValueError(f"Set {self.api_key_env} or pass key")
        super().__init__(key, *args, client=client, **kwargs)
        if client is None:
            # The SDK fills these from OPENAI_CUSTOM_HEADERS, OPENAI_ORG_ID and
            # OPENAI_PROJECT_ID. They are meant for OpenAI only.
            self.client._custom_headers = {}
            self.client.organization = None
            self.client.project = None


class DeepSeekChat(Base):
    """https://platform.deepseek.com/usage"""

    default_model = "deepseek-chat"
    default_base_url = "https://api.deepseek.com"
    api_key_env = "DEEPSEEK_API_KEY"


class GPT_4o_up(Base):
    default_model = "gpt-4o"
    default_base_url = "https://api.openai-up.com/v1"


class GPT4_DMXAPI(Base):
    default_model = "gpt-4o-all"
    default_base_url = "https://www.dmxapi.com/v1"


class GptTurbo(Base):
    default_model = "gpt-3.5-turbo"
    default_base_url = "https://api.openai.com/v1"


class MoonshotChat(Base):
    default_model = "moonshot-v1-8k"
    default_base_url = "https://api.moonshot.cn/v1"
    api_key_env = "MOONSHOT_API_KEY"


class XinferenceChat(Base):
    """Xinference serves an OpenAI-compatible API; the key is usually unused."""

    default_model = ""


class ZhipuChat(Base):
    """https://www.bigmodel.cn/"""

    default_model = "glm-4"
    default_base_url = "https://open.bigmodel.cn/api/paas/v4/"
    api_key_env = "ZHIPUAI_API_KEY"


class DashScopeChat(Base):
    """https://dashscope.aliyun.com/"""

    default_model = "qwen-plus"
    default_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key_env = "DASHSCOPE_API_KEY"


class VolcengineChat(Base):
    """https://console.volcengine.com/ark/region:ark+cn-beijing/endpoint"""

    default_model = "deepseek-r1-250120"
    default_base_url = "https://ark.cn-beijing.volces.com/api/v3"
    api_key_env = "ARK_API_KEY"


class HunYuanChat(Base):
    default_model = "hunyuan-t1-20250321"
    default_base_url = "https://www.dmxapi.cn/v1"


if __name__ == "__main__":
    # Example: OPENAI_API_KEY=... OPENAI_BASE_URL=... python -m trustrag.modules.generator.chat
    chat = OpenAIChat(model_name=os.getenv("TRUSTRAG_LLM_MODEL", "gpt-4o-mini"))
    answer, total_tokens = chat.chat(
        system="You are a helpful assistant.",
        history=[{"role": "user", "content": "你是谁？"}],
    )
    print(answer)
    print(f"Total tokens used: {total_tokens}")
