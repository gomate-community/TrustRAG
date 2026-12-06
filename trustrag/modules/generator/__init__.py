"""Chat model clients.

Use :func:`build_llm` to construct one from :class:`trustrag.config.LLMSettings`.
"""
from typing import Any, Optional


def build_llm(settings) -> Any:
    """Build a chat client exposing ``chat(system, history, gen_conf) -> (answer, tokens)``.

    ``settings.backend`` is ``"openai"`` (any OpenAI-compatible endpoint) or
    ``"transformers"`` (local Hugging Face model at ``settings.model``).
    """
    backend = (settings.backend or "openai").lower()
    if backend in ("openai", "openai_compatible", "vllm", "xinference", "ollama"):
        from trustrag.modules.generator.chat import OpenAIChat
        return OpenAIChat.from_settings(settings)
    if backend in ("transformers", "huggingface", "local"):
        from trustrag.modules.generator.llm import TransformersChat
        return TransformersChat.from_settings(settings)
    raise ValueError(f"Unknown LLM backend {settings.backend!r}; use 'openai' or 'transformers'")


def ensure_llm(llm: Optional[Any] = None, api_key: Optional[str] = None,
               model_name: Optional[str] = None, base_url: Optional[str] = None) -> Any:
    """Return ``llm`` if given, else an :class:`OpenAIChat` built from the credentials."""
    if llm is not None:
        return llm
    from trustrag.modules.generator.chat import OpenAIChat
    return OpenAIChat(key=api_key, model_name=model_name or None, base_url=base_url)


__all__ = ["build_llm", "ensure_llm"]
