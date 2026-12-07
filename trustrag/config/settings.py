"""Typed, layered configuration for TrustRAG.

Values are resolved in this order (later wins):

1. Dataclass defaults defined below (no machine-specific paths, hosts or keys).
2. An optional JSON (or YAML, if PyYAML is installed) config file.
   String values may reference environment variables with ``${VAR}`` or
   ``${VAR:-default}``, so secrets never need to be written into the file.
3. Environment variables named ``TRUSTRAG_<SECTION>_<FIELD>``, for example
   ``TRUSTRAG_LLM_API_KEY`` or ``TRUSTRAG_PATHS_DOCS_DIR``.

As a convenience, ``OPENAI_API_KEY`` / ``OPENAI_BASE_URL`` are used when the LLM
has no key / base URL of its own, and the embedding service falls back to the
LLM credentials when both talk to the same OpenAI-compatible provider.

The legacy ``config_online.json`` layout (``services`` / ``models`` / ``paths``)
is still accepted and converted automatically.
"""
from __future__ import annotations

import copy
import json
import os
import re
import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

ENV_PREFIX = "TRUSTRAG_"
CONFIG_PATH_ENV = "TRUSTRAG_CONFIG"

_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


@dataclass
class LLMSettings:
    """Chat model used for answering, rewriting and judging."""

    # "openai" covers every OpenAI-compatible endpoint (OpenAI, DeepSeek, vLLM,
    # Xinference, Ollama, DashScope compatible mode, ...).
    # "transformers" loads a local Hugging Face chat model from ``model``.
    backend: str = "openai"
    model: str = "gpt-4o-mini"
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    temperature: float = 0.3
    max_tokens: Optional[int] = None
    timeout: float = 120.0
    max_retries: int = 2
    device: Optional[str] = None
    # Shown in the UI model selector when several profiles are configured.
    label: Optional[str] = None


@dataclass
class EmbeddingSettings:
    """Embedding model used to build and query the vector index."""

    # openai | sentence_transformer | huggingface | flag_model | custom_server | zhipu | dashscope
    backend: str = "openai"
    model: str = "text-embedding-3-large"
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    # None = infer from the first batch of embeddings.
    dim: Optional[int] = None
    batch_size: int = 32
    device: Optional[str] = None
    normalize: bool = True


@dataclass
class RerankerSettings:
    enabled: bool = False
    backend: str = "bge"
    model: str = "BAAI/bge-reranker-large"
    device: Optional[str] = None
    max_length: int = 512
    batch_size: int = 32


@dataclass
class RetrievalSettings:
    top_k: int = 5
    chunk_size: int = 256


@dataclass
class PipelineSettings:
    """Which optional stages of the RAG pipeline are switched on."""

    use_rewriter: bool = True
    use_judger: bool = True
    use_citation: bool = True
    use_web_search: bool = False
    web_search_proxy: Optional[str] = None
    web_search_timeout: int = 20
    system_prompt: str = "你是一个可信可靠的问答助手。"
    rewrite_history_turns: int = 3

    def __post_init__(self):
        if type(self.rewrite_history_turns) is not int or self.rewrite_history_turns < 0:
            raise ValueError("pipeline.rewrite_history_turns must be a non-negative integer")


@dataclass
class PathSettings:
    docs_dir: str = "./data/docs"
    index_dir: str = "./data/index"
    # When set, citation modules dump their inputs here for debugging.
    debug_dir: Optional[str] = None


@dataclass
class AppSettings:
    """Settings for the Gradio demo application."""

    title: str = "TrustRAG Studio"
    host: str = "127.0.0.1"
    port: int = 7860
    # Creating a public gradio.live tunnel is opt-in.
    share: bool = False
    timezone: str = "Asia/Shanghai"
    queue_size: int = 4
    # Rebuild the index from ``paths.docs_dir`` at start-up even if one exists.
    rebuild_index_on_start: bool = False


SECTIONS = {
    "llm": LLMSettings,
    "embedding": EmbeddingSettings,
    "reranker": RerankerSettings,
    "retrieval": RetrievalSettings,
    "pipeline": PipelineSettings,
    "paths": PathSettings,
    "app": AppSettings,
}


@dataclass
class Settings:
    llm: LLMSettings = field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    reranker: RerankerSettings = field(default_factory=RerankerSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    pipeline: PipelineSettings = field(default_factory=PipelineSettings)
    paths: PathSettings = field(default_factory=PathSettings)
    app: AppSettings = field(default_factory=AppSettings)
    # Extra named chat models (e.g. for a model selector in the UI). Each entry
    # inherits any field it does not set from ``llm``.
    llm_profiles: Dict[str, LLMSettings] = field(default_factory=dict)

    # ------------------------------------------------------------------ helpers
    def to_dict(self, redact: bool = True) -> Dict[str, Any]:
        data = asdict(self)
        if redact:
            _redact(data)
        return data

    def llm_profile(self, name: Optional[str] = None) -> LLMSettings:
        """Return the named LLM profile, or the default ``llm`` section."""
        if not name or name == "default":
            return self.llm
        try:
            return self.llm_profiles[name]
        except KeyError:
            raise KeyError(
                f"Unknown LLM profile {name!r}; configured: {['default', *self.llm_profiles]}"
            ) from None


# ---------------------------------------------------------------------- loading
def load_settings(
        path: Optional[str | os.PathLike] = None,
        env: Optional[Mapping[str, str]] = None,
        overrides: Optional[Mapping[str, Any]] = None,
) -> Settings:
    """Build :class:`Settings` from defaults, a config file and the environment.

    Args:
        path: JSON/YAML config file. Defaults to ``$TRUSTRAG_CONFIG`` if set.
            A missing file is an error only when a path was given explicitly.
        env: Environment mapping (defaults to ``os.environ``); handy for tests.
        overrides: Nested dict applied last, e.g. ``{"llm": {"model": "x"}}``.
    """
    env = os.environ if env is None else env
    data: Dict[str, Any] = {}

    if path is None:
        path = env.get(CONFIG_PATH_ENV) or None
    if path is not None:
        data = _read_config_file(Path(path))
        if _is_legacy(data):
            data = _convert_legacy(data)
        data = _interpolate(data, env)

    _deep_update(data, _env_overrides(env))
    if overrides:
        _deep_update(data, copy.deepcopy(dict(overrides)))

    settings = settings_from_dict(data)
    _apply_fallbacks(settings, env)
    return settings


def settings_from_dict(data: Mapping[str, Any]) -> Settings:
    unknown = set(data) - set(SECTIONS) - {"llm_profiles"}
    if unknown:
        raise ValueError(f"Unknown config section(s): {sorted(unknown)}; expected {sorted(SECTIONS)}")
    kwargs: Dict[str, Any] = {}
    for name, cls in SECTIONS.items():
        kwargs[name] = _build(cls, data.get(name) or {}, name)
    settings = Settings(**kwargs)

    base_llm = asdict(settings.llm)
    for profile, values in (data.get("llm_profiles") or {}).items():
        values = dict(values or {})
        merged = {**base_llm, "label": None, **values}
        if values.get("base_url") not in (None, base_llm["base_url"]) and "api_key" not in values:
            merged["api_key"] = None  # never reuse the default key on another host
        settings.llm_profiles[profile] = _build(LLMSettings, merged, f"llm_profiles.{profile}")
    return settings


def _build(cls, values: Mapping[str, Any], where: str):
    if is_dataclass(values):
        return values
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"Unknown key(s) in [{where}]: {sorted(unknown)}; expected {sorted(known)}")
    hints = typing.get_type_hints(cls)
    coerced = {k: _coerce(v, hints[k], f"{where}.{k}") for k, v in values.items()}
    return cls(**coerced)


def _coerce(value: Any, hint: Any, where: str) -> Any:
    """Convert strings coming from env vars / interpolation to the field type."""
    args = typing.get_args(hint)
    optional = type(None) in args
    target = next((a for a in args if a is not type(None)), hint) if optional else hint

    if value is None or (optional and isinstance(value, str) and value.strip().lower() in ("", "none", "null")):
        return None
    if not isinstance(value, str) or target is str:
        return value
    try:
        if target is bool:
            lowered = value.strip().lower()
            if lowered in ("1", "true", "yes", "on"):
                return True
            if lowered in ("0", "false", "no", "off"):
                return False
            raise ValueError(value)
        if target is int:
            return int(value)
        if target is float:
            return float(value)
    except ValueError:
        raise ValueError(f"Invalid value for {where}: {value!r} (expected {target.__name__})") from None
    return value


def _read_config_file(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("Install PyYAML to read YAML config files: pip install pyyaml") from e
        return yaml.safe_load(text) or {}
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in config file {path}: {e}") from None


def _interpolate(value: Any, env: Mapping[str, str]) -> Any:
    if isinstance(value, dict):
        return {k: _interpolate(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v, env) for v in value]
    if isinstance(value, str):
        whole = _ENV_REF.fullmatch(value)
        if whole:
            # A value that is exactly "${VAR}" may resolve to None when unset.
            name, default = whole.groups()
            return env.get(name, default)
        return _ENV_REF.sub(lambda m: env.get(m.group(1), m.group(2) or ""), value)
    return value


def _env_overrides(env: Mapping[str, str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in env.items():
        if not key.startswith(ENV_PREFIX) or key == CONFIG_PATH_ENV:
            continue
        rest = key[len(ENV_PREFIX):].lower()
        section, _, name = rest.partition("_")
        cls = SECTIONS.get(section)
        if cls is None or name not in {f.name for f in fields(cls)}:
            continue
        out.setdefault(section, {})[name] = value
    return out


def _apply_fallbacks(settings: Settings, env: Mapping[str, str]) -> None:
    """Fill in missing credentials without ever sending a key to a different endpoint.

    ``OPENAI_API_KEY`` is only used for the endpoint it belongs to (no base URL,
    or ``OPENAI_BASE_URL``); a profile on another host must bring its own key.
    """
    env_url = env.get("OPENAI_BASE_URL") or None
    env_key = env.get("OPENAI_API_KEY") or None

    def fill(obj, donor_url: Optional[str], donor_key: Optional[str]) -> None:
        if obj.base_url is None:
            obj.base_url = donor_url
        if obj.api_key is None and obj.base_url == donor_url:
            obj.api_key = donor_key

    llm = settings.llm
    if llm.backend == "openai":
        fill(llm, env_url, env_key)
    for profile in settings.llm_profiles.values():
        if profile.backend == "openai":
            fill(profile, llm.base_url, llm.api_key)
            fill(profile, env_url, env_key)
    emb = settings.embedding
    if emb.backend == "openai":
        if llm.backend == "openai":
            fill(emb, llm.base_url, llm.api_key)
        fill(emb, env_url, env_key)


def _deep_update(base: Dict[str, Any], new: Mapping[str, Any]) -> Dict[str, Any]:
    for k, v in new.items():
        if isinstance(v, Mapping) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


_SECRET_KEYS = ("api_key", "token", "password", "secret")


def _redact(data: Any) -> None:
    if isinstance(data, dict):
        for k, v in data.items():
            if any(s in k.lower() for s in _SECRET_KEYS) and v:
                data[k] = "***"
            else:
                _redact(v)


# ------------------------------------------------------------- legacy format
def _is_legacy(data: Mapping[str, Any]) -> bool:
    return "services" in data or "models" in data


def _convert_legacy(data: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert the old ``services`` / ``models`` / ``paths`` JSON layout."""
    services = data.get("services", {}) or {}
    models = data.get("models", {}) or {}
    paths = data.get("paths", {}) or {}

    def endpoint(model: Mapping[str, Any]) -> Dict[str, Any]:
        svc = services.get(model.get("service"), {}) or {}
        return {"base_url": svc.get("base_url"), "api_key": svc.get("api_key")}

    def is_local(model: Mapping[str, Any]) -> bool:
        return bool(model.get("path")) or not endpoint(model)["base_url"]

    out: Dict[str, Any] = {"paths": {}}
    llm = models.get("llm")
    if llm:
        if is_local(llm):
            out["llm"] = {"backend": "transformers", "model": llm.get("path") or llm.get("name")}
        else:
            out["llm"] = {"backend": "openai", "model": llm.get("name"), **endpoint(llm)}

    emb = models.get("embedding")
    if emb:
        if is_local(emb):
            out["embedding"] = {"backend": "sentence_transformer", "model": emb.get("path") or emb.get("name")}
        else:
            out["embedding"] = {"backend": "openai", "model": emb.get("name"), **endpoint(emb)}

    rr = models.get("reranker")
    if rr and is_local(rr):
        out["reranker"] = {"enabled": True, "backend": "bge", "model": rr.get("path") or rr.get("name")}

    profiles = {}
    for key, model in models.items():
        if key in ("llm", "embedding", "reranker") or not isinstance(model, dict) or is_local(model):
            continue
        profiles[key] = {"backend": "openai", "model": model.get("name"), "label": model.get("name"), **endpoint(model)}
    if profiles:
        out["llm_profiles"] = profiles

    if paths.get("docs"):
        out["paths"]["docs_dir"] = paths["docs"]
    if paths.get("index"):
        out["paths"]["index_dir"] = paths["index"]
    return out
