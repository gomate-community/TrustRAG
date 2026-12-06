import json

import pytest

from trustrag.config import ConfigLoader, load_settings
from trustrag.config.settings import settings_from_dict


def test_defaults_have_no_machine_specific_values(no_trustrag_env):
    s = load_settings(env={})
    assert s.llm.backend == "openai"
    assert s.llm.base_url is None and s.llm.api_key is None
    assert s.paths.docs_dir == "./data/docs"
    assert s.app.host == "127.0.0.1" and s.app.share is False


def test_file_then_env_precedence(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"llm": {"model": "file-model", "temperature": 0.1},
                               "retrieval": {"top_k": 3}}))
    env = {"TRUSTRAG_LLM_MODEL": "env-model", "TRUSTRAG_RETRIEVAL_TOP_K": "7",
           "TRUSTRAG_APP_SHARE": "true", "TRUSTRAG_RERANKER_ENABLED": "0", "TRUSTRAG_UNKNOWN_X": "ignored"}
    s = load_settings(cfg, env=env)
    assert s.llm.model == "env-model"
    assert s.llm.temperature == 0.1
    assert s.retrieval.top_k == 7
    assert s.app.share is True
    assert s.reranker.enabled is False


def test_config_path_from_env(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"paths": {"docs_dir": "/docs"}}))
    assert load_settings(env={"TRUSTRAG_CONFIG": str(cfg)}).paths.docs_dir == "/docs"


def test_env_interpolation_keeps_secrets_out_of_files(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"llm": {"api_key": "${MY_KEY}", "base_url": "${MY_URL:-http://localhost:8000/v1}"}}))
    s = load_settings(cfg, env={"MY_KEY": "secret"})
    assert s.llm.api_key == "secret"
    assert s.llm.base_url == "http://localhost:8000/v1"
    # An unset ${VAR} becomes None instead of the literal string.
    assert load_settings(cfg, env={}).llm.api_key is None


def test_openai_env_fallbacks_and_shared_embedding_credentials():
    s = load_settings(env={"OPENAI_API_KEY": "k", "OPENAI_BASE_URL": "http://proxy/v1"})
    assert (s.llm.api_key, s.llm.base_url) == ("k", "http://proxy/v1")
    assert (s.embedding.api_key, s.embedding.base_url) == ("k", "http://proxy/v1")


def test_default_key_is_never_sent_to_another_host():
    s = settings_from_dict({
        "llm": {"api_key": "main-key", "base_url": "https://api.openai.com/v1"},
        "llm_profiles": {"other": {"base_url": "https://api.other.example/v1", "model": "m"},
                         "same": {"model": "m2"}},
    })
    assert s.llm_profiles["other"].api_key is None
    assert s.llm_profiles["same"].api_key == "main-key"

    s = load_settings(env={"OPENAI_API_KEY": "openai-key"},
                      overrides={"llm": {"base_url": "https://third-party.example/v1"}})
    assert s.llm.api_key is None


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="Unknown key"):
        settings_from_dict({"llm": {"modle": "typo"}})
    with pytest.raises(ValueError, match="Unknown config section"):
        settings_from_dict({"lmm": {}})
    with pytest.raises(ValueError, match="Invalid value"):
        load_settings(env={"TRUSTRAG_RETRIEVAL_TOP_K": "many"})


def test_legacy_config_format_is_converted(tmp_path):
    legacy = {
        "services": {"dmx": {"base_url": "https://api.example/v1", "api_key": "${DMX_KEY}"},
                     "sf": {"base_url": "https://sf.example/v1", "api_key": "sf-key"}},
        "models": {"llm": {"name": "gpt-x", "service": "dmx"},
                   "deepseek_r1": {"name": "deepseek-r1", "service": "sf"},
                   "embedding": {"name": "emb-x", "service": "dmx"}},
        "paths": {"docs": "./docs", "index": "./idx"},
    }
    cfg = tmp_path / "legacy.json"
    cfg.write_text(json.dumps(legacy))
    s = load_settings(cfg, env={"DMX_KEY": "dmx"})
    assert (s.llm.model, s.llm.base_url, s.llm.api_key) == ("gpt-x", "https://api.example/v1", "dmx")
    assert s.embedding.model == "emb-x"
    assert s.llm_profiles["deepseek_r1"].base_url == "https://sf.example/v1"
    assert (s.paths.docs_dir, s.paths.index_dir) == ("./docs", "./idx")


def test_shipped_configs_load():
    for name in ("online", "local", "paper"):
        s = load_settings(f"configs/{name}.json", env={})
        assert s.paths.docs_dir


def test_to_dict_redacts_secrets():
    s = settings_from_dict({"llm": {"api_key": "secret"}})
    assert s.to_dict()["llm"]["api_key"] == "***"


def test_config_loader_is_not_a_singleton(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"x": {"y": 1}}))
    b.write_text(json.dumps({"x": {"y": 2}}))
    assert ConfigLoader(str(a)).get_config("x.y") == 1
    assert ConfigLoader(str(b)).get_config("x.y") == 2
    with pytest.raises(KeyError):
        ConfigLoader(str(a)).get_config("x.z")
