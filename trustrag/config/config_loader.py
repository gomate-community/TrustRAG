#!/usr/bin/env python
# -*- coding:utf-8 _*-
"""Raw JSON config access, kept for backwards compatibility.

New code should use :func:`trustrag.config.load_settings`, which returns typed
settings and supports environment-variable overrides.
"""
import json
import os
from typing import Any, Dict, Mapping, Optional

from trustrag.config.settings import _interpolate


class ConfigLoader:
    """Load a JSON config file and look values up with dotted keys.

    String values may reference environment variables as ``${VAR}`` or
    ``${VAR:-default}``.

    Note: earlier versions were a process-wide singleton that silently ignored
    every ``config_path`` after the first one. Each instance now loads its own
    file.
    """

    def __init__(self, config_path: str, env: Optional[Mapping[str, str]] = None):
        self.config_path = config_path
        self._env = os.environ if env is None else env
        self._config: Dict[str, Any] = {}
        self.load_config()

    def load_config(self) -> None:
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"配置文件未找到：{self.config_path}") from None
        except json.JSONDecodeError as e:
            raise ValueError(f"配置文件格式错误：{self.config_path}: {e}") from None
        self._config = _interpolate(raw, self._env)

    def get_config(self, key: Optional[str] = None) -> Any:
        """Return the whole config, or the value at a dotted key such as ``models.llm.name``."""
        if key is None:
            return self._config
        value: Any = self._config
        for part in key.split("."):
            try:
                value = value[part]
            except (KeyError, TypeError):
                raise KeyError(f"配置项未找到：{key}") from None
        return value
