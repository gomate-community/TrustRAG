"""Optional debug dumps for the citation modules.

Nothing is written unless a directory is given explicitly or through
``TRUSTRAG_PATHS_DEBUG_DIR``.
"""
import json
import os
from typing import Any, Optional

from loguru import logger

DEBUG_DIR_ENV = "TRUSTRAG_PATHS_DEBUG_DIR"


def dump_debug(file_name: str, data: Any, debug_dir: Optional[str] = None) -> Optional[str]:
    debug_dir = debug_dir or os.getenv(DEBUG_DIR_ENV)
    if not debug_dir:
        return None
    try:
        os.makedirs(debug_dir, exist_ok=True)
        path = os.path.join(debug_dir, file_name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4, default=str)
        logger.debug(f"Citation debug data saved to {path}")
        return path
    except OSError as e:
        logger.warning(f"Could not write citation debug file to {debug_dir}: {e}")
        return None
