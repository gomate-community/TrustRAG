"""Packaging hygiene: cheap imports and no machine-specific values in the library."""
import importlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

CORE_MODULES = [
    "trustrag",
    "trustrag.config",
    "trustrag.factory",
    "trustrag.applications",
    "trustrag.applications.rag_app",
    "trustrag.applications.rag_openai",
    "trustrag.modules.generator.chat",
    "trustrag.modules.generator.llm",
    "trustrag.modules.vector.embedding",
    "trustrag.modules.retrieval.dense_retriever",
    "trustrag.modules.retrieval.hybrid_retriever",
    "trustrag.modules.reranker.bge_reranker",
    "trustrag.modules.rewriter.llm_rewriter",
    "trustrag.modules.rewriter.hyde_rewriter",
    "trustrag.modules.judger.llm_judger",
    "trustrag.modules.citation.match_citation",
    "trustrag.modules.document.common_parser",
    "trustrag.modules.document.chunk",
]


@pytest.mark.parametrize("name", CORE_MODULES)
def test_core_modules_import(name):
    importlib.import_module(name)


def test_core_import_does_not_load_torch():
    code = "import sys; " + "; ".join(f"import {m}" for m in CORE_MODULES) + \
           "; print('torch' in sys.modules, 'transformers' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False False"


def test_import_has_no_stdout_side_effects():
    out = subprocess.run([sys.executable, "-c", "import trustrag.modules.document.chunk"],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout == ""


FORBIDDEN = [
    (re.compile(r"\b10\.208\.\d+\.\d+"), "internal IP"),
    (re.compile(r"\b192\.168\.\d+\.\d+"), "LAN IP"),
    (re.compile(r"/data/users/|/home/(yanqiang|searchgpt|test|edit)/"), "personal path"),
    (re.compile(r"\b[A-Z]:[\\/]+(pretrained_models|Projects|BaiduNetdisk)", re.I), "Windows path"),
    (re.compile(r"sk-(?!aaabbbccc)[A-Za-z0-9-]{24,}"), "API key"),
]


def test_no_hardcoded_hosts_paths_or_keys():
    files = subprocess.run(["git", "ls-files", "trustrag", "api", "examples", "configs", "app*.py", "*.json"],
                           cwd=ROOT, capture_output=True, text=True).stdout.split()
    problems = []
    for rel in files:
        if not rel.endswith((".py", ".json", ".yaml", ".yml", ".sh")):
            continue
        text = (ROOT / rel).read_text(encoding="utf-8", errors="ignore")
        for pattern, what in FORBIDDEN:
            for m in pattern.finditer(text):
                problems.append(f"{rel}: {what}: {m.group(0)}")
    assert not problems, "\n".join(problems)
