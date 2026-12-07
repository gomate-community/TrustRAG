"""Tests that need real models. Opt in with e.g.

    TRUSTRAG_TEST_RERANKER_MODEL=BAAI/bge-reranker-large pytest -m slow
"""
import os

import pytest

pytestmark = pytest.mark.slow


@pytest.mark.skipif(not os.getenv("TRUSTRAG_TEST_RERANKER_MODEL"), reason="set TRUSTRAG_TEST_RERANKER_MODEL")
def test_bge_reranker_orders_by_relevance():
    from trustrag.applications import RerankerApp

    app = RerankerApp(model_name_or_path=os.environ["TRUSTRAG_TEST_RERANKER_MODEL"])
    docs = ["恐龙的命名来自希腊语，意为可怕的蜥蜴。", "今天的天气很好。"]
    ranked = app.run("恐龙是怎么被命名的？", docs, k=1)
    assert ranked[0]["text"] == docs[0]


@pytest.mark.skipif(not os.getenv("TRUSTRAG_TEST_LLM"), reason="set TRUSTRAG_TEST_LLM=1 and OpenAI credentials")
def test_hyde_rewriter_with_real_llm():
    from trustrag.applications import RewriterApp

    assert RewriterApp().run(["trustrag是做什么的？"])[0]
