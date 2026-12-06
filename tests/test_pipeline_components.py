import pytest

from tests.conftest import FakeLLM
from trustrag.modules.judger.llm_judger import LLMJudger, parse_label
from trustrag.modules.rewriter.hyde_rewriter import HydeRewriter
from trustrag.modules.rewriter.llm_rewriter import LLMRewriter
from trustrag.modules.rewriter.promptor import Promptor


@pytest.mark.parametrize("reply,label", [
    ("1", 1), ("0", 0), (" 1。", 1), ('"1"', 1), ("判断结果：1", 1), ("<think>maybe 0</think>1", 1),
    ("unsure", 0), ("**ERROR**: boom", 0), ("10", 0),
])
def test_parse_label(reply, label):
    assert parse_label(reply) == label


def test_judger_uses_injected_llm():
    llm = FakeLLM(lambda prompt: "1" if "apples" in prompt else "0")
    assert LLMJudger(llm=llm).judge("q", ["about apples", "about cars"]) == [1, 0]


def test_rewriter_splits_ascii_and_chinese_semicolons():
    llm = FakeLLM(lambda prompt: "a b; c d；e f\n g")
    assert LLMRewriter(llm=llm).rewrite_queries("q") == ["a b", "c d", "e f", "g"]
    assert LLMRewriter(llm=FakeLLM(lambda p: "**ERROR**: x")).rewrite_queries("q") == []


def test_hyde_supports_chat_clients_and_legacy_models():
    chat_client = FakeLLM(lambda prompt: "hypothesis")
    assert HydeRewriter(Promptor("WEB_SEARCH", "zh"), chat_client).rewrite("q") == "hypothesis"

    class LegacyModel:
        def chat(self, prompt, history=None, content='', llm_only=False):
            assert llm_only
            return "legacy", []

    assert HydeRewriter(Promptor("WEB_SEARCH", "zh"), LegacyModel()).rewrite("q") == "legacy"


def test_rewriter_app():
    from trustrag.applications import RewriterApp
    app = RewriterApp(generator=FakeLLM(lambda p: "doc"))
    assert app.run(["a", "b"]) == ["doc", "doc"]
    with pytest.raises(ValueError):
        RewriterApp(component_name="unknown", generator=FakeLLM())


def test_citation_writes_nothing_by_default(tmp_path, monkeypatch):
    from trustrag.modules.citation.match_citation import MatchCitation
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TRUSTRAG_PATHS_DEBUG_DIR", raising=False)
    docs = [{"file_name": "", "content": "苹果是红色的水果。", "chk_id": 0, "doc_id": 0,
             "newsinfo": {"title": "", "content": "", "date": "", "source": ""}}]
    result = MatchCitation().ground_response("q", "苹果是红色的水果。", ["苹果是红色的水果。"], [0], selected_docs=docs)
    assert "result" in result
    assert list(tmp_path.iterdir()) == []

    debug = tmp_path / "debug"
    MatchCitation().ground_response("q", "苹果。", ["苹果。"], [0], selected_docs=docs, debug_dir=str(debug))
    assert (debug / "citation_match.json").exists()
