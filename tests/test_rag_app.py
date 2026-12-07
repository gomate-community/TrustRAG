import pytest

from tests.conftest import FakeEmbedding, FakeLLM
from trustrag.applications.rag_app import ApplicationConfig, RagApplication, settings_from_legacy
from trustrag.config import settings_from_dict
from trustrag.modules.retrieval.dense_retriever import DenseRetrieverConfig


@pytest.fixture
def docs_dir(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "apples.txt").write_text("苹果是一种红色的水果。苹果富含维生素。", encoding="utf-8")
    (d / "sky.txt").write_text("天空是蓝色的。晴天的时候可以看到白云。", encoding="utf-8")
    (d / ".DS_Store").write_text("x")
    (d / "image.bin").write_bytes(b"\x00\x01")
    return d


def make_app(tmp_path, docs_dir, llm=None, **pipeline):
    settings = settings_from_dict({
        "paths": {"docs_dir": str(docs_dir), "index_dir": str(tmp_path / "index")},
        "pipeline": {"use_rewriter": True, "use_judger": True, "use_citation": False, **pipeline},
        "retrieval": {"top_k": 2, "chunk_size": 64},
    })

    def reply(prompt):
        if "扩展后的关键词组" in prompt:
            return "苹果 水果；红色 水果"
        if "判断结果" in prompt:
            return "1" if "苹果" in prompt.split("检索到的文档内容")[-1] else "0"
        return "苹果是红色的。"

    llm = llm or FakeLLM(reply)
    return RagApplication(settings, llm=llm, embedding_generator=FakeEmbedding(), web_searcher=None), llm


def test_build_chat_and_reload(tmp_path, docs_dir):
    app, llm = make_app(tmp_path, docs_dir)
    assert app.init_vector_store() >= 2

    answer, history, contents, rewrite_query = app.chat("苹果是什么颜色？")
    assert answer == "苹果是红色的。"
    assert rewrite_query.startswith("1. 苹果 水果;")
    assert len(contents) == 2
    assert contents[0]["text"].startswith("苹果") and contents[0]["label"] == 1
    assert history == [{"role": "user", "content": "苹果是什么颜色？"},
                       {"role": "assistant", "content": "苹果是红色的。"}]

    # Second turn passes earlier messages through without mutating them.
    _, history2, _, _ = app.chat("还有呢？", history=history)
    assert len(history2) == 4 and len(history) == 2

    # A fresh app loads the saved index instead of re-embedding.
    app2, _ = make_app(tmp_path, docs_dir)
    app2.load_or_build_vector_store()
    assert app2.embedding_generator.calls == 0
    assert len(app2.retriever) == len(app.retriever)


@pytest.mark.parametrize(("question", "resolved", "topic"), [
    ("它支持哪些索引？", "FAISS 支持哪些索引？", "FAISS"),
    ("那 PostgreSQL 呢？", "PostgreSQL 支持哪些索引？", "PostgreSQL"),
])
def test_followup_query_reaches_retriever(tmp_path, docs_dir, question, resolved, topic, monkeypatch):
    llm = FakeLLM(lambda prompt: resolved if prompt == question else "answer")
    app, _ = make_app(tmp_path, docs_dir, llm=llm, use_judger=False)
    app.retriever.build_from_texts(["FAISS 支持 IVF 索引。", "PostgreSQL 支持 GIN 索引。"])
    queries = []
    retrieve = app.retriever.retrieve

    def record_query(query, top_k):
        queries.append(query)
        return retrieve(query, top_k)

    monkeypatch.setattr(app.retriever, "retrieve", record_query)
    history = [{"role": "user", "content": "介绍 FAISS"},
               {"role": "assistant", "content": "FAISS 是向量检索库。"}]
    _, updated, contents, rewritten = app.chat(question, top_k=1, history=history)
    user_message = {"role": "user", "content": question}
    assert llm.calls[0]["history"] == history + [user_message]
    assert len(llm.calls) == 2
    assert queries == [resolved] and rewritten == resolved
    assert contents[0]["text"].startswith(topic)
    assert updated[-2] == user_message


@pytest.mark.parametrize("turns", [0, 1, 5])
def test_rewrite_history_window(tmp_path, docs_dir, turns):
    app, llm = make_app(tmp_path, docs_dir, rewrite_history_turns=turns, use_judger=False)
    history = [{"role": role, "content": f"{role}-{i}"}
               for i in range(6) for role in ("user", "assistant")]
    app.chat("follow-up", history=history)
    rewrite_messages = llm.calls[0]["history"]
    assert rewrite_messages[:-1] == (history[-2 * turns:] if turns else [])
    assert "follow-up" in rewrite_messages[-1]["content"]
    assert llm.calls[-1]["history"][:-1] == history


def test_rebuild_does_not_duplicate(tmp_path, docs_dir):
    app, _ = make_app(tmp_path, docs_dir)
    n = app.init_vector_store()
    assert app.init_vector_store() == n
    assert len(app.retriever) == n


def test_add_document_chunks_and_persists(tmp_path, docs_dir):
    app, _ = make_app(tmp_path, docs_dir)
    app.init_vector_store()
    before = len(app.retriever)
    new_file = docs_dir / "cars.txt"
    new_file.write_text("汽车在公路上行驶。" * 20, encoding="utf-8")
    response = app.add_document(str(new_file), chunk_size=16)
    assert response["status"] == "completed" and response["chunks"] > 1
    assert len(app.retriever) == before + response["chunks"]

    app2, _ = make_app(tmp_path, docs_dir)
    app2.load_vector_store()
    assert len(app2.retriever) == len(app.retriever)

    assert app.add_document(str(docs_dir / "image.bin"))["status"] == "failed"


def test_optional_stages_can_be_disabled(tmp_path, docs_dir):
    app, llm = make_app(tmp_path, docs_dir, use_rewriter=False, use_judger=False)
    app.init_vector_store()
    _, _, contents, rewrite_query = app.chat("苹果")
    assert rewrite_query == ""
    assert all("label" not in c for c in contents)
    assert len(llm.calls) == 1


def test_reranker_is_used_when_given(tmp_path, docs_dir):
    class ReverseReranker:
        def rerank(self, query, documents, k=None):
            return [{"text": d, "score": float(i)} for i, d in enumerate(reversed(documents))][:k]

    settings = settings_from_dict({"paths": {"docs_dir": str(docs_dir), "index_dir": str(tmp_path / "i")},
                                   "pipeline": {"use_rewriter": False, "use_judger": False,
                                                "use_citation": False}})
    app = RagApplication(settings, llm=FakeLLM(), embedding_generator=FakeEmbedding(),
                         reranker=ReverseReranker())
    app.init_vector_store()
    assert len(app.retrieve("苹果", top_k=1)) == 1


def test_llm_profiles(tmp_path, docs_dir):
    settings = settings_from_dict({"llm_profiles": {"other": {"model": "other-model"}}})
    default, other = FakeLLM(lambda p: "default"), FakeLLM(lambda p: "other")
    app = RagApplication(settings, llm=default, embedding_generator=FakeEmbedding())
    app._profile_llms["other"] = other
    assert app.llm_chat("hi")[0] == "default"
    assert app.llm_chat("hi", llm_profile="other")[0] == "other"
    assert app.llm_chat("hi", llm_profile="missing")[0] == "default"


def test_citation_failure_falls_back_to_answer(tmp_path, docs_dir):
    class Broken:
        def ground_response(self, **kwargs):
            raise RuntimeError("boom")

    app, _ = make_app(tmp_path, docs_dir, use_rewriter=False, use_judger=False)
    app._citation = Broken()
    app.init_vector_store()
    assert app.chat("苹果")[0] == "苹果是红色的。"


def test_legacy_application_config_is_converted(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    cfg = ApplicationConfig()
    cfg.docs_path = "/docs"
    cfg.api_key, cfg.base_url, cfg.model_name = "k", "http://llm/v1", "gpt-x"
    cfg.retriever_config = DenseRetrieverConfig(dim=3072, index_path="/idx", api_key="ek",
                                                base_url="http://emb/v1", embedding_model_name="emb")
    s = settings_from_legacy(cfg)
    assert (s.llm.api_key, s.llm.base_url, s.llm.model) == ("k", "http://llm/v1", "gpt-x")
    assert (s.embedding.backend, s.embedding.model, s.embedding.dim) == ("openai", "emb", 3072)
    assert (s.paths.docs_dir, s.paths.index_dir) == ("/docs", "/idx")
    assert s.reranker.enabled is False

    local = ApplicationConfig()
    local.llm_model_path = "/models/glm"
    local.retriever_config = DenseRetrieverConfig(model_name_or_path="/models/bge")
    s = settings_from_legacy(local)
    assert (s.llm.backend, s.llm.model) == ("transformers", "/models/glm")
    assert (s.embedding.backend, s.embedding.model) == ("sentence_transformer", "/models/bge")


def test_legacy_module_imports():
    from trustrag.applications.rag import RagApplication as Local
    from trustrag.applications.rag_openai import RagApplication as Online
    from trustrag.applications.rag_openai_bge import RagApplication as Bge
    assert issubclass(Local, RagApplication) and issubclass(Bge, RagApplication) and Online is RagApplication
