"""Configurable RAG pipeline.

    parse → chunk → embed/index → (rewrite) → retrieve → (rerank) → (judge)
          → generate → (cite)

Every component can be passed in directly (useful for tests and custom
setups); anything not passed is built from :class:`trustrag.config.Settings`
on first use. Stages in parentheses can be switched off in
``settings.pipeline`` / ``settings.reranker``.

Example::

    from trustrag.config import load_settings
    from trustrag.applications import RagApplication

    app = RagApplication(load_settings("config.json"))
    app.load_or_build_vector_store()
    answer, history, contents, rewritten = app.chat("什么是RAG？")
"""
import os
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

from trustrag.config.settings import Settings, settings_from_dict
from trustrag.modules.prompt.templates import CHAT_PROMPT_TEMPLATES

IGNORED_FILES = {".DS_Store", "Thumbs.db"}

_UNSET = object()


class ApplicationConfig:
    """Attribute bag used by the pre-``Settings`` API; converted with :func:`settings_from_legacy`.

    Recognised attributes: ``docs_path``, ``api_key`` / ``key``, ``base_url``,
    ``model_name``, ``llm_model_path``, ``retriever_config`` (a
    :class:`DenseRetrieverConfig`) and ``rerank_config`` (a
    :class:`BgeRerankerConfig`).
    """

    def __init__(self):
        self.retriever_config = None
        self.rerank_config = None


def settings_from_legacy(config: Any, defaults: Optional[Dict[str, Any]] = None) -> Settings:
    """Convert an :class:`ApplicationConfig`-style object into :class:`Settings`."""
    data: Dict[str, Any] = {k: dict(v) for k, v in (defaults or {}).items()}
    get = lambda name: getattr(config, name, None)  # noqa: E731

    llm = data.setdefault("llm", {})
    if get("llm_model_path"):
        llm.update(backend="transformers", model=get("llm_model_path"))
    else:
        for src, dst in (("api_key", "api_key"), ("key", "api_key"), ("base_url", "base_url"),
                         ("model_name", "model")):
            if get(src):
                llm[dst] = get(src)

    rc = get("retriever_config")
    emb = data.setdefault("embedding", {})
    paths = data.setdefault("paths", {})
    if rc is not None:
        if getattr(rc, "embedding_model_name", None) or getattr(rc, "base_url", None) or getattr(rc, "api_key", None):
            emb.update(backend="openai", model=rc.embedding_model_name or "text-embedding-3-large",
                       base_url=rc.base_url, api_key=rc.api_key)
        elif getattr(rc, "model_name_or_path", None) not in (None, "."):
            emb.setdefault("backend", "sentence_transformer")
            emb["model"] = rc.model_name_or_path
        if getattr(rc, "dim", None):
            emb["dim"] = rc.dim
        if getattr(rc, "batch_size", None):
            emb["batch_size"] = rc.batch_size
        if getattr(rc, "index_path", None):
            paths["index_dir"] = rc.index_path

    rr = get("rerank_config")
    if rr is not None:
        data["reranker"] = {"enabled": True, "backend": "bge", "model": rr.model_name_or_path,
                            "device": getattr(rr, "device", None)}
    if get("docs_path"):
        paths["docs_dir"] = get("docs_path")
    settings = settings_from_dict(data)
    # Same env fallbacks as load_settings (OPENAI_API_KEY, shared credentials).
    from trustrag.config.settings import _apply_fallbacks
    _apply_fallbacks(settings, os.environ)
    return settings


class RagApplication:
    def __init__(
            self,
            config: Any = None,
            *,
            llm: Any = None,
            embedding_generator: Any = None,
            retriever: Any = None,
            reranker: Any = _UNSET,
            rewriter: Any = _UNSET,
            judger: Any = _UNSET,
            citation: Any = _UNSET,
            web_searcher: Any = _UNSET,
            parser: Any = None,
            chunker: Any = None,
            prompt_template: Optional[str] = None,
    ):
        """
        Args:
            config: :class:`Settings`, a legacy :class:`ApplicationConfig`, or
                ``None`` for :func:`load_settings` defaults (environment only).
            llm, embedding_generator, retriever, reranker, rewriter, judger,
            citation, web_searcher, parser, chunker: ready-made components. Pass
                ``None`` for an optional stage to switch it off.
            prompt_template: RAG prompt with ``{question}`` and ``{context}``.
        """
        if config is None:
            from trustrag.config import load_settings
            config = load_settings()
        self.settings: Settings = config if isinstance(config, Settings) else settings_from_legacy(
            config, getattr(self, "legacy_defaults", None))
        # Old code read e.g. ``app.config.docs_path``; keep that attribute.
        self.config = config
        s = self.settings

        self._llm = llm
        self._embedding_generator = embedding_generator
        self._retriever = retriever
        self._reranker = reranker
        self._rewriter = rewriter
        self._judger = judger
        self._citation = citation
        self._web_searcher = web_searcher
        self._parser = parser
        self._chunker = chunker
        self._profile_llms: Dict[str, Any] = {}

        self.system_prompt = s.pipeline.system_prompt
        self.prompt_template = prompt_template or CHAT_PROMPT_TEMPLATES['RAG_PROMPT_TEMPALTE']

    @classmethod
    def from_settings(cls, settings: Settings, **components) -> "RagApplication":
        return cls(settings, **components)

    # ------------------------------------------------------------- components
    @property
    def llm(self):
        if self._llm is None:
            from trustrag.factory import build_llm
            self._llm = build_llm(self.settings.llm)
        return self._llm

    def get_llm(self, profile: Optional[str] = None):
        """Chat client for a named profile from ``settings.llm_profiles`` (default: ``llm``)."""
        if not profile or profile == "default" or profile not in self.settings.llm_profiles:
            if profile and profile != "default":
                logger.warning(f"Unknown LLM profile {profile!r}, using the default model")
            return self.llm
        if profile not in self._profile_llms:
            from trustrag.factory import build_llm
            self._profile_llms[profile] = build_llm(self.settings.llm_profiles[profile])
        return self._profile_llms[profile]

    @property
    def embedding_generator(self):
        if self._embedding_generator is None:
            if self._retriever is not None and hasattr(self._retriever, "embedding_generator"):
                self._embedding_generator = self._retriever.embedding_generator
            else:
                from trustrag.factory import build_embedding
                self._embedding_generator = build_embedding(self.settings.embedding)
        return self._embedding_generator

    @property
    def retriever(self):
        if self._retriever is None:
            from trustrag.factory import build_retriever
            self._retriever = build_retriever(self.settings.embedding, self.settings.paths,
                                              embedding_generator=self.embedding_generator)
        return self._retriever

    @property
    def reranker(self):
        if self._reranker is _UNSET:
            from trustrag.factory import build_reranker
            self._reranker = build_reranker(self.settings.reranker)
        return self._reranker

    @property
    def llm_rewriter(self):
        if self._rewriter is _UNSET:
            if self.settings.pipeline.use_rewriter:
                from trustrag.modules.rewriter.llm_rewriter import LLMRewriter
                self._rewriter = LLMRewriter(llm=self.llm)
            else:
                self._rewriter = None
        return self._rewriter

    @property
    def llm_judger(self):
        if self._judger is _UNSET:
            if self.settings.pipeline.use_judger:
                from trustrag.modules.judger.llm_judger import LLMJudger
                self._judger = LLMJudger(llm=self.llm)
            else:
                self._judger = None
        return self._judger

    @property
    def mc(self):
        """Citation module (``MatchCitation``) or ``None``."""
        if self._citation is _UNSET:
            if self.settings.pipeline.use_citation:
                from trustrag.modules.citation.match_citation import MatchCitation
                self._citation = MatchCitation()
            else:
                self._citation = None
        return self._citation

    @property
    def web_searcher(self):
        if self._web_searcher is _UNSET:
            from trustrag.factory import build_web_searcher
            p = self.settings.pipeline
            self._web_searcher = build_web_searcher(p.web_search_proxy, p.web_search_timeout)
        return self._web_searcher

    @property
    def parser(self):
        if self._parser is None:
            from trustrag.modules.document.common_parser import CommonParser
            self._parser = CommonParser()
        return self._parser

    @property
    def tc(self):
        """Text chunker."""
        if self._chunker is None:
            from trustrag.modules.document.chunk import TextChunker
            self._chunker = TextChunker()
        return self._chunker

    # ---------------------------------------------------------------- indexing
    @property
    def docs_dir(self) -> str:
        return self.settings.paths.docs_dir

    @property
    def index_dir(self) -> str:
        return self.settings.paths.index_dir

    def list_document_files(self) -> List[str]:
        if not os.path.isdir(self.docs_dir):
            return []
        return [
            os.path.join(self.docs_dir, name)
            for name in sorted(os.listdir(self.docs_dir))
            if name not in IGNORED_FILES and not name.startswith(".")
            and os.path.isfile(os.path.join(self.docs_dir, name))
        ]

    def chunk_file(self, file_path: str, chunk_size: Optional[int] = None) -> List[str]:
        paragraphs = self.parser.parse(file_path)
        if isinstance(paragraphs, tuple):  # some parsers return (sections, tables)
            paragraphs = paragraphs[0]
        if not paragraphs:
            return []
        return self.tc.get_chunks(paragraphs, chunk_size or self.settings.retrieval.chunk_size)

    def init_vector_store(self, chunk_size: Optional[int] = None) -> int:
        """(Re)build the index from every supported file in ``docs_dir`` and save it.

        Returns the number of indexed chunks.
        """
        os.makedirs(self.docs_dir, exist_ok=True)
        all_chunks: List[str] = []
        for file_path in self.list_document_files():
            try:
                all_chunks.extend(self.chunk_file(file_path, chunk_size))
            except NotImplementedError:
                logger.debug(f"Skipping unsupported file {file_path}")
            except Exception as e:
                logger.warning(f"Failed to parse {file_path}: {e}")
        if hasattr(self.retriever, "reset"):
            self.retriever.reset()
        if not all_chunks:
            logger.warning(f"No documents to index in {self.docs_dir}")
            return 0
        self.retriever.build_from_texts(all_chunks)
        self.retriever.save_index(self.index_dir)
        logger.info(f"Indexed {len(all_chunks)} chunks from {self.docs_dir}")
        return len(all_chunks)

    def load_vector_store(self):
        self.retriever.load_index(self.index_dir)

    def load_or_build_vector_store(self, rebuild: bool = False) -> None:
        """Load the saved index if there is one, otherwise build it from ``docs_dir``."""
        from trustrag.modules.retrieval.dense_retriever import DenseRetriever

        if not rebuild and DenseRetriever.index_exists(self.index_dir):
            try:
                self.load_vector_store()
                return
            except RuntimeError as e:
                logger.warning(f"{e}; rebuilding the index")
        self.init_vector_store()

    def add_document(self, file_path: str, chunk_size: Optional[int] = None) -> Dict[str, Any]:
        """Parse, chunk and index one file, then persist the index."""
        try:
            chunks = self.chunk_file(file_path, chunk_size)
            if chunks:
                self.retriever.add_texts(chunks)
                self.retriever.save_index(self.index_dir)
            logger.info(f"Added {len(chunks)} chunks from {file_path}")
            return {"detail": file_path, "status": "completed", "chunks": len(chunks)}
        except Exception as e:
            logger.exception(f"Failed to add {file_path}")
            return {"detail": file_path, "status": "failed", "error": str(e)}

    # --------------------------------------------------------------- answering
    def rewrite(self, question: str) -> str:
        """Expanded keyword groups as a numbered list, or ``""`` when rewriting is off."""
        if self.llm_rewriter is None:
            return ""
        queries = self.llm_rewriter.rewrite_queries(question)
        return "\n".join(f"{i + 1}. {q};" for i, q in enumerate(queries))

    def retrieve(self, question: str, top_k: Optional[int] = None,
                 rewrite_query: str = "") -> List[Dict[str, Any]]:
        top_k = top_k or self.settings.retrieval.top_k
        query = f"{question} {rewrite_query}".strip()
        if self.reranker is not None:
            # Over-fetch, then let the cross-encoder pick the best top_k.
            candidates = self.retriever.retrieve(query=query, top_k=top_k * 3)
            return self.reranker.rerank(query=question, documents=[c['text'] for c in candidates], k=top_k)
        return self.retriever.retrieve(query=query, top_k=top_k)

    def build_context(self, contents: List[Dict[str, Any]]) -> str:
        return "".join(f"{idx + 1}.{item['text']}\n" for idx, item in enumerate(contents))

    def chat(self, question: str = '', top_k: Optional[int] = None,
             history: Optional[List[Dict[str, str]]] = None,
             llm_profile: Optional[str] = None) -> Tuple[str, List[Dict[str, str]], List[Dict[str, Any]], str]:
        """Answer ``question`` from the indexed documents.

        Returns ``(answer, history, contents, rewrite_query)`` where ``history``
        is the conversation including this turn and ``contents`` the retrieved
        chunks (with a ``label`` from the judger when enabled).
        """
        turns = self.settings.pipeline.rewrite_history_turns
        followup = getattr(self.llm_rewriter, "rewrite_followup", None) if history and turns else None
        retrieval_question = question
        if followup:
            rewrite_query = followup(question, history[-2 * turns:])
            retrieval_question = rewrite_query or question
            contents = self.retrieve(retrieval_question, top_k)
        else:
            rewrite_query = self.rewrite(question)
            contents = self.retrieve(question, top_k, rewrite_query)
        if rewrite_query:
            logger.info("Query rewrite:\n" + rewrite_query)

        if self.llm_judger is not None and contents:
            labels = self.llm_judger.judge(retrieval_question, documents=[c['text'] for c in contents])
            for content, label in zip(contents, labels):
                content['label'] = label

        user_input = self.prompt_template.format(question=question, context=self.build_context(contents))
        llm = self.get_llm(llm_profile)
        messages = list(history or []) + [{"role": "user", "content": user_input}]
        answer, _ = llm.chat(system=self.system_prompt, history=messages,
                             gen_conf={"temperature": self.settings.llm.temperature})

        answer = self.add_citations(question, answer, contents)
        new_history = list(history or []) + [{"role": "user", "content": question},
                                             {"role": "assistant", "content": answer}]
        return answer, new_history, contents, rewrite_query

    def add_citations(self, question: str, answer: str, contents: List[Dict[str, Any]]) -> str:
        if self.mc is None or not contents or answer.startswith("**ERROR**"):
            return answer
        evidences = [c['text'] for c in contents]
        selected_docs = [
            {
                "file_name": "",
                "content": evidence,
                "chk_id": idx,
                "doc_id": idx,
                "newsinfo": {"title": "", "content": evidence[:100], "date": "", "source": ""},
            }
            for idx, evidence in enumerate(evidences)
        ]
        try:
            result = self.mc.ground_response(
                question=question,
                response=answer,
                evidences=evidences,
                selected_idx=list(range(len(contents))),
                selected_docs=selected_docs,
                markdown=True,
                debug_dir=self.settings.paths.debug_dir,
            )
            return result["result"]
        except Exception as e:
            logger.warning(f"Citation grounding failed, returning the plain answer: {e}")
            return answer

    def llm_chat(self, question: str, history: Optional[List[Dict[str, str]]] = None,
                 llm_profile: Optional[str] = None, system_prompt: str = "You are a helpful assistant."
                 ) -> Tuple[str, List[Dict[str, str]]]:
        """Plain chat without retrieval. Returns ``(answer, history)``."""
        messages = list(history or []) + [{"role": "user", "content": question}]
        answer, _ = self.get_llm(llm_profile).chat(
            system=system_prompt, history=messages, gen_conf={"temperature": self.settings.llm.temperature})
        return answer, messages + [{"role": "assistant", "content": answer}]
