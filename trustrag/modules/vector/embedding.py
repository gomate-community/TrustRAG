"""Embedding generators.

All generators implement :class:`EmbeddingGenerator`. Heavy dependencies
(torch, transformers, sentence-transformers, FlagEmbedding, vendor SDKs) are
imported only when the corresponding class is instantiated, so the
OpenAI-compatible path works without installing torch.
"""
import os
from typing import Dict, List, Optional

import numpy as np
import requests
from tenacity import retry, stop_after_attempt, wait_random_exponential

from trustrag.modules.vector.base import EmbeddingGenerator

__all__ = [
    "EmbeddingGenerator",
    "SentenceTransformerEmbedding",
    "OpenAIEmbedding",
    "HuggingFaceEmbedding",
    "FlagModelEmbedding",
    "ZhipuEmbedding",
    "DashscopeEmbedding",
    "CustomServerEmbedding",
    "EmbeddingFactory",
]


def _default_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


class SentenceTransformerEmbedding(EmbeddingGenerator):
    def __init__(
            self,
            model_name_or_path: str = "sentence-transformers/multi-qa-mpnet-base-cos-v1",
            device: Optional[str] = None
    ):
        from sentence_transformers import SentenceTransformer

        self.device = device or _default_device()
        self.model = SentenceTransformer(model_name_or_path, device=self.device)
        self.embedding_size = self.model.get_sentence_embedding_dimension()

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, show_progress_bar=False))


class OpenAIEmbedding(EmbeddingGenerator):
    """Embeddings from OpenAI or any OpenAI-compatible ``/v1/embeddings`` endpoint."""

    def __init__(
            self,
            api_key: Optional[str] = None,
            base_url: Optional[str] = None,
            embedding_model_name: str = "text-embedding-3-large",
            client=None,
    ):
        if client is None:
            from openai import OpenAI
            client = OpenAI(
                api_key=api_key or os.getenv("OPENAI_API_KEY") or "EMPTY",
                base_url=base_url or os.getenv("OPENAI_BASE_URL") or None,
            )
        self.client = client
        self.model = embedding_model_name
        self.embedding_size: Optional[int] = None

    @retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(6), reraise=True)
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        texts = [text.replace("\n", " ") for text in texts]
        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
            encoding_format="float"
        )
        embeddings = np.array([data.embedding for data in response.data])
        if self.embedding_size is None and len(embeddings):
            self.embedding_size = embeddings.shape[1]
        return embeddings


class HuggingFaceEmbedding(EmbeddingGenerator):
    """CLS-pooled, L2-normalised embeddings from a plain ``AutoModel``."""

    def __init__(
            self,
            model_name: str,
            device: Optional[str] = None,
            trust_remote_code: bool = True
    ):
        from transformers import AutoModel, AutoTokenizer

        self.device = device or _default_device()
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=trust_remote_code).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model.eval()
        self.embedding_size = getattr(self.model.config, "hidden_size", None)

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        import torch

        encoded_input = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors='pt'
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoded_input)
            embeddings = outputs[0][:, 0]  # CLS token

        normalized_embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return normalized_embeddings.cpu().numpy()


class FlagModelEmbedding(EmbeddingGenerator):
    """BGE models through the ``FlagEmbedding`` package (``pip install FlagEmbedding``)."""

    def __init__(
            self,
            model_name: str = "BAAI/bge-base-en-v1.5",
            query_instruction: Optional[str] = "Represent this sentence for searching relevant passages:",
            use_fp16: bool = True,
            device: Optional[str] = None,
    ):
        from FlagEmbedding import FlagModel

        kwargs = {"query_instruction_for_retrieval": query_instruction, "use_fp16": use_fp16}
        if device:
            kwargs["devices"] = device
        self.model = FlagModel(model_name, **kwargs)
        self.embedding_size = None

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts))

    def generate_embedding(self, text: str) -> np.ndarray:
        # Queries get the retrieval instruction prepended.
        return np.asarray(self.model.encode_queries([text]))[0]


class ZhipuEmbedding(EmbeddingGenerator):
    def __init__(self, api_key: Optional[str] = None, model: str = "embedding-2"):
        from zhipuai import ZhipuAI
        self.client = ZhipuAI(api_key=api_key or os.getenv("ZHIPUAI_API_KEY"))
        self.model = model

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return np.array([data.embedding for data in response.data])


class DashscopeEmbedding(EmbeddingGenerator):
    def __init__(self, api_key: Optional[str] = None, model: str = "text-embedding-v1"):
        import dashscope
        dashscope.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        self.client = dashscope.TextEmbedding
        self.model = model

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        embeddings = []
        for text in texts:
            response = self.client.call(model=self.model, input=text)
            embeddings.append(response.output['embeddings'][0]['embedding'])
        return np.array(embeddings)


class CustomServerEmbedding(EmbeddingGenerator):
    """Embeddings from a self-hosted HTTP service speaking the OpenAI embeddings schema.

    ``api_url`` is the full endpoint, e.g. ``http://host:6008/v1/embeddings``.
    It defaults to ``$TRUSTRAG_EMBEDDING_BASE_URL``.
    """

    def __init__(
            self,
            api_url: Optional[str] = None,
            api_key: Optional[str] = None,
            model_name: str = "bge-large-en-v1.5",
            timeout: int = 30,
            embedding_size: Optional[int] = None,
    ):
        api_url = api_url or os.getenv("TRUSTRAG_EMBEDDING_BASE_URL")
        if not api_url:
            raise ValueError(
                "CustomServerEmbedding needs api_url (or TRUSTRAG_EMBEDDING_BASE_URL), "
                "e.g. http://localhost:6008/v1/embeddings")
        api_key = api_key or os.getenv("TRUSTRAG_EMBEDDING_API_KEY")
        self.api_url = api_url
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.model_name = model_name
        self.timeout = timeout
        self.embedding_size = embedding_size

    def _post(self, texts: List[str]) -> dict:
        response = requests.post(
            self.api_url,
            headers=self.headers,
            json={"input": texts, "model": self.model_name},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([])
        try:
            data = self._post(texts)
            embeddings = [item["embedding"] for item in data["data"]]
        except requests.exceptions.RequestException as e:
            raise ConnectionError(f"Error connecting to embedding API: {e}") from e
        except (KeyError, IndexError, ValueError) as e:
            raise ValueError(f"Error parsing embedding API response: {e}") from e
        if self.embedding_size is None and embeddings:
            self.embedding_size = len(embeddings[0])
        return np.array(embeddings)

    def get_token_usage(self, texts: List[str]) -> Dict[str, int]:
        if not texts:
            return {"prompt_tokens": 0, "total_tokens": 0}
        try:
            return self._post(texts).get("usage", {"prompt_tokens": 0, "total_tokens": 0})
        except Exception:
            return {"prompt_tokens": 0, "total_tokens": 0}


def _twelvelabs_client():
    """Return the ``TwelveLabs`` client class; the SDK is an optional dependency."""
    try:
        from twelvelabs import TwelveLabs
    except ImportError as e:
        raise ImportError("TwelveLabs support needs the optional SDK: pip install 'twelvelabs>=1.2.8'") from e
    return TwelveLabs


class TwelveLabsEmbedding(EmbeddingGenerator):
    """
    Multimodal embeddings powered by TwelveLabs Marengo.

    Marengo produces embeddings in a single 512-dimensional space that is
    shared across text, image, audio and video. This means a text query and a
    video clip can be compared directly with cosine similarity, which makes it
    a natural fit for video-RAG: index your videos once, then retrieve them
    with plain-text questions.

    This class implements the standard ``generate_embeddings`` text interface
    so it can be used as a drop-in ``EmbeddingGenerator`` for retrieval, and
    additionally exposes ``embed_image``/``embed_audio`` for the other
    modalities. Get a free API key at https://twelvelabs.io.
    """

    def __init__(
            self,
            api_key: Optional[str] = None,
            model_name: str = "marengo3.0",
    ):
        """
        Initialize the TwelveLabs Marengo embedding generator.

        Args:
            api_key (str): TwelveLabs API key. Falls back to the
                ``TWELVELABS_API_KEY`` environment variable.
            model_name (str): Marengo model to use (default ``marengo3.0``).
        """
        self.client = _twelvelabs_client()(api_key=api_key or os.getenv("TWELVELABS_API_KEY"))
        self.model_name = model_name
        # Marengo embeddings are 512-dimensional and shared across modalities.
        self.embedding_size = 512

    @retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(6))
    def _embed_text(self, text: str) -> List[float]:
        response = self.client.embed.create(model_name=self.model_name, text=text)
        return response.text_embedding.segments[0].float_

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate Marengo text embeddings for a list of texts.

        Args:
            texts (List[str]): List of text strings to embed.

        Returns:
            np.ndarray: Array of shape (len(texts), 512).
        """
        return np.array([self._embed_text(text) for text in texts])

    @retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(6))
    def embed_image(self, image_url: str) -> np.ndarray:
        """
        Embed an image into the shared 512-dim Marengo space.

        Args:
            image_url (str): Publicly accessible image URL.

        Returns:
            np.ndarray: Embedding vector with shape (512,).
        """
        response = self.client.embed.create(model_name=self.model_name, image_url=image_url)
        return np.array(response.image_embedding.segments[0].float_)

    @retry(wait=wait_random_exponential(min=1, max=20), stop=stop_after_attempt(6))
    def embed_audio(self, audio_url: str) -> np.ndarray:
        """
        Embed audio into the shared 512-dim Marengo space.

        Args:
            audio_url (str): Publicly accessible audio URL.

        Returns:
            np.ndarray: Embedding vector with shape (512,).
        """
        response = self.client.embed.create(model_name=self.model_name, audio_url=audio_url)
        return np.array(response.audio_embedding.segments[0].float_)


class TwelveLabsVideoAnalyzer:
    """
    Video understanding powered by TwelveLabs Pegasus.

    Given a video (by public URL, uploaded asset id, or base64 string), Pegasus
    generates natural-language text describing the video. This is useful in a
    RAG pipeline for turning videos into searchable/grounded text passages
    (summaries, transcripts-with-context, answers to questions about a clip).

    This is intentionally not an ``EmbeddingGenerator`` — it produces text, not
    vectors. Get a free API key at https://twelvelabs.io.
    """

    def __init__(
            self,
            api_key: Optional[str] = None,
            model_name: str = "pegasus1.5",
    ):
        """
        Initialize the TwelveLabs Pegasus video analyzer.

        Args:
            api_key (str): TwelveLabs API key. Falls back to the
                ``TWELVELABS_API_KEY`` environment variable.
            model_name (str): Pegasus model to use (default ``pegasus1.5``).
        """
        self.client = _twelvelabs_client()(api_key=api_key or os.getenv("TWELVELABS_API_KEY"))
        self.model_name = model_name

    def analyze(
            self,
            prompt: str,
            video_url: Optional[str] = None,
            video_id: Optional[str] = None,
            asset_id: Optional[str] = None,
            max_tokens: int = 2048,
    ) -> str:
        """
        Generate text from a video for a given prompt.

        Exactly one of ``video_url``, ``video_id`` or ``asset_id`` must be set.

        Args:
            prompt (str): Instruction, e.g. "Summarize this video".
            video_url (str): Publicly accessible video URL.
            video_id (str): Id of a video already indexed in TwelveLabs.
            asset_id (str): Id of an uploaded TwelveLabs asset.
            max_tokens (int): Maximum number of tokens to generate.

        Returns:
            str: The generated text.
        """
        from twelvelabs.types.video_context import VideoContext_AssetId, VideoContext_Url

        kwargs: Dict = {"model_name": self.model_name, "prompt": prompt, "max_tokens": max_tokens}
        if video_id is not None:
            kwargs["video_id"] = video_id
        elif video_url is not None:
            kwargs["video"] = VideoContext_Url(url=video_url)
        elif asset_id is not None:
            kwargs["video"] = VideoContext_AssetId(asset_id=asset_id)
        else:
            raise ValueError("One of video_url, video_id or asset_id must be provided")

        response = self.client.analyze(**kwargs)
        return response.data


class EmbeddingFactory:
    """Create embedding generators by name.

    Supported types: ``openai``, ``sentence_transformer``, ``huggingface``,
    ``flag_model``, ``custom_server``, ``zhipu``, ``dashscope``, ``twelvelabs``.
    """

    _TYPES = ['openai', 'sentence_transformer', 'huggingface', 'flag_model', 'custom_server', 'zhipu', 'dashscope',
              'twelvelabs']

    @staticmethod
    def create_embedding_generator(embedding_type: str, **kwargs) -> EmbeddingGenerator:
        embedding_type = embedding_type.lower()
        model_name = kwargs.get('model_name') or kwargs.get('model')

        if embedding_type == 'openai':
            return OpenAIEmbedding(
                api_key=kwargs.get('api_key'),
                base_url=kwargs.get('base_url'),
                embedding_model_name=model_name or 'text-embedding-3-large'
            )
        if embedding_type == 'sentence_transformer':
            return SentenceTransformerEmbedding(
                model_name_or_path=model_name or 'sentence-transformers/multi-qa-mpnet-base-cos-v1',
                device=kwargs.get('device')
            )
        if embedding_type == 'huggingface':
            if not model_name:
                raise ValueError("必须为HuggingFace嵌入提供'model_name'参数")
            return HuggingFaceEmbedding(
                model_name=model_name,
                device=kwargs.get('device'),
                trust_remote_code=kwargs.get('trust_remote_code', True)
            )
        if embedding_type == 'flag_model':
            return FlagModelEmbedding(
                model_name=model_name or 'BAAI/bge-base-en-v1.5',
                query_instruction=kwargs.get('query_instruction',
                                             'Represent this sentence for searching relevant passages:'),
                use_fp16=kwargs.get('use_fp16', True),
                device=kwargs.get('device')
            )
        if embedding_type == 'custom_server':
            return CustomServerEmbedding(
                api_url=kwargs.get('api_url') or kwargs.get('base_url'),
                api_key=kwargs.get('api_key'),
                model_name=model_name or 'bge-large-en-v1.5',
                embedding_size=kwargs.get('embedding_size') or kwargs.get('dim'),
            )
        if embedding_type == 'zhipu':
            return ZhipuEmbedding(api_key=kwargs.get('api_key'), model=model_name or 'embedding-2')
        if embedding_type == 'dashscope':
            return DashscopeEmbedding(api_key=kwargs.get('api_key'), model=model_name or 'text-embedding-v1')
        if embedding_type == 'twelvelabs':
            return TwelveLabsEmbedding(api_key=kwargs.get('api_key'), model_name=model_name or 'marengo3.0')
        raise ValueError(f"不支持的嵌入类型: {embedding_type}; 可选: {EmbeddingFactory._TYPES}")

    @staticmethod
    def from_settings(settings) -> EmbeddingGenerator:
        """Build from :class:`trustrag.config.EmbeddingSettings`."""
        return EmbeddingFactory.create_embedding_generator(
            settings.backend,
            model_name=settings.model,
            api_key=settings.api_key,
            base_url=settings.base_url,
            device=settings.device,
            dim=settings.dim,
        )

    @staticmethod
    def get_available_embedding_types() -> List[str]:
        return list(EmbeddingFactory._TYPES)
