import os

import numpy as np
import pytest

from trustrag.modules.vector.embedding import EmbeddingFactory, TwelveLabsEmbedding, TwelveLabsVideoAnalyzer


def test_twelvelabs_registered_in_factory():
    assert "twelvelabs" in EmbeddingFactory.get_available_embedding_types()


def test_video_analyzer_requires_a_source():
    pytest.importorskip("twelvelabs")
    analyzer = TwelveLabsVideoAnalyzer(api_key="dummy")
    with pytest.raises(ValueError):
        analyzer.analyze(prompt="Summarize this video.")


@pytest.mark.cron
@pytest.mark.skipif(not os.getenv("TWELVELABS_API_KEY"), reason="TWELVELABS_API_KEY not set")
def test_marengo_text_embedding_is_512_dim():
    pytest.importorskip("twelvelabs")
    embeddings = TwelveLabsEmbedding().generate_embeddings(["a cat playing the piano"])
    assert isinstance(embeddings, np.ndarray) and embeddings.shape == (1, 512)
