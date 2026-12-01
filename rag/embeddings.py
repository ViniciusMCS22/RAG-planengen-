"""Geração de embeddings local com FastEmbed (ONNX, sem GPU e sem custo de API)."""

from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

from . import config


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    return TextEmbedding(model_name=config.EMBEDDING_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    return np.array(list(_model().embed(texts)), dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    return embed([text])[0]
