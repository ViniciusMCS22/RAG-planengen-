"""Recuperação híbrida: busca vetorial (semântica) + BM25 (lexical), fundidas via RRF.

Reciprocal Rank Fusion soma 1/(k + posição) de cada ranking. Não precisa
normalizar escalas diferentes de score, por isso é o método de fusão mais usado.
"""

from dataclasses import dataclass

import numpy as np

from . import config
from .bm25 import BM25
from .chunker import Chunk
from .embeddings import embed_query
from .vector_store import VectorStore


@dataclass
class Hit:
    chunk: Chunk
    score: float  # score RRF final
    dense_rank: int  # posição na busca vetorial (1 = melhor)
    bm25_rank: int  # posição na busca BM25


class HybridRetriever:
    def __init__(self, store: VectorStore):
        self.store = store
        self.bm25 = BM25([c.text for c in store.chunks])

    def search(self, query: str, k: int = config.TOP_K, mode: str = "hybrid") -> list[Hit]:
        """mode: 'hybrid' | 'dense' | 'bm25' (útil para comparar na avaliação)."""
        dense = self.store.similarities(embed_query(query))
        lexical = np.array(self.bm25.scores(query))

        dense_order = np.argsort(-dense)
        bm25_order = np.argsort(-lexical)
        dense_rank = {int(i): r + 1 for r, i in enumerate(dense_order)}
        bm25_rank = {int(i): r + 1 for r, i in enumerate(bm25_order)}

        n = len(self.store.chunks)
        fused = np.zeros(n)
        for i in range(n):
            if mode in ("hybrid", "dense"):
                fused[i] += 1 / (config.RRF_K + dense_rank[i])
            if mode in ("hybrid", "bm25") and lexical[i] > 0:
                fused[i] += 1 / (config.RRF_K + bm25_rank[i])

        top = np.argsort(-fused)[:k]
        return [
            Hit(self.store.chunks[i], float(fused[i]), dense_rank[int(i)], bm25_rank[int(i)])
            for i in top
        ]
