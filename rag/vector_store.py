"""Vector store minimalista com NumPy, persistido em disco.

Propositalmente simples para mostrar o que um banco vetorial faz por baixo:
guardar vetores normalizados e ranquear por similaridade de cosseno.
Em produção, trocaria por Chroma, pgvector, Qdrant etc.
"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunker import Chunk


class VectorStore:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray):
        self.chunks = chunks
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.embeddings = embeddings / np.clip(norms, 1e-12, None)

    def similarities(self, query_vec: np.ndarray) -> np.ndarray:
        q = query_vec / max(np.linalg.norm(query_vec), 1e-12)
        return self.embeddings @ q  # cosseno, já que tudo está normalizado

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        (directory / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        chunks = [
            Chunk(**c)
            for c in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        ]
        return cls(chunks, np.load(directory / "embeddings.npy"))

    @staticmethod
    def exists(directory: Path) -> bool:
        return (directory / "chunks.json").exists() and (directory / "embeddings.npy").exists()
