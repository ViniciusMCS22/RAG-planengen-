"""Orquestra as etapas do RAG: indexação (offline) e consulta (online)."""

import time
from dataclasses import dataclass
from pathlib import Path

from . import config
from .chunker import chunk_documents
from .embeddings import embed
from .generator import Answer, generate
from .loader import load_directory
from .retriever import Hit, HybridRetriever
from .vector_store import VectorStore


def build_index(data_dir: Path = config.DATA_DIR, index_dir: Path = config.INDEX_DIR) -> VectorStore:
    docs = load_directory(data_dir)
    if not docs:
        raise SystemExit(f"Nenhum documento encontrado em {data_dir}")
    chunks = chunk_documents(docs, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    store = VectorStore(chunks, embed([c.text for c in chunks]))
    store.save(index_dir)
    print(f"Indexados {len(docs)} documentos em {len(chunks)} chunks -> {index_dir}")
    return store


def load_retriever(index_dir: Path = config.INDEX_DIR) -> HybridRetriever:
    store = VectorStore.load(index_dir) if VectorStore.exists(index_dir) else build_index()
    return HybridRetriever(store)


@dataclass
class RagResult:
    answer: Answer
    hits: list[Hit]
    retrieval_ms: float
    generation_ms: float


def ask(
    retriever: HybridRetriever, question: str, k: int = config.TOP_K, mode: str = "hybrid"
) -> RagResult:
    t0 = time.perf_counter()
    hits = retriever.search(question, k=k, mode=mode)
    t1 = time.perf_counter()
    answer = generate(question, hits)
    t2 = time.perf_counter()
    return RagResult(answer, hits, (t1 - t0) * 1000, (t2 - t1) * 1000)
