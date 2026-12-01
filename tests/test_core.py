"""Testes unitários das peças que não dependem de rede nem de modelos."""

import numpy as np

from rag.bm25 import BM25, tokenize
from rag.chunker import chunk_documents, chunk_text
from rag.generator import build_content
from rag.loader import Document
from rag.retriever import Hit
from rag.vector_store import VectorStore


def test_chunks_respect_size_limit():
    text = "\n\n".join(f"Parágrafo {i}. " + "palavra " * 40 for i in range(20))
    chunks = chunk_text(text, size=300, overlap=0)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_overlap_repeats_end_of_previous_chunk():
    text = "\n\n".join("frase número %d com algum conteúdo" % i for i in range(30))
    chunks = chunk_text(text, size=120, overlap=40)
    assert chunks[1].split()[0] in chunks[0]


def test_chunk_ids_are_unique_and_traceable():
    docs = [Document("a.md", "x " * 1000), Document("b.md", "y " * 1000)]
    chunks = chunk_documents(docs, size=200, overlap=20)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids[0] == "a.md#0"


def test_tokenize_removes_accents_and_stopwords():
    assert tokenize("Férias de Verão") == ["ferias", "verao"]


def test_bm25_ranks_relevant_doc_first():
    corpus = ["política de férias e folgas", "reembolso de despesas de viagem", "plano de saúde"]
    scores = BM25(corpus).scores("reembolso viagem")
    assert int(np.argmax(scores)) == 1


def test_vector_store_cosine_and_persistence(tmp_path):
    from rag.chunker import Chunk

    chunks = [Chunk("a#0", "a", "x"), Chunk("b#0", "b", "y")]
    store = VectorStore(chunks, np.array([[1.0, 0.0], [0.0, 2.0]]))
    sims = store.similarities(np.array([0.0, 5.0]))
    assert sims.argmax() == 1 and np.isclose(sims[1], 1.0)
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert [c.id for c in loaded.chunks] == ["a#0", "b#0"]


def test_build_content_enables_citations():
    from rag.chunker import Chunk

    hit = Hit(Chunk("doc.md#0", "doc.md", "conteúdo"), 0.1, 1, 1)
    content = build_content("pergunta?", [hit])
    assert content[0]["type"] == "document"
    assert content[0]["citations"] == {"enabled": True}
    assert content[0]["title"] == "doc.md#0"
    assert content[-1] == {"type": "text", "text": "pergunta?"}
