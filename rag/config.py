"""Configurações centrais do projeto (sobrescrevíveis via variáveis de ambiente)."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", ROOT_DIR / "data"))
INDEX_DIR = Path(os.getenv("RAG_INDEX_DIR", ROOT_DIR / "index"))

# Modelo de embeddings multilíngue (roda local via ONNX, sem custo de API)
EMBEDDING_MODEL = os.getenv(
    "RAG_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Chunking
# 500 caracteres foi o melhor valor no eval (ver README): chunks de 800 misturavam
# assuntos diferentes e pioravam a busca vetorial.
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", 500))  # caracteres
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", 100))

# Recuperação
TOP_K = int(os.getenv("RAG_TOP_K", 5))
RRF_K = 60  # constante do Reciprocal Rank Fusion

# Geração
LLM_MODEL = os.getenv("RAG_MODEL", "claude-opus-5-5")
