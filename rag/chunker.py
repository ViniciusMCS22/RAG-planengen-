"""Divisão de documentos em chunks com sobreposição.

Estratégia "recursiva": tenta quebrar primeiro por parágrafos, depois por
linhas, frases e por fim palavras, para que os chunks respeitem a estrutura
natural do texto sempre que possível.
"""

from dataclasses import dataclass

from .loader import Document

SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    id: str  # ex.: "politica_ferias.md#2"
    source: str
    text: str


def _split(text: str, size: int, separators: list[str]) -> list[str]:
    """Quebra o texto em pedaços <= size usando o separador mais "grosso" possível."""
    if len(text) <= size:
        return [text]
    if not separators:  # último recurso: corte fixo
        return [text[i : i + size] for i in range(0, len(text), size)]

    sep, rest = separators[0], separators[1:]
    pieces: list[str] = []
    current = ""
    for part in text.split(sep):
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            pieces.append(current)
        if len(part) > size:
            pieces.extend(_split(part, size, rest))
            current = ""
        else:
            current = part
    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    pieces = [p.strip() for p in _split(text, size, SEPARATORS) if p.strip()]
    if overlap <= 0 or len(pieces) < 2:
        return pieces
    # Adiciona o final do chunk anterior no início do próximo para preservar contexto
    out = [pieces[0]]
    for prev, cur in zip(pieces, pieces[1:]):
        tail = prev[-overlap:]
        cut = tail.find(" ")  # evita começar no meio de uma palavra
        tail = tail[cut + 1 :] if cut != -1 else tail
        out.append(f"{tail} {cur}")
    return out


def chunk_documents(docs: list[Document], size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        for i, text in enumerate(chunk_text(doc.text, size, overlap)):
            chunks.append(Chunk(id=f"{doc.source}#{i}", source=doc.source, text=text))
    return chunks
