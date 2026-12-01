"""Carregamento de documentos (.txt, .md, .pdf)."""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED = {".txt", ".md", ".pdf"}


@dataclass
class Document:
    source: str  # nome do arquivo
    text: str


def load_file(path: Path) -> Document:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        text = path.read_text(encoding="utf-8")
    return Document(source=path.name, text=text)


def load_directory(directory: Path) -> list[Document]:
    files = sorted(p for p in directory.rglob("*") if p.suffix.lower() in SUPPORTED)
    return [load_file(p) for p in files]
