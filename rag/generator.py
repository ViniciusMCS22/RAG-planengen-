"""Geração da resposta com Claude, usando a API de Citations.

Cada chunk recuperado vira um bloco `document` com citações habilitadas.
O Claude então responde e aponta *exatamente* qual trecho de qual documento
sustenta cada afirmação — o que torna a resposta verificável (menos alucinação).
"""

from dataclasses import dataclass, field

import anthropic

from . import config
from .retriever import Hit

SYSTEM_PROMPT = """Você é um assistente que responde perguntas usando APENAS os documentos fornecidos.
- Responda em português, de forma direta e concisa.
- Baseie cada afirmação nos documentos; eles serão citados automaticamente.
- Se os documentos não contiverem a resposta, diga claramente que não encontrou essa informação na base de conhecimento. Não invente."""


@dataclass
class Citation:
    chunk_id: str
    cited_text: str


@dataclass
class Segment:
    text: str
    citations: list[Citation] = field(default_factory=list)


@dataclass
class Answer:
    segments: list[Segment]
    input_tokens: int = 0
    output_tokens: int = 0
    refused: bool = False

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.segments)


_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()  # lê ANTHROPIC_API_KEY do ambiente/.env
    return _client


def build_content(question: str, hits: list[Hit]) -> list[dict]:
    docs = [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": h.chunk.text},
            "title": h.chunk.id,
            "citations": {"enabled": True},
        }
        for h in hits
    ]
    return docs + [{"type": "text", "text": question}]


def generate(question: str, hits: list[Hit]) -> Answer:
    response = _get_client().beta.messages.create(
        model=config.LLM_MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        output_config={"effort": "medium"},
        # Se o modelo recusar por política de segurança, a API refaz a chamada
        # automaticamente em um modelo de fallback.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": build_content(question, hits)}],
    )

    if response.stop_reason == "refusal":
        return Answer([Segment("Não foi possível responder a essa pergunta.")], refused=True)

    segments = []
    for block in response.content:
        if block.type != "text":
            continue
        cites = [
            Citation(chunk_id=c.document_title or hits[c.document_index].chunk.id, cited_text=c.cited_text)
            for c in (block.citations or [])
        ]
        segments.append(Segment(block.text, cites))

    return Answer(
        segments,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )
