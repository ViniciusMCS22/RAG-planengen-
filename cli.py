"""Interface de linha de comando.

    python cli.py ingest                 # (re)constrói o índice a partir de data/
    python cli.py ask "minha pergunta"   # responde com citações
    python cli.py search "termo"         # só a etapa de recuperação (sem custo de API)
"""

import argparse

from rag.pipeline import ask, build_index, load_retriever


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG com Claude + busca híbrida")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="indexa os documentos de data/")
    for name in ("ask", "search"):
        p = sub.add_parser(name)
        p.add_argument("question")
        p.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    if args.cmd == "ingest":
        build_index()
        return

    retriever = load_retriever()
    if args.cmd == "search":
        for h in retriever.search(args.question, k=args.k):
            print(f"[{h.score:.4f}] {h.chunk.id}  (vetorial #{h.dense_rank}, bm25 #{h.bm25_rank})")
            print("   ", h.chunk.text[:160].replace("\n", " "), "...\n")
        return

    result = ask(retriever, args.question, k=args.k)
    sources: list[str] = []
    out = ""
    for seg in result.answer.segments:
        out += seg.text
        for c in seg.citations:
            if c.chunk_id not in sources:
                sources.append(c.chunk_id)
            out += f"[{sources.index(c.chunk_id) + 1}]"
    print("\n" + out.strip() + "\n")
    print("Fontes:")
    for i, s in enumerate(sources, 1):
        print(f"  [{i}] {s}")
    print(
        f"\nRecuperação: {result.retrieval_ms:.0f} ms | Geração: {result.generation_ms:.0f} ms | "
        f"Tokens: {result.answer.input_tokens} in / {result.answer.output_tokens} out"
    )


if __name__ == "__main__":
    main()
