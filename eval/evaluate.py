"""Avaliação da etapa de recuperação (sem custo de API).

Para cada pergunta do conjunto de teste, verifica se algum chunk do documento
correto aparece no top-k. Compara os três modos de busca.

Métricas:
- Hit Rate@k: % de perguntas em que o documento certo apareceu no top-k
- MRR (Mean Reciprocal Rank): média de 1/posição do primeiro acerto

    python -m eval.evaluate
"""

import json
from pathlib import Path

from rag.pipeline import load_retriever

QUESTIONS = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))


def evaluate(k: int = 3) -> dict[str, dict[str, float]]:
    retriever = load_retriever()
    results = {}
    for mode in ("bm25", "dense", "hybrid"):
        hits, rr, misses = 0, 0.0, []
        for item in QUESTIONS:
            sources = [h.chunk.source for h in retriever.search(item["question"], k=k, mode=mode)]
            if item["expected_source"] in sources:
                hits += 1
                rr += 1 / (sources.index(item["expected_source"]) + 1)
            else:
                misses.append(item["question"])
        n = len(QUESTIONS)
        results[mode] = {"hit_rate": hits / n, "mrr": rr / n, "misses": misses}
    return results


if __name__ == "__main__":
    k = 3
    res = evaluate(k)
    print(f"\nAvaliação de recuperação — {len(QUESTIONS)} perguntas, k={k}\n")
    print(f"{'Modo':<10}{'Hit Rate@' + str(k):>14}{'MRR':>10}")
    print("-" * 34)
    for mode, r in res.items():
        print(f"{mode:<10}{r['hit_rate']:>14.0%}{r['mrr']:>10.3f}")
    for mode, r in res.items():
        for q in r["misses"]:
            print(f"  [{mode}] errou: {q}")
