"""BM25 implementado do zero (busca lexical / por palavras-chave).

Complementa a busca vetorial: é ótimo para termos exatos (siglas, códigos,
nomes próprios) que embeddings às vezes não capturam bem.
"""

import math
import re
import unicodedata
from collections import Counter

STOPWORDS = set(
    "a o e é de da do das dos em no na nos nas um uma uns umas para por com "
    "que se ao aos à às ou como mais mas seu sua seus suas qual quais quando "
    "onde ser ter há foi são está the of and to in is".split()
)


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))  # remove acentos
    return [t for t in re.findall(r"\w+", text) if t not in STOPWORDS]


class BM25:
    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in corpus]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avgdl = sum(self.lengths) / max(len(self.docs), 1)
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self.avgdl)
                    s += self.idf[t] * tf * (self.k1 + 1) / norm
            out.append(s)
        return out
