Proposito: usar o projeto de React_Native (disponivel em: https://github.com/ViniciusMCS22/React-Native) para testar o uso de RAG para responder perguntas de maneira mais verificada e com reduzida taxa de alucinação

#  RAG com Claude: 

Assistente que responde perguntas de engenheiros, equipes de obra e do escritório sobre as políticas internas de uma construtora fictícia, a **Planengen Engenharia Civil**: segurança em canteiro, trabalho remoto, viagens a obras, benefícios e conduta. Ele usa **Retrieval-Augmented Generation**. Cada resposta traz **citações verificáveis** do trecho exato que a sustenta.

O projeto foi feito para mostrar como um pipeline RAG funciona por dentro. Por isso as peças centrais (chunking, BM25, vector store e fusão de rankings) foram escritas do zero, em vez de escondidas atrás de um framework.

## ✨ Destaques

| | |
|---|---|
| **Busca híbrida** | Busca vetorial (semântica) + BM25 (palavras-chave), combinadas com *Reciprocal Rank Fusion* |
| **Respostas com citações** | Usa a API de [Citations](https://docs.claude.com/en/docs/build-with-claude/citations) do Claude: cada afirmação aponta para o trecho do documento de origem |
| **Sem alucinação por design** | O modelo é instruído a responder só com base no contexto e a dizer quando não sabe |
| **Avaliação quantitativa** | Script de avaliação com *Hit Rate@k* e *MRR* comparando os 3 modos de busca |
| **Embeddings locais** | FastEmbed (ONNX) com modelo multilíngue: roda em CPU, sem custo de API |
| **Transparência** | A interface mostra os chunks recuperados, a posição de cada um em cada busca e a latência |
| **Testado** | Testes unitários com `pytest` |

## Resultados:

30 perguntas escritas à mão ([eval/questions.json](eval/questions.json)) sobre 6 documentos, com vocabulário diferente do dos documentos: *"cinto paraquedista"* vs. *"trabalho em altura"*, *"conversa de segurança da manhã"* vs. *"DDS"*, *"conselho de engenharia"* vs. *"CREA"*. A métrica mede se o documento correto aparece entre os 3 primeiros chunks recuperados.

| Modo de busca | Hit Rate@3 | MRR |
|---|---|---|
| Só BM25 | 90% | 0.867 |
| Só vetorial | 93% | 0.856 |
| **Híbrida (RRF)** | **97%** | **0.900** |


IMPORTANTE: Para reproduzir: `python -m eval.evaluate`

## 🚀 Como rodar

Pré-requisitos: Python 3.10+ e uma chave de api da Anthropic (Esse projeto n acompanha nem a chave, nem o Doc README.md pois ele iria conter --LF e --ff assim como o cache fixture. Testes ainda podem ser feitos sem esses elementos(`python -m eval.evaluate`)

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

cp .env.example .env             # e coloque sua ANTHROPIC_API_KEY

python cli.py ingest             # indexa os documentos de data/
streamlit run app.py             # interface web em http://localhost:8501
```

Pela linha de comando:

```bash
python cli.py ask "Posso vender parte das minhas férias?"
python cli.py search "reembolso de táxi"   # só recuperação, sem custo de API
python -m eval.evaluate                   # avaliação
pytest                                    # testes
```

Sem a chave de API, a interface continua funcionando e mostra só a etapa de recuperação.

**Para usar com seus próprios documentos:** coloque arquivos `.md`, `.txt` ou `.pdf` em `data/` e rode `python cli.py ingest`.

## 📁 Estrutura

```
rag/
├── config.py        # parâmetros (chunk size, top-k, modelos)
├── loader.py        # leitura de .md / .txt / .pdf
├── chunker.py       # divisão recursiva com sobreposição
├── embeddings.py    # embeddings locais (FastEmbed)
├── vector_store.py  # similaridade de cosseno com NumPy + persistência
├── bm25.py          # BM25 implementado do zero
├── retriever.py     # busca híbrida com Reciprocal Rank Fusion
├── generator.py     # Claude + Citations API
└── pipeline.py      # orquestra indexação e consulta
app.py               # interface Streamlit
cli.py               # interface de linha de comando
eval/                # conjunto de perguntas + métricas de recuperação
tests/               # testes unitários
data/                # documentos de exemplo (fictícios)
```

## 🧠 Decisões técnicas

- **Por que híbrida?** Embeddings capturam sinônimos e paráfrases; BM25 acerta termos exatos (nomes de sistemas como *GastoZero*, siglas, valores). Uma cobre o ponto fraco da outra.
- **Por que RRF?** Os scores de cosseno e de BM25 estão em escalas diferentes. O RRF usa só a *posição* em cada ranking, então dispensa normalização.
- **Por que a Citations API em vez de pedir "cite a fonte" no prompt?** As citações vêm estruturadas da API, com o texto exato citado, em vez de depender de o modelo formatar referências corretamente.
- **Por que um vector store em NumPy?** Para um corpus pequeno, é suficiente e mostra o que um banco vetorial faz. Em produção, a troca natural seria por pgvector, Qdrant ou Chroma, sem mudar o resto do pipeline.


## 🛠️ Stack

Python · Claude API (Anthropic SDK) · FastEmbed / ONNX · NumPy · Streamlit · pytest
